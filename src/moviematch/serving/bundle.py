"""The serving bundle: everything the API needs, fitted offline and loaded without Spark or Java.

``export`` fits the configured candidate sources on ratings before one window's query moment, the
same way ``candidates`` does, and writes to ``artifacts/serving/``:

* ``retrievers/<name>.npz`` - the fitted arrays of each candidate source;
* ``item_features.npz``     - the ranker's per-movie features and the genre matrix;
* ``movies.parquet``        - movie ids, titles, years, genres and rating counts;
* ``demo_history.parquet``  - the rating histories of a random sample of users, for the demo;
* ``model.txt``             - the trained ranker;
* ``meta.json``             - query moment, sources in order, feature names and provenance.

The bundle is derived from MovieLens data, so it stays outside the repository.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviematch.retrieval import registry
from moviematch.retrieval.base import Retriever
from moviematch.retrieval.item_item import ItemItem
from moviematch.retrieval.popularity import Popularity

log = logging.getLogger(__name__)

ALS_ARRAYS = ("item_factors", "has_factor", "scorable", "yty")


def retriever_arrays(model: Retriever) -> dict[str, np.ndarray]:
    """The fitted state of a retriever, as plain arrays."""
    from moviematch.retrieval.als import ALS

    if isinstance(model, ItemItem):
        return {"data": model.sim.data, "indices": model.sim.indices, "indptr": model.sim.indptr}
    if isinstance(model, Popularity):
        return {"item_scores": model.item_scores}
    if isinstance(model, ALS):
        return {name: getattr(model, name) for name in ALS_ARRAYS}
    raise TypeError(f"cannot export a {type(model).__name__}; candidate sources have no backfill")


def restore_retriever(spec: dict[str, Any], n_items: int, arrays: Any) -> Retriever:
    """Rebuild a retriever from its config entry and its saved arrays."""
    model = registry.build(dict(spec), n_items)
    if isinstance(model, ItemItem):
        model.sim = sp.csr_matrix(
            (arrays["data"], arrays["indices"], arrays["indptr"]), shape=(n_items, n_items)
        )
    elif isinstance(model, Popularity):
        model.item_scores = arrays["item_scores"]
    else:
        for name in ALS_ARRAYS:
            setattr(model, name, arrays[name])
    return model


@dataclass
class Bundle:
    meta: dict[str, Any]
    retrievers: dict[str, Retriever]  # in the order the ranker's features expect
    item_features: dict[str, np.ndarray]
    genres: np.ndarray  # (n_items, n_genres)
    movies: pd.DataFrame
    demo_history: pd.DataFrame
    model: Any  # lightgbm.Booster


def natural_titles(titles: pd.Series) -> pd.Series:
    """MovieLens writes "Matrix, The (1999)"; people read and type "The Matrix (1999)"."""
    return titles.str.replace(r"^(.*), (The|A|An)(?= \(|$)", r"\2 \1", regex=True)


def load(path: Path) -> Bundle:
    import lightgbm as lgb

    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"no serving bundle in {path}; run `export-serving` first")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    retrievers = {}
    for source in meta["sources"]:
        with np.load(path / "retrievers" / f"{source['name']}.npz") as arrays:
            retrievers[source["name"]] = restore_retriever(source["spec"], meta["n_items"], arrays)
    with np.load(path / "item_features.npz") as arrays:
        features = {name: arrays[name] for name in meta["item_feature_names"]}
        genres = arrays["genre_matrix"]
    movies = pd.read_parquet(path / "movies.parquet").rename(columns={"title": "original_title"})
    movies["title"] = natural_titles(movies["original_title"])
    return Bundle(
        meta=meta,
        retrievers=retrievers,
        item_features=features,
        genres=genres,
        movies=movies,
        demo_history=pd.read_parquet(path / "demo_history.parquet"),
        model=lgb.Booster(model_file=str(path / "model.txt")),
    )


def export(cfg: Any, window: str) -> dict[str, Any]:
    """Fit the candidate sources at ``window``'s query moment and write the bundle."""
    from moviematch import io
    from moviematch.candidates.pipeline import resolve_source
    from moviematch.eval import report
    from moviematch.eval.baselines import load_window_data
    from moviematch.ranking.features import genre_matrix, genre_names, item_table

    sv = cfg.section("serving")
    cc = cfg.section("candidates")
    thr = float(cfg.section("eval").get("primary_threshold", 4.0))
    ranker_dir = cfg.artifacts_dir / "ranker"
    ranker_meta = json.loads((ranker_dir / "meta.json").read_text(encoding="utf-8"))
    d = load_window_data(cfg, window)

    out = cfg.artifacts_dir / "serving"
    (out / "retrievers").mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)  # written last, so a partial bundle never loads
    sources, timings = [], {}
    for source in cc["sources"]:
        spec = resolve_source(cfg, source)
        model = registry.build(spec, d.n_items, spark_conf=cfg.section("spark"))
        t = time.perf_counter()
        model.fit(d.train, d.t_c)
        timings[source["model"]] = round(time.perf_counter() - t, 2)
        np.savez(out / "retrievers" / f"{source['model']}.npz", **retriever_arrays(model))  # type: ignore[arg-type]
        sources.append({"name": source["model"], "quota": int(source["n"]), "spec": spec})
        log.info("exported %s (fit %.1fs)", source["model"], timings[source["model"]])

    per_item = item_table(d.train, d.movies, d.n_items, d.t_c, thr)
    np.savez(
        out / "item_features.npz",
        genre_matrix=genre_matrix(d.movies, d.n_items),
        **per_item,  # type: ignore[arg-type]
    )

    movies = d.movies[["item_idx", "movie_id", "title", "release_year", "genres"]].copy()
    counts = np.bincount(d.train["item_idx"].to_numpy(np.int64), minlength=d.n_items)
    movies["n_ratings"] = counts[movies["item_idx"].to_numpy()]
    movies.to_parquet(out / "movies.parquet", index=False)

    warm = d.users[d.histories.sizes() > 0]
    rng = np.random.default_rng(int(sv.get("seed", 0)))
    sample = rng.choice(warm, size=min(int(sv.get("demo_users", 300)), len(warm)), replace=False)
    ids = pd.read_parquet(cfg.processed_dir / "users").set_index("user_idx")["user_id"]
    history = d.train[d.train["user_idx"].isin(sample)].copy()
    history.insert(0, "user_id", ids.loc[history["user_idx"]].to_numpy())
    history.to_parquet(out / "demo_history.parquet", index=False)

    shutil.copy(ranker_dir / "model.txt", out / "model.txt")
    meta = report.run_record(
        config_hash=cfg.hash(),
        window=window,
        t_c=d.t_c,
        t_c_iso=d.cutoffs.to_dict()[f"t_{window}_iso"],
        n_items=d.n_items,
        like_threshold=thr,
        fill=bool(cc.get("fill", False)),
        sources=sources,
        features=ranker_meta["features"],
        item_feature_names=list(per_item),
        genre_names=genre_names(d.movies),
        n_demo_users=int(len(sample)),
        fit_seconds=timings,
    )
    io.write_json(out / "meta.json", meta)
    return {"path": str(out), **meta}
