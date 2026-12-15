"""Phase 5 experiments on top of the finished system, on the validation window only.

* ``diversity_sweep``: what a more varied top 10 (MMR) costs in accuracy.
* ``signals``: whether a new retriever helps, in two ways. As a source: the recall its best movies
  outside the union add, against the same number of extra movies by popularity. As a signal: its
  score becomes an extra ranker feature, the ranker is retrained on the rank window with the
  settings chosen in Phase 3, and both rankers order the same candidates for the same users.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from moviematch import io
from moviematch.config import Config
from moviematch.eval import metrics as M
from moviematch.eval import protocol, report
from moviematch.eval.baselines import WindowData, load_window_data
from moviematch.ranking import ranker as R
from moviematch.ranking.diversity import diversify
from moviematch.ranking.pipeline import _features, load_candidates, score_window
from moviematch.retrieval import registry
from moviematch.retrieval.base import NO_ITEM, Retriever

log = logging.getLogger(__name__)
EXTRA = 100


def _settings(cfg: Config) -> tuple[float, int, int]:
    ev = cfg.section("eval")
    thr = float(ev.get("primary_threshold", 4.0))
    return thr, int(ev.get("bootstrap_samples", 500)), int(ev.get("seed", 0))


def _mean_ci(values: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    return {"mean": float(values.mean()), "ci95": list(M.bootstrap_ci(values, n_boot, seed))}


def _cell(entry: dict[str, Any], sign: str = "") -> str:
    lo, hi = entry["ci95"]
    return f"{entry['mean']:{sign}.4f} [{lo:{sign}.4f}, {hi:{sign}.4f}]"


def _record(cfg: Config, window: str, d: WindowData, **extra: Any) -> dict[str, Any]:
    return report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window=window,
        query_moment=d.t_c,
        label_window=[d.t_c, d.t_end],
        n_queries=int(len(d.users)),
        **extra,
    )


# ---- variety ---------------------------------------------------------------------------
def diversity_sweep(cfg: Config, window: str) -> dict[str, Any]:
    conf = cfg.section("stretch")["diversity"]
    thr, n_boot, seed = _settings(cfg)
    scored = score_window(cfg, window)
    d, pool = scored.d, int(conf["pool"])
    base = R.rank_candidates(scored.cands, scored.scores, d.users, pool)
    rel = protocol.relevance_matrix(d.labels, d.users, d.n_items, thr)
    warm = d.histories.sizes() > 0
    grid = sorted({0.0, *(float(x) for x in conf["grid"])})
    frames = {}
    for value in grid:
        recs = diversify(base, d.ctx.genre_matrix, value, pool=pool)
        frames[value] = protocol.per_user_metrics(recs, rel, d.ctx, (pool,), (10,))
    has_rel = frames[0.0]["n_relevant"].to_numpy() > 0
    results: dict[str, Any] = {}
    names = ("ndcg@10", "hitrate@10", "ild@10", "novelty@10")
    for cohort, mask in (("warm", warm & has_rel), ("new_user", ~warm & has_rel)):
        if not mask.any():
            continue
        rows = {}
        for value, frame in frames.items():
            diff = (frame["ndcg@10"] - frames[0.0]["ndcg@10"]).to_numpy()[mask]
            row = {m: _mean_ci(frame[m].to_numpy()[mask], n_boot, seed) for m in names}
            rows[f"{value:g}"] = {**row, "ndcg@10_change": _mean_ci(diff, n_boot, seed)}
        results[cohort] = {"n_users": int(mask.sum()), "settings": rows}
    limit = float(conf["max_ndcg_loss"])
    rows = results["warm"]["settings"]
    full = rows["0"]["ndcg@10"]["mean"]
    ok = [v for v in grid if rows[f"{v:g}"]["ndcg@10"]["mean"] >= (1 - limit) * full]
    record = _record(
        cfg, window, d, pool=pool, max_ndcg_loss=limit, chosen=max(ok), results=results
    )
    io.write_json(cfg.results_dir / window / "diversity.json", record)
    lines = [
        f"# Variety against accuracy (MMR), window `{window}`\n\n"
        f"Chosen: diversity {max(ok):g}, the largest setting that keeps at least "
        f"{1 - limit:.0%} of NDCG@10 for warm users. Genre variety is the mean share of genres "
        "two movies in a list do not have in common (ild@10).\n"
    ]
    for cohort, res in results.items():
        lines.append(
            f"\n## Cohort `{cohort}` ({res['n_users']} users)\n\n"
            "| diversity | ndcg@10 | change in ndcg@10 | hitrate@10 | genre variety "
            "| novelty@10 |\n"
            "|---|---|---|---|---|---|\n"
        )
        for value, row in res["settings"].items():
            lines.append(
                f"| {value} | {_cell(row['ndcg@10'])} | {_cell(row['ndcg@10_change'], '+')} "
                f"| {row['hitrate@10']['mean']:.4f} | {row['ild@10']['mean']:.3f} "
                f"| {row['novelty@10']['mean']:.2f} |\n"
            )
    (cfg.results_dir / window / "diversity.md").write_text("".join(lines), encoding="utf-8")
    return record


# ---- new retrievers as sources and as ranker signals -------------------------------------
def _fit(cfg: Config, d: WindowData, names: set[str]) -> dict[str, Retriever]:
    specs = [s for s in cfg.section("stretch")["models"] if s["name"] in names]
    if {s["name"] for s in specs} != names:
        raise KeyError("stretch.signals names a model that is not in stretch.models")
    tags = None
    if any(s["type"] == "tag_content" for s in specs):
        tags = io.load_tags(cfg.processed_dir, d.movies, d.t_c)
    out = {}
    for spec in specs:
        model = registry.build(dict(spec), d.n_items, movies=d.movies, tags=tags)
        t = time.perf_counter()
        out[spec["name"]] = model.fit(d.train, d.t_c)
        log.info("%s: fit %.0fs", spec["name"], time.perf_counter() - t)
    return out


def pair_scores(model: Retriever, d: WindowData, cands: pd.DataFrame) -> np.ndarray:
    """The retriever's score for each candidate row; NaN where it has none."""
    rows = pd.Index(d.users).get_indexer(cands["user_idx"].to_numpy())  # sorted by user
    items = cands["item_idx"].to_numpy()
    out = np.empty(len(cands), dtype=np.float32)
    for start in range(0, len(d.users), model.chunk_size):
        stop = min(start + model.chunk_size, len(d.users))
        lo, hi = np.searchsorted(rows, [start, stop])
        scores = model.score(d.histories.subset(np.arange(start, stop)))
        out[lo:hi] = scores[rows[lo:hi] - start, items[lo:hi]]
    return np.where(np.isfinite(out), out, np.nan)


def extra_recall(
    model: Retriever, d: WindowData, cands: pd.DataFrame, rel: Any, n: int = EXTRA
) -> np.ndarray:
    """Per user: recall added by the model's best ``n`` movies outside the candidate union."""
    size = int(cands.groupby("user_idx").size().max())
    items = model.recommend(d.histories, min(size + n, d.n_items)).items
    rows = np.repeat(np.arange(len(d.users)), items.shape[1]).reshape(items.shape)
    cand_rows = pd.Index(d.users).get_indexer(cands["user_idx"].to_numpy()).astype(np.int64)
    known = cand_rows * d.n_items + cands["item_idx"].to_numpy()
    fresh = (items != NO_ITEM) & ~np.isin(rows.astype(np.int64) * d.n_items + items, known)
    fresh &= np.cumsum(fresh, axis=1) <= n
    n_rel = np.asarray(rel.sum(axis=1)).ravel().astype(int)
    return (M.hits_matrix(items, rel) & fresh).sum(axis=1) / np.maximum(n_rel, 1)


def signals(cfg: Config, window: str) -> dict[str, Any]:
    thr, n_boot, seed = _settings(cfg)
    sets = [list(s) for s in cfg.section("stretch")["signals"]]
    names = {name for s in sets for name in s}
    best = json.loads(
        (cfg.results_dir / "rank" / "ranker_training.json").read_text(encoding="utf-8")
    )["best"]
    grid = cfg.section("ranker").get("grid", {})
    conf = {**cfg.section("ranker"), "grid": {k: [best[k]] for k in grid}}

    # Retrain on the rank window with the extra columns.
    d = load_window_data(cfg, "rank")
    models = _fit(cfg, d, names)
    cands = load_candidates(cfg, "rank", d)
    extra = {name: pair_scores(m, d, cands) for name, m in models.items()}
    x, base_names = _features(cfg, d, cands)
    y = R.candidate_labels(cands, d.labels, d.n_items, thr)
    users = cands["user_idx"].to_numpy()
    warm_rows = np.isin(users, d.users[d.histories.sizes() > 0])
    del d, cands, models
    rankers, training = {}, {}
    for s in sets:
        key = "+".join(s)
        wide = np.column_stack([x, *(extra[name] for name in s)])
        cols = [*base_names, *(f"score__{name}" for name in s)]
        rankers[key], info = R.train_ranker(wide, cols, y, users, warm_rows, conf)
        gain = {f"score__{name}": info["feature_gain_share"][f"score__{name}"] for name in s}
        training[key] = {"best": info["best"], "gain_share_of_new_features": gain}
        log.info("ranker with %s: %s", key, training[key])
        del wide
    del x, extra, y, users, warm_rows

    # Compare with the Phase 3 ranker on the same candidates of the evaluation window.
    scored = score_window(cfg, window)
    d, cands = scored.d, scored.cands
    rel = protocol.relevance_matrix(d.labels, d.users, d.n_items, thr)
    has_rel = np.asarray(rel.sum(axis=1)).ravel() > 0
    warm = (d.histories.sizes() > 0) & has_rel
    models = _fit(cfg, d, names)
    sources: dict[str, Any] = {}
    popular = registry.build(
        {"type": "popularity", "variant": "decayed", "half_life_days": 90}, d.n_items
    ).fit(d.train, d.t_c)
    for name, model in {"popularity_decay_90d": popular, **models}.items():
        added = extra_recall(model, d, cands, rel)[warm]
        sources[name] = _mean_ci(added, n_boot, seed)
        log.info("%s adds recall %s", name, sources[name])
    x, _ = _features(cfg, d, cands)
    extra = {name: pair_scores(m, d, cands) for name, m in models.items()}

    def measure(scores: np.ndarray) -> pd.DataFrame:
        recs = R.rank_candidates(cands, scores, d.users, 50)
        return protocol.per_user_metrics(recs, rel, d.ctx, (50,), (10,))

    frames = {"phase3": measure(scored.scores)}
    for s in sets:
        key = "+".join(s)
        wide = np.column_stack([x, *(extra[name] for name in s)])
        frames[key] = measure(np.asarray(rankers[key].predict(wide)))
        del wide
    results: dict[str, Any] = {}
    metrics = ("ndcg@10", "recall@10", "hitrate@10", "recall@50")
    for cohort, mask in (("warm", warm), ("new_user", (d.histories.sizes() == 0) & has_rel)):
        if not mask.any():
            continue
        rows = {}
        for key, frame in frames.items():
            diff = (frame["ndcg@10"] - frames["phase3"]["ndcg@10"]).to_numpy()[mask]
            row = {m: _mean_ci(frame[m].to_numpy()[mask], n_boot, seed) for m in metrics}
            rows[key] = {**row, "ndcg@10_change": _mean_ci(diff, n_boot, seed)}
        results[cohort] = {"n_users": int(mask.sum()), "rankers": rows}
    record = _record(
        cfg,
        window,
        d,
        extra_slots=EXTRA,
        recall_added_by_extra_slots=sources,
        training=training,
        results=results,
    )
    io.write_json(cfg.results_dir / window / "signals.json", record)
    lines = [
        f"# Phase 5 retrievers as sources and as ranker signals, window `{window}`\n\n"
        f"## As a source: recall added by {EXTRA} more movies outside the union (warm users)\n\n"
        "| retriever | recall added |\n|---|---|\n"
    ]
    lines += [f"| {name} | {_cell(e)} |\n" for name, e in sources.items()]
    for cohort, res in results.items():
        lines.append(
            f"\n## As a ranker feature, cohort `{cohort}` ({res['n_users']} users)\n\n"
            "| added signal | ndcg@10 | change in ndcg@10 | recall@10 | hitrate@10 | recall@50 |\n"
            "|---|---|---|---|---|---|\n"
        )
        for key, row in res["rankers"].items():
            label = "none (Phase 3 ranker)" if key == "phase3" else key
            lines.append(
                f"| {label} | {_cell(row['ndcg@10'])} | {_cell(row['ndcg@10_change'], '+')} "
                f"| {row['recall@10']['mean']:.4f} | {row['hitrate@10']['mean']:.4f} "
                f"| {row['recall@50']['mean']:.4f} |\n"
            )
    (cfg.results_dir / window / "signals.md").write_text("".join(lines), encoding="utf-8")
    return record
