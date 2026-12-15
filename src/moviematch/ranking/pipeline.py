"""Train the ranker on the ``rank`` window and evaluate it on a later one."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from moviematch import io
from moviematch.config import Config
from moviematch.eval import metrics as M
from moviematch.eval import protocol, report
from moviematch.eval.baselines import WindowData, load_window_data
from moviematch.ranking import ranker as R
from moviematch.ranking.features import build_features, source_names

log = logging.getLogger(__name__)


def load_candidates(cfg: Config, window: str, d: WindowData) -> pd.DataFrame:
    path = cfg.artifacts_dir / "candidates" / window / "candidates.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `candidates --window {window}` first")
    cands = pd.read_parquet(path)
    if not (cands["t_c"] == d.t_c).all():
        raise ValueError(f"{path} was built for a different query moment; rebuild it")
    cands = cands[cands["user_idx"].isin(d.users)]
    return cands.sort_values(["user_idx", "item_idx"], kind="stable").reset_index(drop=True)


def _features(cfg: Config, d: WindowData, cands: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    thr = float(cfg.section("eval").get("primary_threshold", 4.0))
    return build_features(cands, d.train, d.movies, d.histories, d.n_items, d.t_c, thr)


def train(cfg: Config) -> dict[str, Any]:
    thr = float(cfg.section("eval").get("primary_threshold", 4.0))
    d = load_window_data(cfg, "rank")
    cands = load_candidates(cfg, "rank", d)
    t = time.perf_counter()
    x, names = _features(cfg, d, cands)
    feature_s = time.perf_counter() - t
    y = R.candidate_labels(cands, d.labels, d.n_items, thr)
    users = cands["user_idx"].to_numpy()
    warm = np.isin(users, d.users[d.histories.sizes() > 0])
    cutoffs, t_c, t_end = d.cutoffs, d.t_c, d.t_end
    del d, cands  # training needs only the matrix; the ratings are the larger part of memory
    log.info("features: %d rows x %d in %.1fs", *x.shape, feature_s)
    t = time.perf_counter()
    model, info = R.train_ranker(x, names, y, users, warm, cfg.section("ranker"))
    fit_s = time.perf_counter() - t
    for trial in info["trials"]:
        log.info("trial %s", trial)

    out_dir = cfg.artifacts_dir / "ranker"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / "model.txt"), num_iteration=model.best_iteration)
    io.write_json(out_dir / "meta.json", {"features": names, "t_c": t_c, "config": cfg.hash()})
    record = report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window="rank",
        cutoffs=cutoffs.to_dict(),
        query_moment=t_c,
        label_window=[t_c, t_end],
        timing_seconds={"features": round(feature_s, 2), "training": round(fit_s, 2)},
        model_path=str(out_dir / "model.txt"),
        **info,
    )
    io.write_json(cfg.results_dir / "rank" / "ranker_training.json", record)
    return record


@dataclass
class Scored:
    """One window's candidates with the trained ranker's scores."""

    d: WindowData
    cands: pd.DataFrame
    scores: np.ndarray
    feature_s: float
    predict_s: float


def score_window(cfg: Config, window: str) -> Scored:
    import lightgbm as lgb

    model_dir = cfg.artifacts_dir / "ranker"
    model = lgb.Booster(model_file=str(model_dir / "model.txt"))
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    d = load_window_data(cfg, window)
    if d.t_c <= int(meta["t_c"]):
        raise ValueError("the ranker can only be evaluated on a window after its training window")
    cands = load_candidates(cfg, window, d)
    t = time.perf_counter()
    x, names = _features(cfg, d, cands)
    feature_s = time.perf_counter() - t
    if names != meta["features"]:
        raise ValueError("candidate sources or features changed since training; retrain the ranker")
    t = time.perf_counter()
    predicted = np.asarray(model.predict(x))
    return Scored(d, cands, predicted, feature_s, time.perf_counter() - t)


def evaluate(cfg: Config, window: str) -> dict[str, Any]:
    """Re-rank one window's candidates and compare with untrained orders of the same candidates."""
    ev = cfg.section("eval")
    thresholds = tuple(float(x) for x in ev.get("relevance_thresholds", [4.0]))
    primary = float(ev.get("primary_threshold", thresholds[0]))
    retrieval_ks = tuple(int(x) for x in ev.get("retrieval_ks", [50, 500]))
    ranking_ks = tuple(int(x) for x in ev.get("ranking_ks", [10]))
    n_boot, seed = int(ev.get("bootstrap_samples", 500)), int(ev.get("seed", 0))
    k_max = max(retrieval_ks + ranking_ks)

    scored = score_window(cfg, window)
    d, cands, predicted = scored.d, scored.cands, scored.scores
    feature_s, predict_s = scored.feature_s, scored.predict_s

    sources = source_names(cands)
    fallback = next((s for s in sources if s.startswith("popularity")), sources[-1])
    scores = {f"order_{s}": R.source_order_score(cands, s, fallback) for s in sources}
    scores["reciprocal_rank_fusion"] = R.rrf_score(cands, sources)
    scores["lambdarank"] = predicted

    results: dict[str, Any] = {}
    per_user: dict[str, pd.DataFrame] = {}
    rel = protocol.relevance_matrix(d.labels, d.users, d.n_items, primary)
    for name, score in scores.items():
        recs = R.rank_candidates(cands, score, d.users, k_max)
        results[name] = protocol.evaluate(
            recs,
            d.queries,
            d.labels,
            d.ctx,
            thresholds=thresholds,
            retrieval_ks=retrieval_ks,
            ranking_ks=ranking_ks,
            n_boot=n_boot,
            seed=seed,
        )
        per_user[name] = protocol.per_user_metrics(recs, rel, d.ctx, retrieval_ks, ranking_ks)

    paired = paired_differences(per_user, d.histories.sizes() > 0, ranking_ks[0], n_boot, seed)
    record = report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window=window,
        cutoffs=d.cutoffs.to_dict(),
        query_moment=d.t_c,
        label_window=[d.t_c, d.t_end],
        n_queries=int(len(d.users)),
        timing_seconds={"features": round(feature_s, 2), "predict": round(predict_s, 2)},
        results=results,
        paired_difference=paired,
    )
    out_dir = cfg.results_dir / window
    io.write_json(out_dir / "ranking.json", record)
    moment = d.cutoffs.to_dict()[f"t_{window}_iso"]
    parts = [f"# Ranking the candidate union, window `{window}` (query moment {moment})\n"]
    for thr in thresholds:
        for cohort in ("warm", "new_user"):
            parts.append(f"\n## Threshold {thr:g}, cohort `{cohort}`\n\n")
            parts.append(
                report.markdown_table(
                    results, f"threshold_{thr:g}", cohort, retrieval_ks, ranking_ks[0]
                )
            )
    parts.append(_paired_markdown(paired, primary))
    (out_dir / "ranking.md").write_text("".join(parts), encoding="utf-8")
    return record


def paired_differences(
    per_user: dict[str, pd.DataFrame], warm: np.ndarray, k: int, n_boot: int, seed: int
) -> dict[str, Any]:
    """LambdaRank minus each other order, per user, with a bootstrap interval of the mean.

    All orders are measured on the same users, so the interval of the difference is the right
    check of whether the ranker helps: separate intervals can overlap when the gain is real.
    """
    out: dict[str, Any] = {}
    ours = per_user["lambdarank"]
    evaluable = ours["n_relevant"].to_numpy() > 0
    for cohort, mask in (("warm", warm & evaluable), ("new_user", ~warm & evaluable)):
        if not mask.any():
            continue
        out[cohort] = {}
        for name, other in per_user.items():
            if name == "lambdarank":
                continue
            entry = {}
            for metric in (f"ndcg@{k}", f"map@{k}", f"recall@{k}"):
                diff = ours[metric].to_numpy()[mask] - other[metric].to_numpy()[mask]
                lo, hi = M.bootstrap_ci(diff, n_boot=n_boot, seed=seed)
                entry[metric] = {"mean": float(diff.mean()), "ci95": [lo, hi]}
            out[cohort][name] = entry
    return out


def _paired_markdown(paired: dict[str, Any], threshold: float) -> str:
    lines = [f"\n## LambdaRank minus each other order, same users, threshold {threshold:g}\n"]
    for cohort, rows in paired.items():
        metrics = list(next(iter(rows.values())))
        lines.append(
            f"\n### Cohort `{cohort}`\n\n| compared with | " + " | ".join(metrics) + " |\n"
        )
        lines.append("|---" * (len(metrics) + 1) + "|\n")
        for name, entry in rows.items():
            cells = [
                f"{e['mean']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]"
                for e in entry.values()
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |\n")
    return "".join(lines)
