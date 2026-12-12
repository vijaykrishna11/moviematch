"""Fit, run and evaluate the configured retrievers on one window."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from moviematch import io
from moviematch.config import Config
from moviematch.eval import protocol, report
from moviematch.retrieval import registry
from moviematch.retrieval.base import UserHistories

log = logging.getLogger(__name__)


def run(cfg: Config, window: str) -> dict[str, Any]:
    ev = cfg.section("eval")
    bl = cfg.section("baselines")
    cutoffs = io.load_cutoffs(cfg.splits_dir)
    t_c, t_end = cutoffs.window(window)
    thresholds = tuple(float(x) for x in ev.get("relevance_thresholds", [4.0]))
    primary_thr = float(ev.get("primary_threshold", thresholds[0]))
    retrieval_ks = tuple(int(x) for x in ev.get("retrieval_ks", [50, 500]))
    ranking_ks = tuple(int(x) for x in ev.get("ranking_ks", [10]))
    k_max = max(retrieval_ks + ranking_ks)
    n_boot = int(ev.get("bootstrap_samples", 500))
    seed = int(ev.get("seed", 0))

    t0 = time.perf_counter()
    movies = io.load_movies(cfg.processed_dir)
    n_items = int(movies["item_idx"].max()) + 1
    train = io.load_ratings(cfg.processed_dir, before=t_c)
    queries, labels = io.load_window(cfg.splits_dir, window)
    max_users = ev.get("max_users")
    if max_users and len(queries) > int(max_users):
        queries = queries.sample(n=int(max_users), random_state=seed)
        labels = labels[labels["user_idx"].isin(queries["user_idx"])]
    users = np.sort(queries["user_idx"].to_numpy(np.int32))
    histories = UserHistories.from_frame(train, users)
    ctx = protocol.EvalContext.build(movies, train, n_items)
    log.info(
        "loaded %d train ratings, %d queries in %.1fs",
        len(train),
        len(users),
        time.perf_counter() - t0,
    )

    eval_kwargs: dict[str, Any] = dict(
        retrieval_ks=retrieval_ks, ranking_ks=ranking_ks, n_boot=n_boot, seed=seed
    )
    sim_ks = [int(k) for k in ev.get("simulate_history_k", [])]
    warm_rows = {k: np.flatnonzero(histories.sizes() > k) for k in sim_ks}

    results: dict[str, Any] = {}
    for spec in bl.get("models", []):
        model = registry.build(dict(spec), n_items, bl.get("defaults"))
        t = time.perf_counter()
        model.fit(train, t_c)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        recs = model.recommend(histories, k_max)
        rec_s = time.perf_counter() - t
        res = protocol.evaluate(recs, queries, labels, ctx, thresholds=thresholds, **eval_kwargs)
        res["timing_seconds"] = {"fit": round(fit_s, 2), "recommend": round(rec_s, 2)}
        res["users_per_second"] = round(len(users) / rec_s, 1) if rec_s > 0 else None
        sim: dict[str, Any] = {}
        for k, rows in warm_rows.items():
            if not len(rows):
                continue
            h_k = histories.subset(rows).truncate_recent(k)
            r_k = model.recommend(h_k, k_max)
            out = protocol.evaluate(
                r_k, queries, labels, ctx, thresholds=(primary_thr,), **eval_kwargs
            )
            sim[f"last_{k}_ratings"] = out[f"threshold_{primary_thr:g}"].get("warm")
        if sim:
            res["simulated_low_history"] = sim
        results[model.name] = res
        log.info("%s: fit %.1fs, recommend %.1fs", model.name, fit_s, rec_s)

    record = report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window=window,
        cutoffs=cutoffs.to_dict(),
        query_moment=t_c,
        label_window=[t_c, t_end],
        n_queries=int(len(users)),
        sampled_users=int(max_users) if max_users else None,
        label_reachability={
            f"threshold_{t:g}": protocol.label_reachability(labels, t) for t in thresholds
        },
        results=results,
    )
    out_dir = cfg.results_dir / window
    io.write_json(out_dir / "baselines.json", record)
    moment = cutoffs.to_dict()[f"t_{window}_iso"]
    tables = [f"# Baselines, window `{window}` (query moment {moment})\n"]
    for thr in thresholds:
        for cohort in ("warm", "new_user"):
            tables.append(f"\n## Threshold {thr:g}, cohort `{cohort}`\n\n")
            tables.append(
                report.markdown_table(
                    results, f"threshold_{thr:g}", cohort, retrieval_ks, ranking_ks[0]
                )
            )
    (out_dir / "baselines.md").write_text("".join(tables), encoding="utf-8")
    return record
