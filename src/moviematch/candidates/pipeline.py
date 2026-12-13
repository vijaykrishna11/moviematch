"""Build, evaluate and save the candidate union for one window (``moviematch.cli candidates``)."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from moviematch import io
from moviematch.candidates.union import build_union, evaluate_union, markdown
from moviematch.config import Config
from moviematch.eval import report
from moviematch.eval.baselines import load_window_data
from moviematch.eval.protocol import label_reachability
from moviematch.retrieval import registry

log = logging.getLogger(__name__)


def resolve_source(cfg: Config, source: dict[str, Any]) -> dict[str, Any]:
    """Find a source's model spec by name in the ``baselines`` or ``retrieval`` model lists."""
    name = source["model"]
    for section in ("baselines", "retrieval"):
        for spec in cfg.section(section).get("models", []):
            if spec.get("name") == name:
                out = dict(spec)
                if source.get("backfill") is False:
                    out.pop("backfill", None)
                return out
    raise KeyError(f"candidate source {name!r} is not a model in baselines or retrieval")


def run(cfg: Config, window: str) -> dict[str, Any]:
    cc = cfg.section("candidates")
    ev = cfg.section("eval")
    sources = list(cc.get("sources", []))
    if not sources:
        raise ValueError("config has no candidates.sources")
    quotas = {s["model"]: int(s["n"]) for s in sources}
    budget = sum(quotas.values())
    fill = bool(cc.get("fill", False))
    thresholds = tuple(float(x) for x in ev.get("relevance_thresholds", [4.0]))
    d = load_window_data(cfg, window)

    recs, timings = {}, {}
    for source in sources:
        spec = resolve_source(cfg, source)
        model = registry.build(spec, d.n_items, spark_conf=cfg.section("spark"))
        t = time.perf_counter()
        model.fit(d.train, d.t_c)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        recs[source["model"]] = model.recommend(d.histories, max(budget, quotas[source["model"]]))
        timings[source["model"]] = {
            "fit": round(fit_s, 2),
            "recommend": round(time.perf_counter() - t, 2),
            "backfill": "backfill" in spec,
        }
        log.info("%s: %s", source["model"], timings[source["model"]])

    t = time.perf_counter()
    cands = build_union(recs, quotas, d.n_items, fill=fill)
    union_s = time.perf_counter() - t
    cands["t_c"] = np.int64(d.t_c)
    out_path = cfg.artifacts_dir / "candidates" / window / "candidates.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(out_path, index=False)

    result = evaluate_union(
        cands,
        recs,
        quotas,
        d.queries,
        d.labels,
        d.n_items,
        thresholds=thresholds,
        n_boot=int(ev.get("bootstrap_samples", 500)),
        seed=int(ev.get("seed", 0)),
    )
    record = report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window=window,
        cutoffs=d.cutoffs.to_dict(),
        query_moment=d.t_c,
        label_window=[d.t_c, d.t_end],
        n_queries=int(len(d.users)),
        fill=fill,
        n_candidate_rows=int(len(cands)),
        candidates_path=str(out_path),
        timing_seconds={"sources": timings, "union": round(union_s, 2)},
        label_reachability={
            f"threshold_{t:g}": label_reachability(d.labels, t) for t in thresholds
        },
        results=result,
    )
    out_dir = cfg.results_dir / window
    io.write_json(out_dir / "candidates.json", record)
    moment = d.cutoffs.to_dict()[f"t_{window}_iso"]
    parts = [f"# Candidate union, window `{window}` (query moment {moment})\n"]
    for thr in thresholds:
        parts.append(f"\n## Threshold {thr:g}\n")
        parts.append(markdown(result, thr))
    (out_dir / "candidates.md").write_text("".join(parts), encoding="utf-8")
    return record
