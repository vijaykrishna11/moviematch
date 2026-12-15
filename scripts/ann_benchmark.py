"""Exact against approximate nearest-neighbor search (FAISS) on the two-tower vectors.

Fits the configured two-tower model at the validation window's query moment, then times one query
at a time on one thread. Recall is the share of the exact top K an index returns. Needs the
``stretch`` dependency group.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from moviematch import io
from moviematch.config import Config
from moviematch.eval import report
from moviematch.eval.baselines import load_window_data
from moviematch.retrieval import registry


def vectors(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    spec = next(s for s in cfg.section("stretch")["models"] if s["type"] == "two_tower")
    d = load_window_data(cfg, "val")
    model: Any = registry.build(dict(spec), d.n_items, movies=d.movies).fit(d.train, d.t_c)
    warm = np.flatnonzero(d.histories.sizes() > 0)
    return model.item_vectors, model.user_vectors(d.histories.subset(warm))


def indexes(items: np.ndarray) -> list[tuple[str, Any, float]]:
    dim, ip = items.shape[1], faiss.METRIC_INNER_PRODUCT
    out = []
    t = time.perf_counter()
    flat = faiss.IndexFlatIP(dim)
    flat.add(items)
    out.append(("FAISS flat (exact)", flat, time.perf_counter() - t))
    for probe in (4, 16, 64):
        t = time.perf_counter()
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, 256, ip)
        ivf.train(items)
        ivf.add(items)
        ivf.nprobe = probe
        out.append((f"FAISS IVF, 256 lists, {probe} probed", ivf, time.perf_counter() - t))
    for ef in (128, 512, 1024):
        t = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(dim, 32, ip)
        hnsw.hnsw.efConstruction = 200
        hnsw.add(items)
        hnsw.hnsw.efSearch = ef
        out.append((f"FAISS HNSW, M 32, efSearch {ef}", hnsw, time.perf_counter() - t))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ml32m.yaml")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--queries", type=int, default=2000)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    items, users = vectors(cfg)
    items = np.ascontiguousarray(items, dtype=np.float32)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(users), min(args.queries, len(users)), replace=False)
    queries = np.ascontiguousarray(users[pick], dtype=np.float32)
    faiss.omp_set_num_threads(1)
    built = indexes(items)
    exact = built[0][1].search(queries, args.k)[1]
    rows = []
    for name, index, build_s in built:
        index.search(queries[:50], args.k)  # warm up
        times, found = [], []
        for q, truth in zip(queries, exact, strict=True):
            t = time.perf_counter()
            got = index.search(q[None], args.k)[1][0]
            times.append((time.perf_counter() - t) * 1000)
            found.append(len(np.intersect1d(got, truth)) / args.k)
        p50, p95 = np.percentile(times, [50, 95])
        rows.append(
            {
                "index": name,
                "recall_of_exact": float(np.mean(found)),
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "build_seconds": build_s,
            }
        )
        print(rows[-1], flush=True)
    record = report.run_record(
        config_hash=cfg.hash(),
        window="val",
        k=args.k,
        n_items=len(items),
        n_queries=len(queries),
        dim=int(items.shape[1]),
        threads=1,
        results=rows,
    )
    out = cfg.results_dir / "val"
    io.write_json(out / "ann_benchmark.json", record)
    lines = [
        f"# Exact and approximate search over {len(items):,} two-tower movie vectors\n\n"
        f"Top {args.k}, {len(queries):,} users, one query at a time on one thread.\n\n"
        "| index | share of the exact top found | p50 | p95 | build |\n|---|---|---|---|---|\n"
    ]
    lines += [
        f"| {r['index']} | {r['recall_of_exact']:.4f} | {r['p50_ms']:.3f} ms "
        f"| {r['p95_ms']:.3f} ms | {r['build_seconds']:.1f} s |\n"
        for r in rows
    ]
    Path(out / "ann_benchmark.md").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
