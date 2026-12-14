"""Closed-loop load test for a running API.

    uv run python scripts/load_test.py --label 1-worker --out results/ml32m/serving

Each of ``c`` client threads sends its next request as soon as the last one returns. 80% of the
requests ask for a demo user and 20% send 5 to 50 random ratings. Latency is measured at the
client, which shares the machine with the server, so these are local numbers and not a capacity
claim. Any response other than 200 counts as an error.
"""

from __future__ import annotations

import argparse
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from moviematch import io
from moviematch.eval import report


def make_bodies(client: httpx.Client, n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    users = [u["user_id"] for u in client.get("/users").json()]
    movies = sorted(
        {
            m["movie_id"]
            for word in ("the", "a", "of", "love", "man", "2010", "1999")
            for m in client.get("/movies/search", params={"q": word, "limit": 50}).json()
        }
    )
    bodies: list[dict[str, Any]] = []
    for _ in range(n):
        if rng.random() < 0.8:
            bodies.append({"user_id": rng.choice(users)})
        else:
            rated = rng.sample(movies, min(rng.randint(5, 50), len(movies)))
            bodies.append(
                {"ratings": [{"movie_id": m, "rating": rng.randint(1, 10) / 2} for m in rated]}
            )
    return bodies


def run_level(url: str, bodies: list[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    latencies: list[float] = []
    errors = 0
    lock = threading.Lock()
    todo = iter(bodies)

    def worker() -> None:
        nonlocal errors
        with httpx.Client(base_url=url, timeout=60) as client:
            while True:
                with lock:
                    body = next(todo, None)
                if body is None:
                    return
                t = time.perf_counter()
                try:
                    ok = client.post("/recommendations", json=body).status_code == 200
                except httpx.HTTPError:
                    ok = False
                ms = (time.perf_counter() - t) * 1000
                with lock:
                    latencies.append(ms)
                    errors += not ok

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seconds = time.perf_counter() - t0
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return {
        "concurrency": concurrency,
        "requests": len(latencies),
        "errors": errors,
        "requests_per_second": round(len(latencies) / seconds, 1),
        "latency_ms": {"p50": round(p50, 1), "p95": round(p95, 1), "p99": round(p99, 1)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=1000, help="per concurrency level")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--label", required=True, help="how the server was run, e.g. 1-worker")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=60) as client:
        health = client.get("/health").raise_for_status().json()
        bodies = make_bodies(client, args.requests, seed=0)
        warm_up = make_bodies(client, 50, seed=1)
    run_level(args.url, warm_up, 4)
    levels = [run_level(args.url, bodies, c) for c in args.concurrency]
    record = report.run_record(label=args.label, server=health, levels=levels)
    io.write_json(args.out / f"load_test_{args.label}.json", record)
    print("| clients | requests | errors | requests/s | p50 ms | p95 ms | p99 ms |")
    print("|---|---|---|---|---|---|---|")
    for r in levels:
        ms = r["latency_ms"]
        print(
            f"| {r['concurrency']} | {r['requests']} | {r['errors']} "
            f"| {r['requests_per_second']} | {ms['p50']} | {ms['p95']} | {ms['p99']} |"
        )
    return 1 if any(r["errors"] for r in levels) else 0


if __name__ == "__main__":
    sys.exit(main())
