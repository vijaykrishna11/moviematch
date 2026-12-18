"""Timing and accuracy helpers shared by the GPU run and the Triton benchmark."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def time_calls(
    fn: Callable[[], Any],
    sync: Callable[[], None],
    min_iters: int = 30,
    max_iters: int = 500,
    budget_s: float = 2.0,
    warmup: int = 10,
) -> dict[str, float]:
    """Wall time of ``fn(); sync()``, one call at a time, after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
        sync()
    times: list[float] = []
    start = time.perf_counter()
    while len(times) < max_iters and (
        len(times) < min_iters or time.perf_counter() - start < budget_s
    ):
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    ms = np.array(times) * 1e3
    return {
        "iters": len(times),
        "p50_ms": float(np.percentile(ms, 50)),
        "p90_ms": float(np.percentile(ms, 90)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
    }


def overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Mean share of ``b``'s top k that is also in ``a``'s top k (rows are ranked id lists)."""
    return float(
        np.mean(
            [
                len(np.intersect1d(x[:k], y[:k], assume_unique=True)) / k
                for x, y in zip(a, b, strict=True)
            ]
        )
    )


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
