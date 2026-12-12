"""Popularity baselines.

* ``count``   - number of ratings at or above ``like_threshold`` before the cutoff.
* ``window``  - the same count restricted to the last ``window_days`` before the cutoff.
* ``decayed`` - each liked rating weighted by ``0.5 ** (age_days / half_life_days)``.

The score is the same for every user; only seen-item filtering makes lists personal.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from moviematch.retrieval.base import Retriever, UserHistories

DAY = 86_400


class Popularity(Retriever):
    def __init__(
        self,
        n_items: int,
        variant: str = "count",
        like_threshold: float = 4.0,
        window_days: float = 365.0,
        half_life_days: float = 90.0,
        name: str | None = None,
        chunk_size: int = 512,
    ) -> None:
        super().__init__(n_items, chunk_size)
        if variant not in {"count", "window", "decayed"}:
            raise ValueError(f"unknown popularity variant {variant!r}")
        self.variant = variant
        self.like_threshold = like_threshold
        self.window_days = window_days
        self.half_life_days = half_life_days
        self.name = name or f"popularity_{variant}"
        self.item_scores = np.full(n_items, -np.inf, dtype=np.float32)

    def fit(self, train: pd.DataFrame, t_c: int) -> Popularity:
        if len(train) and int(train["ts"].max()) >= t_c:
            raise ValueError("training data contains events at or after the cutoff")
        liked = train[train["rating"] >= self.like_threshold]
        age_days = (t_c - liked["ts"].to_numpy(np.int64)) / DAY
        if self.variant == "count":
            weight = np.ones(len(liked))
        elif self.variant == "window":
            weight = (age_days <= self.window_days).astype(float)
        else:
            weight = np.exp(-math.log(2.0) * age_days / self.half_life_days)
        scores = np.bincount(
            liked["item_idx"].to_numpy(np.int64), weights=weight, minlength=self.n_items
        ).astype(np.float32)
        # Items with no positive signal at the cutoff are not recommendable by popularity.
        self.item_scores = np.where(scores > 0, scores, -np.inf).astype(np.float32)
        return self

    def score(self, histories: UserHistories) -> np.ndarray:
        return np.broadcast_to(self.item_scores, (len(histories), self.n_items)).copy()
