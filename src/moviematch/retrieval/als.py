"""Matrix factorization retrieval with Spark ALS (local mode), explicit or implicit.

Training runs in Spark on ratings with ``ts < t_c`` only. After training, the item factors are
copied to NumPy and Spark's user factors are thrown away: every user vector is recomputed from the
history passed to :meth:`ALS.score` ("fold-in"). That keeps the model honest under the Phase 1
protocol, because a user's vector can only use the history the evaluation hands it. The simulated
low-history runs therefore see a vector built from the last ``k`` ratings, not from the full
history Spark trained on. Fold-in is also what serving does for a user whose history has changed.

The fold-in solves the same normal equations as Spark's last half-iteration, which updates the
user factors from the final item factors, so for a user's full training history it reproduces
Spark's own user vector (checked in ``tests/test_als.py``):

* explicit: ``(Y_u^T Y_u + lambda * n_u * I) x = Y_u^T r_u``, ``n_u`` = ratings of the user;
* implicit (Hu, Koren and Volinsky 2008, with Spark's handling of negative values):
  ``(Y^T Y + sum_i c1_i y_i y_i^T + lambda * n_u^+ * I) x = sum_{r_i > 0} (1 + c1_i) y_i`` with
  ``c1_i = alpha * |r_i|`` and ``n_u^+`` the number of positive values.

Signals turn star ratings into the values ALS trains on:

* ``rating``: the star rating itself (explicit ALS);
* ``binary``: every rating counts as 1, a "watched" signal that ignores the stars;
* ``weighted``: the star rating as a confidence weight (5 stars = more confident than 1);
* ``liked``: 1 for ratings at or above ``like_threshold``, other ratings dropped;
* ``centered``: ``rating - center``; positive means liked, negative means disliked (Spark keeps a
  confidence for negatives but a preference of 0), zero is dropped.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from moviematch.retrieval.base import Retriever, UserHistories

log = logging.getLogger(__name__)

SIGNALS = ("rating", "binary", "weighted", "liked", "centered")


def signal_values(
    ratings: np.ndarray, signal: str, like_threshold: float = 4.0, center: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(keep_mask, values)`` for star ratings under the given signal."""
    r = np.asarray(ratings, dtype=np.float32)
    if signal == "rating" or signal == "weighted":
        return np.ones(len(r), dtype=bool), r
    if signal == "binary":
        return np.ones(len(r), dtype=bool), np.ones(len(r), dtype=np.float32)
    if signal == "liked":
        keep = r >= like_threshold
        return keep, np.ones(int(keep.sum()), dtype=np.float32)
    if signal == "centered":
        v = r - np.float32(center)
        keep = v != 0
        return keep, v[keep]
    raise ValueError(f"unknown ALS signal {signal!r}; expected one of {SIGNALS}")


class ALS(Retriever):
    """Spark ``pyspark.ml.recommendation.ALS`` trained in local mode, scored with fold-in."""

    def __init__(
        self,
        n_items: int,
        name: str | None = None,
        implicit: bool = True,
        signal: str = "binary",
        rank: int = 64,
        max_iter: int = 10,
        reg_param: float = 0.05,
        alpha: float = 10.0,
        like_threshold: float = 4.0,
        center: float = 3.0,
        num_blocks: int = 8,
        min_item_support: int = 1,
        seed: int = 0,
        chunk_size: int = 512,
        spark_conf: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(n_items, chunk_size)
        if signal not in SIGNALS:
            raise ValueError(f"unknown ALS signal {signal!r}; expected one of {SIGNALS}")
        if not implicit and signal != "rating":
            raise ValueError("explicit ALS trains on the star rating; use signal: rating")
        self.name = name or f"als_{'implicit' if implicit else 'explicit'}_{signal}"
        self.implicit, self.signal = implicit, signal
        self.rank, self.max_iter, self.reg_param, self.alpha = rank, max_iter, reg_param, alpha
        self.like_threshold, self.center = like_threshold, center
        self.num_blocks, self.min_item_support, self.seed = num_blocks, min_item_support, seed
        self.spark_conf = dict(spark_conf or {})
        self.item_factors = np.zeros((n_items, rank), dtype=np.float32)
        self.has_factor = np.zeros(n_items, dtype=bool)
        self.scorable = np.zeros(n_items, dtype=bool)
        self.spark_user_factors: dict[int, np.ndarray] = {}
        self.yty = np.zeros((rank, rank), dtype=np.float64)

    # ---- training --------------------------------------------------------------------
    def params(self) -> dict[str, Any]:
        return {
            "implicit": self.implicit,
            "signal": self.signal,
            "rank": self.rank,
            "max_iter": self.max_iter,
            "reg_param": self.reg_param,
            "alpha": self.alpha if self.implicit else None,
            "num_blocks": self.num_blocks,
            "min_item_support": self.min_item_support,
            "seed": self.seed,
        }

    def fit(self, train: pd.DataFrame, t_c: int, keep_user_factors: bool = False) -> ALS:
        from pyspark.ml.recommendation import ALS as SparkALS

        from moviematch.spark import get_spark

        if len(train) and int(train["ts"].max()) >= t_c:
            raise ValueError("ALS training data contains events at or after the cutoff")
        keep, values = signal_values(
            train["rating"].to_numpy(np.float32), self.signal, self.like_threshold, self.center
        )
        users = train["user_idx"].to_numpy(np.int32)[keep]
        items = train["item_idx"].to_numpy(np.int32)[keep]
        support = np.bincount(train["item_idx"].to_numpy(np.int64), minlength=self.n_items)

        spark = get_spark(self.spark_conf)
        with tempfile.TemporaryDirectory(prefix="moviematch-als-") as tmp:
            path = Path(tmp) / "train.parquet"
            pq.write_table(
                pa.table({"user": users, "item": items, "value": values.astype(np.float32)}),
                path,
            )
            spark.sparkContext.setCheckpointDir(str(Path(tmp) / "checkpoints"))
            df = spark.read.parquet(str(path))
            als = SparkALS(
                rank=self.rank,
                maxIter=self.max_iter,
                regParam=self.reg_param,
                implicitPrefs=self.implicit,
                alpha=self.alpha,
                userCol="user",
                itemCol="item",
                ratingCol="value",
                numUserBlocks=self.num_blocks,
                numItemBlocks=self.num_blocks,
                nonnegative=False,
                checkpointInterval=5,
                seed=self.seed,
            )
            model = als.fit(df)
            item_pdf = model.itemFactors.toPandas()
            user_pdf = model.userFactors.toPandas() if keep_user_factors else None

        self.item_factors = np.zeros((self.n_items, self.rank), dtype=np.float32)
        self.has_factor = np.zeros(self.n_items, dtype=bool)
        ids = item_pdf["id"].to_numpy(np.int64)
        self.item_factors[ids] = np.array(item_pdf["features"].tolist()).astype(np.float32)
        self.has_factor[ids] = True
        y = self.item_factors[self.has_factor].astype(np.float64)
        self.yty = y.T @ y
        self.scorable = self.has_factor & (support >= self.min_item_support)
        if user_pdf is not None:
            self.spark_user_factors = {
                int(u): np.asarray(f, dtype=np.float32)
                for u, f in zip(user_pdf["id"], user_pdf["features"], strict=True)
            }
        log.info("%s: %d training values, %d items with factors", self.name, len(values), ids.size)
        return self

    # ---- fold-in and scoring ---------------------------------------------------------
    def user_vectors(self, histories: UserHistories) -> tuple[np.ndarray, np.ndarray]:
        """Fold-in user vectors from the given histories; ``ok`` marks users with a vector."""
        n = len(histories)
        x = np.zeros((n, self.rank), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        eye = np.eye(self.rank)
        for i in range(n):
            sl = histories.row(i)
            items = histories.items[sl]
            keep, values = signal_values(
                histories.ratings[sl], self.signal, self.like_threshold, self.center
            )
            items = items[keep]
            has = self.has_factor[items]
            items, values = items[has], values[has].astype(np.float64)
            if not len(items):
                continue
            y = self.item_factors[items].astype(np.float64)
            if self.implicit:
                c1 = self.alpha * np.abs(values)
                pos = values > 0
                n_pos = int(pos.sum())
                if n_pos == 0:
                    continue
                a = self.yty + (y * c1[:, None]).T @ y + self.reg_param * n_pos * eye
                b = ((1.0 + c1[pos])[:, None] * y[pos]).sum(axis=0)
            else:
                a = y.T @ y + self.reg_param * len(values) * eye
                b = y.T @ values
            x[i] = np.linalg.solve(a, b)
            ok[i] = True
        return x, ok

    def score(self, histories: UserHistories) -> np.ndarray:
        x, ok = self.user_vectors(histories)
        scores = x @ self.item_factors.T
        scores[:, ~self.scorable] = -np.inf
        scores[~ok] = -np.inf
        return scores.astype(np.float32, copy=False)
