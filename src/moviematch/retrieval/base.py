"""Shared retrieval plumbing: user histories, seen-item filtering and top-K selection.

Every retriever scores all items for a chunk of users as a dense ``(n_users, n_items)`` array.
Items a retriever cannot score are ``-inf``. The base class then removes every item the user rated
before the cutoff (seen-item filtering lives here, in one place) and keeps the top K.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

NO_ITEM = -1


@dataclass
class UserHistories:
    """Histories before the cutoff for a set of query users, as a CSR-like layout.

    Rows follow ``users``; within a row, events are in time order (oldest first).
    """

    users: np.ndarray  # (n,) user_idx
    indptr: np.ndarray  # (n + 1,)
    items: np.ndarray  # item_idx
    ratings: np.ndarray
    ts: np.ndarray

    @classmethod
    def from_frame(cls, history: pd.DataFrame, users: np.ndarray) -> UserHistories:
        """``history`` holds user_idx, item_idx, rating, ts for events before the cutoff."""
        users = np.asarray(users, dtype=np.int32)
        h = history[history["user_idx"].isin(users)].sort_values(
            ["user_idx", "ts", "item_idx"], kind="stable"
        )
        order = pd.Index(users)
        if not order.is_unique:
            raise ValueError("users must be unique")
        row = order.get_indexer(h["user_idx"].to_numpy())
        perm = np.argsort(row, kind="stable")
        counts = np.bincount(row, minlength=len(users))
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return cls(
            users=users,
            indptr=indptr,
            items=h["item_idx"].to_numpy(np.int32)[perm],
            ratings=h["rating"].to_numpy(np.float32)[perm],
            ts=h["ts"].to_numpy(np.int64)[perm],
        )

    def __len__(self) -> int:
        return len(self.users)

    def sizes(self) -> np.ndarray:
        return np.diff(self.indptr)

    def row(self, i: int) -> slice:
        return slice(int(self.indptr[i]), int(self.indptr[i + 1]))

    def subset(self, rows: np.ndarray) -> UserHistories:
        parts = [self.row(int(i)) for i in rows]
        sizes = np.array([s.stop - s.start for s in parts], dtype=np.int64)
        take = (
            np.concatenate([np.arange(s.start, s.stop) for s in parts])
            if parts
            else np.array([], int)
        )
        return UserHistories(
            users=self.users[rows],
            indptr=np.concatenate([[0], np.cumsum(sizes)]),
            items=self.items[take],
            ratings=self.ratings[take],
            ts=self.ts[take],
        )

    def truncate_recent(self, k: int) -> UserHistories:
        """Keep only each user's most recent ``k`` events (used by the low-history simulation)."""
        starts = np.maximum(self.indptr[:-1], self.indptr[1:] - k)
        sizes = self.indptr[1:] - starts
        take = np.concatenate(
            [np.arange(a, b) for a, b in zip(starts, self.indptr[1:], strict=True)]
        )
        return UserHistories(
            users=self.users.copy(),
            indptr=np.concatenate([[0], np.cumsum(sizes)]),
            items=self.items[take],
            ratings=self.ratings[take],
            ts=self.ts[take],
        )

    def seen_matrix(self, n_items: int) -> sp.csr_matrix:
        data = np.ones(len(self.items), dtype=np.bool_)
        return sp.csr_matrix((data, self.items, self.indptr), shape=(len(self), n_items))


@dataclass
class Recommendations:
    users: np.ndarray  # (n,) user_idx
    items: np.ndarray  # (n, k) item_idx, NO_ITEM where fewer than k items could be scored
    scores: np.ndarray  # (n, k) float32, -inf for padding


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k per row in descending score order; ties break on the lower item index."""
    n, m = scores.shape
    k_eff = min(k, m)
    part = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.lexsort((part, -part_scores), axis=1)
    idx = np.take_along_axis(part, order, axis=1)
    val = np.take_along_axis(part_scores, order, axis=1)
    idx = np.where(np.isfinite(val), idx, NO_ITEM)
    if k_eff < k:
        idx = np.pad(idx, ((0, 0), (0, k - k_eff)), constant_values=NO_ITEM)
        val = np.pad(val, ((0, 0), (0, k - k_eff)), constant_values=-np.inf)
    return idx.astype(np.int32), val.astype(np.float32)


class Retriever(ABC):
    """Fit on events before a cutoff, then score items for users at that cutoff."""

    name: str = "retriever"

    def __init__(self, n_items: int, chunk_size: int = 512) -> None:
        self.n_items = n_items
        self.chunk_size = chunk_size

    @abstractmethod
    def fit(self, train: pd.DataFrame, t_c: int) -> Retriever:
        """``train`` holds every rating with ``ts < t_c`` (user_idx, item_idx, rating, ts)."""

    @abstractmethod
    def score(self, histories: UserHistories) -> np.ndarray:
        """Dense float32 scores of shape (len(histories), n_items); -inf where unscorable."""

    def recommend(self, histories: UserHistories, k: int) -> Recommendations:
        items_out, scores_out = [], []
        for start in range(0, len(histories), self.chunk_size):
            rows = np.arange(start, min(start + self.chunk_size, len(histories)))
            chunk = histories.subset(rows)
            scores = self.score(chunk).astype(np.float32, copy=False)
            remove_seen(scores, chunk)
            idx, val = top_k(scores, k)
            items_out.append(idx)
            scores_out.append(val)
        if not items_out:
            empty = np.empty((0, k))
            return Recommendations(
                histories.users, empty.astype(np.int32), empty.astype(np.float32)
            )
        return Recommendations(histories.users, np.vstack(items_out), np.vstack(scores_out))


def remove_seen(scores: np.ndarray, histories: UserHistories) -> None:
    """Set the score of every item rated before the cutoff to -inf, in place."""
    rows = np.repeat(np.arange(len(histories)), histories.sizes())
    scores[rows, histories.items] = -np.inf


class Backfill(Retriever):
    """Rank the primary retriever's items first, then fill the rest from a fallback (popularity).

    Users with no history, or with fewer scorable items than K, still get a full list.
    """

    def __init__(self, primary: Retriever, fallback: Retriever) -> None:
        super().__init__(primary.n_items, primary.chunk_size)
        self.primary, self.fallback = primary, fallback
        self.name = f"{primary.name}+{fallback.name}_backfill"

    def fit(self, train: pd.DataFrame, t_c: int) -> Backfill:
        self.primary.fit(train, t_c)
        self.fallback.fit(train, t_c)
        return self

    def score(self, histories: UserHistories) -> np.ndarray:
        p = self.primary.score(histories)
        f = self.fallback.score(histories)
        finite_f = f[np.isfinite(f)]
        f_max = float(finite_f.max()) if finite_f.size else 0.0
        finite_p = np.isfinite(p)
        p_min = float(p[finite_p].min()) if finite_p.any() else 0.0
        # Shift primary scores above every fallback score; keep fallback order below them.
        return np.where(finite_p, p - p_min + f_max + 1.0, f).astype(np.float32)
