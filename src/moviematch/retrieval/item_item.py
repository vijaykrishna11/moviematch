"""Item-item collaborative filtering (cosine on co-rating counts).

Fit: build a binary user x item matrix from ratings before the cutoff (``signal="all"`` uses every
rating, ``signal="liked"`` only ratings at or above ``like_threshold``), keep each user's most
recent ``max_items_per_user`` events so a few very heavy raters do not dominate, and compute

    sim(i, j) = co(i, j) / (sqrt(n_i * n_j) + shrinkage)

keeping the top ``neighbors`` per item among items with at least ``min_item_support`` ratings.

Score: sum the neighbor rows of the user's most recent ``profile_size`` items rated at or above
``profile_min_rating``. Items no neighbor reaches stay ``-inf`` (use ``Backfill`` to fill them).

This runs in SciPy on one machine. The cost of the co-occurrence product grows with the sum of
squared per-user counts, which ``max_items_per_user`` bounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviematch.retrieval.base import Retriever, UserHistories


class ItemItem(Retriever):
    def __init__(
        self,
        n_items: int,
        signal: str = "all",
        like_threshold: float = 4.0,
        neighbors: int = 100,
        shrinkage: float = 10.0,
        min_item_support: int = 5,
        max_items_per_user: int = 1000,
        profile_size: int = 50,
        profile_min_rating: float = 3.5,
        item_chunk: int = 256,
        name: str | None = None,
        chunk_size: int = 512,
    ) -> None:
        super().__init__(n_items, chunk_size)
        if signal not in {"all", "liked"}:
            raise ValueError(f"unknown item-item signal {signal!r}")
        self.signal = signal
        self.like_threshold = like_threshold
        self.neighbors = neighbors
        self.shrinkage = shrinkage
        self.min_item_support = min_item_support
        self.max_items_per_user = max_items_per_user
        self.profile_size = profile_size
        self.profile_min_rating = profile_min_rating
        self.item_chunk = item_chunk
        self.name = name or f"item_item_{signal}"
        self.sim: sp.csr_matrix = sp.csr_matrix((n_items, n_items), dtype=np.float32)

    # ---- fit --------------------------------------------------------------------------
    def _interaction_matrix(self, train: pd.DataFrame) -> sp.csr_matrix:
        df = train
        if self.signal == "liked":
            df = df[df["rating"] >= self.like_threshold]
        # most recent events per user (train is sorted by user, ts)
        df = df.groupby("user_idx", sort=False).tail(self.max_items_per_user)
        users = df["user_idx"].to_numpy(np.int64)
        n_users = int(users.max()) + 1 if len(users) else 0
        x = sp.csr_matrix(
            (np.ones(len(df), dtype=np.float32), (users, df["item_idx"].to_numpy(np.int64))),
            shape=(n_users, self.n_items),
        )
        x.data[:] = 1.0  # binary even if a pair appeared twice
        return x

    def fit(self, train: pd.DataFrame, t_c: int) -> ItemItem:
        if len(train) and int(train["ts"].max()) >= t_c:
            raise ValueError("training data contains events at or after the cutoff")
        x = self._interaction_matrix(train)
        support = np.asarray(x.sum(axis=0)).ravel()
        eligible = support >= self.min_item_support
        x = x[:, eligible] if eligible.any() else x[:, :0]
        cols = np.flatnonzero(eligible)  # local -> global item_idx
        n_local = len(cols)
        norms = np.sqrt(support[eligible]).astype(np.float32)
        xt = x.T.tocsr()
        x_csc = x.tocsc()

        rows_out, cols_out, vals_out = [], [], []
        k = min(self.neighbors, max(n_local - 1, 0))
        for start in range(0, n_local, self.item_chunk):
            stop = min(start + self.item_chunk, n_local)
            co = (xt[start:stop] @ x_csc).toarray().astype(np.float32)  # co-rating counts
            sim = co / (np.outer(norms[start:stop], norms) + np.float32(self.shrinkage))
            sim[np.arange(stop - start), np.arange(start, stop)] = 0.0  # no self-similarity
            if k == 0:
                continue
            top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            top_vals = np.take_along_axis(sim, top, axis=1)
            keep = top_vals > 0
            r = np.repeat(np.arange(start, stop), k).reshape(-1, k)
            rows_out.append(cols[r[keep]])
            cols_out.append(cols[top[keep]])
            vals_out.append(top_vals[keep].astype(np.float32))
        if rows_out:
            self.sim = sp.csr_matrix(
                (np.concatenate(vals_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
                shape=(self.n_items, self.n_items),
            )
        else:
            self.sim = sp.csr_matrix((self.n_items, self.n_items), dtype=np.float32)
        return self

    # ---- score ------------------------------------------------------------------------
    def profile_matrix(self, histories: UserHistories) -> sp.csr_matrix:
        """Rows: users; columns: their recent well-rated items (weight 1)."""
        rows, items = [], []
        for i in range(len(histories)):
            sl = histories.row(i)
            it = histories.items[sl][histories.ratings[sl] >= self.profile_min_rating]
            it = it[-self.profile_size :]
            rows.append(np.full(len(it), i))
            items.append(it)
        r = np.concatenate(rows) if rows else np.array([], dtype=int)
        c = np.concatenate(items) if items else np.array([], dtype=int)
        return sp.csr_matrix(
            (np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(histories), self.n_items)
        )

    def score(self, histories: UserHistories) -> np.ndarray:
        s = (self.profile_matrix(histories) @ self.sim).toarray().astype(np.float32)
        s[s <= 0] = -np.inf
        return s

    def neighbors_of(self, item_idx: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        row = self.sim.getrow(item_idx)
        order = np.argsort(-row.data)[:k]
        return row.indices[order], row.data[order]
