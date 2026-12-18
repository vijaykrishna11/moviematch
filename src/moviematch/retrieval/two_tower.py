"""Two-tower neural retrieval in PyTorch, on the CPU (Phase 5). Needs the ``stretch`` group.

The item tower turns a movie's id, genres and release year into a unit vector. The user tower
turns the user's most recent ratings into a vector: the average embedding of what they rated above
3 stars, the average of what they rated below, and the history length. The score is their dot
product, scaled, plus a per-movie bias that can carry popularity.

Training examples are liked ratings before the cutoff. Each example's user vector sees only the
ratings that user made before it, so the model learns to predict forward, as it is used. The loss
is a softmax over the other movies in the batch, corrected for how often each movie is sampled.
Users without a usable history get no scores.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from moviematch.ranking.features import genre_matrix
from moviematch.retrieval.base import Retriever, UserHistories

log = logging.getLogger(__name__)
DAY = 86_400
NEUTRAL = 3.0  # stars


class Towers(nn.Module):
    def __init__(self, features: torch.Tensor, dim: int) -> None:
        super().__init__()
        n = len(features)
        self.features: torch.Tensor
        self.register_buffer("features", features)
        self.history_emb = nn.EmbeddingBag(n, dim, mode="sum")
        self.item_emb = nn.Embedding(n, dim)
        self.item_side = nn.Linear(features.shape[1], dim)
        self.item_bias = nn.Embedding(n, 1)
        self.user = nn.Sequential(
            nn.Linear(2 * dim + 1, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim)
        )
        self.log_scale = nn.Parameter(torch.tensor(2.5))
        nn.init.normal_(self.history_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.zeros_(self.item_bias.weight)

    def items(self, idx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_emb(idx) + self.item_side(self.features[idx]), dim=1)

    def users(self, items: torch.Tensor, stars: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``items``, ``stars`` and ``mask`` are (batch, history); masked entries are ignored."""
        centered = torch.where(mask, stars - NEUTRAL, 0.0)
        parts = []
        for weight in (centered.clamp(min=0), (-centered).clamp(min=0)):
            weight = weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
            parts.append(self.history_emb(items, per_sample_weights=weight))
        parts.append(torch.log1p(mask.sum(dim=1, keepdim=True).float()) / 4)
        return F.normalize(self.user(torch.cat(parts, dim=1)), dim=1)

    def scale(self) -> torch.Tensor:
        return self.log_scale.clamp(max=4.0).exp()


class TwoTower(Retriever):
    def __init__(
        self,
        n_items: int,
        movies: pd.DataFrame,
        dim: int = 64,
        history: int = 50,
        max_age_days: int = 1825,
        like_threshold: float = 4.0,
        min_item_support: int = 10,
        epochs: int = 3,
        batch_size: int = 2048,
        max_examples: int = 4_000_000,
        lr: float = 0.002,
        seed: int = 0,
        name: str | None = None,
        chunk_size: int = 512,
        device: str = "cpu",
    ) -> None:
        super().__init__(n_items, chunk_size)
        self.movies = movies
        self.dim, self.history = dim, history
        self.max_age_days, self.like_threshold = max_age_days, like_threshold
        self.min_item_support = min_item_support
        self.epochs, self.batch_size, self.max_examples = epochs, batch_size, max_examples
        self.lr, self.seed = lr, seed
        self.device = torch.device(device)  # where to fit and score; not a model setting
        self.name = name or "two_tower"
        self.items = np.array([], dtype=np.int64)  # local -> global item_idx
        self.local = np.full(n_items, -1, dtype=np.int64)
        self.item_vectors = np.zeros((0, dim + 1), dtype=np.float32)
        self.n_examples = 0
        self.losses: list[float] = []

    def params(self) -> dict[str, Any]:
        keys: tuple[str, ...] = (
            "dim",
            "history",
            "max_age_days",
            "like_threshold",
            "min_item_support",
            "epochs",
        )
        keys += ("batch_size", "max_examples", "lr", "seed")
        return {k: getattr(self, k) for k in keys} | {"n_examples": self.n_examples}

    # ---- fit --------------------------------------------------------------------------
    def _side_features(self) -> np.ndarray:
        year = np.full(self.n_items, np.nan)
        year[self.movies["item_idx"].to_numpy()] = self.movies["release_year"].to_numpy(np.float64)
        scaled = np.where(np.isfinite(year), (year - 2000) / 20, 0.0)
        side = [genre_matrix(self.movies, self.n_items), scaled[:, None], scaled[:, None] ** 2]
        return np.hstack(side).astype(np.float32)

    def _window(
        self, ends: np.ndarray, starts: np.ndarray, items: np.ndarray, stars: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The last ``history`` ratings in positions [start, end) of each row."""
        pos = ends[:, None] - np.arange(1, self.history + 1)
        mask = pos >= starts[:, None]
        pos = np.where(mask, pos, 0)
        idx = items[pos] if len(items) else np.zeros_like(pos)
        mask &= idx >= 0  # movies with too few ratings have no embedding
        got = stars[pos] if len(stars) else np.zeros(pos.shape, dtype=np.float32)
        return (
            torch.from_numpy(np.where(mask, idx, 0)),
            torch.from_numpy(got),
            torch.from_numpy(mask),
        )

    def fit(self, train: pd.DataFrame, t_c: int) -> TwoTower:
        if len(train) and int(train["ts"].max()) >= t_c:
            raise ValueError("training data contains events at or after the cutoff")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        item = train["item_idx"].to_numpy(np.int64)
        support = np.bincount(item, minlength=self.n_items)
        self.items = np.flatnonzero(support >= self.min_item_support)
        self.local = np.full(self.n_items, -1, dtype=np.int64)
        self.local[self.items] = np.arange(len(self.items))
        local = self.local[item]
        stars = train["rating"].to_numpy(np.float32)
        user = train["user_idx"].to_numpy()
        first = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])  # train is sorted by user, time
        start = np.repeat(first, np.diff(np.r_[first, len(user)]))
        recent = train["ts"].to_numpy(np.int64) >= t_c - self.max_age_days * DAY
        use = recent & (stars >= self.like_threshold) & (local >= 0)
        examples = np.flatnonzero(use & (np.arange(len(user)) > start))
        if len(examples) > self.max_examples:
            examples = np.sort(rng.choice(examples, self.max_examples, replace=False))
        self.n_examples = len(examples)
        freq = np.bincount(local[examples], minlength=len(self.items)) / max(len(examples), 1)
        log_q = torch.from_numpy(np.log(np.maximum(freq, 1e-12)).astype(np.float32))
        log_q = log_q.to(self.device)

        side = torch.from_numpy(self._side_features()[self.items])
        self.net = Towers(side, self.dim).to(self.device)
        steps = self.epochs * max(len(examples) // self.batch_size, 1)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=steps + 1, pct_start=0.1
        )
        self.losses = []
        for epoch in range(self.epochs):
            t, total, n = time.perf_counter(), 0.0, 0
            order = rng.permutation(examples)
            for b in range(max(len(examples) // self.batch_size, 1)):
                rows = order[b * self.batch_size : (b + 1) * self.batch_size]
                target = torch.from_numpy(local[rows]).to(self.device)
                window = self._window(rows, start[rows], local, stars)
                u = self.net.users(*(t.to(self.device) for t in window))
                logits = self.net.scale() * u @ self.net.items(target).T
                logits = logits + self.net.item_bias(target).T - log_q[target]
                same = target[:, None] == target[None, :]
                same.fill_diagonal_(False)  # another copy of the right answer is not a negative
                labels = torch.arange(len(rows), device=self.device)
                loss = F.cross_entropy(logits.masked_fill(same, -1e9), labels)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total, n = total + loss.item(), n + 1
            self.losses.append(total / n)
            log.info("epoch %d: loss %.4f, %.0fs", epoch, total / n, time.perf_counter() - t)
        with torch.no_grad():
            vec = self.net.items(torch.arange(len(self.items), device=self.device))
            vec = vec * self.net.scale()
            out = torch.cat([vec, self.net.item_bias.weight], dim=1)
            self.item_vectors = out.cpu().numpy()
        return self

    # ---- score ------------------------------------------------------------------------
    def user_vectors(self, histories: UserHistories) -> np.ndarray:
        """One vector per user; its dot product with ``item_vectors`` is the score."""
        with torch.no_grad():
            window = self._window(
                histories.indptr[1:],
                histories.indptr[:-1],
                self.local[histories.items],
                histories.ratings,
            )
            u = self.net.users(*(t.to(self.device) for t in window)).cpu().numpy()
        return np.hstack([u, np.ones((len(u), 1), dtype=np.float32)])

    def score(self, histories: UserHistories) -> np.ndarray:
        out = np.full((len(histories), self.n_items), -np.inf, dtype=np.float32)
        out[:, self.items] = self.user_vectors(histories) @ self.item_vectors.T
        rows = np.repeat(np.arange(len(histories)), histories.sizes())
        known = np.bincount(
            rows, weights=self.local[histories.items] >= 0, minlength=len(histories)
        )
        out[known == 0] = -np.inf
        return out
