"""Ranking metrics with explicit denominators.

All accuracy metrics are computed per user from a ``hits`` matrix (``hits[u, r]`` is True when
the item at rank ``r`` of user ``u``'s list is one of their relevant held-out items) and the
number of relevant items ``n_rel[u]``, then macro-averaged over users.

* Recall@K    = |relevant in top K| / |relevant|
* HitRate@K   = 1 if any relevant item is in the top K
* NDCG@K      = DCG@K / IDCG@K with binary gains; IDCG uses min(|relevant|, K) ideal hits
* MAP@K       = sum over hit ranks r <= K of Precision@r, divided by min(|relevant|, K)

Beyond-accuracy metrics (computed on the top 10 unless stated):

* catalog coverage = distinct recommended items / items with any rating before the cutoff
* intra-list diversity = mean pairwise (1 - Jaccard of genre sets) within a list
* novelty = mean of -log2(p_i) with p_i = (raters of i before the cutoff + 1) / (users + 1)
* Gini = Gini coefficient of how often each catalog item is recommended (1 = concentrated)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from moviematch.retrieval.base import NO_ITEM


def hits_matrix(rec_items: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """``relevant`` is (n_users, n_items) boolean; rows align with ``rec_items``."""
    n, k = rec_items.shape
    if n == 0:
        return np.zeros((0, k), dtype=bool)
    n_items = relevant.shape[1]
    padded = sp.hstack([relevant, sp.csr_matrix((n, 1), dtype=relevant.dtype)]).tocsr()
    cols = np.where(rec_items == NO_ITEM, n_items, rec_items)
    rows = np.repeat(np.arange(n), k).reshape(n, k)
    return np.asarray(padded[rows.ravel(), cols.ravel()]).reshape(n, k).astype(bool)


def _discounts(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2))


def recall_at_k(hits: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    return hits[:, :k].sum(axis=1) / np.maximum(n_rel, 1)


def hit_rate_at_k(hits: np.ndarray, k: int) -> np.ndarray:
    return hits[:, :k].any(axis=1).astype(float)


def ndcg_at_k(hits: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    disc = _discounts(k)
    dcg = (hits[:, :k] * disc[: hits[:, :k].shape[1]]).sum(axis=1)
    ideal_cum = np.concatenate([[0.0], np.cumsum(disc)])
    idcg = ideal_cum[np.minimum(n_rel, k)]
    return np.divide(dcg, idcg, out=np.zeros_like(dcg, dtype=float), where=idcg > 0)


def map_at_k(hits: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    h = hits[:, :k].astype(float)
    precision = np.cumsum(h, axis=1) / np.arange(1, h.shape[1] + 1)
    denom = np.minimum(n_rel, k)
    return np.divide((precision * h).sum(axis=1), denom, out=np.zeros(len(h)), where=denom > 0)


def catalog_coverage(rec_items: np.ndarray, n_catalog: int) -> float:
    items = rec_items[rec_items != NO_ITEM]
    return float(len(np.unique(items)) / n_catalog) if n_catalog else 0.0


def intra_list_diversity(rec_items: np.ndarray, genre_matrix: np.ndarray) -> np.ndarray:
    """Per-user mean pairwise genre-Jaccard distance. ``genre_matrix`` is (n_items, n_genres)."""
    n, k = rec_items.shape
    if k < 2 or n == 0:
        return np.zeros(n)
    g = genre_matrix.astype(np.float32)
    valid = rec_items != NO_ITEM
    lists = g[np.where(valid, rec_items, 0)] * valid[..., None]  # (n, k, n_genres)
    inter = np.einsum("nig,njg->nij", lists, lists)
    size = lists.sum(axis=2)
    union = size[:, :, None] + size[:, None, :] - inter
    jacc = np.divide(inter, union, out=np.ones_like(inter), where=union > 0)
    dist = 1.0 - jacc
    pair = valid[:, :, None] & valid[:, None, :]
    iu = np.triu(np.ones((k, k), dtype=bool), 1)
    mask = pair & iu
    total = (dist * mask).sum(axis=(1, 2))
    count = mask.sum(axis=(1, 2))
    return np.divide(total, count, out=np.zeros(n), where=count > 0)


def novelty(rec_items: np.ndarray, raters: np.ndarray, n_users: int) -> np.ndarray:
    """Per-user mean self-information of recommended items, using popularity before the cutoff."""
    p = (raters.astype(float) + 1.0) / (n_users + 1.0)
    info = -np.log2(p)
    valid = rec_items != NO_ITEM
    vals = np.where(valid, info[np.where(valid, rec_items, 0)], 0.0)
    cnt = valid.sum(axis=1)
    return np.divide(vals.sum(axis=1), cnt, out=np.zeros(len(vals)), where=cnt > 0)


def gini(rec_items: np.ndarray, catalog: np.ndarray) -> float:
    """Gini of recommendation counts over ``catalog`` item indices (zeros included)."""
    if len(catalog) == 0:
        return 0.0
    items = rec_items[rec_items != NO_ITEM]
    counts = np.bincount(items, minlength=int(catalog.max()) + 1)[catalog].astype(float)
    if counts.sum() == 0:
        return 0.0
    x = np.sort(counts)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 500, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean over users."""
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, 2_000_000 // max(n, 1))
    for start in range(0, n_boot, step):
        stop = min(start + step, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n), dtype=np.int64)
        means[start:stop] = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))
