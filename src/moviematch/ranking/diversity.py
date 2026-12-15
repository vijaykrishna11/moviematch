"""A more varied top 10 with maximal marginal relevance (MMR), applied after the ranker (Phase 5).

MMR builds the list one movie at a time. Each step takes the movie with the highest

    (1 - diversity) * relevance - diversity * similarity to the closest movie already chosen

among the ranker's best ``pool`` movies. Relevance is the ranker's score scaled to 0..1 within the
user's pool. Similarity is the overlap (Jaccard) of two movies' genres. The first movie is always
the ranker's first, and ``diversity=0`` returns the ranker's order unchanged.
"""

from __future__ import annotations

import numpy as np

from moviematch.retrieval.base import NO_ITEM, Recommendations

POOL = 50


def genre_similarity(items: np.ndarray, genres: np.ndarray) -> np.ndarray:
    """Genre Jaccard for every pair in each list: (n, p) items give (n, p, p)."""
    g = genres[np.where(items == NO_ITEM, 0, items)].astype(np.float32)
    inter = np.einsum("nig,njg->nij", g, g)
    size = g.sum(axis=2)
    union = size[:, :, None] + size[:, None, :] - inter
    # Two movies without genres count as unrelated: nothing says they are alike.
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def mmr_order(
    items: np.ndarray, scores: np.ndarray, similarity: np.ndarray, diversity: float, k: int
) -> np.ndarray:
    """Positions (n, p): the first ``k`` chosen by MMR, then the rest in the ranker's order."""
    if not 0.0 <= diversity < 1.0:
        raise ValueError("diversity must be at least 0 and below 1")
    n, p = items.shape
    valid = items != NO_ITEM
    top = np.where(valid, scores, -np.inf).max(axis=1, initial=-np.inf, keepdims=True)
    low = np.where(valid, scores, np.inf).min(axis=1, initial=np.inf, keepdims=True)
    with np.errstate(invalid="ignore"):
        span = top - low
        relevance = np.where(valid, (scores - low) / np.where(span > 0, span, 1.0), -np.inf)
    rows = np.arange(n)
    closest = np.zeros((n, p), dtype=np.float32)
    free = np.ones((n, p), dtype=bool)
    chosen = np.empty((n, min(k, p)), dtype=np.int64)
    for step in range(chosen.shape[1]):
        value = (1.0 - diversity) * relevance - diversity * closest
        value[~free] = -np.inf
        value[free & ~valid] = -1e9  # padding goes last, but before an already chosen position
        best = value.argmax(axis=1)  # ties go to the ranker's order
        chosen[:, step] = best
        free[rows, best] = False
        closest = np.maximum(closest, similarity[rows, best])
    rest = np.broadcast_to(np.arange(p), (n, p))[free].reshape(n, -1)
    return np.hstack([chosen, rest])


def diversify(
    recs: Recommendations,
    genres: np.ndarray,
    diversity: float,
    k: int = 10,
    pool: int = POOL,
    chunk: int = 1024,
) -> Recommendations:
    """Re-order each list's first ``pool`` movies with MMR; the ones after that stay in place."""
    if diversity == 0:
        return recs
    items, scores = recs.items.copy(), recs.scores.copy()
    for start in range(0, len(items), chunk):
        sl = slice(start, start + chunk)
        it, sc = recs.items[sl, :pool], recs.scores[sl, :pool]
        order = mmr_order(it, sc, genre_similarity(it, genres), diversity, k)
        items[sl, :pool] = np.take_along_axis(it, order, axis=1)
        scores[sl, :pool] = np.take_along_axis(sc, order, axis=1)
    return Recommendations(recs.users, items, scores)
