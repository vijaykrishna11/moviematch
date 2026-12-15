"""Content-based retrieval from the tags users put on movies (Phase 5).

Fit: every movie becomes a TF-IDF vector over the tags added before the cutoff, plus its genres.
A tag counts once per user and movie, so one user cannot dominate a movie's vector.

Score: cosine between the movie and the user's profile, the weighted sum of the vectors of their
most recent well-rated movies. Unlike the collaborative retrievers it needs no co-ratings, so it
can reach movies that few people have rated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviematch.retrieval.base import Retriever, UserHistories


def tag_vectors(
    tags: pd.DataFrame, movies: pd.DataFrame, n_items: int, t_c: int, min_movies: int = 5
) -> sp.csr_matrix:
    """L2-normalized TF-IDF rows per movie from tags with ``ts < t_c`` and genres.

    ``tags`` holds user_id, item_idx, tag_norm and ts. Tags on fewer than ``min_movies`` movies are
    dropped: they say little about similarity.
    """
    early = tags[tags["ts"] < t_c].drop_duplicates(["user_id", "item_idx", "tag_norm"])
    counts = early.groupby(["item_idx", "tag_norm"], sort=True).size().reset_index(name="n")
    spread = counts.groupby("tag_norm")["n"].transform("size")
    counts = counts[spread >= min_movies]
    genres = movies[["item_idx", "genres"]].explode("genres").dropna()
    genre_rows = pd.DataFrame(
        {"item_idx": genres["item_idx"], "tag_norm": "genre:" + genres["genres"], "n": 1}
    )
    terms = pd.concat([counts, genre_rows], ignore_index=True)
    codes, vocab = pd.factorize(terms["tag_norm"], sort=True)
    tf = np.log1p(terms["n"].to_numpy(np.float64))
    df = np.bincount(codes, minlength=len(vocab))
    idf = np.log((1 + n_items) / (1 + df))
    x = sp.csr_matrix(
        (tf * idf[codes], (terms["item_idx"].to_numpy(np.int64), codes)),
        shape=(n_items, max(len(vocab), 1)),
    )
    return normalize_rows(x).astype(np.float32)


def normalize_rows(x: sp.csr_matrix) -> sp.csr_matrix:
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sp.csr_matrix(
        sp.diags(np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)) @ x
    )


class TagContent(Retriever):
    def __init__(
        self,
        n_items: int,
        tags: pd.DataFrame,
        movies: pd.DataFrame,
        min_movies: int = 5,
        min_item_support: int = 10,
        profile_size: int = 50,
        profile_min_rating: float = 3.5,
        name: str | None = None,
        chunk_size: int = 512,
    ) -> None:
        super().__init__(n_items, chunk_size)
        self.tags = tags
        self.movies = movies
        self.min_movies = min_movies
        self.min_item_support = min_item_support
        self.profile_size = profile_size
        self.profile_min_rating = profile_min_rating
        self.name = name or "tag_content"
        self.vectors: sp.csr_matrix = sp.csr_matrix((n_items, 1), dtype=np.float32)
        self.scorable = np.zeros(n_items, dtype=bool)

    def params(self) -> dict[str, float]:
        keys = ("min_movies", "min_item_support", "profile_size", "profile_min_rating")
        return {k: getattr(self, k) for k in keys}

    def fit(self, train: pd.DataFrame, t_c: int) -> TagContent:
        if len(train) and int(train["ts"].max()) >= t_c:
            raise ValueError("training data contains events at or after the cutoff")
        self.vectors = tag_vectors(self.tags, self.movies, self.n_items, t_c, self.min_movies)
        support = np.bincount(train["item_idx"].to_numpy(np.int64), minlength=self.n_items)
        self.scorable = support >= self.min_item_support
        return self

    def profiles(self, histories: UserHistories) -> sp.csr_matrix:
        rows, items, weights = [], [], []
        for i in range(len(histories)):
            sl = histories.row(i)
            good = histories.ratings[sl] >= self.profile_min_rating
            it = histories.items[sl][good][-self.profile_size :]
            rows.append(np.full(len(it), i))
            items.append(it)
            weights.append(histories.ratings[sl][good][-self.profile_size :] - 3.0)
        w = sp.csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(items))),
            shape=(len(histories), self.n_items),
        )
        return normalize_rows(sp.csr_matrix(w @ self.vectors))

    def score(self, histories: UserHistories) -> np.ndarray:
        s = (self.profiles(histories) @ self.vectors.T).toarray().astype(np.float32)
        s[:, ~self.scorable] = -np.inf
        s[s <= 0] = -np.inf
        return s
