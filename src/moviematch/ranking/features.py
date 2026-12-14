"""Features for (user, candidate movie) pairs, built from events before the query moment only.

Everything here is NumPy over ratings already restricted to ``ts < t_c``, with no Spark, so the
serving process can build the same features from a user's history. Both tables check the cutoff
themselves, because a single later rating would leak the future into the candidates.

Missing values are NaN, which LightGBM handles natively: a source that did not propose the movie,
a new user's history features, or an unknown release year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from moviematch.retrieval.base import UserHistories

DAY = 86_400
CHUNK = 500_000


def genre_names(movies: pd.DataFrame) -> list[str]:
    """Column names of :func:`genre_matrix`."""
    return sorted({g for gs in movies["genres"] for g in gs})


def genre_matrix(movies: pd.DataFrame, n_items: int) -> np.ndarray:
    genres = genre_names(movies)
    col = {g: i for i, g in enumerate(genres)}
    out = np.zeros((n_items, max(len(genres), 1)), dtype=np.float32)
    for item, gs in zip(movies["item_idx"], movies["genres"], strict=True):
        for g in gs:
            out[item, col[g]] = 1.0
    return out


def item_table(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    n_items: int,
    t_c: int,
    like_threshold: float = 4.0,
    shrinkage: float = 10.0,
) -> dict[str, np.ndarray]:
    """Per-item arrays of length ``n_items``."""
    ts = train["ts"].to_numpy(np.int64)
    if len(ts) and int(ts.max()) >= t_c:
        raise ValueError("item features were given ratings at or after the query moment")
    items = train["item_idx"].to_numpy(np.int64)
    ratings = train["rating"].to_numpy(np.float64)
    liked = ratings >= like_threshold
    age = (t_c - ts) / DAY

    def count(weights: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(items, weights=weights, minlength=n_items).astype(np.float64)

    n = count()
    n_liked = count(liked.astype(np.float64))
    prior = float(ratings.mean()) if len(ratings) else 3.5
    prior_like = float(liked.mean()) if len(ratings) else 0.5
    seen = np.full(n_items, t_c, dtype=np.int64)
    np.minimum.at(seen, items, ts)
    year = np.full(n_items, np.nan)
    year[movies["item_idx"].to_numpy()] = movies["release_year"].to_numpy(np.float64)
    out = {
        "item_log_ratings": np.log1p(n),
        "item_mean_rating": (count(ratings) + prior * shrinkage) / (n + shrinkage),
        "item_like_share": (n_liked + prior_like * shrinkage) / (n + shrinkage),
        "item_days_since_first": np.where(n > 0, (t_c - seen) / DAY, np.nan),
        "item_release_year": year,
    }
    for days in (30, 90, 365):
        out[f"item_log_liked_{days}d"] = np.log1p(count((liked & (age <= days)).astype(float)))
    # Above 0: the movie is liked more often lately than its yearly rate suggests.
    out["item_trend"] = out["item_log_liked_30d"] - np.log1p(
        np.expm1(out["item_log_liked_365d"]) * 30 / 365
    )
    return {k: v.astype(np.float32) for k, v in out.items()}


def user_table(
    histories: UserHistories,
    years: np.ndarray,
    genres: np.ndarray,
    t_c: int,
    like_threshold: float = 4.0,
    shrinkage: float = 5.0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Per-user arrays, plus two (n_users, n_genres) matrices: genre share and genre liking.

    Genre liking is the user's mean rating for the genre minus their overall mean, shrunk to 0.
    """
    if len(histories.ts) and int(histories.ts.max()) >= t_c:
        raise ValueError("user features were given ratings at or after the query moment")
    n_users = len(histories)
    sizes = histories.sizes()
    has = sizes > 0
    rows = np.repeat(np.arange(n_users), sizes)
    ratings = histories.ratings.astype(np.float64)
    size_or_nan = np.where(has, sizes, np.nan)

    def total(weights: np.ndarray) -> np.ndarray:
        return np.bincount(rows, weights=weights, minlength=n_users)

    mean = total(ratings) / size_or_nan
    last = np.full(n_users, np.nan)
    last[has] = (t_c - histories.ts[histories.indptr[1:][has] - 1]) / DAY
    item_year = years[histories.items]
    known = np.isfinite(item_year)
    n_known = total(known.astype(float))
    year_mean = total(np.where(known, item_year, 0.0)) / np.where(n_known > 0, n_known, np.nan)

    n_genres = genres.shape[1]
    counts = np.zeros((n_users, n_genres))
    resid = np.zeros((n_users, n_genres))
    centered = ratings - mean[rows]
    for g in range(n_genres):
        on = genres[histories.items, g].astype(np.float64)
        counts[:, g] = total(on)
        resid[:, g] = total(on * centered)
    share = counts / size_or_nan[:, None]
    liking = np.where(has[:, None], resid / (counts + shrinkage), np.nan)
    table = {
        "user_log_history": np.log1p(sizes),
        "user_mean_rating": mean,
        "user_like_share": total((ratings >= like_threshold).astype(float)) / size_or_nan,
        "user_days_since_last": last,
        "user_mean_year": year_mean,
    }
    return (
        {k: v.astype(np.float32) for k, v in table.items()},
        share.astype(np.float32),
        liking.astype(np.float32),
    )


def source_names(cands: pd.DataFrame) -> list[str]:
    return [c.removeprefix("rank__") for c in cands.columns if c.startswith("rank__")]


def build_features(
    cands: pd.DataFrame,
    train: pd.DataFrame,
    movies: pd.DataFrame,
    histories: UserHistories,
    n_items: int,
    t_c: int,
    like_threshold: float = 4.0,
) -> tuple[np.ndarray, list[str]]:
    """Float32 matrix with one row per candidate, in the candidates' order, and column names."""
    per_item = item_table(train, movies, n_items, t_c, like_threshold)
    return feature_matrix(
        cands, per_item, genre_matrix(movies, n_items), histories, t_c, like_threshold
    )


def feature_matrix(
    cands: pd.DataFrame,
    per_item: dict[str, np.ndarray],
    genres: np.ndarray,
    histories: UserHistories,
    t_c: int,
    like_threshold: float = 4.0,
) -> tuple[np.ndarray, list[str]]:
    """:func:`build_features` with the per-item part ready, which is how serving calls it."""
    rows = pd.Index(histories.users).get_indexer(cands["user_idx"].to_numpy())
    if (rows < 0).any():
        raise ValueError("candidates include users without a query in this window")
    items = cands["item_idx"].to_numpy()
    per_user, share, liking = user_table(
        histories, per_item["item_release_year"], genres, t_c, like_threshold
    )

    sources = source_names(cands)
    names = [f"{kind}__{s}" for s in sources for kind in ("rank", "score")]
    names += ["n_sources", *per_item, *per_user, "genre_share", "genre_liking", "year_gap"]
    x = np.empty((len(cands), len(names)), dtype=np.float32)
    col = {name: i for i, name in enumerate(names)}
    for s in sources:
        rank = cands[f"rank__{s}"].to_numpy()
        score = cands[f"score__{s}"].to_numpy()
        x[:, col[f"rank__{s}"]] = np.where(rank >= 0, rank, np.nan)
        x[:, col[f"score__{s}"]] = np.where(np.isfinite(score), score, np.nan)
    x[:, col["n_sources"]] = cands["n_sources"].to_numpy()
    for name, values in per_item.items():
        x[:, col[name]] = values[items]
    for name, values in per_user.items():
        x[:, col[name]] = values[rows]
    x[:, col["year_gap"]] = x[:, col["item_release_year"]] - x[:, col["user_mean_year"]]
    n_genres = np.maximum(genres.sum(axis=1), 1.0)
    for start in range(0, len(cands), CHUNK):
        sl = slice(start, start + CHUNK)
        g = genres[items[sl]]
        denom = n_genres[items[sl]]
        x[sl, col["genre_share"]] = (g * share[rows[sl]]).sum(axis=1) / denom
        x[sl, col["genre_liking"]] = (g * liking[rows[sl]]).sum(axis=1) / denom
    return x, names
