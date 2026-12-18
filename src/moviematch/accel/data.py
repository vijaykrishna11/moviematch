"""Load the MovieLens CSVs with pandas, the way the Spark ETL indexes them, for a GPU notebook.

The main pipeline needs Spark and about 16 GB of RAM; a free Colab session has neither to spare.
This loader keeps the ETL's rules (``moviematch.data.etl.clean``): dense 0-based ``item_idx`` and
``user_idx`` in ascending id order, one rating per user and movie, genres as a list (empty for
"(no genres listed)"), release year parsed from the title. Validation queries follow
``moviematch.split.queries``: every user who rates anything in the 12 months from the cutoff gets
one query at the cutoff; a label is a movie rated in the window and not before.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from moviematch.retrieval.base import UserHistories

DAY = 86_400
# The same pattern as moviematch.data.validate.YEAR_RE, which imports Spark (a test checks it).
YEAR_RE = r"\((\d{4})(?:[-–]\d{0,4})?\)\s*$"


def find_csv(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``movies`` (item_idx, movie_id, release_year, genres); ``ratings`` sorted by user, time."""
    raw_m = pd.read_csv(find_csv(root, "movies.csv")).dropna(subset=["movieId"])
    raw_m = raw_m.drop_duplicates("movieId").sort_values("movieId", kind="stable")
    year = raw_m["title"].str.extract(YEAR_RE, expand=False)
    movies = pd.DataFrame(
        {
            "movie_id": raw_m["movieId"].to_numpy(np.int64),
            "item_idx": np.arange(len(raw_m), dtype=np.int32),
            "release_year": pd.to_numeric(year, errors="coerce").to_numpy(np.float64),
            "genres": [
                [] if g == "(no genres listed)" else str(g).split("|") for g in raw_m["genres"]
            ],
        }
    )
    raw_r = pd.read_csv(
        find_csv(root, "ratings.csv"),
        dtype={
            "userId": np.int32,
            "movieId": np.int32,
            "rating": np.float32,
            "timestamp": np.int64,
        },
    ).dropna()
    raw_r = raw_r.drop_duplicates(["userId", "movieId"])
    item_of = pd.Series(movies["item_idx"].to_numpy(), index=movies["movie_id"].to_numpy())
    item = item_of.reindex(raw_r["movieId"].to_numpy()).to_numpy()
    keep = ~np.isnan(item)
    raw_r = raw_r[keep]
    user_ids = np.sort(raw_r["userId"].unique())
    ratings = pd.DataFrame(
        {
            "user_idx": np.searchsorted(user_ids, raw_r["userId"].to_numpy()).astype(np.int32),
            "item_idx": item[keep].astype(np.int32),
            "rating": raw_r["rating"].to_numpy(np.float32),
            "ts": raw_r["timestamp"].to_numpy(np.int64),
        }
    )
    ratings = ratings.sort_values(["user_idx", "ts", "item_idx"], kind="stable", ignore_index=True)
    return movies, ratings


@dataclass
class Window:
    histories: UserHistories  # warm query users only (history before the cutoff)
    label_indptr: np.ndarray  # CSR over histories.users
    label_items: np.ndarray  # relevant movies rated in the window and not before
    n_cold: int  # query users with no history (no two-tower scores; left out)


def window(ratings: pd.DataFrame, t_c: int, months: int = 12, relevant: float = 4.0) -> Window:
    start = pd.Timestamp(t_c, unit="s", tz="UTC")
    t_end = int((start + pd.DateOffset(months=months)).timestamp())
    ts = ratings["ts"].to_numpy()
    before = ratings[ts < t_c]
    inside = ratings[(ts >= t_c) & (ts < t_end)]
    users = np.unique(inside["user_idx"].to_numpy())
    warm = np.intersect1d(users, before["user_idx"].unique())
    hist = UserHistories.from_frame(before, warm)
    lab = inside[(inside["rating"] >= relevant) & inside["user_idx"].isin(warm)]
    lab = lab[["user_idx", "item_idx"]].merge(
        before[["user_idx", "item_idx"]], how="left", indicator=True
    )
    lab = lab[lab["_merge"] == "left_only"].sort_values(["user_idx", "item_idx"], kind="stable")
    row = np.searchsorted(warm, lab["user_idx"].to_numpy())
    indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=len(warm)))])
    items = lab["item_idx"].to_numpy(np.int32)
    return Window(hist, indptr.astype(np.int64), items, int(len(users) - len(warm)))


def recall(window: Window, items: np.ndarray, k: int) -> float:
    """Mean recall@k over users with at least one relevant label. ``items``: (n, >=k) item_idx."""
    out = []
    for r in range(len(window.histories)):
        rel = window.label_items[window.label_indptr[r] : window.label_indptr[r + 1]]
        if len(rel):
            out.append(np.isin(rel, items[r, :k]).sum() / len(rel))
    return float(np.mean(out)) if out else float("nan")


def drop_seen(ids: np.ndarray, histories: UserHistories) -> np.ndarray:
    """Remove each user's already-rated movies from ``ids`` (item_idx), padding with -1."""
    out = np.full_like(ids, -1)
    for r in range(len(histories)):
        seen = histories.items[histories.row(r)]
        keep = ids[r][~np.isin(ids[r], seen)]
        out[r, : len(keep)] = keep
    return out


def to_utc_seconds(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").timestamp())


__all__ = ["DAY", "Window", "drop_seen", "load", "recall", "to_utc_seconds", "window"]
