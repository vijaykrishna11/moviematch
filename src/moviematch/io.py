"""Plain-Python readers for the processed Parquet (no Spark needed downstream of ETL)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from moviematch.split.cutoffs import Cutoffs

RATING_COLS = ["user_idx", "item_idx", "rating", "ts"]


def load_ratings(
    processed_dir: Path,
    before: int | None = None,
    since: int | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Ratings with ``since <= ts < before`` (either bound optional), sorted by user and time."""
    dataset = ds.dataset(str(processed_dir / "ratings"), format="parquet", partitioning="hive")
    filt = None
    if before is not None:
        filt = ds.field("ts") < before
    if since is not None:
        cond = ds.field("ts") >= since
        filt = cond if filt is None else filt & cond
    table = dataset.to_table(columns=columns or RATING_COLS, filter=filt)
    df = table.to_pandas()
    for col, dtype in (("user_idx", np.int32), ("item_idx", np.int32), ("rating", np.float32)):
        if col in df:
            df[col] = df[col].astype(dtype)
    return df.sort_values(["user_idx", "ts", "item_idx"], kind="stable").reset_index(drop=True)


def load_movies(processed_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(processed_dir / "movies")
    df["genres"] = df["genres"].apply(lambda g: list(g) if g is not None else [])
    return df.sort_values("item_idx").reset_index(drop=True)


def load_tags(processed_dir: Path, movies: pd.DataFrame, before: int) -> pd.DataFrame:
    """Tags added before ``before``: user_id, item_idx, tag_norm, ts."""
    dataset = ds.dataset(str(processed_dir / "tags"), format="parquet", partitioning="hive")
    cols = ["user_id", "movie_id", "tag_norm", "ts"]
    df = dataset.to_table(columns=cols, filter=ds.field("ts") < before).to_pandas()
    item_of = movies.set_index("movie_id")["item_idx"]
    df["item_idx"] = item_of.loc[df["movie_id"]].to_numpy(np.int32)
    return df.drop(columns="movie_id")


def load_window(splits_dir: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    queries = pd.read_parquet(splits_dir / name / "queries")
    labels = pd.read_parquet(splits_dir / name / "labels")
    return queries, labels


def load_cutoffs(splits_dir: Path) -> Cutoffs:
    raw = json.loads((splits_dir / "split.json").read_text(encoding="utf-8"))["cutoffs"]
    return Cutoffs(
        t_rank=raw["t_rank"], t_val=raw["t_val"], t_test=raw["t_test"], t_end=raw["t_end"]
    )


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
