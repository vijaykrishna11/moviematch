"""Clean the raw tables and write Parquet.

Outputs (under ``processed/``):

* ``movies``  - movie_id, item_idx, title, release_year (parsed from the title, may be null or
  wrong), genres (array). Movie metadata is static: movies.csv has no history, so a genre that
  was added later is visible at every cutoff. This is a documented limitation.
* ``users``   - user_id, user_idx.
* ``ratings`` - user_id, movie_id, user_idx, item_idx, rating, ts (epoch seconds, UTC), year.
  Partitioned by year.
* ``tags``    - user_id, movie_id, tag (as written), tag_norm (trimmed, lower-case), ts, year.

``item_idx`` and ``user_idx`` are dense 0-based indexes in ascending id order. Because the
dataset is a fixed snapshot they are stable across runs.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from moviematch.data.validate import YEAR_RE


def _dense_index(df: DataFrame, id_col: str, idx_col: str) -> DataFrame:
    # A single-partition window is fine here: at most ~200k ids.
    w = Window.orderBy(id_col)
    return df.select(id_col).distinct().withColumn(idx_col, F.row_number().over(w) - 1)


def clean(tables: dict[str, DataFrame]) -> dict[str, DataFrame]:
    raw_m, raw_r, raw_t = tables["movies"], tables["ratings"], tables["tags"]

    movies = (
        raw_m.dropna(subset=["movieId"])
        .dropDuplicates(["movieId"])
        .select(
            F.col("movieId").alias("movie_id"),
            F.col("title"),
            F.regexp_extract("title", YEAR_RE, 1).alias("_year"),
            F.when(F.col("genres") == "(no genres listed)", F.array().cast("array<string>"))
            .otherwise(F.split(F.col("genres"), r"\|"))
            .alias("genres"),
        )
        .withColumn("release_year", F.when(F.col("_year") != "", F.col("_year").cast("int")))
        .drop("_year")
    )
    item_index = _dense_index(movies, "movie_id", "item_idx")
    movies = movies.join(item_index, "movie_id")

    ratings = (
        raw_r.dropna()
        .select(
            F.col("userId").alias("user_id"),
            F.col("movieId").alias("movie_id"),
            F.col("rating").cast("float").alias("rating"),
            F.col("timestamp").alias("ts"),
        )
        .dropDuplicates(["user_id", "movie_id"])
        .join(item_index, "movie_id")  # drops ratings of unknown movies (validated to be none)
    )
    user_index = _dense_index(ratings, "user_id", "user_idx")
    ratings = ratings.join(user_index, "user_id").withColumn(
        "year", F.year(F.from_unixtime("ts")).cast("int")
    )

    tags = (
        raw_t.dropna(subset=["userId", "movieId", "tag", "timestamp"])
        .select(
            F.col("userId").alias("user_id"),
            F.col("movieId").alias("movie_id"),
            F.col("tag"),
            F.lower(F.trim(F.col("tag"))).alias("tag_norm"),
            F.col("timestamp").alias("ts"),
        )
        .filter(F.col("tag_norm") != "")
        .join(item_index.select("movie_id"), "movie_id")
        .withColumn("year", F.year(F.from_unixtime("ts")).cast("int"))
    )
    return {"movies": movies, "users": user_index, "ratings": ratings, "tags": tags}


def write(clean_tables: dict[str, DataFrame], out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name, df in clean_tables.items():
        writer = df.write.mode("overwrite")
        if name in ("ratings", "tags"):
            writer = writer.partitionBy("year")
        writer.parquet(str(out_dir / name))
        counts[name] = df.sparkSession.read.parquet(str(out_dir / name)).count()
    return counts
