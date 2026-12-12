"""Point-in-time features.

Every function takes a cutoff ``t_c`` and uses only events with ``ts < t_c``. The leakage tests
in ``tests/test_point_in_time.py`` add future events and check that nothing changes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

DAY = 86_400


def events_before(df: DataFrame, t_c: int) -> DataFrame:
    """Ratings or tags strictly before the cutoff. All features start from this."""
    return df.filter(F.col("ts") < t_c)


def item_features(
    ratings: DataFrame,
    t_c: int,
    like_threshold: float = 4.0,
    windows_days: Sequence[int] = (30, 90, 365),
    half_life_days: float = 90.0,
    shrinkage: float = 10.0,
) -> DataFrame:
    hist = events_before(ratings, t_c)
    global_mean = hist.agg(F.avg("rating")).first()
    prior = float(global_mean[0]) if global_mean and global_mean[0] is not None else 3.5
    liked = (F.col("rating") >= like_threshold).cast("int")
    age_days = (F.lit(t_c) - F.col("ts")) / DAY
    decay = F.exp(-math.log(2.0) * age_days / half_life_days)
    aggs = [
        F.count("*").alias("n_ratings"),
        F.sum(liked).alias("n_liked"),
        F.sum("rating").alias("_sum"),
        F.min("ts").alias("first_ts"),
        F.sum(liked * decay).alias("liked_decayed"),
    ]
    aggs += [
        F.sum(liked * (age_days <= d).cast("int")).alias(f"n_liked_{d}d") for d in windows_days
    ]
    return (
        hist.groupBy("movie_id", "item_idx")
        .agg(*aggs)
        .withColumn(
            "mean_rating_shrunk",
            (F.col("_sum") + prior * shrinkage) / (F.col("n_ratings") + shrinkage),
        )
        .withColumn("days_since_first_rating", (F.lit(t_c) - F.col("first_ts")) / DAY)
        .drop("_sum")
        .withColumn("t_c", F.lit(t_c).cast("long"))
    )


def user_features(
    ratings: DataFrame, movies: DataFrame, t_c: int, like_threshold: float = 4.0
) -> DataFrame:
    """History size, recency, mean rating and genre shares from the user's history before t_c."""
    hist = events_before(ratings, t_c)
    base = (
        hist.groupBy("user_id", "user_idx")
        .agg(
            F.count("*").alias("n_history"),
            F.sum((F.col("rating") >= like_threshold).cast("int")).alias("n_liked"),
            F.avg("rating").alias("mean_rating"),
            F.max("ts").alias("last_ts"),
        )
        .withColumn("days_since_last", (F.lit(t_c) - F.col("last_ts")) / DAY)
    )

    genres = (
        hist.join(movies.select("movie_id", F.explode("genres").alias("genre")), "movie_id")
        .groupBy("user_id", "genre")
        .agg(F.count("*").alias("n"))
    )
    shares = (
        genres.join(base.select("user_id", "n_history"), "user_id")
        .withColumn("share", F.col("n") / F.col("n_history"))
        .groupBy("user_id")
        .agg(F.map_from_entries(F.collect_list(F.struct("genre", "share"))).alias("genre_share"))
    )
    return base.join(shares, "user_id", "left").withColumn("t_c", F.lit(t_c).cast("long"))


def tags_before(tags: DataFrame, t_c: int) -> DataFrame:
    """Tags usable at t_c. Tags created at or after the cutoff are never visible."""
    return events_before(tags, t_c)
