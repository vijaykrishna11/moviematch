"""Rating-session analysis.

A rating timestamp is when a user rated a movie, not when they watched it. Many users rate
dozens of older films in one sitting, often right after joining. This module groups each user's
ratings into sessions (a new session starts after a gap longer than ``gap_seconds``) and reports
how much of the data arrives in large sessions, so the README can quantify the caveat instead of
just stating it.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def assign_sessions(ratings: DataFrame, gap_seconds: int) -> DataFrame:
    w = Window.partitionBy("user_id").orderBy("ts", "movie_id")
    prev = F.lag("ts").over(w)
    new_session = F.when(prev.isNull() | ((F.col("ts") - prev) > gap_seconds), 1).otherwise(0)
    return (
        ratings.withColumn("_new", new_session)
        .withColumn("session_id", F.sum("_new").over(w.rowsBetween(Window.unboundedPreceding, 0)))
        .drop("_new")
    )


def session_stats(
    ratings: DataFrame, gap_seconds: int, large_sizes: tuple[int, ...] = (10, 20, 50)
) -> dict[str, Any]:
    sessions = (
        assign_sessions(ratings.select("user_id", "movie_id", "ts"), gap_seconds)
        .groupBy("user_id", "session_id")
        .agg(F.count("*").alias("size"), F.min("ts").alias("start"))
    )
    first = Window.partitionBy("user_id").orderBy("start")
    sessions = sessions.withColumn("is_first", F.row_number().over(first) == 1)
    total = ratings.count()
    aggs = [
        F.count("*").alias("sessions"),
        F.expr("percentile_approx(size, array(0.5, 0.9, 0.99))").alias("size_p50_p90_p99"),
        F.sum(F.when(F.col("is_first"), F.col("size"))).alias("ratings_in_first_session"),
    ]
    aggs += [
        F.sum(F.when(F.col("size") >= s, F.col("size")).otherwise(0)).alias(f"ratings_in_ge{s}")
        for s in large_sizes
    ]
    row = sessions.agg(*aggs).first()
    assert row is not None
    out: dict[str, Any] = {
        "gap_seconds": gap_seconds,
        "ratings": total,
        "sessions": int(row["sessions"]),
        "session_size_p50_p90_p99": [int(x) for x in row["size_p50_p90_p99"]],
        "share_of_ratings_in_first_session": float(row["ratings_in_first_session"]) / total,
    }
    for s in large_sizes:
        out[f"share_of_ratings_in_sessions_ge_{s}"] = float(row[f"ratings_in_ge{s}"]) / total
    return out
