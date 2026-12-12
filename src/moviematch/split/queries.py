"""Build evaluation queries and labels for one window.

The query moment for every user in a window is the window start ``t_c``:

* history = the user's ratings with ``ts < t_c`` (never written out; it is a filter on ratings)
* labels  = the user's ratings with ``t_c <= ts < t_end`` (used only as held-out relevance)

Queries cover every user who rates anything in the window. ``cohort`` is ``warm`` when the user
has history before ``t_c`` and ``new_user`` otherwise. ``item_known`` marks labels on movies that
had at least one rating before ``t_c``; collaborative models cannot retrieve the others.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_window(
    ratings: DataFrame, t_c: int, t_end: int, relevance_threshold: float
) -> tuple[DataFrame, DataFrame]:
    history = ratings.filter(F.col("ts") < t_c)
    in_window = ratings.filter((F.col("ts") >= t_c) & (F.col("ts") < t_end))

    # A movie seen before t_c can never be a label (defensive: MovieLens keeps one rating per
    # user-movie pair, and validation checks that there are no duplicates).
    labels = in_window.join(
        history.select("user_id", "movie_id"), ["user_id", "movie_id"], "left_anti"
    )
    known_items = history.select("movie_id").distinct().withColumn("item_known", F.lit(True))
    labels = (
        labels.join(known_items, "movie_id", "left")
        .fillna({"item_known": False})
        .select("user_id", "movie_id", "user_idx", "item_idx", "rating", "ts", "item_known")
    )

    hist_stats = history.groupBy("user_id").agg(
        F.count("*").alias("n_history"), F.max("ts").alias("last_history_ts")
    )
    queries = (
        labels.groupBy("user_id", "user_idx")
        .agg(
            F.count("*").alias("n_labels"),
            F.sum((F.col("rating") >= relevance_threshold).cast("int")).alias("n_relevant"),
            F.sum(
                ((F.col("rating") >= relevance_threshold) & F.col("item_known")).cast("int")
            ).alias("n_relevant_known"),
        )
        .join(hist_stats, "user_id", "left")
        .fillna({"n_history": 0})
        .withColumn("cohort", F.when(F.col("n_history") > 0, "warm").otherwise("new_user"))
        .withColumn("t_c", F.lit(t_c).cast("long"))
    )
    return queries, labels
