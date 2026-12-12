"""Spark-side checks: validation, cleaning, window construction and point-in-time leakage."""

import pytest
from pyspark.sql import functions as F

from moviematch.data import etl, schemas
from moviematch.data.validate import validate
from moviematch.features.point_in_time import item_features, tags_before, user_features
from moviematch.split.queries import build_window

pytestmark = pytest.mark.spark


def _tables(spark, ratings, tags=None, movies=None):
    movies = movies or [
        (1, "A (1999)", "Drama"),
        (2, "B, The (2001)", "Comedy|Drama"),
        (3, "C", "(no genres listed)"),
    ]
    return {
        "ratings": spark.createDataFrame(ratings, schemas.RATINGS),
        "tags": spark.createDataFrame(tags or [(1, 1, "great", 5)], schemas.TAGS),
        "movies": spark.createDataFrame(movies, schemas.MOVIES),
        "links": spark.createDataFrame([(1, "0000001", "1")], schemas.LINKS),
    }


def _names_failed(rep):
    return set(rep["failed"])


def test_validation_passes_clean_data(spark):
    rep = validate(_tables(spark, [(1, 1, 4.0, 10), (1, 2, 3.5, 20), (2, 1, 5.0, 30)]), {})
    assert rep["ok"], rep["failed"]


def test_validation_catches_duplicates_bad_ratings_orphans_and_nulls(spark):
    bad = [(1, 1, 4.0, 10), (1, 1, 3.0, 11), (2, 9, 4.0, 12), (3, 2, 4.2, 13), (4, 2, None, 14)]
    failed = _names_failed(validate(_tables(spark, bad), {}))
    assert {
        "ratings.duplicate_user_movie_pairs",
        "ratings.movie_ids_missing_from_movies",
        "ratings.rating_outside_half_steps",
        "ratings.nulls.rating",
    } <= failed


def test_validation_checks_expected_counts(spark):
    rep = validate(_tables(spark, [(1, 1, 4.0, 10)]), {"expected_counts": {"ratings": 2}})
    assert "ratings.rows" in rep["failed"]


def test_clean_parses_year_genres_and_dense_indexes(spark):
    out = etl.clean(_tables(spark, [(7, 2, 4.0, 10), (3, 1, 4.0, 20)]))
    movies = {r.movie_id: r for r in out["movies"].collect()}
    assert movies[1].release_year == 1999 and movies[2].genres == ["Comedy", "Drama"]
    assert movies[3].release_year is None and movies[3].genres == []
    assert sorted(r.item_idx for r in movies.values()) == [0, 1, 2]
    users = {r.user_id: r.user_idx for r in out["users"].collect()}
    assert users == {3: 0, 7: 1}


def _ratings(spark, rows):
    out = etl.clean(_tables(spark, rows))
    return out["ratings"]


def test_window_uses_only_past_history_and_future_labels(spark):
    rows = [
        (1, 1, 5.0, 10), (1, 2, 4.0, 50), (1, 3, 2.0, 60),  # user 1: history + labels
        (2, 1, 4.5, 55),                                    # user 2: new in the window
        (3, 2, 4.0, 5),                                     # user 3: history only
        (1, 3, 4.0, 200),                                   # never reached (dropped dup)
    ]  # fmt: skip
    ratings = _ratings(spark, rows[:-1])
    queries, labels = build_window(ratings, t_c=40, t_end=100, relevance_threshold=4.0)
    q = {r.user_id: r for r in queries.collect()}
    assert set(q) == {1, 2}
    assert q[1].cohort == "warm" and q[1].n_history == 1 and q[1].n_relevant == 1
    assert q[2].cohort == "new_user" and q[2].n_history == 0
    lab = labels.collect()
    assert all(40 <= r.ts < 100 for r in lab)
    known = {(r.user_id, r.movie_id): r.item_known for r in lab}
    assert known[(1, 2)] is True  # movie 2 rated by user 3 before t_c
    assert known[(1, 3)] is False  # movie 3 first rated inside the window


def test_point_in_time_features_ignore_future_events(spark):
    base = [(1, 1, 5.0, 10), (2, 1, 3.0, 20), (1, 2, 4.0, 30)]
    future = [(3, 1, 0.5, 40), (3, 2, 5.0, 41), (1, 3, 5.0, 45)]
    movies = etl.clean(_tables(spark, base))["movies"]

    def snapshot(rows):
        r = _ratings(spark, rows)
        items = item_features(r, t_c=40).drop("item_idx").orderBy("movie_id").collect()
        users = (
            user_features(r, movies, t_c=40)
            .select("user_id", "n_history", "mean_rating", "last_ts", "genre_share")
            .orderBy("user_id")
            .collect()
        )
        return items, users

    assert snapshot(base) == snapshot(base + future)


def test_tags_after_cutoff_are_invisible(spark):
    tags = spark.createDataFrame([(1, 1, "a", 10), (1, 1, "b", 40), (1, 1, "c", 41)], schemas.TAGS)
    visible = tags.withColumnRenamed("timestamp", "ts")
    assert [r.tag for r in tags_before(visible, 40).collect()] == ["a"]
    assert tags_before(visible, 40).filter(F.col("ts") >= 40).count() == 0
