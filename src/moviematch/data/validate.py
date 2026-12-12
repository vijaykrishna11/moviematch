"""Data validation for the raw MovieLens files.

Every check returns a record ``{name, value, ok, severity}``. ``error`` checks stop the pipeline;
``warn`` checks are reported (for example, titles without a parsable release year).
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from moviematch.data.schemas import VALID_RATINGS

YEAR_RE = r"\((\d{4})(?:[-–]\d{0,4})?\)\s*$"


def _check(name: str, value: Any, ok: bool, severity: str = "error") -> dict[str, Any]:
    return {"name": name, "value": value, "ok": bool(ok), "severity": severity}


def _null_counts(df: DataFrame) -> dict[str, int]:
    row = df.select([F.sum(F.col(c).isNull().cast("long")).alias(c) for c in df.columns]).first()
    assert row is not None
    return {c: int(row[c] or 0) for c in df.columns}


def validate(tables: dict[str, DataFrame], cfg: dict[str, Any]) -> dict[str, Any]:
    ratings, tags, movies, links = (tables[k] for k in ("ratings", "tags", "movies", "links"))
    min_ts = int(cfg.get("min_timestamp", 0))
    max_ts = int(cfg.get("max_timestamp", 2**62))
    expected = cfg.get("expected_counts") or {}
    checks: list[dict[str, Any]] = []

    # ---- counts ---------------------------------------------------------------------
    counts = {name: df.count() for name, df in tables.items()}
    for name, n in counts.items():
        want = expected.get(name)
        checks.append(_check(f"{name}.rows", n, want is None or n == want))

    # ---- nulls (includes values that failed to parse against the schema) ----------
    for name, df in tables.items():
        severity = "warn" if name == "links" else "error"
        for col, n in _null_counts(df).items():
            checks.append(_check(f"{name}.nulls.{col}", n, n == 0, severity))

    # ---- ratings --------------------------------------------------------------------
    r = ratings.agg(
        F.sum((~F.col("rating").isin(*VALID_RATINGS)).cast("long")).alias("bad_rating"),
        F.sum(((F.col("timestamp") < min_ts) | (F.col("timestamp") > max_ts)).cast("long")).alias(
            "bad_ts"
        ),
        F.sum(((F.col("userId") <= 0) | (F.col("movieId") <= 0)).cast("long")).alias("bad_id"),
        F.countDistinct("userId").alias("users"),
        F.countDistinct("movieId").alias("rated_movies"),
        F.min("timestamp").alias("min_ts"),
        F.max("timestamp").alias("max_ts"),
    ).first()
    assert r is not None
    checks.append(
        _check("ratings.rating_outside_half_steps", int(r.bad_rating or 0), not r.bad_rating)
    )
    checks.append(_check("ratings.timestamp_out_of_range", int(r.bad_ts or 0), not r.bad_ts))
    checks.append(_check("ratings.non_positive_ids", int(r.bad_id or 0), not r.bad_id))
    want_users = expected.get("users")
    checks.append(_check("ratings.distinct_users", int(r.users), want_users in (None, r.users)))
    checks.append(_check("ratings.min_timestamp", int(r.min_ts), True, "info"))
    checks.append(_check("ratings.max_timestamp", int(r.max_ts), True, "info"))

    dup = ratings.groupBy("userId", "movieId").count().filter("count > 1").count()
    checks.append(_check("ratings.duplicate_user_movie_pairs", dup, dup == 0))

    movie_ids = movies.select("movieId").distinct()
    orphan_r = ratings.select("movieId").distinct().join(movie_ids, "movieId", "left_anti").count()
    orphan_t = tags.select("movieId").distinct().join(movie_ids, "movieId", "left_anti").count()
    checks.append(_check("ratings.movie_ids_missing_from_movies", orphan_r, orphan_r == 0))
    checks.append(_check("tags.movie_ids_missing_from_movies", orphan_t, orphan_t == 0))

    # ---- tags -----------------------------------------------------------------------
    t = tags.agg(
        F.sum((F.trim(F.col("tag")) == "").cast("long")).alias("empty"),
        F.sum(((F.col("timestamp") < min_ts) | (F.col("timestamp") > max_ts)).cast("long")).alias(
            "bad_ts"
        ),
    ).first()
    assert t is not None
    checks.append(_check("tags.empty_text", int(t.empty or 0), not t.empty, "warn"))
    checks.append(_check("tags.timestamp_out_of_range", int(t.bad_ts or 0), not t.bad_ts))

    # ---- movies ---------------------------------------------------------------------
    dup_m = movies.groupBy("movieId").count().filter("count > 1").count()
    checks.append(_check("movies.duplicate_movie_ids", dup_m, dup_m == 0))
    m = movies.agg(
        F.sum((F.regexp_extract("title", YEAR_RE, 1) == "").cast("long")).alias("no_year"),
        F.sum((F.col("genres") == "(no genres listed)").cast("long")).alias("no_genres"),
    ).first()
    assert m is not None
    checks.append(_check("movies.title_without_year", int(m.no_year or 0), True, "warn"))
    checks.append(_check("movies.no_genres_listed", int(m.no_genres or 0), True, "warn"))
    unrated = movie_ids.join(ratings.select("movieId").distinct(), "movieId", "left_anti").count()
    checks.append(_check("movies.never_rated", unrated, True, "info"))

    failed = [c["name"] for c in checks if c["severity"] == "error" and not c["ok"]]
    return {"counts": counts, "checks": checks, "failed": failed, "ok": not failed}
