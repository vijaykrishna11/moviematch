"""Explicit schemas for the MovieLens CSV files (see the ml-32m README for column meanings)."""

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

RATINGS = StructType(
    [
        StructField("userId", IntegerType(), nullable=True),
        StructField("movieId", IntegerType(), nullable=True),
        StructField("rating", DoubleType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)

TAGS = StructType(
    [
        StructField("userId", IntegerType(), nullable=True),
        StructField("movieId", IntegerType(), nullable=True),
        StructField("tag", StringType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ]
)

MOVIES = StructType(
    [
        StructField("movieId", IntegerType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("genres", StringType(), nullable=True),
    ]
)

LINKS = StructType(
    [
        StructField("movieId", IntegerType(), nullable=True),
        StructField("imdbId", StringType(), nullable=True),
        StructField("tmdbId", StringType(), nullable=True),
    ]
)

FILES = {"ratings": RATINGS, "tags": TAGS, "movies": MOVIES, "links": LINKS}

VALID_RATINGS = tuple(x / 2 for x in range(1, 11))  # 0.5 .. 5.0 in half steps
