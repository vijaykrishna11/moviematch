"""Read the raw MovieLens CSVs with explicit schemas."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from moviematch.data import schemas


def read_raw(spark: SparkSession, raw_dir: Path, name: str) -> DataFrame:
    """Read one MovieLens CSV. Malformed values become nulls so validation can count them."""
    schema = schemas.FILES[name]
    return (
        spark.read.option("header", "true")
        .option("mode", "PERMISSIVE")
        .option("quote", '"')
        .option("escape", '"')
        .option("encoding", "UTF-8")
        .schema(schema)
        .csv(str(raw_dir / f"{name}.csv"))
    )


def read_all_raw(spark: SparkSession, raw_dir: Path) -> dict[str, DataFrame]:
    return {name: read_raw(spark, raw_dir, name) for name in schemas.FILES}
