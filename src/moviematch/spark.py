"""Local-mode Spark session factory.

Spark runs in ``local[*]`` mode on one machine. Nothing in this project is distributed or
production scale; Spark is used because it gives repeatable, schema-checked batch ETL that
would carry over to a cluster unchanged.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import SparkSession


def get_spark(conf: dict[str, Any] | None = None, app_name: str = "moviematch") -> SparkSession:
    conf = dict(conf or {})
    master = str(conf.pop("master", "local[*]"))
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(conf.pop("shuffle_partitions", 64)))
        .config("spark.driver.memory", str(conf.pop("driver_memory", "8g")))
    )
    for key, value in conf.items():
        builder = builder.config(key, str(value))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
