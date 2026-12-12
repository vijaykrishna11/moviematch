"""Choose global chronological cutoffs from the timestamp distribution.

Three windows of equal length ``W`` months end at the last timestamp in the data::

    ... train ... | t_rank -- ranker window -- | t_val -- validation -- | t_test -- test -- end]

``t_test`` is the first day of the month that lies ``W`` months before the month of the last
rating, so every cutoff falls on a month boundary (UTC). Explicit dates in the config override the
rule; ``make split-stats`` prints the monthly counts used to pick or check them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

WINDOWS = ("rank", "val", "test")


def to_ts(value: str | datetime) -> int:
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def to_iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _month_start_minus(ts: int, months: int) -> datetime:
    dt = datetime.fromtimestamp(ts, tz=UTC)
    total = dt.year * 12 + (dt.month - 1) - months
    return datetime(total // 12, total % 12 + 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Cutoffs:
    t_rank: int
    t_val: int
    t_test: int
    t_end: int  # exclusive upper bound: last timestamp + 1

    def window(self, name: str) -> tuple[int, int]:
        """Return the [start, end) bounds of a window; its query moment is the start."""
        bounds = {
            "rank": (self.t_rank, self.t_val),
            "val": (self.t_val, self.t_test),
            "test": (self.t_test, self.t_end),
        }
        return bounds[name]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = asdict(self)
        d.update({f"{k}_iso": to_iso(v) for k, v in asdict(self).items()})
        return d


def choose_cutoffs(max_ts: int, split_cfg: dict[str, Any]) -> Cutoffs:
    explicit = split_cfg.get("cutoffs") or {}
    t_end = max_ts + 1
    if explicit:
        c = Cutoffs(
            t_rank=to_ts(explicit["rank"]),
            t_val=to_ts(explicit["val"]),
            t_test=to_ts(explicit["test"]),
            t_end=t_end,
        )
    else:
        w = int(split_cfg.get("window_months", 12))
        t_test = _month_start_minus(max_ts, w)
        t_val = _month_start_minus(int(t_test.timestamp()), w)
        t_rank = _month_start_minus(int(t_val.timestamp()), w)
        c = Cutoffs(int(t_rank.timestamp()), int(t_val.timestamp()), int(t_test.timestamp()), t_end)
    if not (c.t_rank < c.t_val < c.t_test < c.t_end):
        raise ValueError(f"Cutoffs must increase: {c}")
    return c


def monthly_stats(ratings: DataFrame) -> pd.DataFrame:
    """Ratings, active users and first-time users per calendar month (UTC)."""
    month = F.date_format(F.from_unixtime("ts"), "yyyy-MM")
    first = ratings.groupBy("user_id").agg(F.min("ts").alias("first_ts"))
    per_month = (
        ratings.withColumn("month", month)
        .groupBy("month")
        .agg(F.count("*").alias("ratings"), F.countDistinct("user_id").alias("active_users"))
    )
    new_users = (
        first.withColumn("month", F.date_format(F.from_unixtime("first_ts"), "yyyy-MM"))
        .groupBy("month")
        .agg(F.count("*").alias("new_users"))
    )
    out = per_month.join(new_users, "month", "left").fillna(0).orderBy("month").toPandas()
    return out
