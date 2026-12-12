from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def spark() -> Iterator[object]:
    from moviematch.spark import get_spark

    session = get_spark({"master": "local[1]", "driver_memory": "1g", "shuffle_partitions": 2})
    yield session
    session.stop()
