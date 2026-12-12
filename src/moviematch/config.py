"""Configuration loading.

One YAML file drives a whole run. Paths may use ``${MOVIEMATCH_DATA_DIR}`` and ``~``; the data
directory must live outside the repository so raw MovieLens files are never committed.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DATA_DIR = "~/moviematch-data"


def _expand(value: str) -> str:
    if "${MOVIEMATCH_DATA_DIR}" in value:
        value = value.replace(
            "${MOVIEMATCH_DATA_DIR}", os.environ.get("MOVIEMATCH_DATA_DIR", DEFAULT_DATA_DIR)
        )
    return os.path.expanduser(os.path.expandvars(value))


@dataclass(frozen=True)
class Config:
    """Thin wrapper around the parsed YAML with path helpers."""

    raw: dict[str, Any]
    source: Path
    name: str = field(default="")

    @classmethod
    def load(cls, path: str | Path) -> Config:
        p = Path(path)
        with p.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError(f"Config {p} must be a mapping")
        return cls(raw=raw, source=p, name=str(raw.get("name", p.stem)))

    def section(self, key: str) -> dict[str, Any]:
        value = self.raw.get(key, {})
        if not isinstance(value, dict):
            raise ValueError(f"Config section {key!r} must be a mapping")
        return value

    # ---- paths -------------------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return Path(_expand(str(self.section("data").get("data_dir", DEFAULT_DATA_DIR))))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / str(self.section("data").get("dataset", "ml-32m"))

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def splits_dir(self) -> Path:
        return self.data_dir / "splits"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def results_dir(self) -> Path:
        out = self.section("eval").get("results_dir", f"results/{self.name}")
        return Path(_expand(str(out)))

    def hash(self) -> str:
        """Stable short hash of the parsed config, recorded with every run."""
        blob = json.dumps(self.raw, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]
