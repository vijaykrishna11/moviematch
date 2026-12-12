"""Run the whole Phase 1 pipeline on a small synthetic fixture and pin its metrics.

The fixture is deterministic, so the metrics are too. A change that moves them must update
``tests/expected/fixture_metrics.json`` on purpose (``UPDATE_EXPECTED=1 pytest ...``).
"""

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from make_fixture import generate
from moviematch import cli

pytestmark = pytest.mark.spark
EXPECTED = Path(__file__).parent / "expected" / "fixture_metrics.json"
ROOT = Path(__file__).resolve().parents[1]


def _summary(record):
    out = {}
    for model, res in record["results"].items():
        warm = res["threshold_4"]["warm"]
        out[model] = {k: round(v["mean"], 6) for k, v in sorted(warm["metrics"].items())}
        out[model]["n_users"] = warm["n_users"]
    return out


def test_pipeline_on_fixture(tmp_path, spark, monkeypatch):
    data_dir = tmp_path / "data"
    generate(data_dir / "raw" / "ml-32m", n_users=300, n_movies=200, seed=11)
    cfg = yaml.safe_load((ROOT / "configs" / "fixture.yaml").read_text())
    cfg["spark"] = {"master": "local[1]", "driver_memory": "1g", "shuffle_partitions": 2}
    cfg["eval"]["results_dir"] = str(tmp_path / "results")
    cfg_path = tmp_path / "fixture.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("MOVIEMATCH_DATA_DIR", str(data_dir))

    for command in ("validate", "etl", "split"):
        assert cli.main([command, "--config", str(cfg_path)]) == 0, command
    assert cli.main(["baselines", "--config", str(cfg_path), "--window", "test"]) == 2  # guarded
    assert cli.main(["baselines", "--config", str(cfg_path)]) == 0

    record = json.loads((tmp_path / "results" / "val" / "baselines.json").read_text())
    split = json.loads((data_dir / "splits" / "split.json").read_text())
    assert record["cutoffs"]["t_val"] == split["cutoffs"]["t_val"]
    assert record["label_window"] == [split["cutoffs"]["t_val"], split["cutoffs"]["t_test"]]
    summary = _summary(record)
    for model, m in summary.items():
        for name, value in m.items():
            if name != "n_users" and not name.startswith("novelty"):
                assert 0.0 <= value <= 1.0, (model, name, value)
    # collaborative signal exists in the fixture, so item-item should beat popularity
    assert summary["item_item_all"]["recall@50"] > summary["popularity_all_time"]["recall@50"]

    if os.environ.get("UPDATE_EXPECTED"):
        EXPECTED.parent.mkdir(exist_ok=True)
        EXPECTED.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    expected = json.loads(EXPECTED.read_text())
    assert summary.keys() == expected.keys()
    for model in expected:
        assert summary[model] == pytest.approx(expected[model], abs=1e-6), model
    shutil.rmtree(data_dir / "processed", ignore_errors=True)
