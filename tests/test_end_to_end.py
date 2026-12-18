"""Run the Phase 1 and Phase 2 pipelines on a small synthetic fixture and pin their metrics.

The fixture is deterministic, so the metrics are too. A change that moves them must update
``tests/expected/fixture_metrics*.json`` on purpose (``UPDATE_EXPECTED=1 pytest ...``).
"""

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from make_fixture import generate
from moviematch import cli

pytestmark = pytest.mark.spark
EXPECTED = Path(__file__).parent / "expected" / "fixture_metrics.json"
EXPECTED_PHASE2 = Path(__file__).parent / "expected" / "fixture_metrics_phase2.json"
ROOT = Path(__file__).resolve().parents[1]


def _summary(record):
    out = {}
    for model, res in record["results"].items():
        warm = res["threshold_4"]["warm"]
        out[model] = {k: round(v["mean"], 6) for k, v in sorted(warm["metrics"].items())}
        out[model]["n_users"] = warm["n_users"]
    return out


def _check_pinned(summary, path):
    if os.environ.get("UPDATE_EXPECTED"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    expected = json.loads(path.read_text())
    assert summary.keys() == expected.keys()
    for key in expected:
        assert summary[key] == pytest.approx(expected[key], abs=1e-6), key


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

    _check_pinned(summary, EXPECTED)

    # ---- Phase 2: ALS retrievers and the candidate union ---------------------------
    for command in ("retrieval", "candidates"):
        assert cli.main([command, "--config", str(cfg_path), "--window", "test"]) == 2, command
        assert cli.main([command, "--config", str(cfg_path)]) == 0, command
    assert cli.main(["tune-als", "--config", str(cfg_path), "--window", "test"]) == 2

    retrieval = json.loads((tmp_path / "results" / "val" / "retrieval.json").read_text())
    assert set(retrieval["results"]) == {
        "als_explicit",
        "als_implicit_binary",
        "als_implicit_centered",
    }
    phase2 = _summary(retrieval)
    for model, res in retrieval["results"].items():
        assert res["params"]["rank"] == 8, model
        assert "last_1_ratings" in res["simulated_low_history"], model
    # implicit ALS should find the fixture's taste clusters better than popularity
    assert phase2["als_implicit_binary"]["recall@50"] > summary["popularity_all_time"]["recall@50"]

    cand = json.loads((tmp_path / "results" / "val" / "candidates.json").read_text())
    warm = cand["results"]["threshold_4"]["warm"]
    union = warm["union_recall"]["mean"]
    for name, src in warm["sources"].items():
        assert union >= src[f"recall@{src['quota']}"]["mean"] - 1e-12, name
    assert warm["union_size"]["max"] <= cand["results"]["budget"]
    frame = pd.read_parquet(cand["candidates_path"])
    assert not frame.duplicated(["user_idx", "item_idx"]).any()
    assert (frame["t_c"] == split["cutoffs"]["t_val"]).all()
    phase2["candidate_union"] = {
        "union_recall": round(union, 6),
        "union_size_mean": round(warm["union_size"]["mean"], 6),
        "n_rows": cand["n_candidate_rows"],
    }
    _check_pinned(phase2, EXPECTED_PHASE2)

    # ---- Phase 3: the ranker -------------------------------------------------------
    assert cli.main(["candidates", "--config", str(cfg_path), "--window", "rank"]) == 0
    assert cli.main(["train-ranker", "--config", str(cfg_path)]) == 0
    assert cli.main(["rank", "--config", str(cfg_path), "--window", "test"]) == 2  # guarded
    assert cli.main(["rank", "--config", str(cfg_path)]) == 0
    ranking = json.loads((tmp_path / "results" / "val" / "ranking.json").read_text())
    ranked = ranking["results"]["lambdarank"]["threshold_4"]["warm"]["metrics"]
    assert 0.0 < ranked["ndcg@10"]["mean"] <= 1.0
    # re-ordering cannot change what the candidate set reaches (200 covers the whole union)
    assert ranked["recall@200"]["mean"] == pytest.approx(union)
    assert "lambdarank" not in ranking["paired_difference"]["warm"]

    # ---- Phase 4: the serving bundle gives the same lists as the offline pipeline ---
    assert cli.main(["export-serving", "--config", str(cfg_path)]) == 0
    assert cli.main(["check-serving", "--config", str(cfg_path)]) == 0
    check = json.loads((tmp_path / "results" / "serving" / "consistency.json").read_text())
    assert check["n_users"] == 20
    assert check["share_same_order"] == 1.0

    # ---- Phase 5: experiments on the validation window only -------------------------
    assert cli.main(["diversity", "--config", str(cfg_path), "--window", "test"]) == 2
    for command in ("diversity", "stretch-retrieval", "signals"):
        assert cli.main([command, "--config", str(cfg_path)]) == 0, command
    variety = json.loads((tmp_path / "results" / "val" / "diversity.json").read_text())
    rows = variety["results"]["warm"]["settings"]
    assert rows["0"]["ndcg@10"]["mean"] == pytest.approx(ranked["ndcg@10"]["mean"])
    assert rows["0.4"]["ild@10"]["mean"] >= rows["0"]["ild@10"]["mean"]
    signal = json.loads((tmp_path / "results" / "val" / "signals.json").read_text())
    assert set(signal["results"]["warm"]["rankers"]) == {"phase3", "tag_content"}

    # ---- Phase 6: the simulated A/B test, validation window only --------------------
    assert cli.main(["experiment", "--config", str(cfg_path), "--window", "test"]) == 2
    assert cli.main(["experiment", "--config", str(cfg_path)]) == 0
    exp = json.loads((tmp_path / "results" / "val" / "experiment.json").read_text())
    assert exp["window"] == "val" and exp["click_model"]["assumed"]
    assert exp["truth"]["population"] == exp["test"]["n_control"] + exp["test"]["n_treatment"]
    warm_offline = exp["offline"]["warm"]
    assert warm_offline["ndcg@10_treatment"] == pytest.approx(ranked["ndcg@10"]["mean"])
    assert exp["design"]["srm"]["ok"]
    aa = exp["sequential"]["aa_simulation"]
    assert aa["naive_peeking"] >= aa["fixed_horizon"]
    assert (tmp_path / "results" / "val" / "experiment.md").exists()
    shutil.rmtree(data_dir / "processed", ignore_errors=True)
