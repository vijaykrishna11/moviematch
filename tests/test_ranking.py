"""Ranker features (point in time), labels, training and list building."""

import numpy as np
import pandas as pd
import pytest

from moviematch.ranking.features import build_features, item_table
from moviematch.ranking.ranker import (
    candidate_labels,
    rank_candidates,
    rrf_score,
    source_order_score,
    train_ranker,
)
from moviematch.retrieval.base import NO_ITEM, UserHistories

DAY = 86_400
T_C = 400 * DAY
MOVIES = pd.DataFrame(
    {
        "item_idx": [0, 1, 2],
        "genres": [["Drama"], ["Comedy"], ["Comedy", "Drama"]],
        "release_year": [1990.0, 2000.0, np.nan],
    }
)
TRAIN = pd.DataFrame(
    {
        "user_idx": np.array([0, 0, 1], np.int32),
        "item_idx": np.array([0, 1, 1], np.int32),
        "rating": np.array([5.0, 3.0, 4.0], np.float32),
        "ts": np.array([T_C - DAY * 100, T_C - DAY * 10, T_C - DAY * 20], np.int64),
    }
)
CANDS = pd.DataFrame(
    {
        "user_idx": np.array([0, 1, 2], np.int32),
        "item_idx": np.array([2, 2, 2], np.int32),
        "rank__a": [0, -1, 1],
        "score__a": np.array([0.5, np.nan, 0.1], np.float32),
        "rank__popularity": [3, 4, 5],
        "score__popularity": np.array([3.0, 3.0, 3.0], np.float32),
        "n_sources": np.array([2, 1, 2], np.int16),
    }
)


def _frame(train=TRAIN):
    hist = UserHistories.from_frame(train, np.array([0, 1, 2]))
    x, names = build_features(CANDS, train, MOVIES, hist, 3, T_C)
    return pd.DataFrame(x, columns=names)


def test_feature_values():
    f = _frame()
    assert f.loc[0, "user_mean_rating"] == 4.0
    assert f.loc[0, "user_days_since_last"] == 10
    assert f.loc[0, "user_mean_year"] == 1995
    # user 0 rates Drama one above and Comedy one below their mean, so the mix cancels out
    assert f.loc[0, "genre_liking"] == pytest.approx(0.0, abs=1e-6)
    assert f.loc[0, "genre_share"] == pytest.approx(0.5)
    assert np.isnan(f.loc[1, "rank__a"]) and np.isnan(f.loc[1, "score__a"])
    # user 2 is new: no history features, but the candidate still has its source features
    assert np.isnan(f.loc[2, "user_mean_rating"]) and np.isnan(f.loc[2, "genre_liking"])
    assert f.loc[2, "user_log_history"] == 0 and f.loc[2, "rank__a"] == 1


def test_item_features():
    items = item_table(TRAIN, MOVIES, 3, T_C)
    assert items["item_log_liked_30d"][1] == pytest.approx(np.log(2))
    assert items["item_log_liked_90d"][0] == 0  # liked 100 days ago
    assert items["item_days_since_first"][0] == 100
    assert np.isnan(items["item_days_since_first"][2])  # never rated


def test_features_refuse_events_at_the_query_moment():
    late = TRAIN.copy()
    late.loc[0, "ts"] = T_C
    with pytest.raises(ValueError, match="query moment"):
        _frame(late)


def test_candidate_labels_use_the_threshold():
    labels = pd.DataFrame({"user_idx": [0, 1, 2], "item_idx": [2, 2, 1], "rating": [4.0, 3.5, 5.0]})
    assert candidate_labels(CANDS, labels, 3, 4.0).tolist() == [1, 0, 0]


def test_rank_candidates_orders_cuts_and_pads():
    c = pd.DataFrame({"user_idx": [0, 0, 0, 2], "item_idx": [4, 5, 6, 7]})
    r = rank_candidates(c, np.array([0.1, 0.9, 0.9, 1.0]), np.array([0, 1, 2]), k=2)
    assert r.items.tolist() == [[5, 6], [NO_ITEM, NO_ITEM], [7, NO_ITEM]]


def test_untrained_orders():
    c = pd.DataFrame({"rank__a": [1, 0, -1, -1], "rank__p": [0, -1, 2, 1]})
    s = source_order_score(c, "a", "p")
    assert np.argsort(-s).tolist() == [1, 0, 3, 2]
    assert np.argmax(rrf_score(c, ["a", "p"])) == 0  # the only one both sources proposed


def test_training_learns_a_signal_and_is_repeatable():
    rng = np.random.default_rng(0)
    users = np.repeat(np.arange(80), 30)
    x = rng.normal(size=(len(users), 3)).astype(np.float32)
    y = (x[:, 1] + 0.3 * rng.normal(size=len(users)) > 1.2).astype(np.int8)
    conf = {
        "params": {"learning_rate": 0.1, "min_data_in_leaf": 10, "num_threads": 1},
        "grid": {"num_leaves": [4, 8]},
        "num_boost_round": 40,
        "early_stopping_rounds": 10,
    }
    runs = [train_ranker(x, ["a", "b", "c"], y, users, users >= 0, conf) for _ in range(2)]
    info = runs[0][1]
    assert len(info["trials"]) == 2
    assert info["best"]["holdout_ndcg@10"] > 0.8
    assert next(iter(info["feature_gain_share"])) == "b"
    assert np.array_equal(runs[0][0].predict(x), runs[1][0].predict(x))
