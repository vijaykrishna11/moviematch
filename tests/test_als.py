"""ALS retriever: Spark training, fold-in user vectors and the cutoff guard."""

import numpy as np
import pandas as pd
import pytest

from moviematch.retrieval.als import ALS, signal_values
from moviematch.retrieval.base import UserHistories

T_C = 1_000_000


def _train(n_users=60, n_items=40, per_user=15, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        taste = u % 3
        pool = np.arange(n_items)
        weights = np.where(pool % 3 == taste, 4.0, 1.0)
        items = rng.choice(pool, size=per_user, replace=False, p=weights / weights.sum())
        for j, i in enumerate(items):
            base = 4.5 if i % 3 == taste else 2.5
            r = float(np.clip(np.round((base + rng.normal(0, 0.7)) * 2) / 2, 0.5, 5.0))
            rows.append((u, int(i), r, 1000 + 10 * u + j))
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "ts"]).astype(
        {"user_idx": np.int32, "item_idx": np.int32, "rating": np.float32}
    )


def test_signal_values():
    r = np.array([1.0, 3.0, 4.0, 5.0], dtype=np.float32)
    keep, v = signal_values(r, "liked", like_threshold=4.0)
    assert keep.tolist() == [False, False, True, True] and v.tolist() == [1.0, 1.0]
    keep, v = signal_values(r, "centered", center=3.0)
    assert keep.tolist() == [True, False, True, True] and v.tolist() == [-2.0, 1.0, 2.0]
    keep, v = signal_values(r, "binary")
    assert keep.all() and (v == 1).all()
    with pytest.raises(ValueError):
        signal_values(r, "nope")
    with pytest.raises(ValueError):
        ALS(10, implicit=False, signal="binary")


@pytest.mark.spark
@pytest.mark.parametrize(
    "kwargs",
    [
        {"implicit": False, "signal": "rating", "reg_param": 0.1},
        {"implicit": True, "signal": "binary", "alpha": 10.0},
        {"implicit": True, "signal": "centered", "alpha": 5.0},
    ],
)
def test_fold_in_reproduces_spark_user_factors(spark, kwargs):
    train = _train()
    model = ALS(40, rank=6, max_iter=6, num_blocks=2, seed=1, **kwargs)
    model.fit(train, T_C, keep_user_factors=True)
    users = np.arange(60, dtype=np.int32)
    x, ok = model.user_vectors(UserHistories.from_frame(train, users))
    spark_x = np.stack([model.spark_user_factors[int(u)] for u in users])
    assert ok.all()
    # Spark stores factors as float32; the fold-in solves the same equations in float64.
    np.testing.assert_allclose(x, spark_x, rtol=1e-3, atol=1e-4)


@pytest.mark.spark
def test_als_is_deterministic(spark):
    train = _train()
    a = ALS(40, rank=6, max_iter=5, num_blocks=2, seed=1).fit(train, T_C)
    b = ALS(40, rank=6, max_iter=5, num_blocks=2, seed=1).fit(train, T_C)
    np.testing.assert_array_equal(a.item_factors, b.item_factors)


@pytest.mark.spark
def test_als_refuses_future_events_and_masks_unscorable(spark):
    train = _train()
    future = pd.DataFrame({"user_idx": [0], "item_idx": [1], "rating": [5.0], "ts": [T_C]}).astype(
        train.dtypes.to_dict()
    )
    with pytest.raises(ValueError, match="cutoff"):
        ALS(41, rank=4, max_iter=2).fit(pd.concat([train, future]), T_C)

    model = ALS(41, rank=4, max_iter=3, num_blocks=2, min_item_support=12).fit(train, T_C)
    assert not model.has_factor[40]  # item 40 was never rated
    support = np.bincount(train["item_idx"], minlength=41)
    empty = pd.DataFrame(columns=["user_idx", "item_idx", "rating", "ts"]).astype(
        train.dtypes.to_dict()
    )
    hist = UserHistories.from_frame(pd.concat([train, empty]), np.array([0, 999], np.int32))
    scores = model.score(hist)
    assert np.isinf(scores[1]).all()  # a user with no history gets no ALS scores
    assert np.isinf(scores[0, 40])
    assert np.isinf(scores[0, support < 12]).all()
    assert np.isfinite(scores[0, (support >= 12)]).all()
