import numpy as np
import pandas as pd
import pytest

from moviematch.retrieval.base import NO_ITEM, Backfill, UserHistories, remove_seen, top_k
from moviematch.retrieval.item_item import ItemItem
from moviematch.retrieval.popularity import Popularity


def _frame(rows):
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "ts"]).astype(
        {"user_idx": "int32", "item_idx": "int32", "rating": "float32", "ts": "int64"}
    )


def test_top_k_orders_breaks_ties_and_pads():
    scores = np.array([[0.1, 0.5, 0.5, -np.inf]], dtype=np.float32)
    idx, val = top_k(scores, 5)
    assert idx.tolist() == [[1, 2, 0, NO_ITEM, NO_ITEM]]
    assert np.isinf(val[0, 3:]).all()


def test_histories_are_time_ordered_and_truncate_keeps_most_recent():
    train = _frame([(0, 5, 4, 30), (0, 3, 5, 10), (0, 7, 2, 20), (1, 1, 4, 5)])
    h = UserHistories.from_frame(train, np.array([0, 1, 2]))
    assert h.items[h.row(0)].tolist() == [3, 7, 5]
    assert h.sizes().tolist() == [3, 1, 0]
    t = h.truncate_recent(2)
    assert t.items[t.row(0)].tolist() == [7, 5]
    assert t.sizes().tolist() == [2, 1, 0]


def test_remove_seen_masks_only_history_items():
    h = UserHistories.from_frame(_frame([(0, 1, 4, 1), (0, 3, 4, 2)]), np.array([0]))
    s = np.zeros((1, 5), dtype=np.float32)
    remove_seen(s, h)
    assert np.isinf(s[0, [1, 3]]).all() and np.isfinite(s[0, [0, 2, 4]]).all()


def test_popularity_never_recommends_seen_and_rejects_future_training_data():
    train = _frame([(0, 0, 5, 1), (1, 0, 5, 2), (1, 1, 4, 3), (2, 2, 4, 4), (2, 0, 1, 5)])
    pop = Popularity(n_items=4).fit(train, t_c=10)
    recs = pop.recommend(UserHistories.from_frame(train, np.array([0, 1, 3])), k=3)
    assert recs.items[0].tolist() == [1, 2, NO_ITEM]  # item 0 seen, item 3 never liked
    assert recs.items[2].tolist()[:3] == [0, 1, 2]  # user with no history gets global order
    with pytest.raises(ValueError):
        Popularity(n_items=4).fit(train, t_c=3)


def test_decayed_popularity_prefers_recent_likes():
    train = _frame([(0, 0, 5, 0), (1, 0, 5, 0), (2, 1, 5, 99 * 86_400)])
    pop = Popularity(n_items=2, variant="decayed", half_life_days=1).fit(train, t_c=100 * 86_400)
    assert pop.item_scores[1] > pop.item_scores[0]


def test_item_item_finds_co_rated_items_and_backfill_fills_lists():
    rows = []
    for u in range(20):  # items 0 and 1 always co-occur; items 2 and 3 co-occur
        a, b = (0, 1) if u % 2 == 0 else (2, 3)
        rows += [(u, a, 5, u * 10), (u, b, 5, u * 10 + 1)]
    train = _frame(rows)
    ii = ItemItem(n_items=5, neighbors=2, min_item_support=1, shrinkage=0).fit(train, t_c=10_000)
    nbrs, _ = ii.neighbors_of(0)
    assert nbrs[0] == 1
    test_user = _frame([(99, 0, 5, 9_999)])
    h = UserHistories.from_frame(test_user, np.array([99]))
    recs = ii.recommend(h, k=3)
    assert recs.items[0, 0] == 1 and recs.items[0, 1] == NO_ITEM
    filled = Backfill(ii, Popularity(n_items=5)).fit(train, t_c=10_000).recommend(h, k=3)
    assert filled.items[0, 0] == 1  # primary first
    assert NO_ITEM not in filled.items[0].tolist()
    assert 0 not in filled.items[0].tolist()  # seen item never comes back through backfill
