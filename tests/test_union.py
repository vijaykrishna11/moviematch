"""Candidate union: merging, per-source columns and the reach it reports."""

import numpy as np
import pandas as pd

from moviematch.candidates.union import build_union, evaluate_union
from moviematch.retrieval.base import NO_ITEM, Recommendations


def _recs(items):
    items = np.array(items, dtype=np.int32)
    scores = np.where(items >= 0, -np.arange(items.shape[1], dtype=np.float32), -np.inf)
    return Recommendations(np.array([0, 1], np.int32), items, scores.astype(np.float32))


def test_union_merges_and_keeps_each_source_rank():
    recs = {
        "a": _recs([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "b": _recs([[3, 9, 1, 2], [5, NO_ITEM, NO_ITEM, NO_ITEM]]),
    }
    c = build_union(recs, {"a": 2, "b": 3}, n_items=10)
    u0 = c[c.user_idx == 0].set_index("item_idx")
    assert sorted(u0.index) == [1, 2, 3, 9]
    assert u0.loc[1, "rank__a"] == 0 and u0.loc[1, "rank__b"] == 2
    assert u0.loc[3, "rank__a"] == -1 and np.isnan(u0.loc[3, "score__a"])
    assert u0.loc[1, "n_sources"] == 2 and u0.loc[9, "n_sources"] == 1
    u1 = c[c.user_idx == 1]
    assert sorted(u1.item_idx) == [5, 6]  # padding is never a candidate


def test_fill_uses_spare_slots_in_quota_proportion():
    recs = {
        "a": _recs([[1, 2, 3, 4], [NO_ITEM] * 4]),
        "b": _recs([[1, 2, 5, 6], [5, 6, 7, 8]]),
    }
    quotas = {"a": 3, "b": 1}
    c = build_union(recs, quotas, n_items=10, fill=True)
    # user 0: the quotas give {1, 2, 3}; the spare slot goes to 4 (4/3) before 5 (3/1)
    u0 = c[c.user_idx == 0].set_index("item_idx")
    assert sorted(u0.index) == [1, 2, 3, 4]
    # ranks past the quota are kept, since each source is read to the whole budget
    assert u0.loc[2, "rank__b"] == 1 and u0.loc[2, "n_sources"] == 2
    # user 1 has one working source, which fills the whole budget
    assert sorted(c[c.user_idx == 1].item_idx) == [5, 6, 7, 8]


def test_fill_keeps_every_quota_item_and_respects_the_budget():
    rng = np.random.default_rng(0)
    recs = {s: _recs([rng.permutation(40)[:15], rng.permutation(40)[:15]]) for s in ("a", "b", "c")}
    quotas = {"a": 7, "b": 5, "c": 3}
    plain = build_union(recs, quotas, n_items=40)
    filled = build_union(recs, quotas, n_items=40, fill=True)
    pairs = [set(zip(f.user_idx, f.item_idx, strict=True)) for f in (plain, filled)]
    assert pairs[0] <= pairs[1]
    assert (filled.groupby("user_idx").size() == 15).all()
    assert not filled.duplicated(["user_idx", "item_idx"]).any()


def test_union_reach_and_unique_hits():
    recs = {
        "a": _recs([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "b": _recs([[3, 9, 1, 2], [5, 4, 3, 2]]),
    }
    quotas = {"a": 2, "b": 2}
    cands = build_union(recs, quotas, n_items=10)
    queries = pd.DataFrame({"user_idx": [0, 1], "cohort": ["warm", "warm"]})
    labels = pd.DataFrame({"user_idx": [0, 0, 1, 1], "item_idx": [2, 9, 6, 7], "rating": 4.5})
    out = evaluate_union(cands, recs, quotas, queries, labels, 10, n_boot=10)
    w = out["threshold_4"]["warm"]
    # user 0: union {1,2,3,9} finds 2 (a) and 9 (b): 2/2; user 1: union {5,6,4} finds 6: 1/2
    assert w["union_recall"]["mean"] == 0.75
    assert w["union_size"]["mean"] == 3.5
    sa, sb = w["sources"]["a"], w["sources"]["b"]
    assert sa["recall@2"]["mean"] == 0.5 and sb["recall@2"]["mean"] == 0.25
    assert sa["share_of_union_hits_only_this_source"] == 2 / 3
    assert sb["share_of_union_hits_only_this_source"] == 1 / 3
    # at the full 4-slot budget, a alone reaches 2 and 6, 7: (1/2 + 2/2) / 2
    assert sa["recall@4"]["mean"] == 0.75
