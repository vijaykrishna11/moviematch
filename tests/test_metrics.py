import numpy as np
import pytest
import scipy.sparse as sp

from moviematch.eval import metrics as M
from moviematch.retrieval.base import NO_ITEM


def _rel(rows: list[list[int]], n_items: int = 10) -> sp.csr_matrix:
    r = [i for i, items in enumerate(rows) for _ in items]
    c = [j for items in rows for j in items]
    return sp.csr_matrix((np.ones(len(r), bool), (r, c)), shape=(len(rows), n_items))


def test_hits_matrix_handles_padding():
    recs = np.array([[1, 2, NO_ITEM], [3, 4, 5]])
    hits = M.hits_matrix(recs, _rel([[2], [5, 9]]))
    assert hits.tolist() == [[False, True, False], [False, False, True]]


def test_recall_hitrate_ndcg_map_by_hand():
    hits = np.array([[True, False, True, False]])
    n_rel = np.array([3])
    assert M.recall_at_k(hits, n_rel, 4)[0] == pytest.approx(2 / 3)
    assert M.hit_rate_at_k(hits, 1)[0] == 1.0
    dcg = 1 / np.log2(2) + 1 / np.log2(4)
    idcg = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert M.ndcg_at_k(hits, n_rel, 4)[0] == pytest.approx(dcg / idcg)
    # precision at hit ranks: 1/1 and 2/3, divided by min(3, 4)
    assert M.map_at_k(hits, n_rel, 4)[0] == pytest.approx((1 + 2 / 3) / 3)


def test_ndcg_is_one_for_perfect_list_and_zero_without_hits():
    perfect = np.array([[True, True, False]])
    assert M.ndcg_at_k(perfect, np.array([2]), 3)[0] == pytest.approx(1.0)
    assert M.ndcg_at_k(np.zeros((1, 3), bool), np.array([2]), 3)[0] == 0.0


def test_coverage_gini_and_novelty():
    recs = np.array([[0, 1], [0, 1]])
    assert M.catalog_coverage(recs, 4) == 0.5
    assert M.gini(recs, np.arange(4)) > M.gini(np.array([[0, 1], [2, 3]]), np.arange(4))
    assert M.gini(np.array([[0, 1], [2, 3]]), np.arange(4)) == pytest.approx(0.0)
    raters = np.array([99, 0, 5, 5])
    nov = M.novelty(np.array([[0], [1]]), raters, n_users=99)
    assert nov[1] > nov[0]


def test_intra_list_diversity():
    genres = np.array([[1, 0], [1, 0], [0, 1]])
    same = M.intra_list_diversity(np.array([[0, 1]]), genres)
    diff = M.intra_list_diversity(np.array([[0, 2]]), genres)
    assert same[0] == pytest.approx(0.0)
    assert diff[0] == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.random.default_rng(1).random(500)
    lo, hi = M.bootstrap_ci(x, n_boot=200, seed=3)
    assert lo < x.mean() < hi
    assert (lo, hi) == M.bootstrap_ci(x, n_boot=200, seed=3)
