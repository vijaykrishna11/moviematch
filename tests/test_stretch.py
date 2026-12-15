"""Phase 5: variety re-ranking, tag content and the two-tower model."""

import numpy as np
import pandas as pd
import pytest

from moviematch.ranking.diversity import diversify, genre_similarity
from moviematch.retrieval.base import NO_ITEM, Recommendations, UserHistories
from moviematch.retrieval.tag_content import TagContent, tag_vectors

DAY = 86_400
T_C = 1000 * DAY
GENRES = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)


def _recs(items, scores):
    return Recommendations(
        np.array([0]), np.array([items], np.int32), np.array([scores], np.float32)
    )


def test_genre_similarity():
    sim = genre_similarity(np.array([[0, 1, 3, 4]]), GENRES)[0]
    assert sim[0, 1] == 1 and sim[0, 2] == 0
    assert sim[3, 3] == 0  # no genres: nothing says the movies are alike


def test_diversify_moves_a_different_genre_up():
    recs = _recs([0, 1, 2, 3, NO_ITEM], [4.0, 3.9, 3.8, 3.0, -np.inf])
    assert diversify(recs, GENRES, 0.0) is recs
    out = diversify(recs, GENRES, 0.6, k=2, pool=5)
    assert out.items[0].tolist() == [0, 3, 1, 2, NO_ITEM]  # the rest keeps the ranker's order
    assert out.scores[0][:2].tolist() == [4.0, 3.0]
    assert recs.items[0].tolist() == [0, 1, 2, 3, NO_ITEM]  # the input is not changed
    with pytest.raises(ValueError, match="diversity"):
        diversify(recs, GENRES, 1.0)


def test_diversify_handles_short_lists_and_equal_scores():
    recs = _recs([0, 1, NO_ITEM, NO_ITEM], [1.0, 1.0, -np.inf, -np.inf])
    out = diversify(recs, GENRES, 0.3, k=4)
    assert out.items[0].tolist() == [0, 1, NO_ITEM, NO_ITEM]
    empty = _recs([NO_ITEM, NO_ITEM], [-np.inf, -np.inf])
    assert diversify(empty, GENRES, 0.3).items[0].tolist() == [NO_ITEM, NO_ITEM]


MOVIES = pd.DataFrame(
    {"item_idx": range(4), "genres": [["Drama"], [], [], []], "release_year": [1999.0] * 4}
)
TAGS = pd.DataFrame(
    [
        (1, 0, "space", 5),
        (1, 0, "space", 6),
        (1, 1, "space", 5),
        (1, 2, "heist", 5),
        (1, 3, "heist", 5),
        (1, 2, "space", T_C),
    ],
    columns=["user_id", "item_idx", "tag_norm", "ts"],
)


def test_tag_vectors_ignore_later_tags():
    early = TAGS[TAGS["ts"] < T_C]
    full = tag_vectors(TAGS, MOVIES, 4, T_C, min_movies=2)
    assert (full != tag_vectors(early, MOVIES, 4, T_C, min_movies=2)).nnz == 0
    sim = (full @ full.T).toarray()
    assert sim[0, 1] > 0 and sim[1, 2] == 0
    assert np.diag(sim) == pytest.approx(1.0)


def _ratings(n_users=60, seed=0):
    """Two groups of users who each rate only their half of 20 movies."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        picks = rng.choice(10, 7, replace=False) + 10 * (u % 2)
        rows += [(u, i, 4.5, T_C - DAY * (50 - j)) for j, i in enumerate(picks)]
    frame = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "ts"])
    return frame.astype({"user_idx": np.int32, "item_idx": np.int32, "rating": np.float32})


def test_tag_content_recommends_shared_tags():
    train = pd.DataFrame({"user_idx": [0], "item_idx": [0], "rating": [5.0], "ts": [T_C - 1]})
    model = TagContent(4, TAGS, MOVIES, min_movies=2, min_item_support=0).fit(train, T_C)
    hist = UserHistories.from_frame(train, np.array([0, 1]))
    recs = model.recommend(hist, 3)
    assert recs.items[0].tolist() == [1, NO_ITEM, NO_ITEM]
    assert (recs.items[1] == NO_ITEM).all()  # a new user has no profile
    with pytest.raises(ValueError, match="cutoff"):
        model.fit(train.assign(ts=T_C), T_C)


def test_two_tower_learns_groups_and_ignores_new_users():
    pytest.importorskip("torch")
    from moviematch.retrieval.two_tower import TwoTower

    train = _ratings()
    movies = pd.DataFrame(
        {"item_idx": range(21), "genres": [["Drama"]] * 21, "release_year": [2000.0] * 21}
    )
    kw = dict(dim=8, history=5, min_item_support=3, batch_size=64, epochs=25, lr=0.02)
    model = TwoTower(21, movies, **kw).fit(train, T_C)
    hist = UserHistories.from_frame(train, np.array([0, 1, 99]))
    recs = model.recommend(hist, 3)
    assert (recs.items[0] < 10).all()
    assert ((recs.items[1] >= 10) & (recs.items[1] < 20)).all()  # movie 20 has no ratings
    assert (recs.items[2] == NO_ITEM).all()
    again = TwoTower(21, movies, **kw).fit(train, T_C)
    assert again.item_vectors == pytest.approx(model.item_vectors, abs=1e-4)
    with pytest.raises(ValueError, match="cutoff"):
        model.fit(train.assign(ts=T_C), T_C)


def test_two_tower_window_holds_only_earlier_ratings():
    pytest.importorskip("torch")
    from moviematch.retrieval.two_tower import TwoTower

    model = TwoTower(5, MOVIES, history=3)
    items = np.array([7, 1, 2, 3, 4])  # position 0 belongs to another user
    idx, _, mask = model._window(np.array([3]), np.array([1]), items, np.ones(5, np.float32))
    assert idx[0][mask[0]].tolist() == [2, 1]  # newest first, without position 3 itself
