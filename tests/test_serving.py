"""The serving engine and API on a hand-made bundle (no Spark)."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from moviematch.ranking.features import feature_matrix, genre_matrix, genre_names, item_table
from moviematch.retrieval import registry
from moviematch.retrieval.base import UserHistories
from moviematch.serving.api import create_app
from moviematch.serving.bundle import load, retriever_arrays

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400
T_C = 1_600_000_000
N_ITEMS = 40
SPECS = [
    {"name": "ii", "type": "item_item", "signal": "liked", "neighbors": 10, "min_item_support": 1},
    {"name": "als", "type": "als", "signal": "centered", "rank": 4},
    {"name": "pop", "type": "popularity", "variant": "decayed"},
]
QUOTAS = {"ii": 8, "als": 8, "pop": 4}


@pytest.fixture(scope="module")
def bundle_path(tmp_path_factory):
    """Two taste groups: users of one group like even items, the other odd items."""
    rng = np.random.default_rng(0)
    rows = [
        (u, i, 5.0 if i % 2 == u % 2 else 2.0, T_C - int(rng.integers(1, 200)) * DAY)
        for u in range(30)
        for i in rng.choice(N_ITEMS, 14, replace=False)
    ]
    train = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "ts"])
    train = train.astype({"user_idx": np.int32, "item_idx": np.int32, "rating": np.float32})
    train = train.sort_values(["user_idx", "ts", "item_idx"]).reset_index(drop=True)
    movies = pd.DataFrame(
        {
            "item_idx": range(N_ITEMS),
            "movie_id": [100 + i for i in range(N_ITEMS)],
            "title": ["Matrix, The (1999)", *(f"Film {i} (2000)" for i in range(1, N_ITEMS))],
            "release_year": [1999.0, np.nan, *([2000.0] * (N_ITEMS - 2))],
            "genres": [["Action"] if i % 2 == 0 else ["Drama"] for i in range(N_ITEMS)],
            "n_ratings": np.bincount(train["item_idx"], minlength=N_ITEMS),
        }
    )
    out = tmp_path_factory.mktemp("serving")
    (out / "retrievers").mkdir()
    for spec in SPECS:
        model = registry.build(dict(spec), N_ITEMS)
        if spec["type"] == "als":  # factors a Spark fit could have produced
            model.item_factors = rng.normal(size=(N_ITEMS, 4)).astype(np.float32)
            model.has_factor[:] = model.scorable[:] = True
            y = model.item_factors.astype(np.float64)
            model.yty = y.T @ y
        else:
            model.fit(train, T_C)
        np.savez(out / "retrievers" / f"{spec['name']}.npz", **retriever_arrays(model))
    per_item = item_table(train, movies, N_ITEMS, T_C)
    genres = genre_matrix(movies, N_ITEMS)
    np.savez(out / "item_features.npz", genre_matrix=genres, **per_item)
    movies.to_parquet(out / "movies.parquet")
    demo = train[train["user_idx"] < 3].assign(user_id=lambda d: d["user_idx"] + 1)
    demo.to_parquet(out / "demo_history.parquet")

    cands = pd.DataFrame({"user_idx": np.int32(0), "item_idx": np.arange(N_ITEMS, dtype=np.int32)})
    for s in SPECS:
        cands[f"rank__{s['name']}"] = np.arange(N_ITEMS)
        cands[f"score__{s['name']}"] = -np.arange(N_ITEMS, dtype=np.float32)
    cands["n_sources"] = 3
    hist = UserHistories.from_frame(train, np.array([0]))
    x, names = feature_matrix(cands, per_item, genres, hist, T_C)
    params = {"objective": "regression", "min_data_in_leaf": 2, "verbosity": -1}
    ranker = lgb.train(
        params, lgb.Dataset(x, -np.arange(N_ITEMS), feature_name=names), num_boost_round=5
    )
    ranker.save_model(str(out / "model.txt"))
    meta = {
        "n_items": N_ITEMS,
        "t_c": T_C,
        "t_c_iso": "2020-09-13T12:26:40+00:00",
        "like_threshold": 4.0,
        "fill": True,
        "sources": [{"name": s["name"], "quota": QUOTAS[s["name"]], "spec": s} for s in SPECS],
        "features": names,
        "item_feature_names": list(per_item),
        "genre_names": genre_names(movies),
        "git_commit": "test",
    }
    (out / "meta.json").write_text(json.dumps(meta))
    return out


@pytest.fixture(scope="module")
def client(bundle_path):
    return TestClient(create_app(bundle_path))


def _recommend(client, **body):
    r = client.post("/recommendations", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_known_user_gets_unseen_movies_with_true_reasons(client):
    seen = {m["movie_id"]: m["rating"] for m in client.get("/users/1?limit=1000").json()["ratings"]}
    body = _recommend(client, user_id=1, k=10)
    recs = body["recommendations"]
    assert body["history_size"] == len(seen)
    assert len(recs) == 10 == len({m["movie_id"] for m in recs})
    assert not {m["movie_id"] for m in recs} & set(seen)
    assert [m["rank"] for m in recs] == list(range(1, 11))
    scores = [m["score"] for m in recs]
    assert scores == sorted(scores, reverse=True)
    similar = [r for m in recs for r in m["reasons"] if r["code"] == "similar_to_rated"]
    assert similar
    for r in similar:  # the movie named is one the user rated well, with the right rating
        assert seen[r["movie_id"]] >= 3.5
        assert f"you gave it {seen[r['movie_id']]:g}" in r["text"]
    genres = {r["text"] for m in recs for r in m["reasons"] if r["code"] == "liked_genre"}
    assert genres <= {"You rate Action above your own average"}  # user 1 likes the even movies


def test_ratings_in_the_request_shape_the_list(client):
    even = [{"movie_id": 100 + i, "rating": 5.0} for i in range(0, 12, 2)]
    odd = [{"movie_id": 100 + i, "rating": 5.0} for i in range(1, 12, 2)]
    a = [m["movie_id"] for m in _recommend(client, ratings=even)["recommendations"]]
    b = [m["movie_id"] for m in _recommend(client, ratings=odd)["recommendations"]]
    assert a != b
    assert not set(a) & {r["movie_id"] for r in even}


def test_new_user_gets_popular_movies(client):
    body = _recommend(client, ratings=[], k=4)
    codes = {r["code"] for m in body["recommendations"] for r in m["reasons"]}
    assert body["history_size"] == 0 and len(body["recommendations"]) == 4
    assert codes <= {"popular_recently"}


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({}, 422),
        ({"user_id": 1, "ratings": []}, 422),
        ({"user_id": 999}, 404),
        ({"ratings": [{"movie_id": 1, "rating": 4}]}, 404),
        ({"ratings": [{"movie_id": 100, "rating": 4.2}]}, 422),
        ({"ratings": [{"movie_id": 100, "rating": 6}]}, 422),
        ({"ratings": [{"movie_id": 100, "rating": 4}, {"movie_id": 100, "rating": 5}]}, 422),
        ({"ratings": [], "k": 0}, 422),
    ],
)
def test_bad_requests_are_refused(client, body, status):
    assert client.post("/recommendations", json=body).status_code == status


def test_search_and_lookups(client):
    assert client.get("/health").json()["n_movies"] == N_ITEMS
    for q in ("the matrix", "Matrix, The", "matrix 1999"):
        assert [m["movie_id"] for m in client.get("/movies/search", params={"q": q}).json()] == [
            100
        ]
    assert client.get("/movies/search", params={"q": "(.*"}).json() == []  # text, not a pattern
    assert len(client.get("/movies/search", params={"q": "film", "limit": 3}).json()) == 3
    assert [u["user_id"] for u in client.get("/users").json()] == [1, 2, 3]
    assert client.get("/users/77").status_code == 404


def test_missing_bundle_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="export-serving"):
        load(tmp_path)


def test_demo_page_rates_movies_and_shows_users(client, monkeypatch):
    import httpx
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception and not app.error
    assert any("recently popular" in c.value for c in app.caption)

    app.text_input[0].set_value("the matrix").run()
    next(b for b in app.button if b.label == "Add rating").click().run()
    assert not app.exception and not app.error
    assert app.session_state["ratings"] == {100: {"title": "The Matrix (1999)", "rating": 4.0}}
    assert not any("recently popular" in c.value for c in app.caption)

    app.radio[0].set_value("MovieLens users").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 14
