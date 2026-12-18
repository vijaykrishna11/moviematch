"""The export graph for TensorRT gives the same answers as the two-tower model it copies."""

import numpy as np
import pandas as pd
import pytest

from moviematch.retrieval.base import UserHistories, top_k

DAY = 86_400
T_C = 1000 * DAY


def _data(n_users=80, n_items=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        picks = rng.choice(n_items, 12, replace=False)
        stars = rng.choice([1.0, 2.5, 3.0, 4.0, 4.5, 5.0], 12)
        rows += [
            (u, i, s, T_C - DAY * (50 - j))
            for j, (i, s) in enumerate(zip(picks, stars, strict=True))
        ]
    train = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "ts"]).astype(
        {"user_idx": np.int32, "item_idx": np.int32, "rating": np.float32}
    )
    movies = pd.DataFrame(
        {
            "item_idx": range(n_items + 2),  # the last two movies have no ratings
            "genres": [["Drama"] if i % 2 else ["Comedy"] for i in range(n_items + 2)],
            "release_year": [1990.0 + i for i in range(n_items + 2)],
        }
    )
    return train, movies, n_items + 2


@pytest.fixture(scope="module")
def fitted():
    pytest.importorskip("torch")
    from moviematch.retrieval.two_tower import TwoTower

    train, movies, n = _data()
    model = TwoTower(n, movies, dim=8, history=6, min_item_support=3, batch_size=64, epochs=2)
    model.fit(train, T_C)
    hist = UserHistories.from_frame(train, np.arange(40))
    return model, hist


def test_graph_matches_two_tower(fitted):
    import torch

    from moviematch.accel.graph import RetrievalGraph, encode, known

    model, hist = fitted
    graph = RetrievalGraph(model, k=10).eval()
    items, stars = encode(model, hist)
    assert items.shape == (40, 6) and items.dtype == np.int32
    with torch.no_grad():
        u = graph.user_vectors(torch.from_numpy(items), torch.from_numpy(stars)).numpy()
        scores, ids = (t.numpy() for t in graph(torch.from_numpy(items), torch.from_numpy(stars)))
    assert u == pytest.approx(model.user_vectors(hist)[:, :-1], abs=1e-5)
    full = model.score(hist)[:, model.items]  # local order, before seen-filtering
    want_ids, want_scores = top_k(full, 10)
    assert known(model, hist).all()
    assert scores == pytest.approx(want_scores, abs=1e-4)
    assert (ids == want_ids).mean() > 0.99  # ties may break differently
    assert ids.dtype == np.int32


def test_onnx_export_runs_in_onnxruntime(fitted, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import torch

    from moviematch.accel.export import export_onnx
    from moviematch.accel.graph import RetrievalGraph, encode

    model, hist = fitted
    graph = RetrievalGraph(model, k=10).eval()
    items, stars = encode(model, hist)
    with torch.no_grad():
        want, _ = graph(torch.from_numpy(items), torch.from_numpy(stars))
    for half, tol in ((False, 1e-5), (True, 2e-2)):
        path = export_onnx(graph, tmp_path / f"g{int(half)}.onnx", history=6, half=half)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for n in (1, 40):  # the batch dimension is dynamic
            scores, ids = sess.run(None, {"items": items[:n], "stars": stars[:n]})
            assert scores.dtype == np.float32 and ids.dtype == np.int32
            assert scores == pytest.approx(want.numpy()[:n], abs=tol)


def test_pandas_loader_and_window(tmp_path):
    from moviematch.accel import data

    (tmp_path / "movies.csv").write_text(
        "movieId,title,genres\n"
        "30,Late (2001),Drama\n10,Early (1999),Comedy|Drama\n20,No Year,(no genres listed)\n"
    )
    t_c = data.to_utc_seconds("2021-10-01")
    rows = [  # user, movie, rating, ts
        (7, 10, 4.0, t_c - 10),
        (7, 10, 5.0, t_c - 5),  # a second rating of the same movie is dropped
        (7, 30, 4.5, t_c + 10),  # relevant label
        (7, 20, 2.0, t_c + 20),  # not relevant
        (3, 20, 5.0, t_c + 30),  # no history: a cold query, left out
        (5, 30, 4.0, t_c - 1),  # history but nothing in the window: no query
    ]
    lines = ["userId,movieId,rating,timestamp"] + [",".join(map(str, r)) for r in rows]
    (tmp_path / "ratings.csv").write_text("\n".join(lines) + "\n")
    movies, ratings = data.load(tmp_path)
    assert movies["movie_id"].tolist() == [10, 20, 30] and movies["item_idx"].tolist() == [0, 1, 2]
    assert movies["genres"].tolist() == [["Comedy", "Drama"], [], ["Drama"]]
    assert movies["release_year"].tolist()[0] == 1999 and np.isnan(movies["release_year"][1])
    assert len(ratings) == 5 and ratings["user_idx"].tolist() == [0, 1, 2, 2, 2]  # ids 3, 5, 7
    win = data.window(ratings, t_c)
    assert win.histories.users.tolist() == [2] and win.n_cold == 1
    assert win.label_items.tolist() == [2] and win.label_indptr.tolist() == [0, 1]
    assert data.recall(win, np.array([[2, 0]]), 1) == 1.0
    assert data.drop_seen(np.array([[0, 2]]), win.histories).tolist() == [[2, -1]]


def test_year_pattern_matches_the_etl():
    pytest.importorskip("pyspark")
    from moviematch.accel.data import YEAR_RE
    from moviematch.data.validate import YEAR_RE as ETL_YEAR_RE

    assert YEAR_RE == ETL_YEAR_RE
