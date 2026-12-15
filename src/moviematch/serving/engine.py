"""Two-stage recommendation for one user at a time, with the same code the offline runs use.

History in, top ``k`` out: every candidate source proposes movies the user has not rated, the
union fills the budget, and the ranker orders it. Only the per-movie features are precomputed.

Reasons are facts that can be checked against the user's history or the bundle. They describe the
movie's link to the user, not how the ranker weighed its features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from moviematch.candidates.union import build_union
from moviematch.ranking.diversity import POOL, diversify
from moviematch.ranking.features import feature_matrix, user_table
from moviematch.ranking.ranker import rank_candidates
from moviematch.retrieval.als import ALS
from moviematch.retrieval.base import NO_ITEM, UserHistories
from moviematch.retrieval.item_item import ItemItem
from moviematch.retrieval.popularity import Popularity
from moviematch.serving.bundle import Bundle

MIN_GENRE_RATINGS = 3
MIN_GENRE_LIKING = 0.1  # stars above the user's own mean, after shrinkage


@dataclass
class Reason:
    code: str
    text: str
    movie_idx: int | None = None  # the movie from the user's history the reason points to


@dataclass
class Recommendation:
    item_idx: int
    score: float
    reasons: list[Reason] = field(default_factory=list)


class Engine:
    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        meta = bundle.meta
        self.n_items = int(meta["n_items"])
        self.t_c = int(meta["t_c"])
        self.threshold = float(meta["like_threshold"])
        self.quotas = {s["name"]: int(s["quota"]) for s in meta["sources"]}
        self.budget = sum(self.quotas.values())
        self.titles = np.full(self.n_items, "", dtype=object)
        self.titles[bundle.movies["item_idx"].to_numpy()] = bundle.movies["title"].to_numpy()

    def history(
        self, items: ArrayLike, ratings: ArrayLike, ts: ArrayLike | None = None
    ) -> UserHistories:
        """One user's history, oldest first. Without times, ratings count as just given."""
        n = len(np.asarray(items))
        when = np.arange(self.t_c - n, self.t_c) if ts is None else np.asarray(ts, dtype=np.int64)
        return UserHistories(
            users=np.array([0], dtype=np.int32),
            indptr=np.array([0, n], dtype=np.int64),
            items=np.asarray(items, dtype=np.int32),
            ratings=np.asarray(ratings, dtype=np.float32),
            ts=when.astype(np.int64),
        )

    def recommend(
        self, history: UserHistories, k: int = 10, diversity: float = 0.0
    ) -> list[Recommendation]:
        """``diversity`` above 0 trades some ranker score for a wider mix of genres (MMR)."""
        recs = {
            name: model.recommend(history, self.budget)
            for name, model in self.bundle.retrievers.items()
        }
        cands = build_union(recs, self.quotas, self.n_items, fill=bool(self.bundle.meta["fill"]))
        x, names = feature_matrix(
            cands, self.bundle.item_features, self.bundle.genres, history, self.t_c, self.threshold
        )
        if names != self.bundle.meta["features"]:
            raise ValueError("the bundle's features do not match the ranker; export it again")
        # One thread: 500 rows are too few to split, and requests already run in parallel.
        scores = np.asarray(self.bundle.model.predict(x, num_threads=1))
        top = rank_candidates(cands, scores, history.users, max(k, POOL) if diversity else k)
        top = diversify(top, self.bundle.genres, diversity, k=k, pool=max(k, POOL))
        keep = top.items[0][:k] != NO_ITEM
        items = top.items[0][:k][keep]
        reasons = self._reasons(history, items, cands.set_index("item_idx"))
        return [
            Recommendation(int(i), float(s), r)
            for i, s, r in zip(items, top.scores[0][:k][keep], reasons, strict=True)
        ]

    # ---- reasons ---------------------------------------------------------------------
    def _reasons(self, history: UserHistories, items: np.ndarray, cands: Any) -> list[list[Reason]]:
        out: list[list[Reason]] = [[] for _ in items]
        for name, model in self.bundle.retrievers.items():
            if isinstance(model, ItemItem):
                self._similar(model, history, items, out)
            if isinstance(model, Popularity):
                ranks = cands.loc[items, f"rank__{name}"].to_numpy()
                for i in np.flatnonzero((ranks >= 0) & (ranks < self.quotas[name])):
                    date = self.bundle.meta["t_c_iso"][:10]
                    out[i].append(Reason("popular_recently", f"Popular just before {date}"))
        self._genres(history, items, out)
        for name, model in self.bundle.retrievers.items():
            if isinstance(model, ALS):
                ranks = cands.loc[items, f"rank__{name}"].to_numpy()
                for i in np.flatnonzero((ranks >= 0) & (ranks < self.quotas[name])):
                    if not out[i]:
                        text = "Fits the overall pattern of your ratings"
                        out[i].append(Reason("rating_pattern", text))
        return out

    def _similar(
        self, model: ItemItem, history: UserHistories, items: np.ndarray, out: list[list[Reason]]
    ) -> None:
        """The well-rated movie in the history that adds most to each item's item-item score."""
        profile = model.profile_matrix(history).indices
        if not len(profile) or not len(items):
            return
        sim = model.sim[profile][:, items].toarray()
        best = sim.argmax(axis=0)
        stars = dict(zip(history.items.tolist(), history.ratings.tolist(), strict=True))
        verb = "liked" if model.signal == "liked" else "rated"
        for i in np.flatnonzero(sim.max(axis=0) > 0):
            source = int(profile[best[i]])
            text = (
                f"People who {verb} {self.titles[source]} often {verb} this too "
                f"(you gave it {stars[source]:g})"
            )
            out[i].append(Reason("similar_to_rated", text, source))

    def _genres(self, history: UserHistories, items: np.ndarray, out: list[list[Reason]]) -> None:
        n = len(history.items)
        if not n:
            return
        years = self.bundle.item_features["item_release_year"]
        _, share, liking = user_table(history, years, self.bundle.genres, self.t_c, self.threshold)
        good = (np.rint(share[0] * n) >= MIN_GENRE_RATINGS) & (liking[0] >= MIN_GENRE_LIKING)
        names = self.bundle.meta["genre_names"]
        for i, item in enumerate(items):
            value = np.where(good & (self.bundle.genres[item] > 0), liking[0], -np.inf)
            best = int(value.argmax())
            if np.isfinite(value[best]):
                text = f"You rate {names[best]} above your own average"
                out[i].append(Reason("liked_genre", text))
