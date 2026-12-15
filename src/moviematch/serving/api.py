"""HTTP API over the serving engine.

Run with ``uvicorn --factory moviematch.serving.api:create_app``. The bundle directory comes from
``MOVIEMATCH_SERVING_DIR``, or else ``$MOVIEMATCH_DATA_DIR/artifacts/serving``.

The API keeps no state: ratings sent in a request are used for that answer and then dropped.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from moviematch.config import DEFAULT_DATA_DIR
from moviematch.serving.bundle import load
from moviematch.serving.engine import Engine

MAX_RATINGS = 1000


class Rating(BaseModel):
    movie_id: int
    rating: float = Field(ge=0.5, le=5.0, multiple_of=0.5)


class RecommendRequest(BaseModel):
    """Either a demo user, or a list of ratings (oldest first; empty for a brand-new user)."""

    user_id: int | None = None
    ratings: list[Rating] | None = Field(default=None, max_length=MAX_RATINGS)
    k: int = Field(default=10, ge=1, le=50)
    diversity: float = Field(
        default=0.0, ge=0.0, le=0.9, description="0 is the ranker's order; higher mixes genres more"
    )

    @model_validator(mode="after")
    def one_source(self) -> RecommendRequest:
        if (self.user_id is None) == (self.ratings is None):
            raise ValueError("send either user_id or ratings")
        ids = [r.movie_id for r in self.ratings or []]
        if len(set(ids)) != len(ids):
            raise ValueError("a movie can be rated only once")
        return self


class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None
    genres: list[str]


class ReasonOut(BaseModel):
    code: str
    text: str
    movie_id: int | None = None


class RecommendedMovie(Movie):
    rank: int
    score: float
    reasons: list[ReasonOut]


class RecommendResponse(BaseModel):
    as_of: str
    history_size: int
    recommendations: list[RecommendedMovie]


class RatedMovie(Movie):
    rating: float
    rated_at: str


class DemoUser(BaseModel):
    user_id: int
    n_ratings: int


class UserHistoryResponse(DemoUser):
    ratings: list[RatedMovie]


class Catalog:
    """Movie lookups and title search."""

    def __init__(self, movies: pd.DataFrame) -> None:
        m = movies.sort_values("item_idx")
        rows: list[dict[str, Any]] = m.to_dict("records")  # type: ignore[assignment]
        self.item_of = dict(zip(m["movie_id"].tolist(), m["item_idx"].tolist(), strict=True))
        self.rows = {
            int(r["item_idx"]): Movie(
                movie_id=int(r["movie_id"]),
                title=str(r["title"]),
                year=None if pd.isna(r["release_year"]) else int(r["release_year"]),
                genres=list(r["genres"]),
            )
            for r in rows
        }
        by_count = m.sort_values(["n_ratings", "item_idx"], ascending=[False, True])
        self.search_items = by_count["item_idx"].to_numpy()
        self.search_text = (by_count["title"] + " | " + by_count["original_title"]).str.lower()

    def search(self, query: str, limit: int) -> list[Movie]:
        found = np.ones(len(self.search_text), dtype=bool)
        for word in query.lower().split():
            found &= self.search_text.str.contains(word, regex=False).to_numpy()
        return [self.rows[int(i)] for i in self.search_items[np.flatnonzero(found)[:limit]]]


def bundle_dir() -> Path:
    default = Path(os.environ.get("MOVIEMATCH_DATA_DIR", DEFAULT_DATA_DIR)) / "artifacts/serving"
    return Path(os.environ.get("MOVIEMATCH_SERVING_DIR", default)).expanduser()


def create_app(path: Path | None = None) -> FastAPI:
    engine = Engine(load(path or bundle_dir()))
    meta = engine.bundle.meta
    catalog = Catalog(engine.bundle.movies)
    demo = engine.bundle.demo_history
    users = {int(u): demo[demo["user_id"] == u] for u in demo["user_id"].unique()}
    engine.recommend(engine.history([], []), 1)  # the first call warms up lazy imports and caches

    app = FastAPI(
        title="MovieMatch",
        description="Two-stage movie recommendations from MovieLens 32M (portfolio demo). "
        "Not endorsed by the University of Minnesota or GroupLens.",
        version="0.1.0",
    )

    def user_history(user_id: int) -> pd.DataFrame:
        if user_id not in users:
            raise HTTPException(404, f"user {user_id} is not one of the demo users")
        return users[user_id]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "as_of": meta["t_c_iso"],
            "n_movies": len(catalog.rows),
            "n_demo_users": len(users),
            "model_commit": meta["git_commit"],
        }

    @app.get("/movies/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=100)],
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
    ) -> list[Movie]:
        return catalog.search(q, limit)

    @app.get("/users")
    def list_users() -> list[DemoUser]:
        return [DemoUser(user_id=u, n_ratings=len(h)) for u, h in users.items()]

    @app.get("/users/{user_id}")
    def get_user(
        user_id: int, limit: Annotated[int, Query(ge=1, le=1000)] = 20
    ) -> UserHistoryResponse:
        """A demo user's most recent ratings, newest first."""
        h = user_history(user_id)
        recent = h.tail(limit).iloc[::-1]
        when = pd.to_datetime(recent["ts"], unit="s").dt.strftime("%Y-%m-%d")
        ratings = [
            RatedMovie(**catalog.rows[int(i)].model_dump(), rating=float(r), rated_at=t)
            for i, r, t in zip(recent["item_idx"], recent["rating"], when, strict=True)
        ]
        return UserHistoryResponse(user_id=user_id, n_ratings=len(h), ratings=ratings)

    @app.post("/recommendations")
    def recommend(body: RecommendRequest) -> RecommendResponse:
        if body.user_id is not None:
            h = user_history(body.user_id)
            history = engine.history(h["item_idx"], h["rating"], h["ts"])
        else:
            given = body.ratings or []
            unknown = [r.movie_id for r in given if r.movie_id not in catalog.item_of]
            if unknown:
                raise HTTPException(404, f"unknown movie_id: {unknown[:10]}")
            history = engine.history(
                [catalog.item_of[r.movie_id] for r in given], [r.rating for r in given]
            )
        out = []
        for rank, rec in enumerate(engine.recommend(history, body.k, body.diversity), start=1):
            reasons = [
                ReasonOut(
                    code=r.code,
                    text=r.text,
                    movie_id=None if r.movie_idx is None else catalog.rows[r.movie_idx].movie_id,
                )
                for r in rec.reasons
            ]
            movie = catalog.rows[rec.item_idx].model_dump()
            out.append(RecommendedMovie(**movie, rank=rank, score=rec.score, reasons=reasons))
        return RecommendResponse(
            as_of=meta["t_c_iso"], history_size=len(history.items), recommendations=out
        )

    return app
