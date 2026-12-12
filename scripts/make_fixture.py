"""Generate a small synthetic dataset in the MovieLens 32M file format.

MovieLens does not allow redistribution, so tests and CI never use real rows. This generator
writes ratings.csv, tags.csv, movies.csv and links.csv with the same columns and quirks (quoted
titles with commas, a title without a year, "(no genres listed)", half-star ratings, users who
rate in bursts) from a seeded latent-taste model, so collaborative signal exists and results are
deterministic.

Usage: python scripts/make_fixture.py OUT_DIR [--users N] [--movies M] [--seed S]
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Horror", "Romance", "Sci-Fi", "Thriller",
]  # fmt: skip
START = int(datetime(2016, 1, 1, tzinfo=UTC).timestamp())
END = int(datetime(2023, 10, 12, 23, 0, tzinfo=UTC).timestamp())
DAY = 86_400


def generate(out: Path, n_users: int = 600, n_movies: int = 400, seed: int = 7) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    dim = 6

    # ---- movies -----------------------------------------------------------------------
    movie_ids = np.sort(rng.choice(np.arange(1, n_movies * 5), size=n_movies, replace=False))
    item_vec = rng.normal(size=(n_movies, dim))
    item_pop = rng.lognormal(mean=0.0, sigma=1.0, size=n_movies)
    years = rng.integers(1950, 2024, size=n_movies)
    # some movies only become available late, like new releases
    available_from = np.where(
        rng.random(n_movies) < 0.1,
        rng.integers(END - 500 * DAY, END - 30 * DAY, size=n_movies),
        START,
    )
    movie_genres = []
    with (out / "movies.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["movieId", "title", "genres"])
        for i, mid in enumerate(movie_ids):
            k = int(rng.integers(1, 4))
            gs = sorted(rng.choice(GENRES, size=k, replace=False).tolist())
            movie_genres.append(gs)
            title = f"Synthetic Movie {mid} ({years[i]})"
            if i == 0:
                title = f"Movie, The ({years[i]})"  # comma inside a quoted field
            if i == 1:
                title = f"Untitled Synthetic Movie {mid}"  # no year
            genre_str = "(no genres listed)" if i == 2 else "|".join(gs)
            w.writerow([int(mid), title, genre_str])
    with (out / "links.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["movieId", "imdbId", "tmdbId"])
        for mid in movie_ids:
            w.writerow([int(mid), f"{int(mid) * 7:07d}", int(mid) * 3])

    # ---- ratings and tags -------------------------------------------------------------
    n_ratings = 0
    n_tags = 0
    with (
        (out / "ratings.csv").open("w", newline="", encoding="utf-8") as fr,
        (out / "tags.csv").open("w", newline="", encoding="utf-8") as ft,
    ):
        wr, wt = csv.writer(fr), csv.writer(ft)
        wr.writerow(["userId", "movieId", "rating", "timestamp"])
        wt.writerow(["userId", "movieId", "tag", "timestamp"])
        for uid in range(1, n_users + 1):
            taste = rng.normal(size=dim)
            bias = rng.normal(0, 0.4)
            join = int(rng.integers(START, END - 60 * DAY))
            n = int(np.clip(rng.lognormal(3.8, 0.7), 20, n_movies * 0.6))
            affinity = item_vec @ taste / np.sqrt(dim)
            # sessions: a big onboarding burst, then smaller later sessions
            times = [join + rng.integers(0, 3600, size=max(10, n // 3))]
            remaining = n - len(times[0])
            t = join
            while remaining > 0:
                t += int(rng.exponential(45 * DAY))
                if t >= END:
                    break
                size = int(min(remaining, rng.integers(1, 12)))
                times.append(t + rng.integers(0, 1800, size=size))
                remaining -= size
            ts_all = np.sort(np.concatenate(times))
            ts_all = ts_all[ts_all < END]
            chosen: set[int] = set()
            for ts in ts_all:
                avail = np.flatnonzero(available_from <= ts)
                avail = np.array([a for a in avail if a not in chosen])
                if len(avail) == 0:
                    break
                logits = np.log(item_pop[avail]) + 1.5 * affinity[avail]
                p = np.exp(logits - logits.max())
                i = int(rng.choice(avail, p=p / p.sum()))
                chosen.add(i)
                raw = 3.4 + bias + 1.1 * affinity[i] + rng.normal(0, 0.6)
                rating = float(np.clip(np.round(raw * 2) / 2, 0.5, 5.0))
                wr.writerow([uid, int(movie_ids[i]), f"{rating:.1f}", int(ts)])
                n_ratings += 1
                if rng.random() < 0.04:
                    tag_ts = int(min(ts + rng.integers(0, 400 * DAY), END - 1))
                    tag = rng.choice(movie_genres[i] or ["classic"]).lower()
                    wt.writerow([uid, int(movie_ids[i]), f"{tag} vibes", tag_ts])
                    n_tags += 1
    return {"users": n_users, "movies": n_movies, "ratings": n_ratings, "tags": n_tags}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--movies", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(generate(a.out, a.users, a.movies, a.seed))


if __name__ == "__main__":
    main()
