# Architecture

Phases 1 to 3 are the offline half. Phase 4 is the serving half. They share the candidate and ranking
code, and the only thing passed between them is the serving bundle.

## Offline (batch, Spark in local mode)

1. `download` - fetch `ml-32m.zip`, verify the zip MD5 and the per-file MD5s, extract outside the
   repo.
2. `validate` - explicit schemas; nulls (including values that fail to parse), duplicate
   user-movie pairs, rating values, timestamp range, non-positive IDs, ratings and tags whose
   movie is missing, expected row counts from the README. Errors stop the pipeline.
3. `etl` - cleaned Parquet (ratings and tags partitioned by year), dense `user_idx` and
   `item_idx`, release year parsed from titles, genre arrays, and a manifest with checksums.
4. `split` - cutoffs and, per window, `queries` and `labels` Parquet.
5. `baselines` - plain Python from here: load ratings before the cutoff with PyArrow, fit each
   retriever, score users in chunks, remove seen items, take the top K, evaluate.
6. `tune-als` (validation window only), `retrieval` - Spark ALS variants, evaluated the same way.
7. `candidates` - the union of several retrievers' top lists, evaluated and saved as Parquet
   under `$MOVIEMATCH_DATA_DIR/artifacts/candidates/<window>/` for the ranker.
8. `train-ranker` - LambdaRank on the `rank` window's candidates, saved under
   `$MOVIEMATCH_DATA_DIR/artifacts/ranker/`; `rank` re-orders a later window's candidates and
   evaluates the result.

Spark is used for the steps that touch all 32M ratings with joins and windows. Retrievers that are
simple matrix operations (popularity, item-item) run in NumPy and SciPy, which keeps them short
and easy to test. A Spark version of item-item has not been built or timed for comparison. ALS is the
one retriever that trains in Spark, because Spark's ALS is a solid implementation of a method
that is slow to write well by hand.

## Retrievers

* Popularity: all-time liked count, last-365-days count, and exponentially decayed count.
* Item-item: binary cosine with shrinkage on co-rating counts, top 100 neighbors per item,
  user score = sum over the user's 50 most recent well-rated items. Popularity backfill fills
  lists for users with few neighbors and for new users.

* ALS (`retrieval/als.py`): `pyspark.ml.recommendation.ALS` in local mode. Explicit ALS trains
  on star ratings; implicit ALS trains on a signal derived from them (`binary`: every rating
  counts, `liked`: ratings of 4 or more, `weighted`: stars as confidence, `centered`: stars
  minus 3, so low ratings push away). Only the item factors are kept. User vectors are folded
  in at scoring time from the history the evaluation passes, by solving the same normal
  equations as Spark's last half-iteration; for a full training history this reproduces Spark's
  own user vector (`tests/test_als.py`). So the simulated low-history runs and the API
  get a vector built from exactly the history they see. Items with no factor or too few
  ratings before the cutoff (`min_item_support`) are not recommended; users with no usable
  history fall back to popularity.

## Candidate union (Phase 2)

Each source in `candidates.sources` contributes its top `n` items per user. The union keeps every
distinct pair with the item's rank and score in each source (rank -1 where a source did not
propose it) and how many sources proposed it. Sources are listed without their popularity
backfill, and decayed popularity is a source of its own, so each column means one thing. The
budget is the sum of the quotas; from the quotas alone the union is smaller, because sources
overlap. With `candidates.fill: true` the spare slots go to the items the sources rank next, in
proportion to their quotas. Each source is then read down to the whole budget, so the rank
columns, and the share of hits only one source found, refer to its top `budget` items.

`candidates.json` reports, per cohort and threshold: union recall, union size, and for each
source its recall at its quota, its recall at the whole budget (one retriever given every
slot), its share of the union's relevant hits, and the share only it found.

## Ranker (Phase 3)

A LightGBM LambdaRank model scores each candidate in the union, and the top 10 scores are the
recommendations. Its features (`ranking/features.py`) use only events before the query moment:

* each source's rank and score for the movie, and how many sources proposed it;
* movie: rating count, mean rating and like share (both shrunk), likes in the last 30, 90 and 365
  days, trend, days since its first rating, release year;
* user: history size, mean rating, like share, days since the last rating, mean release year;
* match: the user's share of history in the movie's genres, how they rate those genres against
  their own mean, and the gap between the movie's year and the user's mean year.

It trains on the `rank` window, with label 1 for candidates rated 4.0 or more in the window and 0
for the rest. Both cohorts train it; users with no relevant candidate are left out. A 20% user
holdout from that same window decides early stopping and the choice between six settings. The
chosen model has 31 leaves and 234 trees. By split gain it relies most on the rank by decayed
popularity (37%), likes in the last 30 days (16%) and the ALS rank (14%).

## Online (Phase 4)

`make export-serving` fits the candidate sources on ratings before the test window's query moment
(2022-10-01), the same way the evaluation did, and writes a bundle to
`$MOVIEMATCH_DATA_DIR/artifacts/serving/`: the fitted arrays of each source, the per-movie ranker
features, the movie table, the ranker, and the histories of 300 random users for the demo.

The engine (`serving/engine.py`) answers one request with the functions the offline runs use:
each source's `recommend` with seen movies removed, `build_union`, `feature_matrix`, the ranker.
Only per-movie features are precomputed. The ALS user vector is folded in from the history in the
request, so new ratings change the list at once, with no retraining. A user with no ratings gets
the ranker's order of the popular movies. `make check-serving` compares the engine's lists with
the offline pipeline's, to catch differences between the two paths.

Each recommendation carries reasons. They are facts about the user's history or the movie: the
well-rated movie that adds most to the item-item score, a genre the user rates above their own
mean, or recent popularity. They do not explain how the ranker weighed its features.

The API (FastAPI, `serving/api.py`):

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, query moment, catalog size |
| `GET /movies/search?q=` | title search, most-rated first |
| `GET /users`, `GET /users/{id}` | demo users and their recent ratings |
| `POST /recommendations` | top `k` for a demo `user_id`, or for `ratings` sent in the request |

It keeps no state and stores nothing. It has no login or rate limit, so it should stay on a local
machine. The demo page (`app/streamlit_app.py`) talks only to the API. `compose.yaml` starts both;
the API image contains neither Spark nor Java, and the bundle is mounted read-only.

`POST /recommendations` also takes `diversity` (0 to 0.9). Above 0 the top of the ranker's list is
re-ordered by MMR (`ranking/diversity.py`) for a wider mix of genres; 0 is the evaluated order.

Limits: the models are frozen at the cutoff, so later movies are unknown. Ratings sent in a request
count as made just before the cutoff. The ranker learned from real MovieLens histories, and how
well it does on a few hand-picked ratings has not been measured.
