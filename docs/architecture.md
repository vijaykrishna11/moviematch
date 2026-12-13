# Architecture

Phases 1 and 2 implement the offline half. The serving half (Phase 4) is planned and described here so
the boundaries are clear.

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
   under `$MOVIEMATCH_DATA_DIR/artifacts/candidates/<window>/` for the Phase 3 ranker.

Spark is used for the steps that touch all 32M ratings with joins and windows. Retrievers that are
simple matrix operations (popularity, item-item) run in NumPy and SciPy, which keeps them short
and easy to test. A Spark version of item-item has not been built or timed for comparison. ALS is the
one retriever that trains in Spark, because Spark's ALS is a solid implementation of a method
that is slow to write well by hand.

## Retrievers so far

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
  own user vector (`tests/test_als.py`). So the simulated low-history runs, and later the API,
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

## Online (Phase 4, planned)

FastAPI loads exported artifacts (no Spark, no Java in the serving image), generates candidates,
removes seen items, re-ranks with LightGBM and returns 10 movies with reason codes that come only
from the user's real history. Streamlit calls the API. Docker Compose starts both.
