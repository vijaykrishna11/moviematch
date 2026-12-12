# Architecture

Phase 1 implements the offline half. The serving half (Phase 4) is planned and described here so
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

Spark is used for the steps that touch all 32M ratings with joins and windows. Retrievers that are
simple matrix operations (popularity, item-item) run in NumPy and SciPy, which keeps them short
and easy to test. A Spark version of item-item has not been built or timed for comparison. Spark
ALS joins in Phase 2.

## Retrievers so far

* Popularity: all-time liked count, last-365-days count, and exponentially decayed count.
* Item-item: binary cosine with shrinkage on co-rating counts, top 100 neighbors per item,
  user score = sum over the user's 50 most recent well-rated items. Popularity backfill fills
  lists for users with few neighbors and for new users.

## Online (Phase 4, planned)

FastAPI loads exported artifacts (no Spark, no Java in the serving image), generates candidates,
removes seen items, re-ranks with LightGBM and returns 10 movies with reason codes that come only
from the user's real history. Streamlit calls the API. Docker Compose starts both.
