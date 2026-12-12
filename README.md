# MovieMatch

A temporally evaluated, two-stage movie recommender built on the MovieLens 32M snapshot. Given a
user's rating history up to a point in time, it returns 10 movies they have not rated yet.

This is a portfolio benchmark and a locally measured demo. It is not a production system, it has
had no live traffic, no A/B test and no user study, and the data is historical (1995 to
October 2023).

## Project status

| Phase | Scope | Status |
|---|---|---|
| 0 | Research, design, temporal protocol | Done (see [docs/evaluation.md](docs/evaluation.md), [docs/architecture.md](docs/architecture.md)) |
| 1 | Download, validation, ETL, temporal split, metrics, popularity and item-item baselines | Code and tests done; full-data results not yet produced |
| 2 | Spark ALS retrieval and candidate union | Not started |
| 3 | LightGBM LambdaRank re-ranking | Not started |
| 4 | FastAPI, Streamlit, Docker Compose, load test, docs polish | Not started |
| 5 | Stretch: two-tower (PyTorch), exact vs FAISS, MMR, tag content retriever | Not started |

**No MovieLens metrics are reported yet.** Every number in this repository so far comes from a
synthetic fixture that exists only to test the code. Full-data results will be added with the
command, config hash, split dates, hardware and software versions that produced them.

## Quick start (synthetic fixture, about a minute)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and a JDK 17 or 21 for Spark.

```bash
make setup        # pinned environment from uv.lock
make test         # unit, leakage and end-to-end tests
make fixture-e2e  # whole Phase 1 pipeline on synthetic data in /tmp/moviematch-fixture
```

## Full MovieLens 32M run

Data lives outside the repository, in `$MOVIEMATCH_DATA_DIR` (default `~/moviematch-data`).
Plan for about 20 GB of free disk and 16 GB of RAM at minimum (32 GB recommended). Spark runs in
local mode on one machine.

```bash
export MOVIEMATCH_DATA_DIR=~/moviematch-data
make data         # download ml-32m.zip from GroupLens, verify MD5s, extract
make validate     # stops on schema, range, duplicate or join-coverage errors
make etl          # cleaned Parquet + manifest with dataset checksums
make sessions     # how much of the data arrives in rating bursts
make split-stats  # monthly counts and the cutoffs the config would use
make split        # queries and labels for the rank, val and test windows
make baselines    # popularity and item-item on the validation window
```

After `make split-stats`, freeze the chosen dates under `split.cutoffs` in
`configs/ml32m.yaml` and commit them, so later runs cannot drift. The test window is evaluated
only with `make test-eval`, once per final configuration.

Results land in `results/ml32m/` as JSON run records plus Markdown tables.

## How evaluation works (short version)

* Three 12-month windows end at the last timestamp: ranker training, validation and test. With
  the default rule the cutoffs are 2020-10-01, 2021-10-01 and 2022-10-01 (UTC).
* Each user who rates anything in a window gets one query at the window start. History is
  everything they rated before it; labels are what they rate inside the window.
* Movies rated before the query moment are never recommended and never count as labels.
* A label is relevant at 4.0 stars or more, with sensitivity at 3.5 and 4.5. Unrated movies are
  unknown, not disliked.
* Every feature and model at a query moment uses only events before it. Leakage tests add future
  events and check that nothing changes.
* Headline metrics carry 95% bootstrap intervals over users.

Details, metric definitions and denominators: [docs/evaluation.md](docs/evaluation.md).

## Data, license and attribution

MovieLens 32M is provided by GroupLens Research at the University of Minnesota. This project is
not endorsed by the University of Minnesota or GroupLens. The data is not redistributed here:
`make data` downloads it from the official site, and the tests use synthetic data only. See
[docs/data-license.md](docs/data-license.md) for the terms and what they mean for this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19.
> https://doi.org/10.1145/2827872

## Known limitations

* Rating time is not watch time. Many users rate older films in bursts, often when they join, so
  "future" labels can be films watched years earlier, and popularity of older films looks
  stronger than it would in a live product. `make sessions` measures how common this is.
* Movie metadata (titles, genres) has no history, so it is treated as static at every cutoff.
  Release years are parsed from titles and may be missing or wrong.
* One query per user per window ignores the order of ratings inside the window.
* The new-user cohort is users whose first rating falls inside a window. It is a real slice of
  this dataset, but MovieLens onboarding differs from a live product.

## Repository layout

```
configs/            run configs (full data, synthetic fixture)
scripts/            synthetic fixture generator
src/moviematch/
  data/             download, ingest, validate, etl, sessions
  split/            cutoffs and per-window queries and labels
  features/         point-in-time features
  retrieval/        popularity, item-item, shared seen-filtering and top-K
  eval/             metrics, protocol, baselines runner, run records
tests/              unit, Spark leakage and end-to-end tests
docs/               architecture, evaluation, data license, sources
results/            generated metrics (never data)
```
