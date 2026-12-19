# MovieMatch

A temporally evaluated, two-stage movie recommender built on the MovieLens 32M snapshot. Given a
user's rating history up to a point in time, it returns 10 movies they have not rated yet.

This is a portfolio benchmark and a locally measured demo. It is not a production system, it has
had no live traffic, no live A/B test and no user study, and the data is historical (1995 to
October 2023). Phase 6 simulates the A/B test it would need, under a stated click model.

## Project status

| Phase | Scope | Status |
|---|---|---|
| 0 | Research, design, temporal protocol | Done (see [docs/evaluation.md](docs/evaluation.md), [docs/architecture.md](docs/architecture.md)) |
| 1 | Download, validation, ETL, temporal split, metrics, popularity and item-item baselines | Done |
| 2 | Spark ALS retrieval and candidate union | Done |
| 3 | LightGBM LambdaRank re-ranking | Done |
| 4 | FastAPI, Streamlit, Docker Compose, load test | Done |
| 5 | Experiments: MMR variety, tag content, two-tower (PyTorch), exact vs FAISS | Done, validation only (see [docs/phase5.md](docs/phase5.md)) |
| 6 | Simulated A/B test: power analysis, CUPED, sample ratio check, sequential testing (mSPRT) | Code and tests done; MovieLens run pending (see [docs/experiment.md](docs/experiment.md)) |
| 7 | Two-tower on the GPU: ONNX, TensorRT FP32/FP16/INT8, Triton | Done on a Colab T4, validation only (see [docs/accel.md](docs/accel.md)) |

## Results on MovieLens 32M

Test window: queries at 2022-10-01, labels from the 12 months after it, relevant at 4.0 stars or
more. It was run once, after every model and setting had been chosen on earlier windows.
Brackets are 95% bootstrap intervals over users.

**Users with a rating history (5,616)**

| Method | NDCG@10 | Recall@10 | HitRate@10 | Recall@50 |
|---|---|---|---|---|
| Item-item | 0.1007 [0.0966, 0.1052] | 0.0522 | 0.3925 | 0.1493 |
| Popularity, 90-day decay | 0.1197 [0.1148, 0.1244] | 0.0766 | 0.4696 | 0.1747 |
| Implicit ALS, centered ratings | 0.1208 [0.1163, 0.1257] | 0.0653 | 0.4450 | 0.1823 |
| Reciprocal rank fusion of the three | 0.1302 [0.1251, 0.1357] | 0.0710 | 0.4733 | 0.1937 |
| **LambdaRank on the candidate union** | **0.1673** [0.1620, 0.1728] | **0.1024** | **0.5748** | **0.2431** |

* On the same users, LambdaRank's NDCG@10 is higher than centered ALS by 0.0466
  [0.0423, 0.0511] and higher than reciprocal rank fusion by 0.0371 [0.0329, 0.0418].
* The 500-movie candidate union holds 0.5497 [0.5418, 0.5571] of the relevant labels, against
  0.5188 for centered ALS given all 500 slots. That is the ceiling for any re-ranker here.
* On the validation window the same ranker scored 0.1349 NDCG@10, against 0.1116 for centered ALS.

**New users (4,360, no history at the query moment).** Every retriever falls back to popularity,
and results for the ranker are mixed: NDCG@10 rose from 0.4108 to 0.4404, HitRate@10 went from
0.8979 to 0.8865, and the validation window showed no gain (0.4264 against 0.4266). This is not
evidence of personalization. The scores are higher than for users with a history because the two
groups have different labels, so the two should not be compared.

All tables, with other thresholds, history-size slices and run records:
[results/README.md](results/README.md).

## Demo: API and web page

The demo needs the full run below and then one export, which fits the models as of the test window's
query moment (about 25 minutes on the laptop used here):

```bash
make export-serving   # writes $MOVIEMATCH_DATA_DIR/artifacts/serving (72 MB)
make check-serving    # compares the app's lists with the offline pipeline's
make api              # http://127.0.0.1:8000, interactive docs at /docs
make demo             # http://127.0.0.1:8501, in a second terminal
```

Or run both in containers with `make docker-up`, and stop them with `make docker-down`. Docker must be
able to read the export folder; on Windows with WSL 2, either turn on Docker Desktop's integration
for the Linux distribution or copy the folder to the Windows drive and pass `SERVING_DIR=`.

On the page you can rate movies and see the list change, or pick one of 300 real MovieLens users.
Each movie comes with reasons taken from the ratings, such as "People who liked The Godfather (1972)
often liked this too (you gave it 4)". For all 300 users the app's top 10 was identical, in the same
order, to the offline pipeline's ([record](results/ml32m/serving/consistency.json)).

**Latency**, 1,000 requests per row, client and server on the same 12-thread laptop in WSL 2:

| Server processes | Clients | Requests/s | p50 | p95 | p99 |
|---|---|---|---|---|---|
| 1 | 1 | 58.8 | 16.6 ms | 19.5 ms | 24.4 ms |
| 1 | 4 | 66.4 | 56.0 ms | 85.0 ms | 95.2 ms |
| 1 | 16 | 59.4 | 234.7 ms | 406.7 ms | 462.8 ms |
| 4 | 1 | 58.9 | 16.7 ms | 19.4 ms | 24.4 ms |
| 4 | 4 | 157.0 | 22.7 ms | 37.2 ms | 47.9 ms |
| 4 | 16 | 127.7 | 114.9 ms | 201.1 ms | 244.4 ms |

No request failed. Each server process used about 430 MB of memory. These are local measurements, not a
capacity claim.

## Phase 5 experiments (validation window only)

These came after the test run, so they were measured on the validation window and do not change
the system above. Details: [docs/phase5.md](docs/phase5.md).

* **Variety (MMR).** A more varied top 10 costs little: at the chosen setting genre variety rises
  from 0.774 to 0.812 and NDCG@10 drops by 1.1%. The demo page has it as an option.
* **Two-tower model (PyTorch, CPU).** On its own it reaches as many relevant movies in its top 500
  as centered ALS (0.5041 against 0.5005) but orders the top 10 worse (NDCG@10 0.0898 against
  0.1116). As one more ranker feature it lifts NDCG@10 from 0.1349 to 0.1382, +0.0032
  [+0.0012, +0.0053] on the same users: a small, real gain, not yet tested on a fresh window or
  served.
* **Tag content retriever.** Weak alone (recall@500 0.3214) and no help as a ranker feature.
* **Exact search against FAISS.** Over 28,572 movie vectors exact search takes 0.74 ms per query;
  HNSW finds 98% of the same top 100 in 0.25 ms. At this size approximate search is not needed.

## Phase 6: a simulated A/B test (validation window only)

Offline NDCG says the ranker is better; a team would still want to test it on people. This phase
designs that test and runs it on simulated clicks, so the statistics can be checked against a
known answer. Details: [docs/experiment.md](docs/experiment.md).

* **Clicks come from a stated model, not from people.** A user looks at position r with chance
  1/log2(r + 1) and clicks a movie they went on to like with chance 0.5 (any other, 0.05). Under
  that model the true gain in clicks is a fixed multiple of the gain in DCG@10, so every number
  the test reports can be checked against the effect it should find.
* **Design.** Users are split by a salted hash, a sample ratio check guards the split, and a
  control-only pre-period sizes the test (users per arm for 80% power at 1%, 2%, 5% and 10%
  effects) and feeds CUPED, which cuts the variance by the share the pre-period explains.
* **Reading it early.** The test is read 20 times as users arrive. Simulated A/A tests show how
  far naive peeking pushes the false-positive rate above 5%, and that the mSPRT's always-valid
  p-value keeps it at or below 5%, at the cost of more users.

```bash
make experiment   # after Phases 1 to 3; writes results/ml32m/val/experiment.{json,md}
```

The MovieLens 32M run has not been made yet, so no result is reported here.

## Phase 7: the two-tower model on a GPU with TensorRT and Triton (validation window only)

The Phase 5 two-tower model, exported as one graph (a user's last 50 ratings in, their top 500
movies out), built into TensorRT engines and checked against PyTorch, all from one run on a free
Colab T4. Details and every number: [docs/accel.md](docs/accel.md).

| On a T4 | PyTorch FP32 | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
|---|---|---|---|---|
| Latency, 1 user (p50) | 0.877 ms | 0.428 ms | 0.298 ms | 0.214 ms |
| Users per second, batch 1,024 | 154,415 | 149,766 | 184,530 | 254,359 |
| Top-100 overlap with PyTorch FP32 | 1.0000 | 1.0000 | 0.9974 | 0.9630 |
| Recall@100 (validation) | 0.2414 | 0.2414 | 0.2414 | 0.2409 |

* **INT8 with calibration.** TensorRT 11 builds strongly typed networks only, so INT8 comes from
  NVIDIA Model Optimizer's quantize/dequantize nodes, calibrated on 1,024 users who are not
  validation queries. It is 4.1x faster than PyTorch for one user and costs 0.0005 of recall@100.
* **The GPU-trained model matches Phase 5:** recall@500 0.5047 through the repo's CPU scoring
  path, against 0.5041 in Phase 5.
* **Triton.** A model repository for the native TensorRT and ONNX Runtime backends is in
  [triton/](triton/README.md). Colab cannot run Docker, so the measured serving run used PyTriton
  (a real Triton server with each model as a Python function): about 900 requests a second and
  4.4 ms per single request, set by the Python serving path rather than the 0.3 ms engine.

```bash
# On Colab (T4): open notebooks/accel_colab.ipynb and run all cells (about 20 minutes)
python -m moviematch.accel.run --data $MOVIEMATCH_DATA_DIR/raw --out results/ml32m/accel
```

## Quick start (synthetic fixture, about a minute)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and a JDK 17 or 21 for Spark.

```bash
make setup        # pinned environment from uv.lock
make test         # unit, leakage and end-to-end tests
make fixture-e2e  # Phase 1 and 2 pipelines on synthetic data in /tmp/moviematch-fixture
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
make phase2       # ALS variants and the candidate union (see docs/phase2.md for tuning)
make phase3       # train LambdaRank on the rank window, evaluate it on validation
make phase5       # experiments on validation only; needs `uv sync --group stretch`
make experiment   # Phase 6 simulated A/B test, validation only
```

After `make split-stats`, freeze the chosen dates under `split.cutoffs` in
`configs/ml32m.yaml` and commit them, so later runs cannot drift. The test window is evaluated
only with `--final`, once per final configuration: `make test-eval`, `make test-eval-phase2`, then
`uv run python -m moviematch.cli rank --config configs/ml32m.yaml --window test --final`.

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
not endorsed by the University of Minnesota or GroupLens. No data is included here:
`make data` downloads it from the official site, and the tests use synthetic data only. See
[docs/data-license.md](docs/data-license.md) for the terms and what they mean for this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19.
> https://doi.org/10.1145/2827872

## Known limitations

* The demo's models are frozen at 2022-10-01, so they know no later movies or ratings. The offline
  scores describe MovieLens users with real histories; quality on a few hand-picked ratings was not
  measured.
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
app/                Streamlit demo page
configs/            run configs (full data, synthetic fixture)
scripts/            fixture generator, API load test, search benchmark, Colab helpers
src/moviematch/
  data/             download, ingest, validate, etl, sessions
  split/            cutoffs and per-window queries and labels
  features/         point-in-time features
  retrieval/        popularity, item-item, ALS, tags, two-tower, seen-filtering and top-K
  candidates/       union of the retrievers' top lists
  ranking/          ranker features, LambdaRank, MMR variety, Phase 5 experiments
  experiment/       simulated A/B test: assignment, power, CUPED, click model, mSPRT
  serving/          exported bundle, recommendation engine, API, consistency check
  accel/            GPU inference: export graph, ONNX, TensorRT engines, benchmarks, Triton
  eval/             metrics, protocol, baselines runner, run records
notebooks/          Colab T4 run of the GPU inference work
triton/             Triton Inference Server model repository
tests/              unit, Spark leakage and end-to-end tests
docs/               architecture, evaluation, Phase 2, 5, 6 and 7 notes, data license, sources
results/            generated metrics (never data)
```
