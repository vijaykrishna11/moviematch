# Phase 5: experiments beyond the evaluated system

These are experiments on top of the finished system. They were measured on the validation window
only (query moment 2021-10-01), because the test window had already been used once for the final
configuration. None of them changes the system whose test scores the README reports, so treat every
number here as a validation result. The rules for picking settings were written into
`configs/ml32m.yaml` before the runs.

```
uv sync --group stretch               # PyTorch (CPU) and FAISS, only needed here
uv run python -m moviematch.cli diversity                    # variety against accuracy
uv run python -m moviematch.cli stretch-retrieval --tune     # two-tower grid (about 30 minutes)
uv run python -m moviematch.cli stretch-retrieval            # tag and two-tower retrievers
uv run python -m moviematch.cli signals                      # as sources and as ranker features
uv run python scripts/ann_benchmark.py                       # exact search against FAISS
```

`make phase5` runs them in that order. The results are in `results/ml32m/val/`.

## A more varied top 10 (MMR)

`ranking/diversity.py` re-orders the ranker's best 50 movies by maximal marginal relevance, trading
score for genres not yet in the list. The rule was to pick the largest setting that keeps 98% of
warm users' NDCG@10. That is 0.2: genre variety (ild@10) rises from 0.774 to 0.812 and NDCG@10
falls from 0.1349 to 0.1334, a change of -0.0015 [-0.0024, -0.0007] on the same users
([table](../results/ml32m/val/diversity.md)). The ranker's lists were already fairly varied, so the
gain is modest. The demo page offers it as "More variety" (0.2) and "Most variety" (0.5); the
default stays the evaluated order.

## Tag content retriever

`retrieval/tag_content.py` builds a TF-IDF vector per movie from the tags users added before the
cutoff, plus its genres, and scores movies by cosine with the user's well-rated recent movies. On
its own it is weak: recall@500 is 0.3214 against 0.5005 for centered ALS.

## Two-tower model

`retrieval/two_tower.py` (PyTorch, CPU) learns a movie vector from its id, genres and release year,
and a user vector from their recent ratings above and below 3 stars. Each training example is a
liked rating, and the user vector sees only the ratings made before it. The loss is an in-batch
softmax with a sampling correction. A grid of four settings, chosen like ALS by recall@500 on
validation, kept 64 dimensions and five years of examples, about 6 to 11 minutes of training on
the laptop used ([table](../results/ml32m/val/stretch_tuning.md)).

| warm users, validation | recall@50 | recall@500 | NDCG@10 |
|---|---|---|---|
| Centered ALS (Phase 2) | 0.1746 | 0.5005 | 0.1116 |
| Two-tower | 0.1581 | 0.5041 | 0.0898 |
| Tag content | 0.0929 | 0.3214 | 0.0601 |

The two-tower reaches about as many relevant movies as ALS, but orders the first few worse. Users
with no history get no vector, so it adds nothing for new users. Because its settings were chosen on
this window, its validation numbers are slightly optimistic.

## As a source and as a ranker signal

`ranking/stretch.py` asks two questions of each new retriever
([table](../results/ml32m/val/signals.md)):

* **Source.** How much recall do its best 100 movies outside the 500-movie union add? The two-tower
  adds 0.0463 [0.0437, 0.0486], more than 100 more movies by popularity (0.0261), and tags add
  0.0136. So the two-tower finds relevant movies the union misses.
* **Signal.** Its score for each candidate becomes one more ranker feature; the ranker is retrained
  on the rank window with the Phase 3 settings and orders the same validation candidates.

| added to the ranker | NDCG@10, warm | change on the same users |
|---|---|---|
| nothing (Phase 3) | 0.1349 | |
| tag score | 0.1346 | -0.0004 [-0.0024, +0.0016] |
| two-tower score | 0.1382 | +0.0032 [+0.0012, +0.0053] |
| both | 0.1386 | +0.0037 [+0.0016, +0.0057] |

The two-tower score gives a small gain whose interval excludes zero; it also raised the ranker's
own held-out score on the rank window (0.2098 against 0.2092). The tag score gives none. For new
users nothing changed. Using it would mean a new final configuration, a fresh test window and a
PyTorch model in the API, so the served system stays as it is. It is the first thing to try next.

## Exact search against FAISS

`scripts/ann_benchmark.py` searches the top 100 of 28,572 two-tower movie vectors for 2,000 users,
one query at a time on one thread ([table](../results/ml32m/val/ann_benchmark.md)):

| index | share of the exact top 100 found | p50 |
|---|---|---|
| exact (FAISS flat) | 1.000 | 0.74 ms |
| IVF, 256 lists, 16 probed | 0.908 | 0.10 ms |
| IVF, 256 lists, 64 probed | 0.989 | 0.18 ms |
| HNSW, M 32, efSearch 128 | 0.982 | 0.25 ms |
| HNSW, M 32, efSearch 512 | 0.999 | 0.87 ms |

At this catalog size exact search already takes under a millisecond, far less than the rest of a
request (about 17 ms). Approximate search would matter for catalogs hundreds of times larger, not
here.
