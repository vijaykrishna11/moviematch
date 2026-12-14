# Evaluation protocol

## Windows and cutoffs

Three windows of equal length `W` (default 12 months) end at the last rating timestamp:

```
train ... | t_rank -- ranker training -- | t_val -- validation -- | t_test -- test -- t_end]
```

`t_test` is the first day of the month `W` months before the month of the last rating; `t_val`
and `t_rank` step back `W` months each. All cutoffs are UTC month boundaries. For ml-32m (last
rating 2023-10-12) the default rule gives 2020-10-01, 2021-10-01 and 2022-10-01; the test window
is therefore 12 months and 12 days long. `make split-stats` prints monthly ratings, active users
and new users so the dates can be checked and then frozen in the config. `make split` warns when a
window has fewer evaluable warm users than `split.min_warm_users`.

* `rank` window: training data for the LambdaRank model (Phase 3).
* `val` window: model and hyperparameter selection.
* `test` window: run once per final configuration (`make test-eval`, guarded by `--final`).

## Query moment, history and labels

For a window `[t_c, t_end)`:

* every user who rates at least one movie in the window gets one query at `t_c`;
* history = that user's ratings with `ts < t_c`;
* labels = that user's ratings with `t_c <= ts < t_end`, used only as held-out relevance;
* movies in the history are removed from every recommendation list (in
  `retrieval/base.py::remove_seen`) and can never be labels;
* every retriever for the window is fit only on ratings with `ts < t_c`;
* every feature uses only events with `ts < t_c` (`features/point_in_time.py`), including tags.

## Relevance

A label is relevant when its rating is at least 4.0 stars. Results are also reported at 3.5 and
4.5. Ratings under the threshold are explicit non-relevant labels; movies the user did not rate in
the window are unknown, not negative.

## Cohorts and slices

* `warm`: users with at least one rating before `t_c`. Headline numbers use this cohort.
* `new_user`: users whose first rating is inside the window. Every model falls back to
  popularity for them, so their results mostly measure the popularity fallback.
* History-size slices of the warm cohort: 1-5, 6-20, 21-100, over 100 prior ratings.
* Simulated low history (a simulation, not real new users): each warm user's history is cut to
  their most recent `k` ratings (`k` in 1, 3, 5, 10), and the model recommends from that alone.
  Seen-item filtering uses the cut history too, as a real low-history user would.
* Label reachability: the share of relevant labels on movies with no rating before `t_c`. No
  collaborative model can retrieve those, and they stay in every recall denominator.

A user is in a cohort's denominator only when they have at least one relevant label at the
threshold being reported. Each run records the number of users per cohort.

## Metrics

Per user, then averaged over users (macro average):

| Metric | Definition |
|---|---|
| Recall@K | relevant items in the top K / all relevant labels of the user |
| HitRate@K | 1 if any relevant item is in the top K |
| NDCG@K | DCG@K / IDCG@K, binary gains, log2 discount; IDCG uses min(relevant, K) hits |
| MAP@K | sum of Precision@r over hit ranks r <= K, divided by min(relevant, K) |
| ILD@10 | mean pairwise 1 - Jaccard(genres) inside the top 10 |
| Novelty@10 | mean -log2((raters before t_c + 1) / (users before t_c + 1)) over the top 10 |

Per cohort: catalog coverage@10 (distinct recommended items / items with any rating before
`t_c`) and Gini@10 of recommendation counts over that catalog.

Every mean comes with a 95% percentile bootstrap interval over users (`eval.bootstrap_samples`
resamples, fixed seed).

## Model selection and the candidate union

ALS settings are chosen on the validation window (`make tune-als`, which refuses the test
window). Validation numbers for a tuned model are therefore optimistic for that model; the test
window, run once with `--final`, is the unbiased number. `make retrieval` evaluates the chosen
ALS variants with the same metrics, cohorts and low-history simulation as the baselines.

`make candidates` measures retrieval as the ranker will see it. Union recall is the share of a
user's relevant labels that appear anywhere in the union, macro-averaged with a bootstrap
interval. It is the ceiling for any re-ranker on that candidate set. The fair single-model
comparison is each source's recall at the whole budget, since the union never holds more items
than the budget. Labels on movies with no rating before the cutoff stay in every denominator.

## Ranker

The ranker trains on the `rank` window only, including its early stopping and choice of settings,
so neither validation nor test labels reach it. `make rank` compares it with untrained orders of
the same candidates: each source's own order, and reciprocal rank fusion of all of them.
`ranking.md` also reports paired differences, the mean per-user gain of LambdaRank over each other
order with a bootstrap interval over the same users.

The test window was run once, from commit `1f3d6d4`, after all settings were fixed. No model was
changed after its scores were seen.

## Run records

`results/<config>/<window>/baselines.json` (and `retrieval.json`, `als_tuning.json`,
`candidates.json`, `ranking.json`) holds the command, git commit, config hash, cutoffs,
query moment, label window, number of queries, label reachability, hardware, software versions,
timings and all metrics. `baselines.md` renders the tables.

## Known protocol limitations

* One query per user per window: the order of ratings inside the window is ignored.
* Rating bursts: see `make sessions` and the README.
* Static metadata: genres and titles can carry information from after a cutoff.
