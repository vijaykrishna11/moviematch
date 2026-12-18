# Phase 6: a simulated A/B test of the ranker

MovieMatch has never had users, so it has never had an A/B test. This phase does the part of one
that offline data can honestly support: it designs the test, simulates the clicks it would see
under a stated click model, reads it the way a team would, and checks what it finds against the
offline NDCG@10 that Phase 3 measured on the same people. Nothing here is a measured user response.

```
uv run python -m moviematch.cli experiment      # validation window only; needs Phases 1 to 3
make experiment                                 # the same
```

It writes `results/ml32m/val/experiment.json` (the run record) and `experiment.md` (the tables).
The test window stays closed: it was used once for the final configuration.

## The question

Would a test of the LambdaRank ranker (treatment) against reciprocal rank fusion of the three
retrievers (control, the best untrained order) on the validation window's users:

1. find the gain the offline evaluation shows,
2. with how many users, and
3. would reading it early, as teams tend to, break the 5% false-positive rate it promises?

## How it works

**Arms.** `experiment/pipeline.py` scores the validation candidates with the trained ranker and
builds both arms' top 10 for every user with a query, the same lists Phase 3 evaluates. The arms
can be changed in the `experiment` section of the config (`control`, `treatment`).

**Clicks (`experiment/clicks.py`).** A position-based model: the chance a user looks at position
r is 1 / log2(r + 1), the discount NDCG uses. A user who looks clicks a movie they went on to rate
at 4 stars or more with probability `p_relevant` (0.5) and any other movie with `p_other` (0.05).
Both numbers are assumptions; MovieLens has no click data. Under this model a user's expected
clicks are `p_other * sum(examination) + (p_relevant - p_other) * DCG@10`, so the true effect of
the ranker is a fixed multiple of its gain in DCG@10. That makes the "truth" exact: both arms'
expected clicks are computed for every user, so the simulated test can be checked against the
effect it should find.

**Design (`experiment/design.py`).**
* Assignment hashes a salt with the user id, so it is deterministic and rebuildable.
* A sample ratio mismatch check (chi-square, alarm at p < 0.001) guards against a broken split.
* The plan is sized from a pre-period in which everyone sees control: users per arm for 80% power
  at a two-sided 5% level, for relative effects of 1%, 2%, 5% and 10%.
* CUPED uses each user's pre-period click rate as a covariate. It leaves the difference in means
  unbiased and cuts the variance by rho^2; the plan shows the users needed with and without it.

**The read.** Difference in mean clicks with a Welch interval, the same with CUPED, and the share
of users who clicked anything. The record says whether the true effect lies inside each interval,
the smallest effect this many users can find, and the power the test had for the true effect.

**Reading it early (`experiment/sequential.py`).** Users arrive in random order and the test is
read 20 times. Two rules are compared: stop the first time the ordinary p-value drops below 0.05
(naive peeking), and the mixture sequential probability ratio test (mSPRT, Johari, Pekelis and
Walsh 2017), whose always-valid p-value may be read at every look. Monte Carlo runs then draw both
arms from control (A/A, where any rejection is a false positive) and from the two real arms (A/B),
2,000 times each, and report how often each rule rejects and when the mSPRT stops.

## What to expect, and what it does not show

The validation window has 10,032 queried users (`results/ml32m/val/ranking.json`), far fewer than a live recommender sees in a
day. If the plan says the true effect needs more users per arm than the window holds, the honest
result is "this test would be underpowered", and the record says so with the number it would need.

It does not show how people would respond to the ranker. Real clicks depend on titles, artwork,
what is already on screen and novelty, none of which the model has. It also ignores network and
carry-over effects, and it treats one query per user as one session. Treat it as a worked design
and a check of the statistics, built on real lists and labels.

## Results

The MovieLens 32M run has not been made yet: it needs the trained ranker and candidates from the
full pipeline, which live on the machine that ran Phases 1 to 3. The command above produces the
tables; until then the code is covered by `tests/test_experiment.py` (assignment, SRM, sample size
against the textbook formula, CUPED, the click model against its DCG formula, mSPRT validity under
peeking) and the end-to-end test on the synthetic fixture.
