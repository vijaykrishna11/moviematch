"""The simulated A/B test: assignment, sample size, CUPED, the click model and early reading."""

import math

import numpy as np
import pytest

from moviematch.experiment import design as D
from moviematch.experiment import sequential as S
from moviematch.experiment.clicks import ClickModel
from moviematch.experiment.pipeline import DEFAULTS, analyse


def test_assignment_is_deterministic_balanced_and_salted():
    users = np.arange(20_000)
    a = D.assign_arms(users, "salt-a")
    assert np.array_equal(a, D.assign_arms(users, "salt-a"))
    assert abs(a.mean() - 0.5) < 0.02
    assert (a != D.assign_arms(users, "salt-b")).mean() > 0.4
    assert abs(D.assign_arms(users, "salt-a", 0.2).mean() - 0.2) < 0.02
    with pytest.raises(ValueError):
        D.assign_arms(users, "s", 1.0)


def test_srm_flags_a_broken_split_only():
    assert D.srm_check(50_100, 49_900).ok
    broken = D.srm_check(51_000, 49_000)
    assert not broken.ok and broken.p_value < 1e-6
    assert broken.observed_share == pytest.approx(0.49)


def test_sample_size_matches_the_textbook_formula():
    # (1.95996 + 0.84162)^2 * 2 / 0.1^2 = 1569.8
    assert D.n_per_arm(1.0, 1.0, 0.1) == 1570
    n = D.n_per_arm(2.0, 3.0, 0.25, alpha=0.01, power=0.9)
    assert D.mde_for_n(n, 2.0, 3.0, alpha=0.01, power=0.9) <= 0.25
    assert D.power_for_n(1570, 1.0, 1.0, 0.1) == pytest.approx(0.8, abs=0.002)
    assert D.power_for_n(1570, 1.0, 1.0, 0.0) == pytest.approx(0.05, abs=1e-9)


def test_cuped_keeps_the_mean_and_cuts_the_variance_by_rho_squared():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50_000)
    y = 3.0 + 0.8 * x + rng.normal(scale=0.6, size=50_000)
    adj, theta, rho = D.cuped(y, x)
    assert adj.mean() == pytest.approx(y.mean())
    assert theta == pytest.approx(0.8, abs=0.01)
    assert adj.var() / y.var() == pytest.approx(1 - rho**2, rel=1e-9)
    assert rho == pytest.approx(0.8, abs=0.01)  # 0.8 / sqrt(0.64 + 0.36)


def test_compare_means_interval_and_p_value():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 4000), rng.normal(0.2, 1, 4000)
    r = D.compare_means(a, b)
    assert r.ci95[0] < 0.2 < r.ci95[1]
    assert r.p_value < 1e-6
    assert r.se == pytest.approx(math.sqrt(2 / 4000), rel=0.05)


def test_expected_clicks_follow_dcg():
    m = ClickModel(p_relevant=0.6, p_other=0.1, k=4)
    hits = np.array([[True, False, True, False], [False, False, False, False]])
    shown = np.array([[True, True, True, True], [True, True, False, False]])
    exam = 1 / np.log2(np.arange(2, 6))
    dcg = exam[0] + exam[2]
    assert m.expected_clicks(hits, shown)[0] == pytest.approx(0.1 * exam.sum() + 0.5 * dcg)
    assert m.expected_clicks(hits, shown)[1] == pytest.approx(0.1 * exam[:2].sum())
    big_hits, big_shown = np.tile(hits, (20_000, 1)), np.tile(shown, (20_000, 1))
    sim = m.simulate(big_hits, big_shown, np.random.default_rng(0), sessions=3)
    expected = 3 * m.expected_clicks(hits, shown)
    assert sim[::2].mean() == pytest.approx(expected[0], rel=0.02)
    assert sim[1::2].mean() == pytest.approx(expected[1], rel=0.05)
    with pytest.raises(ValueError):
        ClickModel(p_relevant=0.1, p_other=0.2)


def test_msprt_p_values_only_fall_and_stay_valid_under_peeking():
    rng = np.random.default_rng(3)
    pool = rng.poisson(0.4, 5000).astype(float)
    pts = S.look_points(2000, 20)
    _, naive, valid = S.stats_at_looks(
        rng.choice(pool, 2000), rng.choice(pool, 2000), pts, tau2=0.02**2
    )
    assert np.all(np.diff(valid) <= 0)
    assert naive.shape == valid.shape == pts.shape
    aa = S.rejection_rates(pool, pool, 2000, 20, 0.02**2, 0.05, 600, rng)
    assert aa["fixed_horizon"] == pytest.approx(0.05, abs=0.03)
    assert aa["msprt"] <= 0.07
    assert aa["naive_peeking"] > aa["fixed_horizon"] + 0.05  # peeking inflates false positives
    ab = S.rejection_rates(pool, pool + 0.1, 2000, 20, 0.05**2, 0.05, 200, rng)
    assert ab["msprt"] > 0.9 and ab["msprt_mean_stop_n_per_arm"] < 2000


def test_look_points_end_at_the_planned_size():
    pts = S.look_points(1000, 10)
    assert pts[-1] == 1000 and len(pts) == 10 and np.all(np.diff(pts) > 0)


def _arms(n, rng, p_hit_c, p_hit_t, k=10):
    hits_c = rng.random((n, k)) < p_hit_c
    hits_t = rng.random((n, k)) < p_hit_t
    shown = np.ones((n, k), dtype=bool)
    n_rel = np.maximum(hits_c.sum(1), hits_t.sum(1)) + rng.integers(0, 3, n)
    return hits_c, shown, hits_t, shown, n_rel


def test_analyse_recovers_a_planted_gain():
    rng = np.random.default_rng(5)
    n = 6000
    arms = _arms(n, rng, 0.05, 0.12)
    s = {**DEFAULTS, "n_sims": 100, "n_looks": 10}
    out = analyse(*arms, rng.random(n) < 0.6, np.arange(n), s)
    truth, test = out["truth"], out["test"]
    assert truth["true_effect"] > 0
    assert out["offline"]["all_evaluable"]["ndcg@10_diff"]["mean"] > 0
    assert out["design"]["srm"]["ok"]
    assert test["clicks"]["ci95"][0] > 0  # a large planted gain is found
    assert test["true_effect_inside_ci"]
    assert test["clicks_cuped"]["se"] <= test["clicks"]["se"]
    sizes = [r["n_per_arm"] for r in out["design"]["sample_size"]]
    assert sizes == sorted(sizes, reverse=True)
    assert out["sequential"]["ab_simulation"]["msprt"] > out["sequential"]["aa_simulation"]["msprt"]


def test_analyse_finds_nothing_when_the_arms_are_the_same():
    rng = np.random.default_rng(6)
    n = 4000
    hits_c, shown, _, _, n_rel = _arms(n, rng, 0.08, 0.08)
    s = {**DEFAULTS, "n_sims": 50, "n_looks": 5}
    out = analyse(hits_c, shown, hits_c, shown, n_rel, np.ones(n, bool), np.arange(n), s)
    assert out["truth"]["true_effect"] == 0
    assert out["test"]["n_per_arm_for_true_effect"] is None
    assert out["offline"]["all_evaluable"]["ndcg@10_diff"]["mean"] == 0
