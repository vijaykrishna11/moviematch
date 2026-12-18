"""Simulate an A/B test of the ranker against the current order on one window's users.

Steps, all on the validation window (the test window was used once and stays closed):

1. Score the window's candidates with the trained ranker, then build both arms' top 10 for every
   user who has a query: ``control`` (default reciprocal rank fusion, the best untrained order)
   and ``treatment`` (default the LambdaRank ranker).
2. Offline truth. Paired NDCG@10 and DCG@10 differences on the same users, and the true average
   effect on clicks that the click model implies, computed from both arms' lists for everyone.
3. Design. Hash-based assignment, a sample ratio check, a pre-period of control-only clicks for
   CUPED, and the sample size each relative effect would need, with and without CUPED.
4. The test. Every user gets clicks from their own arm's list; the fixed-horizon read, the CUPED
   read and a read of whether a click happened at all.
5. Reading it early. Users arrive in random order and the test is read at equal intervals, with
   naive p-values and with the mSPRT. Monte Carlo A/A tests then show the false-positive rate of
   each rule, and A/B tests drawn from the arms show how often each finds the effect.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from moviematch import io
from moviematch.config import Config
from moviematch.eval import metrics as M
from moviematch.eval import protocol, report
from moviematch.experiment import design as D
from moviematch.experiment import sequential as S
from moviematch.experiment.clicks import ClickModel
from moviematch.ranking import pipeline as RP
from moviematch.ranking import ranker as R
from moviematch.ranking.features import source_names
from moviematch.retrieval.base import NO_ITEM

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "control": "reciprocal_rank_fusion",
    "treatment": "lambdarank",
    "salt": "moviematch-ranker-v1",
    "treatment_share": 0.5,
    "k": 10,
    "p_relevant": 0.5,
    "p_other": 0.05,
    "sessions": 1,
    "pre_sessions": 4,
    "alpha": 0.05,
    "power": 0.8,
    "relative_mdes": [0.01, 0.02, 0.05, 0.1],
    "n_looks": 20,
    "n_sims": 1000,
    "seed": 0,
}


def settings(cfg: Config) -> dict[str, Any]:
    raw = cfg.section("experiment")
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return {**DEFAULTS, **raw}


def arm_lists(scored: RP.Scored, names: tuple[str, str], k: int) -> dict[str, np.ndarray]:
    """Top ``k`` item lists (n_users, k) for the named orders, for every queried user."""
    cands = scored.cands
    sources = source_names(cands)
    fallback = next((s for s in sources if s.startswith("popularity")), sources[-1])
    out: dict[str, np.ndarray] = {}
    for name in names:
        if name == "lambdarank":
            score = scored.scores
        elif name == "reciprocal_rank_fusion":
            score = R.rrf_score(cands, sources)
        elif name.startswith("order_") and name[len("order_") :] in sources:
            score = R.source_order_score(cands, name[len("order_") :], fallback)
        else:
            choices = ["lambdarank", "reciprocal_rank_fusion"] + [f"order_{s}" for s in sources]
            raise ValueError(f"unknown arm {name!r}; choose from {choices}")
        out[name] = R.rank_candidates(cands, score, scored.d.users, k).items
    return out


def _dcg(hits: np.ndarray, k: int) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    return np.asarray((hits[:, :k] * disc[: hits[:, :k].shape[1]]).sum(axis=1), dtype=float)


def analyse(
    hits_c: np.ndarray,
    shown_c: np.ndarray,
    hits_t: np.ndarray,
    shown_t: np.ndarray,
    n_rel: np.ndarray,
    warm: np.ndarray,
    user_ids: np.ndarray,
    s: dict[str, Any],
) -> dict[str, Any]:
    """The whole experiment from both arms' hit matrices. Pure: no files, no models."""
    k, alpha, power = int(s["k"]), float(s["alpha"]), float(s["power"])
    sessions, n_boot = int(s["sessions"]), 500
    model = ClickModel(float(s["p_relevant"]), float(s["p_other"]), k)
    rng = np.random.default_rng(int(s["seed"]))
    n = len(user_ids)

    # ---- 2. offline truth ------------------------------------------------------------------
    evaluable = n_rel > 0
    ndcg_c, ndcg_t = M.ndcg_at_k(hits_c, n_rel, k), M.ndcg_at_k(hits_t, n_rel, k)
    offline: dict[str, Any] = {}
    for cohort, mask in (("all_evaluable", evaluable), ("warm", evaluable & warm)):
        if not mask.any():
            continue
        diff = ndcg_t[mask] - ndcg_c[mask]
        lo, hi = M.bootstrap_ci(diff, n_boot=n_boot, seed=int(s["seed"]))
        offline[cohort] = {
            "n_users": int(mask.sum()),
            f"ndcg@{k}_control": float(ndcg_c[mask].mean()),
            f"ndcg@{k}_treatment": float(ndcg_t[mask].mean()),
            f"ndcg@{k}_diff": {"mean": float(diff.mean()), "ci95": [lo, hi]},
            f"ndcg@{k}_relative_lift": float(diff.mean() / ndcg_c[mask].mean())
            if ndcg_c[mask].mean()
            else None,
        }
    dcg_c, dcg_t = _dcg(hits_c, k), _dcg(hits_t, k)
    exp_c = model.expected_clicks(hits_c, shown_c, sessions)
    exp_t = model.expected_clicks(hits_t, shown_t, sessions)
    true_effect = float(exp_t.mean() - exp_c.mean())
    truth: dict[str, Any] = {
        "population": int(n),
        f"dcg@{k}_control": float(dcg_c.mean()),
        f"dcg@{k}_treatment": float(dcg_t.mean()),
        "expected_clicks_control": float(exp_c.mean()),
        "expected_clicks_treatment": float(exp_t.mean()),
        "true_effect": true_effect,
        "true_relative_lift": float((exp_t.mean() - exp_c.mean()) / exp_c.mean())
        if exp_c.mean()
        else None,
    }

    # ---- 3. design ---------------------------------------------------------------------------
    treat = D.assign_arms(user_ids, str(s["salt"]), float(s["treatment_share"]))
    srm = D.srm_check(int((~treat).sum()), int(treat.sum()), float(s["treatment_share"]))
    # Before launch, everyone is on control for ``pre_sessions`` sessions. That pre-period is
    # both the covariate for CUPED and what the plan is sized from: the treatment's spread is
    # unknown before launch, so both arms are assumed to vary like control.
    pre_sessions = int(s["pre_sessions"])
    pre = model.simulate(hits_c, shown_c, rng, pre_sessions).astype(float) / pre_sessions
    plan_period = model.simulate(hits_c, shown_c, rng, sessions).astype(float)
    sd_pre, mean_pre = float(plan_period.std(ddof=1)), float(plan_period.mean())
    plan = []
    for rel in [float(x) for x in s["relative_mdes"]]:
        mde = rel * mean_pre
        plan.append(
            {
                "relative_mde": rel,
                "absolute_mde": mde,
                "n_per_arm": D.n_per_arm(sd_pre, sd_pre, mde, alpha, power),
            }
        )

    # ---- 4. the test -------------------------------------------------------------------------
    clicks_c = model.simulate(hits_c, shown_c, rng, sessions).astype(float)
    clicks_t = model.simulate(hits_t, shown_t, rng, sessions).astype(float)
    y = np.where(treat, clicks_t, clicks_c)
    adj, theta, rho = D.cuped(y, pre)
    for row in plan:
        row["n_per_arm_with_cuped"] = int(np.ceil(row["n_per_arm"] * (1 - rho**2)))
    n_c, n_t = int((~treat).sum()), int(treat.sum())
    plain = D.compare_means(y[~treat], y[treat], alpha)
    with_cuped = D.compare_means(adj[~treat], adj[treat], alpha)
    any_click = D.compare_means((y[~treat] > 0).astype(float), (y[treat] > 0).astype(float), alpha)
    n_arm = min(n_c, n_t)
    sd_c, sd_t = float(y[~treat].std(ddof=1)), float(y[treat].std(ddof=1))
    test = {
        "n_control": n_c,
        "n_treatment": n_t,
        "clicks": plain.to_dict(),
        "clicks_cuped": with_cuped.to_dict(),
        "any_click": any_click.to_dict(),
        "cuped": {
            "theta": theta,
            "rho": rho,
            "variance_reduction": rho**2,
            "se_ratio": with_cuped.se / plain.se if plain.se else None,
        },
        "true_effect_inside_ci": plain.ci95[0] <= true_effect <= plain.ci95[1],
        "true_effect_inside_cuped_ci": with_cuped.ci95[0] <= true_effect <= with_cuped.ci95[1],
        "mde_at_this_size": D.mde_for_n(n_arm, sd_c, sd_t, alpha, power),
        "power_for_true_effect": D.power_for_n(n_arm, sd_c, sd_t, true_effect, alpha),
        "n_per_arm_for_true_effect": D.n_per_arm(sd_c, sd_t, abs(true_effect), alpha, power)
        if true_effect
        else None,
    }

    # ---- 5. reading it early -----------------------------------------------------------------
    tau2 = max(float(plan[min(1, len(plan) - 1)]["absolute_mde"]) ** 2, 1e-12)
    order = rng.permutation(n)
    arr_c = adj[order][~treat[order]][:n_arm]
    arr_t = adj[order][treat[order]][:n_arm]
    pts = S.look_points(n_arm, int(s["n_looks"]))
    diff, naive, valid = S.stats_at_looks(arr_c, arr_t, pts, tau2)
    naive_stop = S.first_stop(naive, pts, alpha)
    msprt_stop = S.first_stop(valid, pts, alpha)
    n_sims = int(s["n_sims"])
    # Pools are CUPED-adjusted outcomes from the experiment, so the simulations read the same
    # metric the live test does. A/A draws both arms from control.
    pool_c, pool_t = adj[~treat], adj[treat]
    aa = S.rejection_rates(pool_c, pool_c, n_arm, int(s["n_looks"]), tau2, alpha, n_sims, rng)
    ab = S.rejection_rates(pool_c, pool_t, n_arm, int(s["n_looks"]), tau2, alpha, n_sims, rng)
    sequential = {
        "metric": "clicks, CUPED-adjusted",
        "tau2": tau2,
        "looks_n_per_arm": pts.tolist(),
        "diff_at_looks": diff.tolist(),
        "naive_p_at_looks": naive.tolist(),
        "msprt_p_at_looks": valid.tolist(),
        "naive_first_stop": naive_stop.__dict__,
        "msprt_first_stop": msprt_stop.__dict__,
        "aa_simulation": aa,
        "ab_simulation": ab,
    }
    return {
        "settings": {key: s[key] for key in DEFAULTS},
        "click_model": {
            "p_relevant": model.p_relevant,
            "p_other": model.p_other,
            "k": k,
            "examination": model.examination().tolist(),
            "assumed": True,
        },
        "offline": offline,
        "truth": truth,
        "design": {
            "srm": {**srm.__dict__, "ok": srm.ok},
            "pre_period": {"mean_clicks": mean_pre, "sd_clicks": sd_pre},
            "sample_size": plan,
        },
        "test": test,
        "sequential": sequential,
    }


def run(cfg: Config, window: str) -> dict[str, Any]:
    s = settings(cfg)
    k = int(s["k"])
    thr = float(cfg.section("eval").get("primary_threshold", 4.0))
    scored = RP.score_window(cfg, window)
    d = scored.d
    lists = arm_lists(scored, (str(s["control"]), str(s["treatment"])), k)
    rel = protocol.relevance_matrix(d.labels, d.users, d.n_items, thr)
    n_rel = np.asarray(rel.sum(axis=1)).ravel().astype(int)
    items_c, items_t = lists[str(s["control"])], lists[str(s["treatment"])]
    result = analyse(
        M.hits_matrix(items_c, rel),
        items_c != NO_ITEM,
        M.hits_matrix(items_t, rel),
        items_t != NO_ITEM,
        n_rel,
        d.histories.sizes() > 0,
        d.users,
        s,
    )
    record = report.run_record(
        config=str(cfg.source),
        config_hash=cfg.hash(),
        window=window,
        cutoffs=d.cutoffs.to_dict(),
        query_moment=d.t_c,
        label_window=[d.t_c, d.t_end],
        relevance_threshold=thr,
        **result,
    )
    out_dir = cfg.results_dir / window
    io.write_json(out_dir / "experiment.json", record)
    moment = d.cutoffs.to_dict()[f"t_{window}_iso"]
    (out_dir / "experiment.md").write_text(markdown(record, moment), encoding="utf-8")
    return record


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.2f}%"


def markdown(rec: dict[str, Any], moment: str) -> str:
    s, t, truth, test = rec["settings"], rec["click_model"], rec["truth"], rec["test"]
    seq, design = rec["sequential"], rec["design"]
    k = t["k"]
    c, ct = test["clicks"], test["clicks_cuped"]
    lines = [
        f"# Simulated A/B test, window `{rec['window']}` (query moment {moment})",
        "",
        f"`{s['treatment']}` (treatment) against `{s['control']}` (control), "
        f"{truth['population']} users, split by hash with salt `{s['salt']}`.",
        "",
        f"Clicks are simulated, not observed: a position-based model with a "
        f"{t['p_relevant']:g} click chance on a relevant movie and {t['p_other']:g} on any other, "
        f"times 1/log2(position + 1) for being looked at. Change these in the `experiment` "
        f"section of the config.",
        "",
        "## Offline truth (same users, both lists)",
        "",
        "| cohort | users | NDCG@10 control | NDCG@10 treatment | difference [95%] | lift |",
        "|---|---:|---:|---:|---|---:|",
    ]
    names = {"all_evaluable": "everyone with a liked movie", "warm": "users with a history"}
    for cohort, o in rec["offline"].items():
        dd = o[f"ndcg@{k}_diff"]
        lines.append(
            f"| {names.get(cohort, cohort)} | {o['n_users']} | {o[f'ndcg@{k}_control']:.4f} | "
            f"{o[f'ndcg@{k}_treatment']:.4f} | {dd['mean']:+.4f} "
            f"[{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}] | "
            f"{_pct(o[f'ndcg@{k}_relative_lift'])} |"
        )
    lines += [
        "",
        f"Under the click model, every user's expected clicks give a true effect of "
        f"{truth['true_effect']:+.5f} clicks per user ({_pct(truth['true_relative_lift'])}), "
        f"from {truth['expected_clicks_control']:.4f} to {truth['expected_clicks_treatment']:.4f}.",
        "",
        "## Design",
        "",
        f"Sample ratio check: {design['srm']['n_control']} control, "
        f"{design['srm']['n_treatment']} treatment, p = {design['srm']['p_value']:.3f} "
        f"({'no mismatch' if design['srm']['ok'] else 'MISMATCH, do not read the result'}).",
        "",
        f"Users per arm for {s['power']:.0%} power at alpha {s['alpha']:g}, planned from a "
        f"control-only pre-period (mean {design['pre_period']['mean_clicks']:.4f}, "
        f"sd {design['pre_period']['sd_clicks']:.4f} clicks):",
        "",
        "| relative effect | users per arm | with CUPED |",
        "|---:|---:|---:|",
    ]
    for row in design["sample_size"]:
        lines.append(
            f"| {row['relative_mde']:.0%} | {row['n_per_arm']:,} | "
            f"{row['n_per_arm_with_cuped']:,} |"
        )
    lines += [
        "",
        "## The test, read once at the end",
        "",
        "| outcome | control | treatment | difference [95%] | lift | p |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for label, r in (
        ("clicks", c),
        ("clicks, CUPED", ct),
        ("any click", test["any_click"]),
    ):
        lines.append(
            f"| {label} | {r['mean_control']:.4f} | {r['mean_treatment']:.4f} | "
            f"{r['diff']:+.5f} [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] | "
            f"{_pct(r['relative_lift'])} | {r['p_value']:.4f} |"
        )
    need = test["n_per_arm_for_true_effect"]
    naive_n = seq["naive_first_stop"]["n_per_arm"]
    msprt_n = seq["msprt_first_stop"]["n_per_arm"]
    lines += [
        "",
        f"CUPED: rho = {test['cuped']['rho']:.3f}, so the standard error is "
        f"{test['cuped']['se_ratio']:.3f} times the plain one.",
        f"The true effect is {'inside' if test['true_effect_inside_ci'] else 'outside'} the plain "
        f"interval and {'inside' if test['true_effect_inside_cuped_ci'] else 'outside'} the CUPED "
        f"interval. With {min(test['n_control'], test['n_treatment']):,} users per arm the "
        f"smallest effect found {s['power']:.0%} of the time is {test['mde_at_this_size']:.5f} "
        f"clicks; the power for the true effect is {test['power_for_true_effect']:.2f}"
        + (f", and {need:,} users per arm would give {s['power']:.0%}." if need else "."),
        "",
        "## Reading the test early",
        "",
        f"Read {len(seq['looks_n_per_arm'])} times as users arrive, on CUPED-adjusted clicks.",
        "",
        "| rule | stops at users per arm |",
        "|---|---:|",
        f"| naive p < {s['alpha']:g} at any look | {naive_n or 'never'} |",
        f"| mSPRT always-valid p < {s['alpha']:g} | {msprt_n or 'never'} |",
        "",
        f"{seq['aa_simulation']['n_sims']} simulated tests of each kind, "
        f"{seq['aa_simulation']['n_per_arm']:,} users per arm, read "
        f"{seq['aa_simulation']['n_looks']} times:",
        "",
        "| rule | A/A: false positives | A/B: finds the effect |",
        "|---|---:|---:|",
    ]
    aa, ab = seq["aa_simulation"], seq["ab_simulation"]
    for label, key in (
        ("read once at the end", "fixed_horizon"),
        ("naive, stop at first p < alpha", "naive_peeking"),
        ("mSPRT, stop at first p < alpha", "msprt"),
    ):
        lines.append(f"| {label} | {aa[key]:.1%} | {ab[key]:.1%} |")
    lines += [
        "",
        f"When the effect is real, the mSPRT stops after {ab['msprt_mean_stop_n_per_arm']:,.0f} "
        f"users per arm on average (the full {ab['n_per_arm']:,} when it does not stop).",
        "",
    ]
    return "\n".join(lines)
