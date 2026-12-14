"""LambdaRank over the candidate union: labels, training, and turning scores into lists."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from moviematch.retrieval.base import NO_ITEM, Recommendations


def candidate_labels(
    cands: pd.DataFrame, labels: pd.DataFrame, n_items: int, threshold: float
) -> np.ndarray:
    """1 where the user rated the candidate at or above ``threshold`` in the window, else 0."""
    rel = labels[labels["rating"] >= threshold]

    def key(frame: pd.DataFrame) -> np.ndarray:
        return frame["user_idx"].to_numpy(np.int64) * n_items + frame["item_idx"].to_numpy(np.int64)

    return np.isin(key(cands), key(rel)).astype(np.int8)


def holdout_users(users: np.ndarray, share: float, seed: int) -> np.ndarray:
    """A random share of the users, for early stopping and for choosing between settings."""
    rng = np.random.default_rng(seed)
    n = max(1, round(len(users) * share))
    return np.sort(rng.choice(np.sort(users), size=n, replace=False))


def _group_sizes(users: np.ndarray) -> np.ndarray:
    change = np.flatnonzero(np.diff(users)) + 1
    return np.diff(np.concatenate([[0], change, [len(users)]]))


def expand_params(params: dict[str, Any], grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = sorted(grid)
    combos = itertools.product(*(grid[k] for k in keys))
    return [{**params, **dict(zip(keys, combo, strict=True))} for combo in combos]


def train_ranker(
    x: np.ndarray,
    names: list[str],
    y: np.ndarray,
    users: np.ndarray,
    warm: np.ndarray,
    conf: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Fit one LambdaRank model per setting and keep the best on held-out users.

    Rows must be sorted by user. ``warm`` marks rows of users with a history. Both cohorts train
    the model; early stopping and the choice of setting use NDCG@10 on held-out warm users, all
    from the ranker window, so the validation window plays no part in training.
    """
    import lightgbm as lgb

    if (np.diff(users) < 0).any():
        raise ValueError("candidate rows must be sorted by user")
    seed = int(conf.get("seed", 0))
    positives = np.unique(users[y > 0])  # users with nothing to rank up teach LambdaRank nothing
    held = holdout_users(positives, float(conf.get("holdout_share", 0.2)), seed)
    in_held = np.isin(users, held)
    fit = np.isin(users, positives) & ~in_held
    check = in_held & warm
    if not fit.any() or not check.any():
        raise ValueError("not enough users with relevant candidates to train the ranker")

    base = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
        **conf.get("params", {}),
    }
    dtrain = lgb.Dataset(
        x[fit], y[fit], group=_group_sizes(users[fit]), feature_name=names, params=base
    ).construct()
    dcheck = lgb.Dataset(
        x[check], y[check], group=_group_sizes(users[check]), reference=dtrain, params=base
    ).construct()
    rounds = int(conf.get("num_boost_round", 1000))
    stop = int(conf.get("early_stopping_rounds", 50))
    grid = conf.get("grid", {})
    best: Any = None
    best_trial: dict[str, Any] = {}
    trials: list[dict[str, Any]] = []
    for params in expand_params(base, grid):
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=rounds,
            valid_sets=[dcheck],
            valid_names=["holdout"],
            callbacks=[lgb.early_stopping(stop, verbose=False)],
        )
        trial = {k: params[k] for k in sorted(grid)}
        trial["trees"] = int(model.best_iteration)
        trial["holdout_ndcg@10"] = float(model.best_score["holdout"]["ndcg@10"])
        trials.append(trial)
        if best is None or trial["holdout_ndcg@10"] > best_trial["holdout_ndcg@10"]:
            best, best_trial = model, trial
    gain = best.feature_importance("gain", iteration=best.best_iteration)
    share = gain / max(float(gain.sum()), 1e-12)
    info = {
        "trials": trials,
        "best": best_trial,
        "params": base,
        "n_train_users": int(len(np.unique(users[fit]))),
        "n_holdout_warm_users": int(len(np.unique(users[check]))),
        "n_train_rows": int(fit.sum()),
        "positive_share": float(y[fit].mean()),
        "feature_gain_share": {names[i]: float(share[i]) for i in np.argsort(-share)},
    }
    return best, info


def rank_candidates(
    cands: pd.DataFrame, scores: np.ndarray, users: np.ndarray, k: int
) -> Recommendations:
    """Each user's candidates by descending score (ties: lower item index), cut or padded to k."""
    item = cands["item_idx"].to_numpy()
    rows = pd.Index(users).get_indexer(cands["user_idx"].to_numpy())
    if (rows < 0).any():
        raise ValueError("candidates include users without a query in this window")
    order = np.lexsort((item, -np.asarray(scores, dtype=np.float64), rows))
    r = rows[order]
    place = np.arange(len(r)) - np.searchsorted(r, r, side="left")
    keep = place < k
    items = np.full((len(users), k), NO_ITEM, dtype=np.int32)
    out = np.full((len(users), k), -np.inf, dtype=np.float32)
    items[r[keep], place[keep]] = item[order][keep]
    out[r[keep], place[keep]] = np.asarray(scores)[order][keep]
    return Recommendations(users, items, out)


def source_order_score(cands: pd.DataFrame, source: str, fallback: str) -> np.ndarray:
    """Score that keeps ``source``'s own order, then ``fallback``'s order for the rest."""
    far = 1e6
    r = cands[f"rank__{source}"].to_numpy(np.float64)
    f = cands[f"rank__{fallback}"].to_numpy(np.float64)
    return np.where(r >= 0, -r, -far - np.where(f >= 0, f, far))


def rrf_score(cands: pd.DataFrame, sources: list[str], c: float = 60.0) -> np.ndarray:
    """Reciprocal rank fusion: a simple, untrained way to merge the sources' orders."""
    total = np.zeros(len(cands))
    for s in sources:
        r = cands[f"rank__{s}"].to_numpy(np.float64)
        total += np.where(r >= 0, 1.0 / (c + np.maximum(r, 0.0) + 1.0), 0.0)
    return total
