"""Offline evaluation protocol for one window.

Given recommendations made at the window's query moment ``t_c`` and the held-out labels in
``[t_c, t_end)``, compute per-user metrics for every relevance threshold and aggregate them with
bootstrap intervals, overall and by slice. A user counts in a cohort's denominator only if they
have at least one relevant label at that threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviematch.eval import metrics as M
from moviematch.retrieval.base import Recommendations

HISTORY_BUCKETS = ((1, 5), (6, 20), (21, 100), (101, None))


@dataclass
class EvalContext:
    """Facts about the catalog at the cutoff, shared by every model evaluated on a window."""

    n_items: int
    genre_matrix: np.ndarray  # (n_items, n_genres)
    raters_before: np.ndarray  # (n_items,) users who rated each item before t_c
    n_users_before: int
    catalog: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    @classmethod
    def build(cls, movies: pd.DataFrame, train: pd.DataFrame, n_items: int) -> EvalContext:
        genres = sorted({g for gs in movies["genres"] for g in gs})
        gidx = {g: i for i, g in enumerate(genres)}
        gm = np.zeros((n_items, max(len(genres), 1)), dtype=np.uint8)
        for item, gs in zip(movies["item_idx"], movies["genres"], strict=True):
            for g in gs:
                gm[item, gidx[g]] = 1
        raters = np.bincount(train["item_idx"].to_numpy(np.int64), minlength=n_items)
        return cls(
            n_items=n_items,
            genre_matrix=gm,
            raters_before=raters,
            n_users_before=int(train["user_idx"].nunique()),
            catalog=np.flatnonzero(raters > 0),
        )


def relevance_matrix(
    labels: pd.DataFrame, users: np.ndarray, n_items: int, threshold: float
) -> sp.csr_matrix:
    rel = labels[labels["rating"] >= threshold]
    row = pd.Index(users).get_indexer(rel["user_idx"].to_numpy())
    keep = row >= 0
    return sp.csr_matrix(
        (np.ones(int(keep.sum()), dtype=bool), (row[keep], rel["item_idx"].to_numpy()[keep])),
        shape=(len(users), n_items),
    )


def _summarize(values: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    lo, hi = M.bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {"mean": float(values.mean()) if len(values) else float("nan"), "ci95": [lo, hi]}


def per_user_metrics(
    recs: Recommendations,
    rel: sp.csr_matrix,
    ctx: EvalContext,
    retrieval_ks: tuple[int, ...],
    ranking_ks: tuple[int, ...],
) -> pd.DataFrame:
    n_rel = np.asarray(rel.sum(axis=1)).ravel().astype(int)
    hits = M.hits_matrix(recs.items, rel)
    out: dict[str, np.ndarray] = {"user_idx": recs.users, "n_relevant": n_rel}
    for k in retrieval_ks:
        out[f"recall@{k}"] = M.recall_at_k(hits, n_rel, k)
    for k in ranking_ks:
        out[f"recall@{k}"] = M.recall_at_k(hits, n_rel, k)
        out[f"hitrate@{k}"] = M.hit_rate_at_k(hits, k)
        out[f"ndcg@{k}"] = M.ndcg_at_k(hits, n_rel, k)
        out[f"map@{k}"] = M.map_at_k(hits, n_rel, k)
    top10 = recs.items[:, :10]
    out["ild@10"] = M.intra_list_diversity(top10, ctx.genre_matrix)
    out["novelty@10"] = M.novelty(top10, ctx.raters_before, ctx.n_users_before)
    return pd.DataFrame(out)


def evaluate(
    recs: Recommendations,
    queries: pd.DataFrame,
    labels: pd.DataFrame,
    ctx: EvalContext,
    thresholds: tuple[float, ...] = (4.0,),
    retrieval_ks: tuple[int, ...] = (50, 500),
    ranking_ks: tuple[int, ...] = (10,),
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate metrics for the users in ``recs`` (all assumed to be in ``queries``)."""
    q = queries.set_index("user_idx").loc[recs.users]
    result: dict[str, Any] = {}
    for thr in thresholds:
        rel = relevance_matrix(labels, recs.users, ctx.n_items, thr)
        per_user = per_user_metrics(recs, rel, ctx, retrieval_ks, ranking_ks)
        per_user["n_history"] = q["n_history"].to_numpy()
        per_user["cohort"] = q["cohort"].to_numpy()
        evaluable = per_user[per_user["n_relevant"] > 0]
        metric_cols = [c for c in per_user.columns if "@" in c]

        block: dict[str, Any] = {}
        for cohort, grp in evaluable.groupby("cohort"):
            idx = np.flatnonzero(per_user["n_relevant"].to_numpy() > 0)
            mask = per_user["cohort"].to_numpy()[idx] == cohort
            items10 = recs.items[idx[mask], :10]
            entry: dict[str, Any] = {
                "n_users": int(len(grp)),
                "n_relevant_labels": int(grp["n_relevant"].sum()),
                "metrics": {c: _summarize(grp[c].to_numpy(), n_boot, seed) for c in metric_cols},
                "catalog_coverage@10": M.catalog_coverage(items10, len(ctx.catalog)),
                "gini@10": M.gini(items10, ctx.catalog),
            }
            slices = {}
            for lo, hi in HISTORY_BUCKETS:
                sel = grp[(grp["n_history"] >= lo) & ((grp["n_history"] <= hi) if hi else True)]
                if len(sel):
                    slices[f"history_{lo}_{hi or 'plus'}"] = {
                        "n_users": int(len(sel)),
                        "metrics": {c: float(sel[c].mean()) for c in metric_cols},
                    }
            entry["history_slices"] = slices
            block[str(cohort)] = entry
        result[f"threshold_{thr:g}"] = block
    return result


def label_reachability(labels: pd.DataFrame, threshold: float) -> dict[str, Any]:
    rel = labels[labels["rating"] >= threshold]
    n = len(rel)
    known = int(rel["item_known"].sum()) if n else 0
    return {
        "relevant_labels": int(n),
        "on_items_known_at_cutoff": known,
        "share_on_new_items": float(1 - known / n) if n else 0.0,
    }
