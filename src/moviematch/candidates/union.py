"""Merge per-source top lists into one candidate set per user and measure what it reaches.

Each source contributes its top ``quota`` items. The union keeps every distinct (user, item) pair,
with the item's rank and score in each source (rank -1 and score NaN where a source did not
propose it). These columns are the retrieval features the Phase 3 ranker will use.

Sources overlap, so the quotas alone leave part of the budget (the sum of the quotas) unused. With
``fill`` the spare slots go to the items the sources rank next, taken in proportion to the quotas.

The evaluation answers three questions per cohort and relevance threshold:

* how much of the relevant future the union reaches (union recall), against each source alone at
  its own quota and at the whole budget (the sum of the quotas), so the union is compared with a
  single retriever given the same number of slots;
* how large the union is once overlaps are removed;
* what each source adds: the share of the union's relevant hits that only that source found.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from moviematch.eval import metrics as M
from moviematch.eval.protocol import relevance_matrix
from moviematch.retrieval.base import NO_ITEM, Recommendations


def _keys(users: np.ndarray, items: np.ndarray, n_items: int) -> np.ndarray:
    return users.astype(np.int64) * np.int64(n_items) + items.astype(np.int64)


def build_union(
    recs: dict[str, Recommendations],
    quotas: dict[str, int],
    n_items: int,
    fill: bool = False,
) -> pd.DataFrame:
    """Long frame: user_idx, item_idx, n_sources, then ``rank__<src>`` and ``score__<src>``.

    With ``fill``, every source is read down to the whole budget. An item's priority is the lowest
    ``(rank + 1) / quota`` over its sources, and each user keeps the ``budget`` best items. Items
    inside a quota have priority <= 1 and number at most ``budget``, so they are always kept. The
    rank and score columns then cover each source's top ``budget`` items, not only its quota.
    """
    names = list(quotas)
    budget = sum(int(q) for q in quotas.values())
    users = recs[names[0]].users
    per_source: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in names:
        r = recs[name]
        if not np.array_equal(r.users, users):
            raise ValueError(f"source {name!r} was run for a different set of users")
        q = budget if fill else int(quotas[name])
        if r.items.shape[1] < q:
            raise ValueError(f"source {name!r} has {r.items.shape[1]} items per user, needs {q}")
        items = r.items[:, :q]
        rows = np.repeat(np.arange(len(users)), q)
        ranks = np.tile(np.arange(q, dtype=np.int32), len(users))
        flat = items.ravel()
        keep = flat != NO_ITEM
        keys = _keys(users[rows[keep]], flat[keep], n_items)
        per_source[name] = (keys, ranks[keep], r.scores[:, :q].ravel()[keep])

    all_keys = np.unique(np.concatenate([v[0] for v in per_source.values()]))
    out: dict[str, np.ndarray] = {
        "user_idx": (all_keys // n_items).astype(np.int32),
        "item_idx": (all_keys % n_items).astype(np.int32),
    }
    present = np.zeros(len(all_keys), dtype=np.int16)
    priority = np.full(len(all_keys), np.inf)
    for name, (keys, ranks, scores) in per_source.items():
        pos = np.searchsorted(all_keys, keys)
        rank_col = np.full(len(all_keys), -1, dtype=np.int32)
        score_col = np.full(len(all_keys), np.nan, dtype=np.float32)
        rank_col[pos] = ranks
        score_col[pos] = scores
        out[f"rank__{name}"] = rank_col
        out[f"score__{name}"] = score_col
        present += 1
        present -= (rank_col < 0).astype(np.int16)
        priority[pos] = np.minimum(priority[pos], (ranks + 1) / int(quotas[name]))
    out["n_sources"] = present
    frame = pd.DataFrame(out)
    if not fill:
        return frame
    # Best priority first within each user; ties go to the item more sources proposed.
    order = np.lexsort((out["item_idx"], -present, priority, out["user_idx"]))
    place = frame.iloc[order].groupby("user_idx", sort=False).cumcount().to_numpy()
    return frame.iloc[np.sort(order[place < budget])].reset_index(drop=True)


def _mean_ci(values: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    lo, hi = M.bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {"mean": float(values.mean()) if len(values) else float("nan"), "ci95": [lo, hi]}


def evaluate_union(
    cands: pd.DataFrame,
    recs: dict[str, Recommendations],
    quotas: dict[str, int],
    queries: pd.DataFrame,
    labels: pd.DataFrame,
    n_items: int,
    thresholds: tuple[float, ...] = (4.0,),
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    names = list(quotas)
    budget = int(sum(quotas.values()))
    users = recs[names[0]].users
    cohort = queries.set_index("user_idx").loc[users, "cohort"].to_numpy()
    row_of = pd.Index(users).get_indexer(cands["user_idx"].to_numpy())
    union_size = np.bincount(row_of, minlength=len(users))
    cand_keys = _keys(cands["user_idx"].to_numpy(), cands["item_idx"].to_numpy(), n_items)

    result: dict[str, Any] = {"budget": budget, "quotas": dict(quotas)}
    for thr in thresholds:
        rel = relevance_matrix(labels, users, n_items, thr)
        n_rel = np.asarray(rel.sum(axis=1)).ravel().astype(int)
        rel_coo = rel.tocoo()
        rel_keys = _keys(users[rel_coo.row], rel_coo.col, n_items)
        is_hit = np.isin(cand_keys, rel_keys)
        union_hits = np.bincount(row_of[is_hit], minlength=len(users))
        found = {
            name: cands[f"rank__{name}"].to_numpy()[is_hit] >= 0 for name in names
        }  # per relevant candidate, which sources proposed it
        hit_rows = row_of[is_hit]
        n_found = np.sum(np.stack(list(found.values())), axis=0) if found else np.array([])
        source_hits = {
            name: M.hits_matrix(recs[name].items[:, : max(budget, quotas[name])], rel)
            for name in names
        }

        block: dict[str, Any] = {}
        for c in sorted(set(cohort)):
            in_c = (cohort == c) & (n_rel > 0)
            if not in_c.any():
                continue
            denom = n_rel[in_c]
            entry: dict[str, Any] = {
                "n_users": int(in_c.sum()),
                "n_relevant_labels": int(denom.sum()),
                "union_recall": _mean_ci(union_hits[in_c] / denom, n_boot, seed),
                "union_size": {
                    "mean": float(union_size[in_c].mean()),
                    "p50": float(np.percentile(union_size[in_c], 50)),
                    "min": int(union_size[in_c].min()),
                    "max": int(union_size[in_c].max()),
                },
                "sources": {},
            }
            row_in_c = in_c[hit_rows]
            total_hits = int(row_in_c.sum())
            for name in names:
                h = source_hits[name][in_c]
                only = int((found[name] & (n_found == 1) & row_in_c).sum())
                entry["sources"][name] = {
                    "quota": int(quotas[name]),
                    f"recall@{quotas[name]}": _mean_ci(
                        M.recall_at_k(h, denom, quotas[name]), n_boot, seed
                    ),
                    f"recall@{budget}": _mean_ci(M.recall_at_k(h, denom, budget), n_boot, seed),
                    "share_of_union_hits": (
                        float((found[name] & row_in_c).sum() / total_hits) if total_hits else 0.0
                    ),
                    "share_of_union_hits_only_this_source": (
                        float(only / total_hits) if total_hits else 0.0
                    ),
                }
            block[str(c)] = entry
        result[f"threshold_{thr:g}"] = block
    return result


def markdown(result: dict[str, Any], threshold: float) -> str:
    budget = result["budget"]
    lines = []
    for cohort, e in result[f"threshold_{threshold:g}"].items():
        u = e["union_recall"]
        lines.append(
            f"\n### Cohort `{cohort}` ({e['n_users']} users, relevant >= {threshold:g})\n\n"
            f"Union recall: **{u['mean']:.4f}** [{u['ci95'][0]:.4f}, {u['ci95'][1]:.4f}]; "
            f"union size mean {e['union_size']['mean']:.1f} of a {budget}-slot budget.\n\n"
            f"| Source | quota | recall@quota | recall@{budget} | share of union hits "
            f"| found only by this source |\n|---|---|---|---|---|---|\n"
        )
        for name, s in e["sources"].items():
            q = s["quota"]
            rq, rb = s[f"recall@{q}"], s[f"recall@{budget}"]
            lines.append(
                f"| {name} | {q} | {rq['mean']:.4f} | {rb['mean']:.4f} "
                f"| {s['share_of_union_hits']:.3f} "
                f"| {s['share_of_union_hits_only_this_source']:.3f} |\n"
            )
    return "".join(lines)
