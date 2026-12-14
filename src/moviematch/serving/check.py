"""Does the serving path give the same lists as the offline evaluation?

For every demo user, compare the engine's top 10 with the order the offline pipeline gives that
user's saved candidates at the same query moment. The bundle refits the sources, so this also
covers differences between two fits. No labels are read: this is a consistency check, not an
evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from moviematch import io
from moviematch.config import Config
from moviematch.eval import report
from moviematch.eval.baselines import load_window_data
from moviematch.ranking.features import build_features
from moviematch.ranking.pipeline import load_candidates
from moviematch.ranking.ranker import rank_candidates
from moviematch.serving import bundle as B
from moviematch.serving.engine import Engine


def run(cfg: Config, k: int = 10) -> dict[str, Any]:
    engine = Engine(B.load(cfg.artifacts_dir / "serving"))
    meta = engine.bundle.meta
    demo = engine.bundle.demo_history
    users = np.sort(demo["user_idx"].unique())
    d = load_window_data(cfg, meta["window"])
    if d.t_c != engine.t_c:
        raise ValueError("the bundle was exported for a different query moment")
    cands = load_candidates(cfg, meta["window"], d)
    cands = cands[cands["user_idx"].isin(users)].reset_index(drop=True)
    x, _ = build_features(cands, d.train, d.movies, d.histories, d.n_items, d.t_c, engine.threshold)
    offline = rank_candidates(cands, np.asarray(engine.bundle.model.predict(x)), users, k).items

    overlap, same_order = [], []
    for row, (_, h) in enumerate(demo.groupby("user_idx", sort=True)):
        history = engine.history(h["item_idx"], h["rating"], h["ts"])
        online = [r.item_idx for r in engine.recommend(history, k)]
        overlap.append(len(set(online) & set(offline[row].tolist())) / k)
        same_order.append(online == offline[row].tolist())
    record = report.run_record(
        config_hash=cfg.hash(),
        window=meta["window"],
        k=k,
        n_users=int(len(users)),
        mean_overlap=float(np.mean(overlap)),
        min_overlap=float(np.min(overlap)),
        share_same_set=float(np.mean(np.array(overlap) == 1.0)),
        share_same_order=float(np.mean(same_order)),
        bundle_git_commit=meta["git_commit"],
    )
    io.write_json(cfg.results_dir / "serving" / "consistency.json", record)
    return record
