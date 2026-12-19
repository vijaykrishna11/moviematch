"""Run records and result tables.

Every evaluation writes a JSON record with the command, git commit, config hash, dataset
manifest, split dates, hardware and package versions, so a number in the README can be traced
to exactly how it was produced.
"""

from __future__ import annotations

import contextlib
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

PACKAGES = ("pyspark", "numpy", "pandas", "scipy", "pyarrow", "lightgbm", "fastapi", "torch")


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def hardware() -> dict[str, Any]:
    mem = None
    with contextlib.suppress(ValueError, OSError, AttributeError):
        mem = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "memory_gb": mem,
        "os": platform.platform(),
    }


def software() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            continue
    return versions


def command_line(argv: list[str] | None = None) -> str:
    """The command, with the script's path made relative so no home folder or user name is kept."""
    args = list(sys.argv if argv is None else argv)
    if args and os.path.isabs(args[0]):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        repo = os.path.dirname(root)  # the folder that holds src/
        path = os.path.abspath(args[0])
        args[0] = (
            os.path.relpath(path, repo)
            if path.startswith(repo + os.sep)
            else os.path.basename(path)
        )
    return " ".join(args)


def run_record(**extra: Any) -> dict[str, Any]:
    return {
        "created_at": datetime.now(tz=UTC).isoformat(),
        "command": command_line(),
        "git_commit": _git_sha(),
        "hardware": hardware(),
        "software": software(),
        **extra,
    }


def markdown_table(
    results: dict[str, Any],
    threshold: str = "threshold_4",
    cohort: str = "warm",
    retrieval_ks: tuple[int, ...] = (50, 500),
    ranking_k: int = 10,
) -> str:
    """One row per model for one threshold and cohort: mean and 95% interval."""
    cols = [f"recall@{k}" for k in retrieval_ks]
    cols += [f"{m}@{ranking_k}" for m in ("ndcg", "map", "recall", "hitrate")]
    extra = ["catalog_coverage@10", "gini@10"]
    lines = [
        "| model | users | "
        + " | ".join(cols)
        + " | ild@10 | novelty@10 | "
        + " | ".join(extra)
        + " |",
        "|---" * (len(cols) + len(extra) + 4) + "|",
    ]
    for model, res in results.items():
        entry = res.get(threshold, {}).get(cohort)
        if not entry:
            continue
        m = entry["metrics"]

        def cell(name: str, m: dict[str, Any] = m) -> str:
            if name not in m:
                return "n/a"
            lo, hi = m[name]["ci95"]
            return f"{m[name]['mean']:.4f} [{lo:.4f}, {hi:.4f}]"

        row = [model, str(entry["n_users"])] + [cell(c) for c in cols]
        row += [f"{m['ild@10']['mean']:.3f}", f"{m['novelty@10']['mean']:.2f}"]
        row += [f"{entry[e]:.4f}" for e in extra]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
