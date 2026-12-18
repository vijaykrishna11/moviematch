"""Looking at a running test without breaking its error rate.

A fixed-horizon test promises a 5% false-positive rate only if it is read once, at the planned
sample size. Checking it every day and stopping the first time p < 0.05 raises that rate well
above 5%. The mixture sequential probability ratio test (mSPRT; Johari, Pekelis and Walsh, 2017)
gives a p-value that stays valid however often it is read.

For a difference in means with estimated variance s^2 = var_a / n_a + var_b / n_b and a normal
mixture over the true difference with variance ``tau2``, the likelihood ratio against "no
difference" is

    L = sqrt(s^2 / (s^2 + tau2)) * exp(diff^2 * tau2 / (2 * s^2 * (s^2 + tau2)))

and the always-valid p-value is the running minimum of 1 / L. Stopping the first time it drops
below alpha keeps the false-positive rate at or below alpha. The price is more users than a
fixed-horizon test needs when the gain is exactly the one it was planned for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def look_points(n_max: int, n_looks: int) -> np.ndarray:
    """Per-arm sample sizes at which the test is read, equally spaced and ending at ``n_max``."""
    pts = np.unique(np.linspace(n_max / n_looks, n_max, n_looks).round().astype(int))
    return pts[pts >= 2]


def _moments(y: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Running mean and variance (ddof=1) of the last axis of ``y`` at each look point."""
    c1 = np.cumsum(y, axis=-1)[..., pts - 1]
    c2 = np.cumsum(y * y, axis=-1)[..., pts - 1]
    mean = c1 / pts
    var = np.maximum((c2 - pts * mean**2) / (pts - 1), 0.0)
    return mean, var


def stats_at_looks(
    control: np.ndarray, treatment: np.ndarray, pts: np.ndarray, tau2: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference, naive two-sided p-value and mSPRT always-valid p-value at each look.

    Both arms are read at the same per-arm counts ``pts``; the last axis is arrival order, so
    extra leading axes run many simulated tests at once.
    """
    if tau2 <= 0:
        raise ValueError("tau2 must be positive")
    ma, va = _moments(control, pts)
    mb, vb = _moments(treatment, pts)
    diff = mb - ma
    s2 = (va + vb) / pts
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s2 > 0, np.abs(diff) / np.sqrt(s2), 0.0)
        log_l = 0.5 * np.log(s2 / (s2 + tau2)) + diff**2 * tau2 / (2 * s2 * (s2 + tau2))
    log_l = np.where(s2 > 0, log_l, 0.0)
    naive = 2 * stats.norm.sf(z)
    always_valid = np.minimum.accumulate(np.minimum(1.0, np.exp(-log_l)), axis=-1)
    return diff, naive, always_valid


@dataclass(frozen=True)
class StopRule:
    stopped: bool
    look: int | None  # index into the look points, None if it never stopped
    n_per_arm: int | None


def first_stop(p_values: np.ndarray, pts: np.ndarray, alpha: float) -> StopRule:
    below = np.flatnonzero(p_values < alpha)
    if len(below) == 0:
        return StopRule(False, None, None)
    i = int(below[0])
    return StopRule(True, i, int(pts[i]))


def rejection_rates(
    control_pool: np.ndarray,
    treatment_pool: np.ndarray,
    n_per_arm: int,
    n_looks: int,
    tau2: float,
    alpha: float,
    n_sims: int,
    rng: np.random.Generator,
    chunk: int = 50,
) -> dict[str, float]:
    """Monte Carlo: resample both arms from the given outcome pools and read the test at each look.

    Passing the same pool twice is an A/A test, where every rejection is a false positive.
    Returns how often each reading rule rejects and, for the mSPRT, the mean per-arm sample size
    at which it stopped (the full ``n_per_arm`` when it did not).
    """
    pts = look_points(n_per_arm, n_looks)
    once = peek = msprt = 0
    stop_n = 0.0
    done = 0
    while done < n_sims:
        m = min(chunk, n_sims - done)
        a = rng.choice(control_pool, size=(m, n_per_arm), replace=True).astype(float)
        b = rng.choice(treatment_pool, size=(m, n_per_arm), replace=True).astype(float)
        _, naive, valid = stats_at_looks(a, b, pts, tau2)
        once += int((naive[:, -1] < alpha).sum())
        peek += int((naive < alpha).any(axis=1).sum())
        hit = valid < alpha
        msprt += int(hit.any(axis=1).sum())
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), len(pts) - 1)
        stop_n += float(pts[first].sum())
        done += m
    return {
        "fixed_horizon": once / n_sims,
        "naive_peeking": peek / n_sims,
        "msprt": msprt / n_sims,
        "msprt_mean_stop_n_per_arm": stop_n / n_sims,
        "n_looks": int(len(pts)),
        "n_per_arm": int(n_per_arm),
        "n_sims": int(n_sims),
    }
