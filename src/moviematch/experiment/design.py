"""Experiment design: who gets which arm, whether the split looks right, and how many users.

* Assignment hashes a salt and the user id, so a user keeps their arm across sessions and the
  split can be rebuilt from the ids alone.
* The sample ratio mismatch (SRM) check is a chi-square test of the arm counts against the
  planned share. A small p-value means the assignment or the logging is broken and the result
  should not be read.
* Sample size uses the normal approximation for a difference in means with two-sided level
  ``alpha``: n per arm = (z_{1-alpha/2} + z_{power})^2 (sd_a^2 + sd_b^2) / mde^2.
* CUPED (Deng et al., 2013) subtracts theta * (x - mean(x)) from the outcome, with x a metric
  measured before the experiment and theta = cov(y, x) / var(x). The mean is unchanged and the
  variance falls by the share rho^2 that x explains, so the same test needs (1 - rho^2) times
  the users.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


def assign_arms(user_ids: np.ndarray, salt: str, treatment_share: float = 0.5) -> np.ndarray:
    """True where a user is in the treatment arm. Deterministic in (salt, user id)."""
    if not 0.0 < treatment_share < 1.0:
        raise ValueError("treatment_share must be between 0 and 1")
    u = np.empty(len(user_ids))
    for i, uid in enumerate(np.asarray(user_ids).tolist()):
        digest = hashlib.sha256(f"{salt}:{uid}".encode()).digest()
        u[i] = int.from_bytes(digest[:8], "big") / 2**64
    return u < treatment_share


@dataclass(frozen=True)
class SrmResult:
    n_control: int
    n_treatment: int
    expected_share: float
    observed_share: float
    p_value: float

    @property
    def ok(self) -> bool:
        """The usual alarm level for SRM is p < 0.001, stricter than the test itself."""
        return self.p_value >= 1e-3


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> SrmResult:
    total = n_control + n_treatment
    expected = [total * (1 - expected_share), total * expected_share]
    p = float(stats.chisquare([n_control, n_treatment], f_exp=expected).pvalue) if total else 1.0
    return SrmResult(n_control, n_treatment, expected_share, n_treatment / max(total, 1), p)


def _z(alpha: float, power: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))


def n_per_arm(
    sd_control: float, sd_treatment: float, mde: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Users per arm to detect an absolute difference ``mde`` with the given power."""
    if mde <= 0:
        raise ValueError("mde must be positive")
    return math.ceil(_z(alpha, power) ** 2 * (sd_control**2 + sd_treatment**2) / mde**2)


def mde_for_n(
    n: int, sd_control: float, sd_treatment: float, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute difference that ``n`` users per arm detect with the given power."""
    return _z(alpha, power) * math.sqrt((sd_control**2 + sd_treatment**2) / n)


def power_for_n(
    n: int, sd_control: float, sd_treatment: float, delta: float, alpha: float = 0.05
) -> float:
    """Chance a two-sided test with ``n`` users per arm rejects when the true gain is ``delta``."""
    se = math.sqrt((sd_control**2 + sd_treatment**2) / n)
    z = float(stats.norm.ppf(1 - alpha / 2))
    shift = abs(delta) / se
    return float(stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift))


def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """CUPED-adjusted outcome, theta, and the correlation rho between ``y`` and ``x``.

    Theta is estimated on both arms pooled, which keeps the adjustment the same for each arm
    and leaves the difference in means unbiased.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    vx = float(x.var())
    if vx == 0 or len(y) < 2:
        return y.copy(), 0.0, 0.0
    cov = float(np.mean((y - y.mean()) * (x - x.mean())))
    theta = cov / vx
    sy = float(y.std())
    rho = cov / math.sqrt(vx) / sy if sy > 0 else 0.0
    return y - theta * (x - x.mean()), theta, rho


@dataclass(frozen=True)
class Comparison:
    """Treatment minus control on one outcome, with a Welch interval and p-value."""

    mean_control: float
    mean_treatment: float
    diff: float
    ci95: tuple[float, float]
    p_value: float
    se: float

    @property
    def relative_lift(self) -> float:
        return self.diff / self.mean_control if self.mean_control else float("nan")

    def to_dict(self) -> dict[str, float | list[float]]:
        return {
            "mean_control": self.mean_control,
            "mean_treatment": self.mean_treatment,
            "diff": self.diff,
            "ci95": list(self.ci95),
            "p_value": self.p_value,
            "relative_lift": self.relative_lift,
            "se": self.se,
        }


def compare_means(control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> Comparison:
    a = np.asarray(control, dtype=float)
    b = np.asarray(treatment, dtype=float)
    diff = float(b.mean() - a.mean())
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = float(stats.norm.ppf(1 - alpha / 2))
    p = float(2 * stats.norm.sf(abs(diff) / se)) if se > 0 else (0.0 if diff else 1.0)
    return Comparison(float(a.mean()), float(b.mean()), diff, (diff - z * se, diff + z * se), p, se)
