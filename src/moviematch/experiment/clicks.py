"""A position-based click model, the stated assumption that turns offline lists into clicks.

A user sees their top ``k`` list once per session. The chance they look at position r (counted
from 1) is 1 / log2(r + 1), the same discount NDCG uses. If they look, they click a movie they
went on to rate at or above the relevance threshold with probability ``p_relevant`` and any other
movie with ``p_other``. Under this model a user's expected clicks per session are

    p_other * (sum of examination over the shown positions) + (p_relevant - p_other) * DCG@k

so the true effect of swapping one list for another is (p_relevant - p_other) times the change in
DCG@k, the unnormalized form of the offline NDCG@k. That is the link between the offline metric
and what the simulated test measures. The probabilities are assumptions, not estimates: no click
data exists for MovieLens, and the report says so next to every number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClickModel:
    p_relevant: float = 0.5
    p_other: float = 0.05
    k: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.p_other <= self.p_relevant <= 1.0:
            raise ValueError("need 0 <= p_other <= p_relevant <= 1")

    def examination(self) -> np.ndarray:
        return 1.0 / np.log2(np.arange(2, self.k + 2))

    def click_probability(self, hits: np.ndarray, shown: np.ndarray) -> np.ndarray:
        """(n, k) chance of a click at each position; zero where no movie was shown."""
        h, s = hits[:, : self.k], shown[:, : self.k]
        p = np.where(h, self.p_relevant, self.p_other) * self.examination()[: h.shape[1]]
        return np.where(s, p, 0.0)

    def expected_clicks(self, hits: np.ndarray, shown: np.ndarray, sessions: int = 1) -> np.ndarray:
        return sessions * self.click_probability(hits, shown).sum(axis=1)

    def simulate(
        self, hits: np.ndarray, shown: np.ndarray, rng: np.random.Generator, sessions: int = 1
    ) -> np.ndarray:
        """Clicks per user over ``sessions`` independent sessions."""
        p = self.click_probability(hits, shown)
        return rng.binomial(sessions, p).sum(axis=1)
