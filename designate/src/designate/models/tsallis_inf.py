"""Tsallis-INF for adaptive treatment assignment.

Implements Tsallis-INF (Zimmert & Seldin, 2021): Follow-the-Regularized-Leader
with Tsallis entropy at q=1/2 over importance-weighted loss estimates.  It
achieves optimal regret in both stochastic and adversarial environments.

The regularizer ψ(p) = −Σᵢ √pᵢ provides *implicit exploration*: arms are
never starved of probability mass, so no explicit ε-greedy or UCB bonus is
needed.  The arm set is fixed at construction, as the regret analysis
assumes a fixed *K*.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, cast

import numpy as np

from designate.types import Covariates, Observation

from ._util import rescale
from .base import IncrementalModel, ModelParams


class OutcomeMode(StrEnum):
    """How observed responses are interpreted."""

    REWARD = "reward"  # higher is better; converted to loss via 1 − rescaled
    LOSS = "loss"  # lower is better; used directly as loss


class TsallisInfParams(ModelParams):
    """Hyperparameters for :class:`TsallisInfModel`."""

    outcome_mode: OutcomeMode = OutcomeMode.REWARD
    outcome_min: float = 0.0
    outcome_max: float = 1.0


class TsallisInfModel(IncrementalModel):
    """Tsallis-INF over cumulative importance-weighted losses.

    Each update requires the *factual* logged propensity of the assigned
    arm — the probability in force when it was assigned — as the
    importance weight.  This is what the estimator needs under batched or
    delayed feedback, and it makes the accumulated loss order-invariant.
    """

    Params = TsallisInfParams

    @property
    def params(self) -> TsallisInfParams:
        return cast(TsallisInfParams, self._params)

    def _reset(self) -> None:
        self.cumulative_losses = {t: 0.0 for t in self.treatment_labels}
        self.t = 0

    def _to_loss(self, response: Any) -> float:
        scaled = rescale(response, self.params.outcome_min, self.params.outcome_max)
        return 1.0 - scaled if self.params.outcome_mode == OutcomeMode.REWARD else scaled

    def _update(self, observation: Observation) -> None:
        t = self.treatment_labels[self._label_index(observation.treatment)]
        p = observation.propensity
        if p is None or not 0.0 < p <= 1.0:
            msg = f"TsallisInfModel requires a logged propensity in (0, 1], got {p!r}"
            raise ValueError(msg)
        self.cumulative_losses[t] += self._to_loss(observation.response) / p
        self.t += 1

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        return self._compute_probs_at_round(self.t + 1)

    @staticmethod
    def _safe_sum(c_sq: float, losses: np.ndarray, lam: float) -> float:
        """Compute Σ c²/(lossesᵢ + λ)² with overflow protection."""
        denom = losses + lam
        # Use log-space for large denominators to avoid overflow in squaring
        log_terms = np.log(c_sq) - 2.0 * np.log(np.abs(denom))
        # Clip to avoid overflow when exponentiating back
        log_terms = np.minimum(log_terms, 700.0)
        return float(np.sum(np.exp(log_terms)))

    def _solve_lagrange(self, losses: np.ndarray, c_sq: float) -> float:
        """Find Lagrange multiplier λ via bisection.

        Solves  Σᵢ c² / (lossesᵢ + λ)² = 1  for λ > −min(losses).
        The left-hand side is strictly decreasing in λ and diverges to +∞
        as λ → −min(losses)⁺, so exactly one root exists.
        """
        lo = -float(np.min(losses)) + 1e-12
        hi = lo + np.sqrt(c_sq * len(losses))

        # Ensure upper bound is large enough
        while self._safe_sum(c_sq, losses, hi) > 1.0:
            hi *= 2.0

        for _ in range(100):  # sufficient for ~30 digits of precision
            mid = (lo + hi) / 2.0
            if self._safe_sum(c_sq, losses, mid) > 1.0:
                lo = mid
            else:
                hi = mid

        return (lo + hi) / 2.0

    def _compute_probs_at_round(self, t_round: int) -> dict[str, float]:
        """Compute FTRL probabilities for round *t_round*.

        Uses the Tsallis-1/2 regularizer with the learning rate of
        Theorem 1 of Zimmert & Seldin (2021) for the importance-weighted
        estimator, ηₜ = 2/√t (equivalently regularization strength
        αₜ = 1/ηₜ = √t/2).  The closed-form solution is
        pᵢ = C² / (L̂ᵢ + λ)² with C = 2/ηₜ = √t and λ chosen so the
        probabilities sum to 1.
        """
        K = len(self.treatment_labels)
        if K == 0:
            return {}
        if K == 1:
            return {self.treatment_labels[0]: 1.0}

        # C² = (2/ηₜ)² = (√t)² = t   with ηₜ = 2/√t
        c_sq = float(max(t_round, 1))
        losses = np.array([self.cumulative_losses[arm] for arm in self.treatment_labels])

        lam = self._solve_lagrange(losses, c_sq)

        # Compute probabilities in log-space for numerical stability
        denom = losses + lam
        log_probs = np.log(c_sq) - 2.0 * np.log(denom)
        log_probs -= np.max(log_probs)  # shift for numerical stability
        probs = np.exp(log_probs)

        # Floor to preserve implicit exploration under finite precision
        probs = np.maximum(probs, 1e-10 / K)
        probs = probs / probs.sum()

        return {arm: float(p) for arm, p in zip(self.treatment_labels, probs, strict=True)}

    def _get_state(self) -> dict[str, Any]:
        return {"cumulative_losses": dict(self.cumulative_losses), "t": self.t}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.cumulative_losses = dict(state["cumulative_losses"])
        self.t = state["t"]
