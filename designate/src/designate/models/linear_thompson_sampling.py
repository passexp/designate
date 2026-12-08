"""Linear Thompson Sampling for contextual treatment assignment.

Implements the disjoint linear model of Agrawal & Goyal (2013): each arm
keeps an independent Bayesian linear regression.  Assignment probabilities
are estimated by Monte Carlo — sample a weight vector from each arm's
Gaussian posterior and count how often each arm scores highest.  The weight
draws depend only on the model version, so they are drawn once per version
(:meth:`~designate.models.BaseModel.prepare`); a request scores the
participant's covariates against them.

Reference:
    Agrawal, S. & Goyal, N. (2013). Thompson Sampling for Contextual Bandits
    with Linear Payoffs. *ICML 2013*.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from pydantic import Field
from scipy.linalg import solve_triangular

from designate.types import Covariates, Observation

from ._util import rescale
from .base import CovariateModel, IncrementalModel, ModelParams


class LinearThompsonSamplingParams(ModelParams):
    """Hyperparameters for :class:`LinearThompsonSamplingModel`.

    Attributes:
        alpha: Exploration scale on the posterior covariance.
        lam: Ridge prior precision (``λI``).
        intercept: Prepend ``1.0`` to the covariate vector.
        outcome_min, outcome_max: Bounds for rescaling responses to ``[0, 1]``.
        n_mc: Posterior weight draws per arm, drawn once per model version.
    """

    alpha: float = Field(default=1.0, gt=0)
    lam: float = Field(default=1.0, gt=0)
    intercept: bool = True
    outcome_min: float = 0.0
    outcome_max: float = 1.0
    n_mc: int = Field(default=1000, ge=1)


class LinearThompsonSamplingModel(CovariateModel, IncrementalModel):
    """Per-arm Bayesian linear regression with posterior ``N(B⁻¹f, αB⁻¹)``.

    ``B_a = λI + Σ xᵢxᵢᵀ`` is the precision and ``f_a = Σ rᵢxᵢ`` the
    reward-weighted context sum.  A Cholesky factor of each ``B_a`` is kept
    up to date with rank-1 updates.  Each version draws ``n_mc`` posterior
    weight vectors per arm from its generator; a participant's probabilities
    are the fractions of those draws under which each arm scores highest.
    """

    Params = LinearThompsonSamplingParams
    policy_version = 2  # per-version posterior draws (0.1.0 drew per request)

    @property
    def params(self) -> LinearThompsonSamplingParams:
        return cast(LinearThompsonSamplingParams, self._params)

    @property
    def _dim(self) -> int:
        return self.D + int(self.params.intercept)

    def _expand(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate(([1.0], x)) if self.params.intercept else np.asarray(x, float)

    def _reset(self) -> None:
        d, lam = self._dim, self.params.lam
        self._B = {t: lam * np.eye(d) for t in self.treatment_labels}
        self._f = {t: np.zeros(d) for t in self.treatment_labels}
        self._L = {t: np.sqrt(lam) * np.eye(d) for t in self.treatment_labels}

    @staticmethod
    def _cholupdate(L: np.ndarray, x: np.ndarray) -> None:
        """In-place rank-1 update so that ``L Lᵀ + x xᵀ = L' L'ᵀ`` (O(d²))."""
        x = x.copy()
        d = len(x)
        for k in range(d):
            r = np.hypot(L[k, k], x[k])
            c = r / L[k, k]
            s = x[k] / L[k, k]
            L[k, k] = r
            if k + 1 < d:
                L[k + 1 :, k] = (L[k + 1 :, k] + s * x[k + 1 :]) / c
                x[k + 1 :] = c * x[k + 1 :] - s * L[k + 1 :, k]

    def _update(self, observation: Observation) -> None:
        t = self.treatment_labels[self._label_index(observation.treatment)]
        assert observation.response is not None
        x = self._expand(observation.covariates)
        r = rescale(observation.response, self.params.outcome_min, self.params.outcome_max)
        self._B[t] += np.outer(x, x)
        self._f[t] += r * x
        self._cholupdate(self._L[t], x)

    def posterior_mean(self, treatment: str) -> np.ndarray:
        """Posterior mean ``B⁻¹f`` for *treatment*, via two triangular solves."""
        L = self._L[treatment]
        y = solve_triangular(L, self._f[treatment], lower=True)
        return solve_triangular(L, y, lower=True, trans="T")

    def _compute_prepared(self) -> np.ndarray:
        """Posterior weight draws ``θ = μ + √α·L⁻ᵀz``, shape ``(K, n_mc, d)``."""
        rng = self.version_rng()
        n_mc, d, scale = self.params.n_mc, self._dim, np.sqrt(self.params.alpha)
        draws = np.empty((len(self.treatment_labels), n_mc, d))
        for i, t in enumerate(self.treatment_labels):
            z = rng.standard_normal((n_mc, d))
            w = solve_triangular(self._L[t], z.T, lower=True, trans="T").T
            draws[i] = self.posterior_mean(t) + scale * w
        return draws

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        labels = self.treatment_labels
        if len(labels) == 1:
            return {labels[0]: 1.0}
        self.prepare()
        scores = self._prepared @ self._expand(processed_covariates)  # (K, n_mc)
        wins = np.bincount(np.argmax(scores, axis=0), minlength=len(labels))
        return {t: float(w) / self.params.n_mc for t, w in zip(labels, wins, strict=True)}

    def _get_state(self) -> dict[str, Any]:
        return {
            "B": {t: self._B[t].tolist() for t in self.treatment_labels},
            "f": {t: self._f[t].tolist() for t in self.treatment_labels},
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self._B = {t: np.array(v, dtype=float) for t, v in state["B"].items()}
        self._f = {t: np.array(v, dtype=float) for t, v in state["f"].items()}
        self._L = {t: np.linalg.cholesky(B) for t, B in self._B.items()}
