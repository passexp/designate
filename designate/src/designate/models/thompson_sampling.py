"""Thompson Sampling with Beta posteriors per arm.

Binary outcomes update the Beta posterior directly; bounded continuous
outcomes are rescaled to ``[0, 1]`` and used as fractional successes.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from pydantic import Field

from designate.types import Observation

from ._util import rescale
from .base import ContextFreeModel, IncrementalModel, ModelParams


class ThompsonSamplingParams(ModelParams):
    """Hyperparameters for :class:`ThompsonSamplingModel`.

    Attributes:
        n_mc: Posterior draws per arm when a model version's assignment
            probabilities are computed (once per version, not per request).
    """

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    outcome_min: float = 0.0
    outcome_max: float = 1.0
    n_mc: int = Field(default=10_000, ge=1)


class ThompsonSamplingModel(ContextFreeModel, IncrementalModel):
    """Independent Beta(alpha, beta) posterior per treatment arm.

    Assignment probabilities are the Monte Carlo frequency with which each
    arm has the largest posterior draw, over ``n_mc`` draws from the
    version's generator.  They are computed once per model version.
    """

    Params = ThompsonSamplingParams
    policy_version = 2  # per-version Monte Carlo (0.1.0 drew per request)

    @property
    def params(self) -> ThompsonSamplingParams:
        return cast(ThompsonSamplingParams, self._params)

    def _reset(self) -> None:
        self.alphas = {t: self.params.prior_alpha for t in self.treatment_labels}
        self.betas = {t: self.params.prior_beta for t in self.treatment_labels}

    def _update(self, observation: Observation) -> None:
        t = self.treatment_labels[self._label_index(observation.treatment)]
        assert observation.response is not None
        r = rescale(observation.response, self.params.outcome_min, self.params.outcome_max)
        self.alphas[t] += r
        self.betas[t] += 1.0 - r

    def _version_probs(self) -> dict[str, float]:
        labels, n = self.treatment_labels, self.params.n_mc
        rng = self.version_rng()
        draws = np.column_stack([rng.beta(self.alphas[t], self.betas[t], size=n) for t in labels])
        wins = np.bincount(np.argmax(draws, axis=1), minlength=len(labels))
        return {t: float(w) / n for t, w in zip(labels, wins, strict=True)}

    def _get_state(self) -> dict[str, Any]:
        return {"alphas": dict(self.alphas), "betas": dict(self.betas)}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.alphas = dict(state["alphas"])
        self.betas = dict(state["betas"])
