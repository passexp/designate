"""Thompson Sampling with Beta posteriors per arm.

Binary outcomes update the Beta posterior directly; bounded continuous
outcomes are rescaled to ``[0, 1]`` and used as fractional successes.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from designate.types import Covariates, Observation

from ._util import rescale
from .base import IncrementalModel, ModelParams

_N_DRAWS = 1000


class ThompsonSamplingParams(ModelParams):
    """Hyperparameters for :class:`ThompsonSamplingModel`."""

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    outcome_min: float = 0.0
    outcome_max: float = 1.0


class ThompsonSamplingModel(IncrementalModel):
    """Independent Beta(alpha, beta) posterior per treatment arm.

    Assignment probabilities are the Monte Carlo frequency with which each
    arm has the largest posterior draw.
    """

    Params = ThompsonSamplingParams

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

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        labels = self.treatment_labels
        draws = np.column_stack(
            [self._rng.beta(self.alphas[t], self.betas[t], size=_N_DRAWS) for t in labels]
        )
        wins = np.bincount(np.argmax(draws, axis=1), minlength=len(labels))
        return {t: float(w) / _N_DRAWS for t, w in zip(labels, wins, strict=True)}

    def _get_state(self) -> dict[str, Any]:
        return {"alphas": dict(self.alphas), "betas": dict(self.betas)}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.alphas = dict(state["alphas"])
        self.betas = dict(state["betas"])
