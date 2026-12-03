"""Fixed probability model: assigns treatments with pre-specified probabilities."""

from __future__ import annotations

from typing import cast

from designate.types import Covariates

from .base import ModelParams, StaticModel, validate_probabilities


class FixedProbabilityParams(ModelParams):
    """Hyperparameters for :class:`FixedProbabilityModel`.

    Attributes:
        treatment_probs: Probability per treatment label.  Must cover every
            label exactly.  ``None`` means uniform.
    """

    treatment_probs: dict[str, float] | None = None


class FixedProbabilityModel(StaticModel):
    """Assign treatments with fixed probabilities (A/B tests, infrastructure checks)."""

    Params = FixedProbabilityParams

    @property
    def params(self) -> FixedProbabilityParams:
        return cast(FixedProbabilityParams, self._params)

    def _reset(self) -> None:
        probs = self.params.treatment_probs
        if probs is None:
            probs = {t: 1.0 / len(self.treatment_labels) for t in self.treatment_labels}
        elif set(probs) != set(self.treatment_labels):
            msg = (
                f"treatment_probs keys {sorted(probs)} must match "
                f"treatment_labels {sorted(self.treatment_labels)}"
            )
            raise ValueError(msg)
        validate_probabilities(probs)
        self.treatment_probs = {t: float(probs[t]) for t in self.treatment_labels}

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self.treatment_probs)
