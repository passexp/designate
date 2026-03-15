"""Shared types for treatment structures and assignment results.

These types live in a separate module (not ``experiment`` or ``models``) to
avoid circular imports — both the model layer and the experiment API need them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# ── Covariate and response type aliases ──────────────────────────────

Covariates = np.ndarray
"""Single-participant covariates — 1-D float array of shape ``(D,)``."""

CovariatesBatch = np.ndarray
"""Batch covariates for model training — 2-D float array of shape ``(N, D)``."""

Response = float | None
"""A single participant response (float), or None when absent."""


class TrainingData(NamedTuple):
    """Batch training data as returned by ``_prepare_training_data``."""

    covariates: CovariatesBatch
    treatments: list[str]
    responses: list[float] | None


# ── Assignment result types ──────────────────────────────────────────


@dataclass(frozen=True)
class DiscreteAssignment:
    """Assignment to one of K named arms."""

    label: str


@dataclass(frozen=True)
class FactorialAssignment:
    """Assignment to a combination of factor levels."""

    levels: dict[str, str]


@dataclass(frozen=True)
class ContinuousAssignment:
    """Assignment of a real-valued treatment."""

    value: float


AssignmentResult = DiscreteAssignment | FactorialAssignment | ContinuousAssignment
