"""Shared types for covariates, observations, and assignment results.

These types live in a separate module (not ``experiment`` or ``models``) to
avoid circular imports — both the model layer and the experiment API need them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np

# ── Covariate and response type aliases ──────────────────────────────

Covariates = np.ndarray
"""Single-participant covariates — 1-D float array of shape ``(D,)``."""

Response = float | int | bool | str
"""A single participant response.  Numeric for most models; the winning
label (or ``"tie"``) for pairwise models.  Observation-stream models (see
:class:`~designate.models.ObservationStreamModel`) define their own JSON
payloads, such as a vector of outcomes for a batch of tasks."""


@dataclass(frozen=True, slots=True)
class Observation:
    """One assigned unit as seen by a model update.

    Attributes:
        covariates: Processed covariate vector, shape ``(D,)``.
        treatment: Stored treatment label (see :meth:`AssignmentResult.to_label`).
        response: Observed outcome, or ``None`` for assignment-time replay.
        propensity: Logged probability with which *treatment* was assigned,
            or ``None`` when it was not recorded.
        observation_id: For an :class:`~designate.models.ObservationStreamModel`,
            which of the participant's independently keyed outcomes *response*
            is; ``None`` when *response* is the participant's complete response.
    """

    covariates: Covariates
    treatment: str
    response: Response | None = None
    propensity: float | None = None
    observation_id: str | None = None


# ── Assignment result types ──────────────────────────────────────────


class Assignment(Protocol):
    """Interface shared by all assignment result types.

    ``to_label`` produces the string persisted in the ``treatment`` column
    and used as the key of ``assignment_probs``; ``from_label`` inverts it.
    """

    def to_label(self) -> str: ...

    @classmethod
    def from_label(cls, label: str) -> Self: ...


@dataclass(frozen=True)
class DiscreteAssignment:
    """Assignment to one of K named arms."""

    label: str

    def to_label(self) -> str:
        return self.label

    @classmethod
    def from_label(cls, label: str) -> DiscreteAssignment:
        return cls(label=label)


@dataclass(frozen=True)
class PairAssignment:
    """Assignment of a pair of arms to be compared (dueling bandits)."""

    first: str
    second: str

    def to_label(self) -> str:
        return f"{self.first},{self.second}"

    @classmethod
    def from_label(cls, label: str) -> PairAssignment:
        first, sep, second = label.partition(",")
        if not sep or not first or not second:
            msg = f"Expected a pair label 'A,B', got {label!r}"
            raise ValueError(msg)
        return cls(first=first, second=second)


@dataclass(frozen=True)
class FactorialAssignment:
    """Assignment to a combination of factor levels (reserved)."""

    levels: dict[str, str]

    def to_label(self) -> str:
        return json.dumps(self.levels, sort_keys=True)

    @classmethod
    def from_label(cls, label: str) -> FactorialAssignment:
        return cls(levels=json.loads(label))


@dataclass(frozen=True)
class ContinuousAssignment:
    """Assignment of a real-valued treatment (reserved)."""

    value: float

    def to_label(self) -> str:
        return repr(self.value)

    @classmethod
    def from_label(cls, label: str) -> ContinuousAssignment:
        return cls(value=float(label))


AssignmentResult = DiscreteAssignment | PairAssignment | FactorialAssignment | ContinuousAssignment
