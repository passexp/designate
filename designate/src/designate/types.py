"""Shared types for treatment structures and assignment results.

These types live in a separate module (not ``experiment`` or ``models``) to
avoid circular imports — both the model layer and the experiment API need them.
"""

from __future__ import annotations

from dataclasses import dataclass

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
