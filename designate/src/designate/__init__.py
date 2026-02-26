"""Designate: Adaptive experimental design platform."""

__version__ = "0.1.0"

from designate.experiment import (
    BWD,
    BinaryOutcome,
    Boolean,
    Categorical,
    ContinuousOutcome,
    DoubleThompsonSampling,
    Encoding,
    Experiment,
    FixedProbability,
    Integer,
    Normalization,
    Numeric,
    ThompsonSampling,
)

__all__ = [
    "BWD",
    "BinaryOutcome",
    "Boolean",
    "Categorical",
    "ContinuousOutcome",
    "DoubleThompsonSampling",
    "Encoding",
    "Experiment",
    "FixedProbability",
    "Integer",
    "Normalization",
    "Numeric",
    "ThompsonSampling",
]
