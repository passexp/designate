"""Designate: Adaptive experimental design platform."""

__version__ = "0.1.0"

from designate.config.schema import (
    CovariateType,
    Encoding,
    Normalization,
    OutcomeType,
    TreatmentStructure,
)
from designate.experiment import (
    BWD,
    AssignmentResult,
    BinaryOutcome,
    Boolean,
    Categorical,
    ContinuousAssignment,
    ContinuousOutcome,
    ContinuousTreatment,
    DiscreteAssignment,
    DiscreteTreatments,
    DoubleThompsonSampling,
    Experiment,
    FactorialAssignment,
    FactorialTreatments,
    FixedProbability,
    Integer,
    Numeric,
    ThompsonSampling,
    TreatmentSpec,
)

__all__ = [
    "AssignmentResult",
    "BWD",
    "BinaryOutcome",
    "Boolean",
    "Categorical",
    "ContinuousAssignment",
    "ContinuousOutcome",
    "ContinuousTreatment",
    "CovariateType",
    "DiscreteAssignment",
    "DiscreteTreatments",
    "DoubleThompsonSampling",
    "Encoding",
    "Experiment",
    "FactorialAssignment",
    "FactorialTreatments",
    "FixedProbability",
    "Integer",
    "Normalization",
    "Numeric",
    "OutcomeType",
    "ThompsonSampling",
    "TreatmentSpec",
    "TreatmentStructure",
]
