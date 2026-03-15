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
    BinaryOutcome,
    Boolean,
    Categorical,
    ContinuousOutcome,
    ContinuousTreatment,
    DiscreteTreatments,
    DoubleThompsonSampling,
    Experiment,
    FactorialTreatments,
    FixedProbability,
    Integer,
    LinearThompsonSampling,
    Numeric,
    ThompsonSampling,
    TreatmentSpec,
    TsallisInf,
)
from designate.types import (
    AssignmentResult,
    ContinuousAssignment,
    DiscreteAssignment,
    FactorialAssignment,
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
    "LinearThompsonSampling",
    "Normalization",
    "Numeric",
    "OutcomeType",
    "ThompsonSampling",
    "TreatmentSpec",
    "TreatmentStructure",
    "TsallisInf",
]
