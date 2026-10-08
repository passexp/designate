"""Designate: Adaptive experimental design platform."""

__version__ = "0.1.0"

from designate.config.schema import (
    CovariateType,
    OutcomeType,
    Step,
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
    Feature,
    FixedProbability,
    Integer,
    LinearThompsonSampling,
    Numeric,
    ThompsonSampling,
    TreatmentSpec,
    TsallisInf,
    Vector,
)
from designate.types import (
    AssignmentResult,
    ContinuousAssignment,
    DiscreteAssignment,
    FactorialAssignment,
    PairAssignment,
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
    "Experiment",
    "FactorialAssignment",
    "FactorialTreatments",
    "Feature",
    "FixedProbability",
    "Integer",
    "LinearThompsonSampling",
    "Numeric",
    "OutcomeType",
    "PairAssignment",
    "Step",
    "ThompsonSampling",
    "TreatmentSpec",
    "TreatmentStructure",
    "TsallisInf",
    "Vector",
]
