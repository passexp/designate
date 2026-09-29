"""Simplified interactive API for adaptive experiments.

:class:`Experiment` wraps the designate service layer in a handful of calls
that mirror the runner's endpoints.  The constructors used to describe an
experiment are the configuration classes themselves: :class:`Numeric`,
:class:`Categorical`, ... are covariate schemas, :class:`ThompsonSampling`,
:class:`BWD`, ... are each model's hyperparameters, and :class:`Feature`
nodes describe the feature graph.

Typical usage::

    from designate import DiscreteTreatments, Experiment, Feature, Numeric

    exp = Experiment(
        treatments=DiscreteTreatments(labels=["control", "treatment"]),
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
        features={"x": Feature(inputs=["age", "income"], steps=["standard"])},
        output="x",
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.to_label())  # "control" or "treatment"
    exp.submit_outcome("user-001", 1)
    version = exp.train()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from designate.config.schema import (
    BooleanCovariate,
    CategoricalCovariate,
    ContinuousTreatment,
    CovariateConfig,
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    FactorialTreatments,
    FeatureConfig,
    IntegerCovariate,
    ModelConfig,
    NumericCovariate,
    OutcomeConfig,
    OutcomeType,
    TreatmentConfig,
    VectorCovariate,
)
from designate.db import SQLiteBackend
from designate.db.base import DatabaseBackend
from designate.models import ModelParams, get_model_class, model_type_for_params
from designate.models.bwd_model import BWDParams
from designate.models.dts import DoubleThompsonSamplingParams
from designate.models.fixed import FixedProbabilityParams
from designate.models.linear_thompson_sampling import LinearThompsonSamplingParams
from designate.models.thompson_sampling import ThompsonSamplingParams
from designate.models.tsallis_inf import TsallisInfParams
from designate.services import AssignmentService, ModelUpdateService
from designate.storage import MemoryStorage
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult

logger = logging.getLogger(__name__)

# ── Constructors ──────────────────────────────────────────────────────
#
# Aliases of the config classes, so defaults and validation live in one place.

Numeric = NumericCovariate
Integer = IntegerCovariate
Boolean = BooleanCovariate
Categorical = CategoricalCovariate
Vector = VectorCovariate
Feature = FeatureConfig

ThompsonSampling = ThompsonSamplingParams
BWD = BWDParams
FixedProbability = FixedProbabilityParams
DoubleThompsonSampling = DoubleThompsonSamplingParams
LinearThompsonSampling = LinearThompsonSamplingParams
TsallisInf = TsallisInfParams

CovariateSpec = CovariateConfig
TreatmentSpec = TreatmentConfig
ModelSpec = ModelParams

__all__ = [
    "BWD",
    "BinaryOutcome",
    "Boolean",
    "Categorical",
    "ContinuousOutcome",
    "ContinuousTreatment",
    "DiscreteTreatments",
    "DoubleThompsonSampling",
    "Experiment",
    "FactorialTreatments",
    "Feature",
    "FixedProbability",
    "Integer",
    "LinearThompsonSampling",
    "Numeric",
    "ThompsonSampling",
    "TsallisInf",
    "Vector",
]


@dataclass(frozen=True)
class BinaryOutcome:
    """Binary (0/1) outcome specification."""


@dataclass(frozen=True)
class ContinuousOutcome:
    """Continuous outcome specification.

    Args:
        min: Optional lower bound.
        max: Optional upper bound.
    """

    min: float | None = None
    max: float | None = None


OutcomeSpec = BinaryOutcome | ContinuousOutcome


def _outcome_to_config(spec: OutcomeSpec) -> OutcomeConfig:
    if isinstance(spec, BinaryOutcome):
        return OutcomeConfig(type=OutcomeType.BINARY)
    return OutcomeConfig(type=OutcomeType.CONTINUOUS, min=spec.min, max=spec.max)


# ── Experiment class ──────────────────────────────────────────────────


class Experiment:
    """High-level interface for running an adaptive experiment.

    Wraps the designate service layer into a simple, synchronous API that
    mirrors the runner's FastAPI endpoints.  Sensible defaults let you get
    started with minimal configuration.

    Args:
        treatments: Treatment specification (only discrete is supported by models).
        covariates: Covariate name → schema (:class:`Numeric`, :class:`Categorical`, ...).
        features: Feature graph nodes (see :class:`Feature`).  Omit for the
            default graph (numeric pass-through, one-hot categoricals).
        output: Node(s) forming the model input; required with ``features``.
        name: Experiment name (for metadata).
        model: Model configuration.  Defaults to Thompson Sampling with
            uniform priors.
        outcome: Outcome type.  Defaults to binary.
        db: Database backend.  Defaults to in-memory SQLite.
        storage: Storage backend.  Defaults to in-memory storage.
        seed: Random seed for reproducibility.

    Example::

        exp = Experiment(
            treatments=DiscreteTreatments(labels=["control", "treatment"]),
            covariates={"age": Numeric(), "income": Numeric()},
        )
        result = exp.assign("user-001", {"age": 32, "income": 50_000})
        print(result.to_label())
        exp.submit_outcome("user-001", 1)
        exp.train()
    """

    def __init__(
        self,
        treatments: TreatmentSpec,
        covariates: dict[str, CovariateSpec],
        *,
        features: dict[str, FeatureConfig] | None = None,
        output: str | list[str] | None = None,
        name: str = "experiment",
        model: ModelSpec | None = None,
        outcome: OutcomeSpec | None = None,
        db: DatabaseBackend | None = None,
        storage: StorageBackend | None = None,
        seed: int | None = None,
    ) -> None:
        model = ThompsonSampling() if model is None else model
        self._config = ExperimentConfig(
            experiment=ExperimentMetadata(name=name),
            covariates=covariates,
            features=features or {},
            output=output,
            treatments=treatments,
            outcome=_outcome_to_config(BinaryOutcome() if outcome is None else outcome),
            model=ModelConfig(
                type=model_type_for_params(model),
                hyperparameters=model.model_dump(exclude_unset=True, mode="json"),
                seed=seed,
            ),
        )
        self._db = db if db is not None else SQLiteBackend(":memory:")
        self._storage = storage if storage is not None else MemoryStorage()

        self._assignment_svc = AssignmentService(self._config, self._db, self._storage)
        self._update_svc = ModelUpdateService(self._config, self._db, self._storage)
        self._update_svc.ensure_initial_model()
        self._assignment_svc.load_model()

    # ── Runner-parity methods ─────────────────────────────────────

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> AssignmentResult:
        """Assign a treatment to a participant.

        Normalizes covariates, computes assignment probabilities from the
        current model, samples a treatment, and persists the result.
        Equivalent to ``POST /assign`` on the runner.

        Args:
            participant_id: Unique participant identifier.
            covariates: Raw covariate values.

        Returns:
            A typed assignment result matching the treatment structure.
        """
        return self._assignment_svc.assign(participant_id, covariates)

    def submit_outcome(self, participant_id: str, outcome: Any) -> None:
        """Record a participant's outcome.

        Equivalent to ``POST /submit-response`` on the runner.

        Args:
            participant_id: Participant who was previously assigned.
            outcome: The observed outcome value.

        Raises:
            KeyError: If the participant has not been assigned.
        """
        row = self._db.get_participant(participant_id, ["participant_id"])
        if row is None:
            msg = f"Participant {participant_id!r} not found"
            raise KeyError(msg)

        response_time = datetime.now(UTC)
        self._db.upsert_participant(
            participant_id,
            {
                "response": json.dumps(outcome),
                "response_time": response_time.isoformat(),
            },
        )

    def train(self) -> str:
        """Retrain the model on all collected outcomes.

        Trains a new model version from all labelled data, saves it to
        storage, and reloads the assignment service.  Equivalent to
        ``POST /train`` on the runner.

        Returns:
            The new model version string.
        """
        version = self._update_svc.train()
        self._assignment_svc.load_model()
        self._assignment_svc.save_preprocessor()
        return version

    def get_treatment(self, participant_id: str) -> AssignmentResult:
        """Look up the treatment assigned to a participant.

        Equivalent to ``GET /get-treatment/{participant_id}`` on the runner.

        Args:
            participant_id: Participant identifier.

        Returns:
            A typed assignment result matching the treatment structure.

        Raises:
            KeyError: If the participant has not been assigned.
        """
        row = self._db.get_participant(participant_id, ["treatment"])
        if row is None or row["treatment"] is None:
            msg = f"Participant {participant_id!r} has not been assigned"
            raise KeyError(msg)
        return get_model_class(self._config.model.type).result_type.from_label(row["treatment"])

    def predict(self, covariates: dict[str, Any]) -> dict[str, float]:
        """Compute treatment probabilities without assigning.

        Preprocesses and normalizes covariates the same way ``assign`` does,
        then queries the model for assignment probabilities.  No participant
        record is created and model state is **not** mutated.

        Useful in notebooks for inspecting what the model would do for
        hypothetical covariate values.

        Args:
            covariates: Raw covariate values.

        Returns:
            Dictionary mapping treatment labels to probabilities.
        """
        return self._assignment_svc.predict(covariates)

    # ── Properties ────────────────────────────────────────────────

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._assignment_svc.model_version

    @property
    def config(self) -> ExperimentConfig:
        """The underlying experiment configuration."""
        return self._config

    @property
    def n_participants(self) -> int:
        """Number of participants assigned so far."""
        return self._db.count_participants()

    # ── Display ───────────────────────────────────────────────────

    def __repr__(self) -> str:
        labels = self._config.treatment_labels
        covs = list(self._config.covariates.keys())
        return (
            f"Experiment("
            f"name={self._config.experiment.name!r}, "
            f"model={self._config.model.type}, "
            f"treatments={labels}, "
            f"covariates={covs}, "
            f"n_participants={self.n_participants}, "
            f"version={self.model_version!r})"
        )
