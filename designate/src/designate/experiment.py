"""Simplified interactive API for adaptive experiments.

This module provides a high-level :class:`Experiment` class that wraps the
full designate service layer into a handful of calls mirroring the runner
FastAPI endpoints.  Type constructors (:class:`Numeric`, :class:`Categorical`,
etc.) replace raw config dicts with structured, IDE-friendly objects.

Typical usage::

    from designate import Experiment, Numeric, ThompsonSampling

    exp = Experiment(
        treatments=["control", "treatment"],
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    treatment = exp.assign("user-001", {"age": 32, "income": 50_000})
    exp.submit_outcome("user-001", 1)
    version = exp.train()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from designate.config.schema import (
    CategoricalValidation,
    CovariateConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NormalizationConfig,
    NumericValidation,
    OutcomeConfig,
    TreatmentConfig,
)
from designate.db import SQLiteBackend
from designate.db.base import DatabaseBackend
from designate.models import get_model_class
from designate.models.serialization import serialize_model
from designate.services import AssignmentService, ModelUpdateService
from designate.storage import MemoryStorage
from designate.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# ── Enums ─────────────────────────────────────────────────────────────


class Normalization(StrEnum):
    """Normalization methods for numeric covariates."""

    STANDARD = "standard"
    MINMAX = "minmax"
    WINSORIZE = "winsorize"
    QUANTILE = "quantile"


class Encoding(StrEnum):
    """Encoding methods for categorical covariates."""

    ONEHOT = "onehot"
    ORDINAL = "ordinal"


# ── Covariate type constructors ───────────────────────────────────────


@dataclass(frozen=True)
class Numeric:
    """Numeric (float) covariate specification.

    Args:
        min: Optional lower bound for validation.
        max: Optional upper bound for validation.
        normalize: Normalization method, or ``None`` to skip.
        required: Whether this covariate is required.
    """

    min: float | None = None
    max: float | None = None
    normalize: Normalization | None = Normalization.STANDARD
    required: bool = False


@dataclass(frozen=True)
class Integer:
    """Integer covariate specification.

    Args:
        min: Optional lower bound for validation.
        max: Optional upper bound for validation.
        normalize: Normalization method, or ``None`` to skip.
        required: Whether this covariate is required.
    """

    min: float | None = None
    max: float | None = None
    normalize: Normalization | None = Normalization.STANDARD
    required: bool = False


@dataclass(frozen=True)
class Categorical:
    """Categorical covariate specification.

    Args:
        values: Allowed category values.  ``None`` means any string accepted.
        encoding: How to encode categories for the model.
        required: Whether this covariate is required.
    """

    values: tuple[str, ...] | None = None
    encoding: Encoding = Encoding.ONEHOT
    required: bool = False


@dataclass(frozen=True)
class Boolean:
    """Boolean covariate specification.

    Args:
        required: Whether this covariate is required.
    """

    required: bool = False


CovariateSpec = Numeric | Integer | Categorical | Boolean

# ── Model type constructors ───────────────────────────────────────────


@dataclass(frozen=True)
class ThompsonSampling:
    """Thompson Sampling model configuration.

    Beta-Binomial Thompson Sampling for adaptive treatment assignment.
    Good default choice for experiments with binary or bounded outcomes.

    Args:
        prior_alpha: Alpha parameter for Beta prior (higher = more prior successes).
        prior_beta: Beta parameter for Beta prior (higher = more prior failures).
        outcome_min: Minimum possible outcome value (for rescaling continuous outcomes).
        outcome_max: Maximum possible outcome value (for rescaling continuous outcomes).
    """

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    outcome_min: float = 0.0
    outcome_max: float = 1.0


@dataclass(frozen=True)
class BWD:
    """Balancing Walk Design model configuration.

    Covariate-adaptive randomization that balances covariates across treatment
    arms.  Does not learn from outcomes — use when you want covariate balance
    rather than adaptive allocation.

    Args:
        delta: Probability-of-failure bound.
        q: Target marginal probability for each arm (0.5 = equal allocation).
        intercept: Whether to add an intercept term to the covariate vector.
        phi: Robustness parameter (1.0 = full balance, 0.0 = pure random).
        initial_N: Initial horizon for the walk (auto-expands by doubling).
    """

    delta: float = 0.05
    q: float = 0.5
    intercept: bool = True
    phi: float = 1.0
    initial_N: int = 128


@dataclass(frozen=True)
class FixedProbability:
    """Fixed probability model configuration.

    Assigns treatments with pre-specified fixed probabilities.  Useful for
    standard A/B tests without adaptation.

    Args:
        treatment_probs: Mapping of treatment labels to probabilities.
            If ``None``, equal probabilities are used.
    """

    treatment_probs: dict[str, float] | None = None


@dataclass(frozen=True)
class DoubleThompsonSampling:
    """Double Thompson Sampling model configuration.

    Dueling bandits algorithm for pairwise comparisons between treatments.

    Args:
        alpha: Confidence parameter for bounds calculation.
        n_mc: Number of Monte Carlo samples for probability estimation.
    """

    alpha: float = 0.5
    n_mc: int = 1000


ModelSpec = ThompsonSampling | BWD | FixedProbability | DoubleThompsonSampling

# ── Outcome type constructors ─────────────────────────────────────────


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

# ── Config builders (internal) ────────────────────────────────────────

_SEED_VERSION = "v00000000T000000"


def _covariate_to_config(spec: CovariateSpec) -> CovariateConfig:
    """Convert a covariate type constructor to a CovariateConfig."""
    if isinstance(spec, (Numeric, Integer)):
        validation = None
        if spec.min is not None or spec.max is not None:
            validation = NumericValidation(min=spec.min, max=spec.max)
        normalization = None
        if spec.normalize is not None:
            normalization = NormalizationConfig(method=spec.normalize.value)
        cov_type = "numeric" if isinstance(spec, Numeric) else "integer"
        return CovariateConfig(
            type=cov_type,
            validation=validation,
            normalization=normalization,
            required=spec.required,
        )
    if isinstance(spec, Categorical):
        validation = None
        if spec.values is not None:
            validation = CategoricalValidation(allowed_values=list(spec.values))
        return CovariateConfig(
            type="categorical",
            validation=validation,
            encoding=spec.encoding.value,
            required=spec.required,
        )
    # Boolean
    return CovariateConfig(type="boolean", required=spec.required)


def _model_to_config(
    spec: ModelSpec,
    treatments: list[str],
    covariates: dict[str, CovariateSpec],
    seed: int | None,
) -> ModelConfig:
    """Convert a model type constructor to a ModelConfig."""
    if isinstance(spec, ThompsonSampling):
        return ModelConfig(
            type="thompson_sampling",
            hyperparameters={
                "treatment_labels": treatments,
                "prior_alpha": spec.prior_alpha,
                "prior_beta": spec.prior_beta,
                "outcome_min": spec.outcome_min,
                "outcome_max": spec.outcome_max,
                "seed": seed,
            },
        )
    if isinstance(spec, BWD):
        numeric_names = [
            name for name, s in covariates.items() if isinstance(s, (Numeric, Integer))
        ]
        return ModelConfig(
            type="bwd",
            hyperparameters={
                "treatment_labels": treatments,
                "D": len(numeric_names),
                "delta": spec.delta,
                "q": spec.q,
                "intercept": spec.intercept,
                "phi": spec.phi,
                "seed": seed,
                "initial_N": spec.initial_N,
                "feature_names": numeric_names,
            },
        )
    if isinstance(spec, FixedProbability):
        hp: dict[str, Any] = {"treatments": treatments}
        if spec.treatment_probs is not None:
            hp["treatment_probs"] = dict(spec.treatment_probs)
        return ModelConfig(type="fixed_probability", hyperparameters=hp)
    # DoubleThompsonSampling
    return ModelConfig(
        type="double_thompson_sampling",
        hyperparameters={
            "alpha": spec.alpha,
            "n_mc": spec.n_mc,
            "seed": seed,
        },
    )


def _outcome_to_config(spec: OutcomeSpec) -> OutcomeConfig:
    """Convert an outcome type constructor to an OutcomeConfig."""
    if isinstance(spec, BinaryOutcome):
        return OutcomeConfig(type="binary")
    return OutcomeConfig(type="continuous", min=spec.min, max=spec.max)


def _build_config(
    name: str,
    treatments: list[str],
    covariates: dict[str, CovariateSpec],
    model: ModelSpec,
    outcome: OutcomeSpec,
    seed: int | None,
) -> ExperimentConfig:
    """Build an ExperimentConfig from type constructors."""
    covariate_configs = {k: _covariate_to_config(v) for k, v in covariates.items()}
    model_config = _model_to_config(model, treatments, covariates, seed)
    outcome_config = _outcome_to_config(outcome)

    return ExperimentConfig(
        experiment=ExperimentMetadata(name=name),
        covariates=covariate_configs,
        treatments=TreatmentConfig(labels=treatments),
        outcome=outcome_config,
        model=model_config,
    )


def _seed_initial_model(
    config: ExperimentConfig,
    storage: StorageBackend,
) -> None:
    """Create and save an initial model so AssignmentService can load it."""
    model_cls = get_model_class(config.model.type)
    model = model_cls(**config.model.hyperparameters)

    if not model.is_trained():
        model.train(covariates={}, treatments=[], responses=[])

    storage.save_model(_SEED_VERSION, serialize_model(model))
    logger.info("Seeded initial model %s", _SEED_VERSION)


# ── Experiment class ──────────────────────────────────────────────────


class Experiment:
    """High-level interface for running an adaptive experiment.

    Wraps the designate service layer into a simple, synchronous API that
    mirrors the runner's FastAPI endpoints.  Sensible defaults let you get
    started with minimal configuration.

    Args:
        treatments: Treatment arm labels (at least 2).
        covariates: Mapping of covariate names to type constructors.
        name: Experiment name (for metadata).
        model: Model configuration.  Defaults to Thompson Sampling with
            uniform priors.
        outcome: Outcome type.  Defaults to binary.
        db: Database backend.  Defaults to in-memory SQLite.
        storage: Storage backend.  Defaults to in-memory storage.
        seed: Random seed for reproducibility.

    Example::

        exp = Experiment(
            treatments=["control", "treatment"],
            covariates={"age": Numeric(), "income": Numeric()},
        )
        treatment = exp.assign("user-001", {"age": 32, "income": 50_000})
        exp.submit_outcome("user-001", 1)
        exp.train()
    """

    def __init__(
        self,
        treatments: list[str],
        covariates: dict[str, CovariateSpec],
        *,
        name: str = "experiment",
        model: ModelSpec | None = None,
        outcome: OutcomeSpec | None = None,
        db: DatabaseBackend | None = None,
        storage: StorageBackend | None = None,
        seed: int | None = None,
    ) -> None:
        if model is None:
            model = ThompsonSampling()
        if outcome is None:
            outcome = BinaryOutcome()

        self._config = _build_config(name, treatments, covariates, model, outcome, seed)
        self._db = db if db is not None else SQLiteBackend(":memory:")
        self._storage = storage if storage is not None else MemoryStorage()

        _seed_initial_model(self._config, self._storage)

        self._assignment_svc = AssignmentService(self._config, self._db, self._storage)
        self._update_svc = ModelUpdateService(self._config, self._db, self._storage)
        self._assignment_svc.load_model()

    # ── Runner-parity methods ─────────────────────────────────────

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> str:
        """Assign a treatment to a participant.

        Normalizes covariates, computes assignment probabilities from the
        current model, samples a treatment, and persists the result.
        Equivalent to ``POST /assign`` on the runner.

        Args:
            participant_id: Unique participant identifier.
            covariates: Raw covariate values.

        Returns:
            The assigned treatment label.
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
        self._assignment_svc.save_normalizer()
        return version

    def get_treatment(self, participant_id: str) -> str:
        """Look up the treatment assigned to a participant.

        Equivalent to ``GET /get-treatment/{participant_id}`` on the runner.

        Args:
            participant_id: Participant identifier.

        Returns:
            The treatment label.

        Raises:
            KeyError: If the participant has not been assigned.
        """
        row = self._db.get_participant(participant_id, ["treatment"])
        if row is None:
            msg = f"Participant {participant_id!r} not found"
            raise KeyError(msg)
        return row["treatment"]

    # ── Properties ────────────────────────────────────────────────

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._assignment_svc.model_version

    @property
    def config(self) -> ExperimentConfig:
        """The underlying experiment configuration."""
        return self._config
