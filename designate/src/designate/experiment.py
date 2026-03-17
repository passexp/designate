"""Simplified interactive API for adaptive experiments.

This module provides a high-level :class:`Experiment` class that wraps the
full designate service layer into a handful of calls mirroring the runner
FastAPI endpoints.  Type constructors (:class:`Numeric`, :class:`Categorical`,
etc.) replace raw config dicts with structured, IDE-friendly objects.

Typical usage::

    from designate import Experiment, Numeric, ThompsonSampling
    from designate.experiment import DiscreteTreatments

    exp = Experiment(
        treatments=DiscreteTreatments(labels=("control", "treatment")),
        covariates={"age": Numeric(min=18, max=80), "income": Numeric()},
    )

    result = exp.assign("user-001", {"age": 32, "income": 50_000})
    print(result.label)  # "control" or "treatment"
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
    CategoricalValidation,
    CovariateConfig,
    CovariateType,
    Encoding,
    ExperimentConfig,
    ExperimentMetadata,
    HashingConfig,
    ModelConfig,
    Normalization,
    NormalizationConfig,
    NumericValidation,
    OutcomeConfig,
    OutcomeType,
    TreatmentConfig,
    TreatmentStructure,
)
from designate.db import SQLiteBackend
from designate.db.base import DatabaseBackend
from designate.models import ModelType, get_model_class
from designate.models.serialization import serialize_model
from designate.services import AssignmentService, ModelUpdateService
from designate.storage import MemoryStorage
from designate.storage.base import StorageBackend
from designate.types import (
    AssignmentResult,
    DiscreteAssignment,
)

logger = logging.getLogger(__name__)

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
        values: Allowed category values.  ``None`` means any string accepted
            (requires ``encoding=Encoding.HASHING``).
        encoding: How to encode categories for the model.
            - ``ONEHOT`` (default): One-hot encode into binary columns.
              Requires ``values`` to be specified.
            - ``ORDINAL``: Integer encode in order of ``values``.
              Requires ``values`` to be specified.
            - ``HASHING``: Feature hashing into fixed-size vector.
              Works without ``values`` for open-ended categories.
        n_features_out: Output dimensionality for hashing encoding.
            Only used when ``encoding=Encoding.HASHING``.
        required: Whether this covariate is required.
    """

    values: tuple[str, ...] | None = None
    encoding: Encoding = Encoding.ONEHOT
    n_features_out: int = 32
    required: bool = False

    def __post_init__(self) -> None:
        if self.n_features_out < 1:
            raise ValueError(f"n_features_out must be >= 1, got {self.n_features_out}")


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


@dataclass(frozen=True)
class LinearThompsonSampling:
    """Linear Thompson Sampling model configuration.

    Contextual bandit with per-arm Bayesian linear regression.  Uses participant
    covariates to personalise treatment assignment while learning from outcomes.

    Args:
        alpha: Exploration parameter — scales the posterior covariance.
        lam: Ridge regularization strength (prior precision).
        intercept: Whether to prepend a 1.0 to the feature vector.
        outcome_min: Minimum possible outcome value (for rescaling to [0,1]).
        outcome_max: Maximum possible outcome value (for rescaling to [0,1]).
        n_mc: Number of Monte Carlo samples for probability estimation.
    """

    alpha: float = 1.0
    lam: float = 1.0
    intercept: bool = True
    outcome_min: float = 0.0
    outcome_max: float = 1.0
    n_mc: int = 1000


@dataclass(frozen=True)
class TsallisInf:
    """Tsallis-INF model configuration.

    FTRL with Tsallis-1/2 entropy regularization.  Achieves optimal regret
    in both stochastic and adversarial settings ("best of both worlds").

    Args:
        outcome_mode: ``"reward"`` (higher is better) or ``"loss"`` (lower is better).
        outcome_min: Minimum possible outcome value.
        outcome_max: Maximum possible outcome value.
    """

    outcome_mode: str = "reward"
    outcome_min: float = 0.0
    outcome_max: float = 1.0


ModelSpec = (
    ThompsonSampling
    | BWD
    | FixedProbability
    | DoubleThompsonSampling
    | LinearThompsonSampling
    | TsallisInf
)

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

# ── Treatment type constructors ──────────────────────────────────────


@dataclass(frozen=True)
class DiscreteTreatments:
    """A fixed set of K treatment arms."""

    labels: tuple[str, ...]


@dataclass(frozen=True)
class FactorialTreatments:
    """M treatment factors, each with discrete levels.

    The treatment space is the Cartesian product of all factor levels.
    """

    factors: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ContinuousTreatment:
    """A single real-valued treatment variable in a bounded range."""

    min: float
    max: float
    name: str = "treatment"


TreatmentSpec = DiscreteTreatments | FactorialTreatments | ContinuousTreatment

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
            normalization = NormalizationConfig(method=spec.normalize)
        cov_type = CovariateType.NUMERIC if isinstance(spec, Numeric) else CovariateType.INTEGER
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
        hashing = None
        if spec.encoding == Encoding.HASHING:
            hashing = HashingConfig(n_features_out=spec.n_features_out)
        return CovariateConfig(
            type=CovariateType.CATEGORICAL,
            validation=validation,
            encoding=spec.encoding,
            hashing=hashing,
            required=spec.required,
        )
    # Boolean
    return CovariateConfig(type=CovariateType.BOOLEAN, required=spec.required)


def _treatment_to_config(spec: TreatmentSpec) -> TreatmentConfig:
    """Convert a treatment type constructor to a TreatmentConfig."""
    if isinstance(spec, DiscreteTreatments):
        return TreatmentConfig(
            structure=TreatmentStructure.DISCRETE,
            labels=list(spec.labels),
        )
    if isinstance(spec, FactorialTreatments):
        return TreatmentConfig(
            structure=TreatmentStructure.FACTORIAL,
            factors={k: list(v) for k, v in spec.factors.items()},
        )
    # ContinuousTreatment
    return TreatmentConfig(
        structure=TreatmentStructure.CONTINUOUS,
        range=(spec.min, spec.max),
        name=spec.name,
    )


def _model_to_config(
    spec: ModelSpec,
    treatments: list[str],
    covariates: dict[str, CovariateSpec],
    seed: int | None,
) -> ModelConfig:
    """Convert a model type constructor to a ModelConfig."""
    if isinstance(spec, ThompsonSampling):
        return ModelConfig(
            type=ModelType.THOMPSON_SAMPLING,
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
            type=ModelType.BWD,
            hyperparameters={
                "treatment_labels": treatments,
                "D": len(numeric_names),
                "delta": spec.delta,
                "q": spec.q,
                "intercept": spec.intercept,
                "phi": spec.phi,
                "seed": seed,
                "initial_N": spec.initial_N,
            },
        )
    if isinstance(spec, FixedProbability):
        hp: dict[str, Any] = {"treatments": treatments}
        if spec.treatment_probs is not None:
            hp["treatment_probs"] = dict(spec.treatment_probs)
        return ModelConfig(type=ModelType.FIXED_PROBABILITY, hyperparameters=hp)
    if isinstance(spec, DoubleThompsonSampling):
        return ModelConfig(
            type=ModelType.DOUBLE_THOMPSON_SAMPLING,
            hyperparameters={
                "alpha": spec.alpha,
                "n_mc": spec.n_mc,
                "seed": seed,
            },
        )
    if isinstance(spec, TsallisInf):
        return ModelConfig(
            type=ModelType.TSALLIS_INF,
            hyperparameters={
                "treatment_labels": treatments,
                "outcome_mode": spec.outcome_mode,
                "outcome_min": spec.outcome_min,
                "outcome_max": spec.outcome_max,
                "seed": seed,
            },
        )
    # LinearThompsonSampling
    numeric_names = [name for name, s in covariates.items() if isinstance(s, (Numeric, Integer))]
    return ModelConfig(
        type=ModelType.LINEAR_THOMPSON_SAMPLING,
        hyperparameters={
            "treatment_labels": treatments,
            "D": len(numeric_names),
            "alpha": spec.alpha,
            "lam": spec.lam,
            "intercept": spec.intercept,
            "outcome_min": spec.outcome_min,
            "outcome_max": spec.outcome_max,
            "n_mc": spec.n_mc,
            "seed": seed,
        },
    )


def _outcome_to_config(spec: OutcomeSpec) -> OutcomeConfig:
    """Convert an outcome type constructor to an OutcomeConfig."""
    if isinstance(spec, BinaryOutcome):
        return OutcomeConfig(type=OutcomeType.BINARY)
    return OutcomeConfig(type=OutcomeType.CONTINUOUS, min=spec.min, max=spec.max)


def _discrete_labels(spec: TreatmentSpec) -> list[str]:
    """Extract flat treatment labels for models (discrete only for now)."""
    if isinstance(spec, DiscreteTreatments):
        return list(spec.labels)
    msg = f"Model requires discrete treatment labels, got {type(spec).__name__}"
    raise TypeError(msg)


def _build_config(
    name: str,
    treatments: TreatmentSpec,
    covariates: dict[str, CovariateSpec],
    model: ModelSpec,
    outcome: OutcomeSpec,
    seed: int | None,
) -> ExperimentConfig:
    """Build an ExperimentConfig from type constructors."""
    covariate_configs = {k: _covariate_to_config(v) for k, v in covariates.items()}
    labels = _discrete_labels(treatments)
    model_config = _model_to_config(model, labels, covariates, seed)
    outcome_config = _outcome_to_config(outcome)
    treatment_config = _treatment_to_config(treatments)

    return ExperimentConfig(
        experiment=ExperimentMetadata(name=name),
        covariates=covariate_configs,
        treatments=treatment_config,
        outcome=outcome_config,
        model=model_config,
    )


def _seed_initial_model(
    config: ExperimentConfig,
    storage: StorageBackend,
) -> None:
    """Create and save an initial model so AssignmentService can load it."""
    import numpy as np

    model_cls = get_model_class(config.model.type)
    model = model_cls(**config.model.hyperparameters)

    if not model.is_trained():
        empty_covariates = np.empty((0, 0), dtype=np.float64)
        model.train(covariates=empty_covariates, treatments=[], responses=[])

    storage.save_model(_SEED_VERSION, serialize_model(model))
    logger.info("Seeded initial model %s", _SEED_VERSION)


# ── Experiment class ──────────────────────────────────────────────────


class Experiment:
    """High-level interface for running an adaptive experiment.

    Wraps the designate service layer into a simple, synchronous API that
    mirrors the runner's FastAPI endpoints.  Sensible defaults let you get
    started with minimal configuration.

    Args:
        treatments: Treatment specification (discrete, factorial, or continuous).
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
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            covariates={"age": Numeric(), "income": Numeric()},
        )
        result = exp.assign("user-001", {"age": 32, "income": 50_000})
        print(result.label)
        exp.submit_outcome("user-001", 1)
        exp.train()
    """

    def __init__(
        self,
        treatments: TreatmentSpec,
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

        self._treatments = treatments
        self._config = _build_config(name, treatments, covariates, model, outcome, seed)
        self._db = db if db is not None else SQLiteBackend(":memory:")
        self._storage = storage if storage is not None else MemoryStorage()

        _seed_initial_model(self._config, self._storage)

        self._assignment_svc = AssignmentService(self._config, self._db, self._storage)
        self._update_svc = ModelUpdateService(self._config, self._db, self._storage)
        self._assignment_svc.load_model()

        from designate.preprocessing import build_encoders

        self._encoders = build_encoders(self._config)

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
        self._assignment_svc.save_normalizer()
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
        if row is None:
            msg = f"Participant {participant_id!r} not found"
            raise KeyError(msg)
        return DiscreteAssignment(label=row["treatment"])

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
        from designate.preprocessing import preprocess_covariates

        processed = preprocess_covariates(covariates, self._config, encoders=self._encoders)
        return self._assignment_svc.predict(processed)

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
        treatments = self._config.treatments
        labels = treatments.labels or []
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
