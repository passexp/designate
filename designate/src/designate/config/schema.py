"""Pydantic models for experiment configuration."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from onorm.quantile import TargetDistribution
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ── Enums ─────────────────────────────────────────────────────────────


class CovariateType(StrEnum):
    """Type of a covariate variable."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    INTEGER = "integer"


class OutcomeType(StrEnum):
    """Type of the experiment outcome variable."""

    BINARY = "binary"
    CONTINUOUS = "continuous"
    ORDINAL = "ordinal"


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
    HASHING = "hashing"


class TreatmentStructure(StrEnum):
    """Structure of the treatment space."""

    DISCRETE = "discrete"
    FACTORIAL = "factorial"
    CONTINUOUS = "continuous"


class NumericValidation(BaseModel):
    """Validation rules for numeric covariates."""

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def check_min_le_max(self) -> NumericValidation:
        if self.min is not None and self.max is not None and self.min > self.max:
            msg = f"min ({self.min}) must be <= max ({self.max})"
            raise ValueError(msg)
        return self


class CategoricalValidation(BaseModel):
    """Validation rules for categorical covariates."""

    allowed_values: list[str] = Field(min_length=1)


# ── Normalizer step models (discriminated union on ``name``) ──


class StandardStep(BaseModel):
    """StandardScaler configuration."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["standard"]
    with_mean: bool = True
    with_std: bool = True
    ddof: int = 1


class MinMaxStep(BaseModel):
    """MinMaxScaler configuration."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["minmax"]


class WinsorizeStep(BaseModel):
    """Winsorizer configuration."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["winsorize"]
    clip_q: tuple[float, float] = (0.0, 1.0)
    max_centroids: int = 1000


class QuantileStep(BaseModel):
    """QuantileTransformer configuration."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["quantile"]
    max_centroids: int = 1000
    target_distribution: TargetDistribution = TargetDistribution.UNIFORM


NormalizerStep = Annotated[
    StandardStep | MinMaxStep | WinsorizeStep | QuantileStep,
    Field(discriminator="name"),
]


class NormalizationConfig(BaseModel):
    """Normalization method configuration for a covariate.

    The ``method`` field accepts three forms:

    - A string shorthand (no params): ``"standard"``
    - A single step with params: ``{"name": "winsorize", "clip_q": [0.05, 0.95]}``
    - A pipeline chain (list of the above, order preserved):
      ``[{"name": "winsorize", "clip_q": [0.05, 0.95]}, "standard"]``
    """

    method: Normalization | NormalizerStep | list[Normalization | NormalizerStep]

    @model_validator(mode="after")
    def check_pipeline_length(self) -> NormalizationConfig:
        if isinstance(self.method, list) and len(self.method) < 2:
            msg = "Pipeline must have at least 2 steps; use a single method instead"
            raise ValueError(msg)
        return self


class HashingConfig(BaseModel):
    """Configuration for feature hashing encoding.

    Controls the output dimensionality of the hashing encoder.
    """

    model_config = ConfigDict(extra="forbid")

    n_features_out: int = Field(default=32, ge=1)


class CovariateConfig(BaseModel):
    """Configuration for a single covariate."""

    type: CovariateType
    required: bool = False
    description: str = ""
    validation: NumericValidation | CategoricalValidation | None = None
    normalization: NormalizationConfig | None = None
    encoding: Encoding | None = None
    hashing: HashingConfig | None = None

    @model_validator(mode="after")
    def check_validation_type(self) -> CovariateConfig:
        if self.validation is not None:
            if self.type in (CovariateType.NUMERIC, CovariateType.INTEGER) and isinstance(
                self.validation, CategoricalValidation
            ):
                msg = f"Categorical validation not allowed for {self.type} covariate"
                raise ValueError(msg)
            if self.type == CovariateType.CATEGORICAL and isinstance(
                self.validation, NumericValidation
            ):
                msg = "Numeric validation not allowed for categorical covariate"
                raise ValueError(msg)
        if self.encoding is not None and self.type != CovariateType.CATEGORICAL:
            msg = f"Encoding only applies to categorical covariates, got type={self.type}"
            raise ValueError(msg)
        if self.normalization is not None and self.type not in (
            CovariateType.NUMERIC,
            CovariateType.INTEGER,
        ):
            msg = f"Normalization only applies to numeric/integer covariates, got type={self.type}"
            raise ValueError(msg)
        if self.hashing is not None and self.encoding != Encoding.HASHING:
            msg = "hashing config is only valid with encoding='hashing'"
            raise ValueError(msg)
        return self


class OutcomeConfig(BaseModel):
    """Configuration for the experiment outcome variable."""

    type: OutcomeType
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> OutcomeConfig:
        if self.type == OutcomeType.BINARY and (self.min is not None or self.max is not None):
            msg = "Binary outcomes have implicit bounds [0, 1]; do not specify min/max"
            raise ValueError(msg)
        if self.min is not None and self.max is not None and self.min >= self.max:
            msg = f"min ({self.min}) must be < max ({self.max})"
            raise ValueError(msg)
        return self


class ModelConfig(BaseModel):
    """Configuration for the treatment assignment model.

    ``type`` names a registered model (see :func:`designate.models.register_model`);
    ``hyperparameters`` are validated against that model's ``Params``.
    Treatment labels and the feature dimension are derived from the rest of
    the config and must not be repeated here.
    """

    type: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None

    @model_validator(mode="after")
    def check_hyperparameters(self) -> ModelConfig:
        from designate.models import get_model_class

        try:
            cls = get_model_class(self.type)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        derived = {"treatment_labels", "treatments", "D", "seed"} & set(self.hyperparameters)
        if derived:
            msg = (
                f"hyperparameters {sorted(derived)} are derived from the experiment config "
                "(treatments, covariates, model.seed); remove them"
            )
            raise ValueError(msg)
        cls.Params.model_validate(self.hyperparameters)
        return self


class BalancerConfig(BaseModel):
    """Configuration for the covariate-adaptive balancer."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class TreatmentConfig(BaseModel):
    """Treatment configuration supporting discrete, factorial, and continuous structures."""

    structure: TreatmentStructure = TreatmentStructure.DISCRETE
    labels: list[str] | None = None
    factors: dict[str, list[str]] | None = None
    range: tuple[float, float] | None = None
    name: str = "treatment"

    @model_validator(mode="after")
    def check_treatment_fields(self) -> TreatmentConfig:
        match self.structure:
            case TreatmentStructure.DISCRETE:
                if not self.labels or len(self.labels) < 2:
                    msg = "Discrete treatments require labels (at least 2)"
                    raise ValueError(msg)
            case TreatmentStructure.FACTORIAL:
                if not self.factors or len(self.factors) < 1:
                    msg = "Factorial treatments require at least one factor"
                    raise ValueError(msg)
                for fname, levels in self.factors.items():
                    if len(levels) < 2:
                        msg = f"Factor {fname!r} needs at least 2 levels"
                        raise ValueError(msg)
            case TreatmentStructure.CONTINUOUS:
                if self.range is None:
                    msg = "Continuous treatments require a (min, max) range"
                    raise ValueError(msg)
                if self.range[0] >= self.range[1]:
                    msg = f"range min ({self.range[0]}) must be < max ({self.range[1]})"
                    raise ValueError(msg)
        return self


class ExperimentMetadata(BaseModel):
    """Experiment metadata."""

    name: str
    description: str = ""


class MonitoringConfig(BaseModel):
    """Training trigger thresholds for the monitor service.

    When present in the experiment config, these values are used as defaults
    by ``MonitorService``.  Environment variables (``BATCH_SIZE``,
    ``RETRAIN_THRESHOLD``) in the runner override these when explicitly set.
    """

    batch_size: int = Field(default=50, ge=1)
    retrain_threshold: int = Field(default=500, ge=1)

    @model_validator(mode="after")
    def check_retrain_gt_batch(self) -> MonitoringConfig:
        if self.retrain_threshold <= self.batch_size:
            msg = (
                f"retrain_threshold ({self.retrain_threshold}) "
                f"must be > batch_size ({self.batch_size})"
            )
            raise ValueError(msg)
        return self


class ExperimentConfig(BaseModel):
    """Root experiment configuration."""

    experiment: ExperimentMetadata
    covariates: dict[str, CovariateConfig]
    treatments: TreatmentConfig
    outcome: OutcomeConfig | None = None
    model: ModelConfig
    balancer: BalancerConfig | None = None
    monitoring: MonitoringConfig | None = None

    @property
    def treatment_labels(self) -> list[str]:
        """Arm labels for models; only discrete treatment structures are supported."""
        if self.treatments.structure != TreatmentStructure.DISCRETE or not self.treatments.labels:
            msg = f"Models require discrete treatments, got {self.treatments.structure!s}"
            raise ValueError(msg)
        return list(self.treatments.labels)
