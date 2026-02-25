"""Pydantic models for experiment configuration."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_MethodLiteral = Literal["standard", "minmax", "winsorize", "quantile"]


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
    output_distribution: Literal["uniform", "normal"] = "uniform"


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

    method: _MethodLiteral | NormalizerStep | list[_MethodLiteral | NormalizerStep]

    @model_validator(mode="after")
    def check_pipeline_length(self) -> NormalizationConfig:
        if isinstance(self.method, list) and len(self.method) < 2:
            msg = "Pipeline must have at least 2 steps; use a single method instead"
            raise ValueError(msg)
        return self


class CovariateConfig(BaseModel):
    """Configuration for a single covariate."""

    type: Literal["numeric", "categorical", "boolean", "integer"]
    required: bool = False
    description: str = ""
    validation: NumericValidation | CategoricalValidation | None = None
    normalization: NormalizationConfig | None = None
    encoding: Literal["onehot", "ordinal"] | None = None

    @model_validator(mode="after")
    def check_validation_type(self) -> CovariateConfig:
        if self.validation is not None:
            if self.type in ("numeric", "integer") and isinstance(
                self.validation, CategoricalValidation
            ):
                msg = f"Categorical validation not allowed for {self.type} covariate"
                raise ValueError(msg)
            if self.type == "categorical" and isinstance(self.validation, NumericValidation):
                msg = "Numeric validation not allowed for categorical covariate"
                raise ValueError(msg)
        if self.encoding is not None and self.type != "categorical":
            msg = f"Encoding only applies to categorical covariates, got type={self.type}"
            raise ValueError(msg)
        if self.normalization is not None and self.type not in ("numeric", "integer"):
            msg = f"Normalization only applies to numeric/integer covariates, got type={self.type}"
            raise ValueError(msg)
        return self


class OutcomeConfig(BaseModel):
    """Configuration for the experiment outcome variable."""

    type: Literal["binary", "continuous", "ordinal"]
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> OutcomeConfig:
        if self.type == "binary" and (self.min is not None or self.max is not None):
            msg = "Binary outcomes have implicit bounds [0, 1]; do not specify min/max"
            raise ValueError(msg)
        if self.min is not None and self.max is not None and self.min >= self.max:
            msg = f"min ({self.min}) must be < max ({self.max})"
            raise ValueError(msg)
        return self


class ModelConfig(BaseModel):
    """Configuration for the treatment assignment model."""

    type: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_model_type(self) -> ModelConfig:
        from designate.models import _MODEL_REGISTRY

        if self.type not in _MODEL_REGISTRY:
            available = ", ".join(sorted(_MODEL_REGISTRY))
            msg = f"Unknown model type {self.type!r}. Available: {available}"
            raise ValueError(msg)
        return self


class BalancerConfig(BaseModel):
    """Configuration for the covariate-adaptive balancer."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class TreatmentConfig(BaseModel):
    """Treatment arm configuration."""

    labels: list[str] = Field(min_length=2)


class ExperimentMetadata(BaseModel):
    """Experiment metadata."""

    name: str
    description: str = ""


class ExperimentConfig(BaseModel):
    """Root experiment configuration."""

    experiment: ExperimentMetadata
    covariates: dict[str, CovariateConfig]
    treatments: TreatmentConfig
    outcome: OutcomeConfig | None = None
    model: ModelConfig
    balancer: BalancerConfig | None = None
