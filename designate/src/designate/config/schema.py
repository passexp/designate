"""Pydantic models for experiment configuration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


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


class NormalizationConfig(BaseModel):
    """Normalization method configuration for a covariate."""

    method: Literal["standard", "minmax", "winsorize", "quantile"]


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
