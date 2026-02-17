"""Shared fixtures for workspace-level integration tests."""

from __future__ import annotations

import pickle
from collections.abc import Generator

import pytest
from designate.config.schema import (
    CategoricalValidation,
    CovariateConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NormalizationConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models.fixed import FixedProbabilityModel
from designate.storage.memory import MemoryStorage


@pytest.fixture()
def simple_config() -> ExperimentConfig:
    """Minimal config with a single numeric covariate."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="integration-test"),
        covariates={"age": CovariateConfig(type="numeric")},
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(type="fixed_probability", hyperparameters={"treatments": ["A", "B"]}),
    )


@pytest.fixture()
def rich_config() -> ExperimentConfig:
    """Config exercising normalization, categoricals, and booleans."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="rich-integration-test"),
        covariates={
            "age": CovariateConfig(
                type="numeric",
                normalization=NormalizationConfig(method="standard"),
            ),
            "income": CovariateConfig(
                type="numeric",
                normalization=NormalizationConfig(method="standard"),
            ),
            "gender": CovariateConfig(
                type="categorical",
                encoding="onehot",
                validation=CategoricalValidation(allowed_values=["M", "F"]),
            ),
            "active": CovariateConfig(type="boolean"),
        },
        treatments=TreatmentConfig(labels=["control", "treatment"]),
        model=ModelConfig(
            type="fixed_probability",
            hyperparameters={"treatments": ["control", "treatment"]},
        ),
    )


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def seed_model(storage: MemoryStorage, treatments: list[str] | None = None) -> str:
    """Save a FixedProbabilityModel to storage and return the version."""
    if treatments is None:
        treatments = ["A", "B"]
    model = FixedProbabilityModel(treatments=treatments)
    version = "v20260101T000000"
    storage.save_model(version, pickle.dumps(model))
    return version
