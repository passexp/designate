"""Tests for experiment configuration schema and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from designate.config.loader import load_config
from designate.config.schema import (
    CategoricalValidation,
    CovariateConfig,
    ExperimentConfig,
    NormalizationConfig,
    NumericValidation,
    OutcomeConfig,
    TreatmentConfig,
)
from pydantic import ValidationError

# ── Fixtures ──


def _minimal_config(**overrides) -> dict:
    base = {
        "experiment": {"name": "test-exp"},
        "covariates": {"x": {"type": "numeric"}},
        "treatments": {"labels": ["A", "B"]},
        "model": {"type": "fixed_probability"},
    }
    base.update(overrides)
    return base


# ── Round-trip ──


def test_valid_config_round_trip():
    data = _minimal_config()
    config = ExperimentConfig.model_validate(data)
    dumped = config.model_dump()
    config2 = ExperimentConfig.model_validate(dumped)
    assert config2.experiment.name == "test-exp"


# ── Required fields ──


def test_missing_experiment_raises():
    data = _minimal_config()
    del data["experiment"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


def test_missing_treatments_raises():
    data = _minimal_config()
    del data["treatments"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


def test_missing_model_raises():
    data = _minimal_config()
    del data["model"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


# ── Treatment labels ──


def test_treatment_labels_min_two():
    with pytest.raises(ValidationError):
        TreatmentConfig(labels=["only_one"])


def test_treatment_labels_valid():
    tc = TreatmentConfig(labels=["A", "B", "C"])
    assert len(tc.labels) == 3


# ── Covariate type validation ──


def test_numeric_covariate():
    cov = CovariateConfig(type="numeric", validation=NumericValidation(min=0, max=100))
    assert cov.type == "numeric"


def test_categorical_covariate_with_encoding():
    cov = CovariateConfig(
        type="categorical",
        validation=CategoricalValidation(allowed_values=["a", "b"]),
        encoding="onehot",
    )
    assert cov.encoding == "onehot"


def test_boolean_covariate():
    cov = CovariateConfig(type="boolean")
    assert cov.type == "boolean"


def test_integer_covariate_with_normalization():
    cov = CovariateConfig(
        type="integer",
        normalization=NormalizationConfig(method="standard"),
    )
    assert cov.normalization is not None


# ── Cross-field validation ──


def test_encoding_on_non_categorical_raises():
    with pytest.raises(ValidationError, match="Encoding only applies"):
        CovariateConfig(type="numeric", encoding="onehot")


def test_normalization_on_categorical_raises():
    with pytest.raises(ValidationError, match="Normalization only applies"):
        CovariateConfig(type="categorical", normalization=NormalizationConfig(method="standard"))


def test_numeric_validation_on_categorical_raises():
    with pytest.raises(ValidationError, match="Numeric validation not allowed"):
        CovariateConfig(type="categorical", validation=NumericValidation(min=0, max=100))


def test_categorical_validation_on_numeric_raises():
    with pytest.raises(ValidationError, match="Categorical validation not allowed"):
        CovariateConfig(type="numeric", validation=CategoricalValidation(allowed_values=["a"]))


# ── Numeric range validation ──


def test_numeric_min_gt_max_raises():
    with pytest.raises(ValidationError, match="min.*must be <= max"):
        NumericValidation(min=100, max=0)


def test_numeric_min_equals_max():
    v = NumericValidation(min=5, max=5)
    assert v.min == v.max


# ── Outcome config ──


def test_outcome_binary():
    oc = OutcomeConfig(type="binary")
    assert oc.type == "binary"
    assert oc.min is None
    assert oc.max is None


def test_outcome_continuous_with_bounds():
    oc = OutcomeConfig(type="continuous", min=0.0, max=100.0)
    assert oc.min == 0.0
    assert oc.max == 100.0


def test_outcome_continuous_no_bounds():
    oc = OutcomeConfig(type="continuous")
    assert oc.min is None


def test_outcome_ordinal():
    oc = OutcomeConfig(type="ordinal", min=1, max=5)
    assert oc.type == "ordinal"


def test_outcome_binary_with_bounds_raises():
    with pytest.raises(ValidationError, match="Binary outcomes have implicit bounds"):
        OutcomeConfig(type="binary", min=0, max=1)


def test_outcome_min_ge_max_raises():
    with pytest.raises(ValidationError, match="min.*must be < max"):
        OutcomeConfig(type="continuous", min=10, max=5)


def test_outcome_min_eq_max_raises():
    with pytest.raises(ValidationError, match="min.*must be < max"):
        OutcomeConfig(type="continuous", min=5, max=5)


def test_config_with_outcome():
    data = _minimal_config(outcome={"type": "binary"})
    config = ExperimentConfig.model_validate(data)
    assert config.outcome is not None
    assert config.outcome.type == "binary"


def test_config_outcome_optional():
    data = _minimal_config()
    config = ExperimentConfig.model_validate(data)
    assert config.outcome is None


# ── Model config ──


def test_model_config_with_hyperparameters():
    data = _minimal_config(
        model={"type": "double_thompson_sampling", "hyperparameters": {"alpha": 0.5}}
    )
    config = ExperimentConfig.model_validate(data)
    assert config.model.hyperparameters["alpha"] == 0.5


def test_model_config_unknown_type_raises():
    data = _minimal_config(model={"type": "nonexistent"})
    with pytest.raises(ValidationError, match="Unknown model type"):
        ExperimentConfig.model_validate(data)


def test_model_config_defaults_empty_hyperparameters():
    data = _minimal_config()
    config = ExperimentConfig.model_validate(data)
    assert config.model.hyperparameters == {}


# ── Balancer config ──


def test_balancer_optional():
    data = _minimal_config()
    config = ExperimentConfig.model_validate(data)
    assert config.balancer is None


def test_balancer_with_params():
    data = _minimal_config(balancer={"type": "bwd", "params": {"threshold": 0.5}})
    config = ExperimentConfig.model_validate(data)
    assert config.balancer is not None
    assert config.balancer.params["threshold"] == 0.5


# ── File loading ──


def test_load_json(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_minimal_config()))
    config = load_config(path)
    assert config.experiment.name == "test-exp"


def test_load_yaml(tmp_path: Path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(_minimal_config()))
    config = load_config(path)
    assert config.experiment.name == "test-exp"


def test_load_yml_extension(tmp_path: Path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "config.yml"
    path.write_text(yaml.dump(_minimal_config()))
    config = load_config(path)
    assert config.experiment.name == "test-exp"


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/does/not/exist.json")


def test_load_unsupported_extension(tmp_path: Path):
    path = tmp_path / "config.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported config file extension"):
        load_config(path)


def test_load_invalid_json(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text("{invalid json")
    with pytest.raises(json.JSONDecodeError):
        load_config(path)


def test_load_invalid_config_json(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"experiment": {"name": "x"}}))
    with pytest.raises(ValidationError):
        load_config(path)
