"""Tests for experiment configuration schema and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from designate.config.loader import load_config
from designate.config.schema import (
    CategoricalValidation,
    CovariateConfig,
    CovariateType,
    Encoding,
    ExperimentConfig,
    MinMaxStep,
    MonitoringConfig,
    MonitoringUpdateMode,
    Normalization,
    NormalizationConfig,
    NumericValidation,
    OutcomeConfig,
    OutcomeType,
    QuantileStep,
    StandardStep,
    TreatmentConfig,
    WinsorizeStep,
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
    assert tc.labels is not None and len(tc.labels) == 3


# ── Covariate type validation ──


def test_numeric_covariate():
    cov = CovariateConfig(type=CovariateType.NUMERIC, validation=NumericValidation(min=0, max=100))
    assert cov.type == "numeric"


def test_categorical_covariate_with_encoding():
    cov = CovariateConfig(
        type=CovariateType.CATEGORICAL,
        validation=CategoricalValidation(allowed_values=["a", "b"]),
        encoding=Encoding.ONEHOT,
    )
    assert cov.encoding == "onehot"


def test_boolean_covariate():
    cov = CovariateConfig(type=CovariateType.BOOLEAN)
    assert cov.type == "boolean"


def test_integer_covariate_with_normalization():
    cov = CovariateConfig(
        type=CovariateType.INTEGER,
        normalization=NormalizationConfig(method=Normalization.STANDARD),
    )
    assert cov.normalization is not None


# ── Normalization config: parameterized steps and pipelines ──


def test_normalization_string_method():
    nc = NormalizationConfig(method=Normalization.WINSORIZE)
    assert nc.method == "winsorize"


def test_normalization_parameterized_step():
    nc = NormalizationConfig(method=WinsorizeStep(name="winsorize", clip_q=(0.05, 0.95)))
    assert isinstance(nc.method, WinsorizeStep)
    assert nc.method.clip_q == (0.05, 0.95)


def test_normalization_parameterized_step_from_dict():
    """Pydantic coerces dicts into the correct step model."""
    nc = NormalizationConfig.model_validate(
        {"method": {"name": "winsorize", "clip_q": [0.05, 0.95]}}
    )
    assert isinstance(nc.method, WinsorizeStep)
    assert nc.method.clip_q == (0.05, 0.95)


def test_normalization_standard_step_params():
    nc = NormalizationConfig(method=StandardStep(name="standard", ddof=0, with_mean=False))
    assert isinstance(nc.method, StandardStep)
    assert nc.method.ddof == 0
    assert nc.method.with_mean is False
    assert nc.method.with_std is True  # default


def test_normalization_quantile_step_params():
    from onorm.quantile import TargetDistribution

    nc = NormalizationConfig(
        method=QuantileStep(name="quantile", target_distribution=TargetDistribution.NORMAL)
    )
    assert isinstance(nc.method, QuantileStep)
    assert nc.method.target_distribution == "normal"


def test_normalization_minmax_step():
    nc = NormalizationConfig(method=MinMaxStep(name="minmax"))
    assert isinstance(nc.method, MinMaxStep)


def test_normalization_pipeline_chain():
    nc = NormalizationConfig(
        method=[WinsorizeStep(name="winsorize", clip_q=(0.05, 0.95)), Normalization.STANDARD]
    )
    assert isinstance(nc.method, list)
    assert len(nc.method) == 2


def test_normalization_pipeline_chain_from_dict():
    """Pydantic coerces list-of-dicts into a list of step models."""
    nc = NormalizationConfig.model_validate(
        {"method": [{"name": "winsorize", "clip_q": [0.05, 0.95]}, "standard"]}
    )
    assert isinstance(nc.method, list)
    assert len(nc.method) == 2
    assert isinstance(nc.method[0], WinsorizeStep)
    assert nc.method[1] == "standard"


def test_normalization_pipeline_empty_list_raises():
    with pytest.raises(ValidationError, match="Pipeline must have at least 2 steps"):
        NormalizationConfig(method=[])


def test_normalization_pipeline_single_element_raises():
    with pytest.raises(ValidationError, match="Pipeline must have at least 2 steps"):
        NormalizationConfig(method=[Normalization.STANDARD])


def test_normalization_invalid_method_raises():
    with pytest.raises(ValidationError):
        NormalizationConfig(method="bogus")  # type: ignore[arg-type]


def test_normalization_invalid_step_param_raises():
    with pytest.raises(ValidationError):
        NormalizationConfig.model_validate({"method": {"name": "standard", "clip_q": [0.05, 0.95]}})


def test_normalization_round_trip():
    nc = NormalizationConfig(
        method=[
            WinsorizeStep(name="winsorize", clip_q=(0.01, 0.99)),
            StandardStep(name="standard", ddof=0),
        ]
    )
    dumped = nc.model_dump()
    restored = NormalizationConfig.model_validate(dumped)
    assert isinstance(restored.method, list)
    assert len(restored.method) == 2


# ── Cross-field validation ──


def test_encoding_on_non_categorical_raises():
    with pytest.raises(ValidationError, match="Encoding only applies"):
        CovariateConfig(type=CovariateType.NUMERIC, encoding=Encoding.ONEHOT)


def test_normalization_on_categorical_raises():
    with pytest.raises(ValidationError, match="Normalization only applies"):
        CovariateConfig(
            type=CovariateType.CATEGORICAL,
            normalization=NormalizationConfig(method=Normalization.STANDARD),
        )


def test_numeric_validation_on_categorical_raises():
    with pytest.raises(ValidationError, match="Numeric validation not allowed"):
        CovariateConfig(
            type=CovariateType.CATEGORICAL, validation=NumericValidation(min=0, max=100)
        )


def test_categorical_validation_on_numeric_raises():
    with pytest.raises(ValidationError, match="Categorical validation not allowed"):
        CovariateConfig(
            type=CovariateType.NUMERIC, validation=CategoricalValidation(allowed_values=["a"])
        )


# ── Numeric range validation ──


def test_numeric_min_gt_max_raises():
    with pytest.raises(ValidationError, match="min.*must be <= max"):
        NumericValidation(min=100, max=0)


def test_numeric_min_equals_max():
    v = NumericValidation(min=5, max=5)
    assert v.min == v.max


# ── Outcome config ──


def test_outcome_binary():
    oc = OutcomeConfig(type=OutcomeType.BINARY)
    assert oc.type == "binary"
    assert oc.min is None
    assert oc.max is None


def test_outcome_continuous_with_bounds():
    oc = OutcomeConfig(type=OutcomeType.CONTINUOUS, min=0.0, max=100.0)
    assert oc.min == 0.0
    assert oc.max == 100.0


def test_outcome_continuous_no_bounds():
    oc = OutcomeConfig(type=OutcomeType.CONTINUOUS)
    assert oc.min is None


def test_outcome_ordinal():
    oc = OutcomeConfig(type=OutcomeType.ORDINAL, min=1, max=5)
    assert oc.type == "ordinal"


def test_outcome_binary_with_bounds_raises():
    with pytest.raises(ValidationError, match="Binary outcomes have implicit bounds"):
        OutcomeConfig(type=OutcomeType.BINARY, min=0, max=1)


def test_outcome_min_ge_max_raises():
    with pytest.raises(ValidationError, match="min.*must be < max"):
        OutcomeConfig(type=OutcomeType.CONTINUOUS, min=10, max=5)


def test_outcome_min_eq_max_raises():
    with pytest.raises(ValidationError, match="min.*must be < max"):
        OutcomeConfig(type=OutcomeType.CONTINUOUS, min=5, max=5)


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
    with pytest.raises(ValidationError, match="Input should be"):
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


# ── Monitoring config ──


def test_monitoring_defaults():
    mc = MonitoringConfig()
    assert mc.batch_size == 50
    assert mc.retrain_threshold == 500
    assert mc.update_mode == MonitoringUpdateMode.POLLING
    assert mc.final_update_at is None


def test_monitoring_custom_values():
    mc = MonitoringConfig(
        batch_size=10,
        retrain_threshold=100,
        update_mode=MonitoringUpdateMode.RESPONSE_BARRIER,
        final_update_at=95,
    )
    assert mc.batch_size == 10
    assert mc.retrain_threshold == 100
    assert mc.update_mode == MonitoringUpdateMode.RESPONSE_BARRIER
    assert mc.final_update_at == 95


def test_monitoring_retrain_must_exceed_batch():
    with pytest.raises(ValidationError, match="retrain_threshold.*must be > batch_size"):
        MonitoringConfig(batch_size=100, retrain_threshold=100)


def test_monitoring_retrain_less_than_batch_raises():
    with pytest.raises(ValidationError, match="retrain_threshold.*must be > batch_size"):
        MonitoringConfig(batch_size=100, retrain_threshold=50)


def test_monitoring_batch_size_must_be_positive():
    with pytest.raises(ValidationError):
        MonitoringConfig(batch_size=0)


def test_monitoring_optional_in_experiment_config():
    data = _minimal_config()
    config = ExperimentConfig.model_validate(data)
    assert config.monitoring is None


def test_monitoring_in_experiment_config():
    data = _minimal_config(
        monitoring={
            "batch_size": 25,
            "retrain_threshold": 200,
            "update_mode": "response_barrier",
        }
    )
    config = ExperimentConfig.model_validate(data)
    assert config.monitoring is not None
    assert config.monitoring.batch_size == 25
    assert config.monitoring.retrain_threshold == 200
    assert config.monitoring.update_mode == MonitoringUpdateMode.RESPONSE_BARRIER


def test_monitoring_round_trip():
    data = _minimal_config(
        monitoring={
            "batch_size": 10,
            "retrain_threshold": 100,
            "update_mode": "response_barrier",
        }
    )
    config = ExperimentConfig.model_validate(data)
    dumped = config.model_dump()
    config2 = ExperimentConfig.model_validate(dumped)
    assert config2.monitoring is not None
    assert config2.monitoring.batch_size == 10
    assert config2.monitoring.update_mode == MonitoringUpdateMode.RESPONSE_BARRIER
