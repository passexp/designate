"""Tests for experiment configuration schema and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from designate.config.loader import load_config
from designate.config.schema import (
    BooleanCovariate,
    CategoricalCovariate,
    ContinuousTreatment,
    DiscreteTreatments,
    ExperimentConfig,
    FactorialTreatments,
    IntegerCovariate,
    MonitoringConfig,
    NumericCovariate,
    OutcomeConfig,
    OutcomeType,
    Step,
    VectorCovariate,
    stable_id,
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


# ── Treatments ──


def test_treatment_labels_min_two():
    with pytest.raises(ValidationError):
        DiscreteTreatments(labels=["only_one"])


def test_treatment_labels_unique():
    with pytest.raises(ValidationError, match="unique"):
        DiscreteTreatments(labels=["A", "A"])


def test_structure_defaults_to_discrete():
    config = ExperimentConfig.model_validate(_minimal_config())
    assert isinstance(config.treatments, DiscreteTreatments)
    assert config.treatment_labels == ["A", "B"]


@pytest.mark.parametrize(
    "treatments",
    [
        {"structure": "factorial", "factors": {"color": ["red", "blue"]}},
        {"structure": "continuous", "min": 0.0, "max": 1.0},
    ],
)
def test_reserved_structures_rejected_at_load(treatments):
    with pytest.raises(ValidationError, match="reserved"):
        ExperimentConfig.model_validate(_minimal_config(treatments=treatments))


def test_reserved_structures_still_validate_their_fields():
    with pytest.raises(ValidationError, match="at least 2 levels"):
        FactorialTreatments(factors={"color": ["red"]})
    with pytest.raises(ValidationError, match="must be <"):
        ContinuousTreatment(min=1.0, max=0.0)


# ── Covariates ──


def _config_with(covariates: dict, **overrides) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_minimal_config(covariates=covariates, **overrides))


@pytest.mark.parametrize(
    ("spec", "cls"),
    [
        ({"type": "numeric", "min": 0, "max": 1}, NumericCovariate),
        ({"type": "integer"}, IntegerCovariate),
        ({"type": "boolean"}, BooleanCovariate),
        ({"type": "categorical", "values": ["a", "b"]}, CategoricalCovariate),
        ({"type": "vector", "dim": 3}, VectorCovariate),
    ],
)
def test_covariate_kinds(spec, cls):
    assert isinstance(_config_with({"c": spec}).covariates["c"], cls)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"type": "numeric", "min": 2, "max": 1}, "must be <= max"),
        ({"type": "numeric", "normalization": {"method": "standard"}}, "Extra inputs"),
        ({"type": "categorical", "values": []}, "at least 1"),
        ({"type": "categorical", "values": ["a", "a"]}, "unique"),
        ({"type": "categorical", "values": ["a"], "default": "b"}, "not one of"),
        ({"type": "vector"}, "dim"),
        ({"type": "vector", "dim": 2, "default": [1.0]}, "expected dim=2"),
        ({"type": "numeric", "dim": 2}, "Extra inputs"),
        ({"type": "text"}, "type"),
    ],
)
def test_invalid_covariates(spec, match):
    with pytest.raises(ValidationError, match=match):
        _config_with({"c": spec})


@pytest.mark.parametrize(
    ("cov", "raw", "expected"),
    [
        (NumericCovariate(min=0), 2.5, [2.5]),
        (IntegerCovariate(), 3, [3.0]),
        (BooleanCovariate(), True, [1.0]),
        (CategoricalCovariate(values=["a", "b", "c"]), "c", [2.0]),
        (VectorCovariate(dim=2), [1, 2], [1.0, 2.0]),
        (NumericCovariate(default=7.0), None, [7.0]),
    ],
)
def test_encode(cov, raw, expected):
    assert cov.encode("c", raw).tolist() == expected


@pytest.mark.parametrize(
    ("cov", "raw", "match"),
    [
        (NumericCovariate(), None, "Missing required covariate"),
        (NumericCovariate(min=0), -1, "below minimum"),
        (NumericCovariate(), "abc", "Cannot convert"),
        (NumericCovariate(), float("nan"), "not finite"),
        (IntegerCovariate(), 2.5, "not an integer"),
        (BooleanCovariate(), "yes", "not a boolean"),
        (CategoricalCovariate(values=["a"]), "z", "Invalid value"),
        (VectorCovariate(dim=2), [1.0], "length 2"),
    ],
)
def test_encode_rejects(cov, raw, match):
    with pytest.raises(ValueError, match=match):
        cov.encode("c", raw)


def test_open_categorical_ids_are_stable_and_exact():
    cov = CategoricalCovariate()
    a = cov.encode("c", "Berlin")[0]
    assert a == cov.encode("c", "Berlin")[0] == float(stable_id("Berlin"))
    assert a < 2**53 and a.is_integer()
    assert a != cov.encode("c", "Paris")[0]


# ── Feature graph ──


def _feature_config(features: dict, output) -> dict:
    return _minimal_config(
        covariates={
            "age": {"type": "numeric"},
            "country": {"type": "categorical", "values": ["DE", "FR"]},
            "city": {"type": "categorical"},
            "emb": {"type": "vector", "dim": 3},
        },
        features=features,
        output=output,
    )


def test_feature_graph_valid():
    data = _feature_config(
        {
            "age_w": {"inputs": ["age"], "steps": [{"winsorize": {"clip_q": [0.01, 0.99]}}]},
            "country_oh": {"inputs": ["country"], "steps": ["onehot"]},
            "city_h": {"inputs": ["city"], "steps": [{"hash": {"n_features_out": 4}}]},
            "x": {"inputs": ["age_w", "country_oh", "city_h", "emb"], "steps": ["whiten"]},
        },
        "x",
    )
    config = ExperimentConfig.model_validate(data)
    assert config.features["x"].parsed_steps() == [(Step.WHITEN, {})]
    assert ExperimentConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("features", "output", "match"),
    [
        ({"x": {"inputs": ["nope"]}}, "x", "unknown input or node 'nope'"),
        ({"x": {"inputs": ["y"]}, "y": {"inputs": ["x"]}}, "x", "cycle"),
        ({"x": {"inputs": ["country"], "steps": ["standard"]}}, "x", "must be encoded"),
        ({"x": {"inputs": ["city"], "steps": ["onehot"]}}, "x", "with `values`"),
        ({"x": {"inputs": ["age", "country"], "steps": ["onehot"]}}, "x", "single"),
        ({"x": {"inputs": ["age"], "steps": ["standard", "onehot"]}}, "x", "first step"),
        (
            {"x": {"inputs": ["age"], "steps": [{"standard": {"nope": 1}}]}},
            "x",
            "invalid parameters",
        ),
        ({"x": {"inputs": ["age"], "steps": ["nope"]}}, "x", "Input should be"),
        ({"x": {"inputs": ["age"], "steps": [{"standard": {}, "minmax": {}}]}}, "x", "one key"),
        ({"age": {"inputs": ["age"]}}, "age", "both inputs and nodes"),
        ({"x": {"inputs": ["age"]}}, "country", "must be encoded"),
        ({"x": {"inputs": ["age"]}}, None, "`output` must name"),
        ({"x": {"inputs": []}}, "x", "at least 1"),
    ],
)
def test_invalid_feature_graphs(features, output, match):
    with pytest.raises(ValidationError, match=match):
        ExperimentConfig.model_validate(_feature_config(features, output))


def test_default_graph_without_features():
    data = _minimal_config(
        covariates={"a": {"type": "numeric"}, "c": {"type": "categorical", "values": ["x", "y"]}}
    )
    config = ExperimentConfig.model_validate(data)
    assert config.features == {}
    assert config.output is None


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


# ── Monitoring config ──


def test_monitoring_defaults():
    mc = MonitoringConfig()
    assert mc.batch_size == 50
    assert mc.retrain_threshold == 500


def test_monitoring_custom_values():
    mc = MonitoringConfig(batch_size=10, retrain_threshold=100)
    assert mc.batch_size == 10
    assert mc.retrain_threshold == 100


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
    data = _minimal_config(monitoring={"batch_size": 25, "retrain_threshold": 200})
    config = ExperimentConfig.model_validate(data)
    assert config.monitoring is not None
    assert config.monitoring.batch_size == 25
    assert config.monitoring.retrain_threshold == 200


def test_monitoring_round_trip():
    data = _minimal_config(monitoring={"batch_size": 10, "retrain_threshold": 100})
    config = ExperimentConfig.model_validate(data)
    dumped = config.model_dump()
    config2 = ExperimentConfig.model_validate(dumped)
    assert config2.monitoring is not None
    assert config2.monitoring.batch_size == 10


def test_model_config_rejects_unknown_hyperparameter():
    data = _minimal_config(model={"type": "thompson_sampling", "hyperparameters": {"prior": 1}})
    with pytest.raises(ValidationError, match="Extra inputs"):
        ExperimentConfig.model_validate(data)


@pytest.mark.parametrize("key", ["treatment_labels", "treatments", "D", "seed"])
def test_model_config_rejects_derived_hyperparameters(key):
    data = _minimal_config(model={"type": "bwd", "hyperparameters": {key: 1}})
    with pytest.raises(ValidationError, match="derived from the experiment config"):
        ExperimentConfig.model_validate(data)
