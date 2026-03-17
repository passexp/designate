"""Tests for preprocessing: normalizer construction and covariate encoding."""

from __future__ import annotations

import numpy as np
import pytest
from designate.config.schema import ExperimentConfig
from designate.preprocessing import (
    build_encoders,
    build_normalizers,
    build_pipeline,
    get_normalizable_names,
    preprocess_covariates,
)


def _config(**overrides) -> ExperimentConfig:
    base = {
        "experiment": {"name": "test"},
        "covariates": {
            "age": {"type": "numeric", "normalization": {"method": "standard"}},
            "income": {"type": "numeric", "normalization": {"method": "standard"}},
            "active": {"type": "boolean"},
        },
        "treatments": {"labels": ["A", "B"]},
        "model": {"type": "fixed_probability"},
    }
    base.update(overrides)
    return ExperimentConfig.model_validate(base)


# ── build_normalizers ──


def test_build_normalizers_per_covariate():
    cfg = _config()
    norms = build_normalizers(cfg)
    assert set(norms.keys()) == {"age", "income"}


def test_build_normalizers_skips_non_normalizable():
    cfg = _config()
    norms = build_normalizers(cfg)
    assert "active" not in norms


# ── get_normalizable_names ──


def test_get_normalizable_names():
    cfg = _config()
    names = get_normalizable_names(cfg)
    assert names == ["age", "income"]


def test_get_normalizable_names_empty():
    cfg = _config(covariates={"flag": {"type": "boolean"}})
    assert get_normalizable_names(cfg) == []


# ── build_pipeline ──


def test_build_pipeline_returns_pipeline():
    cfg = _config()
    pipe = build_pipeline(cfg)
    assert pipe is not None
    # Pipeline should have n_dim=2 (age + income)
    inner = pipe.normalizers[0]
    assert inner.n_dim == 2  # ty can't narrow Normalizer subtype


def test_build_pipeline_none_when_no_normalizable():
    cfg = _config(covariates={"flag": {"type": "boolean"}})
    assert build_pipeline(cfg) is None


def test_build_pipeline_mixed_methods_raises():
    cfg = _config(
        covariates={
            "age": {"type": "numeric", "normalization": {"method": "standard"}},
            "income": {"type": "numeric", "normalization": {"method": "minmax"}},
        }
    )
    with pytest.raises(ValueError, match="share one normalization method"):
        build_pipeline(cfg)


def test_build_pipeline_fit_transform():
    cfg = _config()
    pipe = build_pipeline(cfg)
    assert pipe is not None
    # Feed some data and verify it transforms
    for _ in range(10):
        x = np.array([30.0, 50000.0])
        pipe.partial_fit(x)
    result = pipe.transform(np.array([30.0, 50000.0]))
    assert result.shape == (2,)


def test_build_pipeline_raises_for_pipeline_chain():
    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {"method": [{"name": "winsorize"}, "standard"]},
            },
        }
    )
    with pytest.raises(ValueError, match="parameterized step or pipeline chain"):
        build_pipeline(cfg)


def test_build_pipeline_raises_for_parameterized_step():
    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {"method": {"name": "winsorize", "clip_q": [0.05, 0.95]}},
            },
        }
    )
    with pytest.raises(ValueError, match="parameterized step or pipeline chain"):
        build_pipeline(cfg)


# ── build_normalizers with pipeline chains ──


def test_build_normalizers_string_method():
    from onorm import StandardScaler

    cfg = _config(
        covariates={
            "age": {"type": "numeric", "normalization": {"method": "standard"}},
        }
    )
    norms = build_normalizers(cfg)
    assert isinstance(norms["age"], StandardScaler)


def test_build_normalizers_parameterized_step():
    from onorm import Winsorizer

    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {"method": {"name": "winsorize", "clip_q": [0.05, 0.95]}},
            },
        }
    )
    norms = build_normalizers(cfg)
    assert isinstance(norms["age"], Winsorizer)
    assert norms["age"].clip_q == (0.05, 0.95)


def test_build_normalizers_pipeline_chain():
    from onorm import Pipeline

    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {
                    "method": [{"name": "winsorize", "clip_q": [0.05, 0.95]}, "standard"]
                },
            },
        }
    )
    norms = build_normalizers(cfg)
    assert isinstance(norms["age"], Pipeline)
    assert len(norms["age"].normalizers) == 2


def test_build_normalizers_pipeline_fit_transform():
    """Per-covariate pipeline can partial_fit_transform individual scalars."""
    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {
                    "method": [{"name": "winsorize", "clip_q": [0.01, 0.99]}, "standard"]
                },
            },
        }
    )
    norms = build_normalizers(cfg)
    pipe = norms["age"]
    for val in [25.0, 30.0, 35.0, 28.0, 40.0]:
        result = pipe.partial_fit_transform(np.array([val]))
        assert result.shape == (1,)


def test_build_normalizers_pipeline_serialization_round_trip():
    """Per-covariate pipeline survives to_dict / from_dict."""
    from onorm import Pipeline

    cfg = _config(
        covariates={
            "age": {
                "type": "numeric",
                "normalization": {"method": ["winsorize", "standard"]},
            },
        }
    )
    norms = build_normalizers(cfg)
    pipe = norms["age"]
    # Fit some data
    for val in [25.0, 30.0, 35.0, 28.0, 40.0]:
        pipe.partial_fit(np.array([val]))

    # Round-trip
    data = pipe.to_dict()
    restored = Pipeline.from_dict(data)
    x = np.array([32.0])
    np.testing.assert_allclose(pipe.transform(x.copy()), restored.transform(x.copy()))


# ── preprocess_covariates ──


def test_preprocess_numeric():
    cfg = _config()
    result = preprocess_covariates({"age": 25, "income": 50000}, cfg)
    assert result["age"] == 25.0
    assert result["income"] == 50000.0


def test_preprocess_boolean():
    cfg = _config()
    result = preprocess_covariates({"age": 25, "income": 50000, "active": True}, cfg)
    assert result["active"] == 1.0


def test_preprocess_missing_required_raises():
    cfg = _config(
        covariates={
            "age": {"type": "numeric", "required": True},
        }
    )
    with pytest.raises(ValueError, match="Missing required"):
        preprocess_covariates({}, cfg)


def test_preprocess_missing_optional_skipped():
    cfg = _config()
    result = preprocess_covariates({}, cfg)
    assert result == {}


# ── build_encoders ──


def test_build_encoders_onehot():
    from onorm import OneHotEncoder

    cfg = _config(
        covariates={
            "color": {
                "type": "categorical",
                "encoding": "onehot",
                "validation": {"allowed_values": ["red", "green", "blue"]},
            },
        }
    )
    encoders = build_encoders(cfg)
    assert "color" in encoders
    assert isinstance(encoders["color"], OneHotEncoder)


def test_build_encoders_ordinal():
    from onorm import OrdinalEncoder

    cfg = _config(
        covariates={
            "size": {
                "type": "categorical",
                "encoding": "ordinal",
                "validation": {"allowed_values": ["S", "M", "L"]},
            },
        }
    )
    encoders = build_encoders(cfg)
    assert "size" in encoders
    assert isinstance(encoders["size"], OrdinalEncoder)


def test_build_encoders_hashing():
    from onorm import FeatureHasher

    cfg = _config(
        covariates={
            "tag": {
                "type": "categorical",
                "encoding": "hashing",
                "hashing": {"n_features_out": 16},
            },
        }
    )
    encoders = build_encoders(cfg)
    assert "tag" in encoders
    assert isinstance(encoders["tag"], FeatureHasher)


def test_build_encoders_skips_non_categorical():
    cfg = _config()
    encoders = build_encoders(cfg)
    assert "age" not in encoders
    assert "income" not in encoders
    assert "active" not in encoders


def test_preprocess_with_cached_encoders():
    cfg = _config(
        covariates={
            "color": {
                "type": "categorical",
                "encoding": "onehot",
                "validation": {"allowed_values": ["red", "green", "blue"]},
            },
            "size": {
                "type": "categorical",
                "encoding": "ordinal",
                "validation": {"allowed_values": ["S", "M", "L"]},
            },
        }
    )
    encoders = build_encoders(cfg)
    without = preprocess_covariates({"color": "red", "size": "M"}, cfg)
    with_enc = preprocess_covariates({"color": "red", "size": "M"}, cfg, encoders=encoders)
    assert without == with_enc
