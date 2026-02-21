"""Tests for preprocessing: normalizer construction and covariate encoding."""

from __future__ import annotations

import numpy as np
import pytest
from designate.config.schema import ExperimentConfig
from designate.preprocessing import (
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
    assert inner.n_dim == 2  # type: ignore[union-attr]  # ty can't narrow Normalizer subtype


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
