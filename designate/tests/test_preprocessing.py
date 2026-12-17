"""Tests for the feature graph built from config and the Preprocessor."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from designate.config.schema import ExperimentConfig
from designate.preprocessing import Preprocessor, build_graph, features_to_array

from onorm import (
    FeatureHasher,
    MultivariateNormalizer,
    OneHotEncoder,
    Pipeline,
    StandardScaler,
    Winsorizer,
)


def _config(raw_features: dict, features: dict | None = None, output=None) -> ExperimentConfig:
    data: dict[str, Any] = {
        "experiment": {"name": "t"},
        "raw_features": raw_features,
        "treatments": {"labels": ["A", "B"]},
        "model": {"type": "fixed_probability"},
    }
    if features is not None:
        data |= {"transforms": features, "output": output}
    return ExperimentConfig.model_validate(data)


RICH = {
    "age": {"type": "numeric", "min": 0},
    "income": {"type": "numeric", "default": 40_000},
    "country": {"type": "categorical", "values": ["DE", "FR", "US"]},
    "city": {"type": "open_categorical"},
    "emb": {"type": "vector", "dim": 2},
    "member": {"type": "boolean", "default": False},
}
RICH_FEATURES = {
    "age_w": {"inputs": ["age"], "steps": [{"winsorize": {"clip_q": [0.01, 0.99]}}]},
    "inc": {"inputs": ["income"], "steps": ["winsorize", "standard"]},
    "country_oh": {"inputs": ["country"], "steps": ["onehot"]},
    "city_h": {"inputs": ["city"], "steps": [{"hash": {"n_features_out": 4}}]},
    "x": {"inputs": ["age_w", "inc", "country_oh", "city_h", "emb"], "steps": ["whiten"]},
}


def _raw(rng: np.random.Generator) -> dict:
    return {
        "age": float(rng.uniform(18, 80)),
        "income": float(rng.lognormal(10, 0.5)),
        "country": ["DE", "FR", "US"][int(rng.integers(3))],
        "city": f"city-{int(rng.integers(50))}",
        "emb": rng.standard_normal(2).tolist(),
        "member": bool(rng.integers(2)),
    }


class TestDefaultGraph:
    def test_passthrough_and_onehot(self):
        pre = Preprocessor(_config(RICH))
        assert pre.feature_names == [
            "age",
            "income",
            "country=DE",
            "country=FR",
            "country=US",
            *[f"city#{i}" for i in range(32)],
            "emb[0]",
            "emb[1]",
            "member",
        ]
        x = pre.transform({"age": 30, "country": "FR", "city": "Berlin", "emb": [1, 2]})
        assert x[:5].tolist() == [30.0, 40_000.0, 0.0, 1.0, 0.0]
        assert x[-3:].tolist() == [1.0, 2.0, 0.0]

    def test_default_graph_learns_nothing(self):
        pre = Preprocessor(_config({"a": {"type": "numeric"}}))
        assert pre.partial_fit_transform({"a": 5}).tolist() == [5.0]


class TestConfiguredGraph:
    def test_structure(self):
        graph = build_graph(_config(RICH, RICH_FEATURES, "x"))
        assert isinstance(graph.nodes["age_w"].transform, Winsorizer)
        inc = graph.nodes["inc"].transform
        assert isinstance(inc, Pipeline)
        assert [type(t) for t in inc.normalizers] == [Winsorizer, StandardScaler]
        assert isinstance(graph.nodes["country_oh"].transform, OneHotEncoder)
        whiten = graph.nodes["x"].transform
        assert isinstance(whiten, MultivariateNormalizer)
        assert whiten.n_dim == 1 + 1 + 3 + 4 + 2
        assert graph.output_names == [f"x[{i}]" for i in range(11)]

    def test_nodes_may_be_declared_before_their_parents(self):
        features = dict(reversed(list(RICH_FEATURES.items())))
        assert build_graph(_config(RICH, features, "x")).n_out == 11

    def test_multiple_outputs_are_concatenated(self):
        config = _config(
            RICH,
            {"a": {"inputs": ["age"], "steps": ["standard"]}, "c": RICH_FEATURES["country_oh"]},
            ["a", "c", "member"],
        )
        assert Preprocessor(config).feature_names == [
            "age",
            "country=DE",
            "country=FR",
            "country=US",
            "member",
        ]

    def test_runs_end_to_end(self):
        pre = Preprocessor(_config(RICH, RICH_FEATURES, "x"))
        rng = np.random.default_rng(0)
        out = np.array([pre.partial_fit_transform(_raw(rng)) for _ in range(300)])
        assert out.shape == (300, 11)
        assert np.all(np.isfinite(out))


class TestPreprocessor:
    def test_transform_does_not_learn(self):
        pre = Preprocessor(_config(RICH, RICH_FEATURES, "x"))
        rng = np.random.default_rng(1)
        for _ in range(20):
            pre.partial_fit_transform(_raw(rng))
        state = pre.to_json()
        pre.transform(_raw(rng))
        assert pre.to_json() == state

    def test_state_roundtrip(self):
        config = _config(RICH, RICH_FEATURES, "x")
        pre = Preprocessor(config)
        rng = np.random.default_rng(2)
        for _ in range(20):
            pre.partial_fit_transform(_raw(rng))
        restored = Preprocessor(config)
        restored.load_json(pre.to_json())
        raw = _raw(rng)
        np.testing.assert_allclose(restored.transform(raw), pre.transform(raw))

    def test_state_from_a_different_graph_is_rejected(self):
        a = Preprocessor(_config(RICH, RICH_FEATURES, "x"))
        b = Preprocessor(_config(RICH))
        with pytest.raises(ValueError, match="does not match"):
            b.load_json(a.to_json())

    def test_state_is_json(self):
        pre = Preprocessor(_config(RICH, RICH_FEATURES, "x"))
        assert json.loads(pre.to_json())["class"] == "Graph"

    def test_invalid_input_does_not_touch_state(self):
        pre = Preprocessor(_config(RICH, RICH_FEATURES, "x"))
        state = pre.to_json()
        with pytest.raises(ValueError, match="Invalid value"):
            pre.partial_fit_transform({**_raw(np.random.default_rng(3)), "country": "XX"})
        assert pre.to_json() == state

    def test_as_dict_and_back(self):
        pre = Preprocessor(_config(RICH))
        x = pre.transform({"age": 30, "country": "US", "city": "c", "emb": [0, 1]})
        stored = pre.as_dict(x)
        np.testing.assert_array_equal(features_to_array(stored, pre.feature_names), x)


def test_hash_marks_the_right_columns_categorical():
    """Regression: categorical positions were input indices, not column offsets."""
    config = _config(
        {"emb": {"type": "vector", "dim": 3}, "city": {"type": "open_categorical"}},
        {"h": {"inputs": ["emb", "city"], "steps": [{"hash": {"n_features_out": 8}}]}},
        "h",
    )
    hasher = build_graph(config).nodes["h"].transform
    assert isinstance(hasher, FeatureHasher)
    assert hasher.categorical == [3]
    pre = Preprocessor(config)
    x = pre.transform({"emb": [0.0, 0.0, 0.0], "city": "Berlin"})
    assert np.abs(x).max() == 1.0  # one ±1 contribution, not the raw hash id
