"""Tests for onorm.Graph: structure checks, evaluation order, naming, serialization."""

import json

import numpy as np
import pytest
from numpy.random import default_rng

from onorm import (
    FeatureHasher,
    Graph,
    MultivariateNormalizer,
    Node,
    OneHotEncoder,
    Pipeline,
    StandardScaler,
    Winsorizer,
)


def _example() -> Graph:
    """Winsorize each numeric, one-hot + hash categoricals, add an embedding, whiten."""
    return Graph(
        inputs={"age": 1, "income": 1, "country": 1, "city": 1, "emb": 3},
        nodes={
            "age_w": Node(["age"], Winsorizer(n_dim=1, clip_q=(0.05, 0.95))),
            "inc_w": Node(["income"], Pipeline([Winsorizer(n_dim=1), StandardScaler(n_dim=1)])),
            "country_oh": Node(["country"], OneHotEncoder(3, ["DE", "FR", "US"])),
            "city_h": Node(["city"], FeatureHasher(n_dim=1, n_features_out=4, categorical=[0])),
            "x": Node(
                ["age_w", "inc_w", "country_oh", "city_h", "emb"],
                MultivariateNormalizer(n_dim=12),
            ),
        },
        output="x",
    )


def _row(rng):
    return {
        "age": np.array([rng.normal(40, 10)]),
        "income": np.array([rng.lognormal(10, 1)]),
        "country": np.array([float(rng.integers(3))]),
        "city": np.array([float(rng.integers(1000))]),
        "emb": rng.standard_normal(3),
    }


def test_example_dag_runs_and_whitens():
    g = _example()
    assert g.n_out == 12
    rng = default_rng(0)
    out = np.array([g.partial_fit_transform(_row(rng)) for _ in range(2000)])
    assert np.all(np.isfinite(out))
    # Upstream statistics drift while the whitener learns, so whitening is approximate:
    # roughly uncorrelated and near-unit variance, except the one degenerate direction
    # of the one-hot block (its columns sum to 1).
    cov = np.cov(out[1000:].T)
    off_diag = cov - np.diag(np.diag(cov))
    assert np.max(np.abs(off_diag)) < 0.4
    variances = np.sort(np.diag(cov))
    assert variances[0] < 0.3
    assert np.all(np.abs(variances[1:] - 1) < 0.4)


def test_output_names_propagate():
    g = Graph(
        inputs={"age": 1, "country": 1, "emb": 2},
        nodes={
            "a": Node(["age"], StandardScaler(n_dim=1)),
            "c": Node(["country"], OneHotEncoder(2, ["DE", "FR"])),
            "h": Node(["country"], FeatureHasher(n_dim=1, n_features_out=2, categorical=[0])),
        },
        output=["a", "c", "h", "emb"],
    )
    assert g.output_names == [
        "age",
        "country=DE",
        "country=FR",
        "country#0",
        "country#1",
        "emb[0]",
        "emb[1]",
    ]
    assert g.n_out == 7


def test_transform_is_read_only():
    g = _example()
    rng = default_rng(1)
    for _ in range(20):
        g.partial_fit_transform(_row(rng))
    before = json.dumps(g.to_dict())
    g.transform(_row(rng))
    assert json.dumps(g.to_dict()) == before


def test_roundtrip():
    g = _example()
    rng = default_rng(2)
    for _ in range(50):
        g.partial_fit_transform(_row(rng))
    restored = Graph.from_dict(json.loads(json.dumps(g.to_dict())))
    row = _row(rng)
    np.testing.assert_allclose(restored.transform(row), g.transform(row))
    assert restored.output_names == g.output_names


def test_nodes_fit_on_transformed_parents():
    """A downstream scaler learns from the upstream winsorized values."""
    g = Graph(
        inputs={"x": 1},
        nodes={
            "w": Node(["x"], Winsorizer(n_dim=1, clip_q=(0.0, 0.5))),
            "s": Node(["w"], StandardScaler(n_dim=1)),
        },
        output="s",
    )
    for v in range(100):
        g.partial_fit_transform({"x": np.array([float(v)])})
    scaler = g.nodes["s"].transform
    assert isinstance(scaler, StandardScaler)
    assert scaler.mean[0] < 40  # would be 49.5 if it saw raw values


@pytest.mark.parametrize(
    ("nodes", "output", "match"),
    [
        ({"x": Node(["missing"])}, "x", "unknown input or node 'missing'"),
        ({"x": Node(["y"]), "y": Node(["x"])}, "x", "cycle"),
        ({"x": Node(["a"], StandardScaler(n_dim=2))}, "x", "expects width 2"),
        ({"x": Node([])}, "x", "no inputs"),
        ({"x": Node(["a"])}, "nope", "Output 'nope'"),
        ({"a": Node(["a"])}, "a", "both inputs and nodes"),
    ],
)
def test_invalid_structures(nodes, output, match):
    with pytest.raises(ValueError, match=match):
        Graph(inputs={"a": 1}, nodes=nodes, output=output)


def test_input_width_checked():
    g = Graph(inputs={"a": 2}, nodes={}, output="a")
    with pytest.raises(ValueError, match="width 2"):
        g.transform({"a": np.zeros(3)})
    with pytest.raises(ValueError, match="Missing graph inputs"):
        g.transform({})


def test_non_finite_input_rejected():
    g = Graph(inputs={"a": 1}, nodes={"s": Node(["a"], StandardScaler(n_dim=1))}, output="s")
    with pytest.raises(ValueError, match="non-finite"):
        g.partial_fit_transform({"a": np.array([np.nan])})
