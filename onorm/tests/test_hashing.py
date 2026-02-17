import json

import numpy as np
import pytest
from numpy.random import default_rng

from onorm import FeatureHasher


@pytest.fixture
def rng():
    """Provide a consistent random number generator."""
    return default_rng(2024)


def test_hashing_basic_shape():
    """Test that output has correct dimensionality."""
    hasher = FeatureHasher(n_dim=5, n_features_out=16)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = hasher.transform(x)

    assert out.shape == (16,)
    assert out.dtype == np.float64


def test_hashing_deterministic():
    """Test that the same input always produces the same output."""
    hasher = FeatureHasher(n_dim=3, n_features_out=32)
    x = np.array([1.5, -2.0, 3.7])

    out1 = hasher.transform(x)
    out2 = hasher.transform(x)

    assert np.allclose(out1, out2), "Transform should be deterministic"


def test_hashing_different_seeds():
    """Test that different seeds produce different outputs."""
    x = np.array([1.0, 2.0, 3.0])

    h1 = FeatureHasher(n_dim=3, n_features_out=32, seed=0)
    h2 = FeatureHasher(n_dim=3, n_features_out=32, seed=42)

    out1 = h1.transform(x)
    out2 = h2.transform(x)

    assert not np.allclose(out1, out2), "Different seeds should produce different hashes"


def test_hashing_zero_input():
    """Test that zero input produces zero output."""
    hasher = FeatureHasher(n_dim=4, n_features_out=16)
    x = np.zeros(4)
    out = hasher.transform(x)

    assert np.allclose(out, 0.0), "Zero input should produce zero output"


def test_hashing_linearity_numeric(rng):
    """Test approximate linearity: hash(a*x) = a * hash(x) for numeric features."""
    hasher = FeatureHasher(n_dim=3, n_features_out=64)
    x = rng.normal(size=3)
    alpha = 2.5

    out_x = hasher.transform(x)
    out_ax = hasher.transform(alpha * x)

    assert np.allclose(out_ax, alpha * out_x), "Hashing should be linear for numeric features"


def test_hashing_additivity_numeric(rng):
    """Test additivity: hash(x + y) = hash(x) + hash(y) for numeric features."""
    hasher = FeatureHasher(n_dim=3, n_features_out=64)
    x = rng.normal(size=3)
    y = rng.normal(size=3)

    out_x = hasher.transform(x)
    out_y = hasher.transform(y)
    out_xy = hasher.transform(x + y)

    assert np.allclose(out_xy, out_x + out_y), "Hashing should be additive for numeric features"


def test_hashing_categorical():
    """Test that categorical features hash by value, not magnitude."""
    hasher = FeatureHasher(n_dim=3, n_features_out=32, categorical=[0, 2])

    # Same categorical values, different numeric value in feature 1
    x1 = np.array([1.0, 5.0, 2.0])
    x2 = np.array([1.0, 10.0, 2.0])

    out1 = hasher.transform(x1)
    out2 = hasher.transform(x2)

    # The outputs should differ (different numeric value in feature 1)
    assert not np.allclose(out1, out2)


def test_hashing_categorical_different_values():
    """Test that different categorical values map to different buckets or signs."""
    hasher = FeatureHasher(n_dim=1, n_features_out=32, categorical=[0])

    out_cat0 = hasher.transform(np.array([0.0]))
    out_cat1 = hasher.transform(np.array([1.0]))
    out_cat2 = hasher.transform(np.array([2.0]))

    # Different categories should generally produce different hash vectors
    assert not np.allclose(out_cat0, out_cat1) or not np.allclose(out_cat1, out_cat2), (
        "Different categorical values should generally hash differently"
    )


def test_hashing_categorical_ignores_magnitude():
    """Test that categorical features with same rounded value produce same output."""
    hasher = FeatureHasher(n_dim=1, n_features_out=32, categorical=[0])

    # 1.2 and 1.4 both round to 1
    out1 = hasher.transform(np.array([1.2]))
    out2 = hasher.transform(np.array([1.4]))

    assert np.allclose(out1, out2), "Categorical features should round to int before hashing"


def test_hashing_partial_fit_is_noop():
    """Test that partial_fit does nothing (stateless)."""
    hasher = FeatureHasher(n_dim=3, n_features_out=16)
    x = np.array([1.0, 2.0, 3.0])

    out_before = hasher.transform(x)
    hasher.partial_fit(np.array([100.0, 200.0, 300.0]))
    out_after = hasher.transform(x)

    assert np.allclose(out_before, out_after), "partial_fit should not change transform output"


def test_hashing_partial_fit_transform():
    """Test that partial_fit_transform works (inherits from base)."""
    hasher = FeatureHasher(n_dim=3, n_features_out=16)
    x = np.array([1.0, 2.0, 3.0])

    out_pft = hasher.partial_fit_transform(x)
    out_t = hasher.transform(x)

    assert np.allclose(out_pft, out_t), "partial_fit_transform should match transform"


def test_hashing_reset_is_noop():
    """Test that reset does nothing (stateless)."""
    hasher = FeatureHasher(n_dim=3, n_features_out=16)
    x = np.array([1.0, 2.0, 3.0])

    out_before = hasher.transform(x)
    hasher.reset()
    out_after = hasher.transform(x)

    assert np.allclose(out_before, out_after), "reset should not change transform output"


def test_hashing_serialization_roundtrip():
    """Test serialization to dict and back."""
    hasher = FeatureHasher(n_dim=5, n_features_out=64, categorical=[1, 3], seed=42)

    data = hasher.to_dict()
    restored = FeatureHasher.from_dict(data)

    assert restored.n_dim == hasher.n_dim
    assert restored.n_features_out == hasher.n_features_out
    assert restored.categorical == hasher.categorical
    assert restored.seed == hasher.seed

    # Transform should produce identical results
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.allclose(hasher.transform(x), restored.transform(x))


def test_hashing_json_roundtrip():
    """Test JSON serialization roundtrip."""
    hasher = FeatureHasher(n_dim=3, n_features_out=32, categorical=[0], seed=7)

    json_str = hasher.to_json()
    parsed = json.loads(json_str)
    assert parsed["class"] == "FeatureHasher"

    restored = FeatureHasher.from_json(json_str)
    x = np.array([1.0, 2.5, 3.0])
    assert np.allclose(hasher.transform(x), restored.transform(x))


def test_hashing_serialization_structure():
    """Test the structure of serialized output."""
    hasher = FeatureHasher(n_dim=3, n_features_out=16, categorical=[1], seed=5)
    data = hasher.to_dict()

    assert data["version"] == "1.0"
    assert data["class"] == "FeatureHasher"
    assert data["config"]["n_dim"] == 3
    assert data["config"]["n_features_out"] == 16
    assert data["config"]["categorical"] == [1]
    assert data["config"]["seed"] == 5
    assert data["state"] == {}


def test_hashing_deserialization_wrong_class():
    """Test that deserializing wrong class raises error."""
    data = {
        "version": "1.0",
        "class": "WrongClass",
        "config": {"n_dim": 3, "n_features_out": 16, "categorical": [], "seed": 0},
        "state": {},
    }
    with pytest.raises(ValueError, match="Cannot deserialize"):
        FeatureHasher.from_dict(data)


def test_hashing_no_categorical_default():
    """Test that default has no categorical features."""
    hasher = FeatureHasher(n_dim=3, n_features_out=16)
    assert hasher.categorical == set()


def test_hashing_inner_product_preservation(rng):
    """Test that hashing approximately preserves inner products (unbiasedness)."""
    n_dim = 10
    n_features_out = 512  # Large enough for good approximation
    hasher = FeatureHasher(n_dim=n_dim, n_features_out=n_features_out)

    # Generate random vectors
    n_trials = 200
    true_dots = []
    hash_dots = []

    for _ in range(n_trials):
        a = rng.normal(size=n_dim)
        b = rng.normal(size=n_dim)

        true_dots.append(np.dot(a, b))
        hash_dots.append(np.dot(hasher.transform(a), hasher.transform(b)))

    true_dots = np.array(true_dots)
    hash_dots = np.array(hash_dots)

    # The mean of hashed inner products should be close to mean of true inner products
    assert np.abs(np.mean(hash_dots) - np.mean(true_dots)) < 1.0, (
        "Hashed inner products should be approximately unbiased"
    )


def test_hashing_high_dimensional_output(rng):
    """Test with large output dimensionality."""
    hasher = FeatureHasher(n_dim=5, n_features_out=1024)
    x = rng.normal(size=5)
    out = hasher.transform(x)

    assert out.shape == (1024,)
    assert np.any(out != 0), "Output should have non-zero entries"
    # Most buckets should be zero (sparse)
    nonzero_fraction = np.count_nonzero(out) / 1024
    assert nonzero_fraction < 0.1, "Output should be sparse for few input features"


def test_hashing_single_feature():
    """Test with a single input feature."""
    hasher = FeatureHasher(n_dim=1, n_features_out=8)
    x = np.array([3.0])
    out = hasher.transform(x)

    assert out.shape == (8,)
    # Exactly one bucket should be non-zero
    assert np.count_nonzero(out) == 1, "Single numeric feature should map to one bucket"
    assert np.abs(np.abs(out[out != 0][0]) - 3.0) < 1e-10, "Value should be ±3.0"
