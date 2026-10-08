import json

import numpy as np
import pytest
from numpy.random import default_rng

from onorm import Winsorizer


@pytest.fixture
def rng():
    """Provide a consistent random number generator."""
    return default_rng(2022)


@pytest.fixture
def sample_data(rng):
    """Generate sample data with outliers for testing."""
    n_dim = 3
    n_samples = 100
    X = rng.normal(size=(n_samples, n_dim))
    X[0] = [100, 100, 100]  # Add outlier in first row
    return X, n_dim


@pytest.fixture
def fitted_winsorizer(sample_data):
    """Create and fit a Winsorizer on sample data."""
    X, n_dim = sample_data
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))
    for x in X:
        winsorizer.partial_fit(x)
    return winsorizer


def test_winsorizer_basic(fitted_winsorizer):
    """Test basic Winsorizer functionality."""
    # Transform should clip outliers
    x_outlier = np.array([100.0, 100.0, 100.0])
    x_clipped = fitted_winsorizer.transform(x_outlier.copy())

    # Values should be clipped (not equal to original outliers)
    assert np.all(x_clipped < 100), "Outliers should be clipped"


def test_winsorizer_no_clipping(rng):
    """Test Winsorizer with clip_q=(0, 1) does minimal clipping."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0, 1))

    X = rng.normal(size=(50, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Transform values should be minimally clipped
    x_test = X[25].copy()
    x_transformed = winsorizer.transform(x_test.copy())

    # With clip_q=(0, 1), no values should be clipped — output should match input exactly
    assert np.allclose(x_transformed, x_test, atol=1e-10), "clip_q=(0,1) should not alter values"


def test_winsorizer_symmetric_clipping(rng):
    """Test symmetric clipping around median."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.25, 0.75))

    X = rng.normal(size=(200, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # High and low outliers should both be clipped
    x_high = np.array([10.0, 10.0, 10.0])
    x_high_clipped = winsorizer.transform(x_high.copy())

    x_low = np.array([-10.0, -10.0, -10.0])
    x_low_clipped = winsorizer.transform(x_low.copy())

    assert np.all(x_high_clipped < 10), "High values should be clipped"
    assert np.all(x_low_clipped > -10), "Low values should be clipped"


def test_winsorizer_reset(rng):
    """Test that reset() properly resets the winsorizer state."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim)

    # Fit with some data
    X = rng.normal(size=(10, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Reset and verify
    winsorizer.reset()

    assert len(winsorizer.digests) == n_dim, "Should have correct number of digests"

    # Should work after reset
    x_new = rng.normal(size=n_dim)
    winsorizer.partial_fit(x_new)


def test_winsorizer_preserves_middle_values(sample_data):
    """Test that values within quantile range are preserved."""
    X, n_dim = sample_data
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))

    for x in X:
        winsorizer.partial_fit(x)

    # Use the median of the data, which is guaranteed to be within the 10th-90th clip range
    x_test = np.median(X, axis=0).copy()
    x_transformed = winsorizer.transform(x_test.copy())

    assert np.allclose(x_transformed, x_test, atol=1e-10), (
        "Values within quantile range should be exactly preserved"
    )


def test_winsorizer_extreme_quantiles(rng):
    """Test winsorizer with extreme quantile values."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.45, 0.55))

    X = rng.normal(size=(200, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Most values should be clipped to narrow range
    x_test = rng.normal(size=n_dim) * 2
    x_clipped = winsorizer.transform(x_test.copy())

    # Check that clipping happened (values are within narrow range)
    for i in range(n_dim):
        lower = winsorizer.digests[i].quantile(0.45)
        upper = winsorizer.digests[i].quantile(0.55)
        assert lower <= x_clipped[i] <= upper, "Value should be clipped to quantile range"


def test_winsorizer_partial_fit_transform(rng):
    """Test that partial_fit_transform works correctly."""
    n_dim = 3
    x = rng.normal(size=n_dim)

    # Compare partial_fit_transform with separate calls
    winsorizer1 = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))
    winsorizer1.partial_fit(x)
    x_separate = winsorizer1.transform(x.copy())

    winsorizer2 = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))
    x_combined = winsorizer2.partial_fit_transform(x.copy())

    assert np.allclose(x_combined, x_separate), "partial_fit_transform should match separate calls"


def test_winsorizer_max_centroids_parameter(rng):
    """Test that max_centroids parameter affects TDigest precision."""
    n_dim = 3

    # Different max_centroids values for different precision levels
    winsorizer_precise = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9), max_centroids=2000)
    winsorizer_coarse = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9), max_centroids=3)

    X = rng.normal(size=(1000, n_dim))
    for x in X:
        winsorizer_precise.partial_fit(x)
        winsorizer_coarse.partial_fit(x)

    # Both should produce finite results
    x_test = rng.normal(size=n_dim)
    x_precise = winsorizer_precise.transform(x_test.copy())
    x_coarse = winsorizer_coarse.transform(x_test.copy())

    assert np.all(np.isfinite(x_precise)), "Precise winsorizer should produce finite results"
    assert np.all(np.isfinite(x_coarse)), "Coarse winsorizer should produce finite results"


def test_winsorizer_maintains_shape(rng):
    """Test that Winsorizer maintains array shape."""
    n_dim = 5
    winsorizer = Winsorizer(n_dim=n_dim)

    X = rng.normal(size=(50, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    x_test = rng.normal(size=n_dim)
    x_transformed = winsorizer.transform(x_test.copy())

    assert x_transformed.shape == x_test.shape, "Shape should be preserved"
    assert len(x_transformed) == n_dim, "Dimension should be preserved"


def test_winsorizer_serialization_to_dict(rng):
    """Test serialization to dictionary."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))

    # Fit with data
    X = rng.normal(size=(100, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    data = winsorizer.to_dict()

    # Check structure
    assert "version" in data
    assert "class" in data
    assert "config" in data
    assert "state" in data

    # Check values
    assert data["version"] == "2"
    assert data["class"] == "Winsorizer"
    assert data["config"]["n_dim"] == winsorizer.n_dim
    assert data["config"]["clip_q"] == list(winsorizer.clip_q)
    assert data["config"]["max_centroids"] == winsorizer.max_centroids
    assert "digests" in data["state"]

    # Check that digests are serialized as dicts (not pickle)
    assert isinstance(data["state"]["digests"], list)
    assert len(data["state"]["digests"]) == n_dim
    assert isinstance(data["state"]["digests"][0], dict)
    assert "centroids" in data["state"]["digests"][0]
    assert "min" in data["state"]["digests"][0]
    assert "max" in data["state"]["digests"][0]


def test_winsorizer_serialization_roundtrip(rng):
    """Test that serialization and deserialization preserves state."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))

    # Fit with data
    X = rng.normal(size=(100, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Transform with original winsorizer
    x_test = np.array([5.0, -5.0, 0.0])
    original_result = winsorizer.transform(x_test.copy())

    # Serialize and deserialize
    data = winsorizer.to_dict()
    restored_winsorizer = Winsorizer.from_dict(data)

    # Transform with restored winsorizer
    restored_result = restored_winsorizer.transform(x_test.copy())

    # Results should be identical
    assert np.allclose(original_result, restored_result)

    # Config should be identical
    assert winsorizer.n_dim == restored_winsorizer.n_dim
    assert winsorizer.clip_q == restored_winsorizer.clip_q
    assert winsorizer.max_centroids == restored_winsorizer.max_centroids


def test_winsorizer_json_serialization(rng):
    """Test JSON string serialization."""
    n_dim = 3
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.05, 0.95))

    # Fit with data
    X = rng.normal(size=(100, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Transform with original winsorizer
    x_test = rng.normal(size=n_dim)
    original_result = winsorizer.transform(x_test.copy())

    # Serialize to JSON string
    json_str = winsorizer.to_json()

    # Verify it's valid JSON
    parsed = json.loads(json_str)
    assert parsed["class"] == "Winsorizer"

    # Deserialize from JSON
    restored_winsorizer = Winsorizer.from_json(json_str)

    # Transform with restored winsorizer
    restored_result = restored_winsorizer.transform(x_test.copy())

    # Results should be identical
    assert np.allclose(original_result, restored_result)


def test_winsorizer_serialization_empty():
    """Test serialization of unfitted winsorizer."""
    winsorizer = Winsorizer(n_dim=3, clip_q=(0.1, 0.9))

    # Should be able to serialize even if not fitted
    data = winsorizer.to_dict()
    restored = Winsorizer.from_dict(data)

    # Config should be preserved
    assert restored.n_dim == 3
    assert restored.clip_q == (0.1, 0.9)
    assert restored.max_centroids == winsorizer.max_centroids
    assert len(restored.digests) == 3


def test_winsorizer_deserialization_wrong_class():
    """Test that deserializing wrong class raises error."""
    data = {
        "version": "1.0",
        "class": "WrongClass",
        "config": {"n_dim": 3, "clip_q": [0.1, 0.9], "max_centroids": 1000},
        "state": {"digests": []},
    }

    with pytest.raises(ValueError, match="Cannot deserialize"):
        Winsorizer.from_dict(data)


def test_winsorizer_serialization_preserves_quantiles(rng):
    """Test that serialization preserves quantile estimation."""
    n_dim = 2
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))

    # Fit with known distribution
    X = rng.normal(loc=0, scale=1, size=(500, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Get quantiles from original
    original_q10_0 = winsorizer.digests[0].quantile(0.1)
    original_q90_0 = winsorizer.digests[0].quantile(0.9)

    # Serialize and deserialize
    data = winsorizer.to_dict()
    restored = Winsorizer.from_dict(data)

    # Quantiles should be preserved
    restored_q10_0 = restored.digests[0].quantile(0.1)
    restored_q90_0 = restored.digests[0].quantile(0.9)

    assert np.allclose(original_q10_0, restored_q10_0)
    assert np.allclose(original_q90_0, restored_q90_0)


def test_winsorizer_serialization_no_pickle(rng):
    """Test that serialization does not use pickle."""
    n_dim = 2
    winsorizer = Winsorizer(n_dim=n_dim, clip_q=(0.1, 0.9))

    # Fit with data
    X = rng.normal(size=(50, n_dim))
    for x in X:
        winsorizer.partial_fit(x)

    # Serialize to JSON
    json_str = winsorizer.to_json()

    # Should be valid JSON (not base64-encoded pickle)
    parsed = json.loads(json_str)

    # Digests should be JSON objects, not base64 strings
    assert isinstance(parsed["state"]["digests"], list)
    assert isinstance(parsed["state"]["digests"][0], dict)
    assert "centroids" in parsed["state"]["digests"][0]

    # Should not contain pickle-like base64 data (which would be a single long string)
    # Instead, centroids should be a list of dicts
    assert isinstance(parsed["state"]["digests"][0]["centroids"], list)
    if len(parsed["state"]["digests"][0]["centroids"]) > 0:
        assert isinstance(parsed["state"]["digests"][0]["centroids"][0], dict)


def test_winsorizer_serialize_then_continue_fitting(rng):
    """Deserialized winsorizer can continue learning via partial_fit."""
    n_dim = 3
    X = rng.normal(loc=5, scale=2, size=(200, n_dim))
    X1, X2 = X[:100], X[100:]

    # Fit first half, serialize, deserialize
    w = Winsorizer(n_dim=n_dim, clip_q=(0.05, 0.95))
    for x in X1:
        w.partial_fit(x)
    restored = Winsorizer.from_dict(w.to_dict())

    # Continue fitting both on second half
    reference = Winsorizer(n_dim=n_dim, clip_q=(0.05, 0.95))
    for x in X:
        reference.partial_fit(x)
    for x in X2:
        w.partial_fit(x)
        restored.partial_fit(x)

    # Transforms should be very close (TDigest merging may cause tiny diffs)
    x_test = rng.normal(loc=5, scale=2, size=n_dim)
    ref_out = reference.transform(x_test.copy())
    orig_out = w.transform(x_test.copy())
    rest_out = restored.transform(x_test.copy())

    assert np.allclose(ref_out, orig_out, atol=1e-6)
    assert np.allclose(ref_out, rest_out, atol=1e-6)


def test_winsorizer_double_roundtrip(rng):
    """Serialize → deserialize → partial_fit → serialize → deserialize."""
    n_dim = 3
    X = rng.normal(size=(150, n_dim))

    w = Winsorizer(n_dim=n_dim)
    for x in X[:50]:
        w.partial_fit(x)

    w1 = Winsorizer.from_dict(w.to_dict())
    for x in X[50:100]:
        w1.partial_fit(x)

    w2 = Winsorizer.from_dict(w1.to_dict())
    for x in X[100:]:
        w2.partial_fit(x)

    ref = Winsorizer(n_dim=n_dim)
    for x in X:
        ref.partial_fit(x)

    x_test = rng.normal(size=n_dim)
    assert np.allclose(ref.transform(x_test.copy()), w2.transform(x_test.copy()), atol=1e-6)


def test_default_clip_q_clips_outliers():
    """Regression: the default (0, 1) clipped at the running min/max, changing nothing."""
    w = Winsorizer(n_dim=1)
    rng = np.random.default_rng(0)
    for x in rng.standard_normal(2000):
        w.partial_fit(np.array([x]))
    assert w.clip_q == (0.01, 0.99)
    assert w.partial_fit_transform(np.array([50.0]))[0] < 5.0  # (0, 1) would return 50
