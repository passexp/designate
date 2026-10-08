import json

import numpy as np
import pytest

from onorm import OneHotEncoder, Pipeline


def test_onehot_basic():
    """Test basic one-hot encoding produces correct output."""
    encoder = OneHotEncoder(n_categories=4)
    x = np.array([2.0])
    out = encoder.transform(x)

    expected = np.array([0.0, 0.0, 1.0, 0.0])
    assert np.array_equal(out, expected)
    assert out.dtype == np.float64


def test_onehot_output_shape():
    """Test that output shape equals n_categories."""
    encoder = OneHotEncoder(n_categories=7)
    x = np.array([0.0])
    out = encoder.transform(x)

    assert out.shape == (7,)


def test_onehot_all_categories():
    """Test that each category index produces the correct one-hot vector."""
    n = 5
    encoder = OneHotEncoder(n_categories=n)
    for i in range(n):
        out = encoder.transform(np.array([float(i)]))
        expected = np.zeros(n)
        expected[i] = 1.0
        assert np.array_equal(out, expected), f"Failed for category index {i}"


def test_onehot_first_category():
    """Test encoding of category 0."""
    encoder = OneHotEncoder(n_categories=3)
    out = encoder.transform(np.array([0.0]))
    assert np.array_equal(out, np.array([1.0, 0.0, 0.0]))


def test_onehot_last_category():
    """Test encoding of the last category."""
    encoder = OneHotEncoder(n_categories=3)
    out = encoder.transform(np.array([2.0]))
    assert np.array_equal(out, np.array([0.0, 0.0, 1.0]))


def test_onehot_rounds_to_nearest_int():
    """Test that non-integer values are rounded to nearest integer."""
    encoder = OneHotEncoder(n_categories=4)
    # 1.4 rounds to 1
    out = encoder.transform(np.array([1.4]))
    expected = np.array([0.0, 1.0, 0.0, 0.0])
    assert np.array_equal(out, expected)


def test_onehot_out_of_range_raises():
    """Test that out-of-range index raises ValueError."""
    encoder = OneHotEncoder(n_categories=3)
    with pytest.raises(ValueError, match="out of range"):
        encoder.transform(np.array([3.0]))


def test_onehot_negative_index_raises():
    """Test that negative index raises ValueError."""
    encoder = OneHotEncoder(n_categories=3)
    with pytest.raises(ValueError, match="out of range"):
        encoder.transform(np.array([-1.0]))


def test_onehot_invalid_n_categories():
    """Test that n_categories < 1 raises ValueError."""
    with pytest.raises(ValueError, match="n_categories must be >= 1"):
        OneHotEncoder(n_categories=0)


def test_onehot_wrong_input_shape():
    """Test that wrong input shape raises ValueError."""
    encoder = OneHotEncoder(n_categories=3)
    with pytest.raises(ValueError, match="Expected 1-D array of length 1"):
        encoder.transform(np.array([1.0, 2.0]))


def test_onehot_non_ndarray_raises():
    """Test that non-ndarray input raises TypeError."""
    encoder = OneHotEncoder(n_categories=3)
    with pytest.raises(TypeError, match="Expected numpy ndarray"):
        encoder.transform([1.0])  # ty: ignore[invalid-argument-type]  (tested)


def test_onehot_partial_fit_is_noop():
    """Test that partial_fit does nothing (stateless)."""
    encoder = OneHotEncoder(n_categories=3)
    x = np.array([1.0])
    out_before = encoder.transform(x)
    encoder.partial_fit(np.array([2.0]))
    out_after = encoder.transform(x)
    assert np.array_equal(out_before, out_after)


def test_onehot_partial_fit_transform():
    """Test that partial_fit_transform matches transform."""
    encoder = OneHotEncoder(n_categories=4)
    x = np.array([2.0])
    out_pft = encoder.partial_fit_transform(x)
    out_t = encoder.transform(x)
    assert np.array_equal(out_pft, out_t)


def test_onehot_reset_is_noop():
    """Test that reset does nothing (stateless)."""
    encoder = OneHotEncoder(n_categories=3)
    x = np.array([1.0])
    out_before = encoder.transform(x)
    encoder.reset()
    out_after = encoder.transform(x)
    assert np.array_equal(out_before, out_after)


def test_onehot_serialization_roundtrip():
    """Test serialization to dict and back."""
    encoder = OneHotEncoder(n_categories=5)
    data = encoder.to_dict()
    restored = OneHotEncoder.from_dict(data)

    assert restored.n_categories == encoder.n_categories
    assert restored.n_dim == encoder.n_dim

    x = np.array([3.0])
    assert np.array_equal(encoder.transform(x), restored.transform(x))


def test_onehot_json_roundtrip():
    """Test JSON serialization roundtrip."""
    encoder = OneHotEncoder(n_categories=4)
    json_str = encoder.to_json()
    parsed = json.loads(json_str)
    assert parsed["class"] == "OneHotEncoder"

    restored = OneHotEncoder.from_json(json_str)
    x = np.array([2.0])
    assert np.array_equal(encoder.transform(x), restored.transform(x))


def test_onehot_serialization_structure():
    """Test the structure of serialized output."""
    encoder = OneHotEncoder(n_categories=6)
    data = encoder.to_dict()

    assert data["version"] == "2"
    assert data["class"] == "OneHotEncoder"
    assert data["config"]["n_categories"] == 6
    assert data["state"] == {}


def test_onehot_deserialization_wrong_class():
    """Test that deserializing wrong class raises error."""
    data = {
        "version": "1.0",
        "class": "WrongClass",
        "config": {"n_categories": 3},
        "state": {},
    }
    with pytest.raises(ValueError, match="Cannot deserialize"):
        OneHotEncoder.from_dict(data)


def test_onehot_single_category():
    """Test one-hot encoding with a single category."""
    encoder = OneHotEncoder(n_categories=1)
    out = encoder.transform(np.array([0.0]))
    assert np.array_equal(out, np.array([1.0]))


def test_onehot_pipeline_serialization():
    """Test that OneHotEncoder can be deserialized in a Pipeline."""
    encoder = OneHotEncoder(n_categories=4)
    pipeline = Pipeline([encoder])

    data = pipeline.to_dict()
    restored = Pipeline.from_dict(data)

    x = np.array([2.0])
    assert np.array_equal(pipeline.transform(x), restored.transform(x))
