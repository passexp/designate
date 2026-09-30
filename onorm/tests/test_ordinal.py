import json

import numpy as np
import pytest

from onorm import OrdinalEncoder, Pipeline


def test_ordinal_basic():
    """Test basic ordinal encoding returns index as float."""
    encoder = OrdinalEncoder(n_categories=5)
    out = encoder.transform(np.array([3.0]))
    assert np.array_equal(out, np.array([3.0]))
    assert out.dtype == np.float64


def test_ordinal_output_shape():
    """Test that output shape is (1,)."""
    encoder = OrdinalEncoder(n_categories=5)
    out = encoder.transform(np.array([2.0]))
    assert out.shape == (1,)


def test_ordinal_all_categories():
    """Test that each category index produces the correct output."""
    n = 5
    encoder = OrdinalEncoder(n_categories=n)
    for i in range(n):
        out = encoder.transform(np.array([float(i)]))
        assert np.array_equal(out, np.array([float(i)])), f"Failed for category index {i}"


def test_ordinal_scaled():
    """Test scaled ordinal encoding maps to [0, 1]."""
    encoder = OrdinalEncoder(n_categories=5, scale=True)

    out_0 = encoder.transform(np.array([0.0]))
    assert np.isclose(out_0[0], 0.0)

    out_4 = encoder.transform(np.array([4.0]))
    assert np.isclose(out_4[0], 1.0)

    out_2 = encoder.transform(np.array([2.0]))
    assert np.isclose(out_2[0], 0.5)


def test_ordinal_scaled_boundary_values():
    """Test scaled encoding at boundaries."""
    encoder = OrdinalEncoder(n_categories=3, scale=True)

    # 0 / (3-1) = 0.0
    assert np.isclose(encoder.transform(np.array([0.0]))[0], 0.0)
    # 1 / (3-1) = 0.5
    assert np.isclose(encoder.transform(np.array([1.0]))[0], 0.5)
    # 2 / (3-1) = 1.0
    assert np.isclose(encoder.transform(np.array([2.0]))[0], 1.0)


def test_ordinal_unscaled():
    """Test that without scale, output is the raw index."""
    encoder = OrdinalEncoder(n_categories=10, scale=False)
    out = encoder.transform(np.array([7.0]))
    assert np.isclose(out[0], 7.0)


def test_ordinal_out_of_range_raises():
    """Test that out-of-range index raises ValueError."""
    encoder = OrdinalEncoder(n_categories=3)
    with pytest.raises(ValueError, match="out of range"):
        encoder.transform(np.array([3.0]))


def test_ordinal_negative_index_raises():
    """Test that negative index raises ValueError."""
    encoder = OrdinalEncoder(n_categories=3)
    with pytest.raises(ValueError, match="out of range"):
        encoder.transform(np.array([-1.0]))


def test_ordinal_invalid_n_categories():
    """Test that n_categories < 1 raises ValueError."""
    with pytest.raises(ValueError, match="n_categories must be >= 1"):
        OrdinalEncoder(n_categories=0)


def test_ordinal_scale_requires_min_2_categories():
    """Test that scale=True requires n_categories >= 2."""
    with pytest.raises(ValueError, match="scale=True requires n_categories >= 2"):
        OrdinalEncoder(n_categories=1, scale=True)


def test_ordinal_wrong_input_shape():
    """Test that wrong input shape raises ValueError."""
    encoder = OrdinalEncoder(n_categories=3)
    with pytest.raises(ValueError, match="Expected 1-D array of length 1"):
        encoder.transform(np.array([1.0, 2.0]))


def test_ordinal_non_ndarray_raises():
    """Test that non-ndarray input raises TypeError."""
    encoder = OrdinalEncoder(n_categories=3)
    with pytest.raises(TypeError, match="Expected numpy ndarray"):
        encoder.transform([1.0])  # ty: ignore[invalid-argument-type]  (tested)


def test_ordinal_rounds_to_nearest_int():
    """Test that non-integer values are rounded to nearest integer."""
    encoder = OrdinalEncoder(n_categories=5)
    out = encoder.transform(np.array([2.6]))
    assert np.isclose(out[0], 3.0)


def test_ordinal_partial_fit_is_noop():
    """Test that partial_fit does nothing (stateless)."""
    encoder = OrdinalEncoder(n_categories=5)
    x = np.array([2.0])
    out_before = encoder.transform(x)
    encoder.partial_fit(np.array([4.0]))
    out_after = encoder.transform(x)
    assert np.array_equal(out_before, out_after)


def test_ordinal_partial_fit_transform():
    """Test that partial_fit_transform matches transform."""
    encoder = OrdinalEncoder(n_categories=4)
    x = np.array([2.0])
    out_pft = encoder.partial_fit_transform(x)
    out_t = encoder.transform(x)
    assert np.array_equal(out_pft, out_t)


def test_ordinal_reset_is_noop():
    """Test that reset does nothing (stateless)."""
    encoder = OrdinalEncoder(n_categories=5)
    x = np.array([3.0])
    out_before = encoder.transform(x)
    encoder.reset()
    out_after = encoder.transform(x)
    assert np.array_equal(out_before, out_after)


def test_ordinal_serialization_roundtrip():
    """Test serialization to dict and back."""
    encoder = OrdinalEncoder(n_categories=5, scale=True)
    data = encoder.to_dict()
    restored = OrdinalEncoder.from_dict(data)

    assert restored.n_categories == encoder.n_categories
    assert restored.scale == encoder.scale
    assert restored.n_dim == encoder.n_dim

    x = np.array([3.0])
    assert np.array_equal(encoder.transform(x), restored.transform(x))


def test_ordinal_serialization_roundtrip_no_scale():
    """Test serialization roundtrip without scale."""
    encoder = OrdinalEncoder(n_categories=3, scale=False)
    data = encoder.to_dict()
    restored = OrdinalEncoder.from_dict(data)

    assert restored.scale is False
    x = np.array([1.0])
    assert np.array_equal(encoder.transform(x), restored.transform(x))


def test_ordinal_json_roundtrip():
    """Test JSON serialization roundtrip."""
    encoder = OrdinalEncoder(n_categories=4, scale=True)
    json_str = encoder.to_json()
    parsed = json.loads(json_str)
    assert parsed["class"] == "OrdinalEncoder"

    restored = OrdinalEncoder.from_json(json_str)
    x = np.array([2.0])
    assert np.array_equal(encoder.transform(x), restored.transform(x))


def test_ordinal_serialization_structure():
    """Test the structure of serialized output."""
    encoder = OrdinalEncoder(n_categories=6, scale=True)
    data = encoder.to_dict()

    assert data["version"] == "2"
    assert data["class"] == "OrdinalEncoder"
    assert data["config"]["n_categories"] == 6
    assert data["config"]["scale"] is True
    assert data["state"] == {}


def test_ordinal_deserialization_wrong_class():
    """Test that deserializing wrong class raises error."""
    data = {
        "version": "1.0",
        "class": "WrongClass",
        "config": {"n_categories": 3, "scale": False},
        "state": {},
    }
    with pytest.raises(ValueError, match="Cannot deserialize"):
        OrdinalEncoder.from_dict(data)


def test_ordinal_pipeline_serialization():
    """Test that OrdinalEncoder can be deserialized in a Pipeline."""
    encoder = OrdinalEncoder(n_categories=5, scale=True)
    pipeline = Pipeline([encoder])

    data = pipeline.to_dict()
    restored = Pipeline.from_dict(data)

    x = np.array([3.0])
    assert np.array_equal(pipeline.transform(x), restored.transform(x))
