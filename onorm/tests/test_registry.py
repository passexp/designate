"""Tests for the normalizer_from_dict factory."""

import numpy as np
import pytest
from numpy.random import default_rng
from onorm.registry import _build_class_map

import onorm
from onorm import (
    FeatureHasher,
    MinMaxScaler,
    MultivariateNormalizer,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    QuantileTransformer,
    StandardScaler,
    Winsorizer,
    normalizer_from_dict,
)


@pytest.fixture
def rng():
    return default_rng(42)


# --- Round-trip tests for every normalizer type ---


def test_roundtrip_standard_scaler(rng):
    scaler = StandardScaler(n_dim=3)
    for x in rng.normal(size=(50, 3)):
        scaler.partial_fit(x)

    restored = normalizer_from_dict(scaler.to_dict())
    assert isinstance(restored, StandardScaler)

    x_test = rng.normal(size=3)
    assert np.allclose(scaler.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_minmax_scaler(rng):
    scaler = MinMaxScaler(n_dim=3)
    for x in rng.normal(size=(50, 3)):
        scaler.partial_fit(x)

    restored = normalizer_from_dict(scaler.to_dict())
    assert isinstance(restored, MinMaxScaler)

    x_test = rng.normal(size=3)
    assert np.allclose(scaler.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_winsorizer(rng):
    w = Winsorizer(n_dim=3, clip_q=(0.05, 0.95))
    for x in rng.normal(size=(50, 3)):
        w.partial_fit(x)

    restored = normalizer_from_dict(w.to_dict())
    assert isinstance(restored, Winsorizer)

    x_test = rng.normal(size=3)
    assert np.allclose(w.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_quantile_transformer(rng):
    qt = QuantileTransformer(n_dim=3)
    for x in rng.normal(size=(100, 3)):
        qt.partial_fit(x)

    restored = normalizer_from_dict(qt.to_dict())
    assert isinstance(restored, QuantileTransformer)

    x_test = rng.normal(size=3)
    assert np.allclose(qt.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_multivariate_normalizer(rng):
    mv = MultivariateNormalizer(n_dim=3)
    for x in rng.normal(size=(50, 3)):
        mv.partial_fit(x)

    restored = normalizer_from_dict(mv.to_dict())
    assert isinstance(restored, MultivariateNormalizer)

    x_test = rng.normal(size=3)
    assert np.allclose(mv.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_feature_hasher(rng):
    fh = FeatureHasher(n_dim=5, n_features_out=8)
    x = rng.normal(size=5)
    fh.partial_fit(x)

    restored = normalizer_from_dict(fh.to_dict())
    assert isinstance(restored, FeatureHasher)
    assert np.allclose(fh.transform(x.copy()), restored.transform(x.copy()))


def test_roundtrip_onehot_encoder():
    enc = OneHotEncoder(n_categories=4)
    for val in [0, 1, 2, 3]:
        enc.partial_fit(np.array([val]))

    restored = normalizer_from_dict(enc.to_dict())
    assert isinstance(restored, OneHotEncoder)
    assert np.allclose(enc.transform(np.array([2])), restored.transform(np.array([2])))


def test_roundtrip_ordinal_encoder():
    enc = OrdinalEncoder(n_categories=5)
    for val in range(5):
        enc.partial_fit(np.array([val]))

    restored = normalizer_from_dict(enc.to_dict())
    assert isinstance(restored, OrdinalEncoder)
    assert np.allclose(enc.transform(np.array([3])), restored.transform(np.array([3])))


# --- Pipeline round-trips ---


def test_roundtrip_pipeline(rng):
    pipeline = Pipeline([StandardScaler(n_dim=3), MinMaxScaler(n_dim=3)])
    for x in rng.normal(size=(50, 3)):
        pipeline.partial_fit(x)

    restored = normalizer_from_dict(pipeline.to_dict())
    assert isinstance(restored, Pipeline)
    assert len(restored.normalizers) == 2

    x_test = rng.normal(size=3)
    assert np.allclose(pipeline.transform(x_test.copy()), restored.transform(x_test.copy()))


def test_roundtrip_nested_pipeline(rng):
    inner = Pipeline([StandardScaler(n_dim=3), MinMaxScaler(n_dim=3)])
    outer = Pipeline([Winsorizer(n_dim=3, clip_q=(0.05, 0.95)), inner])
    for x in rng.normal(size=(50, 3)):
        outer.partial_fit(x)

    restored = normalizer_from_dict(outer.to_dict())
    assert isinstance(restored, Pipeline)
    assert isinstance(restored.normalizers[1], Pipeline)

    x_test = rng.normal(size=3)
    assert np.allclose(outer.transform(x_test.copy()), restored.transform(x_test.copy()))


# --- Error handling ---


def test_unknown_class_raises_value_error():
    data = {"class": "NonExistentNormalizer", "config": {}, "state": {}}
    with pytest.raises(ValueError, match="Unknown normalizer class"):
        normalizer_from_dict(data)


def test_missing_class_key_raises_value_error():
    data = {"config": {}, "state": {}}
    with pytest.raises(ValueError, match="Unknown normalizer class"):
        normalizer_from_dict(data)


# --- Registry sync check ---


def test_class_map_covers_all_exported_normalizers():
    """Ensure _build_class_map() stays in sync with onorm's public exports."""
    class_map = _build_class_map()

    # Collect all Normalizer subclasses exported from onorm
    exported_normalizers = set()
    for name in onorm.__all__:
        obj = getattr(onorm, name)
        if isinstance(obj, type) and issubclass(obj, Normalizer) and obj is not Normalizer:
            exported_normalizers.add(name)

    registered = set(class_map.keys())
    missing = exported_normalizers - registered
    assert not missing, f"Normalizer types exported from onorm but missing from registry: {missing}"
