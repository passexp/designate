"""Tests for envelope serialization format."""

from __future__ import annotations

import json

import pytest
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import (
    FORMAT_VERSION,
    deserialize_dict,
    deserialize_model,
    peek_envelope,
    serialize_model,
)
from designate.models.thompson_sampling import ThompsonSamplingModel


class TestSerializeModel:
    def test_envelope_structure(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        data = serialize_model(model)
        envelope = json.loads(data)

        assert envelope["format_version"] == FORMAT_VERSION
        assert envelope["format"] == "json"
        assert envelope["class"] == "FixedProbabilityModel"
        assert isinstance(envelope["payload"], dict)
        assert envelope["payload"]["class"] == "FixedProbabilityModel"

    def test_roundtrip_fixed(self):
        original = FixedProbabilityModel(treatments=["A", "B", "C"])
        data = serialize_model(original)
        restored = deserialize_model(data)

        assert isinstance(restored, FixedProbabilityModel)
        assert restored.to_dict() == original.to_dict()

    def test_roundtrip_thompson(self):
        original = ThompsonSamplingModel(
            treatment_labels=["X", "Y"],
            prior_alpha=1.0,
            prior_beta=1.0,
            seed=42,
        )
        data = serialize_model(original)
        restored = deserialize_model(data)

        assert isinstance(restored, ThompsonSamplingModel)
        assert restored.to_dict() == original.to_dict()

    def test_roundtrip_dts(self):
        original = DoubleThompsonSamplingModel(seed=42)
        data = serialize_model(original)
        restored = deserialize_model(data)

        assert isinstance(restored, DoubleThompsonSamplingModel)
        assert restored.to_dict() == original.to_dict()


class TestDeserializeLegacy:
    """Backwards compatibility with bare to_dict() format."""

    def test_legacy_bare_dict(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        legacy_data = json.dumps(model.to_dict()).encode()
        restored = deserialize_model(legacy_data)

        assert isinstance(restored, FixedProbabilityModel)
        assert restored.to_dict() == model.to_dict()

    def test_legacy_via_deserialize_dict(self):
        model = ThompsonSamplingModel(treatment_labels=["A", "B"], seed=0)
        restored = deserialize_dict(model.to_dict())

        assert isinstance(restored, ThompsonSamplingModel)


class TestDeserializeErrors:
    def test_unsupported_format_raises(self):
        envelope = {
            "format_version": "1.0",
            "format": "pickle",
            "class": "SomeModel",
            "payload": "abc123",
        }
        with pytest.raises(ValueError, match="Unsupported envelope format"):
            deserialize_model(json.dumps(envelope).encode())

    def test_unknown_class_raises(self):
        envelope = {
            "format_version": "1.0",
            "format": "json",
            "class": "NoSuchModel",
            "payload": {"class": "NoSuchModel"},
        }
        with pytest.raises(KeyError, match="Unknown model class"):
            deserialize_model(json.dumps(envelope).encode())


class TestPeekEnvelope:
    def test_peek_envelope_format(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        data = serialize_model(model)
        meta = peek_envelope(data)

        assert meta["format_version"] == FORMAT_VERSION
        assert meta["format"] == "json"
        assert meta["class"] == "FixedProbabilityModel"

    def test_peek_legacy_format(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        legacy_data = json.dumps(model.to_dict()).encode()
        meta = peek_envelope(legacy_data)

        assert meta["format_version"] == "legacy"
        assert meta["format"] == "json"
        assert meta["class"] == "FixedProbabilityModel"
