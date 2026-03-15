"""Tests for envelope serialization format."""

from __future__ import annotations

import json

import numpy as np
import pytest
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import (
    FORMAT_VERSION,
    deserialize_model,
    peek_envelope,
    serialize_model,
)
from designate.models.thompson_sampling import ThompsonSamplingModel
from designate.models.tsallis_inf import TsallisInfModel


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

    def test_roundtrip_tsallis_inf(self):
        original = TsallisInfModel(
            treatment_labels=["X", "Y"],
            outcome_mode="reward",
            seed=42,
        )
        original.partial_fit(np.empty(0), "X", response=0.8)
        original.partial_fit(np.empty(0), "Y", response=0.3)
        data = serialize_model(original)
        restored = deserialize_model(data)

        assert isinstance(restored, TsallisInfModel)
        assert restored.to_dict() == original.to_dict()


class TestDeserializeErrors:
    def test_unsupported_format_raises(self):
        envelope = {
            "format_version": "1.0",
            "format": "pickle",
            "class": "SomeModel",
            "payload": "abc123",
        }
        with pytest.raises(ValueError, match="is not a valid SerializationFormat"):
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

    def test_bare_dict_without_envelope_raises(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        bare_data = json.dumps(model.to_dict()).encode()
        with pytest.raises(ValueError, match="Missing 'format_version'"):
            deserialize_model(bare_data)


class TestPeekEnvelope:
    def test_peek_envelope_format(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        data = serialize_model(model)
        meta = peek_envelope(data)

        assert meta["format_version"] == FORMAT_VERSION
        assert meta["format"] == "json"
        assert meta["class"] == "FixedProbabilityModel"

    def test_peek_bare_dict_raises(self):
        model = FixedProbabilityModel(treatments=["A", "B"])
        bare_data = json.dumps(model.to_dict()).encode()
        with pytest.raises(ValueError, match="Missing 'format_version'"):
            peek_envelope(bare_data)
