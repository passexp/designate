"""Tests for JoblibModel wrapper and joblib envelope serialization."""

from __future__ import annotations

import json

import pytest
from designate.models.joblib_model import JoblibModel
from designate.models.serialization import (
    deserialize_model,
    peek_envelope,
    serialize_model,
)

joblib = pytest.importorskip("joblib")


class _DummyPredictor:
    """Minimal predictor that returns fixed probabilities."""

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs

    def predict_proba(self, covariates: dict) -> dict[str, float]:
        return self.probs


class _SequencePredictor:
    """Predictor that returns probabilities as a list."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs

    def predict_proba(self, covariates: dict) -> list[float]:
        return self.probs


class _CustomMethodPredictor:
    """Predictor using a non-default method name."""

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs

    def score(self, covariates: dict) -> dict[str, float]:
        return self.probs


class TestJoblibModel:
    def test_init(self):
        predictor = _DummyPredictor({"A": 0.6, "B": 0.4})
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        assert model.treatment_labels == ["A", "B"]
        assert model.is_trained()
        assert model.wrapped_model is predictor

    def test_compute_treatment_probs_dict(self):
        predictor = _DummyPredictor({"A": 0.7, "B": 0.3})
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        probs = model.compute_treatment_probs({"x": 1.0})
        assert probs == {"A": 0.7, "B": 0.3}

    def test_compute_treatment_probs_sequence(self):
        predictor = _SequencePredictor([0.4, 0.6])
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        probs = model.compute_treatment_probs({"x": 1.0})
        assert probs == {"A": 0.4, "B": 0.6}

    def test_train_raises(self):
        predictor = _DummyPredictor({"A": 0.5, "B": 0.5})
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        with pytest.raises(NotImplementedError, match="pre-trained"):
            model.train(covariates={"x": [1]}, treatments=["A"])

    def test_custom_predict_method(self):
        model = JoblibModel(
            model=_CustomMethodPredictor({"X": 0.8, "Y": 0.2}),
            treatment_labels=["X", "Y"],
            predict_method="score",
        )
        probs = model.compute_treatment_probs({"x": 1.0})
        assert probs == {"X": 0.8, "Y": 0.2}


class TestJoblibSerialization:
    def test_to_dict_format(self):
        predictor = _DummyPredictor({"A": 0.5, "B": 0.5})
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        d = model.to_dict()
        assert d["version"] == "1.0"
        assert d["class"] == "JoblibModel"
        assert d["format"] == "joblib"
        assert d["config"]["treatment_labels"] == ["A", "B"]
        assert d["config"]["predict_method"] == "predict_proba"
        assert isinstance(d["payload"], str)  # base64 string

    def test_roundtrip_from_dict(self):
        predictor = _DummyPredictor({"A": 0.6, "B": 0.4})
        original = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        d = original.to_dict()
        restored = JoblibModel.from_dict(d)

        assert restored.treatment_labels == ["A", "B"]
        probs = restored.compute_treatment_probs({"x": 1.0})
        assert probs == {"A": 0.6, "B": 0.4}

    def test_envelope_roundtrip(self):
        predictor = _DummyPredictor({"A": 0.5, "B": 0.5})
        original = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        data = serialize_model(original)
        envelope = json.loads(data)

        assert envelope["format_version"] == "1.0"
        assert envelope["format"] == "joblib"
        assert envelope["class"] == "JoblibModel"
        assert isinstance(envelope["payload"], str)  # base64 payload
        assert envelope["config"]["treatment_labels"] == ["A", "B"]

        restored = deserialize_model(data)
        assert isinstance(restored, JoblibModel)
        assert restored.treatment_labels == ["A", "B"]
        probs = restored.compute_treatment_probs({"x": 1.0})
        assert probs == {"A": 0.5, "B": 0.5}

    def test_peek_envelope_joblib(self):
        predictor = _DummyPredictor({"A": 0.5, "B": 0.5})
        model = JoblibModel(model=predictor, treatment_labels=["A", "B"])

        data = serialize_model(model)
        meta = peek_envelope(data)

        assert meta["format"] == "joblib"
        assert meta["class"] == "JoblibModel"

    def test_custom_predict_method_roundtrip(self):
        original = JoblibModel(
            model=_CustomMethodPredictor({"X": 0.3, "Y": 0.7}),
            treatment_labels=["X", "Y"],
            predict_method="score",
        )

        data = serialize_model(original)
        restored = deserialize_model(data)

        assert isinstance(restored, JoblibModel)
        probs = restored.compute_treatment_probs({"z": 0.0})
        assert probs == {"X": 0.3, "Y": 0.7}
