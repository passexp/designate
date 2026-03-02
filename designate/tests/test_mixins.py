"""Tests for JoblibMixin, EpsGreedyMixin, and their composition."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pytest
from designate.models import model_from_dict, register_model
from designate.models.base import BaseModel
from designate.models.mixins import EpsGreedyMixin, JoblibMixin
from designate.models.serialization import deserialize_model, peek_envelope, serialize_model
from designate.types import DiscreteAssignment

joblib = pytest.importorskip("joblib")


# ── Test fixtures: concrete models built from mixins ──


class _ScoreOnlyModel(EpsGreedyMixin, BaseModel):
    """Minimal model that uses EpsGreedyMixin only (JSON serialization)."""

    def __init__(self, treatment_labels: list[str], epsilon: float = 0.1):
        super().__init__()
        self.epsilon = epsilon
        self.metadata.treatment_labels = list(treatment_labels)
        self._scores: dict[str, float] = {t: 0.0 for t in treatment_labels}
        self._is_trained = True

    def score_treatments(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        return dict(self._scores)

    def train(self, covariates, treatments, responses=None, **kwargs):
        self._is_trained = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "class": "_ScoreOnlyModel",
            "config": {
                "treatment_labels": self.metadata.treatment_labels,
                "epsilon": self.epsilon,
            },
            "state": {"scores": self._scores},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _ScoreOnlyModel:
        config = data["config"]
        instance = cls(**config)
        instance._scores = data.get("state", {}).get("scores", instance._scores)
        return instance


class _JoblibOnlyModel(JoblibMixin, BaseModel):
    """Minimal model that uses JoblibMixin only (provides its own compute_treatment_probs)."""

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("_inner",)

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        probs: dict[str, float] | None = None,
    ):
        super().__init__()
        self._treatment_labels = list(treatment_labels or [])
        self.metadata.treatment_labels = self._treatment_labels
        n = len(self._treatment_labels)
        self._inner = probs or {t: 1.0 / n for t in self._treatment_labels}
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        return dict(self._inner)

    def train(self, covariates, treatments, responses=None, **kwargs):
        raise NotImplementedError("Pre-trained model")

    def get_config(self) -> dict[str, Any]:
        return {"treatment_labels": self._treatment_labels}


class _ComposedModel(JoblibMixin, EpsGreedyMixin, BaseModel):
    """Full composition: JoblibMixin for serialization, EpsGreedyMixin for exploration."""

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("_weights",)

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        epsilon: float = 0.1,
    ):
        super().__init__()
        self.epsilon = epsilon
        self._treatment_labels = list(treatment_labels or [])
        self.metadata.treatment_labels = self._treatment_labels
        # Simple linear weights per treatment — the "model"
        self._weights: dict[str, float] = {t: 0.0 for t in self._treatment_labels}

    def score_treatments(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        return dict(self._weights)

    def train(self, covariates, treatments, responses=None, **kwargs):
        if responses is None:
            raise ValueError("requires responses")
        for t, r in zip(treatments, responses, strict=True):
            self._weights[t] = self._weights.get(t, 0.0) + r
        self._is_trained = True
        self.metadata.n_training_samples = len(treatments)

    def get_config(self) -> dict[str, Any]:
        return {
            "treatment_labels": self._treatment_labels,
            "epsilon": self.epsilon,
        }


class _CustomStateModel(JoblibMixin, BaseModel):
    """Model with custom get_state/set_state overrides."""

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ()  # Not used

    def __init__(self, treatment_labels: list[str] | None = None):
        super().__init__()
        self._treatment_labels = list(treatment_labels or [])
        self.metadata.treatment_labels = self._treatment_labels
        self._data: list[float] = []
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        n = len(self._treatment_labels)
        return {t: 1.0 / n for t in self._treatment_labels}

    def train(self, covariates, treatments, responses=None, **kwargs):
        pass

    def get_config(self) -> dict[str, Any]:
        return {"treatment_labels": self._treatment_labels}

    def get_state(self) -> dict[str, Any]:
        return {"data_snapshot": list(self._data)}

    def set_state(self, state: dict[str, Any]) -> None:
        self._data = state["data_snapshot"]


# ── EpsGreedyMixin tests ──


class TestEpsGreedyMixin:
    def test_best_arm_gets_boost(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C"], epsilon=0.3)
        m._scores = {"A": 1.0, "B": 5.0, "C": 2.0}

        probs = m.compute_treatment_probs({})

        assert probs["B"] == pytest.approx(0.7 + 0.3 / 3)  # (1-eps) + eps/K
        assert probs["A"] == pytest.approx(0.3 / 3)
        assert probs["C"] == pytest.approx(0.3 / 3)
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_epsilon_zero_is_deterministic(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.0)
        m._scores = {"A": 3.0, "B": 1.0}

        probs = m.compute_treatment_probs({})

        assert probs["A"] == pytest.approx(1.0)
        assert probs["B"] == pytest.approx(0.0)

    def test_epsilon_one_is_uniform(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C"], epsilon=1.0)
        m._scores = {"A": 100.0, "B": 0.0, "C": 0.0}

        probs = m.compute_treatment_probs({})

        # epsilon=1 → all arms get eps/K = 1/3, best also gets 1-eps=0
        for p in probs.values():
            assert p == pytest.approx(1 / 3)

    def test_two_treatments_symmetric(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.2)
        m._scores = {"A": 10.0, "B": 10.0}

        probs = m.compute_treatment_probs({})

        # With tied scores, max() picks the first one — but both get explored
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(p > 0 for p in probs.values())

    def test_probs_sum_to_one(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C", "D"], epsilon=0.4)
        m._scores = {"A": 0.1, "B": 0.9, "C": 0.5, "D": 0.3}

        probs = m.compute_treatment_probs({})
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_empty_scores_raises(self):
        m = _ScoreOnlyModel(treatment_labels=["A"], epsilon=0.1)
        m._scores = {}  # Force empty

        with pytest.raises(ValueError, match="empty"):
            m.compute_treatment_probs({})

    def test_assign_treatment_returns_discrete(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.5)
        m._scores = {"A": 1.0, "B": 0.0}

        result = m.assign_treatment({})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")


# ── JoblibMixin tests ──


class TestJoblibMixin:
    def test_to_dict_format(self):
        m = _JoblibOnlyModel(treatment_labels=["A", "B"])

        d = m.to_dict()

        assert d["version"] == "1.0"
        assert d["class"] == "_JoblibOnlyModel"
        assert d["format"] == "joblib"
        assert d["config"]["treatment_labels"] == ["A", "B"]
        assert isinstance(d["payload"], str)  # base64 string
        assert d["state"]["is_trained"] is True

    def test_roundtrip_from_dict(self):
        probs = {"A": 0.6, "B": 0.4}
        original = _JoblibOnlyModel(treatment_labels=["A", "B"], probs=probs)

        d = original.to_dict()
        restored = _JoblibOnlyModel.from_dict(d)

        assert restored.compute_treatment_probs({}) == probs
        assert restored.is_trained()

    def test_metadata_preserved(self):
        m = _JoblibOnlyModel(treatment_labels=["A", "B"])
        m.metadata.n_training_samples = 42

        d = m.to_dict()
        restored = _JoblibOnlyModel.from_dict(d)

        assert restored.metadata.n_training_samples == 42

    def test_custom_get_set_state(self):
        m = _CustomStateModel(treatment_labels=["A", "B"])
        m._data = [1.0, 2.0, 3.0]

        d = m.to_dict()
        restored = _CustomStateModel.from_dict(d)

        assert restored._data == [1.0, 2.0, 3.0]

    def test_get_config_not_implemented_raises(self):
        class _BadModel(JoblibMixin, BaseModel):
            _joblib_state_attributes: ClassVar[tuple[str, ...]] = ()

            def compute_treatment_probs(self, processed_covariates):
                return {}

            def train(self, covariates, treatments, responses=None, **kwargs):
                pass

        m = _BadModel()
        with pytest.raises(NotImplementedError, match="get_config"):
            m.to_dict()

    def test_from_dict_warns_about_pickle(self):
        m = _JoblibOnlyModel(treatment_labels=["A", "B"])
        d = m.to_dict()

        with pytest.warns(match="pickle"):
            _JoblibOnlyModel.from_dict(d)


# ── Composition tests (JoblibMixin + EpsGreedyMixin) ──


class TestComposedModel:
    def test_mro(self):
        """JoblibMixin should come before EpsGreedyMixin in MRO."""
        mro_names = [c.__name__ for c in _ComposedModel.__mro__]
        assert mro_names.index("JoblibMixin") < mro_names.index("EpsGreedyMixin")
        assert mro_names.index("EpsGreedyMixin") < mro_names.index("BaseModel")

    def test_compute_treatment_probs_uses_epsgreedy(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.2)
        m._weights = {"A": 10.0, "B": 1.0}

        probs = m.compute_treatment_probs({})

        assert probs["A"] > probs["B"]
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_to_dict_uses_joblib(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.3)
        d = m.to_dict()

        assert d["format"] == "joblib"
        assert d["class"] == "_ComposedModel"
        assert isinstance(d["payload"], str)

    def test_full_roundtrip(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.2)
        m._weights = {"A": 5.0, "B": 1.0}
        m._is_trained = True
        m.metadata.n_training_samples = 10

        d = m.to_dict()
        restored = _ComposedModel.from_dict(d)

        assert restored._weights == {"A": 5.0, "B": 1.0}
        assert restored.epsilon == 0.2
        assert restored.is_trained()
        assert restored.metadata.n_training_samples == 10

        # Same treatment probs
        assert m.compute_treatment_probs({}) == pytest.approx(restored.compute_treatment_probs({}))

    def test_train_then_roundtrip(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.1)
        m.train(
            covariates={},
            treatments=["A", "B", "A"],
            responses=[1.0, 0.5, 0.8],
        )
        assert m.is_trained()

        d = m.to_dict()
        restored = _ComposedModel.from_dict(d)

        assert restored._weights == pytest.approx(m._weights)
        assert restored.metadata.n_training_samples == 3


# ── Envelope integration tests ──


class TestEnvelopeIntegration:
    def test_serialize_deserialize_joblib_mixin(self):
        m = _JoblibOnlyModel(treatment_labels=["X", "Y"], probs={"X": 0.7, "Y": 0.3})

        # Need to register for deserialization
        register_model("_joblib_only_test", _JoblibOnlyModel)  # type: ignore[arg-type]

        data = serialize_model(m)
        envelope = json.loads(data)

        assert envelope["format_version"] == "1.0"
        assert envelope["format"] == "joblib"
        assert envelope["class"] == "_JoblibOnlyModel"
        assert isinstance(envelope["payload"], str)
        assert envelope["config"]["treatment_labels"] == ["X", "Y"]
        assert envelope["state"]["is_trained"] is True

        restored = deserialize_model(data)
        assert isinstance(restored, _JoblibOnlyModel)
        assert restored.compute_treatment_probs({}) == {"X": 0.7, "Y": 0.3}

    def test_serialize_deserialize_composed(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.15)
        m._weights = {"A": 3.0, "B": 1.0}
        m._is_trained = True

        register_model("_composed_test", _ComposedModel)  # type: ignore[arg-type]

        data = serialize_model(m)
        restored = deserialize_model(data)

        assert isinstance(restored, _ComposedModel)
        assert restored._weights == {"A": 3.0, "B": 1.0}
        assert restored.epsilon == 0.15

    def test_peek_envelope_joblib_mixin(self):
        m = _JoblibOnlyModel(treatment_labels=["A", "B"])
        register_model("_joblib_peek_test", _JoblibOnlyModel)  # type: ignore[arg-type]

        data = serialize_model(m)
        meta = peek_envelope(data)

        assert meta["format"] == "joblib"
        assert meta["class"] == "_JoblibOnlyModel"

    def test_backward_compat_no_state_key(self):
        """Envelopes without a 'state' key should still deserialize correctly."""
        m = _JoblibOnlyModel(treatment_labels=["A", "B"])
        register_model("_compat_test", _JoblibOnlyModel)  # type: ignore[arg-type]

        data = serialize_model(m)
        envelope = json.loads(data)

        # Remove the state key to simulate an old envelope
        envelope.pop("state", None)
        old_data = json.dumps(envelope).encode()

        restored = deserialize_model(old_data)
        assert isinstance(restored, _JoblibOnlyModel)
        assert restored.is_trained()  # Defaults to True when state key missing


# ── Registry integration tests ──


class TestRegistryIntegration:
    def test_register_and_dispatch(self):
        register_model("_dispatch_test", _ComposedModel)  # type: ignore[arg-type]

        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.5)
        m._weights = {"A": 2.0, "B": 1.0}
        m._is_trained = True

        d = m.to_dict()
        restored = model_from_dict(d)

        assert isinstance(restored, _ComposedModel)
        assert restored._weights == {"A": 2.0, "B": 1.0}
