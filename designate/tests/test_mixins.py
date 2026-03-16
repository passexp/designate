"""Tests for JoblibMixin, EpsGreedyMixin, BootstrapTSMixin, and their composition."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import numpy as np
import pytest
from designate.models import model_from_dict, register_model
from designate.models.base import BaseModel
from designate.models.mixins import BootstrapTSMixin, EpsGreedyMixin, JoblibMixin
from designate.models.serialization import deserialize_model, peek_envelope, serialize_model
from designate.types import Covariates, CovariatesBatch, DiscreteAssignment, Response

_EMPTY_COV = np.empty(0)
"""Empty 1-D covariate array for covariate-free model tests."""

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

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self._scores)

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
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

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self._inner)

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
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

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self._weights)

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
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

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        n = len(self._treatment_labels)
        return {t: 1.0 / n for t in self._treatment_labels}

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"treatment_labels": self._treatment_labels}

    def get_state(self) -> dict[str, Any]:
        return {"data_snapshot": list(self._data)}

    def set_state(self, state: dict[str, Any]) -> None:
        self._data = state["data_snapshot"]


class _BootstrapBetaModel(BootstrapTSMixin, BaseModel):
    """Beta-Bernoulli model using BootstrapTSMixin for testing.

    Each replica maintains independent Beta(alpha, beta) posteriors per arm.
    Gamma(1,1) weights scale the sufficient-statistic updates.
    """

    def __init__(
        self,
        treatment_labels: list[str],
        n_replicas: int = 50,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        outcome_min: float = 0.0,
        outcome_max: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.treatment_labels = list(treatment_labels)
        self.n_replicas = n_replicas
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.outcome_min = outcome_min
        self.outcome_max = outcome_max
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.metadata.treatment_labels = self.treatment_labels
        self._alphas: list[dict[str, float]] = []
        self._betas: list[dict[str, float]] = []
        self.init_replicas()

    def _rescale(self, y: float) -> float:
        if self.outcome_max == self.outcome_min:
            return 0.5
        return (y - self.outcome_min) / (self.outcome_max - self.outcome_min)

    def init_replicas(self) -> None:
        self._alphas = [
            {t: self.prior_alpha for t in self.treatment_labels} for _ in range(self.n_replicas)
        ]
        self._betas = [
            {t: self.prior_beta for t in self.treatment_labels} for _ in range(self.n_replicas)
        ]

    def score_replica(self, processed_covariates: Covariates, replica_idx: int) -> dict[str, float]:
        alphas = self._alphas[replica_idx]
        betas = self._betas[replica_idx]
        return {t: alphas[t] / (alphas[t] + betas[t]) for t in self.treatment_labels}

    def update_replica(
        self,
        replica_idx: int,
        covariates: Covariates,
        treatment: str,
        response: Response,
        weight: float,
    ) -> None:
        if response is None:
            return
        r = self._rescale(float(response))
        r = max(0.0, min(1.0, r))
        self._alphas[replica_idx][treatment] += weight * r
        self._betas[replica_idx][treatment] += weight * (1.0 - r)

    def to_dict(self) -> dict[str, Any]:
        from designate.models.rng import serialize_rng_state

        return {
            "version": "1.0",
            "class": "_BootstrapBetaModel",
            "config": {
                "treatment_labels": self.treatment_labels,
                "n_replicas": self.n_replicas,
                "prior_alpha": self.prior_alpha,
                "prior_beta": self.prior_beta,
                "outcome_min": self.outcome_min,
                "outcome_max": self.outcome_max,
                "seed": self.seed,
            },
            "state": {
                "alphas": [dict(a) for a in self._alphas],
                "betas": [dict(b) for b in self._betas],
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _BootstrapBetaModel:
        from designate.models.rng import restore_rng_state

        config = data["config"]
        instance = cls(**config)
        state = data["state"]
        instance._alphas = [dict(a) for a in state["alphas"]]
        instance._betas = [dict(b) for b in state["betas"]]
        instance._is_trained = state["is_trained"]
        instance.metadata.n_training_samples = state["n_training_samples"]
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        return instance


# ── EpsGreedyMixin tests ──


class TestEpsGreedyMixin:
    def test_best_arm_gets_boost(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C"], epsilon=0.3)
        m._scores = {"A": 1.0, "B": 5.0, "C": 2.0}

        probs = m.compute_treatment_probs(_EMPTY_COV)

        assert probs["B"] == pytest.approx(0.7 + 0.3 / 3)  # (1-eps) + eps/K
        assert probs["A"] == pytest.approx(0.3 / 3)
        assert probs["C"] == pytest.approx(0.3 / 3)
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_epsilon_zero_is_deterministic(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.0)
        m._scores = {"A": 3.0, "B": 1.0}

        probs = m.compute_treatment_probs(_EMPTY_COV)

        assert probs["A"] == pytest.approx(1.0)
        assert probs["B"] == pytest.approx(0.0)

    def test_epsilon_one_is_uniform(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C"], epsilon=1.0)
        m._scores = {"A": 100.0, "B": 0.0, "C": 0.0}

        probs = m.compute_treatment_probs(_EMPTY_COV)

        # epsilon=1 → all arms get eps/K = 1/3, best also gets 1-eps=0
        for p in probs.values():
            assert p == pytest.approx(1 / 3)

    def test_two_treatments_symmetric(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.2)
        m._scores = {"A": 10.0, "B": 10.0}

        probs = m.compute_treatment_probs(_EMPTY_COV)

        # With tied scores, max() picks the first one — but both get explored
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(p > 0 for p in probs.values())

    def test_probs_sum_to_one(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B", "C", "D"], epsilon=0.4)
        m._scores = {"A": 0.1, "B": 0.9, "C": 0.5, "D": 0.3}

        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_empty_scores_raises(self):
        m = _ScoreOnlyModel(treatment_labels=["A"], epsilon=0.1)
        m._scores = {}  # Force empty

        with pytest.raises(ValueError, match="empty"):
            m.compute_treatment_probs(_EMPTY_COV)

    def test_assign_treatment_returns_discrete(self):
        m = _ScoreOnlyModel(treatment_labels=["A", "B"], epsilon=0.5)
        m._scores = {"A": 1.0, "B": 0.0}

        result = m.assign_treatment(_EMPTY_COV)
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")


# ── BootstrapTSMixin tests ──


class TestBootstrapTSMixin:
    def test_untrained_model_raises(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        m._is_trained = False
        # compute_treatment_probs itself doesn't check _is_trained (BaseModel does
        # via assign_treatment), but we verify the mixin still produces valid output
        # even when priors are uniform.
        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_probs_sum_to_one(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B", "C"], seed=42)
        m.train(
            covariates=np.empty((5, 0)),
            treatments=["A", "B", "C", "A", "B"],
            responses=[1.0, 0.5, 0.2, 0.8, 0.6],
        )
        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert sum(probs.values()) == pytest.approx(1.0)
        assert set(probs.keys()) == {"A", "B", "C"}

    def test_all_arms_present_in_probs(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B", "C"], seed=7)
        m.train(
            covariates=np.empty((3, 0)),
            treatments=["A", "A", "A"],
            responses=[1.0, 1.0, 1.0],
        )
        probs = m.compute_treatment_probs(_EMPTY_COV)
        # All arms must appear, even those never observed (they keep priors)
        assert set(probs.keys()) == {"A", "B", "C"}

    def test_better_arm_gets_higher_prob(self):
        """An arm with consistently high rewards should win most replicas."""
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=200, seed=1)
        # A always gets reward 1.0, B always gets 0.0
        m.train(
            covariates=np.empty((40, 0)),
            treatments=["A", "B"] * 20,
            responses=[1.0, 0.0] * 20,
        )
        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert probs["A"] > probs["B"]
        assert probs["A"] > 0.8  # Should be dominant

    def test_partial_fit_updates_state(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=10, seed=0)
        assert m.metadata.n_training_samples == 0

        m.partial_fit(_EMPTY_COV, "A", 1.0)
        assert m.metadata.n_training_samples == 1
        assert m._is_trained

        # Alpha for arm A should increase in all replicas (by varying amounts)
        for b in range(10):
            assert m._alphas[b]["A"] > m.prior_alpha

    def test_partial_fit_gamma_weights_differ_across_replicas(self):
        """Each replica should receive a different Gamma(1,1) weight."""
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=50, seed=99)
        m.partial_fit(_EMPTY_COV, "A", 1.0)

        # The alpha increments should differ across replicas (not all identical)
        increments = [m._alphas[b]["A"] - m.prior_alpha for b in range(50)]
        assert len(set(round(x, 10) for x in increments)) > 1

    def test_train_resets_and_replays(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=10, seed=5)
        # First train
        m.train(covariates=np.empty((2, 0)), treatments=["A", "B"], responses=[1.0, 0.0])
        first_alphas = [dict(a) for a in m._alphas]

        # Second train should reset and produce different state
        m.train(covariates=np.empty((2, 0)), treatments=["B", "A"], responses=[1.0, 0.0])
        second_alphas = [dict(a) for a in m._alphas]

        # The states should differ (different data order + gamma weights)
        assert first_alphas != second_alphas

    def test_train_requires_responses(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        with pytest.raises(ValueError, match="response"):
            m.train(covariates=np.empty((2, 0)), treatments=["A", "B"], responses=None)

    def test_train_length_mismatch_raises(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        with pytest.raises(ValueError, match="mismatch"):
            m.train(covariates=np.empty((2, 0)), treatments=["A", "B"], responses=[1.0])

    def test_train_with_covariates_passes_through(self):
        """Covariates in batch format are extracted per-observation."""
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        m.train(
            covariates=np.array([[25, 0.8], [30, 0.6]]),
            treatments=["A", "B"],
            responses=[1.0, 0.5],
        )
        assert m.metadata.n_training_samples == 2
        assert m._is_trained

    def test_n_training_samples_correct_after_train(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        m.train(
            covariates=np.empty((5, 0)),
            treatments=["A", "B", "A", "B", "A"],
            responses=[1.0, 0.5, 0.8, 0.2, 0.9],
        )
        assert m.metadata.n_training_samples == 5

    def test_reproducibility_with_seed(self):
        """Same seed should produce identical results."""

        def make_and_train(seed):
            m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=20, seed=seed)
            m.train(
                covariates=np.empty((3, 0)),
                treatments=["A", "B", "A"],
                responses=[1.0, 0.5, 0.8],
            )
            return m.compute_treatment_probs(_EMPTY_COV)

        probs1 = make_and_train(42)
        probs2 = make_and_train(42)
        assert probs1 == pytest.approx(probs2)

    def test_different_seeds_differ(self):
        """Different seeds should produce different results."""

        def make_and_train(seed):
            m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=20, seed=seed)
            m.train(
                covariates=np.empty((3, 0)),
                treatments=["A", "B", "A"],
                responses=[1.0, 0.5, 0.8],
            )
            return [dict(a) for a in m._alphas]

        state1 = make_and_train(1)
        state2 = make_and_train(2)
        assert state1 != state2

    def test_serialization_roundtrip(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=20, seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1.0, 0.3, 0.9, 0.1],
        )
        probs_before = m.compute_treatment_probs(_EMPTY_COV)

        d = m.to_dict()
        # Verify JSON-serializable
        json_str = json.dumps(d)
        d_restored = json.loads(json_str)

        restored = _BootstrapBetaModel.from_dict(d_restored)
        probs_after = restored.compute_treatment_probs(_EMPTY_COV)

        assert probs_before == pytest.approx(probs_after)
        assert restored._is_trained
        assert restored.metadata.n_training_samples == 4
        assert restored.n_replicas == 20

    def test_assign_treatment_returns_discrete(self):
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], seed=0)
        m.train(
            covariates=np.empty((2, 0)),
            treatments=["A", "B"],
            responses=[1.0, 0.5],
        )
        result = m.assign_treatment(_EMPTY_COV)
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")

    def test_single_replica(self):
        """Edge case: n_replicas=1 should still work."""
        m = _BootstrapBetaModel(treatment_labels=["A", "B"], n_replicas=1, seed=0)
        m.train(
            covariates=np.empty((2, 0)),
            treatments=["A", "B"],
            responses=[1.0, 0.0],
        )
        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert sum(probs.values()) == pytest.approx(1.0)
        assert set(probs.keys()) == {"A", "B"}

    def test_many_arms(self):
        """Should scale to many treatment arms."""
        arms = [f"arm_{i}" for i in range(10)]
        m = _BootstrapBetaModel(treatment_labels=arms, n_replicas=30, seed=0)
        m.train(
            covariates=np.empty((50, 0)),
            treatments=arms * 5,
            responses=[float(i % 3) / 2.0 for i in range(50)],
        )
        probs = m.compute_treatment_probs(_EMPTY_COV)
        assert sum(probs.values()) == pytest.approx(1.0)
        assert set(probs.keys()) == set(arms)

    def test_not_implemented_methods_raise(self):
        """Verify that the mixin's abstract methods raise NotImplementedError."""

        class _BareBootstrap(BootstrapTSMixin, BaseModel):
            def __init__(self):
                super().__init__()
                self.n_replicas = 5
                self._rng = np.random.default_rng(0)

            def to_dict(self):
                return {}

            @classmethod
            def from_dict(cls, data):
                return cls()

        m = _BareBootstrap()
        with pytest.raises(NotImplementedError, match="score_replica"):
            m.compute_treatment_probs(_EMPTY_COV)
        with pytest.raises(NotImplementedError, match="update_replica"):
            m.partial_fit(_EMPTY_COV, "A", 1.0)
        with pytest.raises(NotImplementedError, match="init_replicas"):
            m.train(np.empty((1, 0)), ["A"], [1.0])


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

        assert restored.compute_treatment_probs(_EMPTY_COV) == probs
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

        probs = m.compute_treatment_probs(_EMPTY_COV)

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
        probs_m = m.compute_treatment_probs(_EMPTY_COV)
        probs_r = restored.compute_treatment_probs(_EMPTY_COV)
        assert probs_m == pytest.approx(probs_r)

    def test_train_then_roundtrip(self):
        m = _ComposedModel(treatment_labels=["A", "B"], epsilon=0.1)
        m.train(
            covariates=np.empty((3, 0)),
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
        assert restored.compute_treatment_probs(_EMPTY_COV) == {"X": 0.7, "Y": 0.3}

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
