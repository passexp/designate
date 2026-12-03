"""Tests for EpsGreedyMixin, BootstrapTSMixin, JoblibMixin, and their composition."""

from __future__ import annotations

from typing import Any, ClassVar, cast

import numpy as np
import pytest
from designate.models import (
    BootstrapTSMixin,
    BootstrapTSParams,
    EpsGreedyMixin,
    EpsGreedyParams,
    IncrementalModel,
    JoblibMixin,
    OutcomeModel,
    deserialize_model,
    register_model,
    serialize_model,
)
from designate.types import Covariates, Observation

joblib = pytest.importorskip("joblib")

X0 = np.empty(0)


def _obs(treatment: str, response: Any) -> Observation:
    return Observation(covariates=X0, treatment=treatment, response=response)


# ── Concrete models built from mixins ──


class _Scores(EpsGreedyMixin, IncrementalModel):
    """Epsilon-greedy over running mean reward, JSON state."""

    def _reset(self) -> None:
        self.totals = {t: 0.0 for t in self.treatment_labels}

    def _update(self, observation: Observation) -> None:
        assert observation.response is not None
        self.totals[observation.treatment] += float(observation.response)

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self.totals)

    def _get_state(self) -> dict[str, Any]:
        return {"totals": self.totals}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.totals = dict(state["totals"])


class _Inner:
    """A non-JSON object standing in for e.g. an sklearn estimator."""

    def __init__(self) -> None:
        self.weights: dict[str, float] = {}


class _Composed(JoblibMixin, EpsGreedyMixin, OutcomeModel):
    """Joblib state + epsilon-greedy exploration + batch training."""

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("inner",)

    def _reset(self) -> None:
        self.inner = _Inner()

    def train(self, observations: Any) -> None:
        self._reset()
        for obs in observations:
            self.inner.weights[obs.treatment] = self.inner.weights.get(obs.treatment, 0.0) + float(
                obs.response
            )

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        return {t: self.inner.weights.get(t, 0.0) for t in self.treatment_labels}


class _BetaParams(BootstrapTSParams):
    prior_alpha: float = 1.0
    prior_beta: float = 1.0


class _BootstrapBeta(BootstrapTSMixin):
    """Beta-Bernoulli posteriors per replica, updated with bootstrap weights."""

    Params = _BetaParams

    @property
    def params(self) -> _BetaParams:
        return cast(_BetaParams, self._params)

    def init_replicas(self) -> None:
        shape = (self.n_replicas, len(self.treatment_labels))
        self.a = np.full(shape, self.params.prior_alpha)
        self.b = np.full(shape, self.params.prior_beta)

    def update_replica(self, replica_idx: int, observation: Observation, weight: float) -> None:
        j = self._label_index(observation.treatment)
        assert observation.response is not None
        r = float(observation.response)
        self.a[replica_idx, j] += weight * r
        self.b[replica_idx, j] += weight * (1.0 - r)

    def score_replica(self, processed_covariates: Covariates, replica_idx: int) -> dict[str, float]:
        means = self.a[replica_idx] / (self.a[replica_idx] + self.b[replica_idx])
        return dict(zip(self.treatment_labels, means.tolist(), strict=True))

    def _get_state(self) -> dict[str, Any]:
        return {"a": self.a.tolist(), "b": self.b.tolist()}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.a = np.array(state["a"])
        self.b = np.array(state["b"])


for _name, _cls in [("_scores", _Scores), ("_composed", _Composed), ("_boot", _BootstrapBeta)]:
    register_model(_name, _cls)


# ── EpsGreedyMixin ──


class TestEpsGreedy:
    def test_probabilities(self):
        m = _Scores(["A", "B", "C"], epsilon=0.3)
        m.partial_fit(_obs("B", 1.0))
        assert m.compute_treatment_probs(X0) == pytest.approx({"A": 0.1, "B": 0.8, "C": 0.1})

    def test_epsilon_one_is_uniform(self):
        m = _Scores(["A", "B"], epsilon=1.0)
        m.partial_fit(_obs("A", 5.0))
        assert m.compute_treatment_probs(X0) == pytest.approx({"A": 0.5, "B": 0.5})

    def test_epsilon_validated(self):
        with pytest.raises(ValueError):
            _Scores(["A", "B"], epsilon=1.5)

    def test_params_base(self):
        assert issubclass(_Scores.Params, EpsGreedyParams)


# ── BootstrapTSMixin ──


class TestBootstrapTS:
    def test_equal_priors_split_ties_uniformly(self):
        """With no data every replica ties; ties must not all go to the first arm."""
        m = _BootstrapBeta(["A", "B", "C"], n_replicas=3000, seed=0)
        probs = m.compute_treatment_probs(X0)
        for p in probs.values():
            assert p == pytest.approx(1 / 3, abs=0.04)

    def test_learns_better_arm(self):
        m = _BootstrapBeta(["A", "B"], n_replicas=200, seed=0)
        m.train([_obs("A", 1.0)] * 30 + [_obs("B", 0.0)] * 30)
        assert m.compute_treatment_probs(X0)["A"] > 0.9
        assert m.metadata.n_training_samples == 60

    def test_rejects_unknown_arm(self):
        with pytest.raises(ValueError, match="Unknown treatment"):
            _BootstrapBeta(["A", "B"], n_replicas=5).partial_fit(_obs("Z", 1.0))

    def test_is_incremental(self):
        assert isinstance(_BootstrapBeta(["A", "B"], n_replicas=5), IncrementalModel)

    def test_roundtrip(self):
        m = _BootstrapBeta(["A", "B"], n_replicas=20, seed=4)
        m.train([_obs("A", 1.0), _obs("B", 0.0)])
        restored = deserialize_model(serialize_model(m))
        assert restored.compute_treatment_probs(X0) == m.compute_treatment_probs(X0)


# ── JoblibMixin ──


class TestJoblib:
    def test_roundtrip_non_json_state(self):
        m = _Composed(["A", "B"], epsilon=0.2, seed=1)
        m.train([_obs("A", 1.0), _obs("A", 1.0), _obs("B", 0.5)])
        with pytest.warns(UserWarning, match="pickle"):
            restored = deserialize_model(serialize_model(m))
        assert isinstance(restored, _Composed)
        assert isinstance(restored.inner, _Inner)
        assert restored.inner.weights == {"A": 2.0, "B": 0.5}
        assert restored.compute_treatment_probs(X0) == pytest.approx({"A": 0.9, "B": 0.1})

    def test_state_is_embedded_as_base64(self):
        m = _Composed(["A", "B"])
        state = m.to_dict()["state"]
        assert set(state) == {"joblib"}
        assert isinstance(state["joblib"], str)
