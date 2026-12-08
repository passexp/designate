"""Tests for the model registry, the base-class contract, and every built-in model."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from designate.models import (
    AssignmentTimeModel,
    BaseModel,
    BWDModel,
    ContextFreeModel,
    DoubleThompsonSamplingModel,
    FixedProbabilityModel,
    IncrementalModel,
    LinearThompsonSamplingModel,
    ModelParams,
    ModelType,
    OutcomeModel,
    StaticModel,
    ThompsonSamplingModel,
    TsallisInfModel,
    deserialize_model,
    get_model_class,
    model_from_dict,
    register_model,
    serialize_model,
    validate_probabilities,
)
from designate.models.bwd_model import _Walker
from designate.types import AssignmentResult, DiscreteAssignment, Observation, PairAssignment

X0 = np.array([])


def _label(result: AssignmentResult) -> str:
    assert isinstance(result, DiscreteAssignment)
    return result.label


def _obs(
    treatment: str,
    response: Any = None,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    p: float | None = None,
) -> Observation:
    return Observation(
        covariates=X0 if x is None else np.asarray(x, float),
        treatment=treatment,
        response=response,
        propensity=p,
    )


# ── Registry ──


class TestRegistry:
    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            (ModelType.FIXED_PROBABILITY, FixedProbabilityModel),
            (ModelType.THOMPSON_SAMPLING, ThompsonSamplingModel),
            (ModelType.DOUBLE_THOMPSON_SAMPLING, DoubleThompsonSamplingModel),
            (ModelType.BWD, BWDModel),
            (ModelType.TSALLIS_INF, TsallisInfModel),
            (ModelType.LINEAR_THOMPSON_SAMPLING, LinearThompsonSamplingModel),
        ],
    )
    def test_lookup(self, name, cls):
        assert get_model_class(name) is cls

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="Unknown model type"):
            get_model_class("nonexistent")

    def test_register_custom(self):
        class ConstantModel(StaticModel):
            def _reset(self):
                pass

            def compute_treatment_probs(self, processed_covariates):
                return {t: 1.0 / len(self.treatment_labels) for t in self.treatment_labels}

        register_model("constant_test", ConstantModel)
        assert get_model_class("constant_test") is ConstantModel
        restored = model_from_dict(ConstantModel(["A", "B"]).to_dict())
        assert isinstance(restored, ConstantModel)

    def test_model_from_dict_unknown_class_raises(self):
        with pytest.raises(KeyError, match="Unknown model class"):
            model_from_dict({"class": "NonexistentModel"})


# ── Base-class contract ──

MODELS: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (FixedProbabilityModel, {}),
    (ThompsonSamplingModel, {}),
    (DoubleThompsonSamplingModel, {"n_mc": 200}),
    (BWDModel, {"D": 2}),
    (TsallisInfModel, {}),
    (LinearThompsonSamplingModel, {"D": 2, "n_mc": 200}),
]
IDS = ["fixed", "thompson", "dts", "bwd", "tsallis", "linear_ts"]


def _exercise(model: BaseModel, rng: np.random.Generator, n: int = 12) -> None:
    """Drive *model* through assignments and (where applicable) updates."""
    history = []
    for _ in range(n):
        x = rng.standard_normal(getattr(model, "D", 0))
        result = model.assign_treatment(x)
        label = result.to_label()
        assert model.last_assignment_probs is not None
        p = model.last_assignment_probs[label]
        if isinstance(result, PairAssignment):
            response: Any = result.first
        else:
            response = float(rng.random() < 0.5)
        history.append(_obs(label, response, x=x, p=p))
    if isinstance(model, IncrementalModel):
        for obs in history:
            model.partial_fit(obs)


class TestBaseContract:
    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_exactly_one_base_type(self, cls, kwargs):
        bases = [issubclass(cls, b) for b in (StaticModel, AssignmentTimeModel, OutcomeModel)]
        assert sum(bases) == 1

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_probs_are_a_distribution(self, cls, kwargs):
        m = cls(["A", "B", "C"], seed=0, **kwargs)
        validate_probabilities(m.compute_treatment_probs(np.zeros(kwargs.get("D", 0))))

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_roundtrip_reproduces_future_behaviour(self, cls, kwargs):
        m = cls(["A", "B", "C"], seed=7, **kwargs)
        _exercise(m, np.random.default_rng(0))
        restored = deserialize_model(serialize_model(m))
        assert type(restored) is cls
        assert restored.metadata == m.metadata
        x = np.ones(kwargs.get("D", 0))
        assert restored.compute_treatment_probs(x) == m.compute_treatment_probs(x)
        assert restored.assign_treatment(x) == m.assign_treatment(x)

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_to_dict_is_json(self, cls, kwargs):
        m = cls(["A", "B"], seed=1, **kwargs)
        _exercise(m, np.random.default_rng(1), n=4)
        assert json.loads(json.dumps(m.to_dict())) == m.to_dict()

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_same_seed_same_assignments(self, cls, kwargs):
        a, b = cls(["A", "B", "C"], seed=3, **kwargs), cls(["A", "B", "C"], seed=3, **kwargs)
        x = np.ones(kwargs.get("D", 0))
        assert [a.assign_treatment(x) for _ in range(5)] == [
            b.assign_treatment(x) for _ in range(5)
        ]

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_keyed_assignment_is_independent_of_history(self, cls, kwargs):
        """Same state, covariates and key → same assignment and probabilities,
        whatever was assigned before and across a save/load."""
        x = np.ones(kwargs.get("D", 0))
        a = cls(["A", "B", "C"], seed=5, **kwargs)
        b = deserialize_model(serialize_model(a))
        for i in range(7):
            a.compute_treatment_probs(x)  # advance a's own generator
            if not isinstance(a, AssignmentTimeModel):  # BWD assignments change state
                a.assign(x, key=f"other{i}")
        ra, rb = a.assign(x, key="p1"), b.assign(x, key="p1")
        if not isinstance(a, AssignmentTimeModel):
            assert ra == rb
            assert a.last_assignment_probs == b.last_assignment_probs

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_keyed_assignment_leaves_model_generator(self, cls, kwargs):
        m = cls(["A", "B", "C"], seed=5, **kwargs)
        before = m.to_dict()["rng_state"]
        m.assign(np.ones(kwargs.get("D", 0)), key="p1")
        assert m.to_dict()["rng_state"] == before

    def test_keys_give_different_draws(self):
        m = FixedProbabilityModel(["A", "B"], seed=0)
        labels = {m.assign(np.zeros(0), key=f"p{i}").to_label() for i in range(50)}
        assert labels == {"A", "B"}

    def test_seed_is_always_fixed(self):
        m = ThompsonSamplingModel(["A", "B"])
        assert isinstance(m.seed, int)
        assert deserialize_model(serialize_model(m)).seed == m.seed

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_labels_are_copied(self, cls, kwargs):
        labels = ["A", "B"]
        m = cls(labels, **kwargs)
        m.treatment_labels.append("Z")
        assert labels == ["A", "B"]

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_unknown_hyperparameter_rejected(self, cls, kwargs):
        with pytest.raises(ValueError, match="Extra inputs"):
            cls(["A", "B"], not_a_param=1, **kwargs)

    def test_duplicate_labels_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            ThompsonSamplingModel(["A", "A"])

    def test_wrong_class_rejected(self):
        with pytest.raises(ValueError, match="Cannot deserialize"):
            BWDModel.from_dict({**ThompsonSamplingModel(["A", "B"]).to_dict()})

    def test_wrong_format_version_rejected(self):
        d = ThompsonSamplingModel(["A", "B"]).to_dict()
        d["format_version"] = 1
        with pytest.raises(ValueError, match="format version"):
            ThompsonSamplingModel.from_dict(d)

    @pytest.mark.parametrize(("cls", "kwargs"), MODELS, ids=IDS)
    def test_readers_before_policy_versions_refuse_new_policies(self, cls, kwargs):
        # designate-core 0.1.0 accepts only format_version 2 and ignores
        # policy_version, so a later policy must use another format.
        d = cls(["A", "B"], **kwargs).to_dict()
        assert d["policy_version"] == cls.policy_version
        assert (d["format_version"] == 2) is (cls.policy_version == 1)
        assert cls.from_dict(json.loads(json.dumps(d))).stored_policy_version == cls.policy_version

    def test_incomplete_subclass_cannot_instantiate(self):
        class Incomplete(IncrementalModel):
            def _reset(self):
                pass

            def compute_treatment_probs(self, processed_covariates):
                return {}

        with pytest.raises(TypeError, match="abstract"):
            Incomplete(["A", "B"])  # ty: ignore[abstract-class-instantiation]  (the point of the test)

    def test_partial_fit_requires_response(self):
        with pytest.raises(ValueError, match="requires a response"):
            ThompsonSamplingModel(["A", "B"]).partial_fit(_obs("A"))

    def test_unknown_treatment_rejected(self):
        with pytest.raises(ValueError, match="Unknown treatment"):
            ThompsonSamplingModel(["A", "B"]).partial_fit(_obs("C", 1.0))

    def test_validate_probabilities(self):
        validate_probabilities({"A": 0.5, "B": 0.5})
        with pytest.raises(ValueError, match="sum to"):
            validate_probabilities({"A": 0.5, "B": 0.6})
        with pytest.raises(ValueError, match="Invalid probability"):
            validate_probabilities({"A": -0.1, "B": 1.1})

    def test_params_class_is_a_model_params(self):
        for cls, _ in MODELS:
            assert issubclass(cls.Params, ModelParams)


# ── FixedProbabilityModel ──


class TestFixedProbabilityModel:
    def test_uniform_by_default(self):
        m = FixedProbabilityModel(["A", "B"])
        assert m.compute_treatment_probs(X0) == pytest.approx({"A": 0.5, "B": 0.5})

    def test_custom_probs(self):
        m = FixedProbabilityModel(["A", "B"], treatment_probs={"A": 0.7, "B": 0.3})
        assert m.compute_treatment_probs(X0) == pytest.approx({"A": 0.7, "B": 0.3})

    def test_mismatched_probs_raises(self):
        with pytest.raises(ValueError, match="must match"):
            FixedProbabilityModel(["A", "B"], treatment_probs={"A": 0.5, "C": 0.5})

    def test_seeded(self):
        a = FixedProbabilityModel(["A", "B"], seed=5)
        b = FixedProbabilityModel(["A", "B"], seed=5)
        assert [a.assign_treatment(X0) for _ in range(20)] == [
            b.assign_treatment(X0) for _ in range(20)
        ]

    def test_is_static(self):
        assert not hasattr(FixedProbabilityModel(["A", "B"]), "partial_fit")


# ── ThompsonSamplingModel ──


class TestThompsonSamplingModel:
    def test_binary_updates(self):
        m = ThompsonSamplingModel(["A", "B"])
        m.train([_obs("A", 1), _obs("A", 0), _obs("B", 1)])
        assert m.alphas == {"A": 2.0, "B": 2.0}
        assert m.betas == {"A": 2.0, "B": 1.0}
        assert m.metadata.n_training_samples == 3

    def test_boolean_response(self):
        m = ThompsonSamplingModel(["A", "B"])
        m.partial_fit(_obs("A", True))
        assert m.alphas["A"] == 2.0

    def test_continuous_rescaling(self):
        m = ThompsonSamplingModel(["A", "B"], outcome_min=0.0, outcome_max=10.0)
        m.partial_fit(_obs("A", 7.5))
        assert m.alphas["A"] == pytest.approx(1.75)
        assert m.betas["A"] == pytest.approx(1.25)

    def test_train_resets(self):
        m = ThompsonSamplingModel(["A", "B"])
        m.train([_obs("A", 1)])
        m.train([_obs("B", 1)])
        assert m.alphas == {"A": 1.0, "B": 2.0}

    def test_dominant_arm_gets_higher_prob(self):
        m = ThompsonSamplingModel(["A", "B"], seed=0)
        m.train([_obs("A", 1)] * 30 + [_obs("B", 0)] * 30)
        probs = m.compute_treatment_probs(X0)
        assert probs["A"] > 0.95

    def test_compute_probs_is_pure(self):
        m = ThompsonSamplingModel(["A", "B"], seed=0)
        m.train([_obs("A", 1)])
        before = m._get_state()
        m.compute_treatment_probs(X0)
        assert m._get_state() == before

    def test_probabilities_have_n_mc_resolution(self):
        m = ThompsonSamplingModel(["A", "B"], seed=0, n_mc=400)
        m.train([_obs("A", 1)] * 3 + [_obs("B", 1)] * 2)
        probs = m.compute_treatment_probs(X0)
        assert all(math.isclose(p * 400, round(p * 400)) for p in probs.values())


# ── Per-version precomputation ──

CONTEXT_FREE = [
    (ThompsonSamplingModel, {"n_mc": 2000}, [_obs("A", 1), _obs("B", 0), _obs("A", 1)]),
    (DoubleThompsonSamplingModel, {"n_mc": 200}, [_obs("A,B", "A"), _obs("B,C", "C")]),
    (TsallisInfModel, {}, [_obs("A", 1, p=0.5), _obs("B", 0, p=0.25)]),
    (FixedProbabilityModel, {"treatment_probs": {"A": 0.2, "B": 0.3, "C": 0.5}}, []),
]
CONTEXT_FREE_IDS = ["thompson", "dts", "tsallis", "fixed"]


def _counting(model: Any) -> list[int]:
    """Count calls to *model*'s ``_version_probs``."""
    calls = [0]
    compute = model._version_probs

    def counted() -> dict[str, float]:
        calls[0] += 1
        return compute()

    model._version_probs = counted
    return calls


@pytest.mark.parametrize(("cls", "kwargs", "obs"), CONTEXT_FREE, ids=CONTEXT_FREE_IDS)
class TestContextFreeModels:
    def _trained(self, cls, kwargs, obs):
        m = cls(["A", "B", "C"], seed=7, **kwargs)
        if obs:
            m.train(obs)
        return m

    def test_is_context_free(self, cls, kwargs, obs):
        assert issubclass(cls, ContextFreeModel)

    def test_probabilities_are_computed_once_per_version(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        calls = _counting(m)
        m.prepare()
        for i in range(20):
            m.assign(np.array([float(i)]), key=f"p{i}")
        m.compute_treatment_probs(np.array([9.0]))
        assert calls[0] == 1

    def test_every_participant_logs_the_same_vector(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        logged = []
        for i in range(10):
            m.assign(np.array([float(i)]), key=f"p{i}")
            logged.append(m.last_assignment_probs)
        assert all(p == logged[0] for p in logged)

    def test_serialized_vector_is_a_copy(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        served = m.compute_treatment_probs(X0)
        exported = m.to_dict()
        exported["prepared"].clear()  # editing the export leaves the model alone
        assert m.compute_treatment_probs(X0) == served
        imported = m.to_dict()
        restored = cls.from_dict(imported)
        imported["prepared"].clear()  # and editing the import leaves the copy alone
        assert restored.compute_treatment_probs(X0) == served

    def test_stored_with_the_version(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        m.prepare()
        data = json.loads(json.dumps(m.to_dict()))
        assert data["prepared"] == m.compute_treatment_probs(X0)
        restored = cls.from_dict(data)
        calls = _counting(restored)
        assert restored.compute_treatment_probs(X0) == m.compute_treatment_probs(X0)
        assert calls[0] == 0

    def test_serializing_prepares(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        assert m._prepared is None
        assert "prepared" in m.to_dict()

    def test_blob_without_prepared_recomputes_identically(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        data = m.to_dict()
        del data["prepared"]  # e.g. a blob written before probabilities were stored
        assert cls.from_dict(data).compute_treatment_probs(X0) == m.compute_treatment_probs(X0)

    def test_deterministic_given_seed_and_training_data(self, cls, kwargs, obs):
        a, b = self._trained(cls, kwargs, obs), self._trained(cls, kwargs, obs)
        b.compute_treatment_probs(X0)  # order of use does not matter
        assert a.compute_treatment_probs(X0) == b.compute_treatment_probs(X0)

    def test_retraining_invalidates(self, cls, kwargs, obs):
        m = self._trained(cls, kwargs, obs)
        m.prepare()
        assert m._prepared is not None
        if isinstance(m, IncrementalModel):
            m.train([])
            prior = cls(["A", "B", "C"], seed=7, **kwargs)
            assert m.compute_treatment_probs(X0) == prior.compute_treatment_probs(X0)


def test_context_free_override_can_build_on_the_prepared_vector():
    class Floored(ThompsonSamplingModel):
        def compute_treatment_probs(self, processed_covariates):
            probs = {t: max(p, 0.1) for t, p in super().compute_treatment_probs(X0).items()}
            total = sum(probs.values())
            return {t: p / total for t, p in probs.items()}

    m = Floored(["A", "B"], seed=0, n_mc=1000)
    m.train([_obs("A", 1)] * 50)
    assert min(m.compute_treatment_probs(X0).values()) >= 0.09


class TestPrepareInvalidation:
    def test_partial_fit_changes_the_vector(self):
        m = ThompsonSamplingModel(["A", "B"], seed=0, n_mc=2000)
        before = m.compute_treatment_probs(X0)
        for _ in range(20):
            m.partial_fit(_obs("A", 1))
        assert m.compute_treatment_probs(X0)["A"] > before["A"]

    def test_incremental_and_full_rebuild_agree(self):
        obs = [_obs("A", 1), _obs("B", 0), _obs("A", 0.5)]
        full = ThompsonSamplingModel(["A", "B"], seed=3)
        full.train(obs)
        incremental = ThompsonSamplingModel(["A", "B"], seed=3)
        incremental.train(obs[:1])
        incremental.compute_treatment_probs(X0)
        for o in obs[1:]:
            incremental.partial_fit(o)
        assert incremental.compute_treatment_probs(X0) == full.compute_treatment_probs(X0)

    def test_replacing_metadata_invalidates(self):
        m = ThompsonSamplingModel(["A", "B"], seed=0, n_mc=2000)
        m.train([_obs("A", 1)] * 5)
        m.prepare()
        m.train([_obs("B", 1)] * 5)  # same sample count, different data
        assert m.compute_treatment_probs(X0)["B"] > 0.5

    def test_version_rng_depends_on_training_data_only(self):
        m = ThompsonSamplingModel(["A", "B"], seed=5)
        first = m.version_rng().random()
        assert m.version_rng().random() == first
        m.partial_fit(_obs("A", 1))
        assert m.version_rng().random() != first


# ── LinearThompsonSamplingModel ──


class TestLinearThompsonSamplingModel:
    def _trained(self, seed: int = 0) -> LinearThompsonSamplingModel:
        m = LinearThompsonSamplingModel(["A", "B", "C"], D=2, seed=seed, n_mc=500)
        rng = np.random.default_rng(4)
        for _ in range(30):
            x = rng.standard_normal(2)
            m.partial_fit(_obs(str(rng.choice(["A", "B", "C"])), float(x[0] > 0), x=x))
        return m

    def test_posterior_draws_are_prepared_once(self):
        m = self._trained()
        m.prepare()
        draws = m._prepared
        assert draws.shape == (3, 500, 3)
        for i in range(10):
            m.assign(np.array([float(i), 1.0]), key=f"p{i}")
        assert m._prepared is draws

    def test_probs_depend_on_version_and_covariates_only(self):
        a, b = self._trained(), self._trained()
        x = np.array([0.3, -1.2])
        assert a.compute_treatment_probs(x) == b.compute_treatment_probs(x)
        a.assign(x, key="p1")
        first = a.last_assignment_probs
        a.assign(x, key="p2")
        assert a.last_assignment_probs == first == b.compute_treatment_probs(x)

    def test_draws_are_not_stored_but_regenerate_identically(self):
        m = self._trained()
        x = np.array([1.0, 0.5])
        probs = m.compute_treatment_probs(x)
        data = json.loads(json.dumps(m.to_dict()))
        assert "prepared" not in data
        assert LinearThompsonSamplingModel.from_dict(data).compute_treatment_probs(x) == probs

    def test_update_invalidates_draws(self):
        m = self._trained()
        m.prepare()
        draws = m._prepared
        m.partial_fit(_obs("A", 1.0, x=[1.0, 1.0]))
        m.prepare()
        assert m._prepared is not draws

    def test_dimension_includes_intercept(self):
        assert LinearThompsonSamplingModel(["A", "B"], D=3)._B["A"].shape == (4, 4)
        m = LinearThompsonSamplingModel(["A", "B"], D=3, intercept=False)
        assert m._B["A"].shape == (3, 3)

    def test_requires_dimension(self):
        with pytest.raises(TypeError):
            LinearThompsonSamplingModel(["A", "B"])  # ty: ignore[missing-argument]  (tested)

    def test_cholesky_cache_matches_B(self):
        rng = np.random.default_rng(0)
        m = LinearThompsonSamplingModel(["A", "B"], D=3)
        for _ in range(20):
            m.partial_fit(_obs("A", rng.random(), x=rng.standard_normal(3)))
        np.testing.assert_allclose(m._L["A"] @ m._L["A"].T, m._B["A"], atol=1e-10)

    def test_posterior_mean_is_B_inverse_f(self):
        """Regression: the second triangular solve ignored the lower factor."""
        rng = np.random.default_rng(3)
        m = LinearThompsonSamplingModel(["A", "B"], D=4, lam=0.5)
        for _ in range(40):
            m.partial_fit(_obs("A", rng.random(), x=rng.standard_normal(4)))
        np.testing.assert_allclose(
            m.posterior_mean("A"), np.linalg.solve(m._B["A"], m._f["A"]), rtol=1e-10
        )

    def test_contextual_probabilities_differ(self):
        rng = np.random.default_rng(0)
        m = LinearThompsonSamplingModel(["A", "B"], D=1, seed=0, alpha=0.1)
        for _ in range(100):
            x = rng.choice([-1.0, 1.0])
            good = "A" if x > 0 else "B"
            m.partial_fit(_obs(good, 1.0, x=[x]))
            m.partial_fit(_obs("B" if good == "A" else "A", 0.0, x=[x]))
        assert m.compute_treatment_probs(np.array([1.0]))["A"] > 0.8
        assert m.compute_treatment_probs(np.array([-1.0]))["B"] > 0.8

    def test_single_arm(self):
        m = LinearThompsonSamplingModel(["A"], D=2)
        assert m.compute_treatment_probs(np.zeros(2)) == {"A": 1.0}


# ── BWDModel ──


class TestBWDModel:
    def test_requires_two_treatments(self):
        with pytest.raises(ValueError, match="at least 2"):
            BWDModel(["A"], D=3)

    def test_scalar_q_requires_two_treatments(self):
        with pytest.raises(ValueError, match="scalar q"):
            BWDModel(["A", "B", "C"], D=2, q=0.3)

    def test_q_list_length_must_match(self):
        with pytest.raises(ValueError, match="3 positive weights"):
            BWDModel(["A", "B", "C"], D=2, q=[0.5, 0.5])

    def test_compute_probs_is_readonly(self):
        m = BWDModel(["A", "B"], D=2, seed=42)
        state = m.to_dict()
        m.compute_treatment_probs(np.array([0.5, -0.3]))
        assert m.to_dict() == state

    def test_logged_probs_match_sampled_past_initial_horizon(self):
        """The logged probability is the one used, even when the horizon doubles."""
        rng = np.random.default_rng(0)
        m = BWDModel(["A", "B"], D=2, seed=0, initial_N=4)
        for _ in range(40):
            x = 3 * rng.standard_normal(2)
            walker = m._nodes[0]
            assert isinstance(walker, _Walker)
            expected = walker._next_step(walker._expand_x(x))[3]
            m.assign_treatment(x)
            assert m.last_assignment_probs is not None
            assert m.last_assignment_probs["B"] == pytest.approx(expected)
        assert walker.N > 4

    @pytest.mark.parametrize("K", [3, 5, 10, 11, 18])
    def test_absorb_reconstructs_live_walk_for_every_arm(self, K):
        labels = [str(i) for i in range(K)]
        live = BWDModel(labels, D=2, seed=42, initial_N=4)
        history = []
        rng = np.random.default_rng(42)
        for i in range(100):
            x = rng.normal(size=2)
            result = live.assign(x, key=str(i))
            history.append(_obs(result.to_label(), x=x))
        restored = BWDModel(labels, D=2, seed=42, initial_N=4)
        restored.absorb(history)
        assert restored.to_dict()["state"] == live.to_dict()["state"]
        assert restored.assign(np.ones(2), key="next") == live.assign(np.ones(2), key="next")
        assert restored.last_assignment_probs == live.last_assignment_probs

    def test_old_tree_layout_is_rejected(self):
        model = BWDModel([str(i) for i in range(10)], D=2)
        data = model.to_dict()
        data["state"] = data["state"]["walkers"]
        with pytest.raises(ValueError, match="Unsupported BWD tree layout"):
            BWDModel.from_dict(data)

    def test_replay_rejects_unknown_treatment(self):
        with pytest.raises(ValueError, match="Unknown treatment"):
            BWDModel(["A", "B"], D=1).replay([_obs("C", x=[1.0])])


class TestBWDMultiTreatmentLeafAllocation:
    """Verify the multi-treatment tree construction assigns correct leaf counts
    and that the resulting treatment probabilities match the target distribution
    for K=3..8."""

    @pytest.mark.parametrize("K", [3, 4, 5, 6, 7, 8])
    def test_all_treatments_reachable_in_tree(self, K):
        """Every treatment index is reachable via the tree structure."""
        labels = [f"T{i}" for i in range(K)]
        m = BWDModel(treatment_labels=labels, D=2, seed=42)

        # Each treatment must appear at least once in the tree nodes
        treatments_seen = {node for node in m._nodes.values() if isinstance(node, int)}
        assert treatments_seen == set(range(K))

    @pytest.mark.parametrize("K", [3, 4, 5, 6, 7, 8])
    def test_all_treatments_assigned_over_many_runs(self, K):
        """Every treatment arm is actually assigned over a moderate run."""
        labels = [f"T{i}" for i in range(K)]
        m = BWDModel(treatment_labels=labels, D=2, seed=42)
        seen = set()
        for i in range(200):
            seen.add(_label(m.assign_treatment(np.array([float(i), float(-i)]))))
        assert seen == set(labels)

    @pytest.mark.parametrize("K", [3, 4, 5, 6, 7, 8])
    def test_empirical_frequencies_near_target(self, K):
        """Treatment frequencies converge toward uniform 1/K over many assignments."""
        labels = [f"T{i}" for i in range(K)]
        N = 2000
        rng = np.random.default_rng(99)
        m = BWDModel(treatment_labels=labels, D=2, seed=42)

        counts = {label: 0 for label in labels}
        for _i in range(N):
            x = np.array([rng.standard_normal(), rng.standard_normal()])
            counts[_label(m.assign_treatment(x))] += 1

        for label in labels:
            freq = counts[label] / N
            assert abs(freq - 1.0 / K) < 0.02, (
                f"K={K}: {label} frequency {freq:.3f} deviates >0.02 from target {1 / K:.3f}"
            )

    @pytest.mark.parametrize("K", [3, 5, 7])
    def test_unequal_target_probs_respected(self, K):
        """Non-uniform target probabilities are approximately achieved."""
        labels = [f"T{i}" for i in range(K)]
        # Linearly spaced probabilities normalized to sum to 1
        raw = [1.0 + i for i in range(K)]
        total = sum(raw)
        qs = [p / total for p in raw]

        N = 3000
        rng = np.random.default_rng(77)
        m = BWDModel(treatment_labels=labels, D=2, q=qs, seed=42)

        counts = {label: 0 for label in labels}
        for _i in range(N):
            x = np.array([rng.standard_normal(), rng.standard_normal()])
            counts[_label(m.assign_treatment(x))] += 1

        for j, label in enumerate(labels):
            freq = counts[label] / N
            assert abs(freq - qs[j]) < 0.02, (
                f"K={K}: {label} frequency {freq:.3f} deviates >0.02 from target {qs[j]:.3f}"
            )


# ── BWD: Covariate balance tests (designate-0t4) ──


class TestBWDCovariateBalance:
    """Verify BWD's core property: covariate balance significantly better than
    pure randomisation."""

    def test_binary_imbalance_better_than_random(self):
        """BWD imbalance ||sum(T_i * x_i) - q * sum(x_i)|| is smaller than
        Bernoulli randomisation across multiple random seeds."""
        D = 3
        N = 500
        n_seeds = 10
        q = 0.5

        bwd_imbalances = []
        random_imbalances = []

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed + 1000)
            xs = rng.standard_normal((N, D))

            # BWD assignments
            m = BWDModel(treatment_labels=["A", "B"], D=D, q=q, seed=seed)
            bwd_labels = [_label(m.assign_treatment(xs[i])) for i in range(N)]
            bwd_t = np.array([1.0 if t == "B" else 0.0 for t in bwd_labels])
            bwd_imb = np.linalg.norm(xs.T @ bwd_t - q * xs.sum(axis=0))
            bwd_imbalances.append(bwd_imb)

            # Bernoulli random assignments
            random_t = rng.binomial(1, q, N).astype(float)
            random_imb = np.linalg.norm(xs.T @ random_t - q * xs.sum(axis=0))
            random_imbalances.append(random_imb)

        mean_bwd = np.mean(bwd_imbalances)
        mean_random = np.mean(random_imbalances)
        assert mean_bwd < mean_random, (
            f"BWD imbalance ({mean_bwd:.2f}) should be less than random ({mean_random:.2f})"
        )

    def test_marginal_probability_convergence(self):
        """Empirical assignment frequency converges to target q."""
        D = 2
        N = 1000
        q = 0.6
        rng = np.random.default_rng(42)

        m = BWDModel(treatment_labels=["A", "B"], D=D, q=q, seed=0)
        count_b = 0
        for _i in range(N):
            x = np.array([rng.standard_normal(), rng.standard_normal()])
            if _label(m.assign_treatment(x)) == "B":
                count_b += 1
        freq = count_b / N
        assert abs(freq - q) < 0.025, f"Frequency {freq:.3f} deviates >0.025 from target {q}"

    def test_determinism_with_same_seed(self):
        """Same seed produces identical assignment sequences."""
        D = 2
        N = 50
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)

        m1 = BWDModel(treatment_labels=["A", "B"], D=D, seed=42)
        m2 = BWDModel(treatment_labels=["A", "B"], D=D, seed=42)

        for _ in range(N):
            x1 = np.array([rng1.standard_normal(), rng1.standard_normal()])
            x2 = np.array([rng2.standard_normal(), rng2.standard_normal()])
            assert m1.assign_treatment(x1) == m2.assign_treatment(x2)

    def test_multi_treatment_pairwise_balance(self):
        """Multi-treatment BWD maintains reasonable pairwise balance across all pairs."""
        K = 3
        D = 2
        N = 1000
        labels = ["A", "B", "C"]
        rng = np.random.default_rng(55)

        m = BWDModel(treatment_labels=labels, D=D, seed=42)
        xs = []
        treatments = []
        for _ in range(N):
            x = np.array([rng.standard_normal(), rng.standard_normal()])
            xs.append(x)
            treatments.append(_label(m.assign_treatment(x)))

        xs_arr = np.array(xs)
        # Check pairwise imbalance for each pair
        for i in range(K):
            for j in range(i + 1, K):
                mask_i = np.array([1.0 if t == labels[i] else 0.0 for t in treatments])
                mask_j = np.array([1.0 if t == labels[j] else 0.0 for t in treatments])
                # Imbalance between treatments i and j
                imb = np.linalg.norm(xs_arr.T @ (mask_i - mask_j))
                # Loose bound: imbalance should be O(sqrt(D * log(N))), not O(sqrt(N))
                # For N=1000, sqrt(N)~32, sqrt(D*log(N))~3.7 — use generous threshold
                assert imb < 15 * np.sqrt(D), (
                    f"Pairwise imbalance {labels[i]} vs {labels[j]}: {imb:.2f} "
                    f"exceeds 15*sqrt(D)={15 * np.sqrt(D):.2f}"
                )

    def test_zero_covariates_no_error(self):
        """Zero-valued covariates do not cause errors."""
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        for _ in range(20):
            assert _label(m.assign_treatment(np.array([0.0, 0.0]))) in ("A", "B")

    def test_phi_zero_is_pure_random(self):
        """With phi=0, BWD reduces to pure Bernoulli randomisation."""
        D = 2
        N = 1000
        q = 0.5
        rng = np.random.default_rng(42)

        m = BWDModel(treatment_labels=["A", "B"], D=D, q=q, phi=0.0, seed=0)
        count_b = 0
        for _ in range(N):
            x = np.array([rng.standard_normal(), rng.standard_normal()])
            if _label(m.assign_treatment(x)) == "B":
                count_b += 1
        freq = count_b / N
        # phi=0 means p = q always, so freq should be very close to q
        assert abs(freq - q) < 0.05, f"phi=0 frequency {freq:.3f} not near {q}"


# ── DoubleThompsonSamplingModel ──


class TestDoubleThompsonSamplingModel:
    @pytest.mark.parametrize("label", ["", "tie", "A,B"])
    def test_ambiguous_labels_are_rejected(self, label):
        with pytest.raises(ValueError, match="DTS arm labels"):
            DoubleThompsonSamplingModel([label, "C"])

    def test_tie_leaves_pairwise_win_counts_unchanged(self):
        model = DoubleThompsonSamplingModel(["A", "B"])
        before = model.wins.copy()
        model.partial_fit(_obs("A,B", "tie"))
        np.testing.assert_array_equal(model.wins, before)
        assert model.t == model.metadata.n_training_samples == 1

    def test_validate_response(self):
        m = DoubleThompsonSamplingModel(["A", "B", "C"], seed=0)
        for ok in ("A", "C", "tie"):
            m.validate_response("A,C", ok)
        with pytest.raises(ValueError, match="DTS response"):
            m.validate_response("A,C", "B")
        with pytest.raises(ValueError, match="DTS response"):
            m.validate_response("A,C", 1)

    def test_assigns_pairs(self):
        m = DoubleThompsonSamplingModel(["A", "B", "C"], seed=0, n_mc=200)
        result = m.assign_treatment(X0)
        assert isinstance(result, PairAssignment)
        assert result.first != result.second
        assert m.last_assignment_probs is not None
        assert result.to_label() in m.last_assignment_probs

    def test_pair_probs_sum_to_one(self):
        m = DoubleThompsonSamplingModel(["A", "B", "C"], seed=0, n_mc=300)
        probs = m.compute_treatment_probs(X0)
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(PairAssignment.from_label(k) for k in probs)

    def test_winner_updates_counts(self):
        m = DoubleThompsonSamplingModel(["A", "B"])
        m.partial_fit(_obs("A,B", "B"))
        m.partial_fit(_obs("B,A", "B"))
        m.partial_fit(_obs("A,B", "tie"))
        assert m.wins[1, 0] == 3.0
        assert m.wins[0, 1] == 1.0
        assert m.t == 3

    def test_bad_response_raises(self):
        m = DoubleThompsonSamplingModel(["A", "B", "C"])
        with pytest.raises(ValueError, match="DTS response"):
            m.partial_fit(_obs("A,B", "C"))

    def test_bad_pair_raises(self):
        with pytest.raises(ValueError, match="pair label"):
            DoubleThompsonSamplingModel(["A", "B"]).partial_fit(_obs("A", "A"))

    def test_learns_the_best_arm(self):
        m = DoubleThompsonSamplingModel(["A", "B", "C"], seed=1, n_mc=300)
        for _ in range(40):
            m.partial_fit(_obs("A,B", "A"))
            m.partial_fit(_obs("A,C", "A"))
            m.partial_fit(_obs("B,C", "B"))
        probs = m.compute_treatment_probs(X0)
        with_a = sum(p for k, p in probs.items() if "A" in k.split(","))
        assert with_a > 0.8


# ── TsallisInfModel ──


class TestTsallisInfModel:
    def test_requires_propensity(self):
        m = TsallisInfModel(["A", "B"])
        with pytest.raises(ValueError, match="logged propensity"):
            m.partial_fit(_obs("A", 1.0))
        for bad in (0.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="logged propensity"):
                m.partial_fit(_obs("A", 1.0, p=bad))

    def test_importance_weighted_loss(self):
        m = TsallisInfModel(["A", "B"])
        m.train([_obs("A", 0.0, p=0.25), _obs("B", 1.0, p=0.5), _obs("A", 0.0, p=0.1)])
        # reward mode: loss = 1 - response, weighted by 1/p
        assert m.cumulative_losses == pytest.approx({"A": 14.0, "B": 0.0})
        assert m.t == 3

    def test_order_invariant(self):
        data = [("A", 0.0, 0.5), ("B", 1.0, 0.5), ("A", 0.2, 0.3), ("B", 0.8, 0.7)]
        m1, m2 = TsallisInfModel(["A", "B"]), TsallisInfModel(["A", "B"])
        m1.train([_obs(t, r, p=p) for t, r, p in data])
        m2.train([_obs(t, r, p=p) for t, r, p in reversed(data)])
        assert m1.cumulative_losses == pytest.approx(m2.cumulative_losses)

    def test_loss_mode(self):
        m = TsallisInfModel(["A", "B"], outcome_mode="loss")
        m.partial_fit(_obs("A", 1.0, p=0.5))
        assert m.cumulative_losses["A"] == pytest.approx(2.0)

    def test_invalid_outcome_mode(self):
        with pytest.raises(ValueError):
            TsallisInfModel(["A", "B"], outcome_mode="nope")

    def test_prefers_rewarded_arm(self):
        m = TsallisInfModel(["A", "B"], outcome_max=10.0)
        for _ in range(20):
            m.partial_fit(_obs("A", 10.0, p=0.5))
            m.partial_fit(_obs("B", 0.0, p=0.5))
        probs = m.compute_treatment_probs(X0)
        assert probs["A"] > probs["B"]


def _tsallis_reference_probs(losses: dict[str, float], t: int) -> dict[str, float]:
    """Independent closed-form reference for Tsallis-1/2 FTRL weights.

    With ηₜ = 2/√t (Theorem 1, Zimmert & Seldin 2021) the solution is
    pᵢ = (2/ηₜ)² / (L̂ᵢ + λ)² = t / (L̂ᵢ + λ)², with λ set by Σᵢ pᵢ = 1.
    """
    arms = list(losses)
    values = [losses[a] for a in arms]
    c_sq = float(max(t, 1))

    def total(lam: float) -> float:
        return sum(c_sq / (v + lam) ** 2 for v in values)

    lo = -min(values) + 1e-12
    hi = lo + 1.0
    while total(hi) > 1.0:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if total(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    lam = (lo + hi) / 2.0
    return {a: c_sq / (losses[a] + lam) ** 2 for a in arms}


class TestTsallisInfPaperConformance:
    """Pin the learning rate to Theorem 1 of Zimmert & Seldin (2021):
    ηₜ = 2/√t for the importance-weighted estimator, i.e. C² = t."""

    def test_closed_form_matches_eta_two_over_sqrt_t(self):
        losses = {"A": 0.0, "B": 1.0, "C": 3.5}
        for t in (1, 7, 64):
            m = TsallisInfModel(treatment_labels=list(losses), seed=0)
            m.cumulative_losses = dict(losses)
            m.t = t - 1  # probabilities are computed for round t = self.t + 1

            probs = m.compute_treatment_probs(np.array([]))
            expected = _tsallis_reference_probs(losses, t)
            for arm in losses:
                assert probs[arm] == pytest.approx(expected[arm], rel=1e-9)

    def test_constant_is_t_not_four_t(self):
        """The old C² = 4t constant gives materially different weights."""
        losses = {"A": 0.0, "B": 1.0}
        m = TsallisInfModel(treatment_labels=list(losses), seed=0)
        m.cumulative_losses = dict(losses)
        m.t = 0

        probs = m.compute_treatment_probs(np.array([]))
        wrong = _tsallis_reference_probs(losses, 4)  # C² = 4t at t = 1
        assert probs["A"] == pytest.approx(_tsallis_reference_probs(losses, 1)["A"], rel=1e-9)
        assert abs(probs["A"] - wrong["A"]) > 0.05
        # Less mass on the suboptimal arm than under the doubled learning rate.
        assert probs["B"] < wrong["B"]

    def test_lagrange_identity_holds(self):
        """sqrt(C²/pᵢ) − L̂ᵢ is the same λ for every arm, with C² = t."""
        m = TsallisInfModel(treatment_labels=["A", "B", "C"], seed=0)
        for _ in range(5):
            m.partial_fit(_obs("A", 0.9, p=0.3))
            m.partial_fit(_obs("B", 0.4, p=0.3))
            m.partial_fit(_obs("C", 0.1, p=0.4))

        t = m.t + 1
        probs = m.compute_treatment_probs(np.array([]))
        lams = [math.sqrt(t / probs[a]) - m.cumulative_losses[a] for a in m.treatment_labels]
        assert lams == pytest.approx([lams[0]] * len(lams), rel=1e-6)


class TestBWDPaperConformance:
    """Pin the constants and update convention to Arbour et al. (2022) and the
    reference implementation (ddimmery/balancer-package)."""

    @staticmethod
    def _root(m: BWDModel) -> _Walker:
        root = m._nodes[0]
        assert isinstance(root, _Walker)
        return root

    def test_alpha_matches_paper_constant(self):
        """alpha = log(2N/delta) * min(1/q, 9.32) — dimension-free."""
        for d, q, n, delta in [(3, 0.5, 2000, 0.05), (10, 0.3, 500, 0.1)]:
            m = BWDModel(treatment_labels=["A", "B"], D=d, q=q, delta=delta, seed=0, initial_N=n)
            expected = math.log(2.0 * n / delta) * min(1.0 / q, 9.32)
            assert self._root(m).alpha == pytest.approx(expected)

    def test_walk_update_magnitudes(self):
        """w accumulates 2 * (T_i - q) * x_i."""
        q = 0.3
        walker = self._root(BWDModel(treatment_labels=["A", "B"], D=2, q=q, seed=0))
        x = np.array([1.0, 2.0])
        walker.step(x, right=True)
        np.testing.assert_allclose(walker.w, 2.0 * (1.0 - q) * np.array([1.0, 1.0, 2.0]))
        walker.step(x, right=False)
        np.testing.assert_allclose(walker.w, 2.0 * (1.0 - 2 * q) * np.array([1.0, 1.0, 2.0]))

    def test_replay_reproduces_live_walk(self):
        """Replaying a history rebuilds the walk state exactly; keyed
        assignments leave the model's own generator untouched."""
        d = 4
        xs = np.random.default_rng(1).standard_normal((200, d))
        labels = ["A", "B", "C"]
        qs = [0.5, 0.25, 0.25]
        live = BWDModel(treatment_labels=labels, D=d, q=qs, seed=42, initial_N=200)
        history = [_label(live.assign(xs[i], key=f"p{i}")) for i in range(200)]

        retrained = BWDModel(treatment_labels=labels, D=d, q=qs, seed=42, initial_N=200)
        retrained.replay([_obs(t, x=xs[i]) for i, t in enumerate(history)])

        assert retrained.to_dict()["state"] == live.to_dict()["state"]
        assert retrained.to_dict()["rng_state"] == live.to_dict()["rng_state"]

    def test_replay_twice_does_not_double_count(self):
        xs = np.random.default_rng(2).standard_normal((30, 2))
        m = BWDModel(["A", "B"], D=2, seed=1)
        history = [_obs(_label(m.assign_treatment(x)), x=x) for x in xs]
        m.replay(history)
        once = m.to_dict()["state"]
        m.replay(history)
        assert m.to_dict()["state"] == once
