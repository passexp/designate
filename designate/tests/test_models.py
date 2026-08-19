"""Tests for model registry, BaseModel interface, and all model implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from designate.models import ModelType, get_model_class, model_from_dict, register_model
from designate.models.base import BaseModel, ModelMetadata, UpdateSemantics
from designate.models.bwd_model import BWDModel, _Walker
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.linear_thompson_sampling import LinearThompsonSamplingModel
from designate.models.thompson_sampling import ThompsonSamplingModel
from designate.models.tsallis_inf import TsallisInfModel
from designate.types import AssignmentResult, DiscreteAssignment


def _label(result: AssignmentResult) -> str:
    """Extract label from a discrete assignment result (test helper)."""
    assert isinstance(result, DiscreteAssignment)
    return result.label


# ── Registry ──


class TestRegistry:
    def test_lookup_fixed(self):
        assert get_model_class(ModelType.FIXED_PROBABILITY) is FixedProbabilityModel

    def test_lookup_thompson(self):
        assert get_model_class(ModelType.THOMPSON_SAMPLING) is ThompsonSamplingModel

    def test_lookup_dts(self):
        assert get_model_class(ModelType.DOUBLE_THOMPSON_SAMPLING) is DoubleThompsonSamplingModel

    def test_lookup_bwd(self):
        assert get_model_class(ModelType.BWD) is BWDModel

    def test_lookup_tsallis_inf(self):
        assert get_model_class(ModelType.TSALLIS_INF) is TsallisInfModel

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="Unknown model type"):
            get_model_class("nonexistent")  # type: ignore[arg-type]

    def test_register_custom(self):
        class DummyModel(BaseModel):
            def train(self, covariates, treatments, responses=None, **kw):
                pass

            def compute_treatment_probs(self, processed_covariates):
                return {"A": 1.0}

            def to_dict(self):
                return {"version": "1.0", "class": "DummyModel", "config": {}, "state": {}}

            @classmethod
            def from_dict(cls, data):
                return cls()

        register_model("dummy_test", DummyModel)  # type: ignore[arg-type]
        assert get_model_class("dummy_test") is DummyModel  # type: ignore[arg-type]

    def test_model_from_dict_dispatches(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        d = m.to_dict()
        restored = model_from_dict(d)
        assert isinstance(restored, FixedProbabilityModel)

    def test_model_from_dict_unknown_class_raises(self):
        with pytest.raises(KeyError, match="Unknown model class"):
            model_from_dict({"class": "NonexistentModel"})


# ── UpdateSemantics ──


class TestUpdateSemantics:
    def test_base_default_is_outcome_time(self):
        assert BaseModel.update_semantics == UpdateSemantics.OUTCOME_TIME

    def test_fixed_is_static(self):
        assert FixedProbabilityModel.update_semantics == UpdateSemantics.STATIC

    def test_bwd_is_assignment_time(self):
        assert BWDModel.update_semantics == UpdateSemantics.ASSIGNMENT_TIME

    def test_thompson_is_outcome_time(self):
        assert ThompsonSamplingModel.update_semantics == UpdateSemantics.OUTCOME_TIME

    def test_dts_is_outcome_time(self):
        assert DoubleThompsonSamplingModel.update_semantics == UpdateSemantics.OUTCOME_TIME

    def test_tsallis_is_outcome_time(self):
        assert TsallisInfModel.update_semantics == UpdateSemantics.OUTCOME_TIME


# ── FixedProbabilityModel ──


class TestFixedProbabilityModel:
    def test_default_treatments(self):
        m = FixedProbabilityModel()
        assert set(m.treatment_probs.keys()) == {"Control", "Treatment1", "Treatment2"}

    def test_custom_treatments_equal_probs(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        assert m.treatment_probs == pytest.approx({"A": 0.5, "B": 0.5})

    def test_custom_probs(self):
        m = FixedProbabilityModel(treatments=["A", "B"], treatment_probs={"A": 0.7, "B": 0.3})
        assert m.treatment_probs["A"] == pytest.approx(0.7)
        assert m.treatment_probs["B"] == pytest.approx(0.3)

    def test_duplicate_treatments_raises(self):
        with pytest.raises(ValueError, match="unique"):
            FixedProbabilityModel(treatments=["A", "A"])

    def test_mismatched_probs_raises(self):
        with pytest.raises(ValueError, match="must match"):
            FixedProbabilityModel(treatments=["A", "B"], treatment_probs={"A": 0.5, "C": 0.5})

    def test_is_trained_on_init(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        assert m.is_trained()

    def test_train_is_noop(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        m.train(covariates=np.empty((2, 0)), treatments=["A", "B"])
        assert m.treatment_probs == pytest.approx({"A": 0.5, "B": 0.5})

    def test_compute_probs(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        probs = m.compute_treatment_probs(np.array([]))
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs["A"] == pytest.approx(0.5)

    def test_compute_probs_returns_copy(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        p1 = m.compute_treatment_probs(np.array([]))
        p2 = m.compute_treatment_probs(np.array([]))
        assert p1 is not p2

    def test_metadata(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        meta = m.get_metadata()
        assert meta.model_type == "FixedProbabilityModel"
        assert meta.treatment_labels == ["A", "B"]

    def test_to_dict_from_dict_roundtrip(self):
        m = FixedProbabilityModel(treatments=["A", "B"], treatment_probs={"A": 0.3, "B": 0.7})
        d = m.to_dict()
        m2 = FixedProbabilityModel.from_dict(d)
        assert m2.treatment_probs == pytest.approx({"A": 0.3, "B": 0.7})

    def test_partial_fit_raises(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        with pytest.raises(NotImplementedError):
            m.partial_fit(np.array([]), "A", 1)


# ── DoubleThompsonSamplingModel ──


class TestDoubleThompsonSamplingModel:
    def test_not_trained_initially(self):
        m = DoubleThompsonSamplingModel(seed=42)
        assert not m.is_trained()

    def test_train_requires_responses(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="requires response data"):
            m.train(covariates=np.empty((2, 0)), treatments=["A", "B"])

    def test_train_sets_state(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        assert m.is_trained()
        assert m.K == 2
        assert set(m.treatment_labels) == {"A", "B"}

    def test_compute_probs_sums_to_one(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        probs = m.compute_treatment_probs(np.array([]))
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-10)

    def test_compute_probs_untrained_raises(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="trained"):
            m.compute_treatment_probs(np.array([]))

    def test_pairwise_probabilities(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        pairwise = m.get_pairwise_probabilities()
        assert "A_vs_B" in pairwise
        assert "B_vs_A" in pairwise
        assert 0 <= pairwise["A_vs_B"] <= 1

    def test_metadata_after_training(self):
        m = DoubleThompsonSamplingModel(alpha=0.5, n_mc=500, seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        meta = m.get_metadata()
        assert meta.model_type == "DoubleThompsonSampling"
        assert meta.n_training_samples == 2  # 4 treatments / 2 = 2 pairs
        assert meta.hyperparameters is not None
        assert meta.hyperparameters["alpha"] == 0.5

    def test_to_dict_from_dict_roundtrip(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        d = m.to_dict()
        m2 = DoubleThompsonSamplingModel.from_dict(d)
        assert m2.K == m.K
        np.testing.assert_array_equal(m2.wins, m.wins)
        np.testing.assert_array_equal(m2.losses, m.losses)
        assert m2.t == m.t

    def test_partial_fit(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.partial_fit(np.array([]), "A,B", response=1)
        assert m.is_trained()
        assert m.K == 2
        assert m.t == 1

    def test_partial_fit_requires_response(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="requires a response"):
            m.partial_fit(np.array([]), "A,B")

    def test_partial_fit_bad_format(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="comma-separated pair"):
            m.partial_fit(np.array([]), "A", response=1)

    def test_three_treatments(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates=np.empty((6, 0)),
            treatments=["A", "B", "B", "C", "A", "C"],
            responses=[1, 0, 1, 0, 1, 0],
        )
        assert m.K == 3
        probs = m.compute_treatment_probs(np.array([]))
        assert len(probs) == 3
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-10)


# ── BaseModel interface compliance ──


class TestBaseModelInterface:
    """Verify all model implementations satisfy the BaseModel contract."""

    MODELS_AND_CONFIGS: list[tuple[type[BaseModel], dict]] = [
        (FixedProbabilityModel, {"treatments": ["A", "B"]}),
        (ThompsonSamplingModel, {"treatment_labels": ["A", "B"], "seed": 42}),
        (DoubleThompsonSamplingModel, {"seed": 42}),
        (BWDModel, {"treatment_labels": ["A", "B"], "D": 2, "seed": 42}),
        (TsallisInfModel, {"treatment_labels": ["A", "B"], "seed": 42}),
        (LinearThompsonSamplingModel, {"treatment_labels": ["A", "B"], "D": 2, "seed": 42}),
    ]

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts", "bwd", "tsallis_inf", "linear_ts"],
    )
    def test_is_base_model(self, cls, kwargs):
        m = cls(**kwargs)
        assert isinstance(m, BaseModel)

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts", "bwd", "tsallis_inf", "linear_ts"],
    )
    def test_has_metadata(self, cls, kwargs):
        m = cls(**kwargs)
        meta = m.get_metadata()
        assert isinstance(meta, ModelMetadata)
        assert meta.model_type is not None

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts", "bwd", "tsallis_inf", "linear_ts"],
    )
    def test_validate_probabilities(self, cls, kwargs):
        m = cls(**kwargs)
        assert m.validate_probabilities({"A": 0.5, "B": 0.5})

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts", "bwd", "tsallis_inf", "linear_ts"],
    )
    def test_to_dict_has_required_keys(self, cls, kwargs):
        import contextlib

        m = cls(**kwargs)
        # Some models need training first
        if not m.is_trained():
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                m.train(
                    covariates=np.array([[1.0, 2.0], [3.0, 4.0]]),
                    treatments=["A", "B"],
                    responses=[1, 0],
                )
        d = m.to_dict()
        assert "version" in d
        assert "class" in d
        assert "config" in d
        assert "state" in d

    def test_validate_probabilities_bad_sum(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        with pytest.raises(ValueError, match="sum to"):
            m.validate_probabilities({"A": 0.5, "B": 0.6})

    def test_validate_probabilities_negative(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        with pytest.raises(ValueError, match="Invalid probability"):
            m.validate_probabilities({"A": -0.1, "B": 1.1})


# ── BWDModel ──


class TestBWDModel:
    def test_is_trained_on_init(self):
        m = BWDModel(treatment_labels=["A", "B"], D=3, seed=42)
        assert m.is_trained()

    def test_requires_two_treatments(self):
        with pytest.raises(ValueError, match="at least 2"):
            BWDModel(treatment_labels=["A"], D=3)

    def test_assign_treatment_binary(self):
        m = BWDModel(treatment_labels=["A", "B"], D=3, seed=42)
        t = m.assign_treatment(np.array([0.5, -0.3, 1.0]))
        assert isinstance(t, DiscreteAssignment)
        assert t.label in ("A", "B")

    def test_assign_treatment_multi(self):
        m = BWDModel(
            treatment_labels=["A", "B", "C"],
            D=2,
            q=[0.33, 0.33, 0.34],
            seed=42,
        )
        t = m.assign_treatment(np.array([0.5, -0.3]))
        assert isinstance(t, DiscreteAssignment)
        assert t.label in ("A", "B", "C")

    def test_multiple_assignments_give_both_treatments(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        results = set()
        for i in range(20):
            results.add(_label(m.assign_treatment(np.array([float(i), float(-i)]))))
        assert results == {"A", "B"}

    def test_compute_treatment_probs_returns_valid(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        probs = m.compute_treatment_probs(np.array([0.5, -0.3]))
        assert set(probs.keys()) == {"A", "B"}
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(0 <= p <= 1 for p in probs.values())

    def test_compute_treatment_probs_is_readonly(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        p1 = m.compute_treatment_probs(np.array([0.5, -0.3]))
        p2 = m.compute_treatment_probs(np.array([0.5, -0.3]))
        assert p1 == p2

    def test_to_dict_from_dict_roundtrip(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        # Make some assignments to build state
        for i in range(5):
            m.assign_treatment(np.array([float(i), float(-i)]))

        d = m.to_dict()
        m2 = BWDModel.from_dict(d)

        assert m2.treatment_labels == m.treatment_labels
        assert m2.D == m.D
        assert m2.seed == m.seed
        assert m2.metadata.n_training_samples == m.metadata.n_training_samples

        # Both should produce the same next assignment (deterministic via seed)
        t1 = m.assign_treatment(np.array([10.0, -10.0]))
        t2 = m2.assign_treatment(np.array([10.0, -10.0]))
        assert t1 == t2

    def test_to_dict_structure(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        d = m.to_dict()
        assert d["version"] == "1.0"
        assert d["class"] == "BWDModel"
        assert "treatment_labels" in d["config"]
        assert "nodes" in d["state"]

    def test_from_dict_wrong_class_raises(self):
        with pytest.raises(ValueError, match="Cannot deserialize"):
            BWDModel.from_dict({"class": "WrongClass"})

    def test_metadata(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        meta = m.get_metadata()
        assert meta.model_type == "BWD"
        assert meta.treatment_labels == ["A", "B"]
        assert meta.additional_info is not None
        assert meta.additional_info["uses_covariates"] is True

    def test_partial_fit_is_noop(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        # Should not raise
        m.partial_fit(np.array([0.5, -0.3]), "A")

    def test_model_from_dict_dispatch(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        d = m.to_dict()
        restored = model_from_dict(d)
        assert isinstance(restored, BWDModel)

    def test_auto_expansion(self):
        m = BWDModel(treatment_labels=["A", "B"], D=2, seed=42)
        for i in range(50):
            assert _label(m.assign_treatment(np.array([float(i % 5), float(-(i % 5))]))) in (
                "A",
                "B",
            )

    def test_compute_treatment_probs_multi(self):
        m = BWDModel(
            treatment_labels=["A", "B", "C"],
            D=2,
            q=[0.33, 0.33, 0.34],
            seed=42,
        )
        probs = m.compute_treatment_probs(np.array([0.5, -0.3]))
        assert set(probs.keys()) == {"A", "B", "C"}
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_multi_treatment_roundtrip(self):
        m = BWDModel(
            treatment_labels=["A", "B", "C"],
            D=2,
            q=[0.33, 0.33, 0.34],
            seed=123,
        )
        for i in range(10):
            m.assign_treatment(np.array([float(i), float(-i)]))

        d = m.to_dict()
        m2 = BWDModel.from_dict(d)

        t1 = m.assign_treatment(np.array([5.0, -5.0]))
        t2 = m2.assign_treatment(np.array([5.0, -5.0]))
        assert t1 == t2


# ── BWD: Multi-treatment leaf allocation (designate-0bt) ──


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


# ── TsallisInfModel ──


class TestTsallisInfModel:
    def test_not_trained_initially(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        assert not m.is_trained()

    def test_train_requires_responses(self):
        m = TsallisInfModel(seed=42)
        with pytest.raises(ValueError, match="requires response data"):
            m.train(covariates=np.empty((2, 0)), treatments=["A", "B"])

    def test_train_length_mismatch_raises(self):
        m = TsallisInfModel(seed=42)
        with pytest.raises(ValueError, match="length mismatch"):
            m.train(covariates=np.empty((2, 0)), treatments=["A", "B"], responses=[1])

    def test_train_sets_state(self):
        m = TsallisInfModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        assert m.is_trained()
        assert len(m.treatment_labels) == 2
        assert set(m.treatment_labels) == {"A", "B"}
        assert m.t == 4

    def test_compute_probs_sums_to_one(self):
        m = TsallisInfModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        probs = m.compute_treatment_probs(np.array([]))
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-10)

    def test_compute_probs_untrained_raises(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        with pytest.raises(ValueError, match="trained"):
            m.compute_treatment_probs(np.array([]))

    def test_compute_probs_all_positive(self):
        """Tsallis-INF provides implicit exploration: all probs > 0."""
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        # Give A very good outcomes, B very bad
        for _ in range(20):
            m.partial_fit(np.array([]), "A", response=1.0)
            m.partial_fit(np.array([]), "B", response=0.0)
        probs = m.compute_treatment_probs(np.array([]))
        assert all(p > 0 for p in probs.values())

    def test_outcome_mode_reward(self):
        """In reward mode, arm with higher reward should get higher probability."""
        m = TsallisInfModel(treatment_labels=["A", "B"], outcome_mode="reward", seed=42)
        for _ in range(20):
            m.partial_fit(np.array([]), "A", response=0.9)
            m.partial_fit(np.array([]), "B", response=0.1)
        probs = m.compute_treatment_probs(np.array([]))
        assert probs["A"] > probs["B"]

    def test_outcome_mode_loss(self):
        """In loss mode, arm with lower loss should get higher probability."""
        m = TsallisInfModel(treatment_labels=["A", "B"], outcome_mode="loss", seed=42)
        for _ in range(20):
            m.partial_fit(np.array([]), "A", response=0.1)
            m.partial_fit(np.array([]), "B", response=0.9)
        probs = m.compute_treatment_probs(np.array([]))
        assert probs["A"] > probs["B"]

    def test_outcome_mode_invalid_raises(self):
        with pytest.raises(ValueError):
            TsallisInfModel(treatment_labels=["A", "B"], outcome_mode="invalid")

    def test_metadata_after_training(self):
        m = TsallisInfModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        meta = m.get_metadata()
        assert meta.model_type == "TsallisInf"
        assert meta.n_training_samples == 4
        assert meta.hyperparameters is not None
        assert meta.hyperparameters["outcome_mode"] == "reward"

    def test_to_dict_from_dict_roundtrip(self):
        m = TsallisInfModel(seed=42)
        m.train(
            covariates=np.empty((4, 0)),
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        d = m.to_dict()
        m2 = TsallisInfModel.from_dict(d)
        assert m2.treatment_labels == m.treatment_labels
        assert m2.cumulative_losses == pytest.approx(m.cumulative_losses)
        assert m2.t == m.t
        assert m2.outcome_mode == m.outcome_mode

    def test_to_dict_structure(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        d = m.to_dict()
        assert d["version"] == "1.0"
        assert d["class"] == "TsallisInfModel"
        assert "treatment_labels" in d["config"]
        assert "cumulative_losses" in d["state"]
        assert "t" in d["state"]

    def test_roundtrip_preserves_assignment(self):
        """After roundtrip, both instances produce identical probabilities."""
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        for _ in range(10):
            m.partial_fit(np.array([]), "A", response=0.8)
            m.partial_fit(np.array([]), "B", response=0.3)

        d = m.to_dict()
        m2 = TsallisInfModel.from_dict(d)

        p1 = m.compute_treatment_probs(np.array([]))
        p2 = m2.compute_treatment_probs(np.array([]))
        assert p1 == pytest.approx(p2)

    def test_from_dict_wrong_class_raises(self):
        with pytest.raises(ValueError, match="Cannot deserialize"):
            TsallisInfModel.from_dict({"class": "WrongClass"})

    def test_partial_fit(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=1.0)
        assert m.is_trained()
        assert m.t == 1

    def test_partial_fit_requires_response(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        with pytest.raises(ValueError, match="requires a response"):
            m.partial_fit(np.array([]), "A")

    def test_partial_fit_discovers_new_arm(self):
        # Labels were not fixed at construction, so new arms are admitted.
        m = TsallisInfModel(seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        m.partial_fit(np.array([]), "C", response=0.5)  # new arm
        assert "C" in m.treatment_labels
        assert "C" in m.cumulative_losses

    def test_three_treatments(self):
        m = TsallisInfModel(seed=42)
        m.train(
            covariates=np.empty((6, 0)),
            treatments=["A", "B", "C", "A", "B", "C"],
            responses=[1, 0.5, 0, 1, 0.5, 0],
        )
        assert len(m.treatment_labels) == 3
        probs = m.compute_treatment_probs(np.array([]))
        assert len(probs) == 3
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-10)

    def test_assign_treatment(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        result = m.assign_treatment(np.array([]))
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")

    def test_model_from_dict_dispatch(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        d = m.to_dict()
        restored = model_from_dict(d)
        assert isinstance(restored, TsallisInfModel)

    def test_uniform_initial_probs(self):
        """Before any asymmetric feedback, probabilities are uniform."""
        m = TsallisInfModel(treatment_labels=["A", "B", "C"], seed=42)
        # One round of equal feedback per arm
        m.partial_fit(np.array([]), "A", response=0.5)
        m.partial_fit(np.array([]), "B", response=0.5)
        m.partial_fit(np.array([]), "C", response=0.5)
        probs = m.compute_treatment_probs(np.array([]))
        # All arms got the same loss, but due to importance weighting, the
        # cumulative losses differ slightly.  Still, probs should be roughly uniform.
        for p in probs.values():
            assert abs(p - 1 / 3) < 0.15

    def test_rescaling_with_custom_bounds(self):
        """Outcome rescaling works for non-default bounds."""
        m = TsallisInfModel(
            treatment_labels=["A", "B"],
            outcome_mode="reward",
            outcome_min=0.0,
            outcome_max=10.0,
            seed=42,
        )
        # A gets max reward (10), B gets min reward (0)
        for _ in range(20):
            m.partial_fit(np.array([]), "A", response=10.0)
            m.partial_fit(np.array([]), "B", response=0.0)
        probs = m.compute_treatment_probs(np.array([]))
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
            m._is_trained = True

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
        m._is_trained = True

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
            m.partial_fit(np.array([]), "A", response=0.9)
            m.partial_fit(np.array([]), "B", response=0.4)
            m.partial_fit(np.array([]), "C", response=0.1)

        t = m.t + 1
        probs = m.compute_treatment_probs(np.array([]))
        lams = [math.sqrt(t / probs[a]) - m.cumulative_losses[a] for a in m.treatment_labels]
        assert lams == pytest.approx([lams[0]] * len(lams), rel=1e-6)


class TestTsallisInfLoggedPropensity:
    """Importance weights must use the factual logged propensity."""

    def test_model_declares_logged_propensity_support(self):
        assert TsallisInfModel.uses_logged_propensity is True
        assert ThompsonSamplingModel.uses_logged_propensity is False

    def test_partial_fit_uses_supplied_propensity(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        # reward mode: response 0.0 → loss 1.0; weight 1/0.25 = 4
        m.partial_fit(np.array([]), "A", response=0.0, propensity=0.25)
        assert m.cumulative_losses["A"] == pytest.approx(4.0)
        assert m.cumulative_losses["B"] == pytest.approx(0.0)

    def test_partial_fit_reconstructs_when_propensity_missing(self):
        """Fallback: probability recomputed from current state (0.5 for K=2)."""
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.0)
        assert m.cumulative_losses["A"] == pytest.approx(2.0)

    def test_partial_fit_rejects_out_of_range_propensity(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        for bad in (0.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="propensity must lie"):
                m.partial_fit(np.array([]), "A", response=0.5, propensity=bad)

    def test_train_uses_logged_propensities(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.train(
            covariates=np.empty((3, 0)),
            treatments=["A", "B", "A"],
            responses=[0.0, 1.0, 0.0],
            propensities=[0.25, 0.5, 0.1],
        )
        # losses: A → 1/0.25 + 1/0.1 = 14, B → 0/0.5 = 0
        assert m.cumulative_losses["A"] == pytest.approx(14.0)
        assert m.cumulative_losses["B"] == pytest.approx(0.0)
        assert m.t == 3

    def test_train_with_logged_propensities_is_order_invariant(self):
        treatments = ["A", "B", "A", "B", "A"]
        responses = [0.0, 1.0, 0.2, 0.8, 0.0]
        propensities = [0.5, 0.5, 0.3, 0.7, 0.2]

        m1 = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m1.train(
            covariates=np.empty((5, 0)),
            treatments=treatments,
            responses=responses,
            propensities=propensities,
        )

        order = [3, 0, 4, 1, 2]
        m2 = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m2.train(
            covariates=np.empty((5, 0)),
            treatments=[treatments[i] for i in order],
            responses=[responses[i] for i in order],
            propensities=[propensities[i] for i in order],
        )

        assert m2.cumulative_losses == pytest.approx(m1.cumulative_losses)

    def test_train_mixed_missing_propensities_falls_back(self):
        """A ``None`` entry reconstructs that round's probability instead."""
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.train(
            covariates=np.empty((2, 0)),
            treatments=["A", "B"],
            responses=[0.0, 0.0],
            propensities=[None, 0.25],
        )
        # A: reconstructed p = 0.5 → 2.0;  B: logged p = 0.25 → 4.0
        assert m.cumulative_losses["A"] == pytest.approx(2.0)
        assert m.cumulative_losses["B"] == pytest.approx(4.0)

    def test_train_propensities_length_mismatch_raises(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        with pytest.raises(ValueError, match="propensities"):
            m.train(
                covariates=np.empty((2, 0)),
                treatments=["A", "B"],
                responses=[0.0, 1.0],
                propensities=[0.5],
            )

    def test_batched_feedback_weights_are_unbiased(self):
        """Under batched feedback every unit was assigned by the *same* policy.

        Replaying with the logged propensities reproduces the estimator
        exactly; reconstructing from evolving model state does not.
        """
        treatments = ["A", "B"] * 25
        responses = [1.0, 0.0] * 25  # A good, B bad (reward mode)
        propensities = [0.5] * 50  # all assigned under the initial uniform policy

        factual = TsallisInfModel(treatment_labels=["A", "B"], seed=0)
        factual.train(
            covariates=np.empty((50, 0)),
            treatments=treatments,
            responses=responses,
            propensities=propensities,
        )
        reconstructed = TsallisInfModel(treatment_labels=["A", "B"], seed=0)
        reconstructed.train(
            covariates=np.empty((50, 0)),
            treatments=treatments,
            responses=responses,
        )

        # A always earned loss 0, B always loss 1, each with weight 1/0.5.
        assert factual.cumulative_losses["A"] == pytest.approx(0.0)
        assert factual.cumulative_losses["B"] == pytest.approx(25 * 1.0 / 0.5)
        assert reconstructed.cumulative_losses["B"] != pytest.approx(factual.cumulative_losses["B"])


class TestTsallisInfArmAdditions:
    """Mid-experiment arm additions are rejected or seeded conservatively."""

    def test_unknown_label_raises_when_labels_fixed(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        with pytest.raises(ValueError, match="Unknown treatment label"):
            m.partial_fit(np.array([]), "C", response=0.5)
        assert "C" not in m.treatment_labels

    def test_train_with_unknown_label_raises_when_labels_fixed(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        with pytest.raises(ValueError, match="Unknown treatment label"):
            m.train(
                covariates=np.empty((2, 0)),
                treatments=["A", "C"],
                responses=[0.5, 0.5],
            )

    def test_discovered_arm_starts_at_minimum_loss(self):
        m = TsallisInfModel(seed=42)  # labels inferred → additions allowed
        m.partial_fit(np.array([]), "A", response=1.0)  # loss 0
        m.partial_fit(np.array([]), "B", response=0.0)  # loss > 0
        min_loss = min(m.cumulative_losses.values())
        assert min_loss > 0.0 or m.cumulative_losses["A"] == 0.0

        m.partial_fit(np.array([]), "C", response=0.5, propensity=0.5)
        # C entered at the pre-existing minimum, then took its own loss.
        expected_entry = min(m.cumulative_losses["A"], m.cumulative_losses["B"])
        assert m.cumulative_losses["C"] == pytest.approx(expected_entry + 0.5 / 0.5)

    def test_discovered_arm_does_not_dominate(self):
        m = TsallisInfModel(seed=42)
        for _ in range(20):
            m.partial_fit(np.array([]), "A", response=1.0, propensity=0.5)
            m.partial_fit(np.array([]), "B", response=0.0, propensity=0.5)

        before = m.compute_treatment_probs(np.array([]))
        m.partial_fit(np.array([]), "C", response=0.5, propensity=0.05)
        after = m.compute_treatment_probs(np.array([]))

        # The new arm never exceeds the incumbent leader's probability, which
        # a zero-loss initialisation would have guaranteed it did.
        assert after["C"] <= after["A"] + 1e-9
        assert before["A"] > before["B"]

    def test_labels_fixed_flag_survives_roundtrip(self):
        fixed = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        fixed.partial_fit(np.array([]), "A", response=0.5)
        restored_fixed = TsallisInfModel.from_dict(fixed.to_dict())
        assert restored_fixed.treatment_labels_fixed is True
        with pytest.raises(ValueError, match="Unknown treatment label"):
            restored_fixed.partial_fit(np.array([]), "C", response=0.5)

        inferred = TsallisInfModel(seed=42)
        inferred.partial_fit(np.array([]), "A", response=0.5)
        restored_inferred = TsallisInfModel.from_dict(inferred.to_dict())
        assert restored_inferred.treatment_labels_fixed is False
        restored_inferred.partial_fit(np.array([]), "C", response=0.5)
        assert "C" in restored_inferred.treatment_labels

    def test_legacy_payload_without_flag_treats_labels_as_fixed(self):
        m = TsallisInfModel(treatment_labels=["A", "B"], seed=42)
        m.partial_fit(np.array([]), "A", response=0.5)
        payload = m.to_dict()
        del payload["config"]["treatment_labels_fixed"]
        restored = TsallisInfModel.from_dict(payload)
        assert restored.treatment_labels_fixed is True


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
        assert walker._value_plus == pytest.approx(2.0 * (1.0 - q))
        assert walker._value_minus == pytest.approx(-2.0 * q)

    def test_retrain_preserves_rng_stream(self):
        """Replaying a history through train() restores both the walk state and
        the RNG position, so a retrained model does not reuse draws already
        spent during live assignment."""
        d = 4
        xs = np.random.default_rng(1).standard_normal((200, d))
        labels = ["A", "B", "C"]
        qs = [0.5, 0.25, 0.25]
        live = BWDModel(treatment_labels=labels, D=d, q=qs, seed=42, initial_N=200)
        history = [_label(live.assign_treatment(xs[i])) for i in range(200)]

        retrained = BWDModel(treatment_labels=labels, D=d, q=qs, seed=42, initial_N=200)
        retrained.train(covariates=xs, treatments=history)

        live_nodes = live.to_dict()["state"]["nodes"]
        retrained_nodes = retrained.to_dict()["state"]["nodes"]
        assert live_nodes.keys() == retrained_nodes.keys()
        for idx, live_state in live_nodes.items():
            assert live_state == retrained_nodes[idx]
