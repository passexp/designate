"""Tests for model registry, BaseModel interface, and all model implementations."""

from __future__ import annotations

import numpy as np
import pytest
from designate.models import get_model_class, model_from_dict, register_model
from designate.models.base import BaseModel, ModelMetadata
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.thompson_sampling import ThompsonSamplingModel

# ── Registry ──


class TestRegistry:
    def test_lookup_fixed(self):
        assert get_model_class("fixed_probability") is FixedProbabilityModel

    def test_lookup_thompson(self):
        assert get_model_class("thompson_sampling") is ThompsonSamplingModel

    def test_lookup_dts(self):
        assert get_model_class("double_thompson_sampling") is DoubleThompsonSamplingModel

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="Unknown model type"):
            get_model_class("nonexistent")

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

        register_model("dummy_test", DummyModel)
        assert get_model_class("dummy_test") is DummyModel

    def test_model_from_dict_dispatches(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        d = m.to_dict()
        restored = model_from_dict(d)
        assert isinstance(restored, FixedProbabilityModel)

    def test_model_from_dict_unknown_class_raises(self):
        with pytest.raises(KeyError, match="Unknown model class"):
            model_from_dict({"class": "NonexistentModel"})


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
        m.train(covariates={}, treatments=["A", "B"])
        assert m.treatment_probs == pytest.approx({"A": 0.5, "B": 0.5})

    def test_compute_probs(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        probs = m.compute_treatment_probs({})
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs["A"] == pytest.approx(0.5)

    def test_compute_probs_returns_copy(self):
        m = FixedProbabilityModel(treatments=["A", "B"])
        p1 = m.compute_treatment_probs({})
        p2 = m.compute_treatment_probs({})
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
            m.partial_fit({}, "A", 1)


# ── DoubleThompsonSamplingModel ──


class TestDoubleThompsonSamplingModel:
    def test_not_trained_initially(self):
        m = DoubleThompsonSamplingModel(seed=42)
        assert not m.is_trained()

    def test_train_requires_responses(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="requires response data"):
            m.train(covariates={}, treatments=["A", "B"])

    def test_train_sets_state(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates={},
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        assert m.is_trained()
        assert m.K == 2
        assert set(m.treatment_labels) == {"A", "B"}

    def test_compute_probs_sums_to_one(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates={},
            treatments=["A", "B", "A", "B"],
            responses=[1, 0, 1, 0],
        )
        probs = m.compute_treatment_probs({})
        assert sum(probs.values()) == pytest.approx(1.0, abs=0.05)

    def test_compute_probs_untrained_raises(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="trained"):
            m.compute_treatment_probs({})

    def test_pairwise_probabilities(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates={},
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
            covariates={},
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
            covariates={},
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
        m.partial_fit({}, "A,B", response=1)
        assert m.is_trained()
        assert m.K == 2
        assert m.t == 1

    def test_partial_fit_requires_response(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="requires a response"):
            m.partial_fit({}, "A,B")

    def test_partial_fit_bad_format(self):
        m = DoubleThompsonSamplingModel(seed=42)
        with pytest.raises(ValueError, match="comma-separated pair"):
            m.partial_fit({}, "A", response=1)

    def test_three_treatments(self):
        m = DoubleThompsonSamplingModel(seed=42)
        m.train(
            covariates={},
            treatments=["A", "B", "B", "C", "A", "C"],
            responses=[1, 0, 1, 0, 1, 0],
        )
        assert m.K == 3
        probs = m.compute_treatment_probs({})
        assert len(probs) == 3
        assert sum(probs.values()) == pytest.approx(1.0, abs=0.05)


# ── BaseModel interface compliance ──


class TestBaseModelInterface:
    """Verify all model implementations satisfy the BaseModel contract."""

    MODELS_AND_CONFIGS: list[tuple[type[BaseModel], dict]] = [
        (FixedProbabilityModel, {"treatments": ["A", "B"]}),
        (ThompsonSamplingModel, {"treatment_labels": ["A", "B"], "seed": 42}),
        (DoubleThompsonSamplingModel, {"seed": 42}),
    ]

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts"],
    )
    def test_is_base_model(self, cls, kwargs):
        m = cls(**kwargs)
        assert isinstance(m, BaseModel)

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts"],
    )
    def test_has_metadata(self, cls, kwargs):
        m = cls(**kwargs)
        meta = m.get_metadata()
        assert isinstance(meta, ModelMetadata)
        assert meta.model_type is not None

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts"],
    )
    def test_validate_probabilities(self, cls, kwargs):
        m = cls(**kwargs)
        assert m.validate_probabilities({"A": 0.5, "B": 0.5})

    @pytest.mark.parametrize(
        ("cls", "kwargs"),
        MODELS_AND_CONFIGS,
        ids=["fixed", "thompson", "dts"],
    )
    def test_to_dict_has_required_keys(self, cls, kwargs):
        import contextlib

        m = cls(**kwargs)
        # Some models need training first
        if not m.is_trained():
            with contextlib.suppress(ValueError, TypeError):
                m.train(covariates={}, treatments=["A", "B"], responses=[1, 0])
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
