"""Tests for the simplified Experiment API and type constructors."""

from __future__ import annotations

import pytest

from designate import (
    BWD,
    Boolean,
    Categorical,
    ContinuousOutcome,
    DiscreteAssignment,
    DiscreteTreatments,
    DoubleThompsonSampling,
    Encoding,
    Experiment,
    FixedProbability,
    Integer,
    Normalization,
    Numeric,
    ThompsonSampling,
)

# ── Covariate constructors ──


class TestCovariateConstructors:
    def test_numeric_defaults(self):
        n = Numeric()
        assert n.min is None
        assert n.max is None
        assert n.normalize == Normalization.STANDARD
        assert n.required is False

    def test_numeric_custom(self):
        n = Numeric(min=0, max=100, normalize=Normalization.MINMAX, required=True)
        assert n.min == 0
        assert n.max == 100
        assert n.normalize == Normalization.MINMAX
        assert n.required is True

    def test_numeric_no_normalization(self):
        n = Numeric(normalize=None)
        assert n.normalize is None

    def test_integer_defaults(self):
        i = Integer()
        assert i.normalize == Normalization.STANDARD

    def test_categorical_defaults(self):
        c = Categorical()
        assert c.values is None
        assert c.encoding == Encoding.ONEHOT

    def test_categorical_with_values(self):
        c = Categorical(values=("A", "B", "C"), encoding=Encoding.ORDINAL)
        assert c.values == ("A", "B", "C")
        assert c.encoding == Encoding.ORDINAL

    def test_boolean_defaults(self):
        b = Boolean()
        assert b.required is False


# ── Model constructors ──


class TestModelConstructors:
    def test_thompson_sampling_defaults(self):
        ts = ThompsonSampling()
        assert ts.prior_alpha == 1.0
        assert ts.prior_beta == 1.0

    def test_bwd_defaults(self):
        bwd = BWD()
        assert bwd.delta == 0.05
        assert bwd.q == 0.5
        assert bwd.intercept is True
        assert bwd.phi == 1.0

    def test_fixed_probability_defaults(self):
        fp = FixedProbability()
        assert fp.treatment_probs is None

    def test_double_thompson_sampling_defaults(self):
        dts = DoubleThompsonSampling()
        assert dts.alpha == 0.5
        assert dts.n_mc == 1000


# ── Experiment with ThompsonSampling ──


class TestExperimentThompsonSampling:
    def test_minimal_creation(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
        )
        assert exp.model_version is not None
        assert exp.config.experiment.name == "experiment"

    def test_assign_returns_valid_treatment(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            covariates={"age": Numeric()},
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_get_treatment_after_assign(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        assigned = exp.assign("p1", {"x": 1.0})
        retrieved = exp.get_treatment("p1")
        assert assigned == retrieved

    def test_get_treatment_unknown_raises(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
        )
        with pytest.raises(KeyError, match="not found"):
            exp.get_treatment("nonexistent")

    def test_submit_outcome(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        exp.assign("p1", {"x": 1.0})
        exp.submit_outcome("p1", 1)

    def test_submit_outcome_unknown_raises(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
        )
        with pytest.raises(KeyError, match="not found"):
            exp.submit_outcome("nonexistent", 1)

    def test_train_and_reload(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        # Assign and submit outcomes
        for i in range(10):
            pid = f"p{i}"
            exp.assign(pid, {"x": float(i)})
            exp.submit_outcome(pid, i % 2)

        old_version = exp.model_version
        new_version = exp.train()
        assert new_version != old_version
        assert exp.model_version == new_version

    def test_multiple_covariates(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={
                "age": Numeric(min=18, max=80),
                "income": Numeric(),
                "group": Categorical(values=("X", "Y")),
                "active": Boolean(),
            },
            seed=42,
        )
        result = exp.assign("p1", {"age": 30, "income": 50000, "group": "X", "active": True})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")

    def test_custom_name(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            name="my-experiment",
        )
        assert exp.config.experiment.name == "my-experiment"

    def test_binary_outcome_default(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
        )
        assert exp.config.outcome is not None
        assert exp.config.outcome.type == "binary"

    def test_continuous_outcome(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            outcome=ContinuousOutcome(min=0, max=100),
        )
        assert exp.config.outcome is not None
        assert exp.config.outcome.type == "continuous"
        assert exp.config.outcome.min == 0
        assert exp.config.outcome.max == 100

    def test_duplicate_assign_returns_existing(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        first = exp.assign("p1", {"x": 1.0})
        second = exp.assign("p1", {"x": 999.0})
        assert first == second


# ── Experiment with BWD ──


class TestExperimentBWD:
    def test_bwd_assign(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            covariates={"age": Numeric(), "income": Numeric()},
            model=BWD(),
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0, "income": 50000.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_bwd_infers_dimension(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(), "y": Numeric(), "cat": Categorical()},
            model=BWD(),
        )
        # D should be 2 (only numeric covariates)
        assert exp.config.model.hyperparameters["D"] == 2

    def test_bwd_feature_names(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"age": Numeric(), "income": Numeric()},
            model=BWD(),
        )
        assert exp.config.model.hyperparameters["feature_names"] == ["age", "income"]


# ── Experiment with FixedProbability ──


class TestExperimentFixedProbability:
    def test_fixed_equal(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=FixedProbability(),
        )
        result = exp.assign("p1", {"x": 1.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")

    def test_fixed_custom_probs(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=FixedProbability(treatment_probs={"A": 1.0, "B": 0.0}),
        )
        result = exp.assign("p1", {"x": 1.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label == "A"


# ── Config generation ──


class TestConfigGeneration:
    def test_numeric_normalization_in_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(normalize=Normalization.MINMAX)},
        )
        cov = exp.config.covariates["x"]
        assert cov.normalization is not None
        assert cov.normalization.method == "minmax"

    def test_numeric_no_normalization_in_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(normalize=None)},
        )
        cov = exp.config.covariates["x"]
        assert cov.normalization is None

    def test_numeric_validation_in_config(self):
        from designate.config.schema import NumericValidation

        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(min=0, max=100)},
        )
        cov = exp.config.covariates["x"]
        assert isinstance(cov.validation, NumericValidation)
        assert cov.validation.min == 0
        assert cov.validation.max == 100

    def test_categorical_encoding_in_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"cat": Categorical(encoding=Encoding.ORDINAL)},
        )
        cov = exp.config.covariates["cat"]
        assert cov.encoding == "ordinal"

    def test_categorical_validation_in_config(self):
        from designate.config.schema import CategoricalValidation

        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"cat": Categorical(values=("a", "b"))},
        )
        cov = exp.config.covariates["cat"]
        assert isinstance(cov.validation, CategoricalValidation)
        assert cov.validation.allowed_values == ["a", "b"]

    def test_integer_type_in_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"count": Integer(min=0)},
        )
        cov = exp.config.covariates["count"]
        assert cov.type == "integer"

    def test_boolean_type_in_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"flag": Boolean()},
        )
        cov = exp.config.covariates["flag"]
        assert cov.type == "boolean"
