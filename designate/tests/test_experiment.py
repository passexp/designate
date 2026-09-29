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
    LinearThompsonSampling,
    Normalization,
    Numeric,
    ThompsonSampling,
    TsallisInf,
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

    def test_categorical_n_features_out_zero_raises(self):
        with pytest.raises(ValueError, match="n_features_out must be >= 1"):
            Categorical(encoding=Encoding.HASHING, n_features_out=0)

    def test_categorical_n_features_out_negative_raises(self):
        with pytest.raises(ValueError, match="n_features_out must be >= 1"):
            Categorical(encoding=Encoding.HASHING, n_features_out=-1)

    def test_categorical_hashing_valid(self):
        c = Categorical(encoding=Encoding.HASHING, n_features_out=16)
        assert c.n_features_out == 16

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
        assert bwd.q is None
        assert bwd.intercept is True
        assert bwd.phi == 1.0

    def test_fixed_probability_defaults(self):
        fp = FixedProbability()
        assert fp.treatment_probs is None

    def test_double_thompson_sampling_defaults(self):
        dts = DoubleThompsonSampling()
        assert dts.alpha == 0.5
        assert dts.n_mc == 1000

    def test_tsallis_inf_defaults(self):
        ti = TsallisInf()
        assert ti.outcome_mode == "reward"
        assert ti.outcome_min == 0.0
        assert ti.outcome_max == 1.0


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
        with pytest.raises(KeyError, match="not been assigned"):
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

    def test_bwd_dimension_is_the_feature_width(self):
        from designate.preprocessing import get_feature_order

        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(), "y": Numeric(), "cat": Categorical(values=("a", "b", "c"))},
            model=BWD(),
        )
        assert "D" not in exp.config.model.hyperparameters
        assert exp._assignment_svc._model.D == len(get_feature_order(exp.config)) == 5

    @pytest.mark.parametrize("model", [BWD(), LinearThompsonSampling(n_mc=50)])
    def test_covariate_models_with_categorical_and_boolean(self, model):
        """Regression: D used to count numeric covariates only, so assign() crashed."""
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={
                "x": Numeric(),
                "flag": Boolean(),
                "cat": Categorical(values=("a", "b", "c")),
            },
            model=model,
            seed=0,
        )
        for i in range(6):
            exp.assign(f"p{i}", {"x": float(i), "flag": i % 2 == 0, "cat": "abc"[i % 3]})
            exp.submit_outcome(f"p{i}", i % 2)
        exp.train()
        exp.assign("p-next", {"x": 1.0, "flag": True, "cat": "a"})

    def test_bwd_no_feature_names_in_hyperparams(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"age": Numeric(), "income": Numeric()},
            model=BWD(),
        )
        assert "feature_names" not in exp.config.model.hyperparameters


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


# ── Notebook helpers ──


class TestNotebookHelpers:
    def test_repr(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            name="demo",
            seed=42,
        )
        r = repr(exp)
        assert "demo" in r
        assert "thompson_sampling" in r
        assert "A" in r and "B" in r
        assert "x" in r
        assert "n_participants=0" in r

    def test_n_participants_zero(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
        )
        assert exp.n_participants == 0

    def test_n_participants_after_assign(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        exp.assign("p1", {"x": 1.0})
        exp.assign("p2", {"x": 2.0})
        assert exp.n_participants == 2

    def test_predict_returns_probs(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        probs = exp.predict({"x": 5.0})
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05

    def test_predict_does_not_create_participant(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        exp.predict({"x": 5.0})
        assert exp.n_participants == 0

    def test_predict_fixed_probability(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=FixedProbability(treatment_probs={"A": 0.7, "B": 0.3}),
        )
        probs = exp.predict({"x": 1.0})
        assert abs(probs["A"] - 0.7) < 1e-6
        assert abs(probs["B"] - 0.3) < 1e-6

    def test_predict_bwd(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(), "y": Numeric()},
            model=BWD(),
            seed=42,
        )
        probs = exp.predict({"x": 1.0, "y": 2.0})
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05


# ── Assignment probabilities persistence ──


class TestAssignmentProbsPersistence:
    def test_assignment_probs_stored_thompson(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            seed=42,
        )
        exp.assign("p1", {"x": 1.0})
        row = exp._db.get_participant("p1", ["assignment_probs"])
        assert row is not None
        probs = row["assignment_probs"]
        assert isinstance(probs, dict)
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05

    def test_assignment_probs_stored_bwd(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric(), "y": Numeric()},
            model=BWD(),
            seed=42,
        )
        exp.assign("p1", {"x": 1.0, "y": 2.0})
        row = exp._db.get_participant("p1", ["assignment_probs"])
        assert row is not None
        probs = row["assignment_probs"]
        assert isinstance(probs, dict)
        assert set(probs.keys()) == {"A", "B"}


# ── Experiment with TsallisInf ──


class TestExperimentTsallisInf:
    def test_creation(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=TsallisInf(),
        )
        assert exp.model_version is not None
        assert exp.config.experiment.name == "experiment"

    def test_assign_returns_valid_treatment(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            covariates={"age": Numeric()},
            model=TsallisInf(),
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_submit_outcome_and_train(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=TsallisInf(),
            seed=42,
        )
        for i in range(10):
            pid = f"p{i}"
            exp.assign(pid, {"x": float(i)})
            exp.submit_outcome(pid, i % 2)

        old_version = exp.model_version
        new_version = exp.train()
        assert new_version != old_version
        assert exp.model_version == new_version

    def test_predict_returns_probs(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=TsallisInf(),
            seed=42,
        )
        probs = exp.predict({"x": 5.0})
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05

    def test_custom_outcome_mode(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            covariates={"x": Numeric()},
            model=TsallisInf(outcome_mode="loss", outcome_min=0.0, outcome_max=10.0),
            seed=42,
        )
        assert exp.config.model.hyperparameters["outcome_mode"] == "loss"
        assert exp.config.model.hyperparameters["outcome_min"] == 0.0
        assert exp.config.model.hyperparameters["outcome_max"] == 10.0
