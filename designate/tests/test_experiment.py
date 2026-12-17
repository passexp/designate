"""Tests for the simplified Experiment API and type constructors."""

from __future__ import annotations

import pytest
from designate.models import FeatureModel
from designate.types import PairAssignment

from designate import (
    BWD,
    BinaryOutcome,
    Boolean,
    Categorical,
    ContinuousOutcome,
    DiscreteAssignment,
    DiscreteTreatments,
    DoubleThompsonSampling,
    Experiment,
    FixedProbability,
    LinearThompsonSampling,
    Numeric,
    OpenCategorical,
    ThompsonSampling,
    Transform,
    TsallisInf,
    Vector,
)

# ── Raw feature constructors ──


class TestRawFeatureConstructors:
    def test_constructors_are_the_config_schema(self):
        from designate.config.schema import (
            CategoricalFeature,
            NumericFeature,
            OpenCategoricalFeature,
        )

        assert Numeric is NumericFeature
        assert Categorical is CategoricalFeature
        assert OpenCategorical is OpenCategoricalFeature

    def test_numeric(self):
        n = Numeric(min=0, max=100, default=5.0)
        assert (n.min, n.max, n.default) == (0, 100, 5.0)

    def test_categorical_values(self):
        c = Categorical(values=("A", "B", "C"))
        assert c.values == ["A", "B", "C"]
        with pytest.raises(ValueError, match="values"):
            Categorical.model_validate({})
        assert OpenCategorical().encode("c", "Berlin").shape == (1,)

    def test_vector(self):
        assert Vector(dim=3).width == 3
        with pytest.raises(ValueError):
            Vector(dim=0)

    def test_old_normalize_argument_is_rejected(self):
        with pytest.raises(ValueError, match="Extra inputs"):
            Numeric(normalize="standard")  # ty: ignore[unknown-argument]  (tested)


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
            raw_features={"x": Numeric()},
        )
        assert exp.model_version is not None
        assert exp.config.experiment.name == "experiment"

    def test_assign_returns_valid_treatment(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            raw_features={"age": Numeric()},
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_get_treatment_after_assign(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=42,
        )
        assigned = exp.assign("p1", {"x": 1.0})
        retrieved = exp.get_treatment("p1")
        assert assigned == retrieved

    def test_get_treatment_unknown_raises(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
        )
        with pytest.raises(KeyError, match="not been assigned"):
            exp.get_treatment("nonexistent")

    def test_submit_outcome(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=42,
        )
        exp.assign("p1", {"x": 1.0})
        exp.submit_outcome("p1", 1)

    def test_submit_outcome_unknown_raises(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
        )
        with pytest.raises(KeyError, match="not been assigned"):
            exp.submit_outcome("nonexistent", 1)

    def test_train_and_reload(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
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

    def test_multiple_raw_features(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={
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
            raw_features={"x": Numeric()},
            name="my-experiment",
        )
        assert exp.config.experiment.name == "my-experiment"

    def test_no_outcome_block_by_default(self):
        """Any finite number is accepted unless an outcome type is given."""
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
        )
        assert exp.config.outcome is None
        exp.assign("u1", {"x": 1.0})
        exp.submit_outcome("u1", 0.25)

    def test_binary_outcome_is_enforced(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            outcome=BinaryOutcome(),
        )
        exp.assign("u1", {"x": 1.0})
        with pytest.raises(ValueError, match="0 or 1"):
            exp.submit_outcome("u1", 0.25)

    def test_double_thompson_sampling_end_to_end(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B", "C")),
            raw_features={"x": Numeric()},
            model=DoubleThompsonSampling(n_mc=50),
        )
        pair = exp.assign("u1", {"x": 1.0})
        assert isinstance(pair, PairAssignment)
        with pytest.raises(ValueError, match="DTS response"):
            exp.submit_outcome("u1", 1)
        exp.submit_outcome("u1", pair.first)
        exp.train()

    def test_continuous_outcome(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            outcome=ContinuousOutcome(min=0, max=100),
        )
        assert exp.config.outcome is not None
        assert exp.config.outcome.type == "continuous"
        assert exp.config.outcome.min == 0
        assert exp.config.outcome.max == 100

    def test_duplicate_assign_returns_existing(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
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
            raw_features={"age": Numeric(), "income": Numeric()},
            model=BWD(),
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0, "income": 50000.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_bwd_dimension_is_the_feature_width(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={
                "x": Numeric(),
                "y": Numeric(),
                "cat": Categorical(values=("a", "b", "c")),
            },
            model=BWD(),
        )
        assert "D" not in exp.config.model.hyperparameters
        model = exp._assignment_svc.model
        assert isinstance(model, FeatureModel)
        assert model.D == len(exp._assignment_svc.feature_names) == 5

    @pytest.mark.parametrize("model", [BWD(), LinearThompsonSampling(n_mc=50)])
    def test_feature_models_with_categorical_and_boolean(self, model):
        """Regression: D used to count numeric raw features only, so assign() crashed."""
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={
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
            raw_features={"age": Numeric(), "income": Numeric()},
            model=BWD(),
        )
        assert "feature_names" not in exp.config.model.hyperparameters


# ── Experiment with FixedProbability ──


class TestExperimentFixedProbability:
    def test_fixed_equal(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            model=FixedProbability(),
        )
        result = exp.assign("p1", {"x": 1.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("A", "B")

    def test_fixed_custom_probs(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            model=FixedProbability(treatment_probs={"A": 1.0, "B": 0.0}),
        )
        result = exp.assign("p1", {"x": 1.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label == "A"


# ── Config generation ──


class TestConfigGeneration:
    def test_raw_features_are_stored_as_given(self):
        covs = {"x": Numeric(min=0, max=100), "cat": Categorical(values=("a", "b"))}
        exp = Experiment(treatments=DiscreteTreatments(labels=("A", "B")), raw_features=covs)
        assert exp.config.raw_features == covs

    def test_features_and_output(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric(), "y": Numeric(), "flag": Boolean()},
            transforms={"xy": Transform(inputs=["x", "y"], steps=["standard"])},
            output=["xy", "flag"],
        )
        assert exp.config.output == ["xy", "flag"]
        assert exp._assignment_svc.feature_names == ["x", "y", "flag"]

    def test_invalid_graph_rejected_at_construction(self):
        with pytest.raises(ValueError, match="cycle"):
            Experiment(
                treatments=DiscreteTreatments(labels=("A", "B")),
                raw_features={"x": Numeric()},
                transforms={"a": Transform(inputs=["b"]), "b": Transform(inputs=["a"])},
                output="a",
            )

    def test_seed_goes_to_model_config(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=11,
        )
        assert exp.config.model.seed == 11

    def test_train_keeps_normalizer_statistics(self):
        """Regression: Experiment.train() used to reset the feature-graph statistics."""
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            transforms={"s": Transform(inputs=["x"], steps=["standard"])},
            output="s",
            seed=0,
        )
        for i in range(10):
            exp.assign(f"p{i}", {"x": float(i)})
            exp.submit_outcome(f"p{i}", i % 2)
        before = exp._assignment_svc._preprocessor.to_json()
        exp.train()
        assert exp._assignment_svc._preprocessor.to_json() == before


# ── Notebook helpers ──


class TestNotebookHelpers:
    def test_repr(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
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
            raw_features={"x": Numeric()},
        )
        assert exp.n_participants == 0

    def test_n_participants_after_assign(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=42,
        )
        exp.assign("p1", {"x": 1.0})
        exp.assign("p2", {"x": 2.0})
        assert exp.n_participants == 2

    def test_predict_returns_probs(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=42,
        )
        probs = exp.predict({"x": 5.0})
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05

    def test_predict_does_not_create_participant(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            seed=42,
        )
        exp.predict({"x": 5.0})
        assert exp.n_participants == 0

    def test_predict_fixed_probability(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            model=FixedProbability(treatment_probs={"A": 0.7, "B": 0.3}),
        )
        probs = exp.predict({"x": 1.0})
        assert abs(probs["A"] - 0.7) < 1e-6
        assert abs(probs["B"] - 0.3) < 1e-6

    def test_predict_bwd(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric(), "y": Numeric()},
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
            raw_features={"x": Numeric()},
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
            raw_features={"x": Numeric(), "y": Numeric()},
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
            raw_features={"x": Numeric()},
            model=TsallisInf(),
        )
        assert exp.model_version is not None
        assert exp.config.experiment.name == "experiment"

    def test_assign_returns_valid_treatment(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("control", "treatment")),
            raw_features={"age": Numeric()},
            model=TsallisInf(),
            seed=42,
        )
        result = exp.assign("p1", {"age": 30.0})
        assert isinstance(result, DiscreteAssignment)
        assert result.label in ("control", "treatment")

    def test_submit_outcome_and_train(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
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
            raw_features={"x": Numeric()},
            model=TsallisInf(),
            seed=42,
        )
        probs = exp.predict({"x": 5.0})
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 0.05

    def test_custom_outcome_mode(self):
        exp = Experiment(
            treatments=DiscreteTreatments(labels=("A", "B")),
            raw_features={"x": Numeric()},
            model=TsallisInf(outcome_mode="loss", outcome_min=0.0, outcome_max=10.0),
            seed=42,
        )
        assert exp.config.model.hyperparameters["outcome_mode"] == "loss"
        assert exp.config.model.hyperparameters["outcome_min"] == 0.0
        assert exp.config.model.hyperparameters["outcome_max"] == 10.0


def test_experiment_without_raw_features():
    """Regression: an empty raw-feature schema crashed at the first assignment."""
    exp = Experiment(
        treatments=DiscreteTreatments(labels=["a", "b"]), raw_features={}, model=ThompsonSampling()
    )
    assert exp.assign("u1", {}).to_label() in {"a", "b"}
    exp.submit_outcome("u1", 1)
    exp.train()
