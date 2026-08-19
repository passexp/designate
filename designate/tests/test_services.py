"""Tests for AssignmentService, MonitorService, and ModelUpdateService."""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    MonitoringConfig,
    Normalization,
    NormalizationConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import deserialize_model, serialize_model
from designate.models.tsallis_inf import TsallisInfModel
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.memory import MemoryStorage
from designate.types import DiscreteAssignment

# ── Fixtures ──


@pytest.fixture()
def config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        covariates={
            "age": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def _seed_model(storage: MemoryStorage, treatments: list[str] | None = None) -> str:
    """Save a FixedProbabilityModel to storage and return the version."""
    if treatments is None:
        treatments = ["A", "B"]
    model = FixedProbabilityModel(treatments=treatments)
    version = "v20260101T000000"
    storage.save_model(version, serialize_model(model))
    return version


# ── AssignmentService ──


class TestAssignmentService:
    def test_assign_persists_to_db(self, config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        treatment = svc.assign("p1", {"age": 30})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

        row = db.get_participant("p1", ["treatment", "raw_data", "processed_data"])
        assert row is not None
        assert row["treatment"] in ("A", "B")
        assert row["raw_data"]["age"] == 30

    def test_assign_without_model_raises(self, config, db, storage):
        svc = AssignmentService(config, db, storage)
        with pytest.raises(RuntimeError, match="No model loaded"):
            svc.assign("p1", {"age": 30})

    def test_load_model_no_versions_raises(self, config, db, storage):
        svc = AssignmentService(config, db, storage)
        with pytest.raises(RuntimeError, match="No model versions"):
            svc.load_model()

    def test_load_specific_version(self, config, db, storage):
        v = _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model(v)
        assert svc.model_version == v

    def test_load_latest_version(self, config, db, storage):
        _seed_model(storage)
        v2 = "v20260201T000000"
        model = FixedProbabilityModel(treatments=["A", "B"])
        storage.save_model(v2, serialize_model(model))

        svc = AssignmentService(config, db, storage)
        svc.load_model()
        assert svc.model_version == v2

    def test_multiple_assignments(self, config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        for i in range(10):
            t = svc.assign(f"p{i}", {"age": 20 + i})
            assert isinstance(t, DiscreteAssignment)
            assert t.label in ("A", "B")

        assert db.count_participants() == 10


# ── MonitorService ──


class TestMonitorService:
    def test_no_responses_returns_none(self, config, db):
        svc = MonitorService(config, db, batch_size=5, retrain_threshold=20)
        assert svc.check_thresholds() == MonitorAction.NONE

    def test_below_batch_returns_none(self, config, db):
        for i in range(3):
            db.upsert_participant(
                f"p{i}",
                {"response": "yes", "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat()},
            )
        svc = MonitorService(config, db, batch_size=5, retrain_threshold=20)
        assert svc.check_thresholds() == MonitorAction.NONE

    def test_at_batch_returns_batch_update(self, config, db):
        for i in range(5):
            db.upsert_participant(
                f"p{i}",
                {"response": "yes", "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat()},
            )
        svc = MonitorService(config, db, batch_size=5, retrain_threshold=20)
        assert svc.check_thresholds() == MonitorAction.BATCH_UPDATE

    def test_at_retrain_returns_full_retrain(self, config, db):
        for i in range(20):
            db.upsert_participant(
                f"p{i}",
                {"response": "yes", "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat()},
            )
        svc = MonitorService(config, db, batch_size=5, retrain_threshold=20)
        assert svc.check_thresholds() == MonitorAction.FULL_RETRAIN

    def test_checkpoint_resets_count(self, config, db):
        checkpoint_time = datetime(2026, 1, 15, tzinfo=UTC)
        for i in range(10):
            db.upsert_participant(
                f"old{i}",
                {
                    "response": "yes",
                    "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
            )
        db.insert_checkpoint(checkpoint_time)

        # Only 2 new responses after checkpoint
        for i in range(2):
            db.upsert_participant(
                f"new{i}",
                {
                    "response": "yes",
                    "response_time": datetime(2026, 2, 1, tzinfo=UTC).isoformat(),
                },
            )

        svc = MonitorService(config, db, batch_size=5, retrain_threshold=20)
        assert svc.check_thresholds() == MonitorAction.NONE

    def test_reads_thresholds_from_config_monitoring(self, db):
        """When config.monitoring is set and no kwargs, use config values."""
        cfg = ExperimentConfig(
            experiment=ExperimentMetadata(name="test"),
            covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
            treatments=TreatmentConfig(labels=["A", "B"]),
            model=ModelConfig(
                type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
            ),
            monitoring=MonitoringConfig(batch_size=3, retrain_threshold=10),
        )
        for i in range(3):
            db.upsert_participant(
                f"p{i}",
                {"response": "yes", "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat()},
            )
        svc = MonitorService(cfg, db)
        assert svc.check_thresholds() == MonitorAction.BATCH_UPDATE

    def test_kwargs_override_config_monitoring(self, db):
        """Explicit kwargs take precedence over config.monitoring."""
        cfg = ExperimentConfig(
            experiment=ExperimentMetadata(name="test"),
            covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
            treatments=TreatmentConfig(labels=["A", "B"]),
            model=ModelConfig(
                type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
            ),
            monitoring=MonitoringConfig(batch_size=3, retrain_threshold=10),
        )
        for i in range(5):
            db.upsert_participant(
                f"p{i}",
                {"response": "yes", "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat()},
            )
        # Config says batch_size=3 (would trigger), but kwarg overrides to 10
        svc = MonitorService(cfg, db, batch_size=10, retrain_threshold=100)
        assert svc.check_thresholds() == MonitorAction.NONE

    def test_defaults_when_no_monitoring_config(self, config, db):
        """Without config.monitoring or kwargs, built-in defaults apply."""
        svc = MonitorService(config, db)
        assert svc._batch_size == 50
        assert svc._retrain_threshold == 500


@pytest.fixture()
def ts_config() -> ExperimentConfig:
    """Thompson Sampling config for outcome-time ModelUpdateService tests."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="ts-test"),
        covariates={
            "age": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.THOMPSON_SAMPLING,
            hyperparameters={
                "treatment_labels": ["A", "B"],
                "prior_alpha": 1.0,
                "prior_beta": 1.0,
            },
        ),
    )


# ── ModelUpdateService ──


class TestModelUpdateService:
    def _insert_labelled_data(self, db, n=5, response_time=None):
        """Insert n participants with responses."""
        if response_time is None:
            response_time = datetime(2026, 1, 1, tzinfo=UTC)
        tag = response_time.strftime("%m%d")
        for i in range(n):
            db.upsert_participant(
                f"p{tag}_{i}",
                {
                    "processed_data": {"age": 25.0 + i},
                    "treatment": "A" if i % 2 == 0 else "B",
                    "response": str(0.5 + 0.1 * i),
                    "response_time": response_time.isoformat(),
                },
            )

    def test_train_produces_version(self, config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(config, db, storage)
        version = svc.train()
        assert version.startswith("v")
        assert storage.get_latest_version() == version

    def test_train_model_is_loadable(self, config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(config, db, storage)
        version = svc.train()

        data = storage.load_model(version)
        model = deserialize_model(data)
        assert isinstance(model, FixedProbabilityModel)

    def test_train_no_data_raises(self, ts_config, db, storage):
        svc = ModelUpdateService(ts_config, db, storage)
        with pytest.raises(RuntimeError, match="No training data"):
            svc.train()

    def test_train_inserts_checkpoint(self, config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(config, db, storage)
        svc.train()
        assert db.get_latest_checkpoint() is not None

    def test_batch_update_falls_back_to_full(self, config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(config, db, storage)
        version = svc.batch_update()
        assert storage.get_latest_version() == version

    def test_batch_update_uses_new_data_after_checkpoint(self, ts_config, db, storage):
        import time

        # Insert old data and train — creates checkpoint at now()
        self._insert_labelled_data(db, n=5, response_time=datetime(2025, 1, 1, tzinfo=UTC))
        svc = ModelUpdateService(ts_config, db, storage)
        v1 = svc.train()

        # Wait so the next version string differs (second-precision)
        time.sleep(1.1)

        # Insert new data with current time (after checkpoint)
        new_time = datetime.now(UTC)
        self._insert_labelled_data(db, n=3, response_time=new_time)
        v2 = svc.batch_update()
        assert v2 != v1
        assert storage.get_latest_version() == v2
        assert len(storage.list_versions()) == 2

    def test_batch_update_no_new_data_raises(self, ts_config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(ts_config, db, storage)
        svc.train()

        with pytest.raises(RuntimeError, match="No new data"):
            svc.batch_update()


# ── ModelUpdateService with update_semantics branching ──


@pytest.fixture()
def bwd_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="bwd-test"),
        covariates={
            "x": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.BWD,
            hyperparameters={
                "treatment_labels": ["A", "B"],
                "D": 1,
                "seed": 42,
            },
        ),
    )


class TestModelUpdateServiceBWD:
    """Verify ModelUpdateService handles assignment-time models correctly."""

    def test_train_uses_created_at_ordering(self, bwd_config, db, storage):
        """BWD train() should query by created_at, not response_time."""
        # p0 created first but responded last; p1 created second but responded first
        db.upsert_participant(
            "p0",
            {
                "processed_data": {"x": 1.0},
                "treatment": "A",
                "response": "y",
                "created_at": "2025-01-01T00:00:00.000Z",
                "response_time": "2026-01-02T00:00:00.000Z",
            },
        )
        db.upsert_participant(
            "p1",
            {
                "processed_data": {"x": 2.0},
                "treatment": "B",
                "response": "n",
                "created_at": "2025-01-02T00:00:00.000Z",
                "response_time": "2026-01-01T00:00:00.000Z",
            },
        )

        svc = ModelUpdateService(bwd_config, db, storage)
        version = svc.train()
        assert version.startswith("v")

        # Model should be loadable
        data = storage.load_model(version)
        model = deserialize_model(data)
        assert model.__class__.__name__ == "BWDModel"

    def test_train_includes_units_without_responses(self, bwd_config, db, storage):
        """BWD train() should include units that haven't responded yet."""
        db.upsert_participant(
            "p0",
            {
                "processed_data": {"x": 1.0},
                "treatment": "A",
                "created_at": "2025-01-01T00:00:00.000Z",
            },
        )
        db.upsert_participant(
            "p1",
            {
                "processed_data": {"x": 2.0},
                "treatment": "B",
                "created_at": "2025-01-02T00:00:00.000Z",
            },
        )

        svc = ModelUpdateService(bwd_config, db, storage)
        version = svc.train()
        assert version.startswith("v")
        assert storage.get_latest_version() == version

    def test_batch_update_falls_through_to_train(self, bwd_config, db, storage):
        """batch_update() for BWD should do a full retrain."""
        db.upsert_participant(
            "p0",
            {
                "processed_data": {"x": 1.0},
                "treatment": "A",
                "created_at": "2025-01-01T00:00:00.000Z",
            },
        )
        svc = ModelUpdateService(bwd_config, db, storage)
        version = svc.batch_update()
        assert version.startswith("v")
        assert storage.get_latest_version() == version


@pytest.fixture()
def tsallis_config() -> ExperimentConfig:
    """Tsallis-INF config — an outcome-time model that uses logged propensities."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="tsallis-test"),
        covariates={
            "age": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.TSALLIS_INF,
            hyperparameters={
                "treatment_labels": ["A", "B"],
                "outcome_mode": "loss",
                "seed": 42,
            },
        ),
    )


class TestModelUpdateServiceLoggedPropensity:
    """ModelUpdateService must pass persisted assignment_probs through."""

    @staticmethod
    def _insert(db, pid, treatment, response, probs, created_at, response_time):
        fields = {
            "processed_data": {"age": 30.0},
            "treatment": treatment,
            "response": str(response),
            "created_at": created_at,
            "response_time": response_time,
        }
        if probs is not None:
            fields["assignment_probs"] = probs
        db.upsert_participant(pid, fields)

    def test_train_uses_logged_propensities(self, tsallis_config, db, storage):
        # Both units were assigned under p = 0.25 for their arm; with loss mode
        # the importance-weighted losses are response / 0.25.
        self._insert(
            db,
            "p0",
            "A",
            0.0,
            {"A": 0.25, "B": 0.75},
            "2025-01-01T00:00:00.000Z",
            "2026-01-01T00:00:00.000Z",
        )
        self._insert(
            db,
            "p1",
            "B",
            1.0,
            {"A": 0.75, "B": 0.25},
            "2025-01-02T00:00:00.000Z",
            "2026-01-02T00:00:00.000Z",
        )

        svc = ModelUpdateService(tsallis_config, db, storage)
        version = svc.train()
        model = deserialize_model(storage.load_model(version))
        assert isinstance(model, TsallisInfModel)

        assert model.cumulative_losses["A"] == pytest.approx(0.0)
        assert model.cumulative_losses["B"] == pytest.approx(4.0)

    def test_train_without_logged_probs_falls_back(self, tsallis_config, db, storage):
        """Legacy rows with no assignment_probs reconstruct the probability."""
        self._insert(
            db,
            "p0",
            "B",
            1.0,
            None,
            "2025-01-01T00:00:00.000Z",
            "2026-01-01T00:00:00.000Z",
        )

        svc = ModelUpdateService(tsallis_config, db, storage)
        model = deserialize_model(storage.load_model(svc.train()))
        assert isinstance(model, TsallisInfModel)
        # Reconstructed p = 0.5 for the first round with K = 2.
        assert model.cumulative_losses["B"] == pytest.approx(2.0)

    def test_batch_update_uses_logged_propensities(self, tsallis_config, db, storage):
        import time

        self._insert(
            db,
            "p0",
            "A",
            0.0,
            {"A": 0.5, "B": 0.5},
            "2025-01-01T00:00:00.000Z",
            "2025-01-01T00:00:00.000Z",
        )
        svc = ModelUpdateService(tsallis_config, db, storage)
        v1 = svc.train()
        time.sleep(1.1)

        now = datetime.now(UTC).isoformat()
        self._insert(db, "p1", "B", 1.0, {"A": 0.9, "B": 0.1}, now, now)

        # Fail loudly if the incremental path silently falls back to a retrain.
        def _no_retrain() -> str:
            raise AssertionError("batch_update fell back to a full retrain")

        svc.train = _no_retrain  # type: ignore[method-assign]
        v2 = svc.batch_update()
        assert v2 != v1

        model = deserialize_model(storage.load_model(v2))
        assert isinstance(model, TsallisInfModel)
        # Incremental update weighted the new observation by the logged 0.1.
        assert model.cumulative_losses["B"] == pytest.approx(10.0)
        assert model.t == 2


class TestModelUpdateServiceStatic:
    """Verify ModelUpdateService handles static models correctly."""

    def test_train_static_no_data_needed(self, config, db, storage):
        """Static model train() should succeed without any participants."""
        svc = ModelUpdateService(config, db, storage)
        version = svc.train()
        assert version.startswith("v")
        assert storage.get_latest_version() == version

    def test_batch_update_returns_existing_version(self, config, db, storage):
        """batch_update() for static models returns existing version."""
        svc = ModelUpdateService(config, db, storage)
        v1 = svc.train()
        v2 = svc.batch_update()
        assert v2 == v1


# ── End-to-end flow ──


class TestEndToEnd:
    """Integration: submit covariates → assign → record response → train → reassign."""

    def test_full_cycle(self, config, db, storage):
        # 1. Seed initial model
        _seed_model(storage)

        # 2. Assignment
        assign_svc = AssignmentService(config, db, storage)
        assign_svc.load_model()
        for i in range(10):
            assign_svc.assign(f"p{i}", {"age": 20 + i})

        # 3. Record responses
        for i in range(10):
            db.upsert_participant(
                f"p{i}",
                {
                    "response": "yes" if i % 2 == 0 else "no",
                    "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
            )

        # 4. Monitor detects threshold
        monitor = MonitorService(config, db, batch_size=5, retrain_threshold=100)
        assert monitor.check_thresholds() == MonitorAction.BATCH_UPDATE

        # 5. Train new model
        update_svc = ModelUpdateService(config, db, storage)
        new_version = update_svc.train()

        # 6. Load new model and assign
        assign_svc.load_model(new_version)
        assert assign_svc.model_version == new_version
        t = assign_svc.assign("p_new", {"age": 35})
        assert isinstance(t, DiscreteAssignment)
        assert t.label in ("A", "B")


# ── AssignmentService with normalizers (designate-a4k) ──


@pytest.fixture()
def norm_config() -> ExperimentConfig:
    """Config with standard normalization on a numeric covariate."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="norm-experiment"),
        covariates={
            "age": CovariateConfig(
                type=CovariateType.NUMERIC,
                normalization=NormalizationConfig(method=Normalization.STANDARD),
            ),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


@pytest.fixture()
def mixed_norm_config() -> ExperimentConfig:
    """Config with different normalization methods per covariate (per-covariate mode)."""
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="mixed-norm-experiment"),
        covariates={
            "age": CovariateConfig(
                type=CovariateType.NUMERIC,
                normalization=NormalizationConfig(method=Normalization.STANDARD),
            ),
            "income": CovariateConfig(
                type=CovariateType.NUMERIC,
                normalization=NormalizationConfig(method=Normalization.MINMAX),
            ),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


class TestAssignmentServiceNormalization:
    """Test normalizer pipeline and per-covariate normalizer code paths."""

    def test_assign_with_pipeline_normalization(self, norm_config, db, storage):
        """Pipeline normalization path is exercised during assign()."""
        _seed_model(storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()

        # Pipeline should be initialized
        assert svc._pipeline is not None

        treatment = svc.assign("p1", {"age": 30})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

        row = db.get_participant("p1", ["processed_data"])
        assert row is not None
        # After standard normalization with a single observation, the normalized
        # value is 0.0 (mean=30, std=0 → transform returns 0 for first obs)
        assert "age" in row["processed_data"]

    def test_assign_with_per_covariate_normalization(self, mixed_norm_config, db, storage):
        """Per-covariate normalizer path is exercised when methods differ."""
        _seed_model(storage)
        svc = AssignmentService(mixed_norm_config, db, storage)
        svc.load_model()

        # Per-covariate normalizers should be initialized (pipeline raises ValueError
        # for mixed methods)
        assert svc._normalizers is not None
        assert svc._pipeline is None

        treatment = svc.assign("p1", {"age": 30, "income": 50000})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

        row = db.get_participant("p1", ["processed_data"])
        assert row is not None
        assert "age" in row["processed_data"]
        assert "income" in row["processed_data"]

    def test_normalizer_updates_across_assignments(self, norm_config, db, storage):
        """Pipeline state changes across multiple assignments."""
        _seed_model(storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()

        # Assign multiple participants with different ages
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + i * 10})

        # After 5 observations, normalized values should vary
        rows = [db.get_participant(f"p{i}", ["processed_data"]) for i in range(5)]
        ages = [r["processed_data"]["age"] for r in rows]
        # Not all normalized values should be the same (pipeline has learned a distribution)
        assert len(set(ages)) > 1

    def test_save_and_load_pipeline_normalizer(self, norm_config, db, storage):
        """Pipeline normalizer state persists and restores across model loads."""
        _seed_model(storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()

        # Make assignments to build normalizer state
        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + i * 10})

        # Save normalizer
        svc.save_normalizer()

        # Create fresh service and load model (should restore normalizer)
        svc2 = AssignmentService(norm_config, db, storage)
        svc2.load_model()

        # Restored pipeline should exist
        assert svc2._pipeline is not None

        # Assign another participant — should use restored normalizer state
        treatment = svc2.assign("p_new", {"age": 35})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

    def test_save_and_load_per_covariate_normalizer(self, mixed_norm_config, db, storage):
        """Per-covariate normalizers persist and restore across model loads."""
        _seed_model(storage)
        svc = AssignmentService(mixed_norm_config, db, storage)
        svc.load_model()

        for i in range(5):
            svc.assign(f"p{i}", {"age": 20 + i * 10, "income": 30000 + i * 10000})

        svc.save_normalizer()

        # Create fresh service and load model
        svc2 = AssignmentService(mixed_norm_config, db, storage)
        svc2.load_model()

        assert svc2._normalizers is not None
        assert "age" in svc2._normalizers
        assert "income" in svc2._normalizers

        treatment = svc2.assign("p_new", {"age": 35, "income": 55000})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

    def test_save_normalizer_without_model_raises(self, norm_config, db, storage):
        """save_normalizer() raises when no model is loaded."""
        svc = AssignmentService(norm_config, db, storage)
        with pytest.raises(RuntimeError, match="No model loaded"):
            svc.save_normalizer()

    def test_load_model_with_no_persisted_normalizer_uses_fresh(self, norm_config, db, storage):
        """Loading a model version with no persisted normalizer uses fresh pipeline."""
        _seed_model(storage)
        svc = AssignmentService(norm_config, db, storage)
        svc.load_model()

        # Pipeline should be fresh (no saved normalizer for this version)
        assert svc._pipeline is not None
        treatment = svc.assign("p1", {"age": 30})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")
