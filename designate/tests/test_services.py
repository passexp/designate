"""Tests for AssignmentService, MonitorService, and ModelUpdateService."""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from designate.config.schema import (
    CovariateConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models.fixed import FixedProbabilityModel
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.memory import MemoryStorage

# ── Fixtures ──


@pytest.fixture()
def config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        covariates={
            "age": CovariateConfig(type="numeric"),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(type="fixed_probability", hyperparameters={"treatments": ["A", "B"]}),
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
    storage.save_model(version, json.dumps(model.to_dict()).encode())
    return version


# ── AssignmentService ──


class TestAssignmentService:
    def test_assign_persists_to_db(self, config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        treatment = svc.assign("p1", {"age": 30})
        assert treatment in ("A", "B")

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
        storage.save_model(v2, json.dumps(model.to_dict()).encode())

        svc = AssignmentService(config, db, storage)
        svc.load_model()
        assert svc.model_version == v2

    def test_multiple_assignments(self, config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        for i in range(10):
            t = svc.assign(f"p{i}", {"age": 20 + i})
            assert t in ("A", "B")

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
                    "response": "good",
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
        from designate.models import model_from_dict

        model = model_from_dict(json.loads(data))
        assert isinstance(model, FixedProbabilityModel)

    def test_train_no_data_raises(self, config, db, storage):
        svc = ModelUpdateService(config, db, storage)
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

    def test_batch_update_uses_new_data_after_checkpoint(self, config, db, storage):
        import time

        # Insert old data and train — creates checkpoint at now()
        self._insert_labelled_data(db, n=5, response_time=datetime(2025, 1, 1, tzinfo=UTC))
        svc = ModelUpdateService(config, db, storage)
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

    def test_batch_update_no_new_data_raises(self, config, db, storage):
        self._insert_labelled_data(db)
        svc = ModelUpdateService(config, db, storage)
        svc.train()

        with pytest.raises(RuntimeError, match="No new data"):
            svc.batch_update()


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
        assert t in ("A", "B")
