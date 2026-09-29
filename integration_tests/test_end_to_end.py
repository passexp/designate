"""End-to-end integration tests exercising cross-package interactions.

Flow: load config → construct services (SQLite + MemoryStorage) →
      submit covariates → assign treatment → submit response →
      train model → reload model → verify new assignments.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime

import numpy as np
import pytest
from designate.config.schema import (
    BooleanCovariate,
    CategoricalCovariate,
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    FeatureConfig,
    ModelConfig,
    NumericCovariate,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import deserialize_model, serialize_model
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.memory import MemoryStorage
from designate.types import DiscreteAssignment

# ── Fixtures ──


@pytest.fixture()
def simple_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="integration-test"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )


@pytest.fixture()
def rich_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="rich-integration-test"),
        covariates={
            "age": NumericCovariate(),
            "income": NumericCovariate(),
            "gender": CategoricalCovariate(values=["M", "F"]),
            "active": BooleanCovariate(),
        },
        features={
            "numeric": FeatureConfig(inputs=["age", "income"], steps=["standard"]),
            "gender_oh": FeatureConfig(inputs=["gender"], steps=["onehot"]),
        },
        output=["numeric", "gender_oh", "active"],
        treatments=DiscreteTreatments(labels=["control", "treatment"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY,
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


# ── Helpers ──


def _seed_model(storage: MemoryStorage, treatments: list[str] | None = None) -> str:
    if treatments is None:
        treatments = ["A", "B"]
    model = FixedProbabilityModel(treatment_labels=treatments)
    version = "v20260101T000000"
    storage.save_model(version, serialize_model(model))
    return version


class TestFullCycle:
    """End-to-end: assign → respond → monitor → retrain → reassign."""

    def test_assign_respond_retrain_reassign(self, simple_config, db, storage):
        # Seed initial model
        _seed_model(storage)

        assign_svc = AssignmentService(simple_config, db, storage)
        assign_svc.load_model()

        # 1. Assign participants
        for i in range(10):
            treatment = assign_svc.assign(f"p{i}", {"age": 20 + i})
            assert isinstance(treatment, DiscreteAssignment)
            assert treatment.label in ("A", "B")

        # 2. Record responses
        for i in range(10):
            db.upsert_participant(
                f"p{i}",
                {
                    "response": "good" if i % 2 == 0 else "bad",
                    "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
            )

        # 3. Monitor detects batch threshold
        monitor = MonitorService(simple_config, db, batch_size=5, retrain_threshold=100)
        assert monitor.check_thresholds() == MonitorAction.BATCH_UPDATE

        # 4. Train new model
        updater = ModelUpdateService(simple_config, db, storage)
        new_version = updater.train()
        assert new_version.startswith("v")
        assert new_version != "v20260101T000000"

        # 5. Reload model and assign new participants
        assign_svc.load_model(new_version)
        assert assign_svc.model_version == new_version

        treatment = assign_svc.assign("p_new", {"age": 35})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")

        # 6. Verify checkpoint resets monitor
        assert monitor.check_thresholds() == MonitorAction.NONE

    def test_batch_update_after_incremental_responses(self, db, storage):
        """After a full train, adding more responses triggers batch_update."""
        # Use a Thompson Sampling config (outcome-time) to test incremental updates
        ts_config = ExperimentConfig(
            experiment=ExperimentMetadata(name="integration-ts-test"),
            covariates={"age": NumericCovariate()},
            treatments=DiscreteTreatments(labels=["A", "B"]),
            model=ModelConfig(
                type=ModelType.THOMPSON_SAMPLING,
                hyperparameters={
                    "prior_alpha": 1.0,
                    "prior_beta": 1.0,
                },
            ),
        )
        _seed_model(storage)
        assign_svc = AssignmentService(ts_config, db, storage)
        assign_svc.load_model()

        # Phase 1: initial assignments and train
        for i in range(10):
            assign_svc.assign(f"p{i}", {"age": 20 + i})
            db.upsert_participant(
                f"p{i}",
                {
                    "response": str(0.5 + 0.05 * i),
                    "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
            )

        updater = ModelUpdateService(ts_config, db, storage)
        v1 = updater.train()
        assign_svc.load_model(v1)

        # Phase 2: more assignments and responses (response_time must be after
        # the checkpoint set by train(), which uses datetime.now(UTC))
        now = datetime.now(UTC)
        for i in range(10, 16):
            assign_svc.assign(f"p{i}", {"age": 20 + i})
            db.upsert_participant(
                f"p{i}",
                {
                    "response": str(0.5 + 0.05 * i),
                    "response_time": now.isoformat(),
                },
            )

        monitor = MonitorService(ts_config, db, batch_size=5, retrain_threshold=100)
        assert monitor.check_thresholds() == MonitorAction.BATCH_UPDATE

        import time

        time.sleep(1.1)  # version string has second precision
        v2 = updater.batch_update()
        assert v2 != v1
        assign_svc.load_model(v2)

        treatment = assign_svc.assign("p_final", {"age": 40})
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("A", "B")


class TestCrossPackageFlow:
    """Full flow using preprocessing + normalization + assignment."""

    def test_preprocess_then_assign(self, rich_config, db, storage):
        """Config with normalization + categoricals goes through full assignment."""
        model = FixedProbabilityModel(treatment_labels=["control", "treatment"])
        storage.save_model("v20260101T000000", serialize_model(model))

        svc = AssignmentService(rich_config, db, storage)
        svc.load_model()

        treatment = svc.assign(
            "p1",
            {"age": 30, "income": 50000, "gender": "M", "active": True},
        )
        assert isinstance(treatment, DiscreteAssignment)
        assert treatment.label in ("control", "treatment")

        row = db.get_participant("p1", ["raw_data", "processed_data", "treatment"])
        assert row is not None
        assert row["raw_data"]["age"] == 30
        assert row["raw_data"]["gender"] == "M"
        assert set(row["processed_data"]) == {"age", "income", "gender=M", "gender=F", "active"}

    def test_multi_participant_with_varied_covariates(self, rich_config, db, storage):
        """Multiple participants with different covariate values."""
        model = FixedProbabilityModel(treatment_labels=["control", "treatment"])
        storage.save_model("v20260101T000000", serialize_model(model))

        svc = AssignmentService(rich_config, db, storage)
        svc.load_model()

        participants = [
            {"age": 25, "income": 30000, "gender": "M", "active": True},
            {"age": 45, "income": 80000, "gender": "F", "active": False},
            {"age": 35, "income": 55000, "gender": "M", "active": True},
        ]

        for i, covs in enumerate(participants):
            t = svc.assign(f"p{i}", covs)
            assert isinstance(t, DiscreteAssignment)
            assert t.label in ("control", "treatment")

        assert db.count_participants() == 3

    def test_model_serialization_roundtrip(self, simple_config, db, storage):
        """Train a model, persist it, reload it, verify it works."""
        _seed_model(storage)
        svc = AssignmentService(simple_config, db, storage)
        svc.load_model()

        # Create training data
        for i in range(10):
            svc.assign(f"p{i}", {"age": 20 + i})
            db.upsert_participant(
                f"p{i}",
                {
                    "response": "good",
                    "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
            )

        # Train and save
        updater = ModelUpdateService(simple_config, db, storage)
        version = updater.train()

        # Load from storage and verify it's a valid model
        data = storage.load_model(version)
        model = deserialize_model(data)
        assert isinstance(model, FixedProbabilityModel)
        probs = model.compute_treatment_probs(np.array([30.0]))
        assert set(probs.keys()) == {"A", "B"}
        assert abs(sum(probs.values()) - 1.0) < 1e-6

    def test_storage_version_ordering(self, simple_config, db, storage):
        """Storage lists versions in chronological order."""
        _seed_model(storage)

        for ts in ["20260201T000000", "20260301T000000"]:
            model = FixedProbabilityModel(treatment_labels=["A", "B"])
            storage.save_model(f"v{ts}", serialize_model(model))

        versions = storage.list_versions()
        assert versions == ["v20260101T000000", "v20260201T000000", "v20260301T000000"]
        assert storage.get_latest_version() == "v20260301T000000"
