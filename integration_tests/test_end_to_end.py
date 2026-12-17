"""End-to-end integration tests exercising cross-package interactions.

Flow: load config → construct services (SQLite + MemoryStorage) →
      submit raw features → assign treatment → submit response →
      train model → reload model → verify new assignments.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime

import numpy as np
import pytest
from designate.config.schema import (
    BooleanFeature,
    CategoricalFeature,
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericFeature,
    TransformConfig,
    UpdatesConfig,
)
from designate.db.base import ModelVersion, VersionKind
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType, ThompsonSamplingModel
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
        raw_features={"age": NumericFeature()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )


@pytest.fixture()
def rich_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="rich-integration-test"),
        raw_features={
            "age": NumericFeature(),
            "income": NumericFeature(),
            "gender": CategoricalFeature(values=["M", "F"]),
            "active": BooleanFeature(),
        },
        transforms={
            "numeric": TransformConfig(inputs=["age", "income"], steps=["standard"]),
            "gender_oh": TransformConfig(inputs=["gender"], steps=["onehot"]),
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


def _seed_model(db, storage, version: str = "v20260101T000000", treatments=("A", "B")) -> str:
    """Record a FixedProbabilityModel version (blob plus version row)."""
    storage.save_model(version, serialize_model(FixedProbabilityModel(list(treatments))))
    when = datetime.strptime(version[1:16], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    db.insert_version(ModelVersion(version, when, VersionKind.INITIAL, 0))
    return version


class TestFullCycle:
    """End-to-end: assign → respond → monitor → retrain → reassign."""

    def test_assign_respond_update_reassign(self, db, storage):
        config = ExperimentConfig(
            experiment=ExperimentMetadata(name="integration-ts-test"),
            raw_features={"age": NumericFeature()},
            treatments=DiscreteTreatments(labels=["A", "B"]),
            model=ModelConfig(type=ModelType.THOMPSON_SAMPLING, seed=0),
            updates=UpdatesConfig(incremental_every=5, retrain_every=12),
        )
        updater = ModelUpdateService(config, db, storage)
        updater.ensure_initial_model()
        assign_svc = AssignmentService(config, db, storage)
        assign_svc.load_model()
        monitor = MonitorService(config, db)

        def run(ids: range) -> None:
            for i in ids:
                assert isinstance(assign_svc.assign(f"p{i}", {"age": 20 + i}), DiscreteAssignment)
                db.record_response(f"p{i}", i % 2)

        run(range(5))
        assert monitor.check_thresholds() == MonitorAction.INCREMENTAL_UPDATE
        assign_svc.load_model(updater.incremental_update(assign_svc.preprocessor_state()))
        assert monitor.check_thresholds() == MonitorAction.NONE

        run(range(5, 12))
        assert monitor.check_thresholds() == MonitorAction.FULL_RETRAIN
        v = updater.train(assign_svc.preprocessor_state())
        assign_svc.load_model(v)
        assert monitor.check_thresholds() == MonitorAction.NONE

        model = deserialize_model(storage.load_model(v))
        assert isinstance(model, ThompsonSamplingModel)
        assert sum(model.alphas.values()) + sum(model.betas.values()) == pytest.approx(4 + 12)
        assert assign_svc.assign("p_final", {"age": 40}).to_label() in ("A", "B")


class TestCrossPackageFlow:
    """Full flow using preprocessing + normalization + assignment."""

    def test_preprocess_then_assign(self, rich_config, db, storage):
        """Config with normalization + categoricals goes through full assignment."""
        _seed_model(db, storage, treatments=("control", "treatment"))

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

    def test_multi_participant_with_varied_raw_features(self, rich_config, db, storage):
        """Multiple participants with different raw feature values."""
        _seed_model(db, storage, treatments=("control", "treatment"))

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
        _seed_model(db, storage)
        svc = AssignmentService(simple_config, db, storage)
        svc.load_model()

        # Create training data
        for i in range(10):
            svc.assign(f"p{i}", {"age": 20 + i})
            db.record_response(f"p{i}", 1)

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
