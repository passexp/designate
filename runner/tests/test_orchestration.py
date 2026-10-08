"""Tests for AsyncOrchestrator."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericCovariate,
    UpdatesConfig,
)
from designate.db.base import ModelVersion, Predicate, VersionKind
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import serialize_model
from designate.storage.memory import MemoryStorage
from designate.types import DiscreteAssignment
from runner.config import RuntimeConfig
from runner.orchestration import AsyncOrchestrator

# ── Fixtures ──


@pytest.fixture()
def experiment_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )


@pytest.fixture()
def runtime_config(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        config_path=tmp_path / "experiment.yaml",
        monitor_poll_interval=0.1,
        model_refresh_interval=0.1,
    )


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    """Create a file-backed SQLite backend for thread-safe access.

    The orchestrator runs sync services in a thread pool; per-thread
    connections share the same file-backed database.
    """
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        backend = SQLiteBackend(tmp.name)
        yield backend
        backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def _seed_model(db, storage, version: str = "v20260101T000000", treatments=("A", "B")) -> str:
    """Record a FixedProbabilityModel version (blob plus version row)."""
    storage.save_model(version, serialize_model(FixedProbabilityModel(list(treatments))))
    when = datetime.strptime(version[1:16], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    db.insert_version(ModelVersion(version, when, VersionKind.INITIAL, 0))
    return version


# ── Tests ──


class TestAsyncOrchestrator:
    @pytest.mark.asyncio()
    async def test_start_and_stop(self, runtime_config, experiment_config, db, storage):
        _seed_model(db, storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        assert orch.model_version == "v20260101T000000"
        await orch.stop()

    @pytest.mark.asyncio()
    async def test_submit_and_assign(self, runtime_config, experiment_config, db, storage):
        _seed_model(db, storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            treatment = await orch.submit_and_assign("p1", {"age": 30})
            assert isinstance(treatment, DiscreteAssignment)
            assert treatment.label in ("A", "B")

            row = db.get_participant("p1", ["treatment"])
            assert row is not None
            assert row["treatment"] in ("A", "B")
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_multiple_assignments(self, runtime_config, experiment_config, db, storage):
        _seed_model(db, storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            for i in range(10):
                t = await orch.submit_and_assign(f"p{i}", {"age": 20 + i})
                assert isinstance(t, DiscreteAssignment)
                assert t.label in ("A", "B")
            assert db.count_participants() == 10
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_monitor_triggers_training(self, runtime_config, db, storage):
        """Monitor loop should detect threshold and train a new model."""
        # Use a Thompson Sampling config so batch_update actually creates a new version
        ts_config = ExperimentConfig(
            experiment=ExperimentMetadata(name="test-experiment"),
            covariates={"age": NumericCovariate()},
            treatments=DiscreteTreatments(labels=["A", "B"]),
            model=ModelConfig(type=ModelType.THOMPSON_SAMPLING),
            updates=UpdatesConfig(incremental_every=5, retrain_every=20),
        )
        orch = AsyncOrchestrator(runtime_config, ts_config, db, storage)
        await orch.start()
        initial = orch.model_version
        try:
            for i in range(6):
                await orch.submit_and_assign(f"p{i}", {"age": 20 + i})
                db.record_response(f"p{i}", 0.5 + 0.05 * i)

            # Wait for monitor loop to fire (interval=0.1s)
            await asyncio.sleep(0.5)

            latest = db.latest_version()
            assert latest.kind == VersionKind.INCREMENTAL
            assert orch.model_version == latest.version != initial
            assert db.count_participants([Predicate.RESPONDED, Predicate.UNTRAINED]) == 0
            assert latest.preprocessor is not None
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_start_records_an_initial_model(
        self, runtime_config, experiment_config, db, storage
    ):
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            assert db.latest_version().kind == VersionKind.INITIAL
            assert orch.model_version == db.latest_version().version
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_stop_saves_preprocessor_state(
        self, runtime_config, experiment_config, db, storage
    ):
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        await orch.submit_and_assign("p1", {"age": 30})
        await orch.stop()
        assert db.latest_version().preprocessor == orch._assignment.preprocessor_state()

    @pytest.mark.asyncio()
    async def test_model_refresh_detects_external_version(
        self, runtime_config, experiment_config, db, storage
    ):
        """Refresh loop should pick up a model saved externally."""
        _seed_model(db, storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            assert orch.model_version == "v20260101T000000"

            # Externally save a newer model
            _seed_model(db, storage, "v20260201T000000")

            # Wait for refresh loop
            await asyncio.sleep(0.5)

            assert orch.model_version == "v20260201T000000"
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_stop_is_idempotent(self, runtime_config, experiment_config, db, storage):
        _seed_model(db, storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        await orch.stop()
        await orch.stop()  # Should not raise
