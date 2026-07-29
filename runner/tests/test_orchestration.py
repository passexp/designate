"""Tests for AsyncOrchestrator."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Generator
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import pytest
from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    MonitoringConfig,
    MonitoringUpdateMode,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.bt_set_disagreement import decode_batch_assignment
from designate.models.fixed import FixedProbabilityModel
from designate.models.pairwise_rank_then_evaluate import PairwiseRankThenEvaluateModel
from designate.models.serialization import deserialize_model, serialize_model
from designate.storage.memory import MemoryStorage
from designate.types import DiscreteAssignment
from runner.config import RuntimeConfig
from runner.orchestration import AsyncOrchestrator, ResponseConflictError

# ── Fixtures ──


@pytest.fixture()
def experiment_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


@pytest.fixture()
def runtime_config(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        config_path=tmp_path / "experiment.yaml",
        monitor_poll_interval=0.1,
        model_refresh_interval=0.1,
        batch_size=5,
        retrain_threshold=20,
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


def _seed_model(storage: MemoryStorage) -> str:
    model = FixedProbabilityModel(treatments=["A", "B"])
    version = "v20260101T000000"
    storage.save_model(version, serialize_model(model))
    return version


# ── Tests ──


class TestAsyncOrchestrator:
    @pytest.mark.asyncio()
    async def test_start_and_stop(self, runtime_config, experiment_config, db, storage):
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        assert orch.model_version == "v20260101T000000"
        await orch.stop()

    @pytest.mark.asyncio()
    async def test_submit_and_assign(self, runtime_config, experiment_config, db, storage):
        _seed_model(storage)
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
        _seed_model(storage)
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
            covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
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
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, ts_config, db, storage)
        await orch.start()
        try:
            # Assign and record responses to exceed batch_size (5)
            for i in range(6):
                await orch.submit_and_assign(f"p{i}", {"age": 20 + i})
                db.upsert_participant(
                    f"p{i}",
                    {
                        "response": str(0.5 + 0.05 * i),
                        "response_time": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                    },
                )

            # Wait for monitor loop to fire (interval=0.1s)
            await asyncio.sleep(0.5)

            # A new model version should have been created
            versions = storage.list_versions()
            assert len(versions) >= 2
            assert orch.model_version != "v20260101T000000"
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_response_barrier_updates_before_releasing_assignments(
        self, runtime_config, db, storage
    ):
        """A threshold response synchronously loads the next model version."""
        barrier_config = ExperimentConfig(
            experiment=ExperimentMetadata(name="barrier-experiment"),
            covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
            treatments=TreatmentConfig(labels=["A", "B"]),
            model=ModelConfig(
                type=ModelType.THOMPSON_SAMPLING,
                hyperparameters={
                    "treatment_labels": ["A", "B"],
                    "prior_alpha": 1.0,
                    "prior_beta": 1.0,
                },
            ),
            monitoring=MonitoringConfig(
                batch_size=2,
                retrain_threshold=20,
                update_mode=MonitoringUpdateMode.RESPONSE_BARRIER,
            ),
        )
        _seed_model(storage)
        barrier_runtime = RuntimeConfig(
            config_path=runtime_config.config_path,
            monitor_poll_interval=runtime_config.monitor_poll_interval,
            model_refresh_interval=runtime_config.model_refresh_interval,
        )
        orch = AsyncOrchestrator(barrier_runtime, barrier_config, db, storage)
        await orch.start()
        try:
            assert orch._monitor_task is None
            await orch.submit_and_assign("p1", {"age": 30})
            await orch.submit_and_assign("p2", {"age": 31})
            initial_version = orch.model_version

            await orch.record_response("p1", 1, datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC))
            assert orch.model_version == initial_version

            await orch.record_response("p2", 0, datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC))
            assert orch.model_version != initial_version
            assert len(storage.list_versions()) == 2
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_response_barrier_catches_up_after_restart(self, runtime_config, db, storage):
        """Startup applies a threshold response persisted before interruption."""
        barrier_config = ExperimentConfig(
            experiment=ExperimentMetadata(name="barrier-recovery"),
            covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
            treatments=TreatmentConfig(labels=["A", "B"]),
            model=ModelConfig(
                type=ModelType.THOMPSON_SAMPLING,
                hyperparameters={
                    "treatment_labels": ["A", "B"],
                    "prior_alpha": 1.0,
                    "prior_beta": 1.0,
                },
            ),
            monitoring=MonitoringConfig(
                batch_size=2,
                retrain_threshold=20,
                update_mode=MonitoringUpdateMode.RESPONSE_BARRIER,
            ),
        )
        _seed_model(storage)
        barrier_runtime = RuntimeConfig(
            config_path=runtime_config.config_path,
            monitor_poll_interval=runtime_config.monitor_poll_interval,
            model_refresh_interval=runtime_config.model_refresh_interval,
        )
        first = AsyncOrchestrator(barrier_runtime, barrier_config, db, storage)
        await first.start()
        try:
            await first.submit_and_assign("p1", {"age": 30})
            await first.submit_and_assign("p2", {"age": 31})
            await first.record_response("p1", 1, datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC))
        finally:
            await first.stop()

        db.upsert_participant(
            "p2",
            {
                "response": "0",
                "response_time": datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC).isoformat(),
            },
        )

        restarted = AsyncOrchestrator(barrier_runtime, barrier_config, db, storage)
        await restarted.start()
        try:
            assert restarted.model_version != "v20260101T000000"
            assert len(storage.list_versions()) == 2
        finally:
            await restarted.stop()

    @pytest.mark.asyncio()
    async def test_final_observation_milestone_switches_to_balanced_evaluation(
        self, runtime_config, db, storage
    ):
        item_labels = ["R01", "R02", "R03", "R04"]
        pair_ids = [
            f"pair:{left + 1}:{right + 1}"
            for left, right in combinations(range(len(item_labels)), 2)
        ]
        hyperparameters = {
            "item_labels": item_labels,
            "batch_size": 3,
            "n_mc": 20,
            "initial_uniform_tasks": 0,
            "transition_after_observations": 6,
            "selected_count": 2,
            "challenger_count": 2,
            "seed": 8217,
        }
        config = ExperimentConfig(
            experiment=ExperimentMetadata(name="pairwise-transition"),
            covariates={},
            treatments=TreatmentConfig(labels=pair_ids),
            model=ModelConfig(
                type=ModelType.PAIRWISE_RANK_THEN_EVALUATE,
                hyperparameters=hyperparameters,
            ),
            monitoring=MonitoringConfig(
                batch_size=4,
                retrain_threshold=20,
                final_update_at=6,
                update_mode=MonitoringUpdateMode.RESPONSE_BARRIER,
            ),
        )
        initial = PairwiseRankThenEvaluateModel(**hyperparameters)
        storage.save_model("v20260101T000000", serialize_model(initial))
        runtime = RuntimeConfig(
            config_path=runtime_config.config_path,
            monitor_poll_interval=runtime_config.monitor_poll_interval,
            model_refresh_interval=runtime_config.model_refresh_interval,
        )
        orchestrator = AsyncOrchestrator(runtime, config, db, storage)
        await orchestrator.start()
        try:
            for participant_id in ("selection-1", "selection-2"):
                assignment = await orchestrator.submit_and_assign(participant_id, {})
                batch = decode_batch_assignment(assignment.label)
                for pair_id in batch.pair_ids:
                    await orchestrator.record_observations(
                        participant_id,
                        [(pair_id, 1)],
                        datetime.now(UTC),
                    )

            final_version = orchestrator.model_version
            assert len(storage.list_versions()) == 3
            frozen = deserialize_model(storage.load_model(final_version))
            assert isinstance(frozen, PairwiseRankThenEvaluateModel)
            assert frozen.phase == "evaluation"

            third_assignment = await orchestrator.submit_and_assign("evaluation-1", {})
            third = decode_batch_assignment(third_assignment.label)
            for pair_id in third.pair_ids:
                await orchestrator.record_observations(
                    "evaluation-1",
                    [(pair_id, 1)],
                    datetime.now(UTC),
                )
            assert orchestrator.model_version == final_version
        finally:
            await orchestrator.stop()

        restarted = AsyncOrchestrator(runtime, config, db, storage)
        await restarted.start()
        try:
            fourth_assignment = await restarted.submit_and_assign("evaluation-2", {})
            fourth = decode_batch_assignment(fourth_assignment.label)
            finalists = frozen.frozen_ranking[:2]
            internal_pair = frozen._pair_id(*finalists)
            expected_crossing = {
                frozen._pair_id(finalist, challenger)
                for finalist in frozen.frozen_ranking[:2]
                for challenger in frozen.frozen_ranking[2:4]
            }
            assert (
                set(third.pair_ids) - {internal_pair} | (set(fourth.pair_ids) - {internal_pair})
                == expected_crossing
            )
        finally:
            await restarted.stop()

    @pytest.mark.asyncio()
    async def test_record_response_rejects_unknown_participant(
        self, runtime_config, experiment_config, db, storage
    ):
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            with pytest.raises(KeyError):
                await orch.record_response("missing", 1, datetime(2026, 1, 1, tzinfo=UTC))
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_record_response_is_idempotent(
        self, runtime_config, experiment_config, db, storage
    ):
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            await orch.submit_and_assign("p1", {"age": 30})
            first_time = datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)
            retry_time = datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC)

            assert await orch.record_response("p1", [1, 0], first_time) is True
            assert await orch.record_response("p1", [1, 0], retry_time) is False

            row = db.get_participant("p1", ["response", "response_time"])
            assert row == {
                "response": "[1,0]",
                "response_time": first_time.isoformat(),
            }
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_record_response_rejects_conflicting_retry(
        self, runtime_config, experiment_config, db, storage
    ):
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            await orch.submit_and_assign("p1", {"age": 30})
            response_time = datetime(2026, 1, 1, tzinfo=UTC)
            await orch.record_response("p1", [1, 0], response_time)

            with pytest.raises(ResponseConflictError):
                await orch.record_response("p1", [0, 1], response_time)
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_model_refresh_detects_external_version(
        self, runtime_config, experiment_config, db, storage
    ):
        """Refresh loop should pick up a model saved externally."""
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        try:
            assert orch.model_version == "v20260101T000000"

            # Externally save a newer model
            newer = FixedProbabilityModel(treatments=["A", "B"])
            storage.save_model("v20260201T000000", serialize_model(newer))

            # Wait for refresh loop
            await asyncio.sleep(0.5)

            assert orch.model_version == "v20260201T000000"
        finally:
            await orch.stop()

    @pytest.mark.asyncio()
    async def test_stop_is_idempotent(self, runtime_config, experiment_config, db, storage):
        _seed_model(storage)
        orch = AsyncOrchestrator(runtime_config, experiment_config, db, storage)
        await orch.start()
        await orch.stop()
        await orch.stop()  # Should not raise
