"""Shared test fixtures for the runner test suite."""

from __future__ import annotations

from pathlib import Path

from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericCovariate,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.storage.memory import MemoryStorage
from runner.config import RuntimeConfig
from runner.main import PendingAssignments
from runner.metrics import Metrics
from runner.orchestration import AsyncOrchestrator


def make_test_app(tmp_path: str):
    """Build a test app with file-backed SQLite for thread-safe access."""
    from runner.main import app

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="test"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )

    db = SQLiteBackend(tmp_path)
    storage = MemoryStorage()

    runtime = RuntimeConfig(
        config_path=Path("/tmp/test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )

    orch = AsyncOrchestrator(runtime, config, db, storage)
    orch._updater.ensure_initial_model()

    app.state.orchestrator = orch
    app.state.db = db
    app.state.metrics = Metrics()
    app.state.pending = PendingAssignments()

    return app, orch, db
