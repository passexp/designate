"""Shared test fixtures for the runner test suite."""

from __future__ import annotations

from pathlib import Path

from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import serialize_model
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
        covariates={"age": CovariateConfig(type=CovariateType.NUMERIC)},
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )

    db = SQLiteBackend(tmp_path)
    storage = MemoryStorage()
    model = FixedProbabilityModel(treatments=["A", "B"])
    storage.save_model("v20260101T000000", serialize_model(model))

    runtime = RuntimeConfig(
        config_path=Path("/tmp/test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )

    orch = AsyncOrchestrator(runtime, config, db, storage)

    app.state.orchestrator = orch
    app.state.db = db
    app.state.metrics = Metrics()
    app.state.pending = PendingAssignments()

    return app, orch, db
