"""Shared test fixtures for the runner test suite."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import asynccontextmanager, contextmanager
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
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig
from runner.main import app
from runner.orchestration import AsyncOrchestrator


def make_config(
    labels: tuple[str, ...] = ("A", "B"), model_type: str = ModelType.FIXED_PROBABILITY
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=list(labels)),
        model=ModelConfig(type=model_type),
    )


@contextmanager
def running_app(
    tmp_path: Path, config: ExperimentConfig | None = None, storage: MemoryStorage | None = None
) -> Generator[tuple[TestClient, AsyncOrchestrator, SQLiteBackend, MemoryStorage]]:
    """Run the real app with a test orchestrator (file-backed SQLite, in-memory storage).

    The app's lifespan is swapped for one that starts and stops this
    orchestrator, and the client keeps one event loop for all requests, so
    background assignments behave as in production.
    """
    db = SQLiteBackend(str(tmp_path / "test.db"))
    storage = storage or MemoryStorage()
    runtime = RuntimeConfig(
        config_path=tmp_path / "experiment.yaml",
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )
    orch = AsyncOrchestrator(runtime, config or make_config(), db, storage)

    @asynccontextmanager
    async def lifespan(_app):
        await orch.start()
        _app.state.orchestrator = orch
        yield
        await orch.stop()
        _app.state.orchestrator = None

    original = app.router.lifespan_context
    app.router.lifespan_context = lifespan
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, orch, db, storage
    finally:
        app.router.lifespan_context = original
        db.close()
