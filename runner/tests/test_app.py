"""Tests for the FastAPI app endpoints."""

from __future__ import annotations

from pathlib import Path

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
from designate.models.serialization import serialize_model
from designate.storage.memory import MemoryStorage
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig
from runner.orchestration import AsyncOrchestrator


def _make_app():
    """Build a test app with in-memory backends."""
    import sqlite3

    from runner import main

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="test"),
        covariates={"age": CovariateConfig(type="numeric")},
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(type="fixed_probability", hyperparameters={"treatments": ["A", "B"]}),
    )

    # Thread-safe in-memory SQLite
    db = SQLiteBackend.__new__(SQLiteBackend)
    db._path = ":memory:"
    db._conn = sqlite3.connect(":memory:", check_same_thread=False)
    db._conn.row_factory = sqlite3.Row
    from designate.db.sqlite import _INIT_SQL

    db._conn.executescript(_INIT_SQL)

    storage = MemoryStorage()
    model = FixedProbabilityModel(treatments=["A", "B"])
    storage.save_model("v20260101T000000", serialize_model(model))

    runtime = RuntimeConfig(
        config_path=Path("/tmp/test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )

    orch = AsyncOrchestrator(runtime, config, db, storage)

    # Patch module-level state and skip lifespan
    main._orchestrator = orch
    main._db = db

    return main.app, orch, db


class TestEndpoints:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.app, self.orch, self.db = _make_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        # Manually load model since we skip lifespan
        self.orch._assignment.load_model()
        yield
        from runner import main

        main._orchestrator = None
        main._db = None

    def test_health(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["database"] is True

    def test_submit_covariates(self):
        resp = self.client.post(
            "/submit-covariates",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["participant_id"] == "p1"
        assert data["treatment"] in ("A", "B")

    def test_get_treatment(self):
        # First assign
        self.client.post(
            "/submit-covariates",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        resp = self.client.get("/get-treatment/p1")
        assert resp.status_code == 200
        assert resp.json()["treatment"] in ("A", "B")

    def test_get_treatment_not_found(self):
        resp = self.client.get("/get-treatment/unknown")
        assert resp.status_code == 404

    def test_submit_response(self):
        self.client.post(
            "/submit-covariates",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        resp = self.client.post(
            "/submit-response",
            json={"participant_id": "p1", "response": "good"},
        )
        assert resp.status_code == 204

    def test_submit_response_not_found(self):
        resp = self.client.post(
            "/submit-response",
            json={"participant_id": "unknown", "response": "good"},
        )
        assert resp.status_code == 404

    def test_schema(self):
        resp = self.client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert data["experiment"]["name"] == "test"
        assert "age" in data["covariates"]
