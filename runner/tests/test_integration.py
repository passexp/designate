"""Integration tests for the runner app.

Tests end-to-end flows through the API: submit covariates → get treatment →
submit response, config loading, metrics endpoint, and orchestrator lifecycle.
Uses TestClient with in-memory SQLite and MemoryStorage.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from designate.config.schema import (
    CovariateConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    TreatmentConfig,
)
from designate.db.sqlite import _INIT_SQL, SQLiteBackend
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import serialize_model
from designate.storage.memory import MemoryStorage
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig
from runner.orchestration import AsyncOrchestrator


def _make_test_app():
    """Build a test app with in-memory backends and metrics reset."""
    from runner import main

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="integration-test"),
        covariates={
            "age": CovariateConfig(type="numeric"),
        },
        treatments=TreatmentConfig(labels=["control", "treatment"]),
        model=ModelConfig(
            type="fixed_probability",
            hyperparameters={"treatments": ["control", "treatment"]},
        ),
    )

    db = SQLiteBackend.__new__(SQLiteBackend)
    db._path = ":memory:"
    db._conn = sqlite3.connect(":memory:", check_same_thread=False)
    db._conn.row_factory = sqlite3.Row
    db._conn.executescript(_INIT_SQL)

    storage = MemoryStorage()
    model = FixedProbabilityModel(treatments=["control", "treatment"])
    storage.save_model("v20260101T000000", serialize_model(model))

    runtime = RuntimeConfig(
        config_path=Path("/tmp/test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )

    orch = AsyncOrchestrator(runtime, config, db, storage)

    main._orchestrator = orch
    main._db = db

    # Reset metrics for clean test state
    from runner.metrics import Metrics

    main._metrics = Metrics()

    return main.app, orch, db, storage


class TestEndToEndFlow:
    """Test the complete participant lifecycle: assign → retrieve → respond."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.app, self.orch, self.db, self.storage = _make_test_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        from runner import main

        main._orchestrator = None
        main._db = None

    def test_full_participant_lifecycle(self):
        """Submit covariates → get treatment → submit response → verify state."""
        # Step 1: Submit covariates and get assignment
        resp = self.client.post(
            "/submit-covariates",
            json={"participant_id": "user-001", "covariates": {"age": 25}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["participant_id"] == "user-001"
        assigned_treatment = data["treatment"]
        assert assigned_treatment in ("control", "treatment")
        assert data["model_version"] is not None

        # Step 2: Retrieve treatment independently
        resp = self.client.get("/get-treatment/user-001")
        assert resp.status_code == 200
        assert resp.json()["treatment"] == assigned_treatment

        # Step 3: Submit response
        resp = self.client.post(
            "/submit-response",
            json={"participant_id": "user-001", "response": 42.5},
        )
        assert resp.status_code == 204

        # Step 4: Verify database state
        row = self.db.get_participant("user-001", ["treatment", "response", "response_time"])
        assert row is not None
        assert row["treatment"] == assigned_treatment
        assert row["response"] == "42.5"
        assert row["response_time"] is not None

    def test_multiple_participants(self):
        """Assign multiple participants and verify all are tracked."""
        n_participants = 20
        treatments = set()

        for i in range(n_participants):
            resp = self.client.post(
                "/submit-covariates",
                json={
                    "participant_id": f"p-{i:03d}",
                    "covariates": {"age": 20 + i},
                },
            )
            assert resp.status_code == 200
            treatments.add(resp.json()["treatment"])

        # Both treatments should be assigned across 20 participants
        assert treatments == {"control", "treatment"}

        # All participants should be in the database
        assert self.db.count_participants() == n_participants

    def test_submit_then_respond_then_check_metrics(self):
        """Full flow including metrics verification."""
        # Assign
        self.client.post(
            "/submit-covariates",
            json={"participant_id": "m1", "covariates": {"age": 30}},
        )

        # Respond
        self.client.post(
            "/submit-response",
            json={"participant_id": "m1", "response": "positive"},
        )

        # Check metrics
        resp = self.client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["assignments_total"] == 1
        assert data["responses_total"] == 1
        assert data["assignment_latency"]["count"] == 1
        assert data["assignment_latency"]["mean"] is not None
        assert data["assignment_latency"]["mean"] > 0


class TestConfigLoading:
    """Test that RuntimeConfig loads correctly from environment."""

    def test_from_env_required(self):
        """DESIGNATE_CONFIG is required."""
        with pytest.raises(ValueError, match="DESIGNATE_CONFIG"):
            RuntimeConfig.from_env(env={})

    def test_from_env_defaults(self):
        """Non-required settings use defaults."""
        cfg = RuntimeConfig.from_env(env={"DESIGNATE_CONFIG": "/tmp/exp.yaml"})
        assert cfg.config_path == Path("/tmp/exp.yaml")
        assert cfg.database_url == "sqlite:///designate.db"
        assert cfg.storage_path == "./model_storage"
        assert cfg.port == 8000
        assert cfg.batch_size == 50

    def test_from_env_overrides(self):
        """All settings can be overridden via env vars."""
        env = {
            "DESIGNATE_CONFIG": "/opt/config.yaml",
            "DATABASE_URL": "postgresql://localhost/mydb",
            "STORAGE_PATH": "/data/models",
            "MONITOR_POLL_INTERVAL": "60",
            "MODEL_REFRESH_INTERVAL": "120",
            "BATCH_SIZE": "100",
            "RETRAIN_THRESHOLD": "1000",
            "HOST": "127.0.0.1",
            "PORT": "9000",
            "LOG_LEVEL": "DEBUG",
        }
        cfg = RuntimeConfig.from_env(env=env)
        assert cfg.config_path == Path("/opt/config.yaml")
        assert cfg.database_url == "postgresql://localhost/mydb"
        assert cfg.storage_path == "/data/models"
        assert cfg.monitor_poll_interval == 60.0
        assert cfg.model_refresh_interval == 120.0
        assert cfg.batch_size == 100
        assert cfg.retrain_threshold == 1000
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 9000
        assert cfg.log_level == "DEBUG"


class TestMetricsEndpoint:
    """Test the /metrics endpoint responses."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.app, self.orch, self.db, self.storage = _make_test_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        from runner import main

        main._orchestrator = None
        main._db = None

    def test_metrics_initial_state(self):
        """Metrics should start at zero."""
        resp = self.client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["assignments_total"] == 0
        assert data["responses_total"] == 0
        assert data["training_runs_total"] == 0
        assert data["assignment_latency"]["count"] == 0
        assert data["training_duration"]["count"] == 0

    def test_metrics_after_assignments(self):
        """Metrics should update after assignments."""
        for i in range(5):
            self.client.post(
                "/submit-covariates",
                json={"participant_id": f"p{i}", "covariates": {"age": 25}},
            )

        resp = self.client.get("/metrics")
        data = resp.json()
        assert data["assignments_total"] == 5
        assert data["assignment_latency"]["count"] == 5
        assert data["assignment_latency"]["min"] > 0
        assert data["assignment_latency"]["max"] >= data["assignment_latency"]["min"]
        assert data["current_model_version"] is not None

    def test_metrics_after_responses(self):
        """Response counter should increment."""
        # Assign first
        self.client.post(
            "/submit-covariates",
            json={"participant_id": "p0", "covariates": {"age": 25}},
        )
        # Respond
        self.client.post(
            "/submit-response",
            json={"participant_id": "p0", "response": "ok"},
        )

        data = self.client.get("/metrics").json()
        assert data["responses_total"] == 1


class TestErrorHandling:
    """Test error responses for edge cases."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.app, self.orch, self.db, self.storage = _make_test_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        from runner import main

        main._orchestrator = None
        main._db = None

    def test_get_treatment_before_assignment(self):
        """Getting treatment for unassigned participant returns 404."""
        resp = self.client.get("/get-treatment/nonexistent")
        assert resp.status_code == 404

    def test_submit_response_before_assignment(self):
        """Submitting response for unassigned participant returns 404."""
        resp = self.client.post(
            "/submit-response",
            json={"participant_id": "nonexistent", "response": "ok"},
        )
        assert resp.status_code == 404

    def test_submit_covariates_invalid_body(self):
        """Invalid request body returns 422."""
        resp = self.client.post("/submit-covariates", json={"bad": "data"})
        assert resp.status_code == 422

    def test_submit_response_invalid_body(self):
        """Invalid request body returns 422."""
        resp = self.client.post("/submit-response", json={"bad": "data"})
        assert resp.status_code == 422
