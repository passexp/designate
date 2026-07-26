"""Integration tests for the runner app.

Tests end-to-end flows through the API: submit covariates → get treatment →
submit response, config loading, metrics endpoint, and orchestrator lifecycle.
Uses TestClient with file-backed SQLite and MemoryStorage.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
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
from designate.models.bt_set_disagreement import (
    BTSetDisagreementModel,
    decode_batch_assignment,
)
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import serialize_model
from designate.storage.memory import MemoryStorage
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig, cors_allowed_origins_from_env
from runner.main import PendingAssignments
from runner.metrics import Metrics
from runner.orchestration import AsyncOrchestrator


def _make_test_app(tmp_path: str):
    """Build a test app with file-backed SQLite and fresh metrics."""
    from runner.main import app

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="integration-test"),
        covariates={
            "age": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["control", "treatment"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY,
            hyperparameters={"treatments": ["control", "treatment"]},
        ),
    )

    db = SQLiteBackend(tmp_path)

    storage = MemoryStorage()
    model = FixedProbabilityModel(treatments=["control", "treatment"])
    storage.save_model("v20260101T000000", serialize_model(model))

    runtime = RuntimeConfig(
        config_path=Path("/tmp/test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )

    orch = AsyncOrchestrator(runtime, config, db, storage)

    # Set state on app.state (no module-level mutation)
    app.state.orchestrator = orch
    app.state.db = db
    app.state.metrics = Metrics()
    app.state.pending = PendingAssignments()

    return app, orch, db, storage


def _make_bt_test_app(tmp_path: str):
    """Build a test app whose model owns a three-pair response batch."""
    from runner.main import app

    model = BTSetDisagreementModel(
        item_labels=["R01", "R02", "R03", "R04"],
        batch_size=3,
        n_mc=10,
        initial_uniform_tasks=300,
        seed=17,
    )
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="observation-stream-test"),
        covariates={},
        treatments=TreatmentConfig(labels=model.pair_ids),
        model=ModelConfig(
            type=ModelType.BT_SET_DISAGREEMENT,
            hyperparameters={
                "item_labels": model.item_labels,
                "batch_size": model.batch_size,
                "n_mc": model.n_mc,
                "initial_uniform_tasks": model.initial_uniform_tasks,
                "seed": model.seed,
            },
        ),
    )
    db = SQLiteBackend(tmp_path)
    storage = MemoryStorage()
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


class TestEndToEndFlow:
    """Test the complete participant lifecycle: assign → retrieve → respond."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.app, self.orch, self.db, self.storage = _make_test_app(str(tmp_path / "test.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

    def test_full_participant_lifecycle(self):
        """Assign → get treatment → submit response → verify state."""
        # Step 1: Synchronous assign
        resp = self.client.post(
            "/assign",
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

    def test_assignment_retry_preserves_original_model_version(self):
        first = self.client.post(
            "/assign",
            json={"participant_id": "retry-assignment", "covariates": {"age": 25}},
        )
        assert first.status_code == 200
        first_payload = first.json()

        newer = FixedProbabilityModel(treatments=["control", "treatment"])
        newer_version = "v20260201T000000"
        self.storage.save_model(newer_version, serialize_model(newer))
        self.orch._assignment.load_model(newer_version)

        retry = self.client.post(
            "/assign",
            json={"participant_id": "retry-assignment", "covariates": {"age": 25}},
        )
        assert retry.status_code == 200
        assert retry.json() == first_payload

    def test_response_retry_is_idempotent_and_conflict_is_rejected(self):
        self.client.post(
            "/assign",
            json={"participant_id": "retry-response", "covariates": {"age": 25}},
        )
        first = self.client.post(
            "/submit-response",
            json={
                "participant_id": "retry-response",
                "response": [1, 0],
                "response_time": "2026-01-01T00:00:01Z",
            },
        )
        retry = self.client.post(
            "/submit-response",
            json={
                "participant_id": "retry-response",
                "response": [1, 0],
                "response_time": "2026-01-01T00:00:02Z",
            },
        )
        conflict = self.client.post(
            "/submit-response",
            json={
                "participant_id": "retry-response",
                "response": [0, 1],
            },
        )

        assert first.status_code == 204
        assert retry.status_code == 204
        assert conflict.status_code == 409
        assert self.client.get("/metrics").json()["responses_total"] == 1
        row = self.db.get_participant("retry-response", ["response", "response_time"])
        assert row is not None
        assert row["response"] == "[1,0]"
        assert row["response_time"] == "2026-01-01T00:00:01+00:00"

    @pytest.mark.asyncio
    async def test_async_submit_then_assign_treatment(self):
        """Fire-and-forget submit → blocking assign-treatment → verify.

        Uses httpx.AsyncClient so the background task created by
        submit-covariates can run concurrently with the blocking
        assign-treatment endpoint on the same event loop.
        """
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        ) as ac:
            # Step 1: Fire-and-forget
            resp = await ac.post(
                "/submit-covariates",
                json={"participant_id": "user-002", "covariates": {"age": 30}},
            )
            assert resp.status_code == 202
            assert resp.json()["participant_id"] == "user-002"

            # Step 2: Block until assignment is ready
            resp = await ac.get("/assign-treatment/user-002", params={"timeout": "5"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["participant_id"] == "user-002"
            assert data["treatment"] in ("control", "treatment")

            # Step 3: get-treatment also works now
            resp = await ac.get("/get-treatment/user-002")
            assert resp.status_code == 200
            assert resp.json()["treatment"] == data["treatment"]

    def test_multiple_participants(self):
        """Assign multiple participants and verify all are tracked."""
        n_participants = 20
        treatments = set()

        for i in range(n_participants):
            resp = self.client.post(
                "/assign",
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
            "/assign",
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


class TestObservationStreamFlow:
    """Test batch ingestion into independently idempotent observations."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.app, self.orch, self.db = _make_bt_test_app(str(tmp_path / "observations.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

    def test_progressive_observations_and_complete_response_reconcile(self):
        assigned = self.client.post(
            "/assign",
            json={"participant_id": "expert-1", "covariates": {}},
        )
        assert assigned.status_code == 200
        batch = decode_batch_assignment(assigned.json()["treatment"])
        first_pair = batch.pair_ids[0]

        created = self.client.post(
            "/submit-observations",
            json={
                "participant_id": "expert-1",
                "observations": [{"observation_id": first_pair, "response": 1}],
            },
        )
        retry = self.client.post(
            "/submit-observations",
            json={
                "participant_id": "expert-1",
                "observations": [{"observation_id": first_pair, "response": 1}],
            },
        )
        revision = self.client.post(
            "/submit-observations",
            json={
                "participant_id": "expert-1",
                "observations": [{"observation_id": first_pair, "response": 0}],
            },
        )

        assert created.json() == {
            "participant_id": "expert-1",
            "created": 1,
            "updated": 0,
            "unchanged": 0,
        }
        assert retry.json()["unchanged"] == 1
        assert revision.json()["updated"] == 1
        assert self.db.count_observations() == 1

        complete = self.client.post(
            "/submit-response",
            json={"participant_id": "expert-1", "response": [0, 1, 0]},
        )
        assert complete.status_code == 204
        assert self.db.count_observations() == 3
        rows = self.db.query_observations(
            ["observation_id", "response"],
            order_by="observation_id",
        )
        assert {row["observation_id"]: row["response"] for row in rows} == dict(
            zip(batch.pair_ids, [0, 1, 0], strict=True)
        )

    def test_observation_contract_rejects_unknown_pair_and_duplicate_ids(self):
        assigned = self.client.post(
            "/assign",
            json={"participant_id": "expert-2", "covariates": {}},
        )
        batch = decode_batch_assignment(assigned.json()["treatment"])
        all_pairs = [
            f"pair:{left}:{right}"
            for left in range(1, 5)
            for right in range(left + 1, 5)
        ]
        unknown_pair = next(pair for pair in all_pairs if pair not in batch.pair_ids)

        unknown = self.client.post(
            "/submit-observations",
            json={
                "participant_id": "expert-2",
                "observations": [{"observation_id": unknown_pair, "response": 1}],
            },
        )
        duplicate = self.client.post(
            "/submit-observations",
            json={
                "participant_id": "expert-2",
                "observations": [
                    {"observation_id": batch.pair_ids[0], "response": 1},
                    {"observation_id": batch.pair_ids[0], "response": 0},
                ],
            },
        )

        assert unknown.status_code == 422
        assert duplicate.status_code == 422
        assert self.db.count_observations() == 0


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
        assert cfg.batch_size is None
        assert cfg.cors_allowed_origins == ()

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
            "CORS_ALLOWED_ORIGINS": ("https://survey.example.org, https://preview.example.org"),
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
        assert cfg.cors_allowed_origins == (
            "https://survey.example.org",
            "https://preview.example.org",
        )

    def test_cors_origins_ignore_whitespace_and_empty_entries(self):
        env = {
            "CORS_ALLOWED_ORIGINS": (" https://survey.example.org, ,https://preview.example.org, ")
        }
        assert cors_allowed_origins_from_env(env) == (
            "https://survey.example.org",
            "https://preview.example.org",
        )


class TestMetricsEndpoint:
    """Test the /metrics endpoint responses."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.app, self.orch, self.db, self.storage = _make_test_app(str(tmp_path / "test.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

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
                "/assign",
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
            "/assign",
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
    def setup(self, tmp_path):
        self.app, self.orch, self.db, self.storage = _make_test_app(str(tmp_path / "test.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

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


class TestTrainEndpoint:
    """Test the POST /train endpoint through the HTTP layer."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.app, self.orch, self.db, self.storage = _make_test_app(str(tmp_path / "test.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

    def _assign_and_respond(self, n: int) -> str:
        """Assign n participants and submit responses. Returns first version."""
        version = ""
        for i in range(n):
            resp = self.client.post(
                "/assign",
                json={"participant_id": f"train-{i:03d}", "covariates": {"age": 20 + i}},
            )
            assert resp.status_code == 200
            if i == 0:
                version = resp.json()["model_version"]

            self.client.post(
                "/submit-response",
                json={
                    "participant_id": f"train-{i:03d}",
                    "response": float(i),
                    "response_time": "2026-01-01T00:00:00Z",
                },
            )
        return version

    def test_train_returns_new_version(self):
        """POST /train creates a new model version."""
        old_version = self._assign_and_respond(5)

        resp = self.client.post("/train")
        assert resp.status_code == 200
        data = resp.json()
        assert "version" in data
        assert data["version"] != old_version

    def test_train_subsequent_assignments_use_new_version(self):
        """After /train, new assignments use the retrained model version."""
        self._assign_and_respond(5)

        # Train
        train_resp = self.client.post("/train")
        assert train_resp.status_code == 200
        new_version = train_resp.json()["version"]

        # New assignment should use the new version
        resp = self.client.post(
            "/assign",
            json={"participant_id": "post-train-001", "covariates": {"age": 30}},
        )
        assert resp.status_code == 200
        assert resp.json()["model_version"] == new_version

    def test_train_no_data_static_model_succeeds(self):
        """POST /train with a static model succeeds even without participant data."""
        resp = self.client.post("/train")
        assert resp.status_code == 200

    def test_train_updates_metrics(self):
        """POST /train increments training metrics."""
        self._assign_and_respond(3)

        self.client.post("/train")

        metrics = self.client.get("/metrics").json()
        assert metrics["training_runs_total"] >= 1
        assert metrics["training_duration"]["count"] >= 1

    def test_train_version_persisted_in_storage(self):
        """The trained model version exists in storage."""
        self._assign_and_respond(5)

        resp = self.client.post("/train")
        version = resp.json()["version"]

        assert self.storage.get_latest_version() == version
        assert self.storage.load_model(version) is not None
