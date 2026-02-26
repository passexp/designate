"""Tests for the FastAPI app endpoints."""

from __future__ import annotations

import pytest
from conftest import make_test_app
from fastapi.testclient import TestClient


class TestEndpoints:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.app, self.orch, self.db = make_test_app(str(tmp_path / "test.db"))
        self.client = TestClient(self.app, raise_server_exceptions=False)
        # Manually load model since we skip lifespan
        self.orch._assignment.load_model()
        yield
        self.app.state.orchestrator = None
        self.app.state.db = None

    def test_health(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["database"] is True

    def test_submit_covariates_returns_202(self):
        resp = self.client.post(
            "/submit-covariates",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["participant_id"] == "p1"
        assert "treatment" not in data

    def test_assign_synchronous(self):
        resp = self.client.post(
            "/assign",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["participant_id"] == "p1"
        assert data["treatment"] in ("A", "B")

    def test_assign_treatment_after_submit(self):
        self.client.post(
            "/submit-covariates",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        resp = self.client.get("/assign-treatment/p1?timeout=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["participant_id"] == "p1"
        assert data["treatment"] in ("A", "B")

    def test_assign_treatment_already_assigned(self):
        # Synchronous assign first
        self.client.post(
            "/assign",
            json={"participant_id": "p1", "covariates": {"age": 30}},
        )
        # assign-treatment returns immediately for existing participants
        resp = self.client.get("/assign-treatment/p1")
        assert resp.status_code == 200
        assert resp.json()["treatment"] in ("A", "B")

    def test_assign_treatment_not_found(self):
        resp = self.client.get("/assign-treatment/unknown")
        assert resp.status_code == 404

    def test_get_treatment(self):
        # First assign synchronously
        self.client.post(
            "/assign",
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
            "/assign",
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
