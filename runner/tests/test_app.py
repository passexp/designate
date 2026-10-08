"""Tests for the FastAPI app endpoints."""

from __future__ import annotations

import threading

import pytest
from conftest import make_config, running_app
from designate.models import ModelType

CONFIG = make_config()


class TestEndpoints:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        with running_app(tmp_path, CONFIG) as (self.client, self.orch, self.db, self.storage):
            self.app = self.client.app
            yield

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


class TestRunnerRegressions:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        with running_app(tmp_path, CONFIG) as (self.client, self.orch, self.db, self.storage):
            yield

    def _assign(self, pid="p1", covariates=None):
        return self.client.post(
            "/assign",
            json={
                "participant_id": pid,
                "covariates": {"age": 30} if covariates is None else covariates,
            },
        )

    def test_invalid_covariates_are_422(self):
        """Regression: validation errors surfaced as 500."""
        resp = self._assign(covariates={"age": "old"})
        assert resp.status_code == 422
        assert "Cannot convert" in resp.json()["detail"]
        assert self._assign(covariates={}).status_code == 422

    def test_get_treatment_without_treatment_is_404(self):
        """Regression: a row without a treatment made the response model fail (500)."""
        self.db.upsert_participant("p1", {"raw_data": {"age": 1}})
        assert self.client.get("/get-treatment/p1").status_code == 404

    def test_second_different_response_is_409(self):
        self._assign()
        body = {"participant_id": "p1", "response": 1}
        assert self.client.post("/submit-response", json=body).status_code == 204
        assert self.client.post("/submit-response", json=body).status_code == 204  # retry
        assert self.client.get("/metrics").json()["responses_total"] == 1
        body["response"] = 0
        assert self.client.post("/submit-response", json=body).status_code == 409

    def test_null_response_is_422(self):
        """Regression: a null response surfaced as 500."""
        self._assign()
        body = {"participant_id": "p1", "response": None}
        assert self.client.post("/submit-response", json=body).status_code == 422

    def test_failed_assignments_are_not_counted(self):
        before = self.client.get("/metrics").json()["assignments_total"]
        assert self._assign(covariates={"age": "old"}).status_code == 422
        assert self.client.get("/metrics").json()["assignments_total"] == before

    def test_client_response_time_is_rejected_as_unknown_field_or_ignored(self):
        self._assign()
        resp = self.client.post(
            "/submit-response",
            json={"participant_id": "p1", "response": 1, "response_time": "1999-01-01T00:00:00"},
        )
        assert resp.status_code == 204
        row = self.db.get_participant("p1", ["response_time"])
        assert row is not None
        assert row["response_time"].year >= 2026

    def test_health_reports_readiness(self):
        data = self.client.get("/health").json()
        assert data["ready"] is True
        assert data["model_version"] == self.orch.model_version

    def test_invalid_background_covariates_are_422_at_submission(self):
        """Regression: invalid covariates got 202, then 404 from /assign-treatment."""
        resp = self.client.post(
            "/submit-covariates", json={"participant_id": "bad", "covariates": {"age": "x"}}
        )
        assert resp.status_code == 422
        assert self.orch._pending == {}
        assert self.client.get("/assign-treatment/bad").status_code == 404

    def test_background_failure_is_reported_to_a_later_lookup(self, monkeypatch):
        def failing_assign(pid, covariates):
            raise RuntimeError("No model loaded")

        monkeypatch.setattr(self.orch._assignment, "assign", failing_assign)
        body = {"participant_id": "p9", "covariates": {"age": 30}}
        assert self.client.post("/submit-covariates", json=body).status_code == 202
        for _ in range(100):  # let the background task finish before looking it up
            if not self.orch._pending:
                break
            threading.Event().wait(0.01)
        resp = self.client.get("/assign-treatment/p9")
        assert resp.status_code == 503
        assert "No model loaded" in resp.json()["detail"]
        assert self.client.get("/assign-treatment/p9").status_code == 404

    def test_successful_synchronous_retry_clears_background_failure(self, monkeypatch):
        body = {"participant_id": "retry", "covariates": {"age": 30}}

        def failing_assign(pid, covariates):
            raise RuntimeError("temporary assignment failure")

        with monkeypatch.context() as patch:
            patch.setattr(self.orch._assignment, "assign", failing_assign)
            assert self.client.post("/submit-covariates", json=body).status_code == 202
            for _ in range(100):
                if "retry" in self.orch._failed:
                    break
                threading.Event().wait(0.01)
            assert "retry" in self.orch._failed

        assigned = self.client.post("/assign", json=body)
        assert assigned.status_code == 200
        lookup = self.client.get("/assign-treatment/retry")
        assert lookup.status_code == 200
        assert lookup.json() == assigned.json()
        assert self.db.count_participants() == 1
        assert "retry" not in self.orch._failed

    def test_timeout_does_not_cause_a_second_assignment(self, monkeypatch):
        """Regression: after a waiter timed out, a resubmit started a duplicate task."""
        release = threading.Event()
        real_assign = self.orch._assignment.assign
        calls: list[str] = []

        def slow_assign(pid, covariates):
            calls.append(pid)
            release.wait(5)
            return real_assign(pid, covariates)

        monkeypatch.setattr(self.orch._assignment, "assign", slow_assign)
        body = {"participant_id": "slow", "covariates": {"age": 30}}
        assert self.client.post("/submit-covariates", json=body).json()["status"] == "accepted"
        assert self.client.get("/assign-treatment/slow?timeout=0.1").status_code == 408
        assert self.client.post("/submit-covariates", json=body).json()["status"] == (
            "already_pending"
        )
        release.set()
        assert self.client.get("/assign-treatment/slow?timeout=5").status_code == 200
        assert calls == ["slow"]
        assert self.orch._pending == {}

    def test_pending_entries_do_not_leak(self):
        """Regression: finished background assignments stayed registered forever."""
        for i in range(5):
            self.client.post(
                "/submit-covariates", json={"participant_id": f"p{i}", "covariates": {"age": i}}
            )
        for i in range(5):
            assert self.client.get(f"/assign-treatment/p{i}?timeout=5").status_code == 200
        assert self.orch._pending == {}

    def test_training_is_counted_in_metrics(self):
        self._assign()
        self.client.post("/train")
        assert self.client.get("/metrics").json()["training_runs_total"] == 1


def test_invalid_response_for_outcome_model_is_422(tmp_path):
    config = make_config(model_type=ModelType.THOMPSON_SAMPLING)
    with running_app(tmp_path, config) as (client, _orch, db, _storage):
        client.post("/assign", json={"participant_id": "p1", "covariates": {"age": 30}})
        body = {"participant_id": "p1", "response": "clicked"}
        resp = client.post("/submit-response", json=body)
        assert resp.status_code == 422
        assert "finite numeric" in resp.json()["detail"]
        row = db.get_participant("p1", ["response"])
        assert row is not None
        assert row["response"] is None
