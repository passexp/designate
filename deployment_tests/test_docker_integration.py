"""Docker integration tests for the full designate stack.

These tests exercise the real API over HTTP against containers running
PostgreSQL and the FastAPI runner. They are auto-skipped when Docker
is not available.
"""

from __future__ import annotations

import time

import httpx
from conftest import make_participant_id

EXPECTED_TREATMENTS = {"control", "treatment"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assign_participant(
    client: httpx.Client,
    participant_id: str | None = None,
    age: float = 30.0,
    score: float = 50.0,
) -> httpx.Response:
    """POST /assign with the given covariates."""
    pid = participant_id or make_participant_id()
    return client.post(
        "/assign",
        json={
            "participant_id": pid,
            "covariates": {"age": age, "score": score},
        },
    )


def _submit_response(
    client: httpx.Client,
    participant_id: str,
    response: float = 1.0,
) -> httpx.Response:
    """POST /submit-response for a participant."""
    return client.post(
        "/submit-response",
        json={"participant_id": participant_id, "response": response},
    )


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestHealthAndSchema:
    """Service is up, config is served correctly."""

    def test_health_endpoint(self, client: httpx.Client) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["database"] is True
        assert data["model_version"] is not None

    def test_schema_endpoint(self, client: httpx.Client) -> None:
        resp = client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert data["experiment"]["name"] == "docker-integration-test"
        assert "age" in data["covariates"]
        assert "score" in data["covariates"]
        assert set(data["treatments"]["labels"]) == EXPECTED_TREATMENTS


class TestSynchronousAssignment:
    """POST /assign flow."""

    def test_assign_returns_treatment(self, client: httpx.Client) -> None:
        pid = make_participant_id("sync")
        resp = _assign_participant(client, pid)
        assert resp.status_code == 200
        data = resp.json()
        assert data["treatment"] in EXPECTED_TREATMENTS
        assert data["model_version"] is not None
        assert data["participant_id"] == pid

    def test_get_treatment_after_assign(self, client: httpx.Client) -> None:
        pid = make_participant_id("get")
        _assign_participant(client, pid)
        resp = client.get(f"/get-treatment/{pid}")
        assert resp.status_code == 200
        assert resp.json()["treatment"] in EXPECTED_TREATMENTS

    def test_get_treatment_unknown_participant(self, client: httpx.Client) -> None:
        resp = client.get(f"/get-treatment/{make_participant_id('unknown')}")
        assert resp.status_code == 404


class TestAsyncAssignment:
    """POST /submit-covariates + GET /assign-treatment flow."""

    def test_submit_then_assign(self, client: httpx.Client) -> None:
        pid = make_participant_id("async")
        submit = client.post(
            "/submit-covariates",
            json={"participant_id": pid, "covariates": {"age": 25.0, "score": 70.0}},
        )
        assert submit.status_code == 202

        assign = client.get(f"/assign-treatment/{pid}", params={"timeout": 10})
        assert assign.status_code == 200
        data = assign.json()
        assert data["treatment"] in EXPECTED_TREATMENTS
        assert data["participant_id"] == pid

    def test_assign_treatment_timeout_for_unknown(self, client: httpx.Client) -> None:
        pid = make_participant_id("never-submitted")
        resp = client.get(f"/assign-treatment/{pid}", params={"timeout": 2})
        assert resp.status_code == 404


class TestResponseRecording:
    """POST /submit-response."""

    def test_submit_response_success(self, client: httpx.Client) -> None:
        pid = make_participant_id("resp")
        _assign_participant(client, pid)
        resp = _submit_response(client, pid)
        assert resp.status_code == 204

    def test_submit_response_unknown_participant(self, client: httpx.Client) -> None:
        resp = _submit_response(client, make_participant_id("no-assign"))
        assert resp.status_code == 404


class TestMetrics:
    """GET /metrics."""

    def test_metrics_structure(self, client: httpx.Client) -> None:
        # Ensure at least one assignment exists for meaningful metrics
        pid = make_participant_id("metrics-struct")
        _assign_participant(client, pid)

        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "assignments_total" in data
        assert "responses_total" in data
        assert "training_runs_total" in data
        assert "current_model_version" in data

    def test_metrics_increment_after_assignment(self, client: httpx.Client) -> None:
        before = client.get("/metrics").json()["assignments_total"]
        pid = make_participant_id("metrics-inc")
        _assign_participant(client, pid)
        after = client.get("/metrics").json()["assignments_total"]
        assert after == before + 1


class TestManualTrain:
    """POST /train and version changes."""

    def test_train_with_data(self, client: httpx.Client) -> None:
        initial_version = client.get("/health").json()["model_version"]

        # Generate training data
        for i in range(5):
            pid = make_participant_id("train")
            _assign_participant(client, pid, age=20 + i * 5, score=40 + i * 10)
            _submit_response(client, pid, response=float(i % 2))

        resp = client.post("/train")
        assert resp.status_code == 200
        new_version = resp.json()["version"]
        assert new_version != initial_version

    def test_new_assignments_use_trained_version(self, client: httpx.Client) -> None:
        # Train first
        for i in range(5):
            pid = make_participant_id("pre-train")
            _assign_participant(client, pid, age=25 + i, score=55 + i)
            _submit_response(client, pid, response=float(i % 2))

        train_resp = client.post("/train")
        trained_version = train_resp.json()["version"]

        # Wait for model refresh (MODEL_REFRESH_INTERVAL=2)
        time.sleep(3)

        pid = make_participant_id("post-train")
        assign_resp = _assign_participant(client, pid)
        assert assign_resp.json()["model_version"] == trained_version


class TestAdaptationLifecycle:
    """Full end-to-end adaptation cycle."""

    def test_full_adaptation_cycle(self, client: httpx.Client) -> None:
        initial_version = client.get("/health").json()["model_version"]

        # Assign 20 participants with varied covariates
        pids = []
        for i in range(20):
            pid = make_participant_id("lifecycle")
            resp = _assign_participant(client, pid, age=18 + i * 2, score=30 + i * 3)
            assert resp.status_code == 200
            pids.append(pid)

        # Submit responses for all 20
        for i, pid in enumerate(pids):
            resp = _submit_response(client, pid, response=float(i % 3))
            assert resp.status_code == 204

        # Train and verify version change
        train_resp = client.post("/train")
        assert train_resp.status_code == 200
        new_version = train_resp.json()["version"]
        assert new_version != initial_version

        # Wait for model refresh
        time.sleep(3)

        # New assignment uses the trained version
        pid = make_participant_id("post-lifecycle")
        assign_resp = _assign_participant(client, pid)
        assert assign_resp.status_code == 200
        assert assign_resp.json()["model_version"] == new_version

        # Metrics reflect all activity
        metrics = client.get("/metrics").json()
        assert metrics["assignments_total"] >= 21
        assert metrics["responses_total"] >= 20
        assert metrics["training_runs_total"] >= 1

    def test_multiple_train_cycles(self, client: httpx.Client) -> None:
        # First training round
        for i in range(5):
            pid = make_participant_id("cycle1")
            _assign_participant(client, pid, age=20 + i, score=40 + i)
            _submit_response(client, pid, response=1.0)

        v1 = client.post("/train").json()["version"]

        # Second training round
        for i in range(5):
            pid = make_participant_id("cycle2")
            _assign_participant(client, pid, age=30 + i, score=60 + i)
            _submit_response(client, pid, response=0.0)

        v2 = client.post("/train").json()["version"]

        assert v1 != v2
