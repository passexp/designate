"""The API contract: the OpenAPI schema is pinned and every error carries a stable code."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import running_app
from designate.models.bt_set_disagreement import BATCH_SCHEMA
from runner.errors import STATUS, ErrorCode
from runner.main import PairBatch, app

SNAPSHOT = Path(__file__).parent / "openapi_contract.json"
UPDATE = "UPDATE_OPENAPI_CONTRACT"


def _contract() -> dict:
    """The parts of the OpenAPI schema clients depend on."""
    schema = app.openapi()
    return {"paths": schema["paths"], "components": schema["components"]}


def test_openapi_contract_is_unchanged():
    """A contract change must be deliberate.

    If this fails because you meant to change the API, regenerate the
    snapshot with ``UPDATE_OPENAPI_CONTRACT=1 uv run pytest
    runner/tests/test_contract.py``, review its diff and update
    ``docs/reference/rest-api.md``.
    """
    contract = _contract()
    if os.environ.get(UPDATE):
        SNAPSHOT.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    assert contract == json.loads(SNAPSHOT.read_text())


def test_every_code_has_a_status_and_every_error_response_is_declared():
    assert set(STATUS) == set(ErrorCode)
    for path, operations in _contract()["paths"].items():
        for method, operation in operations.items():
            errors = {s: r for s, r in operation["responses"].items() if not s.startswith("2")}
            assert "503" in errors, f"{method} {path}"
            for status, response in errors.items():
                ref = response["content"]["application/json"]["schema"]["$ref"]
                assert ref.endswith("/ErrorResponse"), f"{method} {path} {status}"


def test_fallback_batch_schema_matches_the_stored_treatment():
    assert PairBatch.model_json_schema()["properties"]["schema"]["const"] == BATCH_SCHEMA


class TestErrorCodes:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        with running_app(tmp_path) as (self.client, self.orch, _, _):
            yield

    def _error(self, resp) -> tuple[int, str]:
        body = resp.json()
        assert set(body) == {"detail", "code"}
        return resp.status_code, body["code"]

    def _assign(self, pid: str = "p1", covariates: dict | None = None):
        body = {"participant_id": pid, "covariates": covariates or {"age": 30}}
        return self.client.post("/assign", json=body)

    def _respond(self, response, pid: str = "p1"):
        body = {"participant_id": pid, "response": response}
        return self.client.post("/submit-response", json=body)

    def test_request_schema_errors(self):
        resp = self.client.post("/assign", json={"participant_id": "p1"})
        assert self._error(resp) == (422, "invalid_request")
        assert resp.json()["detail"][0]["loc"] == ["body", "covariates"]
        resp = self.client.get("/assign-treatment/p1?timeout=0")
        assert self._error(resp) == (422, "invalid_request")

    def test_assignment_errors(self):
        assert self._error(self._assign(covariates={"age": "old"})) == (422, "invalid_covariates")
        body = {"participant_id": "p2", "covariates": {"age": "old"}}
        resp = self.client.post("/submit-covariates", json=body)
        assert self._error(resp) == (422, "invalid_covariates")
        for path in ("/get-treatment/ghost", "/assign-treatment/ghost"):
            assert self._error(self.client.get(path)) == (404, "participant_not_assigned")

    def test_response_errors(self):
        assert self._error(self._respond(1, pid="ghost")) == (404, "participant_not_assigned")
        self._assign()
        assert self._error(self._respond(None)) == (422, "invalid_response")
        assert self._respond(1).status_code == 204
        assert self._respond(1).status_code == 204
        assert self._error(self._respond(0)) == (409, "response_conflict")

    def test_training_and_availability_errors(self, monkeypatch):
        monkeypatch.setattr(
            self.orch._updater, "train", lambda *_: (_ for _ in ()).throw(RuntimeError("no data"))
        )
        assert self._error(self.client.post("/train")) == (400, "training_failed")
        monkeypatch.setattr(self.orch.db, "health_check", lambda: False)
        resp = self.client.get("/health")
        assert self._error(resp) == (503, "service_unavailable")
        assert resp.json()["detail"]["database"] is False
