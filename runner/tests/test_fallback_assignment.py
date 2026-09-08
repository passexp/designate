"""Tests for browser-side uniform fallback assignment reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from designate.config.schema import (
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.bt_set_disagreement import (
    BTBatchAssignment,
    BTSetDisagreementModel,
    encode_batch_assignment,
)
from designate.models.serialization import serialize_model
from designate.storage.memory import MemoryStorage
from fastapi.testclient import TestClient
from runner.config import RuntimeConfig
from runner.main import PendingAssignments, app
from runner.metrics import Metrics
from runner.orchestration import AsyncOrchestrator

ITEM_COUNT = 36
BATCH_SIZE = 15
ITEM_LABELS = [f"R{index:02d}" for index in range(1, ITEM_COUNT + 1)]
PAIR_LABELS = [
    f"pair:{left}:{right}"
    for left in range(1, ITEM_COUNT + 1)
    for right in range(left + 1, ITEM_COUNT + 1)
]


def fallback_treatment(pair_ids: list[str] | None = None) -> str:
    """Encode a valid uniform sample-without-replacement fallback batch."""
    selected = PAIR_LABELS[:BATCH_SIZE] if pair_ids is None else pair_ids
    pair_count = len(PAIR_LABELS)
    return encode_batch_assignment(
        BTBatchAssignment(
            pair_ids=tuple(selected),
            nominal_probabilities=(1 / pair_count,) * BATCH_SIZE,
            conditional_probabilities=tuple(1 / (pair_count - slot) for slot in range(BATCH_SIZE)),
        )
    )


def fallback_envelope(
    treatment: str,
    *,
    method: str = "browser_uniform_fallback",
) -> dict[str, str]:
    return {"method": method, "treatment": treatment}


def observation_payload(
    treatment: str | None,
    *,
    participant_id: str = "fallback-p1",
    observation_id: str = PAIR_LABELS[0],
    response: int = 1,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "participant_id": participant_id,
        "observations": [{"observation_id": observation_id, "response": response}],
    }
    if treatment is not None:
        payload["fallback_assignment"] = fallback_envelope(treatment)
    return payload


def response_payload(
    treatment: str | None,
    *,
    participant_id: str = "fallback-p1",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "participant_id": participant_id,
        "response": [1] * BATCH_SIZE,
    }
    if treatment is not None:
        payload["fallback_assignment"] = fallback_envelope(treatment)
    return payload


@pytest.fixture()
def fallback_app(tmp_path):
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="fallback-test"),
        covariates={},
        treatments=TreatmentConfig(labels=PAIR_LABELS),
        model=ModelConfig(
            type=ModelType.BT_SET_DISAGREEMENT,
            hyperparameters={
                "item_labels": ITEM_LABELS,
                "batch_size": BATCH_SIZE,
                "seed": 42,
            },
        ),
    )
    db = SQLiteBackend(str(tmp_path / "fallback.db"))
    storage = MemoryStorage()
    version = "v20260908T000000"
    storage.save_model(
        version,
        serialize_model(BTSetDisagreementModel(ITEM_LABELS, batch_size=BATCH_SIZE, seed=42)),
    )
    runtime = RuntimeConfig(
        config_path=Path("/tmp/fallback-test.yaml"),
        monitor_poll_interval=999,
        model_refresh_interval=999,
    )
    orchestrator = AsyncOrchestrator(runtime, config, db, storage)
    orchestrator._assignment.load_model()
    app.state.orchestrator = orchestrator
    app.state.db = db
    app.state.metrics = Metrics()
    app.state.pending = PendingAssignments()
    client = TestClient(app, raise_server_exceptions=False)

    yield client, db, version, orchestrator

    orchestrator._pool.shutdown(wait=True)
    db.close()
    app.state.orchestrator = None
    app.state.db = None


def test_observation_envelope_registers_uniform_batch_with_fallback_provenance(fallback_app):
    client, db, _, _ = fallback_app
    treatment = fallback_treatment()

    response = client.post(
        "/submit-observations",
        json=observation_payload(treatment),
    )

    assert response.status_code == 200
    assert response.json() == {
        "participant_id": "fallback-p1",
        "created": 1,
        "updated": 0,
        "unchanged": 0,
    }
    row = db.get_participant(
        "fallback-p1",
        ["raw_data", "processed_data", "treatment", "assignment_probs", "model_version"],
    )
    assert row == {
        "raw_data": {"assignment_method": "browser_uniform_fallback"},
        "processed_data": {},
        "treatment": treatment,
        "assignment_probs": dict.fromkeys(PAIR_LABELS, 1 / len(PAIR_LABELS)),
        "model_version": None,
    }


def test_response_envelope_registers_before_final_response_validation(fallback_app):
    client, db, _, _ = fallback_app
    treatment = fallback_treatment()

    response = client.post("/submit-response", json=response_payload(treatment))

    assert response.status_code == 204
    row = db.get_participant("fallback-p1", ["treatment", "model_version", "response"])
    assert row is not None
    assert row["treatment"] == treatment
    assert row["model_version"] is None
    assert row["response"] == json.dumps([1] * BATCH_SIZE, separators=(",", ":"))
    assert db.count_participant_observations("fallback-p1") == BATCH_SIZE


def test_envelope_is_optional_for_existing_assignment(fallback_app):
    client, db, version, _ = fallback_app
    assignment = client.post(
        "/assign",
        json={"participant_id": "adaptive-p1", "covariates": {}},
    )
    assert assignment.status_code == 200
    treatment = json.loads(assignment.json()["treatment"])

    response = client.post(
        "/submit-observations",
        json=observation_payload(
            None,
            participant_id="adaptive-p1",
            observation_id=treatment["pair_ids"][0],
        ),
    )

    assert response.status_code == 200
    row = db.get_participant("adaptive-p1", ["model_version", "raw_data"])
    assert row == {"model_version": version, "raw_data": {}}


def test_identical_envelope_retry_is_idempotent_after_an_observation(fallback_app):
    client, db, _, _ = fallback_app
    treatment = fallback_treatment()
    payload = observation_payload(treatment)

    first = client.post("/submit-observations", json=payload)
    retry = client.post("/submit-observations", json=payload)

    assert first.status_code == 200
    assert retry.status_code == 200
    assert retry.json()["unchanged"] == 1
    assert db.count_participants() == 1
    assert db.count_participant_observations("fallback-p1") == 1


def test_rejects_any_other_fallback_method(fallback_app):
    client, db, _, _ = fallback_app
    payload = observation_payload(fallback_treatment())
    payload["fallback_assignment"] = fallback_envelope(
        fallback_treatment(),
        method="adaptive",
    )

    response = client.post("/submit-observations", json=payload)

    assert response.status_code == 422
    assert db.count_participants() == 0


@pytest.mark.parametrize(
    ("endpoint", "payload_factory"),
    [
        ("/submit-observations", observation_payload),
        ("/submit-response", response_payload),
    ],
)
@pytest.mark.parametrize(
    "probability_field",
    ["nominal_probabilities", "conditional_probabilities"],
)
def test_both_envelopes_reject_nonuniform_reported_probabilities(
    fallback_app,
    endpoint,
    payload_factory,
    probability_field,
):
    client, db, _, _ = fallback_app
    treatment = json.loads(fallback_treatment())
    treatment[probability_field][4] *= 2

    response = client.post(endpoint, json=payload_factory(json.dumps(treatment)))

    assert response.status_code == 422
    assert "probability in slot 5" in response.json()["detail"]
    assert db.count_participants() == 0


def test_rejects_pair_outside_configured_universe(fallback_app):
    client, db, _, _ = fallback_app
    treatment = json.loads(fallback_treatment())
    treatment["pair_ids"][0] = "pair:1:37"

    response = client.post(
        "/submit-observations",
        json=observation_payload(json.dumps(treatment)),
    )

    assert response.status_code == 422
    assert "unknown pair IDs" in response.json()["detail"]
    assert db.count_participants() == 0


def test_clean_adaptive_assignment_can_be_replaced_after_lost_assign_response(fallback_app):
    client, db, _, _ = fallback_app
    adaptive = client.post(
        "/assign",
        json={"participant_id": "fallback-p1", "covariates": {}},
    )
    assert adaptive.status_code == 200
    adaptive_treatment = adaptive.json()["treatment"]
    treatment = fallback_treatment()
    if treatment == adaptive_treatment:
        treatment = fallback_treatment(PAIR_LABELS[BATCH_SIZE : 2 * BATCH_SIZE])

    response = client.post(
        "/submit-observations",
        json=observation_payload(treatment),
    )

    assert response.status_code == 200
    row = db.get_participant("fallback-p1", ["treatment", "model_version", "raw_data"])
    assert row == {
        "treatment": treatment,
        "model_version": None,
        "raw_data": {"assignment_method": "browser_uniform_fallback"},
    }


def test_adaptive_assignment_with_an_observation_cannot_be_replaced(fallback_app):
    client, db, _, _ = fallback_app
    adaptive = client.post(
        "/assign",
        json={"participant_id": "fallback-p1", "covariates": {}},
    )
    assert adaptive.status_code == 200
    adaptive_treatment = adaptive.json()["treatment"]
    adaptive_pair = json.loads(adaptive_treatment)["pair_ids"][0]
    assert (
        client.post(
            "/submit-observations",
            json=observation_payload(
                None,
                observation_id=adaptive_pair,
            ),
        ).status_code
        == 200
    )
    treatment = fallback_treatment()
    if treatment == adaptive_treatment:
        treatment = fallback_treatment(PAIR_LABELS[BATCH_SIZE : 2 * BATCH_SIZE])

    conflict = client.post(
        "/submit-observations",
        json=observation_payload(treatment),
    )

    assert conflict.status_code == 409
    assert "outcomes for another assignment" in conflict.json()["detail"]
    stored = db.get_participant("fallback-p1", ["treatment"])
    assert stored == {"treatment": adaptive_treatment}


def test_different_fallback_cannot_replace_registered_fallback(fallback_app):
    client, db, _, _ = fallback_app
    first_treatment = fallback_treatment()
    conflicting_treatment = fallback_treatment(PAIR_LABELS[1 : BATCH_SIZE + 1])
    assert (
        client.post(
            "/submit-observations",
            json=observation_payload(first_treatment),
        ).status_code
        == 200
    )

    conflict = client.post(
        "/submit-observations",
        json=observation_payload(
            conflicting_treatment,
            observation_id=PAIR_LABELS[1],
        ),
    )

    assert conflict.status_code == 409
    stored = db.get_participant("fallback-p1", ["treatment"])
    assert stored == {"treatment": first_treatment}


def test_rejects_fallback_after_selection_stage(fallback_app):
    client, db, _, orchestrator = fallback_app
    orchestrator._assignment._model.phase = "evaluation"

    response = client.post(
        "/submit-observations",
        json=observation_payload(fallback_treatment()),
    )

    assert response.status_code == 422
    assert "unavailable after the selection stage" in response.json()["detail"]
    assert db.count_participants() == 0


def test_registered_fallback_can_reconcile_after_selection_stage(fallback_app):
    client, db, _, orchestrator = fallback_app
    treatment = fallback_treatment()
    assert (
        client.post(
            "/submit-observations",
            json=observation_payload(treatment),
        ).status_code
        == 200
    )
    orchestrator._assignment._model.phase = "evaluation"

    response = client.post(
        "/submit-observations",
        json=observation_payload(
            treatment,
            observation_id=PAIR_LABELS[1],
        ),
    )

    assert response.status_code == 200
    assert db.count_participant_observations("fallback-p1") == 2
