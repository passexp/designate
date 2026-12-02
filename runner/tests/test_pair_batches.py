"""Runner tests for observation-stream models, uniform fallbacks and response barriers."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pytest
from conftest import make_config, running_app
from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    UpdateMode,
    UpdatesConfig,
)
from designate.models import ModelType, PairwiseRankThenEvaluateModel
from designate.models.bt_set_disagreement import (
    UNIFORM_FALLBACK,
    BTBatchAssignment,
    decode_batch_assignment,
    encode_batch_assignment,
)
from runner.config import RuntimeConfig, cors_allowed_origins_from_env

ITEMS = ["R01", "R02", "R03", "R04", "R05"]
PAIRS = [f"pair:{a + 1}:{b + 1}" for a, b in combinations(range(len(ITEMS)), 2)]


def _config(
    model_type: str = ModelType.BT_SET_DISAGREEMENT,
    *,
    hyperparameters: dict | None = None,
    updates: UpdatesConfig | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="pairs"),
        covariates={},
        treatments=DiscreteTreatments(labels=ITEMS),
        model=ModelConfig(
            type=model_type,
            hyperparameters=hyperparameters or {"batch_size": 3, "n_mc": 20},
            seed=42,
        ),
        updates=updates or UpdatesConfig(),
    )


def _fallback(pair_ids: tuple[str, ...] = tuple(PAIRS[:3]), nominal: float | None = None) -> str:
    n = len(PAIRS)
    return encode_batch_assignment(
        BTBatchAssignment(
            pair_ids,
            (nominal or 1 / n,) * len(pair_ids),
            tuple(1 / (n - slot) for slot in range(len(pair_ids))),
        )
    )


def _envelope(treatment: str, method: str = UNIFORM_FALLBACK) -> dict:
    """The wire form: the batch is a JSON object, not the stored string."""
    return {"method": method, "treatment": json.loads(treatment)}


def _assign(client, pid: str) -> tuple[str, ...]:
    resp = client.post("/assign", json={"participant_id": pid, "covariates": {}})
    assert resp.status_code == 200, resp.text
    return decode_batch_assignment(resp.json()["treatment"]).pair_ids


def _observe(client, pid: str, observations: list[tuple[str, int]], **extra):
    body = {
        "participant_id": pid,
        "observations": [{"observation_id": o, "response": r} for o, r in observations],
        **extra,
    }
    return client.post("/submit-observations", json=body)


class TestObservations:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        with running_app(tmp_path, _config()) as (self.client, self.orch, self.db, _):
            yield

    def test_progressive_observations_and_revisions(self):
        pairs = _assign(self.client, "p1")
        resp = _observe(self.client, "p1", [(pairs[0], 1), (pairs[1], 0)])
        assert resp.status_code == 200
        assert resp.json() == {"participant_id": "p1", "created": 2, "updated": 0, "unchanged": 0}
        resp = _observe(self.client, "p1", [(pairs[0], 1), (pairs[1], 1)])
        assert resp.json() | {"participant_id": "p1"} == {
            "participant_id": "p1",
            "created": 0,
            "updated": 1,
            "unchanged": 1,
        }
        assert _observe(self.client, "p1", [(pairs[2], 0)]).status_code == 200
        metrics = self.client.get("/metrics").json()
        assert metrics["observations_total"] == 4  # three created, one revised
        assert metrics["responses_total"] == 0
        assert self.db.count_observations() == 3

    def test_participant_level_response_is_rejected(self):
        _assign(self.client, "p1")
        for pid in ("p1", "ghost"):  # the model decides, whoever the participant is
            body = {"participant_id": pid, "response": [1, 1, 0]}
            resp = self.client.post("/submit-response", json=body)
            assert resp.status_code == 422
            assert resp.json()["code"] == "unsupported_for_model"
        assert self.db.get_participant("p1", ["response"]) == {"response": None}
        assert self.db.count_observations() == 0

    def test_observation_errors(self):
        pairs = _assign(self.client, "p1")
        other = next(p for p in PAIRS if p not in pairs)
        for observations in ([(other, 1)], [(pairs[0], 2)], [(pairs[0], 1), (pairs[0], 0)]):
            resp = _observe(self.client, "p1", observations)
            assert (resp.status_code, resp.json()["code"]) == (422, "invalid_observation")
        resp = _observe(self.client, "ghost", [(pairs[0], 1)])
        assert (resp.status_code, resp.json()["code"]) == (404, "participant_not_assigned")
        for observations in ([], [("", 1)]):  # rejected by the request schema
            resp = _observe(self.client, "p1", observations)
            assert (resp.status_code, resp.json()["code"]) == (422, "invalid_request")
        assert self.db.count_observations() == 0

    def test_observation_envelope_registers_a_uniform_fallback(self):
        treatment = _fallback()
        resp = _observe(
            self.client, "f1", [(PAIRS[0], 1)], fallback_assignment=_envelope(treatment)
        )
        assert resp.status_code == 200, resp.text
        row = self.db.get_participant("f1", ["raw_data", "treatment", "model_version"])
        assert row == {
            "raw_data": {"assignment_method": UNIFORM_FALLBACK},
            "treatment": treatment,
            "model_version": None,
        }
        got = self.client.get("/get-treatment/f1").json()
        assert got["treatment"] == treatment and got["model_version"] is None
        # Retrying with the same envelope is fine; another batch is not.
        resp = _observe(
            self.client, "f1", [(PAIRS[1], 0)], fallback_assignment=_envelope(treatment)
        )
        assert resp.status_code == 200
        other = _fallback((PAIRS[3], PAIRS[1], PAIRS[2]))
        resp = _observe(self.client, "f1", [(PAIRS[3], 0)], fallback_assignment=_envelope(other))
        assert (resp.status_code, resp.json()["code"]) == (409, "fallback_conflict")

    @pytest.mark.parametrize(
        ("envelope", "code"),
        [
            # Not a uniform draw for this model.
            (_envelope(_fallback(nominal=0.2)), "invalid_fallback"),
            (_envelope(_fallback((PAIRS[0], PAIRS[1], "pair:1:9"))), "invalid_fallback"),
            # Malformed: rejected by the request schema.
            (_envelope(_fallback(), method="adaptive"), "invalid_request"),
            ({"method": UNIFORM_FALLBACK, "treatment": _fallback()}, "invalid_request"),
            (_envelope(_fallback()) | {"note": "x"}, "invalid_request"),
            (
                {
                    "method": UNIFORM_FALLBACK,
                    "treatment": json.loads(_fallback()) | {"nominal_probabilities": [0.1]},
                },
                "invalid_request",
            ),
            (
                {
                    "method": UNIFORM_FALLBACK,
                    "treatment": json.loads(_fallback()) | {"schema": "v0"},
                },
                "invalid_request",
            ),
        ],
    )
    def test_invalid_envelopes_are_422(self, envelope, code):
        resp = _observe(self.client, "f3", [(PAIRS[0], 1)], fallback_assignment=envelope)
        assert (resp.status_code, resp.json()["code"]) == (422, code)
        assert self.db.get_participant("f3", ["treatment"]) is None

    def test_clean_assignment_can_be_replaced_but_not_after_an_outcome(self):
        _assign(self.client, "lost")
        resp = _observe(
            self.client, "lost", [(PAIRS[0], 1)], fallback_assignment=_envelope(_fallback())
        )
        assert resp.status_code == 200
        pairs = _assign(self.client, "answered")
        assert _observe(self.client, "answered", [(pairs[0], 1)]).status_code == 200
        resp = _observe(
            self.client, "answered", [(PAIRS[0], 1)], fallback_assignment=_envelope(_fallback())
        )
        assert resp.status_code == 409


def test_ordinary_model_rejects_observations(tmp_path):
    with running_app(tmp_path, make_config()) as (client, *_):
        client.post("/assign", json={"participant_id": "p1", "covariates": {"age": 1}})
        resp = _observe(client, "p1", [("x", 1)])
        assert (resp.status_code, resp.json()["code"]) == (422, "unsupported_for_model")


def test_assign_reports_the_version_that_made_the_assignment(tmp_path):
    config = _config(updates=UpdatesConfig(incremental_every=3, retrain_every=100))
    with running_app(tmp_path, config) as (client, orch, *_):
        first = client.post("/assign", json={"participant_id": "p1", "covariates": {}}).json()
        pairs = decode_batch_assignment(first["treatment"]).pair_ids
        assert _observe(client, "p1", [(p, 1) for p in pairs]).status_code == 200
        new = client.post("/train").json()["version"]
        assert new != first["model_version"] and orch.model_version == new
        again = client.post("/assign", json={"participant_id": "p1", "covariates": {}}).json()
        assert again == first


def test_response_barrier_updates_before_the_next_assignment(tmp_path):
    config = _config(
        updates=UpdatesConfig(
            incremental_every=4, retrain_every=100, mode=UpdateMode.RESPONSE_BARRIER
        )
    )
    with running_app(tmp_path, config) as (client, orch, db, _):
        assert orch._monitor_task is None
        initial = orch.model_version
        pairs = _assign(client, "p1")
        assert (
            _observe(client, "p1", [(pairs[0], 1), (pairs[1], 1), (pairs[2], 1)]).status_code == 200
        )
        assert orch.model_version == initial
        pairs = _assign(client, "p2")
        assert _observe(client, "p2", [(pairs[0], 1)]).status_code == 200
        updated = orch.model_version
        assert updated != initial
        assert db.get_version(str(updated)).n_responses == 4
        resp = client.post("/assign", json={"participant_id": "p3", "covariates": {}})
        assert resp.json()["model_version"] == updated


def test_response_barrier_catches_up_after_restart(tmp_path):
    config = _config(
        updates=UpdatesConfig(
            incremental_every=2, retrain_every=100, mode=UpdateMode.RESPONSE_BARRIER
        )
    )
    with running_app(tmp_path, _config()) as (client, orch, _, storage):
        initial = orch.model_version
        pairs = _assign(client, "p1")
        _observe(client, "p1", [(pairs[0], 1), (pairs[1], 0)])
        assert orch.model_version == initial  # polling mode, monitor far off
    # Same database, now with a barrier: the due update is made at start.
    with running_app(tmp_path, config, storage) as (client, orch, db, _):
        latest = db.latest_version()
        assert latest is not None and latest.n_responses == 2
        assert orch.model_version == latest.version


def test_staged_model_switches_to_the_evaluation_schedule(tmp_path):
    config = _config(
        ModelType.PAIRWISE_RANK_THEN_EVALUATE,
        hyperparameters={
            "batch_size": 3,
            "n_mc": 20,
            "initial_uniform_tasks": 0,
            "transition_after_observations": 5,
            "selected_count": 2,
            "challenger_count": 2,
        },
        updates=UpdatesConfig(
            incremental_every=50,
            retrain_every=500,
            final_update_at=5,
            mode=UpdateMode.RESPONSE_BARRIER,
        ),
    )
    with running_app(tmp_path, config) as (client, orch, db, _):
        for pid in ("s1", "s2"):
            pairs = _assign(client, pid)
            _observe(client, pid, [(p, 1) for p in pairs])
        frozen = orch.model_version
        assert db.get_version(str(frozen)).n_responses == 6
        model = orch._assignment.model
        assert isinstance(model, PairwiseRankThenEvaluateModel)
        assert model.phase == "evaluation"
        batches = [set(_assign(client, f"e{i}")) for i in range(2)]
        internal = {p for p in batches[0] & batches[1]}
        assert len(internal) == 1
        assert len((batches[0] | batches[1]) - internal) == 4
        pairs = _assign(client, "e3")
        _observe(client, "e3", [(p, 0) for p in pairs])
        assert orch.model_version == frozen  # past final_update_at
        resp = _observe(client, "late", [(PAIRS[0], 1)], fallback_assignment=_envelope(_fallback()))
        assert (resp.status_code, resp.json()["code"]) == (422, "unsupported_for_model")


def test_cors_origins_ignore_whitespace_and_empty_entries():
    env = {"CORS_ALLOWED_ORIGINS": " https://a.example , ,https://b.example,"}
    assert cors_allowed_origins_from_env(env) == ("https://a.example", "https://b.example")
    assert cors_allowed_origins_from_env({}) == ()
    runtime = RuntimeConfig.from_env({"DESIGNATE_CONFIG": "x.yaml", **env})
    assert runtime.cors_allowed_origins == ("https://a.example", "https://b.example")
    assert RuntimeConfig.from_env({"DESIGNATE_CONFIG": str(Path("x"))}).cors_allowed_origins == ()
