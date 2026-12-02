"""Tests for the pair-batch models and the observation-stream service paths."""

from __future__ import annotations

import json
from collections.abc import Generator
from itertools import combinations
from typing import Any

import numpy as np
import pytest
from designate.config.schema import (
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericCovariate,
    OutcomeConfig,
    OutcomeType,
    UpdatesConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.experiment import Experiment
from designate.models import (
    BTSetDisagreementModel,
    BTSetDisagreementParams,
    ModelType,
    PairwiseRankThenEvaluateModel,
    deserialize_model,
    serialize_model,
)
from designate.models.bt_set_disagreement import (
    UNIFORM_FALLBACK,
    BTBatchAssignment,
    decode_batch_assignment,
    decode_batch_response,
    encode_batch_assignment,
    fit_bt_laplace,
)
from designate.services.assignment import AssignmentConflictError, AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.services.monitor import MonitorAction, MonitorService
from designate.storage.memory import MemoryStorage
from designate.types import Observation

EMPTY = np.empty(0)


def _items(n: int) -> list[str]:
    return [f"R{i:02d}" for i in range(1, n + 1)]


def _bt(n: int = 4, **params: Any) -> BTSetDisagreementModel:
    params = {"batch_size": 3, "n_mc": 20, "initial_uniform_tasks": 0, **params}
    return BTSetDisagreementModel(_items(n), seed=params.pop("seed", 8217), **params)


def _batch(pair_ids: tuple[str, ...], p: float = 1 / 6) -> str:
    n = len(pair_ids)
    return encode_batch_assignment(BTBatchAssignment(pair_ids, (p,) * n, (p,) * n))


def _complete(label: str, vector: list[int]) -> Observation:
    """A participant's complete response (a vector, outside the scalar ``Response`` type)."""
    return Observation(EMPTY, label, vector)  # ty: ignore[invalid-argument-type]


def _uniform_fallback(pair_ids: tuple[str, ...], n_pairs: int) -> str:
    return encode_batch_assignment(
        BTBatchAssignment(
            pair_ids,
            (1 / n_pairs,) * len(pair_ids),
            tuple(1 / (n_pairs - slot) for slot in range(len(pair_ids))),
        )
    )


# ── Codecs and the Bradley--Terry fit ──


def test_codec_round_trip_is_canonical():
    batch = BTBatchAssignment(("pair:1:2", "pair:3:4"), (0.25, 0.5), (0.25, 2 / 3))
    label = encode_batch_assignment(batch)
    assert decode_batch_assignment(label) == batch
    assert encode_batch_assignment(decode_batch_assignment(label)) == label


@pytest.mark.parametrize(
    ("response", "expected"),
    [([1, 0, True], (1, 0, 1)), ("[0, 1, 1]", (0, 1, 1)), ({"responses": [1, 1, 0]}, (1, 1, 0))],
)
def test_response_codec_accepts_binary_vectors(response, expected):
    assert decode_batch_response(response, expected_count=3) == expected


@pytest.mark.parametrize("response", [[1, 0], [1, 0, 2], "nope", 1, [1, 0, None]])
def test_response_codec_rejects_invalid_vectors(response):
    with pytest.raises(ValueError):
        decode_batch_response(response, expected_count=3)


@pytest.mark.parametrize(
    "label",
    [
        "not json",
        json.dumps({"schema": "other"}),
        json.dumps(
            {
                "schema": "designate.bt_set_disagreement.batch.v1",
                "pair_ids": ["pair:1:2", "pair:1:2"],
                "nominal_probabilities": [0.5, 0.5],
                "conditional_probabilities": [0.5, 0.5],
            }
        ),
        encode_batch_assignment(BTBatchAssignment(("pair:1:2",), (0.5,), (0.5,)))[:-1] + ',"x":1}',
    ],
)
def test_batch_codec_rejects_malformed_payloads(label):
    with pytest.raises(ValueError):
        decode_batch_assignment(label)


def test_ridge_bt_fit_matches_sdr_r_reference():
    wins = np.array(
        [
            [0, 8, 7, 6, 5, 4],
            [2, 0, 7, 6, 5, 4],
            [3, 3, 0, 6, 5, 4],
            [4, 4, 4, 0, 5, 4],
            [5, 5, 5, 5, 0, 4],
            [6, 6, 6, 6, 6, 0],
        ],
        dtype=float,
    )
    expected = [
        0.318694827427946,
        -0.0637544480317966,
        -0.254940379396149,
        -0.25494037939615,
        -0.0637544480317965,
        0.318694827427946,
    ]
    theta, _ = fit_bt_laplace(wins, ridge_lambda=1)
    assert theta == pytest.approx(expected, abs=1e-12)


# ── BTSetDisagreementModel ──


def test_production_shape_is_fifteen_distinct_pairs_from_630():
    model = _bt(36, batch_size=15, initial_uniform_tasks=300)
    batch = decode_batch_assignment(model.assign(EMPTY, key="p1").to_label())
    assert len(model.pairs) == len(model.assignment_labels()) == 630
    assert len(set(batch.pair_ids)) == 15
    assert set(batch.pair_ids) <= set(model.pair_ids)


def test_batch_logs_exact_without_replacement_propensities():
    model = _bt(6, initial_uniform_tasks=300)
    batch = decode_batch_assignment(model.assign(EMPTY, key="p1").to_label())
    assert model.last_assignment_probs is not None
    remaining = 1.0
    for pair_id, nominal, conditional in zip(
        batch.pair_ids, batch.nominal_probabilities, batch.conditional_probabilities, strict=True
    ):
        assert nominal == pytest.approx(model.last_assignment_probs[pair_id])
        assert conditional == pytest.approx(nominal / remaining)
        remaining -= nominal


def test_assignment_is_keyed_by_participant():
    model = _bt(8)
    assert model.assign(EMPTY, key="a") == model.assign(EMPTY, key="a")
    labels = {model.assign(EMPTY, key=str(i)).to_label() for i in range(10)}
    assert len(labels) > 1


def test_complete_response_trains_canonical_pair_wins():
    model = _bt()
    label = model.assign(EMPTY, key="p1").to_label()
    batch = decode_batch_assignment(label)
    model.train([_complete(label, [1, 0, 1])])
    for pair_id, outcome in zip(batch.pair_ids, [1, 0, 1], strict=True):
        left, right = model.pairs[model._pair_index[pair_id]]
        winner, loser = (left, right) if outcome == 1 else (right, left)
        assert model.wins[winner, loser] == 1
    assert model.metadata.n_training_samples == 3


def test_validation_does_not_mutate():
    model = _bt()
    label = model.assign(EMPTY, key="p1").to_label()
    batch = decode_batch_assignment(label)
    other = next(p for p in model.pair_ids if p not in batch.pair_ids)
    before = model.to_dict()
    model.validate_response(label, [1, 0, 1])
    model.validate_observation(label, batch.pair_ids[0], 1)
    assert model.to_dict() == before
    with pytest.raises(ValueError, match="expected 3"):
        model.validate_response(label, [1, 0])
    with pytest.raises(ValueError, match="0 or 1"):
        model.validate_response(label, [1, 0, 2])
    with pytest.raises(ValueError, match="not in the assigned batch"):
        model.validate_observation(label, other, 1)
    with pytest.raises(ValueError, match="0 or 1"):
        model.validate_observation(label, batch.pair_ids[0], 2)
    with pytest.raises(ValueError, match="expected 3"):
        model.validate_observation(_batch(("pair:1:2",), 0.5), "pair:1:2", 1)


def test_partial_observations_train_individual_pairs():
    model = _bt()
    label = model.assign(EMPTY, key="p1").to_label()
    batch = decode_batch_assignment(label)
    assert model.expand_response(label, [1, 0, 1]) == list(
        zip(batch.pair_ids, [1, 0, 1], strict=True)
    )
    model.train(
        [
            Observation(EMPTY, label, 1, observation_id=batch.pair_ids[0]),
            Observation(EMPTY, label, 0, observation_id=batch.pair_ids[2]),
        ]
    )
    assert model.metadata.n_training_samples == 2
    assert model.wins.sum() == 2


def test_initial_tasks_use_uniform_distribution():
    model = _bt(6, initial_uniform_tasks=300)
    probs = model.compute_treatment_probs(EMPTY)
    assert list(probs) == model.assignment_labels()
    assert list(probs.values()) == pytest.approx([1 / 15] * 15)


def test_exploration_floor_gives_every_pair_positive_probability():
    model = _bt(6)
    label = model.assign(EMPTY, key="p1").to_label()
    model.train([_complete(label, [1, 1, 1])])
    probs = model.compute_treatment_probs(EMPTY)
    assert sum(probs.values()) == pytest.approx(1)
    assert min(probs.values()) >= 0.30 / 15 / (1 + 0.30) - 1e-12
    assert model.compute_treatment_probs(EMPTY) == probs


def test_distribution_depends_only_on_the_training_data():
    a, b = _bt(6), _bt(6)
    label = a.assign(EMPTY, key="p1").to_label()
    obs = [_complete(label, [1, 0, 1])]
    b.assign(EMPTY, key="other")  # assignment does not touch learned state
    a.train(obs)
    b.train(obs)
    assert np.array_equal(a.probabilities, b.probabilities)


def test_set_disagreement_uses_ranks_two_to_eight_variance_fallback():
    model = _bt(8, n_mc=20)
    ability = np.linspace(3.5, -3.5, 8)
    for left in range(8):
        for right in range(8):
            if left != right:
                model.wins[left, right] = round(
                    1e8 / (1 + np.exp(-(ability[left] - ability[right])))
                )
    theta, covariance = fit_bt_laplace(model.wins, ridge_lambda=model.params.ridge_lambda)
    assert theta == pytest.approx(
        [
            3.500000006794421,
            2.500000005714574,
            1.500000001626974,
            0.499999999052609,
            -0.499999999052609,
            -1.500000001626974,
            -2.500000005714574,
            -3.500000006794422,
        ],
        abs=1e-10,
    )
    pool = np.argsort(-theta)[1:8]
    candidates = list(combinations((int(i) for i in pool), 2))
    variance = [covariance[a, a] + covariance[b, b] - 2 * covariance[a, b] for a, b in candidates]
    expected = tuple(sorted(candidates[int(np.argmax(variance))]))

    raw = model._set_disagreement_probabilities(np.random.default_rng(0))

    assert np.flatnonzero(raw).tolist() == [model.pairs.index(expected)]  # ty: ignore[invalid-argument-type]


def test_serialization_preserves_state_and_assignments():
    model = _bt(6)
    label = model.assign(EMPTY, key="p1").to_label()
    model.train([_complete(label, [1, 0, 1])])
    restored = deserialize_model(serialize_model(model))
    assert isinstance(restored, BTSetDisagreementModel)
    assert np.array_equal(restored.wins, model.wins)
    assert np.array_equal(restored.probabilities, model.probabilities)
    assert restored.metadata.n_training_samples == 3
    assert restored.assign(EMPTY, key="p2") == model.assign(EMPTY, key="p2")


def test_uniform_fallback_validation():
    model = _bt(4)
    pair_ids = ("pair:1:2", "pair:3:4", "pair:1:3")
    canonical = model.uniform_fallback(_uniform_fallback(pair_ids, 6))
    assert decode_batch_assignment(canonical).pair_ids == pair_ids
    with pytest.raises(ValueError, match="nominal"):
        model.uniform_fallback(_batch(pair_ids, 1 / 5))
    with pytest.raises(ValueError, match="Unknown BT pair"):
        model.uniform_fallback(_uniform_fallback(("pair:1:2", "pair:3:4", "pair:1:9"), 6))


@pytest.mark.parametrize(
    "params", [{"batch_size": 7}, {"n_mc": 0}, {"ridge_lambda": 0}, {"exploration_floor": 0}]
)
def test_invalid_hyperparameters_are_rejected(params):
    with pytest.raises(ValueError):
        _bt(4, **params)


def test_needs_three_items():
    with pytest.raises(ValueError, match="three items"):
        BTSetDisagreementModel(["A", "B"], batch_size=1)


# ── PairwiseRankThenEvaluateModel ──


def _staged(**params: Any) -> PairwiseRankThenEvaluateModel:
    params = {
        "batch_size": 3,
        "n_mc": 20,
        "initial_uniform_tasks": 0,
        "transition_after_observations": 6,
        "selected_count": 2,
        "challenger_count": 2,
        **params,
    }
    return PairwiseRankThenEvaluateModel(_items(4), seed=8217, **params)


_PAIRS = [f"pair:{a + 1}:{b + 1}" for a, b in combinations(range(4), 2)]


def _observations(n: int, responses: list[int] | None = None) -> list[Observation]:
    """Observation *i* is pair ``_PAIRS[i % 6]`` in a batch starting with it."""
    out = []
    for i in range(n):
        batch = tuple(_PAIRS[(i + offset) % 6] for offset in range(3))
        response = 1 if responses is None else responses[i]
        out.append(Observation(EMPTY, _batch(batch), response, observation_id=_PAIRS[i % 6]))
    return out


def test_transition_freezes_ranking_and_balances_each_block():
    model = _staged()
    model.train(_observations(6))
    assert model.phase == "evaluation"
    assert model.frozen_ranking == (0, 1, 2, 3)
    first = decode_batch_assignment(model.assign(EMPTY, key="a", assignment_index=0).to_label())
    second = decode_batch_assignment(model.assign(EMPTY, key="b", assignment_index=1).to_label())
    for batch in (first, second):
        assert "pair:1:2" in batch.pair_ids and len(set(batch.pair_ids)) == 3
        assert batch.nominal_probabilities == (1.0, 0.5, 0.5)
    crossing = (set(first.pair_ids) | set(second.pair_ids)) - {"pair:1:2"}
    assert crossing == {"pair:1:3", "pair:1:4", "pair:2:3", "pair:2:4"}
    with pytest.raises(RuntimeError, match="assignment index"):
        model.assign(EMPTY, key="c")


def test_transition_uses_the_exact_prefix():
    baseline = _staged()
    baseline.train(_observations(6))
    crossed = _staged()
    crossed.train(_observations(8, [1] * 6 + [0, 0]))
    assert crossed.phase == "evaluation"
    assert crossed.metadata.n_training_samples == 6
    assert crossed.frozen_ranking == baseline.frozen_ranking
    assert np.array_equal(crossed.selection.wins, baseline.selection.wins)


def test_selection_stage_before_the_transition():
    model = _staged()
    model.train(_observations(5))
    assert model.phase == "selection"
    assert model.allows_uniform_fallback
    assert model.compute_treatment_probs(EMPTY) == model.selection.compute_treatment_probs(EMPTY)
    label = model.assign(EMPTY, key="a", assignment_index=0).to_label()
    model.validate_response(label, [1, 1, 0])


def test_staged_serialization_preserves_the_schedule():
    model = _staged()
    model.train(_observations(6))
    restored = deserialize_model(serialize_model(model))
    assert isinstance(restored, PairwiseRankThenEvaluateModel)
    assert restored.phase == "evaluation" and not restored.allows_uniform_fallback
    assert restored.frozen_ranking == model.frozen_ranking
    for i in range(8):
        key = f"p{i}"
        assert restored.assign(EMPTY, key=key, assignment_index=i) == model.assign(
            EMPTY, key=key, assignment_index=i
        )


@pytest.mark.parametrize(
    "params", [{"challenger_count": 3}, {"batch_size": 4}, {"selected_count": 3, "batch_size": 6}]
)
def test_staged_design_is_validated(params):
    with pytest.raises(ValueError):
        _staged(**params)


# ── Config ──


def _config(model_type: str = ModelType.BT_SET_DISAGREEMENT, **kwargs: Any) -> ExperimentConfig:
    hyper = kwargs.pop("hyperparameters", {"batch_size": 3, "n_mc": 20})
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="pairs"),
        covariates=kwargs.pop("covariates", {}),
        treatments=DiscreteTreatments(labels=_items(kwargs.pop("n_items", 4))),
        model=ModelConfig(type=model_type, hyperparameters=hyper, seed=8217),
        **kwargs,
    )


def test_config_rejects_a_numeric_outcome_block():
    with pytest.raises(ValueError, match="own response format"):
        _config(outcome=OutcomeConfig(type=OutcomeType.BINARY))


def test_config_reserves_the_fallback_marker_key():
    with pytest.raises(ValueError, match="assignment_method"):
        _config(covariates={"assignment_method": NumericCovariate()})
    ExperimentConfig(
        experiment=ExperimentMetadata(name="other"),
        covariates={"assignment_method": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.THOMPSON_SAMPLING),
    )


def test_config_validates_the_design_at_load():
    with pytest.raises(ValueError, match="batch_size"):
        _config(hyperparameters={"batch_size": 7})


# ── Services ──


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def _services(config: ExperimentConfig, db: SQLiteBackend, storage: MemoryStorage):
    updater = ModelUpdateService(config, db, storage)
    updater.ensure_initial_model()
    svc = AssignmentService(config, db, storage)
    svc.load_model()
    return svc, updater, MonitorService(config, db)


def _pairs(svc: AssignmentService, pid: str) -> tuple[str, ...]:
    return decode_batch_assignment(svc.assign(pid, {}).to_label()).pair_ids


def test_partial_observations_drive_monitoring_and_training(db, storage):
    config = _config(updates=UpdatesConfig(incremental_every=4, retrain_every=100))
    svc, updater, monitor = _services(config, db, storage)
    pairs = _pairs(svc, "p1")

    write = svc.record_observations("p1", [(pairs[0], 1), (pairs[1], 0)])
    assert (write.created, write.updated, write.unchanged) == (2, 0, 0)
    assert monitor.check_thresholds() == MonitorAction.NONE
    svc.record_observations("p1", [(pairs[2], 1)])
    pairs2 = _pairs(svc, "p2")
    svc.record_observations("p2", [(pairs2[0], 1)])
    assert monitor.check_thresholds() == MonitorAction.INCREMENTAL_UPDATE

    version = updater.incremental_update()  # observation-stream models are rebuilt
    record = db.get_version(version)
    assert record.n_responses == 4 and record.kind == "full"
    model = deserialize_model(storage.load_model(version))
    assert isinstance(model, BTSetDisagreementModel)
    assert model.wins.sum() == 4
    assert db.count_observations(untrained=True) == 0
    assert monitor.check_thresholds() == MonitorAction.NONE


def test_revision_does_not_advance_the_threshold_but_is_trained_on(db, storage):
    config = _config(updates=UpdatesConfig(incremental_every=2, retrain_every=100))
    svc, updater, monitor = _services(config, db, storage)
    pairs = _pairs(svc, "p1")
    svc.record_observations("p1", [(pairs[0], 1)])
    write = svc.record_observations("p1", [(pairs[0], 0)])
    assert (write.created, write.updated) == (0, 1)
    assert svc.record_observations("p1", [(pairs[0], 0)]).unchanged == 1
    assert monitor.check_thresholds() == MonitorAction.NONE
    model = deserialize_model(storage.load_model(updater.train()))
    assert isinstance(model, BTSetDisagreementModel)
    left, right = model.pairs[model._pair_index[pairs[0]]]
    assert model.wins[right, left] == 1 and model.wins.sum() == 1


def test_observation_requests_are_validated_in_full(db, storage):
    svc, _, _ = _services(_config(), db, storage)
    pairs = _pairs(svc, "p1")
    other = next(p for p in svc.model.assignment_labels() if p not in pairs)
    with pytest.raises(ValueError, match="not in the assigned batch"):
        svc.record_observations("p1", [(pairs[0], 1), (other, 1)])
    with pytest.raises(ValueError, match="unique"):
        svc.record_observations("p1", [(pairs[0], 1), (pairs[0], 0)])
    with pytest.raises(ValueError, match="At least one"):
        svc.record_observations("p1", [])
    with pytest.raises(KeyError):
        svc.record_observations("ghost", [(pairs[0], 1)])
    assert db.count_observations() == 0


def test_complete_response_reconciles_observations(db, storage):
    svc, updater, _ = _services(_config(), db, storage)
    pairs = _pairs(svc, "p1")
    svc.record_observations("p1", [(pairs[0], 1)])
    assert svc.record_response("p1", [0, 1, 1]) is True
    assert svc.record_response("p1", [0, 1, 1]) is False  # retry
    rows = db.query_observations(["observation_id", "response"])
    assert {r["observation_id"]: r["response"] for r in rows} == dict(
        zip(pairs, [0, 1, 1], strict=True)
    )
    assert svc.record_response("p1", [0, 0, 0]) is False  # a revision, not a new response
    assert db.get_participant("p1", ["response"])["response"] == [0, 0, 0]
    assert db.get_version(updater.train()).n_responses == 3
    with pytest.raises(ValueError):
        svc.record_response("p1", [1, 1])


def test_ordinary_models_reject_observations(db, storage):
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="ab"),
        covariates={"age": NumericCovariate()},
        treatments=DiscreteTreatments(labels=["A", "B"]),
        model=ModelConfig(type=ModelType.FIXED_PROBABILITY),
    )
    svc, _, _ = _services(config, db, storage)
    svc.assign("p1", {"age": 1})
    with pytest.raises(ValueError, match="does not accept independent observations"):
        svc.record_observations("p1", [("x", 1)])
    with pytest.raises(ValueError, match="does not accept fallback"):
        svc.register_uniform_fallback("p2", _uniform_fallback(("pair:1:2",), 1))


def test_final_update_milestone_triggers_once_and_stops_updates(db, storage):
    config = _config(
        updates=UpdatesConfig(incremental_every=4, retrain_every=100, final_update_at=5)
    )
    svc, updater, monitor = _services(config, db, storage)
    pairs = _pairs(svc, "p1")
    svc.record_observations("p1", [(pairs[0], 1), (pairs[1], 1), (pairs[2], 1)])
    assert monitor.check_thresholds() == MonitorAction.NONE
    pairs2 = _pairs(svc, "p2")
    svc.record_observations("p2", [(pairs2[0], 1), (pairs2[1], 1)])
    assert monitor.check_thresholds() == MonitorAction.INCREMENTAL_UPDATE
    updater.incremental_update()
    svc.record_observations("p2", [(pairs2[2], 1)])
    for i in range(3, 10):
        p = _pairs(svc, f"p{i}")
        svc.record_observations(f"p{i}", [(p[0], 1), (p[1], 0), (p[2], 1)])
    assert monitor.check_thresholds() == MonitorAction.NONE


def test_schedule_resumes_from_persisted_assignments(db, storage):
    config = _config(
        ModelType.PAIRWISE_RANK_THEN_EVALUATE,
        hyperparameters={
            "batch_size": 3,
            "n_mc": 20,
            "initial_uniform_tasks": 0,
            "transition_after_observations": 6,
            "selected_count": 2,
            "challenger_count": 2,
        },
        updates=UpdatesConfig(final_update_at=6),
    )
    svc, updater, monitor = _services(config, db, storage)
    for i in range(2):
        _pairs(svc, f"s{i}")
        svc.record_response(f"s{i}", [1, 1, 1])
    assert monitor.check_thresholds() == MonitorAction.INCREMENTAL_UPDATE
    version = updater.incremental_update()
    svc.load_model(version)
    model = svc.model
    assert isinstance(model, PairwiseRankThenEvaluateModel) and model.phase == "evaluation"

    first = [_pairs(svc, f"e{i}") for i in range(2)]
    restarted = AssignmentService(config, db, storage)
    restarted.load_model()
    later = [_pairs(restarted, f"e{i}") for i in range(2, 4)]
    expected = [model._evaluation_pair_ids(i) for i in range(4)]
    assert first + later == expected
    assert _pairs(restarted, "e0") == first[0]  # an existing assignment is returned as is

    svc.record_response("e0", [1, 0, 1])
    assert monitor.check_thresholds() == MonitorAction.NONE  # past final_update_at
    with pytest.raises(ValueError, match="at this stage"):
        restarted.register_uniform_fallback("late", _uniform_fallback(tuple(_PAIRS[:3]), 6))


# ── Uniform fallback registration ──


def test_fallback_registration(db, storage):
    svc, updater, _ = _services(_config(), db, storage)
    treatment = _uniform_fallback(("pair:1:2", "pair:3:4", "pair:1:3"), 6)
    result = svc.register_uniform_fallback("f1", treatment)
    row = db.get_participant("f1", ["raw_data", "treatment", "model_version", "assignment_probs"])
    assert row["raw_data"] == {"assignment_method": UNIFORM_FALLBACK}
    assert row["treatment"] == result.to_label()
    assert row["model_version"] is None
    assert row["assignment_probs"] == dict.fromkeys(_PAIRS, 1 / 6)
    svc.record_observations("f1", [("pair:1:2", 1)])
    assert svc.register_uniform_fallback("f1", treatment) == result  # retry
    other = _uniform_fallback(("pair:2:3", "pair:3:4", "pair:1:3"), 6)
    with pytest.raises(AssignmentConflictError):
        svc.register_uniform_fallback("f1", other)
    assert updater.train()  # a fallback row trains like any other


def test_fallback_replaces_only_a_clean_service_assignment(db, storage):
    svc, _, _ = _services(_config(), db, storage)
    treatment = _uniform_fallback(("pair:1:2", "pair:3:4", "pair:1:3"), 6)
    _pairs(svc, "lost")
    svc.register_uniform_fallback("lost", treatment)
    assert db.get_participant("lost", ["treatment"])["treatment"] == treatment

    pairs = _pairs(svc, "answered")
    svc.record_observations("answered", [(pairs[0], 1)])
    with pytest.raises(AssignmentConflictError):
        svc.register_uniform_fallback("answered", treatment)


def test_fallback_with_covariates_trains(db, storage):
    config = _config(covariates={"age": NumericCovariate()})
    svc, updater, _ = _services(config, db, storage)
    svc.register_uniform_fallback("f1", _uniform_fallback(("pair:1:2", "pair:3:4", "pair:1:3"), 6))
    svc.record_response("f1", [1, 1, 1])
    model = deserialize_model(storage.load_model(updater.train()))
    assert isinstance(model, BTSetDisagreementModel) and model.wins.sum() == 3


def test_experiment_api_takes_observations():
    exp = Experiment(
        name="pairs",
        covariates={},
        treatments=DiscreteTreatments(labels=_items(4)),
        model=BTSetDisagreementParams(batch_size=3, n_mc=20, initial_uniform_tasks=0),
        seed=1,
    )
    pairs = decode_batch_assignment(exp.assign("p1", {}).to_label()).pair_ids
    assert exp.submit_observations("p1", {pairs[0]: 1, pairs[1]: 0}).created == 2
    exp.submit_outcome("p1", [1, 0, 1])
    exp.train()
    model = exp._assignment_svc.model
    assert isinstance(model, BTSetDisagreementModel) and model.wins.sum() == 3
