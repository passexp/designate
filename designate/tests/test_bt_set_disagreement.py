"""Tests for model-owned BT set-disagreement batch assignment."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from itertools import combinations

import numpy as np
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
    BATCH_SCHEMA,
    BTBatchAssignment,
    BTSetDisagreementModel,
    decode_batch_assignment,
    decode_batch_response,
    encode_batch_assignment,
)
from designate.models.serialization import deserialize_model, serialize_model
from designate.services.assignment import AssignmentService
from designate.services.model_update import ModelUpdateService
from designate.storage.memory import MemoryStorage


def _model(
    *,
    item_count: int = 8,
    batch_size: int = 3,
    n_mc: int = 20,
    initial_uniform_tasks: int = 0,
    seed: int = 17,
) -> BTSetDisagreementModel:
    return BTSetDisagreementModel(
        item_labels=[f"R{index + 1:02d}" for index in range(item_count)],
        batch_size=batch_size,
        n_mc=n_mc,
        initial_uniform_tasks=initial_uniform_tasks,
        seed=seed,
    )


def test_codec_round_trip_preserves_aligned_vectors():
    batch = BTBatchAssignment(
        pair_ids=("pair:1:2", "pair:2:3"),
        nominal_probabilities=(0.4, 0.3),
        conditional_probabilities=(0.4, 0.5),
    )

    encoded = encode_batch_assignment(batch)

    assert json.loads(encoded)["schema"] == BATCH_SCHEMA
    assert decode_batch_assignment(encoded) == batch


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ([1, 0], (1, 0)),
        ("[0,1]", (0, 1)),
        ({"responses": [True, False]}, (1, 0)),
    ],
)
def test_response_codec_accepts_binary_vectors(response, expected):
    assert decode_batch_response(response, expected_count=2) == expected


@pytest.mark.parametrize(
    "response",
    [[1], [1, None], [1, -1], "not-json", {"wrong": [1, 0]}],
)
def test_response_codec_rejects_invalid_or_incomplete_vectors(response):
    with pytest.raises(ValueError):
        decode_batch_response(response, expected_count=2)


def test_production_shape_is_fifteen_distinct_pairs_from_630():
    model = _model(
        item_count=36,
        batch_size=15,
        n_mc=10,
        initial_uniform_tasks=300,
    )

    assignment = model.assign_treatment(np.empty(0))
    batch = decode_batch_assignment(assignment.label)

    assert len(model.pairs) == 630
    assert len(batch.pair_ids) == 15
    assert len(set(batch.pair_ids)) == 15
    assert all(left != right for left, right in model.pairs)
    assert all(pair in model.pair_ids for pair in batch.pair_ids)


def test_batch_logs_exact_without_replacement_propensities():
    model = _model(initial_uniform_tasks=300)

    assignment = model.assign_treatment(np.empty(0))
    batch = decode_batch_assignment(assignment.label)

    assert model.last_assignment_probs is not None
    remaining_mass = 1.0
    for pair_id, nominal, conditional in zip(
        batch.pair_ids,
        batch.nominal_probabilities,
        batch.conditional_probabilities,
        strict=True,
    ):
        assert nominal == pytest.approx(model.last_assignment_probs[pair_id])
        assert conditional == pytest.approx(nominal / remaining_mass)
        remaining_mass -= nominal


def test_response_vector_updates_canonical_pair_wins():
    model = _model()
    assignment = model.assign_treatment(np.empty(0))
    batch = decode_batch_assignment(assignment.label)
    outcomes = [1, 0, 1]

    model.partial_fit(np.empty(0), assignment.label, json.dumps(outcomes))

    for pair_id, outcome in zip(batch.pair_ids, outcomes, strict=True):
        left, right = model.pairs[model._pair_index[pair_id]]
        winner, loser = (left, right) if outcome == 1 else (right, left)
        assert model.wins[winner, loser] == 1
    assert model.metadata.n_training_samples == 3


def test_model_validates_complete_response_without_mutating():
    model = _model()
    assignment = model.assign_treatment(np.empty(0))
    wins_before = model.wins.copy()

    model.validate_response(assignment.label, [1, 0, 1])

    assert np.array_equal(model.wins, wins_before)
    with pytest.raises(ValueError, match="expected 3"):
        model.validate_response(assignment.label, [1, 0])
    with pytest.raises(ValueError, match="only 0 or 1"):
        model.validate_response(assignment.label, [1, 0, 2])


def test_initial_tasks_use_uniform_distribution():
    model = _model(initial_uniform_tasks=300)

    probabilities = model.compute_treatment_probs(np.empty(0))

    assert len(probabilities) == len(model.pairs)
    assert list(probabilities.values()) == pytest.approx([1 / len(model.pairs)] * len(model.pairs))


def test_exploration_floor_gives_every_pair_positive_probability():
    model = _model(initial_uniform_tasks=0)

    probabilities = model.compute_treatment_probs(np.empty(0))
    repeated = model.compute_treatment_probs(np.empty(0))

    assert sum(probabilities.values()) == pytest.approx(1)
    assert all(probability > 0 for probability in probabilities.values())
    assert repeated == probabilities


def test_set_disagreement_uses_ranks_two_to_eight_variance_fallback():
    model = _model(item_count=8, n_mc=20, initial_uniform_tasks=0, seed=8217)
    ability = np.linspace(3.5, -3.5, 8)
    for left in range(8):
        for right in range(8):
            if left != right:
                probability = 1 / (1 + np.exp(-(ability[left] - ability[right])))
                model.wins[left, right] = round(1e8 * probability)

    theta, covariance = model._fit_bt_laplace()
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
    assert np.diag(covariance) == pytest.approx(
        [
            2.66275064970124e-08,
            1.79276672430416e-08,
            1.36649330354265e-08,
            1.18017537272910e-08,
            1.18017537272910e-08,
            1.36649330354265e-08,
            1.79276672430416e-08,
            2.66275064970124e-08,
        ],
        abs=1e-15,
    )
    fallback_pool = np.argsort(-theta)[1:8]
    fallback_pairs = list(combinations((int(item) for item in fallback_pool), 2))
    variance = [
        covariance[left, left] + covariance[right, right] - 2 * covariance[left, right]
        for left, right in fallback_pairs
    ]
    expected = tuple(sorted(fallback_pairs[int(np.argmax(variance))]))

    raw = model._set_disagreement_probabilities()

    assert np.flatnonzero(raw).tolist() == [model.pairs.index(expected)]
    assert raw[model.pairs.index(expected)] == pytest.approx(1)


def test_serialization_preserves_state_and_next_random_batch():
    model = _model()
    first = model.assign_treatment(np.empty(0))
    model.partial_fit(np.empty(0), first.label, [1, 0, 1])

    restored = deserialize_model(serialize_model(model))

    assert isinstance(restored, BTSetDisagreementModel)
    assert np.array_equal(restored.wins, model.wins)
    assert restored.metadata.n_training_samples == 3
    assert restored.assign_treatment(np.empty(0)) == model.assign_treatment(np.empty(0))


def test_existing_participant_flow_stores_and_trains_one_vector_row():
    model = _model()
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="bt-batch"),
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
    db = SQLiteBackend(":memory:")
    storage = MemoryStorage()
    storage.save_model("v20260101T000000", serialize_model(model))
    assignment_service = AssignmentService(config, db, storage)
    assignment_service.load_model()

    assignment = assignment_service.assign("expert-1", {})
    batch = decode_batch_assignment(assignment.label)
    db.upsert_participant(
        "expert-1",
        {
            "response": json.dumps([1, 0, 1]),
            "response_time": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        },
    )

    assert db.count_participants() == 1
    row = db.get_participant("expert-1", ["treatment", "response"])
    assert row is not None
    assert decode_batch_assignment(row["treatment"]) == batch
    assert json.loads(row["response"]) == [1, 0, 1]

    version = ModelUpdateService(config, db, storage).train()
    trained = deserialize_model(storage.load_model(version))

    assert isinstance(trained, BTSetDisagreementModel)
    assert trained.metadata.n_training_samples == 3
