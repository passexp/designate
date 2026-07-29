"""Tests for staged pairwise selection and balanced held-out evaluation."""

from __future__ import annotations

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
    BTBatchAssignment,
    decode_batch_assignment,
    encode_batch_assignment,
    fit_bt_laplace,
)
from designate.models.pairwise_rank_then_evaluate import PairwiseRankThenEvaluateModel
from designate.models.serialization import deserialize_model, serialize_model
from designate.services.assignment import AssignmentService
from designate.storage.memory import MemoryStorage


def _model() -> PairwiseRankThenEvaluateModel:
    return PairwiseRankThenEvaluateModel(
        item_labels=["R01", "R02", "R03", "R04"],
        batch_size=3,
        n_mc=20,
        initial_uniform_tasks=0,
        transition_after_observations=6,
        selected_count=2,
        challenger_count=2,
        seed=8217,
    )


def _freeze(model: PairwiseRankThenEvaluateModel) -> None:
    pair_ids = [f"pair:{left + 1}:{right + 1}" for left, right in combinations(range(4), 2)]
    treatments: list[str] = []
    for index, _pair_id in enumerate(pair_ids):
        batch_ids = tuple(pair_ids[(index + offset) % len(pair_ids)] for offset in range(3))
        treatments.append(
            encode_batch_assignment(
                BTBatchAssignment(
                    pair_ids=batch_ids,
                    nominal_probabilities=(1 / 6,) * 3,
                    conditional_probabilities=(1 / 6,) * 3,
                )
            )
        )
    model.train_observations(
        covariates=np.empty((6, 0)),
        treatments=treatments,
        observation_ids=pair_ids,
        responses=[1] * 6,
    )


def _crossing_pairs(batch_pair_ids: tuple[str, ...]) -> set[str]:
    return set(batch_pair_ids) - {"pair:1:2"}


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
    expected = np.array(
        [
            0.318694827427946,
            -0.0637544480317966,
            -0.254940379396149,
            -0.25494037939615,
            -0.0637544480317965,
            0.318694827427946,
        ]
    )

    theta, _ = fit_bt_laplace(wins, ridge_lambda=1)

    assert theta == pytest.approx(expected, abs=1e-12)


def test_transition_freezes_ridge_ranking_and_balances_each_assignment_block():
    model = _model()
    _freeze(model)

    assert model.phase == "evaluation"
    assert model.frozen_ranking == (0, 1, 2, 3)

    first = decode_batch_assignment(model.assign_treatment_at(np.empty(0), 0).label)
    second = decode_batch_assignment(model.assign_treatment_at(np.empty(0), 1).label)

    assert len(first.pair_ids) == len(set(first.pair_ids)) == 3
    assert len(second.pair_ids) == len(set(second.pair_ids)) == 3
    assert "pair:1:2" in first.pair_ids
    assert "pair:1:2" in second.pair_ids
    assert _crossing_pairs(first.pair_ids) | _crossing_pairs(second.pair_ids) == {
        "pair:1:3",
        "pair:1:4",
        "pair:2:3",
        "pair:2:4",
    }


def test_transition_uses_exact_prefix_when_ingestion_crosses_milestone():
    baseline = _model()
    _freeze(baseline)

    pair_ids = [f"pair:{left + 1}:{right + 1}" for left, right in combinations(range(4), 2)]
    observation_ids = pair_ids + pair_ids[:2]
    treatments = []
    for index in range(8):
        batch_ids = tuple(pair_ids[(index + offset) % len(pair_ids)] for offset in range(3))
        treatments.append(
            encode_batch_assignment(
                BTBatchAssignment(
                    pair_ids=batch_ids,
                    nominal_probabilities=(1 / 6,) * 3,
                    conditional_probabilities=(1 / 6,) * 3,
                )
            )
        )
    crossed = _model()
    crossed.train_observations(
        covariates=np.empty((8, 0)),
        treatments=treatments,
        observation_ids=observation_ids,
        responses=[1] * 6 + [0, 0],
    )

    assert crossed.phase == "evaluation"
    assert crossed.metadata.n_training_samples == 6
    assert crossed.frozen_ranking == baseline.frozen_ranking
    assert np.array_equal(crossed._selection_model.wins, baseline._selection_model.wins)


def test_serialization_preserves_frozen_ranking_and_schedule():
    model = _model()
    _freeze(model)

    restored = deserialize_model(serialize_model(model))

    assert isinstance(restored, PairwiseRankThenEvaluateModel)
    assert restored.phase == "evaluation"
    assert restored.frozen_ranking == model.frozen_ranking
    for assignment_index in range(8):
        expected = model.assign_treatment_at(np.empty(0), assignment_index)
        actual = restored.assign_treatment_at(np.empty(0), assignment_index)
        assert actual == expected


def test_assignment_service_resumes_schedule_from_persisted_assignments():
    model = _model()
    _freeze(model)
    storage = MemoryStorage()
    version = "v20260728T000000"
    storage.save_model(version, serialize_model(model))
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="rank-then-evaluate"),
        covariates={},
        treatments=TreatmentConfig(labels=model.pair_ids),
        model=ModelConfig(
            type=ModelType.PAIRWISE_RANK_THEN_EVALUATE,
            hyperparameters=model.config,
        ),
    )
    db = SQLiteBackend(":memory:")
    try:
        service = AssignmentService(config, db, storage)
        service.load_model()
        first = decode_batch_assignment(service.assign("p1", {}).label)
        assert decode_batch_assignment(service.assign("p1", {}).label) == first
        second = decode_batch_assignment(service.assign("p2", {}).label)

        restarted = AssignmentService(config, db, storage)
        restarted.load_model()
        third = decode_batch_assignment(restarted.assign("p3", {}).label)
        fourth = decode_batch_assignment(restarted.assign("p4", {}).label)

        expected = [
            decode_batch_assignment(model.assign_treatment_at(np.empty(0), index).label)
            for index in range(4)
        ]
        assert [first, second, third, fourth] == expected
    finally:
        db.close()
