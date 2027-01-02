"""Tests for analysis.replay — exact replication and sharp-null replay."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from typing import Any

import numpy as np
import pytest
from analysis.data import ParticipantData, load_participants
from analysis.replay import Schedule, replay, replicate, simulate
from designate.config.schema import (
    CategoricalFeature,
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericFeature,
    UpdatesConfig,
)
from designate.db.base import VersionKind
from designate.db.sqlite import SQLiteBackend
from designate.models import (
    ModelType,
    PairwiseRankThenEvaluateModel,
    ThompsonSamplingModel,
    deserialize_model,
    register_model,
)
from designate.models.bt_set_disagreement import (
    BTBatchAssignment,
    decode_batch_assignment,
    encode_batch_assignment,
)
from designate.services import (
    AssignmentService,
    ModelUpdateService,
    MonitorAction,
    MonitorService,
    experiment_seed,
)
from designate.storage.memory import MemoryStorage
from designate.types import PairAssignment


def _config(model_type: str, labels=("A", "B", "C"), **hyperparameters: Any) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name=f"{model_type}-replay"),
        raw_features={
            "x": NumericFeature(),
            "c": CategoricalFeature(values=["u", "v"]),
        },
        treatments=DiscreteTreatments(labels=list(labels)),
        model=ModelConfig(type=model_type, hyperparameters=hyperparameters),
        updates=UpdatesConfig(incremental_every=5, retrain_every=40),
    )


CONFIGS = {
    "fixed": _config(ModelType.FIXED_PROBABILITY),
    "thompson": _config(ModelType.THOMPSON_SAMPLING),
    "dts": _config(ModelType.DOUBLE_THOMPSON_SAMPLING, n_mc=100),
    "bwd": _config(ModelType.BWD),
    "tsallis": _config(ModelType.TSALLIS_INF),
    "linear_ts": _config(ModelType.LINEAR_THOMPSON_SAMPLING, n_mc=100),
}


def _response(result: Any, rng: np.random.Generator) -> Any:
    if isinstance(result, PairAssignment):
        return result.first if rng.random() < 0.7 else result.second
    return float(rng.random() < (0.7 if result.to_label() == "A" else 0.4))


def _run_production(config: ExperimentConfig, n: int = 60):
    """Serve *n* participants with incremental updates, a full retrain and a restart."""
    db, storage = SQLiteBackend(":memory:"), MemoryStorage()
    rng = np.random.default_rng(0)
    updater = ModelUpdateService(config, db, storage)
    updater.ensure_initial_model()
    svc = AssignmentService(config, db, storage)
    svc.load_model()
    for i in range(n):
        pid = f"p{i}"
        result = svc.assign(pid, {"x": float(rng.normal()), "c": "uv"[i % 2]})
        if i % 4 != 3:  # some participants never respond
            svc.record_response(pid, _response(result, rng))
        if i % 10 == 9:
            if i == 29:
                updater.train(svc.preprocessor_state())
            else:
                updater.incremental_update(svc.preprocessor_state())
            svc.load_model()
        if i == 44:  # restart: a fresh service reloads the latest version
            svc.save_preprocessor()
            svc = AssignmentService(config, db, storage)
            svc.load_model()
    return db, storage


@pytest.mark.parametrize("name", list(CONFIGS))
def test_replicate_reproduces_production(name):
    config = CONFIGS[name]
    db, storage = _run_production(config)
    data = load_participants(db)
    schedule = Schedule.from_db(db, data)
    seed = experiment_seed(db, storage)
    assert seed is not None
    report = replicate(config, data, schedule, seed=seed)
    assert report.ok, (report.treatment_mismatches, report.probability_mismatches)
    if name != "fixed":  # static models never get new versions
        assert len(schedule.kinds) > 2


@pytest.mark.parametrize("n_arms", [10, 11])
def test_bwd_replicates_after_retrains_and_restart_with_many_arms(n_arms):
    config = _config(ModelType.BWD, labels=tuple(str(i) for i in range(n_arms)))
    db, storage = _run_production(config, n=100)
    data = load_participants(db)
    seed = experiment_seed(db, storage)
    assert seed is not None
    report = replicate(config, data, Schedule.from_db(db, data), seed=seed)
    assert report.ok, (report.treatment_mismatches, report.probability_mismatches)


def test_replicate_reports_mismatches():
    config = CONFIGS["thompson"]
    db, storage = _run_production(config)
    data = load_participants(db)
    data.treatments[3] = "C" if data.treatments[3] != "C" else "A"
    seed = experiment_seed(db, storage)
    assert seed is not None
    report = replicate(config, data, Schedule.from_db(db, data), seed=seed)
    assert not report.ok
    assert report.treatment_mismatches == [3]


def test_replay_other_seeds_differ_from_production():
    config = CONFIGS["thompson"]
    db, storage = _run_production(config)
    data = load_participants(db)
    schedule = Schedule.from_db(db, data)
    result = replay(config, data, schedule, n_replications=5, seed=1)
    assert result.assignment_counts.sum() == 5 * len(data)
    np.testing.assert_allclose(result.marginal_probs.sum(axis=1), 1.0)


def test_replay_fixed_marginals_are_the_design():
    config = CONFIGS["fixed"]
    db, _ = _run_production(config)
    data = load_participants(db)
    result = replay(config, data, Schedule.from_db(db, data), n_replications=20)
    np.testing.assert_allclose(result.marginal_probs, 1 / 3)


def test_replay_statistic_per_replication():
    config = CONFIGS["thompson"]
    db, _ = _run_production(config)
    data = load_participants(db)

    def share_a(result, data):
        return float(np.mean([a == "A" for a in result.assignments]))

    result = replay(config, data, Schedule.from_db(db, data), n_replications=4, statistic=share_a)
    assert result.statistics.shape == (4,)
    assert np.all((result.statistics >= 0) & (result.statistics <= 1))


def test_sharp_null_replay_rejects_pairwise_responses():
    config = CONFIGS["dts"]
    db, _ = _run_production(config)
    data = load_participants(db)
    with pytest.raises(ValueError, match="Sharp-null replay is not defined"):
        replay(config, data, Schedule.from_db(db, data), n_replications=3, seed=123)


def test_replay_pairwise_model_uses_pair_labels():
    """DTS without responses: nothing to learn, so the null replay is defined."""
    config = CONFIGS["dts"]
    data = ParticipantData.from_raw_features([{"x": float(i), "c": "u"} for i in range(5)])
    result = replay(config, data, Schedule.from_updates(config, data), n_replications=3)
    assert result.treatment_labels == ["A,B", "A,C", "B,C"]
    np.testing.assert_allclose(result.marginal_probs.sum(axis=1), 1.0)
    assert result.assignment_counts.sum() == 5 * 3


def _run_barrier_production(config: ExperimentConfig, n: int = 60):
    """Serve *n* participants as the runner does in ``response_barrier`` mode."""
    db, storage = SQLiteBackend(":memory:"), MemoryStorage()
    rng = np.random.default_rng(1)
    updater = ModelUpdateService(config, db, storage)
    updater.ensure_initial_model()
    monitor = MonitorService(config, db)
    svc = AssignmentService(config, db, storage)
    svc.load_model()
    for i in range(n):
        pid = f"p{i}"
        result = svc.assign(pid, {"x": float(rng.normal()), "c": "uv"[i % 2]})
        if i % 4 == 3:  # some participants never respond
            continue
        svc.record_response(pid, _response(result, rng))
        action = monitor.check_thresholds()
        if action is not MonitorAction.NONE:
            update = (
                updater.train
                if action is MonitorAction.FULL_RETRAIN
                else updater.incremental_update
            )
            update(svc.preprocessor_state())
            svc.load_model()
    return db, storage


BARRIER_UPDATES = {
    "thresholds": UpdatesConfig(incremental_every=4, retrain_every=13),
    "final_update": UpdatesConfig(incremental_every=4, retrain_every=13, final_update_at=30),
    "final_off_cadence": UpdatesConfig(incremental_every=7, retrain_every=100, final_update_at=10),
}


@pytest.mark.parametrize("updates", list(BARRIER_UPDATES))
@pytest.mark.parametrize("name", ["fixed", "thompson", "dts", "bwd", "tsallis", "linear_ts"])
def test_schedule_from_updates_is_the_barrier_schedule(name, updates):
    config = CONFIGS[name].model_copy(update={"updates": BARRIER_UPDATES[updates]})
    db, storage = _run_barrier_production(config)
    data = load_participants(db)
    logged = Schedule.from_db(db, data)
    assert Schedule.from_updates(config, data) == logged
    seed = experiment_seed(db, storage)
    assert seed is not None
    report = replicate(config, data, Schedule.from_updates(config, data), seed=seed)
    assert report.ok, (report.treatment_mismatches, report.probability_mismatches)


class TestSyntheticData:
    def test_schedule_from_updates_follows_the_thresholds(self):
        config = CONFIGS["thompson"]  # incremental_every=5, retrain_every=40
        data = ParticipantData.from_raw_features([{"x": 0.0, "c": "u"}] * 50, responses=[1.0] * 50)
        schedule = Schedule.from_updates(config, data)
        kinds = schedule.kinds
        assert kinds[0] is VersionKind.INITIAL
        assert kinds.count(VersionKind.FULL) == 1
        assert kinds.count(VersionKind.INCREMENTAL) == 9
        assert schedule.assigned_with[:5] == [0] * 5
        assert schedule.trained_by[:5] == [1] * 5

    def test_schedule_from_updates_stops_after_final_update(self):
        config = CONFIGS["thompson"].model_copy(
            update={
                "updates": UpdatesConfig(incremental_every=5, retrain_every=40, final_update_at=12)
            }
        )
        data = ParticipantData.from_raw_features([{"x": 0.0, "c": "u"}] * 50, responses=[1.0] * 50)
        schedule = Schedule.from_updates(config, data)
        # incremental at 5 and 10, the final update at 12, then none
        assert schedule.kinds == [VersionKind.INITIAL] + [VersionKind.INCREMENTAL] * 3
        assert schedule.trained_by[10:12] == [3, 3]
        assert schedule.trained_by[12:] == [None] * 38

    def test_static_model_never_updates(self):
        config = CONFIGS["fixed"]
        data = ParticipantData.from_raw_features([{"x": 0.0, "c": "u"}] * 20, responses=[1.0] * 20)
        assert Schedule.from_updates(config, data).kinds == [VersionKind.INITIAL]

    def test_thompson_learns_from_the_logged_responses(self):
        config = _config(ModelType.THOMPSON_SAMPLING, labels=("A", "B"))
        raw_features = [{"x": 0.0, "c": "u"}] * 60
        with_responses = ParticipantData.from_raw_features(raw_features, responses=[1.0] * 60)
        without = ParticipantData.from_raw_features(raw_features)
        a = simulate(config, with_responses, Schedule.from_updates(config, with_responses), seed=0)
        b = simulate(config, without, Schedule.from_updates(config, without), seed=0)
        np.testing.assert_array_equal(a.probs[:5], b.probs[:5])  # same prior, same keys
        assert not np.array_equal(a.probs[-10:], b.probs[-10:])

    def test_bwd_runs(self):
        config = CONFIGS["bwd"]
        data = ParticipantData.from_raw_features([{"x": float(i), "c": "v"} for i in range(10)])
        result = simulate(config, data, Schedule.from_updates(config, data), seed=0)
        assert set(result.assignments) <= {"A", "B", "C"}


@pytest.mark.parametrize("local_class", [False, True])
def test_parallel_replay_registers_custom_models_in_spawned_workers(monkeypatch, local_class):
    class NotebookThompson(ThompsonSamplingModel):
        pass

    name = "spawn_notebook_ts" if local_class else "spawn_importable_ts"
    register_model(name, NotebookThompson if local_class else ThompsonSamplingModel)
    config = _config(name, labels=("A", "B"))
    data = ParticipantData.from_raw_features(
        [{"x": float(i), "c": "u"} for i in range(12)], responses=[1.0, 0.0] * 6
    )
    schedule = Schedule.from_updates(config, data)
    sequential = replay(config, data, schedule, n_replications=4, seed=42)
    monkeypatch.setattr(
        "analysis.replay.ProcessPoolExecutor",
        partial(ProcessPoolExecutor, mp_context=get_context("spawn")),
    )
    parallel = replay(config, data, schedule, n_replications=4, seed=42, n_jobs=2)
    assert parallel.treatment_labels == sequential.treatment_labels
    np.testing.assert_array_equal(parallel.assignment_counts, sequential.assignment_counts)
    np.testing.assert_array_equal(parallel.marginal_probs, sequential.marginal_probs)


# ── Observation-stream (pair-batch) models ──


def _pair_config(model_type: str, raw_features: dict | None = None, **hyperparameters: Any):
    return ExperimentConfig(
        experiment=ExperimentMetadata(name=f"{model_type}-replay"),
        raw_features=raw_features or {},
        treatments=DiscreteTreatments(labels=["R1", "R2", "R3", "R4", "R5"]),
        model=ModelConfig(
            type=model_type,
            hyperparameters={"batch_size": 3, "n_mc": 20, "initial_uniform_tasks": 4}
            | hyperparameters,
            seed=11,
        ),
        updates=UpdatesConfig(
            incremental_every=5,
            retrain_every=40,
            final_update_at=hyperparameters.get("transition_after_observations"),
        ),
    )


PAIR_CONFIGS = {
    "bt": _pair_config(ModelType.BT_SET_DISAGREEMENT),
    "bt_raw_features": _pair_config(ModelType.BT_SET_DISAGREEMENT, {"x": NumericFeature()}),
    "staged": _pair_config(
        ModelType.PAIRWISE_RANK_THEN_EVALUATE,
        transition_after_observations=20,
        selected_count=2,
        challenger_count=2,
    ),
}


def _uniform_fallback(n_pairs: int = 10) -> str:
    pair_ids = ("pair:1:2", "pair:3:4", "pair:2:5")
    return encode_batch_assignment(
        BTBatchAssignment(
            pair_ids,
            (1 / n_pairs,) * 3,
            tuple(1 / (n_pairs - slot) for slot in range(3)),
        )
    )


def _run_pair_production(config: ExperimentConfig, n: int = 30):
    """Serve *n* participants who answer some of their pairs, with threshold updates.

    Includes a participant who never answers, a client-drawn uniform
    fallback (while the model accepts one) and a restart.
    """
    db, storage = SQLiteBackend(":memory:"), MemoryStorage()
    rng = np.random.default_rng(3)
    updater = ModelUpdateService(config, db, storage)
    updater.ensure_initial_model()
    monitor = MonitorService(config, db)
    svc = AssignmentService(config, db, storage)
    svc.load_model()
    for i in range(n):
        pid = f"p{i}"
        if i == 3:
            pairs = decode_batch_assignment(_uniform_fallback()).pair_ids
            svc.register_uniform_fallback(pid, _uniform_fallback())
        else:
            raw_features = {"x": float(rng.normal())} if config.raw_features else {}
            pairs = decode_batch_assignment(svc.assign(pid, raw_features).to_label()).pair_ids
        answered = 0 if i == 5 else int(rng.integers(1, 4))  # some leave partway
        if answered:
            outcomes = [(pair, int(rng.random() < 0.6)) for pair in pairs[:answered]]
            svc.record_observations(pid, outcomes)
        if monitor.check_thresholds() is not MonitorAction.NONE:
            updater.incremental_update(svc.preprocessor_state())
            svc.load_model()
        if i == 17:  # restart: a fresh service reloads the latest version
            svc.save_preprocessor()
            svc = AssignmentService(config, db, storage)
            svc.load_model()
    return db, storage


@pytest.mark.parametrize("name", list(PAIR_CONFIGS))
def test_replicate_reproduces_observation_stream_production(name):
    config = PAIR_CONFIGS[name]
    db, storage = _run_pair_production(config)
    data = load_participants(db)
    assert data.responses == [None] * len(data)
    assert len(data.observations) == db.count_observations() > 20
    frame = data.observations_to_dataframe()
    assert len(frame) == len(data.observations)
    assert set(frame.response) <= {0, 1} and frame.recorded_at.is_monotonic_increasing
    schedule = Schedule.from_db(db, data)
    assert schedule.assigned_with[3] is None  # the fallback participant
    assert len(schedule.kinds) > 3
    seed = experiment_seed(db, storage)
    assert seed is not None
    report = replicate(config, data, schedule, seed=seed)
    assert report.ok, (report.treatment_mismatches, report.probability_mismatches)
    assert report.result.assignments[3] == _uniform_fallback()
    np.testing.assert_allclose(report.result.probs[3], 1 / 10)


def test_staged_replication_covers_the_evaluation_schedule():
    """The frozen schedule depends on each participant's index within its version."""
    config = PAIR_CONFIGS["staged"]
    db, storage = _run_pair_production(config)
    latest = db.latest_version()
    assert latest is not None
    model = deserialize_model(storage.load_model(latest.version))
    assert isinstance(model, PairwiseRankThenEvaluateModel) and model.phase == "evaluation"
    data = load_participants(db)
    evaluated = [i for i, v in enumerate(data.model_version) if v == latest.version]
    assert len(evaluated) > 2
    seed = experiment_seed(db, storage)
    assert seed is not None
    result = simulate(config, data, Schedule.from_db(db, data), seed=seed)
    for position, i in enumerate(evaluated):
        batch = decode_batch_assignment(result.assignments[i])
        assert batch.pair_ids == model._evaluation_pair_ids(position)


def test_replication_uses_the_observations_each_version_trained_on():
    config = PAIR_CONFIGS["bt"]
    db, storage = _run_pair_production(config)
    data = load_participants(db)
    seed = experiment_seed(db, storage)
    assert seed is not None
    # An outcome the first update learned from, flipped: later versions differ.
    first = next(j for j, o in enumerate(data.observations) if o.trained_version is not None)
    record = data.observations[first]
    data.observations[first] = replace(record, response=1 - record.response)
    report = replicate(config, data, Schedule.from_db(db, data), seed=seed)
    assert report.probability_mismatches


def test_sharp_null_replay_rejects_keyed_observations():
    config = PAIR_CONFIGS["bt"]
    db, _ = _run_pair_production(config)
    data = load_participants(db)
    with pytest.raises(ValueError, match="not defined for independently keyed"):
        replay(config, data, Schedule.from_db(db, data), n_replications=3, seed=123)


def test_observation_stream_schedules_come_from_the_database():
    config = PAIR_CONFIGS["bt"]
    synthetic = ParticipantData.from_raw_features([{}] * 4)
    with pytest.raises(ValueError, match=r"use Schedule\.from_db"):
        Schedule.from_updates(config, synthetic)
    db, storage = _run_pair_production(config)
    data = load_participants(db)
    schedule = Schedule.from_db(db, data)
    data.observations.pop()
    with pytest.raises(ValueError, match="schedule does not match"):
        simulate(config, data, schedule, seed=0)
    data.model_version[0] = None  # not a fallback registration
    with pytest.raises(ValueError, match="without a known model version"):
        Schedule.from_db(db, data)
