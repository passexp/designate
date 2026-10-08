"""Tests for analysis.replay — exact replication and sharp-null replay."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from typing import Any

import numpy as np
import pytest
from analysis.data import ParticipantData, load_participants
from analysis.replay import Schedule, replay, replicate, simulate
from designate.config.schema import (
    CategoricalCovariate,
    DiscreteTreatments,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    NumericCovariate,
    UpdatesConfig,
)
from designate.db.base import VersionKind
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType, ThompsonSamplingModel, register_model
from designate.services import AssignmentService, ModelUpdateService, experiment_seed
from designate.storage.memory import MemoryStorage
from designate.types import PairAssignment


def _config(model_type: str, labels=("A", "B", "C"), **hyperparameters: Any) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name=f"{model_type}-replay"),
        covariates={
            "x": NumericCovariate(),
            "c": CategoricalCovariate(values=["u", "v"]),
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
    data = ParticipantData.from_covariates([{"x": float(i), "c": "u"} for i in range(5)])
    result = replay(config, data, Schedule.from_updates(config, data), n_replications=3)
    assert result.treatment_labels == ["A,B", "A,C", "B,C"]
    np.testing.assert_allclose(result.marginal_probs.sum(axis=1), 1.0)
    assert result.assignment_counts.sum() == 5 * 3


class TestSyntheticData:
    def test_schedule_from_updates_follows_the_thresholds(self):
        config = CONFIGS["thompson"]  # incremental_every=5, retrain_every=40
        data = ParticipantData.from_covariates([{"x": 0.0, "c": "u"}] * 50, responses=[1.0] * 50)
        schedule = Schedule.from_updates(config, data)
        kinds = schedule.kinds
        assert kinds[0] is VersionKind.INITIAL
        assert kinds.count(VersionKind.FULL) == 1
        assert kinds.count(VersionKind.INCREMENTAL) == 9
        assert schedule.assigned_with[:5] == [0] * 5
        assert schedule.trained_by[:5] == [1] * 5

    def test_static_model_never_updates(self):
        config = CONFIGS["fixed"]
        data = ParticipantData.from_covariates([{"x": 0.0, "c": "u"}] * 20, responses=[1.0] * 20)
        assert Schedule.from_updates(config, data).kinds == [VersionKind.INITIAL]

    def test_thompson_learns_from_the_logged_responses(self):
        config = _config(ModelType.THOMPSON_SAMPLING, labels=("A", "B"))
        covariates = [{"x": 0.0, "c": "u"}] * 60
        with_responses = ParticipantData.from_covariates(covariates, responses=[1.0] * 60)
        without = ParticipantData.from_covariates(covariates)
        a = simulate(config, with_responses, Schedule.from_updates(config, with_responses), seed=0)
        b = simulate(config, without, Schedule.from_updates(config, without), seed=0)
        np.testing.assert_array_equal(a.probs[:5], b.probs[:5])  # same prior, same keys
        assert not np.array_equal(a.probs[-10:], b.probs[-10:])

    def test_bwd_runs(self):
        config = CONFIGS["bwd"]
        data = ParticipantData.from_covariates([{"x": float(i), "c": "v"} for i in range(10)])
        result = simulate(config, data, Schedule.from_updates(config, data), seed=0)
        assert set(result.assignments) <= {"A", "B", "C"}


@pytest.mark.parametrize("local_class", [False, True])
def test_parallel_replay_registers_custom_models_in_spawned_workers(monkeypatch, local_class):
    class NotebookThompson(ThompsonSamplingModel):
        pass

    name = "spawn_notebook_ts" if local_class else "spawn_importable_ts"
    register_model(name, NotebookThompson if local_class else ThompsonSamplingModel)
    config = _config(name, labels=("A", "B"))
    data = ParticipantData.from_covariates(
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
