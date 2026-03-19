"""Concurrency and race-condition tests for AssignmentService.

Verifies that the internal ``threading.Lock`` correctly prevents:
- duplicate assignments from concurrent ``assign()`` calls
- torn reads from concurrent ``predict()`` + ``load_model()``
- corrupted normalizer snapshots from concurrent ``save_normalizer()`` + ``assign()``
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest
from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    Normalization,
    NormalizationConfig,
    TreatmentConfig,
)
from designate.db.sqlite import SQLiteBackend
from designate.models import ModelType
from designate.models.fixed import FixedProbabilityModel
from designate.models.serialization import serialize_model
from designate.services.assignment import AssignmentService
from designate.storage.memory import MemoryStorage
from designate.types import AssignmentResult, DiscreteAssignment


@pytest.fixture()
def config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="concurrency-test"),
        covariates={
            "age": CovariateConfig(type=CovariateType.NUMERIC),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


@pytest.fixture()
def normalized_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="concurrency-norm-test"),
        covariates={
            "age": CovariateConfig(
                type=CovariateType.NUMERIC,
                normalization=NormalizationConfig(method=Normalization.STANDARD),
            ),
        },
        treatments=TreatmentConfig(labels=["A", "B"]),
        model=ModelConfig(
            type=ModelType.FIXED_PROBABILITY, hyperparameters={"treatments": ["A", "B"]}
        ),
    )


@pytest.fixture()
def db(tmp_path: Path) -> Generator[SQLiteBackend]:
    # Use a file-based SQLite DB so all threads share the same database.
    # (In-memory DBs with threading.local create separate DBs per thread.)
    # Note: Postgres concurrency tests should additionally verify that
    # close() cleans up all per-thread connections (see PostgresBackend.close).
    backend = SQLiteBackend(str(tmp_path / "test.db"))
    yield backend
    backend.close()


@pytest.fixture()
def storage() -> MemoryStorage:
    return MemoryStorage()


def _seed_model(storage: MemoryStorage, version: str = "v20260101T000000") -> str:
    model = FixedProbabilityModel(treatments=["A", "B"])
    storage.save_model(version, serialize_model(model))
    return version


class TestConcurrentAssignment:
    """Verify that concurrent assign() calls don't produce duplicates or errors."""

    def test_concurrent_assigns_no_duplicates(self, config, db, storage):
        """50 concurrent assigns for distinct participants: all succeed, no data loss."""
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        n = 50
        errors: list[Exception] = []

        def assign_one(pid: str) -> AssignmentResult:
            return svc.assign(pid, {"age": 25})

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(assign_one, f"p{i}"): i for i in range(n)}
            for fut in as_completed(futures):
                try:
                    result = fut.result()
                    assert isinstance(result, DiscreteAssignment)
                except Exception as exc:
                    errors.append(exc)

        assert not errors, f"Concurrent assigns raised errors: {errors}"
        assert db.count_participants() == n

    def test_duplicate_participant_returns_existing(self, config, db, storage):
        """Concurrent assigns for the *same* participant_id don't double-assign."""
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        results: list[AssignmentResult] = []
        barrier = threading.Barrier(4)

        def assign_same() -> AssignmentResult:
            barrier.wait()  # Force threads to race on the same participant
            return svc.assign("same-participant", {"age": 30})

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(assign_same) for _ in range(4)]
            for fut in as_completed(futures):
                results.append(fut.result())

        # All results should be the same treatment (first one wins, rest return existing)
        labels = {r.label for r in results}
        assert len(labels) == 1, f"Got multiple treatments for same participant: {labels}"
        assert db.count_participants() == 1


class TestConcurrentModelSwap:
    """Verify that load_model() during concurrent assigns doesn't crash."""

    def test_load_model_during_assigns(self, config, db, storage):
        """Interleave load_model with concurrent assigns — no exceptions."""
        v1 = _seed_model(storage, "v20260101T000000")
        v2 = "v20260201T000000"
        model2 = FixedProbabilityModel(treatments=["A", "B"])
        storage.save_model(v2, serialize_model(model2))

        svc = AssignmentService(config, db, storage)
        svc.load_model(v1)

        errors: list[Exception] = []
        stop = threading.Event()
        assign_counts: list[int] = []

        def assign_loop() -> None:
            i = 0
            while not stop.is_set():
                try:
                    svc.assign(f"swap-{threading.current_thread().name}-{i}", {"age": 25})
                    i += 1
                except Exception as exc:
                    errors.append(exc)
                    break
            assign_counts.append(i)

        def swap_models() -> None:
            for _ in range(5):
                try:
                    svc.load_model(v2)
                    svc.load_model(v1)
                except Exception as exc:
                    errors.append(exc)
                    break

        threads = [threading.Thread(target=assign_loop) for _ in range(4)]
        for t in threads:
            t.start()

        swap_models()
        stop.set()

        for t in threads:
            t.join(timeout=5)

        assert not errors, f"Concurrent model swap raised errors: {errors}"
        total_assigns = sum(assign_counts)
        assert total_assigns >= 4, (
            f"Expected at least 4 successful assigns (one per thread), got {total_assigns}"
        )


class TestConcurrentPredict:
    """Verify that predict() under concurrent assign/load_model doesn't crash."""

    def test_predict_during_assigns(self, config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(config, db, storage)
        svc.load_model()

        errors: list[Exception] = []

        def predict_loop(n: int) -> None:
            for _ in range(n):
                try:
                    probs = svc.predict({"age": 0.5})
                    assert isinstance(probs, dict)
                    assert len(probs) == 2
                except Exception as exc:
                    errors.append(exc)

        def assign_loop(n: int) -> None:
            for i in range(n):
                try:
                    svc.assign(f"predict-test-{threading.current_thread().name}-{i}", {"age": 25})
                except Exception as exc:
                    errors.append(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(predict_loop, 20),
                pool.submit(predict_loop, 20),
                pool.submit(assign_loop, 20),
                pool.submit(assign_loop, 20),
            ]
            for fut in as_completed(futures):
                fut.result()

        assert not errors, f"Concurrent predict/assign raised errors: {errors}"


class TestConcurrentSaveNormalizer:
    """Verify save_normalizer() during concurrent assigns doesn't corrupt state."""

    def test_save_normalizer_during_assigns(self, normalized_config, db, storage):
        _seed_model(storage)
        svc = AssignmentService(normalized_config, db, storage)
        svc.load_model()

        errors: list[Exception] = []

        def assign_loop(n: int) -> None:
            for i in range(n):
                try:
                    svc.assign(f"norm-{threading.current_thread().name}-{i}", {"age": 25 + i})
                except Exception as exc:
                    errors.append(exc)

        def save_loop(n: int) -> None:
            for _ in range(n):
                try:
                    svc.save_normalizer()
                except Exception as exc:
                    errors.append(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(assign_loop, 20),
                pool.submit(assign_loop, 20),
                pool.submit(save_loop, 10),
                pool.submit(save_loop, 10),
            ]
            for fut in as_completed(futures):
                fut.result()

        assert not errors, f"Concurrent save_normalizer/assign raised errors: {errors}"
