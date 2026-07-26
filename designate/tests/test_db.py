"""Tests for database backends (SQLiteBackend) and connect_db factory."""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import pytest
from designate.db import connect_db
from designate.db.base import ObservationPredicate, Predicate
from designate.db.sqlite import SQLiteBackend


@pytest.fixture()
def db():
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


# ── Health check ──


def test_health_check(db: SQLiteBackend):
    assert db.health_check()


# ── Upsert / Get ──


def test_upsert_and_get(db: SQLiteBackend):
    db.upsert_participant("p1", {"raw_data": {"age": 25}, "treatment": "A"})
    result = db.get_participant("p1", ["participant_id", "raw_data", "treatment"])
    assert result is not None
    assert result["participant_id"] == "p1"
    assert result["raw_data"] == {"age": 25}
    assert result["treatment"] == "A"


def test_get_missing_participant(db: SQLiteBackend):
    assert db.get_participant("nonexistent", ["participant_id"]) is None


def test_upsert_updates_existing(db: SQLiteBackend):
    db.upsert_participant("p1", {"treatment": "A"})
    db.upsert_participant("p1", {"treatment": "B"})
    result = db.get_participant("p1", ["treatment"])
    assert result is not None
    assert result["treatment"] == "B"


def test_upsert_preserves_other_fields(db: SQLiteBackend):
    db.upsert_participant("p1", {"raw_data": {"age": 25}, "treatment": "A"})
    db.upsert_participant("p1", {"response": "good"})
    result = db.get_participant("p1", ["raw_data", "treatment", "response"])
    assert result is not None
    assert result["raw_data"] == {"age": 25}
    assert result["treatment"] == "A"
    assert result["response"] == "good"


# ── Query ──


def test_query_all(db: SQLiteBackend):
    db.upsert_participant("p1", {"treatment": "A"})
    db.upsert_participant("p2", {"treatment": "B"})
    rows = db.query_participants(["participant_id", "treatment"])
    assert len(rows) == 2


def test_query_with_response_filter(db: SQLiteBackend):
    db.upsert_participant("p1", {"treatment": "A", "response": "yes"})
    db.upsert_participant("p2", {"treatment": "B"})
    rows = db.query_participants(["participant_id"], where={Predicate.RESPONSE_IS_NOT_NULL: True})
    assert len(rows) == 1
    assert rows[0]["participant_id"] == "p1"


def test_query_with_time_filter(db: SQLiteBackend):
    t1 = datetime(2025, 1, 1, tzinfo=UTC)
    t2 = datetime(2025, 6, 1, tzinfo=UTC)
    t3 = datetime(2025, 12, 1, tzinfo=UTC)

    db.upsert_participant("p1", {"response": "a", "response_time": t1.isoformat()})
    db.upsert_participant("p2", {"response": "b", "response_time": t3.isoformat()})

    rows = db.query_participants(
        ["participant_id"],
        where={Predicate.RESPONSE_TIME_BEFORE: t2, Predicate.RESPONSE_IS_NOT_NULL: True},
    )
    assert len(rows) == 1
    assert rows[0]["participant_id"] == "p1"


def test_query_with_limit(db: SQLiteBackend):
    for i in range(5):
        db.upsert_participant(f"p{i}", {"treatment": "A"})
    rows = db.query_participants(["participant_id"], limit=3)
    assert len(rows) == 3


def test_query_with_order_by(db: SQLiteBackend):
    db.upsert_participant("p1", {"response": "a", "response_time": "2025-06-01T00:00:00Z"})
    db.upsert_participant("p2", {"response": "b", "response_time": "2025-01-01T00:00:00Z"})
    rows = db.query_participants(
        ["participant_id"],
        where={Predicate.RESPONSE_IS_NOT_NULL: True},
        order_by="response_time",
    )
    assert rows[0]["participant_id"] == "p2"
    assert rows[1]["participant_id"] == "p1"


# ── Count ──


def test_count_all(db: SQLiteBackend):
    db.upsert_participant("p1", {"treatment": "A"})
    db.upsert_participant("p2", {"treatment": "B"})
    assert db.count_participants() == 2


def test_count_with_filter(db: SQLiteBackend):
    db.upsert_participant("p1", {"response": "yes"})
    db.upsert_participant("p2", {})
    assert db.count_participants(where={Predicate.RESPONSE_IS_NOT_NULL: True}) == 1


# ── Independent observations ──


def test_observation_upsert_get_and_revision(db: SQLiteBackend):
    db.upsert_participant(
        "p1",
        {"processed_data": {"age": 25.0}, "treatment": "assigned-batch"},
    )
    first_time = datetime(2026, 1, 1, tzinfo=UTC)
    revised_time = datetime(2026, 1, 2, tzinfo=UTC)

    db.upsert_observation("p1", "task-1", {"winner": 1}, first_time)
    first = db.get_observation(
        "p1",
        "task-1",
        ["participant_id", "observation_id", "response", "recorded_at", "treatment"],
    )
    assert first == {
        "participant_id": "p1",
        "observation_id": "task-1",
        "response": {"winner": 1},
        "recorded_at": first_time,
        "treatment": "assigned-batch",
    }

    db.upsert_observation("p1", "task-1", {"winner": 0}, revised_time)
    revised = db.get_observation("p1", "task-1", ["response", "recorded_at"])
    assert revised == {"response": {"winner": 0}, "recorded_at": revised_time}
    assert db.count_observations() == 1


def test_observation_query_joins_participant_and_filters_time(db: SQLiteBackend):
    db.upsert_participant(
        "p1",
        {"processed_data": {"age": 25.0}, "treatment": "batch"},
    )
    old_time = datetime(2026, 1, 1, tzinfo=UTC)
    new_time = datetime(2026, 1, 3, tzinfo=UTC)
    boundary = datetime(2026, 1, 2, tzinfo=UTC)
    db.upsert_observation("p1", "old", 1, old_time)
    db.upsert_observation("p1", "new", 0, new_time)

    rows = db.query_observations(
        ["observation_id", "response", "processed_data", "treatment"],
        where={ObservationPredicate.RECORDED_AFTER: boundary},
        order_by="recorded_at",
    )

    assert rows == [
        {
            "observation_id": "new",
            "response": 0,
            "processed_data": {"age": 25.0},
            "treatment": "batch",
        }
    ]
    assert (
        db.count_observations(where={ObservationPredicate.RECORDED_BEFORE: boundary}) == 1
    )


# ── Checkpoints ──


def test_checkpoint_empty(db: SQLiteBackend):
    assert db.get_latest_checkpoint() is None


def test_insert_and_get_checkpoint(db: SQLiteBackend):
    t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)
    db.insert_checkpoint(t)
    result = db.get_latest_checkpoint()
    assert result is not None
    assert result.year == 2025


def test_latest_checkpoint_is_most_recent(db: SQLiteBackend):
    t1 = datetime(2025, 1, 1, tzinfo=UTC)
    t2 = datetime(2025, 6, 1, tzinfo=UTC)
    db.insert_checkpoint(t1)
    db.insert_checkpoint(t2)
    result = db.get_latest_checkpoint()
    assert result is not None
    assert result.month == 6


# ── Unknown predicate ──


def test_unknown_predicate_raises(db: SQLiteBackend):
    with pytest.raises(ValueError, match="Unknown predicate"):
        db.count_participants(where={"bogus_filter": True})  # type: ignore[dict-item]


# ── Thread-safety ──


def test_concurrent_upserts():
    """Multiple threads can upsert concurrently without errors."""
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        backend = SQLiteBackend(f.name)
        n_workers, n_per_worker = 4, 25

        def _worker(offset: int) -> None:
            for i in range(n_per_worker):
                pid = f"p{offset}_{i}"
                backend.upsert_participant(pid, {"treatment": "A"})
                backend.get_participant(pid, ["treatment"])

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_worker, w) for w in range(n_workers)]
            for fut in as_completed(futures):
                fut.result()  # raises if worker raised

        assert backend.count_participants() == n_workers * n_per_worker
        backend.close()


# ── connect_db factory ──


def test_connect_db_sqlite_memory():
    """sqlite:// with no path creates an in-memory database."""
    backend = connect_db("sqlite://")
    assert isinstance(backend, SQLiteBackend)
    assert backend.health_check()
    backend.close()


def test_connect_db_sqlite_file():
    """sqlite:///path creates a file-backed database."""
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        backend = connect_db(f"sqlite:///{f.name}")
        assert isinstance(backend, SQLiteBackend)
        assert backend.health_check()
        backend.close()
