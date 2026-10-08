"""Contract tests for every database backend.

Runs against SQLite always, and against PostgreSQL when
``DESIGNATE_TEST_POSTGRES_URL`` points at a server (each test gets fresh
tables).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone

import pytest
from designate.db import connect_db
from designate.db.base import (
    DatabaseBackend,
    ModelVersion,
    Predicate,
    ResponseAlreadyRecordedError,
    VersionKind,
    from_micros,
    to_micros,
)
from designate.db.sqlite import SQLiteBackend

PG_URL = os.environ.get("DESIGNATE_TEST_POSTGRES_URL")


def _postgres() -> DatabaseBackend:
    import psycopg

    assert PG_URL is not None
    with psycopg.connect(PG_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS observations, participants, model_versions")
    from designate.db.postgres import PostgresBackend

    return PostgresBackend(PG_URL)


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(not PG_URL, reason="DESIGNATE_TEST_POSTGRES_URL not set"),
        ),
    ]
)
def db(request):
    backend = SQLiteBackend(":memory:") if request.param == "sqlite" else _postgres()
    yield backend
    backend.close()


def _assign(db: DatabaseBackend, pid: str, treatment: str = "A") -> None:
    db.upsert_participant(pid, {"raw_data": {"x": 1}, "treatment": treatment})


def _version(name: str, kind: VersionKind = VersionKind.FULL, n: int = 0, t=None) -> ModelVersion:
    return ModelVersion(name, t or datetime.now(UTC), kind, n)


# ── Participants ──


def test_health_check(db):
    assert db.health_check()


def test_upsert_and_get_roundtrips_json(db):
    db.upsert_participant(
        "p1",
        {"raw_data": {"age": 25, "tags": ["a"]}, "treatment": "A", "assignment_probs": {"A": 0.5}},
    )
    row = db.get_participant("p1", ["participant_id", "raw_data", "treatment", "assignment_probs"])
    assert row == {
        "participant_id": "p1",
        "raw_data": {"age": 25, "tags": ["a"]},
        "treatment": "A",
        "assignment_probs": {"A": 0.5},
    }
    assert db.get_participant("missing", ["treatment"]) is None


def test_upsert_writes_only_given_columns(db):
    db.upsert_participant("p1", {"raw_data": {"a": 1}, "treatment": "A"})
    created = db.get_participant("p1", ["created_at"])["created_at"]
    db.upsert_participant("p1", {"model_version": "v1"})
    row = db.get_participant("p1", ["raw_data", "treatment", "model_version", "created_at"])
    assert row == {
        "raw_data": {"a": 1},
        "treatment": "A",
        "model_version": "v1",
        "created_at": created,
    }


def test_created_at_is_utc_and_ordered(db):
    for i in range(5):
        _assign(db, f"p{i}")
    rows = db.query_participants(["participant_id", "created_at"], order_by="created_at")
    assert [r["participant_id"] for r in rows] == [f"p{i}" for i in range(5)]
    assert all(r["created_at"].tzinfo is UTC for r in rows)


def test_invalid_columns_rejected(db):
    with pytest.raises(ValueError, match="Invalid column"):
        db.get_participant("p1", ["participant_id; DROP TABLE participants"])
    with pytest.raises(ValueError, match="Invalid column"):
        db.upsert_participant("p1", {"nope": 1})


def test_predicates(db):
    _assign(db, "a")
    _assign(db, "b")
    db.upsert_participant("unassigned", {"raw_data": {}})
    db.record_response("a", 1)
    assert db.count_participants() == 3
    assert db.count_participants([Predicate.ASSIGNED]) == 2
    assert db.count_participants([Predicate.RESPONDED]) == 1
    assert db.count_participants([Predicate.RESPONDED, Predicate.UNTRAINED]) == 1
    rows = db.query_participants(["participant_id"], [Predicate.ASSIGNED], order_by="created_at")
    assert [r["participant_id"] for r in rows] == ["a", "b"]


# ── Responses ──


@pytest.mark.parametrize("response", [1, 0.25, True, "B", {"clicks": 3}])
def test_record_response_stores_json(db, response):
    _assign(db, "p1")
    t = db.record_response("p1", response)
    row = db.get_participant("p1", ["response", "response_time"])
    assert row == {"response": response, "response_time": t}
    assert t.tzinfo is UTC


def test_record_response_unknown_or_unassigned(db):
    with pytest.raises(KeyError, match="not been assigned"):
        db.record_response("ghost", 1)
    db.upsert_participant("p1", {"raw_data": {}})
    with pytest.raises(KeyError, match="not been assigned"):
        db.record_response("p1", 1)


def test_record_response_twice_rejected(db):
    """A response cannot be overwritten, so it can never be applied twice."""
    _assign(db, "p1")
    db.record_response("p1", 1)
    with pytest.raises(ResponseAlreadyRecordedError):
        db.record_response("p1", 0)
    assert db.get_participant("p1", ["response"])["response"] == 1


def test_record_response_none_rejected(db):
    _assign(db, "p1")
    with pytest.raises(ValueError, match="must not be None"):
        db.record_response("p1", None)


# ── Model versions ──


def test_versions(db):
    assert db.latest_version() is None
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    db.insert_version(_version("v1", VersionKind.INITIAL, 0, t0))
    db.insert_version(_version("v2", VersionKind.FULL, 3, t0 + timedelta(seconds=1)))
    db.insert_version(_version("v3", VersionKind.INCREMENTAL, 5, t0 + timedelta(seconds=2)))
    assert db.latest_version().version == "v3"
    assert db.latest_version(kinds=[VersionKind.FULL, VersionKind.INITIAL]).version == "v2"
    assert [v.version for v in db.list_versions()] == ["v1", "v2", "v3"]
    assert db.get_version("v2") == ModelVersion(
        "v2", t0 + timedelta(seconds=1), VersionKind.FULL, 3
    )
    with pytest.raises(KeyError):
        db.get_version("nope")


def test_version_stamps_only_untrained_participants(db):
    for pid in ("a", "b", "c"):
        _assign(db, pid)
        db.record_response(pid, 1)
    db.insert_version(_version("v1"), ["a", "b"])
    db.insert_version(_version("v2"), ["b", "c"])
    rows = db.query_participants(["participant_id", "trained_version"], order_by="created_at")
    assert {r["participant_id"]: r["trained_version"] for r in rows} == {
        "a": "v1",
        "b": "v1",
        "c": "v2",
    }
    assert db.count_participants([Predicate.RESPONDED, Predicate.UNTRAINED]) == 0


def test_version_and_stamps_are_atomic(db):
    _assign(db, "a")
    db.record_response("a", 1)
    db.insert_version(_version("v1"))
    with pytest.raises(Exception):  # noqa: B017 - duplicate primary key, any driver error
        db.insert_version(_version("v1"), ["a"])
    assert db.get_participant("a", ["trained_version"])["trained_version"] is None


def test_preprocessor_snapshot(db):
    db.insert_version(ModelVersion("v1", datetime.now(UTC), VersionKind.INITIAL, 0, '{"a": 1}'))
    assert db.get_version("v1").preprocessor == '{"a": 1}'
    db.set_preprocessor("v1", '{"a": 2}')
    assert db.latest_version().preprocessor == '{"a": 2}'


# ── Timestamps ──


@pytest.mark.parametrize(
    "t",
    [
        datetime(2026, 3, 1, 12, 0, 0, 123456, tzinfo=UTC),
        datetime(2026, 3, 1, 14, 0, 0, 1, tzinfo=timezone(timedelta(hours=2))),
        datetime(1999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    ],
)
def test_micros_roundtrip(t):
    back = from_micros(to_micros(t))
    assert back is not None
    assert back == t
    assert back.tzinfo is UTC


def test_naive_datetimes_rejected():
    with pytest.raises(ValueError, match="Naive"):
        to_micros(datetime(2026, 1, 1))


# ── Concurrency ──


def test_memory_database_is_shared_across_threads():
    """Regression: per-thread connections gave each thread its own empty :memory: DB."""
    db = SQLiteBackend(":memory:")
    _assign(db, "main")
    seen: list[int] = []
    t = threading.Thread(target=lambda: seen.append(db.count_participants()))
    t.start()
    t.join()
    assert seen == [1]


def test_concurrent_writes(db):
    def work(i: int) -> None:
        _assign(db, f"p{i}")
        db.record_response(f"p{i}", i)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(40)))
    assert db.count_participants([Predicate.RESPONDED]) == 40


# ── connect_db ──


def test_connect_db_memory():
    assert isinstance(connect_db("sqlite://"), SQLiteBackend)
    assert isinstance(connect_db("sqlite:///:memory:"), SQLiteBackend)


def test_connect_db_relative_and_absolute_paths(tmp_path, monkeypatch):
    """Regression: sqlite:///rel.db used to resolve to /rel.db."""
    monkeypatch.chdir(tmp_path)
    connect_db("sqlite:///relative.db").close()
    assert (tmp_path / "relative.db").exists()
    absolute = tmp_path / "sub" / "abs.db"
    absolute.parent.mkdir()
    connect_db(f"sqlite:///{absolute}").close()
    assert absolute.exists()


def test_old_schema_rejected(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE participants (participant_id TEXT PRIMARY KEY, created_at TEXT)")
    with pytest.raises(RuntimeError, match="older version of designate"):
        SQLiteBackend(str(path))


# ── Observations ──


def test_observation_upsert_is_idempotent_and_revisions_keep_their_time(db):
    _assign(db, "p1")
    assert db.upsert_observations("p1", [("a", 1), ("b", {"x": [1, 2]})]).created == 2
    first = db.query_observations(["observation_id", "recorded_at"])
    write = db.upsert_observations("p1", [("a", 1), ("b", {"x": [1, 2]})])
    assert (write.created, write.updated, write.unchanged) == (0, 0, 2)
    write = db.upsert_observations("p1", [("a", 0), ("c", 1)])
    assert (write.created, write.updated, write.unchanged) == (1, 1, 0)
    rows = db.query_observations(["observation_id", "response", "recorded_at"])
    assert [(r["observation_id"], r["response"]) for r in rows] == [
        ("a", 0),
        ("b", {"x": [1, 2]}),
        ("c", 1),
    ]
    assert [r["recorded_at"] for r in rows[:2]] == [r["recorded_at"] for r in first]
    assert rows[0]["recorded_at"].tzinfo is not None
    assert db.count_observations() == 3
    assert db.has_observations("p1") and not db.has_observations("p2")


def test_observation_query_joins_the_assignment(db):
    db.upsert_participant(
        "p1", {"processed_data": {"x": 0.5}, "treatment": "T", "assignment_probs": {"a": 1.0}}
    )
    db.upsert_observations("p1", [("a", 1)])
    (row,) = db.query_observations(
        ["participant_id", "observation_id", "processed_data", "treatment", "assignment_probs"]
    )
    assert row == {
        "participant_id": "p1",
        "observation_id": "a",
        "processed_data": {"x": 0.5},
        "treatment": "T",
        "assignment_probs": {"a": 1.0},
    }
    with pytest.raises(ValueError, match="Invalid observation column"):
        db.query_observations(["raw_data"])


def test_version_stamps_untrained_observations_once(db):
    _assign(db, "p1")
    db.upsert_observations("p1", [("a", 1), ("b", 0)])
    db.insert_version(_version("v1"), (), [("p1", "a")])
    assert db.count_observations(untrained=True) == 1
    db.insert_version(_version("v2"), (), [("p1", "a"), ("p1", "b")])
    db.upsert_observations("p1", [("a", 0)])  # a revision stays attributed to v1
    rows = db.query_observations(["observation_id", "trained_version"])
    assert {r["observation_id"]: r["trained_version"] for r in rows} == {"a": "v1", "b": "v2"}
    assert db.count_observations(untrained=True) == 0


def test_replace_response_overwrites_and_keeps_the_first_time(db):
    _assign(db, "p1")
    t = db.record_response("p1", [1, 0])
    db.replace_response("p1", [0, 0])
    row = db.get_participant("p1", ["response", "response_time"])
    assert row == {"response": [0, 0], "response_time": t}
    with pytest.raises(KeyError):
        db.replace_response("ghost", [1])


def test_count_assigned_by_version(db):
    db.upsert_participant("a", {"treatment": "A", "model_version": "v1"})
    db.upsert_participant("b", {"treatment": "B", "model_version": "v1"})
    db.upsert_participant("c", {"treatment": "B", "model_version": "v2"})
    db.upsert_participant("d", {"raw_data": {}, "model_version": "v1"})
    assert db.count_assigned("v1") == 2
    assert db.count_assigned("v3") == 0
