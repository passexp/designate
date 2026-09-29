"""Tests for the DoltgreSQL-specific parts of DoltBackend.

The shared SQL is covered by ``test_db.py``; here the upsert form Dolt needs
runs against SQLite, and Dolt-only calls are checked against a mock
connection.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from designate.db.base import ModelVersion, VersionKind, to_micros
from designate.db.dolt import DoltBackend
from designate.db.sqlite import SQLiteBackend


class _NoExcludedSQLite(SQLiteBackend):
    use_excluded = False


def test_upsert_without_excluded_behaves_the_same():
    db = _NoExcludedSQLite(":memory:")
    db.upsert_participant("p1", {"raw_data": {"a": 1}, "treatment": "A"})
    db.upsert_participant("p1", {"treatment": "B", "model_version": "v1"})
    assert db.get_participant("p1", ["raw_data", "treatment", "model_version"]) == {
        "raw_data": {"a": 1},
        "treatment": "B",
        "model_version": "v1",
    }


def _mock_dolt(**kwargs) -> tuple[DoltBackend, MagicMock]:
    conn = MagicMock()
    with (
        patch.object(DoltBackend, "_connect", return_value=conn),
        patch.object(DoltBackend, "_check_schema"),
    ):
        return DoltBackend("host=localhost", **kwargs), conn


def _sql_calls(conn: MagicMock) -> list[str]:
    return [str(c.args[0]) for c in conn.execute.call_args_list]


def test_version_is_followed_by_a_dolt_commit():
    db, conn = _mock_dolt()
    conn.execute.return_value.fetchone.return_value = ("abc123",)
    db.insert_version(ModelVersion("v1", datetime.now(UTC), VersionKind.FULL, 3))
    commits = [c for c in conn.execute.call_args_list if "dolt_commit" in str(c.args[0])]
    assert len(commits) == 1
    assert commits[0].args[1] == ("Model version v1 (full)",)


def test_commit_on_version_can_be_disabled():
    db, conn = _mock_dolt(commit_on_version=False)
    db.insert_version(ModelVersion("v1", datetime.now(UTC), VersionKind.FULL, 3))
    assert not any("dolt_commit" in sql for sql in _sql_calls(conn))


def test_upsert_uses_repeated_parameters():
    db, conn = _mock_dolt()
    db.upsert_participant("p1", {"treatment": "A"})
    sql = _sql_calls(conn)[-1]
    assert "EXCLUDED" not in sql
    assert "DO UPDATE SET treatment = %s" in sql


def test_query_as_of_decodes_rows():
    db, conn = _mock_dolt()
    t = datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC)
    conn.execute.return_value.fetchall.return_value = [
        ("p1", json.dumps({"x": 1}), to_micros(t)),
    ]
    rows = db.query_participants_as_of("main~1", ["participant_id", "raw_data", "created_at"])
    assert rows == [{"participant_id": "p1", "raw_data": {"x": 1}, "created_at": t}]


def test_as_of_queries_validate_columns():
    db, _ = _mock_dolt()
    with pytest.raises(ValueError, match="Invalid column"):
        db.query_participants_as_of("main", ["nope"])
    with pytest.raises(ValueError, match="JSON column"):
        db.count_participants_as_of("main", "raw_data")


def test_dolt_diff_validates_table():
    db, _ = _mock_dolt()
    with pytest.raises(ValueError, match="Invalid table name"):
        db.dolt_diff("a", "b", table="users")


def test_dolt_log_shape():
    db, conn = _mock_dolt()
    conn.execute.return_value.fetchall.return_value = [("h1", "me", "msg", "2026-01-01")]
    assert db.dolt_log(limit=1) == [
        {"hash": "h1", "committer": "me", "message": "msg", "date": "2026-01-01"}
    ]
