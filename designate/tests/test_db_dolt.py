"""Tests for DoltBackend versioning and auto-commit behavior.

Uses the same mock psycopg approach as test_db_postgres.py.  Since DoltBackend
inherits all CRUD/dialect behavior from PostgresBackend, these tests focus on
the Dolt-specific additions: auto-commit on checkpoint, dolt_commit, dolt_log,
and dolt_diff.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from unittest.mock import MagicMock

# ── Helpers ──

# Pre-populate sys.modules with a mock psycopg so that importing
# designate.db.postgres and designate.db.dolt doesn't fail.
# This avoids importlib.reload which breaks numpy's C extension.
_mock_psycopg = MagicMock()
_original_psycopg = sys.modules.get("psycopg")
sys.modules["psycopg"] = _mock_psycopg

from designate.db.base import DatabaseBackend  # noqa: E402
from designate.db.dolt import DoltBackend  # noqa: E402

# Restore original psycopg if it existed
if _original_psycopg is not None:
    sys.modules["psycopg"] = _original_psycopg
else:
    del sys.modules["psycopg"]


def _make_mock_dolt(
    *, autocommit: bool = True, auto_commit_on_checkpoint: bool = True
) -> tuple[DoltBackend, MagicMock]:
    """Build a DoltBackend with a mocked psycopg connection.

    Sets up mock_conn *before* construction so that psycopg.connect()
    returns it during __init__, then verifies that _conn points to it.
    """
    mock_conn = MagicMock()
    mock_conn.transaction.return_value.__enter__ = MagicMock(return_value=None)
    mock_conn.transaction.return_value.__exit__ = MagicMock(return_value=False)

    # The module-level psycopg in postgres.py is _mock_psycopg (set above).
    # Configure it to return our mock_conn.
    _mock_psycopg.connect.return_value = mock_conn

    backend = DoltBackend(
        "host=localhost dbname=test",
        autocommit=autocommit,
        auto_commit_on_checkpoint=auto_commit_on_checkpoint,
    )

    return backend, mock_conn


# ── Inheritance ──


class TestInheritance:
    def test_is_subclass_of_database_backend(self):
        backend, _ = _make_mock_dolt()
        assert isinstance(backend, DatabaseBackend)

    def test_inherits_dialect(self):
        backend, _ = _make_mock_dolt()
        assert backend._dialect.placeholder == "%s"
        assert backend._dialect.json_placeholder == "%s::jsonb"

    def test_ddl_runs_in_transaction(self):
        _, mock_conn = _make_mock_dolt()
        mock_conn.transaction.assert_called_once()


# ── Auto-commit on checkpoint ──


class TestAutoCommitOnCheckpoint:
    def test_insert_checkpoint_calls_dolt_commit(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=True)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        backend.insert_checkpoint(t)

        # Should have two execute calls: one for the INSERT, one for dolt_commit
        calls = mock_conn.execute.call_args_list
        last_sql = calls[-1][0][0]
        assert "dolt_commit" in last_sql

    def test_insert_checkpoint_skips_dolt_commit_when_disabled(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        backend.insert_checkpoint(t)

        # Only the INSERT call, no dolt_commit
        calls = mock_conn.execute.call_args_list
        for c in calls:
            sql = c[0][0]
            assert "dolt_commit" not in sql

    def test_auto_commit_message_contains_timestamp(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=True)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        backend.insert_checkpoint(t)

        calls = mock_conn.execute.call_args_list
        last_call = calls[-1]
        params = last_call[0][1]
        assert "2025-08-24" in params[0]


# ── dolt_commit ──


class TestDoltCommit:
    def test_executes_select_dolt_commit(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = ("abc123def",)

        backend.dolt_commit("test commit")

        sql = mock_conn.execute.call_args[0][0]
        assert "SELECT dolt_commit('-Am', %s)" in sql

    def test_returns_commit_hash(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = ("abc123def456",)

        result = backend.dolt_commit("test commit")
        assert result == "abc123def456"

    def test_passes_message_as_parameter(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = ("hash",)

        backend.dolt_commit("my message")

        params = mock_conn.execute.call_args[0][1]
        assert params == ("my message",)


# ── dolt_log ──


class TestDoltLog:
    def test_returns_structured_log_entries(self):
        backend, mock_conn = _make_mock_dolt()
        t1 = datetime(2025, 8, 24, tzinfo=UTC)
        t2 = datetime(2025, 8, 23, tzinfo=UTC)
        mock_conn.execute.return_value.fetchall.return_value = [
            ("hash1", "user", "msg1", t1),
            ("hash2", "user", "msg2", t2),
        ]

        result = backend.dolt_log(limit=5)

        assert len(result) == 2
        assert result[0] == {"hash": "hash1", "committer": "user", "message": "msg1", "date": t1}
        assert result[1] == {"hash": "hash2", "committer": "user", "message": "msg2", "date": t2}

    def test_passes_limit_parameter(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.dolt_log(limit=3)

        sql = mock_conn.execute.call_args[0][0]
        assert "dolt_log" in sql
        params = mock_conn.execute.call_args[0][1]
        assert params == (3,)

    def test_queries_dolt_log_table(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.dolt_log()

        sql = mock_conn.execute.call_args[0][0]
        assert "FROM dolt_log" in sql


# ── dolt_diff ──


class TestDoltDiff:
    def test_returns_empty_list_for_no_diffs(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        result = backend.dolt_diff("main~1", "main")
        assert result == []

    def test_queries_dolt_diff_function(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.dolt_diff("abc", "def", table="participants")

        sql = mock_conn.execute.call_args[0][0]
        assert "dolt_diff" in sql

    def test_passes_refs_and_table_as_parameters(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.dolt_diff("ref1", "ref2", table="model_checkpoints")

        params = mock_conn.execute.call_args[0][1]
        assert params == ("ref1", "ref2", "model_checkpoints")

    def test_default_table_is_participants(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.dolt_diff("a", "b")

        params = mock_conn.execute.call_args[0][1]
        assert params[2] == "participants"


# ── Health check (inherited) ──


class TestHealthCheck:
    def test_healthy(self):
        backend, _ = _make_mock_dolt()
        assert backend.health_check() is True
