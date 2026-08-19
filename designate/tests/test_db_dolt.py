"""Tests for DoltBackend versioning and auto-commit behavior.

Uses the same mock psycopg approach as test_db_postgres.py.  Since DoltBackend
inherits all CRUD/dialect behavior from PostgresBackend, these tests focus on
the Dolt-specific additions: auto-commit on checkpoint, dolt_commit, dolt_log,
and dolt_diff.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

# ── Helpers ──

# Mock setup is intentionally duplicated in analysis/tests/test_snapshots.py.
# Pre-populate sys.modules with a mock psycopg so that importing
# designate.db.postgres and designate.db.dolt doesn't fail.
# This avoids importlib.reload which breaks numpy's C extension.
_mock_psycopg = MagicMock()


# Real exception subclasses for `except` blocks (MagicMock can't be caught).
class _InternalError(Exception):
    pass


class _UniqueViolation(Exception):
    pass


_mock_psycopg.errors.InternalError_ = _InternalError
_mock_psycopg.errors.UniqueViolation = _UniqueViolation

_original_psycopg = sys.modules.get("psycopg")
sys.modules["psycopg"] = _mock_psycopg

from designate.db import dolt as _dolt_mod  # noqa: E402
from designate.db.base import DatabaseBackend, Predicate  # noqa: E402
from designate.db.dolt import DoltBackend  # noqa: E402

# Restore original psycopg if it existed
if _original_psycopg is not None:
    sys.modules["psycopg"] = _original_psycopg
else:
    del sys.modules["psycopg"]


@pytest.fixture(autouse=True)
def _mock_dolt_module_globals():
    """Bind ``dolt.py``'s psycopg globals to the mock for every test here.

    ``dolt.py`` resolves ``psycopg.errors.*`` and ``sql.*`` from its own module
    globals, bound to whichever psycopg was in ``sys.modules`` when it was first
    imported.  That is the mock above only when this module happens to be
    imported first; in a full-suite run another module imports it against the
    real psycopg, and then the exception classes these tests raise are not the
    ones ``dolt.py`` catches and ``sql.SQL`` builds real ``Composed`` objects
    instead of mocks.  Patching explicitly makes the tests order-independent.
    """
    with (
        patch.object(_dolt_mod, "psycopg", _mock_psycopg),
        patch.object(_dolt_mod, "sql", _mock_psycopg.sql),
    ):
        yield


def _make_mock_dolt(
    *, autocommit: bool = True, auto_commit_on_checkpoint: bool = True
) -> tuple[DoltBackend, MagicMock]:
    """Build a DoltBackend with a mocked psycopg connection.

    ``DoltBackend`` opens its connection through ``PostgresBackend``, which
    calls ``psycopg.connect`` resolved from the ``designate.db.postgres``
    module globals.  Patch that attribute directly rather than assuming it is
    still the ``_mock_psycopg`` installed at import time above: other test
    modules (``test_db_postgres``) reload ``designate.db.postgres`` and rebind
    its ``psycopg`` global, so which object is in place depends on collection
    order.  Patching the live module keeps these tests order-independent.
    """
    mock_conn = MagicMock()
    mock_conn.transaction.return_value.__enter__ = MagicMock(return_value=None)
    mock_conn.transaction.return_value.__exit__ = MagicMock(return_value=False)
    mock_conn.closed = False

    import designate.db.postgres as pg_mod

    with patch.object(pg_mod, "psycopg") as mock_psycopg:
        mock_psycopg.connect.return_value = mock_conn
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

    def test_raises_runtime_error_when_fetchone_returns_none(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = None

        with pytest.raises(RuntimeError, match="dolt_commit returned no result"):
            backend.dolt_commit("test commit")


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
        mock_conn.execute.return_value.description = None
        mock_conn.execute.return_value.fetchall.return_value = []

        result = backend.dolt_diff("main~1", "main")
        assert result == []

    def test_rejects_invalid_table_name(self):
        backend, _ = _make_mock_dolt()

        with pytest.raises(ValueError, match="Invalid table name"):
            backend.dolt_diff("a", "b", table="users; DROP TABLE participants")

    def test_accepts_model_checkpoints_table(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.description = None
        mock_conn.execute.return_value.fetchall.return_value = []

        result = backend.dolt_diff("a", "b", table="model_checkpoints")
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


# ── get_latest_checkpoint fallback ──


class TestGetLatestCheckpoint:
    def test_returns_none_when_no_rows(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = None

        assert backend.get_latest_checkpoint() is None

    def test_returns_microsecond_precision_when_populated(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = ("2025-08-24T04:47:52.123456+00:00",)

        result = backend.get_latest_checkpoint()

        assert result == datetime(2025, 8, 24, 4, 47, 52, 123456, tzinfo=UTC)

    def test_falls_back_to_parent_when_version_time_us_is_null(self):
        """When version_time_us is NULL (pre-migration), delegates to parent
        which returns the truncated-to-seconds TIMESTAMPTZ."""
        backend, mock_conn = _make_mock_dolt()
        parent_time = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        # First call (from DoltBackend): version_time_us is NULL
        # Second call (from parent): version_time TIMESTAMPTZ
        mock_conn.execute.return_value.fetchone.side_effect = [
            (None,),
            (parent_time,),
        ]

        result = backend.get_latest_checkpoint()

        assert result == parent_time


# ── _build_where hybrid precision ──


class TestBuildWhere:
    def test_response_time_after_generates_hybrid_clause(self):
        backend, _ = _make_mock_dolt()
        t = datetime(2025, 8, 24, 4, 47, 52, 123456, tzinfo=UTC)

        clauses, params = backend._build_where({Predicate.RESPONSE_TIME_AFTER: t})

        assert len(clauses) == 1
        assert "response_time > %s" in clauses[0]
        assert "response_time_us" in clauses[0]
        assert len(params) == 3
        assert params[0] == t
        assert params[1] == t
        assert params[2] == t.isoformat()

    def test_response_time_before_generates_hybrid_clause(self):
        backend, _ = _make_mock_dolt()
        t = datetime(2025, 8, 24, 4, 47, 52, 123456, tzinfo=UTC)

        clauses, params = backend._build_where({Predicate.RESPONSE_TIME_BEFORE: t})

        assert len(clauses) == 1
        assert "response_time < %s" in clauses[0]
        assert "response_time_us" in clauses[0]
        assert len(params) == 3
        assert params[0] == t
        assert params[1] == t
        assert params[2] == t.isoformat()

    def test_after_is_inclusive_of_null(self):
        """AFTER includes IS NULL OR — rows without response_time_us are included."""
        backend, _ = _make_mock_dolt()
        t = datetime(2025, 8, 24, tzinfo=UTC)

        clauses, _ = backend._build_where({Predicate.RESPONSE_TIME_AFTER: t})

        assert "IS NULL OR" in clauses[0]

    def test_before_is_exclusive_of_null(self):
        """BEFORE includes IS NOT NULL AND — rows without response_time_us are excluded."""
        backend, _ = _make_mock_dolt()
        t = datetime(2025, 8, 24, tzinfo=UTC)

        clauses, _ = backend._build_where({Predicate.RESPONSE_TIME_BEFORE: t})

        assert "IS NOT NULL AND" in clauses[0]

    def test_non_time_predicate_delegates_to_parent(self):
        backend, _ = _make_mock_dolt()

        clauses, params = backend._build_where({Predicate.RESPONSE_IS_NOT_NULL: True})

        assert len(clauses) == 1
        assert "response IS NOT NULL" in clauses[0]
        assert params == []

    def test_mixed_predicates_produce_both_clause_types(self):
        backend, _ = _make_mock_dolt()
        t = datetime(2025, 8, 24, tzinfo=UTC)

        clauses, params = backend._build_where(
            {
                Predicate.RESPONSE_TIME_AFTER: t,
                Predicate.RESPONSE_IS_NOT_NULL: True,
            }
        )

        assert len(clauses) == 2
        # One hybrid clause, one standard
        hybrid = [c for c in clauses if "response_time_us" in c]
        standard = [c for c in clauses if "response IS NOT NULL" in c]
        assert len(hybrid) == 1
        assert len(standard) == 1


# ── query_participants_as_of ──


class TestQueryParticipantsAsOf:
    def test_generates_as_of_sql(self):
        backend, mock_conn = _make_mock_dolt()
        _mock_psycopg.sql.reset_mock()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.query_participants_as_of("main~3", ["participant_id", "treatment"])

        # Verify the SQL template contains SELECT ... AS OF %s
        sql_templates = [c[0][0] for c in _mock_psycopg.sql.SQL.call_args_list]
        assert any("AS OF %s" in t for t in sql_templates)
        assert any("SELECT" in t for t in sql_templates)
        params = mock_conn.execute.call_args[0][1]
        assert params == ("main~3",)

    def test_validates_field_columns(self):
        backend, _ = _make_mock_dolt()

        with pytest.raises(ValueError, match="Invalid column"):
            backend.query_participants_as_of("main", ["participant_id", "bad_col"])

    def test_appends_order_by(self):
        backend, mock_conn = _make_mock_dolt()
        _mock_psycopg.sql.reset_mock()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.query_participants_as_of("main", ["participant_id"], order_by="created_at")

        # Verify ORDER BY template and identifier
        sql_templates = [c[0][0] for c in _mock_psycopg.sql.SQL.call_args_list]
        assert any("ORDER BY" in t for t in sql_templates)
        ident_calls = [c[0][0] for c in _mock_psycopg.sql.Identifier.call_args_list]
        assert "created_at" in ident_calls
        params = mock_conn.execute.call_args[0][1]
        assert params == ("main",)

    def test_validates_order_by_column(self):
        backend, _ = _make_mock_dolt()

        with pytest.raises(ValueError, match="Invalid column"):
            backend.query_participants_as_of("main", ["participant_id"], order_by="bad_col")

    def test_no_order_by_when_not_specified(self):
        backend, mock_conn = _make_mock_dolt()
        _mock_psycopg.sql.reset_mock()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.query_participants_as_of("main", ["participant_id"])

        # Verify no ORDER BY template was used
        sql_templates = [c[0][0] for c in _mock_psycopg.sql.SQL.call_args_list]
        assert not any("ORDER BY" in t for t in sql_templates)
        params = mock_conn.execute.call_args[0][1]
        assert params == ("main",)


# ── count_participants_as_of ──


class TestCountParticipantsAsOf:
    def test_generates_group_by_sql(self):
        backend, mock_conn = _make_mock_dolt()
        _mock_psycopg.sql.reset_mock()
        mock_conn.execute.return_value.fetchall.return_value = [("A", 5), ("B", 3)]

        result = backend.count_participants_as_of("abc123", "treatment")

        # Verify the SQL template contains GROUP BY, AS OF, and COUNT(*)
        sql_templates = [c[0][0] for c in _mock_psycopg.sql.SQL.call_args_list]
        assert any("GROUP BY" in t for t in sql_templates)
        assert any("AS OF %s" in t for t in sql_templates)
        assert any("COUNT(*)" in t for t in sql_templates)
        ident_calls = [c[0][0] for c in _mock_psycopg.sql.Identifier.call_args_list]
        assert "treatment" in ident_calls
        params = mock_conn.execute.call_args[0][1]
        assert params == ("abc123",)
        assert result == [("A", 5), ("B", 3)]

    def test_validates_group_by_column(self):
        backend, _ = _make_mock_dolt()

        with pytest.raises(ValueError, match="Invalid column"):
            backend.count_participants_as_of("main", "bad_col")


# ── insert_checkpoint error handling ──


class TestInsertCheckpointErrors:
    def test_suppresses_internal_error_with_1062(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        # First execute call (INSERT) raises InternalError_ with 1062
        mock_conn.execute.side_effect = [
            _InternalError("duplicate key: error code 1062"),
            MagicMock(),  # UPDATE version_time_us
        ]

        # Should not raise
        backend.insert_checkpoint(t)

    def test_reraises_internal_error_without_1062(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = _InternalError("some other error")

        with pytest.raises(_InternalError, match="some other error"):
            backend.insert_checkpoint(t)

    def test_suppresses_unique_violation(self):
        backend, mock_conn = _make_mock_dolt(auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = [
            _UniqueViolation("duplicate key"),
            MagicMock(),  # UPDATE version_time_us
        ]

        # Should not raise
        backend.insert_checkpoint(t)

    def test_rollback_called_on_unique_violation_without_autocommit(self):
        backend, mock_conn = _make_mock_dolt(autocommit=False, auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = [
            _UniqueViolation("duplicate key"),
            MagicMock(),  # UPDATE version_time_us
        ]

        backend.insert_checkpoint(t)

        mock_conn.rollback.assert_called_once()

    def test_rollback_called_on_internal_error_1062_without_autocommit(self):
        backend, mock_conn = _make_mock_dolt(autocommit=False, auto_commit_on_checkpoint=False)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = [
            _InternalError("duplicate key: error code 1062"),
            MagicMock(),  # UPDATE version_time_us
        ]

        backend.insert_checkpoint(t)

        mock_conn.rollback.assert_called_once()

    def test_dolt_commit_fires_after_internal_error_1062_with_auto_commit(self):
        backend, mock_conn = _make_mock_dolt(autocommit=True, auto_commit_on_checkpoint=True)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = [
            _InternalError("duplicate key: error code 1062"),
            MagicMock(),  # UPDATE version_time_us
            MagicMock(fetchone=MagicMock(return_value=("hash",))),  # dolt_commit
        ]

        backend.insert_checkpoint(t)

        calls = mock_conn.execute.call_args_list
        last_sql = calls[-1][0][0]
        assert "dolt_commit" in last_sql

    def test_dolt_commit_fires_after_unique_violation_with_auto_commit(self):
        backend, mock_conn = _make_mock_dolt(autocommit=True, auto_commit_on_checkpoint=True)
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        mock_conn.execute.side_effect = [
            _UniqueViolation("duplicate key"),
            MagicMock(),  # UPDATE version_time_us
            MagicMock(fetchone=MagicMock(return_value=("hash",))),  # dolt_commit
        ]

        backend.insert_checkpoint(t)

        calls = mock_conn.execute.call_args_list
        last_sql = calls[-1][0][0]
        assert "dolt_commit" in last_sql


# ── Upsert (dialect-driven, no EXCLUDED) ──


class TestUpsert:
    def test_upsert_does_not_use_excluded(self):
        backend, mock_conn = _make_mock_dolt()

        backend.upsert_participant("p1", {"treatment": "A"})

        sql = mock_conn.execute.call_args[0][0]
        assert "EXCLUDED" not in sql
        assert "ON CONFLICT" in sql

    def test_upsert_adds_response_time_us_when_response_time_present(self):
        backend, mock_conn = _make_mock_dolt()
        t = datetime(2025, 8, 24, 4, 47, 52, 123456, tzinfo=UTC)

        backend.upsert_participant("p1", {"response_time": t, "response": "good"})

        sql = mock_conn.execute.call_args[0][0]
        assert "response_time_us" in sql

    def test_upsert_skips_response_time_us_when_no_response_time(self):
        backend, mock_conn = _make_mock_dolt()

        backend.upsert_participant("p1", {"treatment": "A"})

        sql = mock_conn.execute.call_args[0][0]
        assert "response_time_us" not in sql


# ── server_version ──


class TestServerVersion:
    def test_returns_dolt_and_postgres_versions(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.side_effect = [
            ("PostgreSQL 15.0 (DoltgreSQL)",),
            ("1.35.6",),
        ]

        result = backend.server_version()

        assert result == {"dolt": "1.35.6", "postgres": "PostgreSQL 15.0 (DoltgreSQL)"}

    def test_returns_unknown_when_fetchone_returns_none(self):
        backend, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchone.return_value = None

        result = backend.server_version()

        assert result == {"dolt": "unknown", "postgres": "unknown"}


# ── Health check (inherited) ──


class TestHealthCheck:
    def test_healthy(self):
        backend, _ = _make_mock_dolt()
        assert backend.health_check() is True
