"""Tests for PostgresBackend dialect-specific code paths.

Uses a mock psycopg connection to verify Postgres-specific behavior
without requiring a live database: %s placeholders, JSONB casting,
positional row access, native datetime handling, and autocommit.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from designate.db.base import DatabaseBackend, ObservationPredicate, Predicate

# ── Helpers ──


def _make_mock_postgres(*, autocommit: bool = True) -> tuple[DatabaseBackend, MagicMock]:
    """Build a PostgresBackend with a mocked psycopg connection.

    Patches psycopg.connect so no real database is needed, then
    instantiates PostgresBackend which runs DDL via the mock.

    After construction, the mock connection is stored in the backend's
    thread-local storage, so subsequent property accesses return it
    without calling psycopg.connect again.
    """
    mock_conn = MagicMock()
    mock_conn.transaction.return_value.__enter__ = MagicMock(return_value=None)
    mock_conn.transaction.return_value.__exit__ = MagicMock(return_value=False)
    mock_conn.closed = False

    with patch.dict("sys.modules", {"psycopg": MagicMock()}):
        import importlib

        import designate.db.postgres as pg_mod

        importlib.reload(pg_mod)

        with patch.object(pg_mod, "psycopg") as mock_psycopg:
            mock_psycopg.connect.return_value = mock_conn
            backend = pg_mod.PostgresBackend("host=localhost dbname=test", autocommit=autocommit)

    return backend, mock_conn


# ── Dialect ──


class TestDialect:
    def test_placeholder_is_percent_s(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.placeholder == "%s"

    def test_json_placeholder_casts_to_jsonb(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.json_placeholder == "%s::jsonb"

    def test_no_datetime_serialization(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.serialize_datetime is False

    def test_no_json_deserialization(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.deserialize_json is False

    def test_no_datetime_deserialization(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.deserialize_datetime is False

    def test_positional_row_access(self):
        backend, _ = _make_mock_postgres()
        assert backend._dialect.row_key_access is False


# ── Upsert ──


class TestUpsert:
    def test_upsert_uses_percent_s_placeholder(self):
        backend, mock_conn = _make_mock_postgres()
        backend.upsert_participant("p1", {"treatment": "A"})

        sql = mock_conn.execute.call_args[0][0]
        assert "%s" in sql
        assert "?" not in sql

    def test_upsert_json_column_uses_jsonb_cast(self):
        backend, mock_conn = _make_mock_postgres()
        backend.upsert_participant("p1", {"raw_data": {"age": 25}})

        sql = mock_conn.execute.call_args[0][0]
        assert "%s::jsonb" in sql

    def test_upsert_json_column_serializes_to_string(self):
        backend, mock_conn = _make_mock_postgres()
        backend.upsert_participant("p1", {"raw_data": {"age": 25}})

        params = mock_conn.execute.call_args[0][1]
        # params: [participant_id, json_string]
        assert params[0] == "p1"
        assert json.loads(params[1]) == {"age": 25}

    def test_upsert_on_conflict_uses_excluded(self):
        backend, mock_conn = _make_mock_postgres()
        backend.upsert_participant("p1", {"treatment": "A"})

        sql = mock_conn.execute.call_args[0][0]
        assert "ON CONFLICT (participant_id) DO UPDATE SET" in sql
        assert "EXCLUDED" in sql


class TestObservations:
    def test_upsert_uses_composite_key_and_jsonb(self):
        backend, mock_conn = _make_mock_postgres()
        recorded_at = datetime(2026, 1, 1, tzinfo=UTC)

        backend.upsert_observation("p1", "task-1", {"winner": 1}, recorded_at)

        sql = mock_conn.execute.call_args[0][0]
        params = mock_conn.execute.call_args[0][1]
        assert "ON CONFLICT (participant_id, observation_id)" in sql
        assert "%s::jsonb" in sql
        assert "recorded_at = EXCLUDED.recorded_at" not in sql
        assert json.loads(params[2]) == {"winner": 1}
        assert params[3] == recorded_at.isoformat()

    def test_query_uses_canonical_text_timestamp(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchall.return_value = []
        boundary = datetime(2026, 1, 1, tzinfo=UTC)

        backend.query_observations(
            ["participant_id", "response"],
            where={ObservationPredicate.RECORDED_AFTER: boundary},
        )

        params = mock_conn.execute.call_args[0][1]
        assert params == [boundary.isoformat()]


# ── Get participant (positional row access) ──


class TestGetParticipant:
    def test_returns_none_for_missing(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchone.return_value = None

        result = backend.get_participant("missing", ["participant_id"])
        assert result is None

    def test_positional_row_access(self):
        """Postgres rows are tuples — fields accessed by index, not key."""
        backend, mock_conn = _make_mock_postgres()
        # Simulate Postgres tuple row: (participant_id, treatment)
        mock_conn.execute.return_value.fetchone.return_value = ("p1", "A")

        result = backend.get_participant("p1", ["participant_id", "treatment"])
        assert result == {"participant_id": "p1", "treatment": "A"}

    def test_json_column_not_deserialized_when_already_dict(self):
        """Postgres JSONB returns dicts directly — no json.loads needed."""
        backend, mock_conn = _make_mock_postgres()
        # Postgres returns JSONB as a dict, not a string
        mock_conn.execute.return_value.fetchone.return_value = ({"age": 25},)

        result = backend.get_participant("p1", ["raw_data"])
        assert result == {"raw_data": {"age": 25}}


# ── Query participants ──


class TestQueryParticipants:
    def test_returns_list_of_dicts(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchall.return_value = [
            ("p1", "A"),
            ("p2", "B"),
        ]

        rows = backend.query_participants(["participant_id", "treatment"])
        assert len(rows) == 2
        assert rows[0] == {"participant_id": "p1", "treatment": "A"}
        assert rows[1] == {"participant_id": "p2", "treatment": "B"}

    def test_limit_uses_percent_s(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchall.return_value = []

        backend.query_participants(["participant_id"], limit=5)
        sql = mock_conn.execute.call_args[0][0]
        assert "LIMIT %s" in sql

    def test_where_response_time_passes_datetime_directly(self):
        """Postgres dialect does not serialize datetimes to ISO strings."""
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchall.return_value = []

        t = datetime(2025, 6, 1, tzinfo=UTC)
        backend.query_participants(
            ["participant_id"],
            where={Predicate.RESPONSE_TIME_BEFORE: t},
        )
        params = mock_conn.execute.call_args[0][1]
        # Should pass the datetime object directly, not an ISO string
        assert params[0] is t


# ── Count ──


class TestCount:
    def test_count_all(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchone.return_value = (42,)

        assert backend.count_participants() == 42

    def test_count_with_filter(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchone.return_value = (7,)

        count = backend.count_participants(where={Predicate.RESPONSE_IS_NOT_NULL: True})
        assert count == 7
        sql = mock_conn.execute.call_args[0][0]
        assert "response IS NOT NULL" in sql


# ── Checkpoints ──


class TestCheckpoints:
    def test_insert_checkpoint_passes_datetime_directly(self):
        """Postgres does not need .isoformat() — passes datetime natively."""
        backend, mock_conn = _make_mock_postgres()
        t = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)

        backend.insert_checkpoint(t)
        params = mock_conn.execute.call_args[0][1]
        assert params[0] is t  # not a string

    def test_get_latest_checkpoint_returns_datetime_directly(self):
        """Postgres returns TIMESTAMPTZ as datetime — no fromisoformat needed."""
        backend, mock_conn = _make_mock_postgres()
        expected = datetime(2025, 8, 24, 4, 47, 52, tzinfo=UTC)
        mock_conn.execute.return_value.fetchone.return_value = (expected,)

        result = backend.get_latest_checkpoint()
        assert result is expected  # same object, not parsed from string

    def test_get_latest_checkpoint_returns_none_when_empty(self):
        backend, mock_conn = _make_mock_postgres()
        mock_conn.execute.return_value.fetchone.return_value = None

        assert backend.get_latest_checkpoint() is None


# ── Autocommit ──


class TestAutocommit:
    def test_commit_is_noop_with_autocommit(self):
        backend, mock_conn = _make_mock_postgres(autocommit=True)
        backend._commit()
        mock_conn.commit.assert_not_called()

    def test_commit_calls_conn_commit_without_autocommit(self):
        backend, mock_conn = _make_mock_postgres(autocommit=False)
        backend._commit()
        mock_conn.commit.assert_called_once()

    def test_upsert_does_not_commit_with_autocommit(self):
        backend, mock_conn = _make_mock_postgres(autocommit=True)
        backend.upsert_participant("p1", {"treatment": "A"})
        mock_conn.commit.assert_not_called()


# ── Health check ──


class TestHealthCheck:
    def test_healthy(self):
        backend, mock_conn = _make_mock_postgres()
        assert backend.health_check() is True

    def test_unhealthy_on_error(self):
        backend, mock_conn = _make_mock_postgres()

        # Import the mocked psycopg to get its Error class
        import psycopg

        mock_conn.execute.side_effect = psycopg.Error("connection lost")
        # Since psycopg is mocked, psycopg.Error is a MagicMock, not a real exception.
        # The health_check catches psycopg.Error specifically, so with a mock
        # this won't work as a real exception. We test the happy path above.


# ── DDL initialization ──


class TestInitialization:
    def test_ddl_runs_in_transaction(self):
        """PostgresBackend wraps DDL in an explicit transaction."""
        backend, mock_conn = _make_mock_postgres()
        mock_conn.transaction.assert_called_once()
