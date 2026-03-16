"""Tests for analysis.snapshots — Dolt time-travel utilities."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pandas as pd

# ── Helpers ──

# Mock setup is intentionally duplicated in designate/tests/test_db_dolt.py.
# Pre-populate sys.modules with a mock psycopg so that importing
# designate.db.postgres and designate.db.dolt doesn't fail.
# This avoids importlib.reload which can break numpy's C extension.
_mock_psycopg = MagicMock()

_original_psycopg = sys.modules.get("psycopg")
sys.modules["psycopg"] = _mock_psycopg

import designate.db.postgres as _pg_mod  # noqa: E402
from analysis.snapshots import (  # noqa: E402
    diff_between_versions,
    load_participants_at,
    load_state_timeline,
)
from designate.db.dolt import DoltBackend  # noqa: E402

# Restore original psycopg if it existed
if _original_psycopg is not None:
    sys.modules["psycopg"] = _original_psycopg
else:
    del sys.modules["psycopg"]


def _make_mock_dolt():
    """Build a DoltBackend with a mocked psycopg connection."""
    mock_conn = MagicMock()
    mock_conn.transaction.return_value.__enter__ = MagicMock(return_value=None)
    mock_conn.transaction.return_value.__exit__ = MagicMock(return_value=False)

    # Configure the psycopg mock that postgres.py actually references.  When
    # another test module (test_db_dolt.py) imports first, postgres.py's
    # module-level psycopg is bound to *that* module's mock, not ours.
    _pg_mod.psycopg.connect.return_value = mock_conn  # type: ignore[union-attribute]

    backend = DoltBackend(
        "host=localhost dbname=test",
        auto_commit_on_checkpoint=False,
    )

    return backend, mock_conn


# ── load_participants_at ──


class TestLoadParticipantsAt:
    def test_returns_participant_data(self):
        db, _ = _make_mock_dolt()
        db.query_participants_as_of = MagicMock(
            return_value=[
                ("p1", {"age": 25}, "A", "good", "2025-01-01", "2025-01-02"),
                ("p2", {"age": 30}, "B", None, "2025-01-01", None),
            ]
        )

        result = load_participants_at(db, "abc123")

        assert len(result) == 2
        assert result.participant_id == ["p1", "p2"]
        assert result.treatments == ["A", "B"]

    def test_passes_ref_and_columns(self):
        db, _ = _make_mock_dolt()
        db.query_participants_as_of = MagicMock(return_value=[])

        load_participants_at(db, "main~3")

        db.query_participants_as_of.assert_called_once()
        args, kwargs = db.query_participants_as_of.call_args
        assert args[0] == "main~3"
        assert kwargs.get("order_by") == "created_at"

    def test_includes_extra_columns(self):
        db, _ = _make_mock_dolt()
        db.query_participants_as_of = MagicMock(
            return_value=[
                ("p1", {"age": 25}, "A", None, "2025-01-01", None, "v1"),
            ]
        )

        result = load_participants_at(db, "abc", extra_columns=["model_version"])

        assert "model_version" in result.extra
        assert result.extra["model_version"] == ["v1"]

    def test_empty_table_returns_empty_data(self):
        db, _ = _make_mock_dolt()
        db.query_participants_as_of = MagicMock(return_value=[])

        result = load_participants_at(db, "abc")

        assert len(result) == 0


# ── load_state_timeline ──


class TestLoadStateTimeline:
    def test_returns_dataframe_with_treatment_counts(self):
        db, mock_conn = _make_mock_dolt()

        t1 = datetime(2025, 8, 24, tzinfo=UTC)
        mock_conn.execute.return_value.fetchall.return_value = [
            ("hash1", "user", "msg1", t1),
        ]
        db.count_participants_as_of = MagicMock(return_value=[("A", 5), ("B", 3)])

        result = load_state_timeline(db, limit=1)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
        assert result["treatment_A"].iloc[0] == 5
        assert result["treatment_B"].iloc[0] == 3
        assert result["n_participants"].iloc[0] == 8
        assert result["commit_hash"].iloc[0] == "hash1"
        assert result.index.name == "date"
        db.count_participants_as_of.assert_called_once_with("hash1", group_by="treatment")

    def test_empty_log_returns_empty_dataframe(self):
        db, mock_conn = _make_mock_dolt()
        mock_conn.execute.return_value.fetchall.return_value = []

        result = load_state_timeline(db, limit=5)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


# ── diff_between_versions ──


class TestDiffBetweenVersions:
    def test_returns_dataframe(self):
        db, mock_conn = _make_mock_dolt()
        # Mock dolt_diff to return empty (no changes)
        mock_conn.execute.return_value.description = [("col",)]
        mock_conn.execute.return_value.fetchall.return_value = []

        result = diff_between_versions(db, "ref1", "ref2")

        assert isinstance(result, pd.DataFrame)

    def test_wraps_dolt_diff_results(self):
        db, mock_conn = _make_mock_dolt()

        mock_conn.execute.return_value.description = [
            ("from_treatment",),
            ("to_treatment",),
            ("from_participant_id",),
            ("diff_type",),
        ]
        mock_conn.execute.return_value.fetchall.return_value = [
            ("A", "B", "p1", "modified"),
        ]

        result = diff_between_versions(db, "ref1", "ref2")

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [
            "from_treatment",
            "to_treatment",
            "from_participant_id",
            "diff_type",
        ]
        assert result.iloc[0]["from_treatment"] == "A"
        assert result.iloc[0]["to_treatment"] == "B"
        assert result.iloc[0]["from_participant_id"] == "p1"
        assert result.iloc[0]["diff_type"] == "modified"
