"""Tests for analysis.snapshots — Dolt time-travel utilities."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pandas as pd
from analysis.snapshots import diff_between_versions, load_participants_at, load_state_timeline
from designate.db.dolt import DoltBackend

# ── Helpers ──


def _make_mock_dolt():
    """A stand-in DoltBackend whose methods each test configures."""
    db = MagicMock(spec=DoltBackend)
    return db, None


# ── load_participants_at ──


class TestLoadParticipantsAt:
    def test_returns_participant_data(self):
        db, _ = _make_mock_dolt()
        db.query_participants_as_of = MagicMock(
            return_value=[
                {
                    "participant_id": "p1",
                    "raw_data": {"age": 25},
                    "treatment": "A",
                    "response": "good",
                    "created_at": datetime(2025, 1, 1, tzinfo=UTC),
                    "response_time": datetime(2025, 1, 2, tzinfo=UTC),
                },
                {
                    "participant_id": "p2",
                    "raw_data": {"age": 30},
                    "treatment": "B",
                    "response": None,
                    "created_at": datetime(2025, 1, 1, tzinfo=UTC),
                    "response_time": None,
                },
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
                {
                    "participant_id": "p1",
                    "raw_data": {"age": 25},
                    "treatment": "A",
                    "response": None,
                    "created_at": datetime(2025, 1, 1, tzinfo=UTC),
                    "response_time": None,
                    "model_version": "v1",
                }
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
        db, _ = _make_mock_dolt()

        t1 = datetime(2025, 8, 24, tzinfo=UTC)
        db.dolt_log.return_value = [
            {"hash": "hash1", "committer": "user", "message": "msg1", "date": t1}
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
        db, _ = _make_mock_dolt()
        db.dolt_log.return_value = []

        result = load_state_timeline(db, limit=5)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


# ── diff_between_versions ──


class TestDiffBetweenVersions:
    def test_returns_dataframe(self):
        db, _ = _make_mock_dolt()
        db.dolt_diff.return_value = []

        result = diff_between_versions(db, "ref1", "ref2")

        assert isinstance(result, pd.DataFrame)

    def test_wraps_dolt_diff_results(self):
        db, _ = _make_mock_dolt()

        db.dolt_diff.return_value = [
            {
                "from_treatment": "A",
                "to_treatment": "B",
                "from_participant_id": "p1",
                "diff_type": "modified",
            }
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
