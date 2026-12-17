"""Tests for analysis.data — ParticipantData and load_participants."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from analysis.data import ParticipantData, load_participants
from designate.db.sqlite import SQLiteBackend


@pytest.fixture()
def db() -> Generator[SQLiteBackend]:
    backend = SQLiteBackend(":memory:")
    yield backend
    backend.close()


def _insert_participants(db: SQLiteBackend) -> None:
    """Insert sample participants with different created_at and response_time."""
    db.upsert_participant(
        "p0",
        {
            "raw_data": {"age": 30},
            "processed_data": {"age": 30.0},
            "treatment": "A",
        },
    )
    db.record_response("p0", "good")
    db.upsert_participant(
        "p1",
        {
            "raw_data": {"age": 40},
            "processed_data": {"age": 40.0},
            "treatment": "B",
        },
    )
    db.record_response("p1", "bad")
    db.upsert_participant(
        "p2",
        {
            "raw_data": {"age": 50},
            "processed_data": {"age": 50.0},
            "treatment": "A",
        },
    )


class TestParticipantData:
    def test_from_raw_features_without_responses(self):
        pd = ParticipantData.from_raw_features([{"x": 1}, {"x": 2}])
        assert len(pd) == 2
        assert pd.raw_features == [{"x": 1}, {"x": 2}]
        assert pd.responses == [None, None]
        assert pd.treatments == [None, None]

    def test_from_raw_features_with_responses(self):
        pd = ParticipantData.from_raw_features([{"x": 1}, {"x": 2}], responses=[1.0, 0.0])
        assert pd.responses == [1.0, 0.0]

    def test_to_dataframe_roundtrip(self):
        pd = ParticipantData.from_raw_features([{"x": 1}, {"x": 2}], responses=[1.0, 0.0])
        df = pd.to_dataframe()
        assert list(df.columns) == [
            "participant_id",
            "raw_data",
            "treatment",
            "response",
            "created_at",
            "response_time",
            "processed_data",
            "assignment_probs",
            "model_version",
            "trained_version",
        ]
        assert len(df) == 2
        assert df["response"].tolist() == [1.0, 0.0]

    def test_len(self):
        pd = ParticipantData.from_raw_features([{"x": 1}])
        assert len(pd) == 1


class TestLoadParticipants:
    def test_returns_participant_data(self, db):
        _insert_participants(db)
        result = load_participants(db)
        assert isinstance(result, ParticipantData)
        assert len(result) == 3

    def test_sorted_by_created_at(self, db):
        _insert_participants(db)
        result = load_participants(db)
        # p0 was inserted first so created_at is earliest
        assert result.participant_id[0] == "p0"

    def test_raw_features_populated(self, db):
        _insert_participants(db)
        result = load_participants(db)
        assert result.raw_features[0] == {"age": 30}

    def test_responses_include_none_for_unresponded(self, db):
        _insert_participants(db)
        result = load_participants(db)
        # p2 has no response
        p2_idx = result.participant_id.index("p2")
        assert result.responses[p2_idx] is None


class TestLoadParticipantsExtraColumns:
    def test_extra_columns_populated(self, db):
        _insert_participants(db)
        result = load_participants(db, extra_columns=["processed_data"])
        assert "processed_data" in result.extra
        assert len(result.extra["processed_data"]) == 3
        assert result.extra["processed_data"][0] == {"age": 30.0}

    def test_extra_columns_in_dataframe(self, db):
        _insert_participants(db)
        result = load_participants(db, extra_columns=["processed_data"])
        df = result.to_dataframe()
        assert "processed_data" in df.columns
