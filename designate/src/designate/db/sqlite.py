"""SQLite backend (Python's built-in sqlite3)."""

from __future__ import annotations

import sqlite3
from typing import Any

from designate.db.base import DatabaseBackend

_DDL = (
    """CREATE TABLE IF NOT EXISTS participants (
        participant_id   TEXT PRIMARY KEY,
        raw_data         TEXT,
        processed_data   TEXT,
        treatment        TEXT,
        assignment_probs TEXT,
        model_version    TEXT,
        response         TEXT,
        created_at       INTEGER NOT NULL,
        response_time    INTEGER,
        trained_version  TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS model_versions (
        version      TEXT PRIMARY KEY,
        version_time INTEGER NOT NULL,
        kind         TEXT NOT NULL,
        n_responses  INTEGER NOT NULL,
        preprocessor TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS observations (
        participant_id  TEXT NOT NULL REFERENCES participants(participant_id),
        observation_id  TEXT NOT NULL,
        response        TEXT NOT NULL,
        recorded_at     INTEGER NOT NULL,
        trained_version TEXT,
        PRIMARY KEY (participant_id, observation_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_participants_created_at ON participants(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_participants_trained ON participants(trained_version)",
    "CREATE INDEX IF NOT EXISTS idx_participants_model_version ON participants(model_version)",
    "CREATE INDEX IF NOT EXISTS idx_model_versions_time ON model_versions(version_time)",
    "CREATE INDEX IF NOT EXISTS idx_observations_recorded_at ON observations(recorded_at)",
    "CREATE INDEX IF NOT EXISTS idx_observations_trained ON observations(trained_version)",
)


class SQLiteBackend(DatabaseBackend):
    """SQLite backend.

    One connection is shared across threads behind the backend's lock, so
    an in-memory database (``":memory:"``) is visible to every thread.

    Args:
        path: Database file path, or ``":memory:"``.
    """

    _ddl = _DDL

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        super().__init__()

    def _connect(self) -> Any:
        return sqlite3.connect(self._path, check_same_thread=False)
