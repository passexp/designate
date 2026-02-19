"""SQLite database backend using Python's built-in sqlite3."""

from __future__ import annotations

import sqlite3

from designate.db.base import DatabaseBackend, Dialect

_INIT_SQL = """\
CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    raw_data       TEXT,
    processed_data TEXT,
    treatment      TEXT,
    assignment_probs TEXT,
    model_version  TEXT,
    response       TEXT,
    created_at     TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    response_time  TEXT
);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    version_time TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_participants_created_at
    ON participants(created_at);
CREATE INDEX IF NOT EXISTS idx_participants_response_time
    ON participants(response_time);
CREATE INDEX IF NOT EXISTS idx_model_checkpoints_version_time
    ON model_checkpoints(version_time);
"""

_DIALECT = Dialect(
    placeholder="?",
    json_placeholder="?",
    serialize_datetime=True,
    deserialize_json=True,
    deserialize_datetime=True,
    row_key_access=True,
)


class SQLiteBackend(DatabaseBackend):
    """SQLite implementation of the database backend.

    Tables are auto-created on first connection.  JSON-typed columns
    (``raw_data``, ``processed_data``, ``assignment_probs``) are
    transparently serialized / deserialized.

    Args:
        path: Filesystem path for the database, or ``":memory:"`` for
            an in-memory database.
    """

    _dialect = _DIALECT

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_INIT_SQL)

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False
