"""SQLite database backend using Python's built-in sqlite3."""

from __future__ import annotations

import sqlite3
import threading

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

CREATE TABLE IF NOT EXISTS observations (
    participant_id TEXT NOT NULL,
    observation_id TEXT NOT NULL,
    response       TEXT NOT NULL,
    recorded_at    TEXT NOT NULL,
    PRIMARY KEY (participant_id, observation_id),
    FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
);

CREATE INDEX IF NOT EXISTS idx_participants_created_at
    ON participants(created_at);
CREATE INDEX IF NOT EXISTS idx_participants_response_time
    ON participants(response_time);
CREATE INDEX IF NOT EXISTS idx_model_checkpoints_version_time
    ON model_checkpoints(version_time);
CREATE INDEX IF NOT EXISTS idx_observations_recorded_at
    ON observations(recorded_at);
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

    Thread-safety: each thread gets its own ``sqlite3.Connection`` via
    thread-local storage.  This avoids the ``check_same_thread`` limitation
    and allows safe concurrent access from ``ThreadPoolExecutor`` workers.

    Args:
        path: Filesystem path for the database, or ``":memory:"`` for
            an in-memory database.
    """

    _dialect = _DIALECT

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        self._local = threading.local()
        # Eagerly create the connection for the constructing thread so that
        # callers can use the backend immediately (e.g. in tests).
        self._init_connection()

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return a per-thread connection, creating one if necessary."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._init_connection()
        return conn

    @_conn.setter
    def _conn(self, value: sqlite3.Connection) -> None:
        self._local.conn = value

    def _init_connection(self) -> sqlite3.Connection:
        """Create and initialise a connection for the current thread."""
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_INIT_SQL)
        self._local.conn = conn
        return conn

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False
