"""PostgreSQL backend (psycopg 3)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from designate.db.base import DatabaseBackend

try:
    import psycopg
except ImportError as exc:
    msg = (
        "psycopg is required for PostgresBackend. "
        "Install it with: pip install 'designate-core[postgres]'"
    )
    raise ImportError(msg) from exc

_DDL = (
    """CREATE TABLE IF NOT EXISTS participants (
        participant_id   TEXT PRIMARY KEY,
        raw_data         TEXT,
        processed_data   TEXT,
        treatment        TEXT,
        assignment_probs TEXT,
        model_version    TEXT,
        response         TEXT,
        created_at       BIGINT NOT NULL,
        response_time    BIGINT,
        trained_version  TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS model_versions (
        version      TEXT PRIMARY KEY,
        version_time BIGINT NOT NULL,
        kind         TEXT NOT NULL,
        n_responses  BIGINT NOT NULL,
        preprocessor TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS observations (
        participant_id  TEXT NOT NULL REFERENCES participants(participant_id),
        observation_id  TEXT NOT NULL,
        response        TEXT NOT NULL,
        recorded_at     BIGINT NOT NULL,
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


class PostgresBackend(DatabaseBackend):
    """PostgreSQL backend.

    Uses one autocommit connection shared behind the backend's lock; writes
    that must be atomic run inside an explicit transaction.

    Args:
        conninfo: A libpq connection string or ``postgresql://`` URL.
    """

    placeholder = "%s"
    _ddl = _DDL

    def __init__(self, conninfo: str) -> None:
        self._conninfo = conninfo
        super().__init__()

    def _connect(self) -> Any:
        return psycopg.connect(self._conninfo, autocommit=True)

    @contextmanager
    def _transaction(self) -> Generator[None]:
        with self._lock, self._conn.transaction():
            yield
