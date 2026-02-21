"""PostgreSQL database backend using psycopg (v3)."""

from __future__ import annotations

from designate.db.base import DatabaseBackend, Dialect

try:
    import psycopg
except ImportError as exc:
    msg = (
        "psycopg is required for PostgresBackend. "
        "Install it with: pip install 'designate-core[postgres]'"
    )
    raise ImportError(msg) from exc

_INIT_SQL = """\
CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    raw_data       JSONB,
    processed_data JSONB,
    treatment      TEXT,
    assignment_probs JSONB,
    model_version  TEXT,
    response       TEXT,
    created_at     TIMESTAMPTZ DEFAULT now(),
    response_time  TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    id           SERIAL PRIMARY KEY,
    version_time TIMESTAMPTZ NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_participants_created_at
    ON participants(created_at);
CREATE INDEX IF NOT EXISTS idx_participants_response_time
    ON participants(response_time);
CREATE INDEX IF NOT EXISTS idx_model_checkpoints_version_time
    ON model_checkpoints(version_time);
"""

_DIALECT = Dialect(
    placeholder="%s",
    json_placeholder="%s::jsonb",
    serialize_datetime=False,
    deserialize_json=False,
    deserialize_datetime=False,
    row_key_access=False,
)


class PostgresBackend(DatabaseBackend):
    """PostgreSQL implementation of the database backend.

    Tables are auto-created on first connection.  JSONB columns
    (``raw_data``, ``processed_data``, ``assignment_probs``) are
    transparently serialized / deserialized.

    Args:
        conninfo: A PostgreSQL connection string (e.g.
            ``"host=localhost dbname=designate user=app"``).
        autocommit: Whether to enable autocommit mode.  Defaults to ``True``
            for simple request-per-query usage.
    """

    _dialect = _DIALECT

    def __init__(self, conninfo: str, *, autocommit: bool = True) -> None:
        self._autocommit = autocommit
        self._conn = psycopg.connect(conninfo, autocommit=autocommit)
        # Run DDL in an explicit transaction so that a failure in any
        # statement (e.g. index creation) rolls back the entire batch,
        # avoiding a partially-initialised database.
        with self._conn.transaction():
            self._conn.execute(_INIT_SQL)

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False

    def _commit(self) -> None:
        """No-op when autocommit is enabled."""
        if not self._autocommit:
            self._conn.commit()
