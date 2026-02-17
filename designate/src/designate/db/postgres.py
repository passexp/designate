"""PostgreSQL database backend using psycopg (v3)."""

from __future__ import annotations

import json
from datetime import datetime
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

# Columns stored as JSONB in Postgres
_JSON_COLUMNS = {"raw_data", "processed_data", "assignment_probs"}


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

    def __init__(self, conninfo: str, *, autocommit: bool = True) -> None:
        self._conn = psycopg.connect(conninfo, autocommit=autocommit)
        self._conn.execute(_INIT_SQL)

    # ── Participant CRUD ──

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        cols = ["participant_id"]
        placeholders = ["%s"]
        vals: list[Any] = [participant_id]

        for col, val in fields.items():
            cols.append(col)
            if col in _JSON_COLUMNS:
                placeholders.append("%s::jsonb")
                vals.append(json.dumps(val))
            else:
                placeholders.append("%s")
                vals.append(val)

        col_names = ", ".join(cols)
        placeholder_str = ", ".join(placeholders)
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "participant_id")

        if updates:
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholder_str}) "
                f"ON CONFLICT (participant_id) DO UPDATE SET {updates}"
            )
        else:
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholder_str}) "
                f"ON CONFLICT (participant_id) DO NOTHING"
            )
        self._conn.execute(sql, vals)  # type: ignore[arg-type]  # dynamic SQL

    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        col_expr = ", ".join(fields)
        row = self._conn.execute(
            f"SELECT {col_expr} FROM participants WHERE participant_id = %s",  # noqa: S608  # type: ignore[arg-type]
            (participant_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_to_dict(row, fields)

    def query_participants(
        self,
        fields: list[str],
        where: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        col_expr = ", ".join(fields)
        sql = f"SELECT {col_expr} FROM participants"  # noqa: S608
        params: list[Any] = []

        if where:
            clauses, params = _build_where(where)
            sql += " WHERE " + " AND ".join(clauses)

        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()  # type: ignore[arg-type]  # dynamic SQL
        return [_row_to_dict(r, fields) for r in rows]

    def count_participants(self, where: dict[str, Any] | None = None) -> int:
        sql = "SELECT COUNT(*) FROM participants"
        params: list[Any] = []

        if where:
            clauses, params = _build_where(where)
            sql += " WHERE " + " AND ".join(clauses)

        row = self._conn.execute(sql, params).fetchone()  # type: ignore[arg-type]  # dynamic SQL
        return row[0]

    # ── Model checkpoints ──

    def insert_checkpoint(self, version_time: datetime) -> None:
        self._conn.execute(
            "INSERT INTO model_checkpoints (version_time) VALUES (%s)",
            (version_time,),
        )

    def get_latest_checkpoint(self) -> datetime | None:
        row = self._conn.execute(
            "SELECT version_time FROM model_checkpoints ORDER BY version_time DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return row[0]

    # ── Utility ──

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ── Helpers ──


def _build_where(predicates: dict[str, Any]) -> tuple[list[str], list[Any]]:
    """Map named predicates to SQL WHERE clauses."""
    clauses: list[str] = []
    params: list[Any] = []

    for key, value in predicates.items():
        if key == "response_is_not_null" and value:
            clauses.append("response IS NOT NULL")
        elif key == "response_time_before":
            clauses.append("response_time < %s")
            params.append(value)
        elif key == "response_time_after":
            clauses.append("response_time > %s")
            params.append(value)
        elif key == "created_before":
            clauses.append("created_at < %s")
            params.append(value)
        elif key == "created_after":
            clauses.append("created_at > %s")
            params.append(value)
        else:
            msg = f"Unknown predicate: {key}"
            raise ValueError(msg)

    return clauses, params


def _row_to_dict(row: tuple[Any, ...], fields: list[str]) -> dict[str, Any]:
    """Convert a psycopg row tuple to a dict."""
    return dict(zip(fields, row, strict=True))
