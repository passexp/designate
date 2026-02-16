"""SQLite database backend using Python's built-in sqlite3."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

from designate.db.base import DatabaseBackend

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

# JSON-serializable columns that are stored as TEXT in SQLite
_JSON_COLUMNS = {"raw_data", "processed_data", "assignment_probs"}


class SQLiteBackend(DatabaseBackend):
    """SQLite implementation of the database backend.

    Tables are auto-created on first connection.  JSON-typed columns
    (``raw_data``, ``processed_data``, ``assignment_probs``) are
    transparently serialized / deserialized.

    Args:
        path: Filesystem path for the database, or ``":memory:"`` for
            an in-memory database.
    """

    def __init__(self, path: str = ":memory:") -> None:
        self._path = path
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_INIT_SQL)

    # ── Participant CRUD ──

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        cols = ["participant_id"]
        vals: list[Any] = [participant_id]

        for col, val in fields.items():
            cols.append(col)
            vals.append(json.dumps(val) if col in _JSON_COLUMNS else val)

        placeholders = ", ".join("?" for _ in cols)
        col_names = ", ".join(cols)
        updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "participant_id")

        if updates:
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholders}) "
                f"ON CONFLICT(participant_id) DO UPDATE SET {updates}"
            )
        else:
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholders}) "
                f"ON CONFLICT(participant_id) DO NOTHING"
            )
        self._conn.execute(sql, vals)
        self._conn.commit()

    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        col_expr = ", ".join(fields)
        row = self._conn.execute(
            f"SELECT {col_expr} FROM participants WHERE participant_id = ?",  # noqa: S608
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
            sql += " LIMIT ?"
            params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_dict(r, fields) for r in rows]

    def count_participants(self, where: dict[str, Any] | None = None) -> int:
        sql = "SELECT COUNT(*) FROM participants"
        params: list[Any] = []

        if where:
            clauses, params = _build_where(where)
            sql += " WHERE " + " AND ".join(clauses)

        row = self._conn.execute(sql, params).fetchone()
        return row[0]

    # ── Model checkpoints ──

    def insert_checkpoint(self, version_time: datetime) -> None:
        self._conn.execute(
            "INSERT INTO model_checkpoints (version_time) VALUES (?)",
            (version_time.isoformat(),),
        )
        self._conn.commit()

    def get_latest_checkpoint(self) -> datetime | None:
        row = self._conn.execute(
            "SELECT version_time FROM model_checkpoints ORDER BY version_time DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return datetime.fromisoformat(row[0])

    # ── Utility ──

    def health_check(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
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
            clauses.append("response_time < ?")
            params.append(value.isoformat() if isinstance(value, datetime) else value)
        elif key == "response_time_after":
            clauses.append("response_time > ?")
            params.append(value.isoformat() if isinstance(value, datetime) else value)
        elif key == "created_before":
            clauses.append("created_at < ?")
            params.append(value.isoformat() if isinstance(value, datetime) else value)
        elif key == "created_after":
            clauses.append("created_at > ?")
            params.append(value.isoformat() if isinstance(value, datetime) else value)
        else:
            msg = f"Unknown predicate: {key}"
            raise ValueError(msg)

    return clauses, params


def _row_to_dict(row: sqlite3.Row, fields: list[str]) -> dict[str, Any]:
    """Convert a sqlite3.Row to a dict, deserializing JSON columns."""
    result: dict[str, Any] = {}
    for field in fields:
        val = row[field]
        if field in _JSON_COLUMNS and isinstance(val, str):
            val = json.loads(val)
        result[field] = val
    return result
