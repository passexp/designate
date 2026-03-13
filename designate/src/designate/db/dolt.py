"""DoltgreSQL database backend — PostgresBackend with Git-style versioning.

DoltgreSQL speaks the Postgres wire protocol, so this backend inherits all
CRUD, checkpoint, and health-check behaviour from ``PostgresBackend`` and
adds Dolt-specific versioning: commit, log, and diff.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import psycopg

from designate.db.base import JSON_COLUMNS, _validate_columns
from designate.db.postgres import PostgresBackend


class DoltBackend(PostgresBackend):
    """PostgresBackend subclass for DoltgreSQL servers.

    Inherits all CRUD, checkpoint, and health-check behaviour from
    PostgresBackend.  Adds Dolt-specific versioning: commit, log, and diff.

    Args:
        conninfo: A PostgreSQL-compatible connection string pointing at a
            DoltgreSQL server (e.g. ``"host=localhost port=5433 dbname=designate"``).
        autocommit: Whether to enable autocommit mode (default ``True``).
        auto_commit_on_checkpoint: If ``True``, automatically create a Dolt
            commit whenever ``insert_checkpoint`` is called.
    """

    def __init__(
        self,
        conninfo: str,
        *,
        autocommit: bool = True,
        auto_commit_on_checkpoint: bool = True,
    ) -> None:
        super().__init__(conninfo, autocommit=autocommit)
        self._auto_commit_on_checkpoint = auto_commit_on_checkpoint

    # ── Override upsert to avoid EXCLUDED (not supported by DoltgreSQL) ──

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Insert or update a participant, repeating values instead of EXCLUDED."""
        d = self._dialect
        _validate_columns(list(fields.keys()), context="upsert_participant fields")
        cols = ["participant_id"]
        placeholders = [d.placeholder]
        insert_vals: list[Any] = [participant_id]

        update_cols: list[str] = []
        update_placeholders: list[str] = []
        update_vals: list[Any] = []

        for col, val in fields.items():
            cols.append(col)
            if col in JSON_COLUMNS:
                placeholders.append(d.json_placeholder)
                insert_vals.append(json.dumps(val))
                update_cols.append(col)
                update_placeholders.append(d.json_placeholder)
                update_vals.append(json.dumps(val))
            else:
                placeholders.append(d.placeholder)
                insert_vals.append(val)
                update_cols.append(col)
                update_placeholders.append(d.placeholder)
                update_vals.append(val)

        col_names = ", ".join(cols)
        placeholder_str = ", ".join(placeholders)

        if update_cols:
            updates = ", ".join(
                f"{c} = {ph}" for c, ph in zip(update_cols, update_placeholders, strict=True)
            )
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholder_str}) "
                f"ON CONFLICT (participant_id) DO UPDATE SET {updates}"
            )
            self._conn.execute(sql, insert_vals + update_vals)
        else:
            sql = (
                f"INSERT INTO participants ({col_names}) VALUES ({placeholder_str}) "
                f"ON CONFLICT (participant_id) DO NOTHING"
            )
            self._conn.execute(sql, insert_vals)
        self._commit()

    # ── Override checkpoint to auto-commit ──

    def insert_checkpoint(self, version_time: datetime) -> None:
        """Record a model checkpoint and optionally create a Dolt commit.

        DoltgreSQL truncates TIMESTAMPTZ to second precision, so duplicate key
        errors are silently ignored (the checkpoint effectively already exists).
        """
        try:
            super().insert_checkpoint(version_time)
        except psycopg.errors.InternalError_ as exc:
            if "1062" not in str(exc):
                raise
        if self._auto_commit_on_checkpoint:
            self.dolt_commit(f"Model checkpoint {version_time.isoformat()}")

    # ── Dolt versioning ──

    def dolt_commit(self, message: str) -> str:
        """Create a Dolt commit snapshotting all current changes.

        Returns the commit hash.
        """
        row = self._conn.execute("SELECT dolt_commit('-Am', %s)", (message,)).fetchone()
        return row[0]

    def dolt_log(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent Dolt commit history."""
        rows = self._conn.execute(
            "SELECT commit_hash, committer, message, date FROM dolt_log LIMIT %s",
            (limit,),
        ).fetchall()
        return [{"hash": r[0], "committer": r[1], "message": r[2], "date": r[3]} for r in rows]

    def dolt_diff(
        self, from_ref: str, to_ref: str, table: str = "participants"
    ) -> list[dict[str, Any]]:
        """Return row-level diffs between two Dolt refs (commits, branches, tags)."""
        rows = self._conn.execute(
            "SELECT * FROM dolt_diff(%s, %s, %s)",
            (from_ref, to_ref, table),
        ).fetchall()
        if not rows:
            return []
        # dolt_diff returns dynamic columns; query description for column names.
        desc = self._conn.execute(
            "SELECT * FROM dolt_diff(%s, %s, %s) LIMIT 0",
            (from_ref, to_ref, table),
        ).description
        cols = [d[0] for d in desc]
        return [dict(zip(cols, row, strict=False)) for row in rows]
