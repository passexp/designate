"""DoltgreSQL backend: PostgreSQL wire protocol plus Git-style versioning.

Every model version is followed by a Dolt commit, so the participants table
and the model's version rows can be queried as of any version with
``AS OF``.  Timestamps are stored as integer microseconds like every other
backend, so DoltgreSQL's second-precision ``TIMESTAMPTZ`` never matters.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    from psycopg import sql
except ImportError as exc:
    msg = "psycopg is required for DoltBackend. Install it with: pip install 'designate-core[dolt]'"
    raise ImportError(msg) from exc

from designate.db.base import JSON_COLUMNS, ModelVersion, _decode_row, _validate
from designate.db.postgres import PostgresBackend

logger = logging.getLogger(__name__)


class DoltBackend(PostgresBackend):
    """PostgresBackend for DoltgreSQL servers, adding commits and time travel.

    Args:
        conninfo: A PostgreSQL-compatible connection string for a DoltgreSQL server.
        commit_on_version: Create a Dolt commit after each model version.
    """

    # DoltgreSQL does not support the EXCLUDED pseudo-table in upserts.
    use_excluded = False
    _valid_tables = frozenset({"participants", "observations", "model_versions"})

    def __init__(self, conninfo: str, *, commit_on_version: bool = True) -> None:
        self._commit_on_version = commit_on_version
        super().__init__(conninfo)

    def _after_version(self, version: ModelVersion) -> None:
        if self._commit_on_version:
            self.dolt_commit(f"Model version {version.version} ({version.kind})")

    # ── Dolt time-travel queries ──

    def query_participants_as_of(
        self,
        ref: str,
        fields: list[str],
        *,
        order_by: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the participants table as it existed at a specific Dolt ref.

        Args:
            ref: A Dolt ref — commit hash, branch name, tag, or relative
                ref like ``"main~3"``.
            fields: Column names to select.
            order_by: Optional column name to sort by.

        Returns:
            One dict per row, decoded like :meth:`query_participants`.
        """
        _validate(fields)
        if order_by:
            _validate([order_by])
        cols = sql.SQL(", ").join(sql.Identifier(f) for f in fields)
        query = sql.SQL("SELECT {} FROM participants AS OF %s").format(cols)
        if order_by:
            query = query + sql.SQL(" ORDER BY {}").format(sql.Identifier(order_by))
        with self._lock:
            rows = self._conn.execute(query, (ref,)).fetchall()
        return [_decode_row(fields, r) for r in rows]

    def count_participants_as_of(
        self,
        ref: str,
        group_by: str,
    ) -> list[tuple[str, int]]:
        """Count participants grouped by a field at a specific Dolt ref.

        Args:
            ref: A Dolt ref — commit hash, branch name, tag, or relative ref.
            group_by: Column name to group by (e.g. ``"treatment"``).

        Returns:
            List of ``(value, count)`` tuples.
        """
        _validate([group_by])
        if group_by in JSON_COLUMNS:
            msg = f"Cannot group by JSON column {group_by!r}"
            raise ValueError(msg)
        col = sql.Identifier(group_by)
        with self._lock:
            return self._conn.execute(
                sql.SQL("SELECT {}, COUNT(*) FROM participants AS OF %s GROUP BY {}").format(
                    col, col
                ),
                (ref,),
            ).fetchall()

    # ── Dolt server info ──

    def server_version(self) -> dict[str, str]:
        """Return DoltgreSQL and Postgres wire-protocol version strings.

        Returns:
            Dict with ``"dolt"`` (e.g. ``"1.35.6"``) and ``"postgres"``
            (the Postgres wire-protocol version string).
        """
        with self._lock:
            pg_row = self._conn.execute("SELECT version()").fetchone()
            dolt_row = self._conn.execute("SELECT dolt_version()").fetchone()
        pg_version = pg_row[0] if pg_row else "unknown"

        dolt_version = dolt_row[0] if dolt_row else "unknown"

        return {"dolt": dolt_version, "postgres": pg_version}

    # ── Dolt versioning ──

    def dolt_commit(self, message: str) -> str:
        """Create a Dolt commit snapshotting all current changes.

        Returns the commit hash.
        """
        with self._lock:
            row = self._conn.execute("SELECT dolt_commit('-Am', %s)", (message,)).fetchone()
        if row is None:
            msg = "dolt_commit returned no result"
            raise RuntimeError(msg)
        return row[0]

    def dolt_log(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent Dolt commit history."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT commit_hash, committer, message, date FROM dolt_log LIMIT %s",
                (limit,),
            ).fetchall()
        return [{"hash": r[0], "committer": r[1], "message": r[2], "date": r[3]} for r in rows]

    def dolt_diff(
        self, from_ref: str, to_ref: str, table: str = "participants"
    ) -> list[dict[str, Any]]:
        """Return row-level diffs between two Dolt refs (commits, branches, tags)."""
        if table not in self._valid_tables:
            msg = f"Invalid table name: {table!r}. Must be one of {sorted(self._valid_tables)}"
            raise ValueError(msg)
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM dolt_diff(%s, %s, %s)",
                (from_ref, to_ref, table),
            )
            # Read column names before fetchall — some DB-API drivers clear
            # cursor.description after the fetch.
            cols = [d[0] for d in cur.description] if cur.description else None
            rows = cur.fetchall()
        if not rows or cols is None:
            return []
        return [dict(zip(cols, row, strict=False)) for row in rows]
