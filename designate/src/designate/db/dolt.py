"""DoltgreSQL database backend — PostgresBackend with Git-style versioning.

DoltgreSQL speaks the Postgres wire protocol, so this backend inherits all
CRUD, checkpoint, and health-check behaviour from ``PostgresBackend`` and
adds Dolt-specific versioning: commit, log, and diff.

DoltgreSQL truncates TIMESTAMPTZ to second precision.  To preserve microsecond
accuracy for response-time and version-time boundaries, this backend maintains
companion TEXT columns (``response_time_us``, ``version_time_us``) that store
full-precision ISO 8601 strings.  Query predicates use a hybrid strategy:
the indexed TIMESTAMPTZ column handles the fast path (strictly before/after by
second) and falls back to TEXT comparison for same-second disambiguation.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime
from typing import Any

from designate.db.base import Predicate

try:
    import psycopg
    from psycopg import sql
except ImportError as exc:
    msg = "psycopg is required for DoltBackend. Install it with: pip install 'designate-core[dolt]'"
    raise ImportError(msg) from exc

from designate.db.postgres import PostgresBackend

logger = logging.getLogger(__name__)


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

    _dialect = replace(PostgresBackend._dialect, use_excluded=False)
    _valid_columns = PostgresBackend._valid_columns | frozenset(
        {"response_time_us", "version_time_us"}
    )
    _valid_tables = frozenset({"participants", "observations", "model_checkpoints"})

    def __init__(
        self,
        conninfo: str,
        *,
        autocommit: bool = True,
        auto_commit_on_checkpoint: bool = True,
    ) -> None:
        super().__init__(conninfo, autocommit=autocommit)
        self._auto_commit_on_checkpoint = auto_commit_on_checkpoint

        # Add microsecond-precision TEXT columns alongside TIMESTAMPTZ columns.
        # DoltgreSQL does not support IF NOT EXISTS on ADD COLUMN, so check
        # information_schema first.
        for table, col in [
            ("participants", "response_time_us"),
            ("model_checkpoints", "version_time_us"),
        ]:
            row = self._conn.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = %s AND column_name = %s",
                (table, col),
            ).fetchone()
            if row is None:
                self._conn.execute(
                    sql.SQL("ALTER TABLE {} ADD COLUMN {} TEXT").format(
                        sql.Identifier(table), sql.Identifier(col)
                    )
                )

    # ── Override upsert to add microsecond-precision companion column ──

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Insert or update a participant, adding ``response_time_us`` for precision.

        When ``response_time`` is provided, also writes ``response_time_us``
        with the full-precision ISO 8601 string for microsecond disambiguation.
        The non-EXCLUDED upsert SQL is handled by ``Dialect.use_excluded=False``.
        """
        if "response_time" in fields:
            rt = fields["response_time"]
            iso = rt.isoformat() if isinstance(rt, datetime) else rt
            fields = {**fields, "response_time_us": iso}
        super().upsert_participant(participant_id, fields)

    # ── Override checkpoint to auto-commit ──

    def insert_checkpoint(self, version_time: datetime) -> None:
        """Record a model checkpoint and optionally create a Dolt commit.

        Also writes ``version_time_us`` with the full-precision ISO 8601 string.
        DoltgreSQL truncates TIMESTAMPTZ to second precision, so duplicate key
        errors are silently ignored (the checkpoint effectively already exists).
        """
        try:
            super().insert_checkpoint(version_time)
        except psycopg.errors.UniqueViolation:
            if not self._autocommit:  # Set by PostgresBackend.__init__
                self._conn.rollback()
        except psycopg.errors.InternalError_ as exc:
            # DoltgreSQL reports duplicate keys as InternalError_ with MySQL
            # error code 1062 rather than standard PostgreSQL UniqueViolation.
            if "1062" not in str(exc):
                raise
            if not self._autocommit:  # Set by PostgresBackend.__init__
                self._conn.rollback()
            logger.debug(
                "Suppressed DoltgreSQL duplicate-key error for checkpoint %s: %s",
                version_time.isoformat(),
                exc,
            )

        # Write microsecond-precision timestamp
        self._conn.execute(
            "UPDATE model_checkpoints SET version_time_us = %s "
            "WHERE version_time = %s AND version_time_us IS NULL",
            (version_time.isoformat(), version_time),
        )
        self._commit()

        if self._auto_commit_on_checkpoint:
            self.dolt_commit(f"Model checkpoint {version_time.isoformat()}")

    # ── Override get_latest_checkpoint for full precision ──

    def get_latest_checkpoint(self) -> datetime | None:
        """Return the most recent checkpoint with microsecond precision.

        Reads from ``version_time_us`` (TEXT) for full precision.  Falls back
        gracefully: if ``version_time_us`` is NULL (pre-migration data), returns
        the truncated-to-seconds TIMESTAMPTZ from the parent implementation.
        """
        row = self._conn.execute(
            "SELECT version_time_us FROM model_checkpoints ORDER BY version_time DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        if row[0] is None:
            return super().get_latest_checkpoint()
        return datetime.fromisoformat(row[0])

    # ── Override _build_where for hybrid precision predicates ──

    def _build_where(self, predicates: dict[Predicate, Any]) -> tuple[list[str], list[Any]]:
        """Map predicates to SQL, using hybrid precision for response_time.

        For ``RESPONSE_TIME_AFTER`` and ``RESPONSE_TIME_BEFORE``, uses the
        indexed TIMESTAMPTZ column for the fast path and falls back to the
        TEXT ``response_time_us`` column for same-second disambiguation.
        All other predicates delegate to the parent implementation.
        """
        clauses: list[str] = []
        params: list[Any] = []

        # Separate hybrid predicates from standard ones
        standard: dict[Predicate, Any] = {}

        # ISO 8601 TEXT comparison is correct only when all values use
        # +00:00 (not Z).  upsert_participant always writes
        # datetime.isoformat() which satisfies this invariant.
        for key, value in predicates.items():
            if key == Predicate.RESPONSE_TIME_AFTER:
                iso = value.isoformat() if isinstance(value, datetime) else value
                # AFTER is *inclusive* of NULL response_time_us: rows without a
                # microsecond timestamp are treated as "at-or-after" the boundary.
                # This pairs with BEFORE being *exclusive* of NULL to prevent
                # double-counting at version boundaries.
                clauses.append(
                    "(response_time > %s"
                    " OR (response_time = %s"
                    "     AND (response_time_us IS NULL OR response_time_us > %s)))"
                )
                params.extend([value, value, iso])
            elif key == Predicate.RESPONSE_TIME_BEFORE:
                iso = value.isoformat() if isinstance(value, datetime) else value
                # BEFORE is *exclusive* of NULL response_time_us: rows without a
                # microsecond timestamp are omitted from the "before" window.
                # This pairs with AFTER being *inclusive* of NULL to prevent
                # double-counting at version boundaries.
                clauses.append(
                    "(response_time < %s"
                    " OR (response_time = %s"
                    "     AND response_time_us IS NOT NULL AND response_time_us < %s))"
                )
                params.extend([value, value, iso])
            else:
                standard[key] = value

        if standard:
            parent_clauses, parent_params = super()._build_where(standard)
            clauses.extend(parent_clauses)
            params.extend(parent_params)

        return clauses, params

    # ── Dolt time-travel queries ──

    def query_participants_as_of(
        self,
        ref: str,
        fields: list[str],
        *,
        order_by: str | None = None,
    ) -> list[tuple]:
        """Query the participants table as it existed at a specific Dolt ref.

        Args:
            ref: A Dolt ref — commit hash, branch name, tag, or relative
                ref like ``"main~3"``.
            fields: Column names to select.
            order_by: Optional column name to sort by.

        Returns:
            List of tuples, one per row.
        """
        self._validate_columns(fields, context="query_participants_as_of fields")
        if order_by:
            self._validate_columns([order_by], context="query_participants_as_of order_by")
        cols = sql.SQL(", ").join(sql.Identifier(f) for f in fields)
        query = sql.SQL("SELECT {} FROM participants AS OF %s").format(cols)
        if order_by:
            query = query + sql.SQL(" ORDER BY {}").format(sql.Identifier(order_by))
        return self._conn.execute(query, (ref,)).fetchall()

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
        self._validate_columns([group_by], context="count_participants_as_of group_by")
        col = sql.Identifier(group_by)
        return self._conn.execute(
            sql.SQL("SELECT {}, COUNT(*) FROM participants AS OF %s GROUP BY {}").format(col, col),
            (ref,),
        ).fetchall()

    # ── Dolt server info ──

    def server_version(self) -> dict[str, str]:
        """Return DoltgreSQL and Postgres wire-protocol version strings.

        Returns:
            Dict with ``"dolt"`` (e.g. ``"1.35.6"``) and ``"postgres"``
            (the Postgres wire-protocol version string).
        """
        pg_row = self._conn.execute("SELECT version()").fetchone()
        pg_version = pg_row[0] if pg_row else "unknown"

        dolt_row = self._conn.execute("SELECT dolt_version()").fetchone()
        dolt_version = dolt_row[0] if dolt_row else "unknown"

        return {"dolt": dolt_version, "postgres": pg_version}

    # ── Dolt versioning ──

    def dolt_commit(self, message: str) -> str:
        """Create a Dolt commit snapshotting all current changes.

        Returns the commit hash.
        """
        row = self._conn.execute("SELECT dolt_commit('-Am', %s)", (message,)).fetchone()
        if row is None:
            msg = "dolt_commit returned no result"
            raise RuntimeError(msg)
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
        if table not in self._valid_tables:
            msg = f"Invalid table name: {table!r}. Must be one of {sorted(self._valid_tables)}"
            raise ValueError(msg)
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
