"""Abstract base class for database operations."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol


class DBConnection(Protocol):
    """Minimal interface for database connections used by DatabaseBackend.

    Intentionally loose to accommodate sqlite3.Connection and
    psycopg.Connection, which have different ``execute`` signatures.
    """

    def execute(self, *args: Any, **kwargs: Any) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


class Predicate(StrEnum):
    """Named predicates for participant queries."""

    RESPONSE_IS_NOT_NULL = "response_is_not_null"
    RESPONSE_TIME_BEFORE = "response_time_before"
    RESPONSE_TIME_AFTER = "response_time_after"
    CREATED_BEFORE = "created_before"
    CREATED_AFTER = "created_after"
    MODEL_VERSION_EQUALS = "model_version_equals"
    TREATMENT_IS_NOT_NULL = "treatment_is_not_null"


class ObservationPredicate(StrEnum):
    """Named predicates for observation queries."""

    RECORDED_BEFORE = "recorded_before"
    RECORDED_AFTER = "recorded_after"


# Columns that store JSON data (serialized as TEXT in SQLite, JSONB in Postgres)
JSON_COLUMNS = frozenset({"raw_data", "processed_data", "assignment_probs"})

# Valid column names in the participants table.  All user-provided column
# references are validated against this whitelist to prevent SQL injection.
VALID_COLUMNS = frozenset(
    {
        "participant_id",
        "raw_data",
        "processed_data",
        "treatment",
        "assignment_probs",
        "model_version",
        "response",
        "created_at",
        "response_time",
    }
)

OBSERVATION_COLUMNS = frozenset(
    {
        "participant_id",
        "observation_id",
        "response",
        "recorded_at",
    }
)
OBSERVATION_JOIN_COLUMNS = OBSERVATION_COLUMNS | frozenset({"processed_data", "treatment"})
OBSERVATION_JSON_COLUMNS = frozenset({"response", "processed_data"})


@dataclass(frozen=True, slots=True)
class Dialect:
    """SQL dialect differences between backends.

    Attributes:
        placeholder: Parameter placeholder (``"?"`` for SQLite, ``"%s"`` for Postgres).
        json_placeholder: Placeholder for JSON columns (``"?"`` for SQLite,
            ``"%s::jsonb"`` for Postgres).
        serialize_datetime: Whether datetimes must be converted to ISO strings
            before binding (SQLite) vs passed as native objects (Postgres).
        deserialize_json: Whether JSON columns in result rows need explicit
            ``json.loads`` (SQLite TEXT) vs auto-deserialized (Postgres JSONB).
        deserialize_datetime: Whether datetime columns in result rows need
            ``datetime.fromisoformat`` (SQLite TEXT) vs are already datetime
            objects (Postgres TIMESTAMPTZ).
        row_key_access: Whether result rows support key access (``row[field]``)
            vs positional-only (``row[index]``).
        use_excluded: Whether ``ON CONFLICT ... DO UPDATE`` can reference columns
            via the ``EXCLUDED`` pseudo-table (SQLite, Postgres) or must repeat
            parameter placeholders (DoltgreSQL).
    """

    placeholder: str
    json_placeholder: str
    serialize_datetime: bool
    deserialize_json: bool
    deserialize_datetime: bool
    row_key_access: bool
    use_excluded: bool = True


class DatabaseBackend(ABC):
    """Minimal database operations for experimental design.

    The ``where`` parameter on query/count methods accepts a dict of named
    predicates.  Supported predicates:

    - ``response_is_not_null: True`` — participant has a recorded response.
    - ``response_time_before: datetime`` — response recorded before the given time.
    - ``response_time_after: datetime`` — response recorded after the given time.
    - ``created_before: datetime`` — participant created before the given time.
    - ``created_after: datetime`` — participant created after the given time.

    Each backend maps these to its native query language.

    Subclasses must set ``_dialect`` and ``_conn`` before calling any of the
    concrete methods defined here.
    """

    _dialect: Dialect
    _conn: DBConnection
    _valid_columns: frozenset[str] = VALID_COLUMNS

    # ── Column validation ──

    def _validate_columns(self, columns: list[str] | tuple[str, ...], *, context: str) -> None:
        """Raise ValueError if any column name is not in the whitelist."""
        invalid = set(columns) - self._valid_columns
        if invalid:
            msg = f"Invalid column name(s) in {context}: {invalid}"
            raise ValueError(msg)

    def _validate_observation_columns(
        self,
        columns: list[str] | tuple[str, ...],
        *,
        context: str,
    ) -> None:
        """Raise ValueError for columns outside the observation join contract."""
        invalid = set(columns) - OBSERVATION_JOIN_COLUMNS
        if invalid:
            msg = f"Invalid column name(s) in {context}: {invalid}"
            raise ValueError(msg)

    # ── Participant CRUD ──

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Insert or update a participant record.

        ``fields`` is a flat dict whose keys correspond to database columns
        (e.g. ``raw_data``, ``processed_data``, ``treatment``, ``response``,
        ``response_time``).  Only the provided keys are written; existing
        values for other columns are preserved on update.
        """
        d = self._dialect
        self._validate_columns(list(fields.keys()), context="upsert_participant fields")
        cols = ["participant_id"]
        placeholders = [d.placeholder]
        vals: list[Any] = [participant_id]

        for col, val in fields.items():
            cols.append(col)
            if col in JSON_COLUMNS:
                placeholders.append(d.json_placeholder)
                vals.append(json.dumps(val))
            else:
                placeholders.append(d.placeholder)
                vals.append(val)

        col_names = ", ".join(cols)
        placeholder_str = ", ".join(placeholders)
        update_cols = [c for c in cols if c != "participant_id"]

        if d.use_excluded:
            updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
            all_vals = vals
        else:
            update_parts: list[str] = []
            extra_vals: list[Any] = []
            for c in update_cols:
                idx = cols.index(c)
                update_parts.append(f"{c} = {placeholders[idx]}")
                extra_vals.append(vals[idx])
            updates = ", ".join(update_parts)
            all_vals = vals + extra_vals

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
            all_vals = vals
        self._conn.execute(sql, all_vals)
        self._commit()

    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        """Retrieve specific fields for a participant.

        Returns ``None`` if the participant does not exist.
        """
        self._validate_columns(fields, context="get_participant fields")
        col_expr = ", ".join(fields)
        ph = self._dialect.placeholder
        row = self._conn.execute(
            f"SELECT {col_expr} FROM participants WHERE participant_id = {ph}",  # noqa: S608
            (participant_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row, fields)

    def query_participants(
        self,
        fields: list[str],
        where: dict[Predicate, Any] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query participants matching the given predicates.

        Args:
            fields: Column names to return.
            where: Named-predicate filter dict (see class docstring).
            order_by: Column name to sort by.
            limit: Maximum number of rows to return.
        """
        self._validate_columns(fields, context="query_participants fields")
        if order_by:
            self._validate_columns([order_by], context="query_participants order_by")
        col_expr = ", ".join(fields)
        sql = f"SELECT {col_expr} FROM participants"  # noqa: S608
        params: list[Any] = []

        if where:
            clauses, params = self._build_where(where)
            sql += " WHERE " + " AND ".join(clauses)

        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit is not None:
            sql += f" LIMIT {self._dialect.placeholder}"
            params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r, fields) for r in rows]

    def count_participants(self, where: dict[Predicate, Any] | None = None) -> int:
        """Count participants matching the given predicates."""
        sql = "SELECT COUNT(*) FROM participants"
        params: list[Any] = []

        if where:
            clauses, params = self._build_where(where)
            sql += " WHERE " + " AND ".join(clauses)

        row = self._conn.execute(sql, params).fetchone()
        return row[0]

    # ── Observation CRUD ──

    def upsert_observation(
        self,
        participant_id: str,
        observation_id: str,
        response: Any,
        recorded_at: datetime,
    ) -> None:
        """Insert or replace one independently identified observation.

        Idempotency and revision detection are handled by the service layer.
        This method persists the already validated latest value. ``recorded_at``
        is the time the independent observation was first stored; revisions
        replace the response while preserving that time so monitoring thresholds
        count each observation unit once.
        """
        d = self._dialect
        timestamp = _canonical_utc(recorded_at)
        response_value = json.dumps(response, sort_keys=True, separators=(",", ":"))
        values: list[Any] = [participant_id, observation_id, response_value, timestamp]
        placeholders = [
            d.placeholder,
            d.placeholder,
            d.json_placeholder,
            d.placeholder,
        ]
        if d.use_excluded:
            updates = "response = EXCLUDED.response"
            all_values = values
        else:
            updates = f"response = {d.json_placeholder}"
            all_values = values + [response_value]
        sql = (
            "INSERT INTO observations "
            "(participant_id, observation_id, response, recorded_at) "
            f"VALUES ({', '.join(placeholders)}) "
            f"ON CONFLICT (participant_id, observation_id) DO UPDATE SET {updates}"
        )
        self._conn.execute(sql, all_values)
        self._commit()

    def get_observation(
        self,
        participant_id: str,
        observation_id: str,
        fields: list[str],
    ) -> dict[str, Any] | None:
        """Retrieve fields for one participant observation."""
        self._validate_observation_columns(fields, context="get_observation fields")
        expressions = self._observation_select_expressions(fields)
        ph = self._dialect.placeholder
        row = self._conn.execute(
            "SELECT " + ", ".join(expressions) + " FROM observations AS o "
            "JOIN participants AS p ON p.participant_id = o.participant_id "
            f"WHERE o.participant_id = {ph} AND o.observation_id = {ph}",
            (participant_id, observation_id),
        ).fetchone()
        if row is None:
            return None
        return self._observation_row_to_dict(row, fields)

    def query_observations(
        self,
        fields: list[str],
        where: dict[ObservationPredicate, Any] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query independent observations joined to participant assignments."""
        self._validate_observation_columns(fields, context="query_observations fields")
        if order_by:
            self._validate_observation_columns(
                [order_by],
                context="query_observations order_by",
            )
        expressions = self._observation_select_expressions(fields)
        sql = (
            "SELECT " + ", ".join(expressions) + " FROM observations AS o "
            "JOIN participants AS p ON p.participant_id = o.participant_id"
        )
        params: list[Any] = []
        if where:
            clauses, params = self._build_observation_where(where)
            sql += " WHERE " + " AND ".join(clauses)
        if order_by:
            owner = "p" if order_by in {"processed_data", "treatment"} else "o"
            sql += f" ORDER BY {owner}.{order_by}"
        if limit is not None:
            sql += f" LIMIT {self._dialect.placeholder}"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [self._observation_row_to_dict(row, fields) for row in rows]

    def count_observations(
        self,
        where: dict[ObservationPredicate, Any] | None = None,
    ) -> int:
        """Count independently stored observations."""
        sql = "SELECT COUNT(*) FROM observations AS o"
        params: list[Any] = []
        if where:
            clauses, params = self._build_observation_where(where)
            sql += " WHERE " + " AND ".join(clauses)
        row = self._conn.execute(sql, params).fetchone()
        return row[0]

    def count_participant_observations(self, participant_id: str) -> int:
        """Count independently stored observations for one participant."""
        row = self._conn.execute(
            f"SELECT COUNT(*) FROM observations WHERE participant_id = {self._dialect.placeholder}",
            (participant_id,),
        ).fetchone()
        return row[0]

    # ── Model checkpoints ──

    def insert_checkpoint(self, version_time: datetime) -> None:
        """Record a new model version checkpoint."""
        d = self._dialect
        bound = version_time.isoformat() if d.serialize_datetime else version_time
        self._conn.execute(
            f"INSERT INTO model_checkpoints (version_time) VALUES ({d.placeholder})",
            (bound,),
        )
        self._commit()

    def get_latest_checkpoint(self) -> datetime | None:
        """Return the most recent checkpoint timestamp, or ``None`` if empty."""
        row = self._conn.execute(
            "SELECT version_time FROM model_checkpoints ORDER BY version_time DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        val = row[0]
        return datetime.fromisoformat(val) if self._dialect.deserialize_datetime else val

    # ── Utility ──

    @abstractmethod
    def health_check(self) -> bool:
        """Test database connectivity.  Returns ``True`` if healthy."""

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ── Internal helpers ──

    def _commit(self) -> None:
        """Commit the current transaction.  Override for autocommit backends."""
        self._conn.commit()

    def _build_where(self, predicates: dict[Predicate, Any]) -> tuple[list[str], list[Any]]:
        """Map named predicates to SQL WHERE clauses."""
        d = self._dialect
        clauses: list[str] = []
        params: list[Any] = []

        for key, value in predicates.items():
            if key == Predicate.RESPONSE_IS_NOT_NULL and value:
                clauses.append("response IS NOT NULL")
            elif key == Predicate.TREATMENT_IS_NOT_NULL and value:
                clauses.append("treatment IS NOT NULL")
            elif key in _PREDICATE_COLUMNS:
                clauses.append(f"{_PREDICATE_COLUMNS[key]} {d.placeholder}")
                bound = (
                    value.isoformat()
                    if d.serialize_datetime and isinstance(value, datetime)
                    else value
                )
                params.append(bound)
            else:
                msg = f"Unknown predicate: {key}"
                raise ValueError(msg)

        return clauses, params

    def _build_observation_where(
        self,
        predicates: dict[ObservationPredicate, Any],
    ) -> tuple[list[str], list[Any]]:
        """Map observation timestamp predicates to canonical TEXT comparisons."""
        clauses: list[str] = []
        params: list[Any] = []
        mapping = {
            ObservationPredicate.RECORDED_BEFORE: "o.recorded_at <",
            ObservationPredicate.RECORDED_AFTER: "o.recorded_at >",
        }
        for key, value in predicates.items():
            fragment = mapping.get(key)
            if fragment is None:
                msg = f"Unknown observation predicate: {key}"
                raise ValueError(msg)
            if not isinstance(value, datetime):
                msg = f"Observation timestamp predicate {key} requires a datetime"
                raise TypeError(msg)
            clauses.append(f"{fragment} {self._dialect.placeholder}")
            params.append(_canonical_utc(value))
        return clauses, params

    def _observation_select_expressions(self, fields: list[str]) -> list[str]:
        expressions: list[str] = []
        for field in fields:
            owner = "p" if field in {"processed_data", "treatment"} else "o"
            expressions.append(f"{owner}.{field}")
        return expressions

    def _observation_row_to_dict(self, row: Any, fields: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for index, field in enumerate(fields):
            value = row[field] if self._dialect.row_key_access else row[index]
            if (
                self._dialect.deserialize_json
                and field in OBSERVATION_JSON_COLUMNS
                and isinstance(value, str)
            ):
                value = json.loads(value)
            if field == "recorded_at" and isinstance(value, str):
                value = datetime.fromisoformat(value)
            result[field] = value
        return result

    def _row_to_dict(self, row: Any, fields: list[str]) -> dict[str, Any]:
        """Convert a database row to a dict, deserializing JSON columns if needed."""
        if self._dialect.row_key_access:
            result: dict[str, Any] = {}
            for field in fields:
                val = row[field]
                if (
                    self._dialect.deserialize_json
                    and field in JSON_COLUMNS
                    and isinstance(val, str)
                ):
                    val = json.loads(val)
                result[field] = val
            return result
        # Positional row access (e.g. Postgres without RealDictCursor)
        result = {}
        for i, field in enumerate(fields):
            val = row[i]
            if self._dialect.deserialize_json and field in JSON_COLUMNS and isinstance(val, str):
                val = json.loads(val)
            result[field] = val
        return result


# Mapping from predicate name → "column operator" fragment
_PREDICATE_COLUMNS: dict[Predicate, str] = {
    Predicate.RESPONSE_TIME_BEFORE: "response_time <",
    Predicate.RESPONSE_TIME_AFTER: "response_time >",
    Predicate.CREATED_BEFORE: "created_at <",
    Predicate.CREATED_AFTER: "created_at >",
    Predicate.MODEL_VERSION_EQUALS: "model_version =",
}


def _canonical_utc(value: datetime) -> str:
    """Serialize an aware datetime into a lexically sortable UTC string."""
    if value.tzinfo is None:
        raise ValueError("Observation timestamps must be timezone-aware")
    return value.astimezone(UTC).isoformat()
