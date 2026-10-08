"""The participant and model-version store shared by every backend.

All SQL lives here.  Backends differ only in their connection, parameter
placeholder, column types in the DDL and (for DoltgreSQL) how an upsert
names its new values; they set those on the class and inherit the rest.

Storage conventions, identical in every backend:

* Timestamps are integer UTC microseconds since the epoch, set by the
  server process.  Callers read and write aware ``datetime`` objects.
* JSON columns (``raw_data``, ``processed_data``, ``assignment_probs``,
  ``response``, ``preprocessor``) are TEXT holding JSON.
* ``participants.trained_version`` names the first model version whose
  training included the participant's response; ``NULL`` means not yet
  used.  Incremental updates consume exactly the untrained responses and
  stamp them in the same transaction that records the new version, so a
  response is applied once regardless of timing.
* ``observations`` holds the independently keyed outcomes of
  observation-stream models, one row per ``(participant_id,
  observation_id)``.  ``recorded_at`` is when the key was first stored and
  ``trained_version`` works as for participants; a revision replaces only
  the response, so it is never counted as a new unit.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar


class Predicate(StrEnum):
    """Named filters for participant queries."""

    ASSIGNED = "assigned"  # treatment IS NOT NULL
    RESPONDED = "responded"  # response IS NOT NULL
    UNTRAINED = "untrained"  # trained_version IS NULL


class VersionKind(StrEnum):
    """How a model version was produced."""

    INITIAL = "initial"  # the prior, before any data
    FULL = "full"  # rebuilt from every relevant participant
    INCREMENTAL = "incremental"  # previous version plus new responses


@dataclass(frozen=True)
class ModelVersion:
    """A row of ``model_versions``.

    Attributes:
        version: Version identifier (also the model blob's storage key).
        version_time: When the version was created (UTC).
        kind: How it was produced.
        n_responses: Total responses the model had learned from.
        preprocessor: JSON of the preprocessor state, if saved.
    """

    version: str
    version_time: datetime
    kind: VersionKind
    n_responses: int
    preprocessor: str | None = None


class ResponseAlreadyRecordedError(ValueError):
    """A response was submitted for a participant that already has one."""


@dataclass(frozen=True)
class ObservationWrite:
    """What :meth:`DatabaseBackend.upsert_observations` did with each observation."""

    created: int = 0
    updated: int = 0
    unchanged: int = 0


JSON_COLUMNS = frozenset({"raw_data", "processed_data", "assignment_probs", "response"})
TIME_COLUMNS = frozenset({"created_at", "response_time"})
PARTICIPANT_COLUMNS = frozenset(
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
        "trained_version",
    }
)
OBSERVATION_COLUMNS = {
    "participant_id": "o.participant_id",
    "observation_id": "o.observation_id",
    "response": "o.response",
    "recorded_at": "o.recorded_at",
    "trained_version": "o.trained_version",
    "processed_data": "p.processed_data",
    "treatment": "p.treatment",
    "assignment_probs": "p.assignment_probs",
}
_OBSERVATION_TIME_COLUMNS = frozenset({"recorded_at"})
_PREDICATES = {
    Predicate.ASSIGNED: "treatment IS NOT NULL",
    Predicate.RESPONDED: "response IS NOT NULL",
    Predicate.UNTRAINED: "trained_version IS NULL",
}


def to_micros(t: datetime) -> int:
    """UTC microseconds since the epoch for an aware datetime."""
    if t.tzinfo is None:
        msg = f"Naive datetime {t!r}; timestamps must be timezone-aware"
        raise ValueError(msg)
    delta = t.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def from_micros(us: int | None) -> datetime | None:
    """Inverse of :func:`to_micros` (``None`` passes through)."""
    if us is None:
        return None
    return datetime.fromtimestamp(us // 1_000_000, tz=UTC).replace(microsecond=us % 1_000_000)


def now() -> datetime:
    """The current UTC time (the only clock used for stored timestamps)."""
    return datetime.now(UTC)


class DatabaseBackend:
    """Participant records and model versions.

    Subclasses provide ``_connect()`` and set ``placeholder``, ``_ddl`` and
    ``use_excluded``.  One connection is shared behind a lock, so a backend
    may be used from several threads.
    """

    placeholder: ClassVar[str] = "?"
    use_excluded: ClassVar[bool] = True
    _ddl: ClassVar[Sequence[str]] = ()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn = self._connect()
        try:
            with self._transaction():
                for statement in self._ddl:
                    self._conn.execute(statement)
        finally:
            self._check_schema()

    # ── Backend hooks ────────────────────────────────────────────────

    def _connect(self) -> Any:
        raise NotImplementedError

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Run the block in one transaction (commit on success, roll back on error)."""
        with self._lock:
            try:
                yield
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        return self._conn.execute(sql.replace("?", self.placeholder), tuple(params))

    def _check_schema(self) -> None:
        try:
            self._execute("SELECT trained_version FROM participants WHERE 1 = 0").fetchall()
            self._execute("SELECT n_responses FROM model_versions WHERE 1 = 0").fetchall()
            self._execute("SELECT trained_version FROM observations WHERE 1 = 0").fetchall()
        except Exception as exc:
            msg = (
                "This database was created by an older version of designate and is not "
                "compatible; start from a new database"
            )
            raise RuntimeError(msg) from exc

    # ── Participants ─────────────────────────────────────────────────

    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Create or update a participant, writing only the given columns.

        ``created_at`` is set to the current time on insert unless given.
        """
        cols = list(fields)
        _validate(cols)
        insert = {"created_at": now(), **fields}
        insert_cols = ["participant_id", *insert]
        values = [participant_id, *(_encode(c, v) for c, v in insert.items())]
        marks = ", ".join("?" for _ in insert_cols)
        sql = f"INSERT INTO participants ({', '.join(insert_cols)}) VALUES ({marks})"  # noqa: S608
        params = list(values)
        if cols:
            if self.use_excluded:
                updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols)
            else:
                updates = ", ".join(f"{c} = ?" for c in cols)
                params += [_encode(c, fields[c]) for c in cols]
            sql += f" ON CONFLICT (participant_id) DO UPDATE SET {updates}"
        else:
            sql += " ON CONFLICT (participant_id) DO NOTHING"
        with self._transaction():
            self._execute(sql, params)

    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        """Selected columns of one participant, or ``None`` if absent."""
        _validate(fields)
        with self._lock:
            row = self._execute(
                f"SELECT {', '.join(fields)} FROM participants WHERE participant_id = ?",  # noqa: S608
                (participant_id,),
            ).fetchone()
        return None if row is None else _decode_row(fields, row)

    def query_participants(
        self,
        fields: list[str],
        where: Sequence[Predicate] = (),
        order_by: str | None = None,
    ) -> list[dict[str, Any]]:
        """Selected columns of all participants matching every predicate."""
        _validate(fields)
        sql = f"SELECT {', '.join(fields)} FROM participants" + _where(where)  # noqa: S608
        if order_by:
            _validate([order_by])
            sql += f" ORDER BY {order_by}, participant_id"
        with self._lock:
            rows = self._execute(sql).fetchall()
        return [_decode_row(fields, r) for r in rows]

    def count_participants(self, where: Sequence[Predicate] = ()) -> int:
        """Number of participants matching every predicate."""
        with self._lock:
            return int(
                self._execute("SELECT COUNT(*) FROM participants" + _where(where)).fetchone()[0]
            )

    def record_response(self, participant_id: str, response: Any) -> datetime:
        """Store a participant's response, stamped with the current time.

        Returns:
            The recorded ``response_time``.

        Raises:
            KeyError: If the participant does not exist or has no treatment.
            ResponseAlreadyRecordedError: If a response is already stored.
        """
        if response is None:
            msg = "response must not be None"
            raise ValueError(msg)
        t = now()
        with self._transaction():
            cur = self._execute(
                "UPDATE participants SET response = ?, response_time = ? "
                "WHERE participant_id = ? AND treatment IS NOT NULL AND response IS NULL",
                (json.dumps(response), to_micros(t), participant_id),
            )
            if cur.rowcount == 1:
                return t
            row = self._execute(
                "SELECT treatment, response FROM participants WHERE participant_id = ?",
                (participant_id,),
            ).fetchone()
        if row is None or row[0] is None:
            msg = f"Participant {participant_id!r} has not been assigned"
            raise KeyError(msg)
        msg = f"Participant {participant_id!r} already has a response"
        raise ResponseAlreadyRecordedError(msg)

    def count_assigned(self, model_version: str) -> int:
        """Number of participants assigned by *model_version*."""
        with self._lock:
            row = self._execute(
                "SELECT COUNT(*) FROM participants "
                "WHERE treatment IS NOT NULL AND model_version = ?",
                (model_version,),
            ).fetchone()
        return int(row[0])

    def replace_response(self, participant_id: str, response: Any) -> None:
        """Overwrite a participant's response (stamping ``response_time`` only if unset).

        For observation-stream models, whose complete response is a summary
        of revisable observations.  Ordinary responses use
        :meth:`record_response`, which never overwrites.

        Raises:
            KeyError: If the participant does not exist or has no treatment.
        """
        if response is None:
            msg = "response must not be None"
            raise ValueError(msg)
        with self._transaction():
            cur = self._execute(
                "UPDATE participants SET response = ?, "
                "response_time = COALESCE(response_time, ?) "
                "WHERE participant_id = ? AND treatment IS NOT NULL",
                (json.dumps(response), to_micros(now()), participant_id),
            )
            if cur.rowcount != 1:
                msg = f"Participant {participant_id!r} has not been assigned"
                raise KeyError(msg)

    # ── Observations ─────────────────────────────────────────────────

    def upsert_observations(
        self, participant_id: str, observations: Sequence[tuple[str, Any]]
    ) -> ObservationWrite:
        """Store ``(observation_id, response)`` pairs for a participant, atomically.

        A new key is stamped with the current time.  Resubmitting the stored
        value is a no-op; a different value replaces the response but keeps
        ``recorded_at`` and ``trained_version``, so a revision is not a new
        unit for the update thresholds.  Callers validate the observations
        against the participant's treatment first.
        """
        t = to_micros(now())
        created = updated = unchanged = 0
        with self._transaction():
            for observation_id, response in observations:
                if response is None:
                    msg = "response must not be None"
                    raise ValueError(msg)
                encoded = _canonical_json(response)
                row = self._execute(
                    "SELECT response FROM observations "
                    "WHERE participant_id = ? AND observation_id = ?",
                    (participant_id, observation_id),
                ).fetchone()
                if row is None:
                    self._execute(
                        "INSERT INTO observations "
                        "(participant_id, observation_id, response, recorded_at) "
                        "VALUES (?, ?, ?, ?)",
                        (participant_id, observation_id, encoded, t),
                    )
                    created += 1
                elif _canonical_json(json.loads(row[0])) == encoded:
                    unchanged += 1
                else:
                    self._execute(
                        "UPDATE observations SET response = ? "
                        "WHERE participant_id = ? AND observation_id = ?",
                        (encoded, participant_id, observation_id),
                    )
                    updated += 1
        return ObservationWrite(created, updated, unchanged)

    def query_observations(
        self, fields: list[str], *, untrained: bool = False
    ) -> list[dict[str, Any]]:
        """Selected columns of every observation joined to its participant.

        *fields* may name any observation column and the participant's
        ``processed_data``, ``treatment`` and ``assignment_probs``.  Rows are
        in ``recorded_at`` order (ties by participant and observation id).
        """
        invalid = set(fields) - set(OBSERVATION_COLUMNS)
        if invalid:
            msg = f"Invalid observation column name(s): {sorted(invalid)}"
            raise ValueError(msg)
        sql = (
            f"SELECT {', '.join(OBSERVATION_COLUMNS[f] for f in fields)} "  # noqa: S608
            "FROM observations AS o JOIN participants AS p ON p.participant_id = o.participant_id"
        )
        if untrained:
            sql += " WHERE o.trained_version IS NULL"
        sql += " ORDER BY o.recorded_at, o.participant_id, o.observation_id"
        with self._lock:
            rows = self._execute(sql).fetchall()
        return [_decode_row(fields, r, _OBSERVATION_TIME_COLUMNS) for r in rows]

    def count_observations(self, *, untrained: bool = False) -> int:
        """Number of stored observations (only those no version used, if *untrained*)."""
        sql = "SELECT COUNT(*) FROM observations"
        if untrained:
            sql += " WHERE trained_version IS NULL"
        with self._lock:
            return int(self._execute(sql).fetchone()[0])

    def has_observations(self, participant_id: str) -> bool:
        """``True`` if any observation is stored for *participant_id*."""
        with self._lock:
            row = self._execute(
                "SELECT 1 FROM observations WHERE participant_id = ? LIMIT 1", (participant_id,)
            ).fetchone()
        return row is not None

    # ── Model versions ───────────────────────────────────────────────

    def insert_version(
        self,
        version: ModelVersion,
        trained_participants: Sequence[str] = (),
        trained_observations: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Record a model version and stamp the participants it newly learned from.

        Both happen in one transaction; the version row is the commit point
        for a model whose blob has already been written to storage.
        *trained_observations* are ``(participant_id, observation_id)`` keys
        stamped the same way.
        """
        with self._transaction():
            self._execute(
                "INSERT INTO model_versions "
                "(version, version_time, kind, n_responses, preprocessor) VALUES (?, ?, ?, ?, ?)",
                (
                    version.version,
                    to_micros(version.version_time),
                    str(version.kind),
                    version.n_responses,
                    version.preprocessor,
                ),
            )
            for pid in trained_participants:
                self._execute(
                    "UPDATE participants SET trained_version = ? "
                    "WHERE participant_id = ? AND trained_version IS NULL",
                    (version.version, pid),
                )
            for pid, observation_id in trained_observations:
                self._execute(
                    "UPDATE observations SET trained_version = ? "
                    "WHERE participant_id = ? AND observation_id = ? AND trained_version IS NULL",
                    (version.version, pid, observation_id),
                )
        self._after_version(version)

    def _after_version(self, version: ModelVersion) -> None:
        """Hook run after a version is committed (DoltgreSQL commits a snapshot)."""

    def set_preprocessor(self, version: str, preprocessor: str) -> None:
        """Replace the preprocessor snapshot stored with *version*."""
        with self._transaction():
            self._execute(
                "UPDATE model_versions SET preprocessor = ? WHERE version = ?",
                (preprocessor, version),
            )

    def latest_version(self, kinds: Sequence[VersionKind] | None = None) -> ModelVersion | None:
        """The most recent version (optionally of the given kinds), or ``None``."""
        sql = "SELECT version, version_time, kind, n_responses, preprocessor FROM model_versions"
        params: list[str] = []
        if kinds:
            sql += f" WHERE kind IN ({', '.join('?' for _ in kinds)})"
            params = [str(k) for k in kinds]
        sql += " ORDER BY version_time DESC, version DESC LIMIT 1"
        with self._lock:
            row = self._execute(sql, params).fetchone()
        return None if row is None else _version(row)

    def get_version(self, version: str) -> ModelVersion:
        """The row for *version*.

        Raises:
            KeyError: If it does not exist.
        """
        with self._lock:
            row = self._execute(
                "SELECT version, version_time, kind, n_responses, preprocessor "
                "FROM model_versions WHERE version = ?",
                (version,),
            ).fetchone()
        if row is None:
            raise KeyError(version)
        return _version(row)

    def list_versions(self) -> list[ModelVersion]:
        """All versions, oldest first."""
        with self._lock:
            rows = self._execute(
                "SELECT version, version_time, kind, n_responses, preprocessor "
                "FROM model_versions ORDER BY version_time, version"
            ).fetchall()
        return [_version(r) for r in rows]

    # ── Utility ──────────────────────────────────────────────────────

    def health_check(self) -> bool:
        """``True`` if the database answers a trivial query."""
        try:
            with self._lock:
                self._execute("SELECT 1").fetchone()
        except Exception:
            return False
        return True

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            self._conn.close()


# ── Helpers ──────────────────────────────────────────────────────────


def _validate(columns: Sequence[str]) -> None:
    invalid = set(columns) - PARTICIPANT_COLUMNS
    if invalid:
        msg = f"Invalid column name(s): {sorted(invalid)}"
        raise ValueError(msg)


def _where(predicates: Sequence[Predicate]) -> str:
    return " WHERE " + " AND ".join(_PREDICATES[p] for p in predicates) if predicates else ""


def _encode(column: str, value: Any) -> Any:
    if value is None:
        return None
    if column in JSON_COLUMNS:
        return json.dumps(value)
    if column in TIME_COLUMNS:
        return to_micros(value)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _decode_row(
    fields: Sequence[str], row: Any, time_columns: frozenset[str] = TIME_COLUMNS
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, field in enumerate(fields):
        value = row[i]
        if value is not None and field in JSON_COLUMNS:
            value = json.loads(value)
        elif field in time_columns:
            value = from_micros(value)
        out[field] = value
    return out


def _version(row: Any) -> ModelVersion:
    created = from_micros(row[1])
    assert created is not None
    return ModelVersion(
        version=row[0],
        version_time=created,
        kind=VersionKind(row[2]),
        n_responses=int(row[3]),
        preprocessor=row[4],
    )
