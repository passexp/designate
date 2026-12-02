"""Database backends for participant records and model versions."""

from designate.db.base import (
    DatabaseBackend,
    ModelVersion,
    ObservationWrite,
    Predicate,
    ResponseAlreadyRecordedError,
    VersionKind,
)
from designate.db.sqlite import SQLiteBackend

__all__ = [
    "DatabaseBackend",
    "DoltBackend",
    "ModelVersion",
    "ObservationWrite",
    "PostgresBackend",
    "Predicate",
    "ResponseAlreadyRecordedError",
    "SQLiteBackend",
    "VersionKind",
    "connect_db",
]


def connect_db(url: str) -> DatabaseBackend:
    """Create a database backend from a connection URL.

    * ``sqlite:///relative/path.db`` and ``sqlite:////absolute/path.db``
      (three slashes are relative, four absolute, as in SQLAlchemy);
      ``sqlite://`` or ``sqlite:///:memory:`` is in-memory.
    * ``postgresql://...`` / ``postgres://...``
    * ``dolt://...`` — a DoltgreSQL server, addressed like PostgreSQL.
    """
    if url.startswith("sqlite:"):
        path = url.removeprefix("sqlite://").removeprefix("/")
        return SQLiteBackend(path or ":memory:")

    if url.startswith("dolt://"):
        from designate.db.dolt import DoltBackend

        return DoltBackend(url.replace("dolt://", "postgresql://", 1))

    from designate.db.postgres import PostgresBackend

    return PostgresBackend(url)


def __getattr__(name: str):
    if name == "PostgresBackend":
        from designate.db.postgres import PostgresBackend

        return PostgresBackend
    if name == "DoltBackend":
        from designate.db.dolt import DoltBackend

        return DoltBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
