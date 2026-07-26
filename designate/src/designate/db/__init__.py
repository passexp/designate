"""Database backends for participant and checkpoint storage."""

from designate.db.base import DatabaseBackend, Dialect, ObservationPredicate, Predicate
from designate.db.sqlite import SQLiteBackend

__all__ = [
    "DatabaseBackend",
    "Dialect",
    "DoltBackend",
    "ObservationPredicate",
    "PostgresBackend",
    "Predicate",
    "SQLiteBackend",
    "connect_db",
]


def connect_db(url: str) -> DatabaseBackend:
    """Create a database backend from a connection URL.

    Supports ``sqlite:///path``, ``postgresql://...``, ``postgres://...``,
    and ``dolt://...`` (DoltgreSQL) URLs.

    Args:
        url: Database connection URL.

    Returns:
        A connected ``DatabaseBackend`` instance.
    """
    if url.startswith("sqlite"):
        path = url.split("://", 1)[1].lstrip("/")
        path = ":memory:" if not path else "/" + path
        return SQLiteBackend(path)

    if url.startswith("dolt://"):
        from designate.db.dolt import DoltBackend

        conninfo = url.replace("dolt://", "postgresql://", 1)
        return DoltBackend(conninfo)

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
