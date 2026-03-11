"""Database backends for participant and checkpoint storage."""

from designate.db.base import DatabaseBackend, Dialect
from designate.db.sqlite import SQLiteBackend

__all__ = ["DatabaseBackend", "Dialect", "DoltBackend", "PostgresBackend", "SQLiteBackend"]


def __getattr__(name: str):
    if name == "PostgresBackend":
        from designate.db.postgres import PostgresBackend

        return PostgresBackend
    if name == "DoltBackend":
        from designate.db.dolt import DoltBackend

        return DoltBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
