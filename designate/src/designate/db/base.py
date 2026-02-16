"""Abstract base class for database operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any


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
    """

    # ── Participant CRUD ──

    @abstractmethod
    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Insert or update a participant record.

        ``fields`` is a flat dict whose keys correspond to database columns
        (e.g. ``raw_data``, ``processed_data``, ``treatment``, ``response``,
        ``response_time``).  Only the provided keys are written; existing
        values for other columns are preserved on update.
        """

    @abstractmethod
    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        """Retrieve specific fields for a participant.

        Returns ``None`` if the participant does not exist.
        """

    @abstractmethod
    def query_participants(
        self,
        fields: list[str],
        where: dict[str, Any] | None = None,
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

    @abstractmethod
    def count_participants(self, where: dict[str, Any] | None = None) -> int:
        """Count participants matching the given predicates."""

    # ── Model checkpoints ──

    @abstractmethod
    def insert_checkpoint(self, version_time: datetime) -> None:
        """Record a new model version checkpoint."""

    @abstractmethod
    def get_latest_checkpoint(self) -> datetime | None:
        """Return the most recent checkpoint timestamp, or ``None`` if empty."""

    # ── Utility ──

    @abstractmethod
    def health_check(self) -> bool:
        """Test database connectivity.  Returns ``True`` if healthy."""
