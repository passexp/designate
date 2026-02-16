"""Abstract base class for model artifact storage."""

from __future__ import annotations

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """Interface for storing and retrieving serialized model artifacts."""

    @abstractmethod
    def save_model(self, version: str, data: bytes) -> None:
        """Save a serialized model artifact.

        Args:
            version: Version identifier for this model snapshot.
            data: Serialized model bytes.
        """

    @abstractmethod
    def load_model(self, version: str) -> bytes:
        """Load a serialized model artifact.

        Args:
            version: Version identifier to load.

        Returns:
            Serialized model bytes.

        Raises:
            KeyError: If the version does not exist.
        """

    @abstractmethod
    def get_latest_version(self) -> str | None:
        """Return the most recent version identifier, or None if empty."""

    @abstractmethod
    def list_versions(self) -> list[str]:
        """Return all stored version identifiers, sorted oldest to newest."""
