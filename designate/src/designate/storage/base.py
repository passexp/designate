"""Abstract base class for model artifact storage."""

from __future__ import annotations

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """Interface for storing and retrieving serialized model artifacts.

    The primary interface stores model blobs (``save_model`` / ``load_model``).
    Backends may optionally store auxiliary artifacts like normalizer pipelines
    via ``save_normalizer`` / ``load_normalizer``.
    """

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

    def save_normalizer(self, version: str, data: bytes) -> None:
        """Save a serialized normalizer pipeline alongside a model version.

        Args:
            version: Version identifier (should match a model version).
            data: Serialized normalizer bytes (typically JSON).
        """
        raise NotImplementedError

    def load_normalizer(self, version: str) -> bytes:
        """Load a serialized normalizer pipeline for a model version.

        Args:
            version: Version identifier to load.

        Returns:
            Serialized normalizer bytes.

        Raises:
            KeyError: If the version or normalizer does not exist.
        """
        raise NotImplementedError
