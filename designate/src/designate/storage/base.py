"""Model artifact storage.

Storage holds only serialized model blobs, keyed by version string.  Which
versions exist, and which is current, is recorded in the database's
``model_versions`` table; a blob without a version row is an orphan left
by an interrupted update and is never loaded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """Save and load serialized model blobs by version."""

    @abstractmethod
    def save_model(self, version: str, data: bytes) -> None:
        """Store *data* under *version* (atomically: readers never see a partial blob)."""

    @abstractmethod
    def load_model(self, version: str) -> bytes:
        """Return the blob stored under *version*.

        Raises:
            KeyError: If no blob exists for *version*.
        """
