"""In-memory storage backend for model artifacts."""

from __future__ import annotations

from designate.storage.base import StorageBackend


class MemoryStorage(StorageBackend):
    """Keep model blobs in a dict (notebooks, scripts, tests)."""

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}

    def save_model(self, version: str, data: bytes) -> None:
        self._store[version] = data

    def load_model(self, version: str) -> bytes:
        if version not in self._store:
            raise KeyError(version)
        return self._store[version]
