"""In-memory storage backend for model artifacts."""

from __future__ import annotations

from designate.storage.base import StorageBackend


class MemoryStorage(StorageBackend):
    """Store model artifacts in memory.

    Suitable for notebooks, scripts, and testing.  Data does not persist
    across process restarts.
    """

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}
        self._order: list[str] = []
        self._normalizers: dict[str, bytes] = {}

    def save_model(self, version: str, data: bytes) -> None:
        if version not in self._store:
            self._order.append(version)
        self._store[version] = data

    def load_model(self, version: str) -> bytes:
        if version not in self._store:
            raise KeyError(version)
        return self._store[version]

    def get_latest_version(self) -> str | None:
        return self._order[-1] if self._order else None

    def list_versions(self) -> list[str]:
        return list(self._order)

    def save_normalizer(self, version: str, data: bytes) -> None:
        self._normalizers[version] = data

    def load_normalizer(self, version: str) -> bytes:
        if version not in self._normalizers:
            raise KeyError(version)
        return self._normalizers[version]
