"""Filesystem storage backend for model artifacts."""

from __future__ import annotations

from pathlib import Path

from designate.storage.base import StorageBackend


class FilesystemStorage(StorageBackend):
    """Store model artifacts as files in versioned subdirectories.

    Directory layout::

        root_dir/
            v20250824T044752/
                model.bin
            v20250825T120000/
                model.bin
    """

    MODEL_FILENAME = "model.bin"
    NORMALIZER_FILENAME = "normalizer.json"

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save_model(self, version: str, data: bytes) -> None:
        version_dir = self._root / version
        version_dir.mkdir(parents=True, exist_ok=True)
        (version_dir / self.MODEL_FILENAME).write_bytes(data)

    def load_model(self, version: str) -> bytes:
        path = self._root / version / self.MODEL_FILENAME
        if not path.exists():
            raise KeyError(version)
        return path.read_bytes()

    def get_latest_version(self) -> str | None:
        versions = self.list_versions()
        return versions[-1] if versions else None

    def list_versions(self) -> list[str]:
        """Return version strings in chronological order.

        Versions are sorted lexicographically, which produces correct temporal
        ordering for the ``vYYYYMMDDTHHMMSS`` format used throughout designate.
        Other version formats (e.g. ``v1``, ``v10``) will **not** sort correctly.
        """
        if not self._root.exists():
            return []
        return sorted(
            d.name
            for d in self._root.iterdir()
            if d.is_dir() and (d / self.MODEL_FILENAME).exists()
        )

    def save_normalizer(self, version: str, data: bytes) -> None:
        version_dir = self._root / version
        version_dir.mkdir(parents=True, exist_ok=True)
        (version_dir / self.NORMALIZER_FILENAME).write_bytes(data)

    def load_normalizer(self, version: str) -> bytes:
        path = self._root / version / self.NORMALIZER_FILENAME
        if not path.exists():
            raise KeyError(version)
        return path.read_bytes()
