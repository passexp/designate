"""Filesystem storage backend for model artifacts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from designate.storage.base import StorageBackend


class FilesystemStorage(StorageBackend):
    """Store each model blob as ``<root>/<version>/model.bin``.

    Writes go to a temporary file that is atomically renamed into place.
    """

    MODEL_FILENAME = "model.bin"

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save_model(self, version: str, data: bytes) -> None:
        version_dir = self._root / version
        version_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=version_dir, prefix=".model-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, version_dir / self.MODEL_FILENAME)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def load_model(self, version: str) -> bytes:
        path = self._root / version / self.MODEL_FILENAME
        if not path.exists():
            raise KeyError(version)
        return path.read_bytes()
