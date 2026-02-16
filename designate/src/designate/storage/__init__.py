"""Storage backends for model artifacts."""

from designate.storage.base import StorageBackend
from designate.storage.filesystem import FilesystemStorage
from designate.storage.memory import MemoryStorage

__all__ = ["FilesystemStorage", "MemoryStorage", "StorageBackend"]
