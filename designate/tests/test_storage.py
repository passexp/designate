"""Tests for storage backends."""

from __future__ import annotations

from pathlib import Path

import pytest

from designate.storage import FilesystemStorage, MemoryStorage


# ── MemoryStorage ──


class TestMemoryStorage:
    def test_save_and_load(self):
        s = MemoryStorage()
        s.save_model("v1", b"data1")
        assert s.load_model("v1") == b"data1"

    def test_load_missing_raises(self):
        s = MemoryStorage()
        with pytest.raises(KeyError):
            s.load_model("v1")

    def test_get_latest_version_empty(self):
        s = MemoryStorage()
        assert s.get_latest_version() is None

    def test_get_latest_version(self):
        s = MemoryStorage()
        s.save_model("v1", b"a")
        s.save_model("v2", b"b")
        assert s.get_latest_version() == "v2"

    def test_list_versions(self):
        s = MemoryStorage()
        s.save_model("v1", b"a")
        s.save_model("v2", b"b")
        assert s.list_versions() == ["v1", "v2"]

    def test_overwrite_preserves_order(self):
        s = MemoryStorage()
        s.save_model("v1", b"a")
        s.save_model("v2", b"b")
        s.save_model("v1", b"a_updated")
        assert s.load_model("v1") == b"a_updated"
        assert s.list_versions() == ["v1", "v2"]


# ── FilesystemStorage ──


class TestFilesystemStorage:
    def test_save_and_load(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        s.save_model("v1", b"data1")
        assert s.load_model("v1") == b"data1"

    def test_load_missing_raises(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        with pytest.raises(KeyError):
            s.load_model("v1")

    def test_get_latest_version_empty(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        assert s.get_latest_version() is None

    def test_get_latest_version(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        s.save_model("v20250101", b"a")
        s.save_model("v20250102", b"b")
        assert s.get_latest_version() == "v20250102"

    def test_list_versions_sorted(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        s.save_model("v20250102", b"b")
        s.save_model("v20250101", b"a")
        assert s.list_versions() == ["v20250101", "v20250102"]

    def test_overwrite_version(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        s.save_model("v1", b"old")
        s.save_model("v1", b"new")
        assert s.load_model("v1") == b"new"

    def test_creates_root_dir(self, tmp_path: Path):
        root = tmp_path / "nested" / "dir"
        s = FilesystemStorage(root)
        s.save_model("v1", b"data")
        assert root.exists()
        assert s.load_model("v1") == b"data"

    def test_ignores_dirs_without_model_file(self, tmp_path: Path):
        s = FilesystemStorage(tmp_path / "store")
        s.save_model("v1", b"data")
        # Create a directory without a model file
        (tmp_path / "store" / "empty_dir").mkdir()
        assert s.list_versions() == ["v1"]
