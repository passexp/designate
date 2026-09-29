"""Tests for model blob storage backends."""

from __future__ import annotations

import threading

import pytest
from designate.storage import FilesystemStorage, MemoryStorage


@pytest.fixture(params=["memory", "filesystem"])
def storage(request, tmp_path):
    return MemoryStorage() if request.param == "memory" else FilesystemStorage(tmp_path)


def test_save_and_load(storage):
    storage.save_model("v1", b"one")
    storage.save_model("v2", b"two")
    assert storage.load_model("v1") == b"one"
    assert storage.load_model("v2") == b"two"


def test_overwrite(storage):
    storage.save_model("v1", b"old")
    storage.save_model("v1", b"new")
    assert storage.load_model("v1") == b"new"


def test_missing_version_raises_key_error(storage):
    with pytest.raises(KeyError):
        storage.load_model("nope")


def test_filesystem_layout_and_no_temp_files(tmp_path):
    storage = FilesystemStorage(tmp_path)
    storage.save_model("v1", b"data")
    assert sorted(p.name for p in (tmp_path / "v1").iterdir()) == ["model.bin"]


def test_filesystem_readers_never_see_partial_writes(tmp_path):
    storage = FilesystemStorage(tmp_path)
    big_a, big_b = b"a" * 2_000_000, b"b" * 2_000_000
    storage.save_model("v1", big_a)
    stop = threading.Event()
    seen: set[bytes] = set()

    def read() -> None:
        while not stop.is_set():
            blob = storage.load_model("v1")
            seen.add(blob[:1] + blob[-1:] + str(len(blob)).encode())

    reader = threading.Thread(target=read)
    reader.start()
    for i in range(20):
        storage.save_model("v1", big_b if i % 2 else big_a)
    stop.set()
    reader.join()
    assert seen <= {b"aa2000000", b"bb2000000"}
