"""Data extraction utilities for designate experiments.

Thin wrappers around designate's database and storage backends that
return pandas DataFrames for interactive analysis in JupyterLab.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from designate.db.base import DatabaseBackend
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.storage.base import StorageBackend
from designate.storage.filesystem import FilesystemStorage
from onorm.normalization_base import Normalizer

from onorm import Pipeline

_NORMALIZER_CLASS_MAP: dict[str, type[Normalizer]] = {}


def _ensure_normalizer_map() -> None:
    """Lazily populate the normalizer class map."""
    if _NORMALIZER_CLASS_MAP:
        return
    from onorm import MinMaxScaler, QuantileTransformer, StandardScaler, Winsorizer

    _NORMALIZER_CLASS_MAP.update(
        {
            "StandardScaler": StandardScaler,
            "MinMaxScaler": MinMaxScaler,
            "Winsorizer": Winsorizer,
            "QuantileTransformer": QuantileTransformer,
            "Pipeline": Pipeline,
        }
    )


def connect_db(url: str) -> DatabaseBackend:
    """Create a database backend from a connection URL.

    Supports ``sqlite:///path/to/db`` and ``postgresql://...`` URLs.

    Args:
        url: Database connection URL.

    Returns:
        A connected ``DatabaseBackend`` instance.
    """
    if url.startswith("sqlite"):
        from designate.db.sqlite import SQLiteBackend

        # Strip sqlite:// or sqlite:/// prefix
        path = url.split("://", 1)[1].lstrip("/")
        path = ":memory:" if not path else "/" + path
        return SQLiteBackend(path)

    from designate.db.postgres import PostgresBackend

    return PostgresBackend(url)


def connect_storage(path: str) -> FilesystemStorage:
    """Create a filesystem storage backend.

    Args:
        path: Root directory for model artifacts.

    Returns:
        A ``FilesystemStorage`` instance.
    """
    return FilesystemStorage(path)


def load_participants(
    db: DatabaseBackend,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load participant data as a pandas DataFrame.

    Args:
        db: Connected database backend.
        columns: Columns to include. Defaults to all columns.

    Returns:
        DataFrame with one row per participant.
    """
    if columns is None:
        columns = [
            "participant_id",
            "raw_data",
            "processed_data",
            "treatment",
            "assignment_probs",
            "model_version",
            "response",
            "created_at",
            "response_time",
        ]
    rows = db.query_participants(fields=columns, order_by="created_at")
    return pd.DataFrame(rows, columns=columns)


def load_model(storage: StorageBackend, version: str | None = None) -> BaseModel:
    """Load and deserialize a model snapshot from storage.

    Args:
        storage: Storage backend containing model artifacts.
        version: Specific version to load. ``None`` loads the latest.

    Returns:
        A restored ``BaseModel`` instance.
    """
    if version is None:
        version = storage.get_latest_version()
        if version is None:
            msg = "No model versions available in storage"
            raise RuntimeError(msg)
    data = storage.load_model(version)
    return deserialize_model(data)


def load_normalizer(
    storage: StorageBackend,
    version: str | None = None,
) -> Pipeline | dict[str, Normalizer]:
    """Load and deserialize normalizer state from storage.

    Args:
        storage: Storage backend containing normalizer artifacts.
        version: Specific version to load. ``None`` loads the latest.

    Returns:
        A ``Pipeline`` or dict of per-covariate normalizers.
    """
    _ensure_normalizer_map()
    if version is None:
        version = storage.get_latest_version()
        if version is None:
            msg = "No model versions available in storage"
            raise RuntimeError(msg)
    blob = storage.load_normalizer(version).decode()
    parsed = json.loads(blob)
    if "normalizers" in parsed:
        return {name: _normalizer_from_dict(state) for name, state in parsed["normalizers"].items()}
    return Pipeline.from_json(blob)


def _normalizer_from_dict(data: dict[str, Any]) -> Normalizer:
    """Deserialize a normalizer from a dict, dispatching by class name."""
    _ensure_normalizer_map()
    cls_name = data.get("class", "")
    cls = _NORMALIZER_CLASS_MAP.get(cls_name)
    if cls is None:
        msg = f"Unknown normalizer class: {cls_name}"
        raise ValueError(msg)
    return cls.from_dict(data)


def list_versions(storage: StorageBackend) -> list[str]:
    """List available model versions in chronological order.

    Args:
        storage: Storage backend.

    Returns:
        List of version strings (e.g. ``["v20250824T044752", ...]``).
    """
    return storage.list_versions()
