"""Data extraction utilities for designate experiments.

Thin wrappers around designate's database and storage backends.
``load_participants`` returns a structured ``ParticipantData`` instance
sorted by assignment time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from designate.db.base import DatabaseBackend
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.storage.base import StorageBackend
from designate.storage.filesystem import FilesystemStorage
from onorm.normalization_base import Normalizer

from onorm import Pipeline

logger = logging.getLogger(__name__)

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


@dataclass
class ParticipantData:
    """Structured participant data from a designate experiment.

    The canonical data container for participant records.  Returned
    directly by ``load_participants()`` and accepted by the replay
    engine.  Carries covariates, outcomes, and timestamps so downstream
    consumers (replay, analysis) can handle ordering concerns based on
    model update semantics without the caller needing to reason about it.

    Additional database columns (e.g. ``processed_data``,
    ``assignment_probs``) can be included via the ``extra`` dict when
    loading with ``load_participants(db, extra_columns=[...])``.
    """

    participant_id: list[str]
    covariates: list[dict[str, Any]]
    treatments: list[str | None]
    responses: list[Any]
    created_at: list[str | None]
    response_time: list[str | None]
    extra: dict[str, list[Any]]
    """Additional columns keyed by column name.  Empty by default."""

    def __len__(self) -> int:
        return len(self.covariates)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a pandas DataFrame for ad-hoc analysis and plotting."""
        df = pd.DataFrame(
            {
                "participant_id": self.participant_id,
                "raw_data": self.covariates,
                "treatment": self.treatments,
                "response": self.responses,
                "created_at": self.created_at,
                "response_time": self.response_time,
            }
        )
        for col, values in self.extra.items():
            df[col] = values
        return df

    @classmethod
    def from_covariates(
        cls,
        covariates: list[dict[str, Any]],
        responses: list[Any] | None = None,
    ) -> ParticipantData:
        """Construct from plain covariate dicts (testing / simulation).

        Ordering is taken as-is from the input list.
        """
        n = len(covariates)
        return cls(
            participant_id=[str(i) for i in range(n)],
            covariates=covariates,
            treatments=[None] * n,
            responses=list(responses) if responses is not None else [None] * n,
            created_at=[None] * n,
            response_time=[None] * n,
            extra={},
        )


def connect_db(url: str) -> DatabaseBackend:
    """Create a database backend from a connection URL.

    Supports ``sqlite:///path/to/db``, ``postgresql://...``, and
    ``dolt://...`` (DoltgreSQL) URLs.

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

    if url.startswith("dolt://"):
        from designate.db.dolt import DoltBackend

        parsed = urlparse(url.replace("dolt://", "postgresql://", 1))
        if parsed.password:
            logger.warning(
                "Database password detected in connection URL. "
                "Consider using environment variables or a .pgpass file instead."
            )
        return DoltBackend(url.replace("dolt://", "postgresql://", 1))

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
    extra_columns: list[str] | None = None,
) -> ParticipantData:
    """Load participant data from the experiment database.

    Returns a ``ParticipantData`` instance with rows sorted by
    ``created_at`` (assignment order).  Use ``.to_dataframe()`` for
    ad-hoc pandas analysis.

    Args:
        db: Connected database backend.
        extra_columns: Additional database columns to include (e.g.
            ``["processed_data", "assignment_probs", "model_version"]``).
            These are stored in ``ParticipantData.extra``.
    """
    base_columns = [
        "participant_id",
        "raw_data",
        "treatment",
        "response",
        "created_at",
        "response_time",
    ]
    columns = base_columns + list(extra_columns or [])
    rows = db.query_participants(fields=columns, order_by="created_at")
    extra: dict[str, list[Any]] = {}
    for col in extra_columns or []:
        extra[col] = [r[col] for r in rows]
    return ParticipantData(
        participant_id=[r["participant_id"] for r in rows],
        covariates=[r["raw_data"] for r in rows],
        treatments=[r["treatment"] for r in rows],
        responses=[r["response"] for r in rows],
        created_at=[r["created_at"] for r in rows],
        response_time=[r["response_time"] for r in rows],
        extra=extra,
    )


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
