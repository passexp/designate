"""Data extraction utilities for designate experiments.

Thin wrappers around designate's database and storage backends.
``load_participants`` returns a structured ``ParticipantData`` instance
sorted by assignment time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, ModelVersion
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import Preprocessor
from designate.storage.base import StorageBackend
from designate.storage.filesystem import FilesystemStorage

logger = logging.getLogger(__name__)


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
    created_at: list[datetime | None]
    response_time: list[datetime | None]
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
    from designate.db import connect_db as _connect_db

    if url.startswith(("postgresql://", "postgres://", "dolt://")):
        parsed = urlparse(url)
        if parsed.password:
            logger.warning(
                "Database password detected in connection URL. "
                "Consider using environment variables or a .pgpass file instead."
            )
    return _connect_db(url)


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


def _version(db: DatabaseBackend, version: str | None) -> ModelVersion:
    record = db.get_version(version) if version else db.latest_version()
    if record is None:
        msg = "No model versions recorded in the database"
        raise RuntimeError(msg)
    return record


def load_model(
    db: DatabaseBackend, storage: StorageBackend, version: str | None = None
) -> BaseModel:
    """Load a recorded model version (the latest if *version* is ``None``)."""
    return deserialize_model(storage.load_model(_version(db, version).version))


def load_preprocessor(
    config: ExperimentConfig,
    db: DatabaseBackend,
    version: str | None = None,
) -> Preprocessor:
    """Load the preprocessor (feature graph and learned state) stored with a version.

    Args:
        config: The experiment configuration the state belongs to.
        db: Database with the model versions.
        version: Specific version to load. ``None`` loads the latest.

    Raises:
        RuntimeError: If no preprocessor state was stored with the version.
    """
    record = _version(db, version)
    if record.preprocessor is None:
        msg = f"No preprocessor state stored with version {record.version}"
        raise RuntimeError(msg)
    preprocessor = Preprocessor(config)
    preprocessor.load_json(record.preprocessor)
    return preprocessor


def list_versions(db: DatabaseBackend) -> list[ModelVersion]:
    """All recorded model versions, oldest first."""
    return db.list_versions()
