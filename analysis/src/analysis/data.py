"""Data extraction utilities for designate experiments.

Thin wrappers around designate's database and storage backends.
``load_participants`` returns a structured ``ParticipantData`` instance
sorted by assignment time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Any

import pandas as pd
from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, ModelVersion, Predicate
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import Preprocessor
from designate.storage.base import StorageBackend
from designate.storage.filesystem import FilesystemStorage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObservationRecord:
    """One independently keyed outcome of an observation-stream model.

    Attributes:
        participant_id: The participant the outcome belongs to.
        observation_id: Its key within the participant's treatment (for the
            pair-batch models, the pair id).
        response: The latest stored value.
        recorded_at: When the key was first stored (a revision keeps it).
        trained_version: The first model version that learned from it.
    """

    participant_id: str
    observation_id: str
    response: Any
    recorded_at: datetime | None
    trained_version: str | None


@dataclass
class ParticipantData:
    """Structured participant data from a designate experiment.

    The canonical data container for participant records, in assignment
    order.  Returned by ``load_participants()`` and accepted by the replay
    engine, which needs the logged output features (``processed``), the
    version that assigned each participant (``model_version``) and the
    version that first learned from its response (``trained_version``).

    Additional database columns can be included via the ``extra`` dict when
    loading with ``load_participants(db, extra_columns=[...])``.

    For an observation-stream model (``bt_set_disagreement``,
    ``pairwise_rank_then_evaluate``) the outcomes are in ``observations``,
    in the order they were first recorded, and ``responses`` is all ``None``.
    """

    participant_id: list[str]
    raw_features: list[dict[str, Any]]
    treatments: list[str | None]
    responses: list[Any]
    created_at: list[datetime | None]
    response_time: list[datetime | None]
    processed: list[dict[str, float] | None]
    assignment_probs: list[dict[str, float] | None]
    model_version: list[str | None]
    trained_version: list[str | None]
    extra: dict[str, list[Any]]
    """Additional columns keyed by column name.  Empty by default."""
    observations: list[ObservationRecord] = field(default_factory=list)
    """Independently keyed outcomes, in first-recorded order.  Empty for most models."""

    def __len__(self) -> int:
        return len(self.raw_features)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a pandas DataFrame for ad-hoc analysis and plotting."""
        df = pd.DataFrame(
            {
                "participant_id": self.participant_id,
                "raw_data": self.raw_features,
                "treatment": self.treatments,
                "response": self.responses,
                "created_at": self.created_at,
                "response_time": self.response_time,
                "processed_data": self.processed,
                "assignment_probs": self.assignment_probs,
                "model_version": self.model_version,
                "trained_version": self.trained_version,
            }
        )
        for col, values in self.extra.items():
            df[col] = values
        return df

    def observations_to_dataframe(self) -> pd.DataFrame:
        """The observations as a DataFrame, one row per ``(participant_id, observation_id)``."""
        columns = [f.name for f in fields(ObservationRecord)]
        return pd.DataFrame(
            [[getattr(o, c) for c in columns] for o in self.observations], columns=columns
        )

    @classmethod
    def from_rows(
        cls,
        rows: list[dict[str, Any]],
        extra_columns: list[str] | None = None,
        observations: list[dict[str, Any]] | None = None,
    ) -> ParticipantData:
        """Build from database rows containing :data:`BASE_COLUMNS` (plus *extra_columns*).

        *observations* are rows of :data:`OBSERVATION_COLUMNS`; those of
        participants not in *rows* are dropped.
        """
        known = {r["participant_id"] for r in rows}
        return cls(
            participant_id=[r["participant_id"] for r in rows],
            raw_features=[r["raw_data"] for r in rows],
            treatments=[r["treatment"] for r in rows],
            responses=[r["response"] for r in rows],
            created_at=[r["created_at"] for r in rows],
            response_time=[r["response_time"] for r in rows],
            processed=[r.get("processed_data") for r in rows],
            assignment_probs=[r.get("assignment_probs") for r in rows],
            model_version=[r.get("model_version") for r in rows],
            trained_version=[r.get("trained_version") for r in rows],
            extra={col: [r[col] for r in rows] for col in extra_columns or []},
            observations=[
                ObservationRecord(**{c: o[c] for c in OBSERVATION_COLUMNS})
                for o in observations or []
                if o["participant_id"] in known
            ],
        )

    @classmethod
    def from_raw_features(
        cls,
        raw_features: list[dict[str, Any]],
        responses: list[Any] | None = None,
    ) -> ParticipantData:
        """Construct from plain raw-feature dicts (testing / simulation).

        Ordering is taken as-is from the input list.  Nothing is logged, so
        replay fits a fresh preprocessor and uses
        :meth:`analysis.replay.Schedule.from_updates`.
        """
        n = len(raw_features)
        return cls(
            participant_id=[str(i) for i in range(n)],
            raw_features=raw_features,
            treatments=[None] * n,
            responses=list(responses) if responses is not None else [None] * n,
            created_at=[None] * n,
            response_time=[None] * n,
            processed=[None] * n,
            assignment_probs=[None] * n,
            model_version=[None] * n,
            trained_version=[None] * n,
            extra={},
        )


def connect_db(url: str) -> DatabaseBackend:
    """Connect to the experiment database (see :func:`designate.db.connect_db` for URLs)."""
    from designate.db import connect_db as _connect_db

    return _connect_db(url)


def connect_storage(path: str) -> FilesystemStorage:
    """Create a filesystem storage backend.

    Args:
        path: Root directory for model artifacts.

    Returns:
        A ``FilesystemStorage`` instance.
    """
    return FilesystemStorage(path)


BASE_COLUMNS = [
    "participant_id",
    "raw_data",
    "treatment",
    "response",
    "created_at",
    "response_time",
    "processed_data",
    "assignment_probs",
    "model_version",
    "trained_version",
]

OBSERVATION_COLUMNS = [
    "participant_id",
    "observation_id",
    "response",
    "recorded_at",
    "trained_version",
]


def load_participants(
    db: DatabaseBackend,
    extra_columns: list[str] | None = None,
) -> ParticipantData:
    """Load the assigned participants from the experiment database, in assignment order.

    The independently keyed outcomes of an observation-stream model are
    loaded with them (``ParticipantData.observations``).

    Args:
        db: Connected database backend.
        extra_columns: Additional columns to include, stored in
            ``ParticipantData.extra``.
    """
    columns = BASE_COLUMNS + list(extra_columns or [])
    rows = db.query_participants(fields=columns, where=[Predicate.ASSIGNED], order_by="created_at")
    return ParticipantData.from_rows(
        rows, extra_columns, db.query_observations(OBSERVATION_COLUMNS)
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
