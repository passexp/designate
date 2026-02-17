"""Synchronous model update service — train models, save to storage."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.models import get_model_class
from designate.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class ModelUpdateService:
    """Train models from database data and persist to storage.

    This service is **synchronous** — the runner decides when to call
    ``train()`` or ``batch_update()`` (e.g. in response to a
    ``MonitorAction``).

    Args:
        config: Experiment configuration.
        db: Database backend for querying training data.
        storage: Storage backend for saving model artifacts.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        db: DatabaseBackend,
        storage: StorageBackend,
    ) -> None:
        self._config = config
        self._db = db
        self._storage = storage

    def train(self) -> str:
        """Full retrain: query all labelled data, train model, save to storage.

        Returns:
            The new version string.
        """
        version_time = datetime.now(UTC)
        version = f"v{version_time.strftime('%Y%m%dT%H%M%S')}"

        # Query training data — all participants with responses
        rows = self._db.query_participants(
            fields=["participant_id", "processed_data", "treatment", "response"],
            where={"response_is_not_null": True, "response_time_before": version_time},
            order_by="response_time",
        )

        if not rows:
            msg = "No training data available"
            raise RuntimeError(msg)

        covariates, treatments, responses = _prepare_training_data(rows)

        # Instantiate and train model
        model_cls = get_model_class(self._config.model.type)
        model = model_cls(**self._config.model.hyperparameters)
        model.train(covariates=covariates, treatments=treatments, responses=responses)

        # Persist as JSON via to_dict
        self._storage.save_model(version, json.dumps(model.to_dict()).encode())
        self._db.insert_checkpoint(version_time)

        logger.info(
            "Trained %s model version %s on %d samples",
            self._config.model.type,
            version,
            len(rows),
        )
        return version

    def batch_update(self) -> str:
        """Incremental update: retrain on data since last checkpoint.

        Falls back to full retrain if no prior checkpoint exists.

        Returns:
            The new version string.
        """
        last_checkpoint = self._db.get_latest_checkpoint()
        if last_checkpoint is None:
            return self.train()

        version_time = datetime.now(UTC)
        version = f"v{version_time.strftime('%Y%m%dT%H%M%S')}"

        # Query only new data since the last checkpoint
        rows = self._db.query_participants(
            fields=["participant_id", "processed_data", "treatment", "response"],
            where={
                "response_is_not_null": True,
                "response_time_after": last_checkpoint,
                "response_time_before": version_time,
            },
            order_by="response_time",
        )

        if not rows:
            msg = "No new data since last checkpoint"
            raise RuntimeError(msg)

        covariates, treatments, responses = _prepare_training_data(rows)

        # Instantiate and train (batch update still produces a new model)
        model_cls = get_model_class(self._config.model.type)
        model = model_cls(**self._config.model.hyperparameters)
        model.train(covariates=covariates, treatments=treatments, responses=responses)

        # Persist as JSON via to_dict
        self._storage.save_model(version, json.dumps(model.to_dict()).encode())
        self._db.insert_checkpoint(version_time)

        logger.info(
            "Batch-updated %s model version %s on %d new samples",
            self._config.model.type,
            version,
            len(rows),
        )
        return version


def _prepare_training_data(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, list[Any]], list[str], list[Any]]:
    """Convert query rows into the format expected by model.train()."""
    covariates: dict[str, list[Any]] = {}
    treatments: list[str] = []
    responses: list[Any] = []

    for row in rows:
        processed = row["processed_data"]
        if isinstance(processed, str):
            processed = json.loads(processed)

        for key, value in processed.items():
            covariates.setdefault(key, []).append(value)

        treatments.append(row.get("treatment", "unknown"))
        responses.append(row.get("response"))

    return covariates, treatments, responses
