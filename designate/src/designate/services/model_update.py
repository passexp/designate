"""Synchronous model update service — train models, save to storage."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate
from designate.models import get_model_class
from designate.models.serialization import deserialize_model, serialize_model
from designate.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class ModelUpdateService:
    """Train models from database data and persist to storage.

    This service is **synchronous** — the runner decides when to call
    ``train()`` or ``incremental_update()`` (e.g. in response to a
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
        version = f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"

        # Query training data — all participants with responses
        rows = self._db.query_participants(
            fields=["participant_id", "processed_data", "treatment", "response"],
            where={
                Predicate.RESPONSE_IS_NOT_NULL: True,
                Predicate.RESPONSE_TIME_BEFORE: version_time,
            },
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

        # Persist via envelope serialization
        self._storage.save_model(version, serialize_model(model))
        self._db.insert_checkpoint(version_time)

        logger.info(
            "Trained %s model version %s on %d samples",
            self._config.model.type,
            version,
            len(rows),
        )
        return version

    def batch_update(self) -> str:
        """Incremental update using partial_fit on the existing model.

        Loads the latest model from storage, calls ``partial_fit()`` for
        each new observation since the last checkpoint, and saves the
        updated model as a new version.

        Falls back to full retrain if no prior checkpoint or model exists,
        or if the model does not support ``partial_fit``.

        Returns:
            The new version string.
        """
        last_checkpoint = self._db.get_latest_checkpoint()
        if last_checkpoint is None:
            return self.train()

        # Load existing model
        latest_version = self._storage.get_latest_version()
        if latest_version is None:
            return self.train()

        data = self._storage.load_model(latest_version)
        model = deserialize_model(data)

        version_time = datetime.now(UTC)
        version = f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"

        # Query only new data since the last checkpoint
        rows = self._db.query_participants(
            fields=["participant_id", "processed_data", "treatment", "response"],
            where={
                Predicate.RESPONSE_IS_NOT_NULL: True,
                Predicate.RESPONSE_TIME_AFTER: last_checkpoint,
                Predicate.RESPONSE_TIME_BEFORE: version_time,
            },
            order_by="response_time",
        )

        if not rows:
            msg = "No new data since last checkpoint"
            raise RuntimeError(msg)

        # Try incremental update via partial_fit
        try:
            for row in rows:
                processed = row["processed_data"]
                model.partial_fit(
                    covariates=processed,
                    treatment=row.get("treatment", "unknown"),
                    response=row.get("response"),
                )
        except NotImplementedError:
            logger.info(
                "Model %s does not support partial_fit, falling back to full retrain",
                self._config.model.type,
            )
            return self.train()
        except Exception:
            logger.warning(
                "partial_fit failed for model %s, falling back to full retrain",
                self._config.model.type,
                exc_info=True,
            )
            return self.train()

        # Persist updated model
        self._storage.save_model(version, serialize_model(model))
        self._db.insert_checkpoint(version_time)

        logger.info(
            "Incrementally updated %s model version %s with %d new observations",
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

        for key, value in processed.items():
            covariates.setdefault(key, []).append(value)

        treatments.append(row["treatment"])
        responses.append(row["response"])

    return covariates, treatments, responses
