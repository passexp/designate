"""Synchronous model update service — train models, save to storage."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, ObservationPredicate, Predicate
from designate.models import get_model_class
from designate.models.base import BaseModel, UpdateSemantics
from designate.models.serialization import deserialize_model, serialize_model
from designate.preprocessing import (
    covariates_batch_to_array,
    covariates_to_array,
    get_feature_order,
)
from designate.storage.base import StorageBackend
from designate.types import TrainingData

logger = logging.getLogger(__name__)


class ModelUpdateService:
    """Train models from database data and persist to storage.

    This service is **synchronous** — the runner decides when to call
    ``train()`` or ``incremental_update()`` (e.g. in response to a
    ``MonitorAction``).

    Thread-safety
    -------------
    **Not thread-safe — caller must synchronize.**  This service holds no
    internal lock.  While its instance attributes are effectively immutable
    after construction, ``train()`` and ``batch_update()`` perform
    read-modify-write cycles against the database and storage backends that
    are not atomic.  Concurrent calls could produce conflicting model
    versions or corrupt checkpoint ordering.

    In the standard deployment the ``AsyncOrchestrator`` in the runner
    package serializes all training calls behind an ``asyncio.Lock``.
    If you use ``ModelUpdateService`` outside the orchestrator, you must
    provide your own locking to ensure at most one training operation
    runs at a time.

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
        self._feature_order: list[str] = get_feature_order(config)

    def train(self) -> str:
        """Full retrain: query training data, train model, save to storage.

        The query ordering and filtering depend on the model's
        ``update_semantics``:

        - **STATIC**: no training data needed; instantiate and save.
        - **ASSIGNMENT_TIME**: all assigned units in ``created_at`` order
          (includes units without responses).
        - **OUTCOME_TIME**: responded units in ``response_time`` order.

        Returns:
            The new version string.
        """
        version_time = datetime.now(UTC)
        version = f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"

        model_cls = get_model_class(self._config.model.type)
        semantics = model_cls.update_semantics

        if semantics == UpdateSemantics.OUTCOME_TIME and model_cls.uses_observation_stream:
            model = model_cls(**self._config.model.hyperparameters)
            rows = self._observation_training_rows(model, version_time)
            if not rows:
                msg = "No training data available"
                raise RuntimeError(msg)
            covariates = covariates_batch_to_array(
                [row["processed_data"] for row in rows],
                self._feature_order,
            )
            model.train_observations(
                covariates=covariates,
                treatments=[row["treatment"] for row in rows],
                observation_ids=[row["observation_id"] for row in rows],
                responses=[row["response"] for row in rows],
            )
            self._storage.save_model(version, serialize_model(model))
            self._db.insert_checkpoint(version_time)
            logger.info(
                "Trained %s model version %s on %d independent observations",
                self._config.model.type,
                version,
                len(rows),
            )
            return version

        match semantics:
            case UpdateSemantics.STATIC:
                model = model_cls(**self._config.model.hyperparameters)
                self._storage.save_model(version, serialize_model(model))
                self._db.insert_checkpoint(version_time)
                logger.info("Saved static %s model version %s", self._config.model.type, version)
                return version

            case UpdateSemantics.ASSIGNMENT_TIME:
                rows = self._db.query_participants(
                    fields=["participant_id", "processed_data", "treatment"],
                    where={Predicate.CREATED_BEFORE: version_time},
                    order_by="created_at",
                )

            case UpdateSemantics.OUTCOME_TIME:
                rows = self._db.query_participants(
                    fields=["participant_id", "processed_data", "treatment", "response"],
                    where={
                        Predicate.RESPONSE_IS_NOT_NULL: True,
                        Predicate.RESPONSE_TIME_BEFORE: version_time,
                    },
                    order_by="response_time",
                )

            case _ as unreachable:
                msg = f"Unhandled update semantics: {unreachable}"
                raise ValueError(msg)

        if not rows:
            msg = "No training data available"
            raise RuntimeError(msg)

        covariates, treatments, responses = _prepare_training_data(rows, self._feature_order)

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

        Behaviour depends on the model's ``update_semantics``:

        - **STATIC**: returns the existing latest version (or trains if
          none exists).
        - **ASSIGNMENT_TIME**: falls through to full retrain — walk state
          can only be reconstructed by replaying all assignments.
        - **OUTCOME_TIME**: loads the latest model, calls ``partial_fit``
          for each new response since the last checkpoint, and saves.

        Falls back to full retrain if no prior checkpoint or model exists,
        or if the model does not support ``partial_fit``.

        Returns:
            The new version string.
        """
        model_cls = get_model_class(self._config.model.type)
        semantics = model_cls.update_semantics

        # Replaying the latest observation snapshot is the safe generic
        # behavior when an observation may revise a previously counted value.
        if semantics == UpdateSemantics.OUTCOME_TIME and model_cls.uses_observation_stream:
            return self.train()

        match semantics:
            case UpdateSemantics.STATIC:
                latest = self._storage.get_latest_version()
                if latest is None:
                    return self.train()
                return latest

            case UpdateSemantics.ASSIGNMENT_TIME:
                return self.train()

            case UpdateSemantics.OUTCOME_TIME:
                return self._incremental_outcome_update()

            case _ as unreachable:
                msg = f"Unhandled update semantics: {unreachable}"
                raise ValueError(msg)

    def _observation_training_rows(
        self,
        model: BaseModel,
        version_time: datetime,
    ) -> list[dict[str, Any]]:
        """Return the latest observation snapshot, including legacy responses.

        Complete participant responses written before observation-stream
        support are expanded first. Independent observation rows then overlay
        the same participant/observation keys.
        """
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        complete_rows = self._db.query_participants(
            fields=[
                "participant_id",
                "processed_data",
                "treatment",
                "response",
                "response_time",
            ],
            where={
                Predicate.RESPONSE_IS_NOT_NULL: True,
                Predicate.RESPONSE_TIME_BEFORE: version_time,
            },
            order_by="response_time",
        )
        for row in complete_rows:
            for observation_id, response in model.expand_response(
                row["treatment"],
                row["response"],
            ):
                latest[(row["participant_id"], observation_id)] = {
                    "participant_id": row["participant_id"],
                    "processed_data": row["processed_data"],
                    "treatment": row["treatment"],
                    "observation_id": observation_id,
                    "response": response,
                    "recorded_at": row["response_time"],
                }

        independent_rows = self._db.query_observations(
            fields=[
                "participant_id",
                "processed_data",
                "treatment",
                "observation_id",
                "response",
                "recorded_at",
            ],
            where={ObservationPredicate.RECORDED_BEFORE: version_time},
            order_by="recorded_at",
        )
        for row in independent_rows:
            latest[(row["participant_id"], row["observation_id"])] = row

        return sorted(
            latest.values(),
            key=lambda row: (
                _timestamp_sort_key(row["recorded_at"]),
                row["participant_id"],
                row["observation_id"],
            ),
        )

    def _incremental_outcome_update(self) -> str:
        """Incremental update path for outcome-time models."""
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
                covariates_array = covariates_to_array(row["processed_data"], self._feature_order)
                model.partial_fit(
                    covariates=covariates_array,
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
    feature_order: list[str],
) -> TrainingData:
    """Convert query rows into the format expected by model.train().

    Covariates are returned as a 2-D numpy array of shape ``(N, D)`` using
    the canonical *feature_order* for column ordering.

    Returns ``responses=None`` when the rows do not contain a ``response``
    field (e.g. assignment-time models that train without outcome data).
    """
    processed_dicts = [row["processed_data"] for row in rows]
    covariates = covariates_batch_to_array(processed_dicts, feature_order)

    treatments: list[str] = [row["treatment"] for row in rows]
    has_responses = bool(rows) and "response" in rows[0]
    responses: list[float] | None = [row["response"] for row in rows] if has_responses else None

    return TrainingData(covariates, treatments, responses)


def _timestamp_sort_key(value: Any) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value)
