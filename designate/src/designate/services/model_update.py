"""Synchronous model update service — train models, save to storage."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate
from designate.models import (
    AssignmentTimeModel,
    IncrementalModel,
    OutcomeModel,
    StaticModel,
    build_model,
    deserialize_model,
    serialize_model,
)
from designate.preprocessing import covariates_to_array, get_feature_order
from designate.storage.base import StorageBackend
from designate.types import Observation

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

    def ensure_initial_model(self) -> str:
        """Save the model at its prior if storage is empty; return the latest version."""
        latest = self._storage.get_latest_version()
        if latest is not None:
            return latest
        version = _version_string(datetime.now(UTC))
        self._storage.save_model(version, serialize_model(build_model(self._config)))
        logger.info("Seeded initial %s model version %s", self._config.model.type, version)
        return version

    def train(self) -> str:
        """Full retrain: rebuild the model from the database and save it.

        What is replayed depends on the model's base type:

        - :class:`StaticModel`: nothing.
        - :class:`AssignmentTimeModel`: every assigned unit, in assignment order.
        - :class:`OutcomeModel`: every responded unit, in assignment order.

        Returns:
            The new version string.
        """
        version_time = datetime.now(UTC)
        version = _version_string(version_time)
        model = build_model(self._config)

        match model:
            case StaticModel():
                n = 0
            case AssignmentTimeModel():
                rows = self._query({Predicate.CREATED_BEFORE: version_time})
                model.replay([self._observation(r) for r in rows])
                n = len(rows)
            case OutcomeModel():
                rows = self._query(
                    {
                        Predicate.RESPONSE_IS_NOT_NULL: True,
                        Predicate.RESPONSE_TIME_BEFORE: version_time,
                    }
                )
                if not rows:
                    msg = "No training data available"
                    raise RuntimeError(msg)
                model.train([self._observation(r) for r in rows])
                n = len(rows)
            case _:
                msg = (
                    f"{type(model).__name__} must subclass StaticModel, "
                    "AssignmentTimeModel or OutcomeModel"
                )
                raise TypeError(msg)

        self._storage.save_model(version, serialize_model(model))
        self._db.insert_checkpoint(version_time)
        logger.info("Trained %s model version %s on %d units", self._config.model.type, version, n)
        return version

    def batch_update(self) -> str:
        """Incremental update of the latest model with responses since the last checkpoint.

        :class:`IncrementalModel` instances fold in the new responses with
        ``partial_fit``.  Other trainable models are fully retrained, and
        static models return the latest version unchanged.  Falls back to a
        full retrain when there is no prior checkpoint or model.

        Returns:
            The new version string.
        """
        last_checkpoint = self._db.get_latest_checkpoint()
        latest_version = self._storage.get_latest_version()
        if last_checkpoint is None or latest_version is None:
            return self.train()

        model = deserialize_model(self._storage.load_model(latest_version))
        if isinstance(model, StaticModel):
            return latest_version
        if not isinstance(model, IncrementalModel):
            return self.train()

        version_time = datetime.now(UTC)
        version = _version_string(version_time)
        rows = self._query(
            {
                Predicate.RESPONSE_IS_NOT_NULL: True,
                Predicate.RESPONSE_TIME_AFTER: last_checkpoint,
                Predicate.RESPONSE_TIME_BEFORE: version_time,
            }
        )
        if not rows:
            msg = "No new data since last checkpoint"
            raise RuntimeError(msg)

        for row in rows:
            model.partial_fit(self._observation(row))

        self._storage.save_model(version, serialize_model(model))
        self._db.insert_checkpoint(version_time)
        logger.info(
            "Incrementally updated %s model version %s with %d new observations",
            self._config.model.type,
            version,
            len(rows),
        )
        return version

    def _query(self, where: dict[Predicate, Any]) -> list[dict[str, Any]]:
        return self._db.query_participants(fields=_FIELDS, where=where, order_by="created_at")

    def _observation(self, row: dict[str, Any]) -> Observation:
        """Convert a participant row into a model observation."""
        treatment = row["treatment"]
        response = row.get("response")
        if isinstance(response, str):
            response = json.loads(response)
        return Observation(
            covariates=covariates_to_array(row["processed_data"], self._feature_order),
            treatment=treatment,
            response=response,
            propensity=_factual_propensity(row.get("assignment_probs"), treatment),
        )


_FIELDS = ["participant_id", "processed_data", "treatment", "response", "assignment_probs"]


def _version_string(version_time: datetime) -> str:
    return f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"


def _factual_propensity(probs: Any, treatment: str) -> float | None:
    """Logged probability of the assigned treatment, or ``None`` if unusable."""
    if not isinstance(probs, dict):
        return None
    value = probs.get(treatment)
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    p = float(value)
    return p if 0.0 < p <= 1.0 else None
