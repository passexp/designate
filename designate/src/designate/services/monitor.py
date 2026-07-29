"""Synchronous monitor service — checks thresholds, does not trigger actions."""

from __future__ import annotations

import enum

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, ObservationPredicate, Predicate
from designate.models import get_model_class


class MonitorAction(enum.Enum):
    """Action the caller should take based on threshold checks."""

    NONE = "none"
    BATCH_UPDATE = "batch_update"
    FULL_RETRAIN = "full_retrain"


_DEFAULT_BATCH_SIZE = 50
_DEFAULT_RETRAIN_THRESHOLD = 500


class MonitorService:
    """Check new outcome-unit counts against configured thresholds.

    This service is **synchronous** and **stateless** — it queries the database,
    compares counts to thresholds, and returns a ``MonitorAction``.  It never
    starts background tasks, polls, or triggers side effects.

    Thread-safety
    -------------
    **Thread-safe (stateless).**  After construction all instance attributes are
    effectively immutable (configuration thresholds and a database reference used
    only for read-only queries).  Multiple threads or async tasks may call
    ``check_thresholds()`` concurrently without synchronization.

    Threshold resolution order (highest priority first):

    1. Explicit keyword arguments (used by the runner to forward env-var overrides).
    2. Values from ``config.monitoring``, if the experiment config includes a
       ``monitoring`` section.
    3. Built-in defaults (batch_size=50, retrain_threshold=500).

    Args:
        config: Experiment configuration.
        db: Database backend for querying participant counts.
        batch_size: Override for the batch-update threshold.  When ``None``,
            the value is read from ``config.monitoring`` or the built-in default.
        retrain_threshold: Override for the full-retrain threshold.  When
            ``None``, the value is read from ``config.monitoring`` or the
            built-in default.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        db: DatabaseBackend,
        *,
        batch_size: int | None = None,
        retrain_threshold: int | None = None,
    ) -> None:
        self._config = config
        self._db = db
        self._uses_observation_stream = get_model_class(config.model.type).uses_observation_stream
        monitoring = config.monitoring
        self._batch_size = (
            batch_size
            if batch_size is not None
            else (monitoring.batch_size if monitoring else _DEFAULT_BATCH_SIZE)
        )
        self._retrain_threshold = (
            retrain_threshold
            if retrain_threshold is not None
            else (monitoring.retrain_threshold if monitoring else _DEFAULT_RETRAIN_THRESHOLD)
        )
        self._final_update_at = monitoring.final_update_at if monitoring else None

    def check_thresholds(self) -> MonitorAction:
        """Check how many new response or observation units exist since checkpoint.

        Returns:
            ``FULL_RETRAIN`` if the count meets the retrain threshold,
            ``BATCH_UPDATE`` if it meets the batch size,
            ``NONE`` otherwise.
        """
        last_checkpoint = self._db.get_latest_checkpoint()

        if self._uses_observation_stream:
            total_count = self._db.count_observations()
            checkpoint_count = (
                self._db.count_observations(
                    where={ObservationPredicate.RECORDED_BEFORE: last_checkpoint}
                )
                if last_checkpoint is not None
                else 0
            )
            where = (
                {ObservationPredicate.RECORDED_AFTER: last_checkpoint}
                if last_checkpoint is not None
                else None
            )
            new_count = self._db.count_observations(where=where)
        else:
            total_count = self._db.count_participants(where={Predicate.RESPONSE_IS_NOT_NULL: True})
            checkpoint_count = (
                self._db.count_participants(
                    where={
                        Predicate.RESPONSE_IS_NOT_NULL: True,
                        Predicate.RESPONSE_TIME_BEFORE: last_checkpoint,
                    }
                )
                if last_checkpoint is not None
                else 0
            )
            new_count = (
                self._db.count_participants(
                    where={
                        Predicate.RESPONSE_IS_NOT_NULL: True,
                        Predicate.RESPONSE_TIME_AFTER: last_checkpoint,
                    }
                )
                if last_checkpoint is not None
                else total_count
            )

        if self._final_update_at is not None:
            if checkpoint_count >= self._final_update_at:
                return MonitorAction.NONE
            if total_count >= self._final_update_at:
                return MonitorAction.BATCH_UPDATE

        if new_count >= self._retrain_threshold:
            return MonitorAction.FULL_RETRAIN
        if new_count >= self._batch_size:
            return MonitorAction.BATCH_UPDATE
        return MonitorAction.NONE
