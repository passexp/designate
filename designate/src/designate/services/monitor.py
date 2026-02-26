"""Synchronous monitor service — checks thresholds, does not trigger actions."""

from __future__ import annotations

import enum

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate


class MonitorAction(enum.Enum):
    """Action the caller should take based on threshold checks."""

    NONE = "none"
    BATCH_UPDATE = "batch_update"
    FULL_RETRAIN = "full_retrain"


class MonitorService:
    """Check response counts against configured thresholds.

    This service is **synchronous** and **stateless** — it queries the database,
    compares counts to thresholds, and returns a ``MonitorAction``.  It never
    starts background tasks, polls, or triggers side effects.

    Args:
        config: Experiment configuration.
        db: Database backend for querying participant counts.
        batch_size: Number of new responses that triggers a batch update.
        retrain_threshold: Number of new responses that triggers a full retrain.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        db: DatabaseBackend,
        *,
        batch_size: int = 50,
        retrain_threshold: int = 500,
    ) -> None:
        self._config = config
        self._db = db
        self._batch_size = batch_size
        self._retrain_threshold = retrain_threshold

    def check_thresholds(self) -> MonitorAction:
        """Check how many new responses exist since the last checkpoint.

        Returns:
            ``FULL_RETRAIN`` if the count meets the retrain threshold,
            ``BATCH_UPDATE`` if it meets the batch size,
            ``NONE`` otherwise.
        """
        last_checkpoint = self._db.get_latest_checkpoint()

        if last_checkpoint is not None:
            new_count = self._db.count_participants(
                where={
                    Predicate.RESPONSE_IS_NOT_NULL: True,
                    Predicate.RESPONSE_TIME_AFTER: last_checkpoint,
                }
            )
        else:
            new_count = self._db.count_participants(where={Predicate.RESPONSE_IS_NOT_NULL: True})

        if new_count >= self._retrain_threshold:
            return MonitorAction.FULL_RETRAIN
        if new_count >= self._batch_size:
            return MonitorAction.BATCH_UPDATE
        return MonitorAction.NONE
