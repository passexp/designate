"""Monitor service — decides whether the model is due for an update."""

from __future__ import annotations

import enum

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate, VersionKind
from designate.models import ObservationStreamModel, StaticModel, get_model_class


class MonitorAction(enum.Enum):
    """What the caller should do next."""

    NONE = "none"
    INCREMENTAL_UPDATE = "incremental_update"
    FULL_RETRAIN = "full_retrain"


class MonitorService:
    """Compare response counts with the experiment's ``updates`` thresholds.

    * A full retrain is due once ``updates.retrain_every`` responses have
      arrived since the last full rebuild (or the initial model).
    * Otherwise an incremental update is due once ``updates.incremental_every``
      responses have not yet been used by any model version.

    With ``updates.final_update_at``, reaching that many units in total
    forces one update even off the regular cadence; once a version has
    learned from that many, no update is ever due again.

    The unit is a response, or a stored observation for an
    :class:`ObservationStreamModel`.  Static models never need updating.
    The service only reads the database and is safe to call from any thread.
    """

    def __init__(self, config: ExperimentConfig, db: DatabaseBackend) -> None:
        self._updates = config.updates
        self._db = db
        cls = get_model_class(config.model.type)
        self._static = issubclass(cls, StaticModel)
        self._observations = issubclass(cls, ObservationStreamModel)

    def _count(self, *, untrained: bool = False) -> int:
        if self._observations:
            return self._db.count_observations(untrained=untrained)
        return self._db.count_participants(
            [Predicate.RESPONDED, Predicate.UNTRAINED] if untrained else [Predicate.RESPONDED]
        )

    def check_thresholds(self) -> MonitorAction:
        """Return the update that is due, if any."""
        if self._static:
            return MonitorAction.NONE
        total = self._count()
        final = self._updates.final_update_at
        if final is not None:
            latest = self._db.latest_version()
            if latest is not None and latest.n_responses >= final:
                return MonitorAction.NONE
            if total >= final:
                return MonitorAction.INCREMENTAL_UPDATE
        baseline = self._db.latest_version(kinds=[VersionKind.FULL, VersionKind.INITIAL])
        since_full = total - (baseline.n_responses if baseline else 0)
        if since_full >= self._updates.retrain_every:
            return MonitorAction.FULL_RETRAIN
        if self._count(untrained=True) >= self._updates.incremental_every:
            return MonitorAction.INCREMENTAL_UPDATE
        return MonitorAction.NONE
