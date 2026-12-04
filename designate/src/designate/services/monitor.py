"""Monitor service — decides whether the model is due for an update."""

from __future__ import annotations

import enum

from designate.config.schema import ExperimentConfig, UpdatesConfig
from designate.db.base import DatabaseBackend, Predicate, VersionKind
from designate.models import (
    BaseModel,
    IncrementalModel,
    ObservationStreamModel,
    StaticModel,
    get_model_class,
)


class MonitorAction(enum.Enum):
    """What the caller should do next."""

    NONE = "none"
    INCREMENTAL_UPDATE = "incremental_update"
    FULL_RETRAIN = "full_retrain"


def due_update(
    updates: UpdatesConfig,
    *,
    total: int,
    untrained: int,
    latest: int | None,
    baseline: int,
) -> MonitorAction:
    """The update the ``updates`` thresholds call for (the rule :class:`MonitorService` applies).

    A pure function of the unit counts, so the replay engine applies the
    same rule to simulated data.

    Args:
        updates: The experiment's update thresholds.
        total: Outcome units stored so far.
        untrained: Units no model version has learned from yet.
        latest: ``n_responses`` of the latest version (``None`` if none).
        baseline: ``n_responses`` of the latest full or initial version
            (0 if none).
    """
    final = updates.final_update_at
    if final is not None:
        if latest is not None and latest >= final:
            return MonitorAction.NONE
        if total >= final:
            return MonitorAction.INCREMENTAL_UPDATE
    if total - baseline >= updates.retrain_every:
        return MonitorAction.FULL_RETRAIN
    if untrained >= updates.incremental_every:
        return MonitorAction.INCREMENTAL_UPDATE
    return MonitorAction.NONE


def update_kind(action: MonitorAction, model_cls: type[BaseModel]) -> VersionKind | None:
    """The kind of version :class:`~designate.services.ModelUpdateService` records for *action*.

    A model that cannot update incrementally is rebuilt instead, and a
    :class:`StaticModel` records no update.
    """
    if action is MonitorAction.NONE or issubclass(model_cls, StaticModel):
        return None
    if action is MonitorAction.INCREMENTAL_UPDATE and issubclass(model_cls, IncrementalModel):
        return VersionKind.INCREMENTAL
    return VersionKind.FULL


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
        """Return the update that is due, if any (see :func:`due_update`)."""
        if self._static:
            return MonitorAction.NONE
        latest = self._db.latest_version()
        baseline = self._db.latest_version(kinds=[VersionKind.FULL, VersionKind.INITIAL])
        return due_update(
            self._updates,
            total=self._count(),
            untrained=self._count(untrained=True),
            latest=latest.n_responses if latest else None,
            baseline=baseline.n_responses if baseline else 0,
        )
