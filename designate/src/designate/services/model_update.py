"""Model update service — build model versions from the database."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, ModelVersion, Predicate, VersionKind, now
from designate.models import (
    AssignmentTimeModel,
    BaseModel,
    IncrementalModel,
    ObservationStreamModel,
    OutcomeModel,
    StaticModel,
    build_model,
    deserialize_model,
    get_model_class,
    serialize_model,
)
from designate.preprocessing import build_graph, features_to_array
from designate.services.monitor import MonitorAction, update_kind
from designate.storage.base import StorageBackend
from designate.types import Observation

logger = logging.getLogger(__name__)

_FIELDS = [
    "participant_id",
    "processed_data",
    "treatment",
    "response",
    "assignment_probs",
    "trained_version",
]
_OBSERVATION_FIELDS = [
    "participant_id",
    "observation_id",
    "processed_data",
    "treatment",
    "response",
    "trained_version",
]


class ModelUpdateService:
    """Create model versions: the initial prior, full rebuilds and incremental updates.

    Each new version writes its model blob to storage, then records a
    ``model_versions`` row and stamps ``trained_version`` on the
    participants whose responses it used for the first time — both in one
    database transaction, which is the version's commit point.

    **Not thread-safe**: run at most one update at a time (the runner's
    orchestrator serializes them).

    Args:
        config: Experiment configuration.
        db: Database backend.
        storage: Storage backend for model blobs.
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
        self._feature_names: list[str] = build_graph(config).output_names

    def ensure_initial_model(self, preprocessor: str | None = None) -> str:
        """Record the model at its prior if no version exists; return the latest version."""
        latest = self._db.latest_version()
        if latest is not None:
            return latest.version
        model = build_version(self._config, VersionKind.INITIAL)
        return self._commit(model, VersionKind.INITIAL, 0, (), preprocessor)

    def train(self, preprocessor: str | None = None) -> str:
        """Rebuild the model from the database and record it as a new version.

        The rebuild (see :func:`rebuild`) keeps the experiment's seed.  An
        :class:`ObservationStreamModel` is rebuilt from the stored
        observations instead of participant responses, and its version's
        ``n_responses`` counts observations.

        Args:
            preprocessor: Preprocessor state to store with the version.

        Returns:
            The new version string.

        Raises:
            RuntimeError: If an outcome model has no responses to learn from.
        """
        cls = get_model_class(self._config.model.type)
        if issubclass(cls, ObservationStreamModel):
            return self._train_observations(preprocessor)
        static = issubclass(cls, StaticModel)
        rows = [] if static else self._query(Predicate.ASSIGNED)
        seed = experiment_seed(self._db, self._storage)
        units = [self._observation(r) for r in rows]
        model = build_version(self._config, VersionKind.FULL, units, seed=seed)
        responded = [r for r in rows if r["response"] is not None]
        new = [r["participant_id"] for r in responded if r["trained_version"] is None]
        return self._commit(model, VersionKind.FULL, len(responded), new, preprocessor)

    def _train_observations(self, preprocessor: str | None) -> str:
        rows = self._db.query_observations(_OBSERVATION_FIELDS)
        observations = [
            Observation(
                covariates=self._covariates(r["processed_data"]),
                treatment=r["treatment"],
                response=r["response"],
                observation_id=r["observation_id"],
            )
            for r in rows
        ]
        seed = experiment_seed(self._db, self._storage)
        model = build_version(self._config, VersionKind.FULL, observations, seed=seed)
        new = [
            (r["participant_id"], r["observation_id"]) for r in rows if r["trained_version"] is None
        ]
        return self._commit(
            model, VersionKind.FULL, len(rows), (), preprocessor, trained_observations=new
        )

    def incremental_update(self, preprocessor: str | None = None) -> str:
        """Fold responses not yet used into the latest model.

        The kind of version follows :func:`~designate.services.update_kind`
        (shared with replay): models that are not :class:`IncrementalModel`
        are rebuilt with :meth:`train` instead; a :class:`StaticModel` keeps
        its version.

        Returns:
            The new (or, for static models, current) version string.

        Raises:
            RuntimeError: If there are no new responses.
        """
        latest = self._db.latest_version()
        if latest is None:
            return self.train(preprocessor)
        kind = update_kind(
            MonitorAction.INCREMENTAL_UPDATE, get_model_class(self._config.model.type)
        )
        if kind is None:
            return latest.version
        if kind is VersionKind.FULL:
            return self.train(preprocessor)

        rows = self._query(Predicate.RESPONDED, Predicate.UNTRAINED)
        if not rows:
            msg = "No new responses since the last version"
            raise RuntimeError(msg)
        previous = deserialize_model(self._storage.load_model(latest.version))
        new = [self._observation(r) for r in rows]
        model = build_version(self._config, VersionKind.INCREMENTAL, new, previous=previous)
        return self._commit(
            model,
            VersionKind.INCREMENTAL,
            latest.n_responses + len(rows),
            [r["participant_id"] for r in rows],
            preprocessor,
        )

    def _commit(
        self,
        model: BaseModel,
        kind: VersionKind,
        n_responses: int,
        trained: Sequence[str],
        preprocessor: str | None,
        *,
        trained_observations: Sequence[tuple[str, str]] = (),
    ) -> str:
        version_time = now()
        version = _version_string(version_time)
        # Serializing computes the prepared data a model stores with its version
        # (e.g. a context-free model's probabilities) here, in the background.
        self._storage.save_model(version, serialize_model(model))
        self._db.insert_version(
            ModelVersion(version, version_time, kind, n_responses, preprocessor),
            trained,
            trained_observations,
        )
        logger.info(
            "Recorded %s %s version %s (%d newly used responses)",
            kind,
            self._config.model.type,
            version,
            len(trained) + len(trained_observations),
        )
        return version

    def _query(self, *where: Predicate) -> list[dict[str, Any]]:
        return self._db.query_participants(fields=_FIELDS, where=where, order_by="created_at")

    def _covariates(self, processed: dict[str, float]) -> np.ndarray:
        return features_to_array(processed, self._feature_names)

    def _observation(self, row: dict[str, Any]) -> Observation:
        treatment = row["treatment"]
        return Observation(
            covariates=features_to_array(row["processed_data"], self._feature_names),
            treatment=treatment,
            response=row["response"],
            propensity=_factual_propensity(row["assignment_probs"], treatment),
        )


def experiment_seed(db: DatabaseBackend, storage: StorageBackend) -> int | None:
    """The seed of the experiment's latest model, or ``None`` before the first version.

    Every version keeps the seed of the initial model, so this is the seed
    that keyed every assignment.
    """
    latest = db.latest_version()
    if latest is None:
        return None
    return deserialize_model(storage.load_model(latest.version)).seed


def build_version(
    config: ExperimentConfig,
    kind: VersionKind,
    observations: Sequence[Observation] = (),
    *,
    previous: BaseModel | None = None,
    seed: int | None = None,
) -> BaseModel:
    """The model of a new version of *kind* — the one path production and replay share.

    - ``INITIAL``: the prior (:func:`~designate.models.build_model`);
      *observations* must be empty.
    - ``FULL``: :func:`rebuild` over *observations*, every assigned unit so far.
    - ``INCREMENTAL``: *previous*, the previous version as loaded from its
      stored blob, with *observations* (the units no version has used)
      folded in (**mutates** it).

    The returned model is stored with :func:`~designate.models.serialize_model`
    and served from the reloaded blob.
    """
    match kind:
        case VersionKind.INITIAL:
            if observations:
                msg = "An initial version learns from no observations"
                raise ValueError(msg)
            return build_model(config, seed=seed)
        case VersionKind.FULL:
            return rebuild(config, observations, seed=seed)
        case VersionKind.INCREMENTAL:
            if not isinstance(previous, IncrementalModel):
                msg = "An incremental version needs a previous IncrementalModel to update"
                raise ValueError(msg)
            fold(previous, observations)
            return previous
    msg = f"Unknown version kind {kind!r}"
    raise ValueError(msg)


def rebuild(
    config: ExperimentConfig, assigned: Sequence[Observation], *, seed: int | None = None
) -> BaseModel:
    """Build the model from scratch over *assigned* units (in assignment order).

    What is used depends on the model's base type:

    - :class:`StaticModel`: nothing.
    - :class:`AssignmentTimeModel`: every unit, via ``replay``.
    - :class:`OutcomeModel`: the units with a response, via ``train``.

    Raises:
        RuntimeError: If an outcome model has no responses to learn from.
    """
    model = build_model(config, seed=seed)
    match model:
        case StaticModel():
            pass
        case AssignmentTimeModel():
            model.replay(assigned)
        case OutcomeModel():
            responded = [o for o in assigned if o.response is not None]
            if not responded:
                msg = "No training data available"
                raise RuntimeError(msg)
            model.train(responded)
        case _:
            msg = (
                f"{type(model).__name__} must subclass StaticModel, "
                "AssignmentTimeModel or OutcomeModel"
            )
            raise TypeError(msg)
    return model


def fold(model: IncrementalModel, observations: Sequence[Observation]) -> None:
    """Fold *observations* (in order) into an incremental model."""
    for observation in observations:
        model.partial_fit(observation)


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
