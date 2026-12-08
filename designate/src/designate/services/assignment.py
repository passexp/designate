"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import (
    DatabaseBackend,
    ObservationWrite,
    Predicate,
    ResponseAlreadyRecordedError,
)
from designate.models.base import (
    ASSIGNMENT_METHOD_KEY,
    UNIFORM_FALLBACK,
    AssignmentTimeModel,
    BaseModel,
    ObservationStreamModel,
)
from designate.models.serialization import deserialize_model
from designate.preprocessing import Preprocessor, features_to_array
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult, DiscreteAssignment, Observation

logger = logging.getLogger(__name__)


class AssignmentConflictError(ValueError):
    """A fallback assignment conflicts with the participant's existing assignment."""


class UnsupportedSubmissionError(ValueError):
    """The experiment's model does not take this kind of submission.

    A participant-level response for an observation-stream model, keyed
    observations for any other model, or a fallback assignment for a model
    (or model stage) that accepts none.
    """


class InvalidFallbackError(ValueError):
    """A fallback assignment is not a valid uniform draw for the model."""


class AssignmentService:
    """Load a model version and assign treatments.

    This service is **synchronous** — no threads, queues, or polling.
    The runner is responsible for any async orchestration around it.

    The service owns the experiment's :class:`Preprocessor`, whose feature
    graph learns incrementally from every assigned participant.  Its state
    is restored once, from the first model version loaded, and then lives
    here: later :meth:`load_model` calls swap only the model, so model
    refreshes never discard accumulated statistics.  Its snapshot is stored
    with each new version (:meth:`preprocessor_state`) and on shutdown
    (:meth:`save_preprocessor`).

    Thread-safety
    -------------
    **Thread-safe.**  Model, preprocessor state and model version are
    guarded by one ``threading.Lock``; ``assign()`` holds it for the whole
    read → assign → persist sequence, so duplicate submissions cannot
    double-assign.

    Args:
        config: Experiment configuration.
        db: Database backend (participants and model versions).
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
        self._model: BaseModel | None = None
        self._model_version: str | None = None
        self._preprocessor = Preprocessor(config)
        self._lock = threading.Lock()

    def load_model(self, version: str | None = None) -> None:
        """Load a model version (the latest recorded if *version* is ``None``).

        On the first load, the preprocessor state stored with that version
        (if any) is restored as well.

        Raises:
            KeyError: If the requested version does not exist.
            RuntimeError: If no model versions are recorded, or the version
                was stored under another assignment policy
                (:attr:`~designate.models.BaseModel.policy_version`).
        """
        record = self._db.get_version(version) if version else self._db.latest_version()
        if record is None:
            msg = "No model versions available"
            raise RuntimeError(msg)
        model = deserialize_model(self._storage.load_model(record.version))
        if model.stored_policy_version != model.policy_version:
            msg = (
                f"Model version {record.version} was stored under {type(model).__name__} "
                f"assignment policy {model.stored_policy_version}, but this release implements "
                f"policy {model.policy_version}; serving it would assign under a different "
                "policy with the same version id. Finish the experiment with the release "
                "that stored it (see the CHANGELOG)."
            )
            raise RuntimeError(msg)
        model.prepare()  # before the swap, so no request pays for it

        with self._lock:
            if isinstance(model, AssignmentTimeModel):
                self._catch_up(model)
            restore = self._model is None and record.preprocessor is not None
            self._model = model
            self._model_version = record.version
            if restore:
                assert record.preprocessor is not None
                self._preprocessor.load_json(record.preprocessor)

        logger.info("Loaded model version %s (%s)", record.version, type(model).__name__)

    def _catch_up(self, model: AssignmentTimeModel) -> None:
        """Absorb assignments recorded after *model*'s version (call with the lock held).

        Assignment-time state advances with every assignment, so a version
        built earlier — before a retrain finished, or before a restart —
        misses the assignments made since.
        """
        rows = self._db.query_participants(
            ["processed_data", "treatment"], [Predicate.ASSIGNED], order_by="created_at"
        )
        missing = rows[model.metadata.n_training_samples :]
        if missing:
            names = self._preprocessor.feature_names
            model.absorb(
                [
                    Observation(features_to_array(r["processed_data"], names), r["treatment"])
                    for r in missing
                ]
            )
            logger.info("Absorbed %d assignments made after the loaded version", len(missing))

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> AssignmentResult:
        """Preprocess covariates, assign a treatment, and persist the result.

        Raises:
            RuntimeError: If no model is loaded.
            ValueError: If the covariates fail validation.
        """
        encoded = self._preprocessor.encode(covariates)

        with self._lock:
            model = self.model
            existing = self._db.get_participant(participant_id, ["treatment"])
            if existing is not None and existing.get("treatment") is not None:
                logger.info("Returning existing assignment for participant %s", participant_id)
                return model.result_type.from_label(existing["treatment"])

            features = self._preprocessor.graph.partial_fit_transform(encoded)
            index = None
            if model.uses_assignment_index:
                assert self._model_version is not None
                index = self._db.count_assigned(self._model_version)
            result = model.assign(features, key=participant_id, assignment_index=index)
            fields: dict[str, Any] = {
                "raw_data": covariates,
                "processed_data": self._preprocessor.as_dict(features),
                "treatment": result.to_label(),
                "model_version": self._model_version,
            }
            if model.last_assignment_probs is not None:
                fields["assignment_probs"] = model.last_assignment_probs
            self._db.upsert_participant(participant_id, fields)

        logger.info("Assigned %s to participant %s", result, participant_id)
        return result

    def preprocessor_state(self) -> str:
        """JSON snapshot of the preprocessor's learned state."""
        with self._lock:
            return self._preprocessor.to_json()

    def save_preprocessor(self) -> None:
        """Store the current preprocessor state with the loaded model version.

        Raises:
            RuntimeError: If no model version is loaded.
        """
        with self._lock:
            if self._model_version is None:
                msg = "No model loaded — cannot save preprocessor state"
                raise RuntimeError(msg)
            version, data = self._model_version, self._preprocessor.to_json()
        self._db.set_preprocessor(version, data)
        logger.info("Saved preprocessor state for version %s", version)

    def predict(self, covariates: dict[str, Any]) -> dict[str, float]:
        """Treatment probabilities for raw *covariates*, without assigning or learning."""
        encoded = self._preprocessor.encode(covariates)
        with self._lock:
            return self.model.compute_treatment_probs(self._preprocessor.graph.transform(encoded))

    def validate(self, covariates: dict[str, Any]) -> None:
        """Raise ``ValueError`` if *covariates* fail validation (nothing is recorded)."""
        self._preprocessor.encode(covariates)

    def record_response(self, participant_id: str, response: Any) -> bool:
        """Validate and store a participant's response; the server stamps its time.

        The response is checked against the loaded model
        (:meth:`BaseModel.validate_response`) and the config's ``outcome``
        block, so a bad value is rejected here instead of breaking a later
        model update.  A response is written once: resubmitting the stored
        one is a no-op and a different one is a conflict.

        Returns:
            ``True`` if the response was stored, ``False`` for a retry of
            the stored one.

        Raises:
            UnsupportedSubmissionError: If the model is an
                :class:`ObservationStreamModel`, whose outcomes go through
                :meth:`record_observations` only.
            KeyError: If the participant has not been assigned.
            ValueError: If the response is invalid.
            ResponseAlreadyRecordedError: If a different response is already stored.
        """
        model = self.model
        if isinstance(model, ObservationStreamModel):
            msg = (
                f"{type(model).__name__} takes independently keyed observations, "
                "not a participant-level response"
            )
            raise UnsupportedSubmissionError(msg)
        row = self._assigned(participant_id, ["treatment"])
        model.validate_response(row["treatment"], response)
        if self._config.outcome is not None:
            self._config.outcome.validate_response(response)
        try:
            self._db.record_response(participant_id, response)
        except ResponseAlreadyRecordedError:
            stored = self._db.get_participant(participant_id, ["response"])
            if stored is not None and _canonical(stored["response"]) == _canonical(response):
                return False
            raise
        return True

    def record_observations(
        self, participant_id: str, observations: Sequence[tuple[str, Any]]
    ) -> ObservationWrite:
        """Validate and store independently keyed outcomes for an observation-stream model.

        The whole request is validated against the participant's stored
        treatment before anything is written, then stored in one
        transaction.  Identical retries are no-ops; a changed value revises
        the stored one without counting as a new unit.

        Raises:
            UnsupportedSubmissionError: If the model does not take observations.
            KeyError: If the participant has not been assigned.
            ValueError: If an id is repeated or does not belong to the
                assignment, or a value is invalid.
        """
        model = self.model
        if not isinstance(model, ObservationStreamModel):
            msg = f"{type(model).__name__} does not accept independent observations"
            raise UnsupportedSubmissionError(msg)
        if not observations:
            msg = "At least one observation is required"
            raise ValueError(msg)
        ids = [observation_id for observation_id, _ in observations]
        if len(ids) != len(set(ids)):
            msg = "Observation IDs must be unique within a submission"
            raise ValueError(msg)
        treatment = self._assigned(participant_id, ["treatment"])["treatment"]
        for observation_id, response in observations:
            model.validate_observation(treatment, observation_id, response)
        return self._db.upsert_observations(participant_id, observations)

    def register_uniform_fallback(self, participant_id: str, treatment: str) -> DiscreteAssignment:
        """Register a batch the client drew uniformly because it could not get an assignment.

        An availability contingency for models that override
        :meth:`BaseModel.uniform_fallback` (the pair-batch models; see
        :meth:`PairBatchModel.uniform_fallback` for what they accept).  The
        row records ``"assignment_method": "browser_uniform_fallback"`` in
        ``raw_data`` (next to any covariates already stored, which are
        kept with their ``processed_data``), the uniform distribution as
        ``assignment_probs`` and no model version.  Registering the same
        batch again is a no-op.  A different existing assignment is
        replaced only if it was made by the service and has no response or
        observation yet (its result was lost in transit); otherwise the
        conflict is raised.

        Raises:
            UnsupportedSubmissionError: If the model takes no fallback now.
            InvalidFallbackError: If the batch is not a valid uniform draw.
            AssignmentConflictError: If the participant already has a
                different fallback, or outcomes for another assignment.
        """
        with self._lock:
            model = self.model
            if type(model).uniform_fallback is BaseModel.uniform_fallback:
                msg = f"{type(model).__name__} does not accept fallback assignments"
                raise UnsupportedSubmissionError(msg)
            try:
                canonical = model.uniform_fallback(treatment)
            except ValueError as exc:
                raise InvalidFallbackError(str(exc)) from exc
            existing = self._db.get_participant(
                participant_id, ["treatment", "raw_data", "processed_data", "response"]
            )
            if existing is not None and existing["treatment"] is not None:
                if model.canonical_treatment(existing["treatment"]) == canonical:
                    return DiscreteAssignment(existing["treatment"])
                raw = existing["raw_data"]
                if (
                    (isinstance(raw, dict) and raw.get(ASSIGNMENT_METHOD_KEY) == UNIFORM_FALLBACK)
                    or existing["response"] is not None
                    or self._db.has_observations(participant_id)
                ):
                    msg = f"Participant {participant_id!r} already has another assignment"
                    raise AssignmentConflictError(msg)
            if not model.allows_uniform_fallback:
                msg = f"{type(model).__name__} does not accept a uniform fallback at this stage"
                raise UnsupportedSubmissionError(msg)
            fields: dict[str, Any] = {
                "raw_data": {ASSIGNMENT_METHOD_KEY: UNIFORM_FALLBACK},
                "treatment": canonical,
                "assignment_probs": model.uniform_probs(),
                "model_version": None,
            }
            # Keep the covariates of a row the service already has: the
            # preprocessor learned from them.
            if existing is not None and isinstance(existing["raw_data"], dict):
                fields["raw_data"] = {**existing["raw_data"], **fields["raw_data"]}
            if existing is None or existing["processed_data"] is None:
                fields["processed_data"] = {}
            self._db.upsert_participant(participant_id, fields)
        logger.warning(
            "Registered a uniform fallback assignment for participant %s", participant_id
        )
        return DiscreteAssignment(canonical)

    def _assigned(self, participant_id: str, fields: list[str]) -> dict[str, Any]:
        row = self._db.get_participant(participant_id, fields)
        if row is None or row.get("treatment") is None:
            msg = f"Participant {participant_id!r} has not been assigned"
            raise KeyError(msg)
        return row

    @property
    def model(self) -> BaseModel:
        """The loaded model.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        return self._model

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version

    @property
    def feature_names(self) -> list[str]:
        """Names of the model-input features."""
        return self._preprocessor.feature_names


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
