"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate
from designate.models.base import AssignmentTimeModel, BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import Preprocessor, features_to_array
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult, Observation

logger = logging.getLogger(__name__)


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
            RuntimeError: If no model versions are recorded.
        """
        record = self._db.get_version(version) if version else self._db.latest_version()
        if record is None:
            msg = "No model versions available"
            raise RuntimeError(msg)
        model = deserialize_model(self._storage.load_model(record.version))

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
            result = model.assign(features, key=participant_id)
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

    def record_response(self, participant_id: str, response: Any) -> datetime:
        """Validate and store a participant's response; the server stamps its time.

        The response is checked against the loaded model
        (:meth:`BaseModel.validate_response`) and the config's ``outcome``
        block, so a bad value is rejected here instead of breaking a later
        model update.

        Returns:
            The recorded ``response_time``.

        Raises:
            KeyError: If the participant has not been assigned.
            ValueError: If the response is invalid.
            ResponseAlreadyRecordedError: If a response is already stored.
        """
        row = self._db.get_participant(participant_id, ["treatment"])
        if row is None or row.get("treatment") is None:
            msg = f"Participant {participant_id!r} has not been assigned"
            raise KeyError(msg)
        self.model.validate_response(row["treatment"], response)
        if self._config.outcome is not None:
            self._config.outcome.validate_response(response)
        return self._db.record_response(participant_id, response)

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
