"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import logging
import threading
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import Preprocessor
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult

logger = logging.getLogger(__name__)


class AssignmentService:
    """Load a model from storage and assign treatments.

    This service is **synchronous** — no threads, queues, or polling.
    The runner is responsible for any async orchestration around it.

    The service owns the experiment's :class:`Preprocessor`, whose feature
    graph learns incrementally from every assigned participant.  Its state
    is restored once, from the first model version loaded, and then lives
    here: later :meth:`load_model` calls swap only the model, so model
    refreshes never discard accumulated statistics.  :meth:`save_preprocessor`
    checkpoints it to storage.

    Thread-safety
    -------------
    **Thread-safe.**  Model, preprocessor state and model version are
    guarded by one ``threading.Lock``; ``assign()`` holds it for the whole
    read → assign → persist sequence, so duplicate submissions cannot
    double-assign.

    Args:
        config: Experiment configuration.
        db: Database backend for persisting assignment results.
        storage: Storage backend for loading model artifacts.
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
        """Load a model version from storage (the latest if *version* is ``None``).

        On the first load, the preprocessor state saved with that version
        (if any) is restored as well.

        Raises:
            KeyError: If the requested version does not exist.
            RuntimeError: If no model versions are available.
        """
        if version is None:
            version = self._storage.get_latest_version()
            if version is None:
                msg = "No model versions available in storage"
                raise RuntimeError(msg)

        model = deserialize_model(self._storage.load_model(version))
        saved_state = None
        if self._model is None:
            try:
                saved_state = self._storage.load_normalizer(version).decode()
            except KeyError:
                logger.debug("No saved preprocessor state for version %s", version)

        with self._lock:
            self._model = model
            self._model_version = version
            if saved_state is not None:
                self._preprocessor.load_json(saved_state)

        logger.info("Loaded model version %s (%s)", version, type(model).__name__)

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> AssignmentResult:
        """Preprocess covariates, assign a treatment, and persist the result.

        Raises:
            RuntimeError: If no model is loaded.
            ValueError: If the covariates fail validation.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        encoded = self._preprocessor.encode(covariates)

        with self._lock:
            existing = self._db.get_participant(participant_id, ["treatment"])
            if existing is not None and existing.get("treatment") is not None:
                logger.info("Returning existing assignment for participant %s", participant_id)
                return self._model.result_type.from_label(existing["treatment"])

            features = self._preprocessor.graph.partial_fit_transform(encoded)
            result = self._model.assign_treatment(features)
            fields: dict[str, Any] = {
                "raw_data": covariates,
                "processed_data": self._preprocessor.as_dict(features),
                "treatment": result.to_label(),
                "model_version": self._model_version,
            }
            if self._model.last_assignment_probs is not None:
                fields["assignment_probs"] = self._model.last_assignment_probs
            self._db.upsert_participant(participant_id, fields)

        logger.info("Assigned %s to participant %s", result, participant_id)
        return result

    def save_preprocessor(self, version: str | None = None) -> None:
        """Checkpoint the preprocessor state under *version* (default: the loaded one).

        Raises:
            RuntimeError: If no version is loaded and none is given.
        """
        with self._lock:
            version = version or self._model_version
            if version is None:
                msg = "No model loaded — cannot save preprocessor state"
                raise RuntimeError(msg)
            data = self._preprocessor.to_json().encode()
        self._storage.save_normalizer(version, data)
        logger.info("Saved preprocessor state for version %s", version)

    def predict(self, covariates: dict[str, Any]) -> dict[str, float]:
        """Treatment probabilities for raw *covariates*, without assigning or learning."""
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        encoded = self._preprocessor.encode(covariates)
        with self._lock:
            return self._model.compute_treatment_probs(self._preprocessor.graph.transform(encoded))

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version

    @property
    def feature_names(self) -> list[str]:
        """Names of the model-input features."""
        return self._preprocessor.feature_names
