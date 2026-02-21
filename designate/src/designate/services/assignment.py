"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import build_pipeline, get_normalizable_names, preprocess_covariates
from designate.storage.base import StorageBackend
from onorm import Pipeline

logger = logging.getLogger(__name__)


class AssignmentService:
    """Load a model from storage and assign treatments.

    This service is **synchronous** — no threads, queues, or polling.
    The runner is responsible for any async orchestration around it.

    If the experiment config includes normalization settings for any
    covariates, the service maintains an onorm ``Pipeline`` that is
    incrementally updated (``partial_fit_transform``) on each assignment.
    The pipeline state is persisted alongside the model version in
    storage.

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
        self._pipeline: Pipeline | None = build_pipeline(config)
        self._normalizable_names: list[str] = get_normalizable_names(config)
        self._lock = threading.Lock()

    def load_model(self, version: str | None = None) -> None:
        """Load a model from storage.

        Also loads the normalizer pipeline state for that version if one
        exists in storage.

        Args:
            version: Specific version to load.  If ``None``, loads the
                latest version from storage.

        Raises:
            KeyError: If the requested version does not exist.
            RuntimeError: If no model versions are available.
        """
        if version is None:
            version = self._storage.get_latest_version()
            if version is None:
                msg = "No model versions available in storage"
                raise RuntimeError(msg)

        data = self._storage.load_model(version)
        model = deserialize_model(data)

        if not isinstance(model, BaseModel):
            msg = f"Loaded object is not a BaseModel: {type(model)}"
            raise TypeError(msg)

        # Try to load persisted normalizer state
        pipeline: Pipeline | None = self._pipeline
        if self._normalizable_names:
            try:
                norm_data = self._storage.load_normalizer(version)
                pipeline = Pipeline.from_json(norm_data.decode())
                logger.debug("Loaded normalizer pipeline for version %s", version)
            except KeyError:
                # No persisted normalizer — start fresh
                pipeline = build_pipeline(self._config)
                logger.debug(
                    "No persisted normalizer for version %s, using fresh pipeline", version
                )

        # Swap model and pipeline atomically under the lock so in-flight
        # assignments see a consistent pair.
        with self._lock:
            self._model = model
            self._model_version = version
            self._pipeline = pipeline

        logger.info("Loaded model version %s (%s)", version, model.metadata.model_type)

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> str:
        """Preprocess covariates, normalize, compute probabilities, sample treatment.

        The result is persisted to the database via ``upsert_participant``.

        Args:
            participant_id: Unique participant identifier.
            covariates: Raw covariate values.

        Returns:
            The assigned treatment label.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)

        # Reject duplicate submissions — return existing assignment
        existing = self._db.get_participant(participant_id, ["treatment", "model_version"])
        if existing is not None and existing.get("treatment") is not None:
            logger.info("Returning existing assignment for participant %s", participant_id)
            return existing["treatment"]

        # Preprocess (validate + encode) — pure function, no shared state
        processed = preprocess_covariates(covariates, self._config)

        # Lock protects the mutable Pipeline and Model state from
        # concurrent access when the runner dispatches assignments to
        # a ThreadPoolExecutor.
        with self._lock:
            # Normalize if pipeline is configured
            if self._pipeline is not None and self._normalizable_names:
                x = np.array([processed[name] for name in self._normalizable_names])
                x_norm = self._pipeline.partial_fit_transform(x)
                for i, name in enumerate(self._normalizable_names):
                    processed[name] = float(x_norm[i])

            # Assign treatment — models that couple assignment with state
            # update (BWD) override assign_treatment directly; bandit models
            # use the default compute_treatment_probs → random.choices path.
            treatment = self._model.assign_treatment(processed)

        # Persist (DB has its own thread-safety via per-thread connections)
        self._db.upsert_participant(
            participant_id,
            {
                "raw_data": covariates,
                "processed_data": processed,
                "treatment": treatment,
                "model_version": self._model_version,
            },
        )

        logger.info("Assigned %s to participant %s", treatment, participant_id)
        return treatment

    def save_normalizer(self) -> None:
        """Persist the current normalizer pipeline state to storage.

        Should be called after a batch of assignments to checkpoint the
        normalizer alongside the current model version.

        Raises:
            RuntimeError: If no model version is loaded or no pipeline exists.
        """
        if self._model_version is None:
            msg = "No model loaded — cannot save normalizer"
            raise RuntimeError(msg)
        if self._pipeline is None:
            return
        self._storage.save_normalizer(
            self._model_version,
            self._pipeline.to_json().encode(),
        )
        logger.info("Saved normalizer pipeline for version %s", self._model_version)

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version
