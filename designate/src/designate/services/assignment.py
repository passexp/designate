"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import json
import logging
import random
from typing import Any

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.models import model_from_dict
from designate.models.base import BaseModel
from designate.preprocessing import preprocess_covariates
from designate.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class AssignmentService:
    """Load a model from storage and assign treatments.

    This service is **synchronous** — no threads, queues, or polling.
    The runner is responsible for any async orchestration around it.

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

    def load_model(self, version: str | None = None) -> None:
        """Load a model from storage.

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
        model = model_from_dict(json.loads(data))

        if not isinstance(model, BaseModel):
            msg = f"Loaded object is not a BaseModel: {type(model)}"
            raise TypeError(msg)

        self._model = model
        self._model_version = version
        logger.info("Loaded model version %s (%s)", version, model.metadata.model_type)

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> str:
        """Preprocess covariates, compute probabilities, sample treatment.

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

        # Preprocess
        processed = preprocess_covariates(covariates, self._config)

        # Compute probabilities
        probs = self._model.compute_treatment_probs(processed)

        # Sample treatment
        treatments = list(probs.keys())
        weights = [probs[t] for t in treatments]
        treatment = random.choices(treatments, weights=weights, k=1)[0]

        # Persist
        self._db.upsert_participant(
            participant_id,
            {
                "raw_data": covariates,
                "processed_data": processed,
                "treatment": treatment,
                "assignment_probs": probs,
                "model_version": self._model_version,
            },
        )

        logger.info("Assigned %s to participant %s", treatment, participant_id)
        return treatment

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version
