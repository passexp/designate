"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
from onorm.normalization_base import Normalizer

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend
from designate.models.base import BaseModel
from designate.models.serialization import deserialize_model
from designate.preprocessing import (
    build_encoders,
    build_normalizers,
    build_pipeline,
    covariates_to_array,
    get_feature_order,
    get_normalizable_names,
    preprocess_covariates,
)
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult, DiscreteAssignment
from onorm import MinMaxScaler, Pipeline, QuantileTransformer, StandardScaler, Winsorizer

_NORMALIZER_CLASS_MAP: dict[str, type[Normalizer]] = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "Winsorizer": Winsorizer,
    "QuantileTransformer": QuantileTransformer,
    "Pipeline": Pipeline,
}


def _normalizer_from_dict(data: dict[str, Any]) -> Normalizer:
    """Deserialize a normalizer from a dict, dispatching by class name."""
    cls_name = data.get("class", "")
    cls = _NORMALIZER_CLASS_MAP.get(cls_name)
    if cls is None:
        msg = f"Unknown normalizer class: {cls_name}"
        raise ValueError(msg)
    return cls.from_dict(data)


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
        self._normalizable_names: list[str] = get_normalizable_names(config)
        self._feature_order: list[str] = get_feature_order(config)
        self._lock = threading.Lock()

        # Build cached encoders for categorical covariates (stateless, no persistence needed)
        self._encoders = build_encoders(config)

        # Try a single multi-dimensional pipeline first (all covariates share
        # one method).  If that fails, fall back to per-covariate normalizers.
        self._pipeline: Pipeline | None = None
        self._normalizers: dict[str, Normalizer] | None = None
        try:
            self._pipeline = build_pipeline(config)
        except ValueError:
            normalizers = build_normalizers(config)
            self._normalizers = normalizers if normalizers else None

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
        normalizers: dict[str, Normalizer] | None = self._normalizers
        if self._normalizable_names:
            try:
                norm_data = self._storage.load_normalizer(version)
                blob = norm_data.decode()
                # Persisted state is either a Pipeline JSON or a dict of
                # per-covariate normalizers, distinguished by the top-level key.
                import json

                parsed = json.loads(blob)
                if "normalizers" in parsed:
                    normalizers = {
                        name: _normalizer_from_dict(state)
                        for name, state in parsed["normalizers"].items()
                    }
                    pipeline = None
                    logger.debug("Loaded per-covariate normalizers for version %s", version)
                else:
                    pipeline = Pipeline.from_json(blob)
                    normalizers = None
                    logger.debug("Loaded normalizer pipeline for version %s", version)
            except KeyError:
                # No persisted normalizer — start fresh
                try:
                    pipeline = build_pipeline(self._config)
                    normalizers = None
                except ValueError:
                    norms = build_normalizers(self._config)
                    normalizers = norms if norms else None
                    pipeline = None
                logger.debug("No persisted normalizer for version %s, using fresh", version)

        # Swap model and normalizer state atomically under the lock so
        # in-flight assignments see a consistent set.
        with self._lock:
            self._model = model
            self._model_version = version
            self._pipeline = pipeline
            self._normalizers = normalizers

        logger.info("Loaded model version %s (%s)", version, model.metadata.model_type)

    def assign(self, participant_id: str, covariates: dict[str, Any]) -> AssignmentResult:
        """Preprocess covariates, normalize, compute probabilities, sample treatment.

        The result is persisted to the database via ``upsert_participant``.

        Args:
            participant_id: Unique participant identifier.
            covariates: Raw covariate values.

        Returns:
            A typed assignment result (e.g. ``DiscreteAssignment``).

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)

        # Preprocess (validate + encode) — pure function, no shared state
        processed = preprocess_covariates(covariates, self._config, encoders=self._encoders)

        # Lock protects the mutable Pipeline and Model state from
        # concurrent access when the runner dispatches assignments to
        # a ThreadPoolExecutor.  The duplicate check must be inside the
        # lock so the read→assign→persist sequence is atomic — otherwise
        # two threads can both see existing=None and double-assign.
        with self._lock:
            # Reject duplicate submissions — return existing assignment
            existing = self._db.get_participant(participant_id, ["treatment", "model_version"])
            if existing is not None and existing.get("treatment") is not None:
                logger.info("Returning existing assignment for participant %s", participant_id)
                return DiscreteAssignment(label=existing["treatment"])

            # Normalize if pipeline or per-covariate normalizers are configured
            if self._pipeline is not None and self._normalizable_names:
                x = np.array([processed[name] for name in self._normalizable_names])
                x_norm = self._pipeline.partial_fit_transform(x)
                for i, name in enumerate(self._normalizable_names):
                    processed[name] = float(x_norm[i])
            elif self._normalizers is not None:
                for name, norm in self._normalizers.items():
                    if name in processed:
                        x = np.array([processed[name]])
                        x_norm = norm.partial_fit_transform(x)
                        processed[name] = float(x_norm[0])

            # Assign treatment — models that couple assignment with state
            # update (BWD) override assign_treatment directly; bandit models
            # use the default compute_treatment_probs → random.choices path.
            covariates_array = covariates_to_array(processed, self._feature_order)
            result = self._model.assign_treatment(covariates_array)
            assignment_probs = self._model.last_assignment_probs

            # Extract the storable label from the typed result
            treatment_str = result.label if isinstance(result, DiscreteAssignment) else str(result)

            # Persist inside the lock so the full read→assign→persist
            # sequence is atomic, preventing duplicate assignments.
            fields: dict[str, Any] = {
                "raw_data": covariates,
                "processed_data": processed,
                "treatment": treatment_str,
                "model_version": self._model_version,
            }
            if assignment_probs is not None:
                fields["assignment_probs"] = assignment_probs
            self._db.upsert_participant(participant_id, fields)

        logger.info("Assigned %s to participant %s", result, participant_id)
        return result

    def save_normalizer(self, version: str | None = None) -> None:
        """Persist the current normalizer state to storage.

        Supports both single-pipeline and per-covariate normalizer modes.
        Should be called after a batch of assignments to checkpoint the
        normalizer alongside the current model version.

        Args:
            version: Version to save under.  Defaults to the currently
                loaded model version.

        Raises:
            RuntimeError: If no model version is loaded and *version* is
                not provided.
        """
        version = version or self._model_version
        if version is None:
            msg = "No model loaded — cannot save normalizer"
            raise RuntimeError(msg)
        if self._pipeline is not None:
            self._storage.save_normalizer(
                version,
                self._pipeline.to_json().encode(),
            )
        elif self._normalizers is not None:
            import json

            blob = json.dumps(
                {"normalizers": {name: n.to_dict() for name, n in self._normalizers.items()}}
            )
            self._storage.save_normalizer(version, blob.encode())
        else:
            return
        logger.info("Saved normalizer state for version %s", version)

    def predict(self, processed_covariates: dict[str, float]) -> dict[str, float]:
        """Compute treatment probabilities without assigning or persisting.

        Unlike ``assign``, this does **not** update normalizer state, mutate
        the model, or write to the database.  It is intended for read-only
        inspection of the model's current behaviour.

        Args:
            processed_covariates: Already-preprocessed covariate values
                (output of ``preprocess_covariates``).

        Returns:
            Dictionary mapping treatment labels to probabilities.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        covariates_array = covariates_to_array(processed_covariates, self._feature_order)
        return self._model.compute_treatment_probs(covariates_array)

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version
