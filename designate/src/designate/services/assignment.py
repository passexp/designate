"""Synchronous assignment service — load model, assign treatment."""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

from onorm.normalization_base import Normalizer

from designate.config.schema import ExperimentConfig
from designate.db.base import DatabaseBackend, Predicate
from designate.models.base import BaseModel
from designate.models.bt_set_disagreement import (
    BTBatchAssignment,
    decode_batch_assignment,
    encode_batch_assignment,
)
from designate.models.serialization import deserialize_model
from designate.preprocessing import (
    build_encoders,
    build_normalizers,
    build_pipeline,
    covariates_to_array,
    get_feature_order,
    get_normalizable_names,
    normalize_covariates,
    preprocess_covariates,
)
from designate.storage.base import StorageBackend
from designate.types import AssignmentResult, DiscreteAssignment
from onorm import Pipeline, normalizer_from_dict

logger = logging.getLogger(__name__)


class AssignmentConflictError(ValueError):
    """Raised when a fallback registration conflicts with an existing assignment."""


class AssignmentService:
    """Load a model from storage and assign treatments.

    This service is **synchronous** — no threads, queues, or polling.
    The runner is responsible for any async orchestration around it.

    If the experiment config includes normalization settings for any
    covariates, the service maintains an onorm ``Pipeline`` that is
    incrementally updated (``partial_fit_transform``) on each assignment.
    The pipeline state is persisted alongside the model version in
    storage.

    Thread-safety
    -------------
    **Thread-safe.**  All mutable state (model, pipeline, normalizers, and
    model version) is protected by an internal ``threading.Lock``.

    * ``assign()`` acquires the lock for the full read → assign → persist
      sequence, so concurrent calls from a ``ThreadPoolExecutor`` are safe
      and duplicate assignments are prevented.
    * ``load_model()`` swaps model and normalizer state atomically under
      the same lock, so in-flight assignments always see a consistent set.
    * ``save_normalizer()`` acquires the lock to snapshot a consistent
      normalizer state, preventing torn reads during concurrent assigns.
    * ``predict()`` acquires the lock to read a consistent model snapshot,
      preventing torn reads during concurrent model swaps or assigns.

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

        Note:
            Storage reads and deserialization happen outside the internal
            lock; only the final state swap is atomic.  If two concurrent
            calls supply different versions, the last caller to acquire
            the lock wins — which may not be the chronologically latest
            version.  The ``AsyncOrchestrator`` serializes all load calls
            behind its own ``asyncio.Lock`` to prevent this.  Direct
            users of ``AssignmentService`` should ensure at most one
            ``load_model()`` call is in flight at a time.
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
                        name: normalizer_from_dict(state)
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
            normalize_covariates(
                processed, self._pipeline, self._normalizers, self._normalizable_names
            )

            # Assign treatment — models that couple assignment with state
            # update (BWD) override assign_treatment directly; bandit models
            # use the default compute_treatment_probs → random.choices path.
            covariates_array = covariates_to_array(processed, self._feature_order)
            if self._model.uses_assignment_index:
                if self._model_version is None:
                    raise RuntimeError("Indexed assignment requires a loaded model version")
                assignment_index = self._db.count_participants(
                    where={
                        Predicate.MODEL_VERSION_EQUALS: self._model_version,
                        Predicate.TREATMENT_IS_NOT_NULL: True,
                    }
                )
                result = self._model.assign_treatment_at(
                    covariates_array,
                    assignment_index,
                )
            else:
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

    def register_uniform_fallback(
        self,
        participant_id: str,
        treatment: str,
    ) -> DiscreteAssignment:
        """Validate and atomically register a browser-generated uniform BT batch.

        The response endpoints use this as an availability contingency for a
        browser that could not obtain an adaptive assignment.  The batch must
        contain the configured number of distinct, in-universe pairs and must
        report the exact nominal and sequential without-replacement uniform
        probabilities.  Semantically identical retries are idempotent; an
        existing adaptive assignment may be replaced only before any response
        or independent observation is stored.  A different previously
        registered fallback is never overwritten.
        """
        batch = decode_batch_assignment(treatment)
        canonical_treatment = encode_batch_assignment(batch)

        with self._lock:
            if self._model is None:
                raise RuntimeError("No model loaded — call load_model() first")

            pair_labels = tuple(self._config.treatments.labels or ())
            batch_size = getattr(self._model, "batch_size", None)
            _validate_uniform_fallback_batch(
                batch,
                pair_labels=pair_labels,
                batch_size=batch_size,
            )

            existing = self._db.get_participant(
                participant_id,
                ["treatment", "model_version", "raw_data", "response"],
            )
            if existing is not None and existing.get("treatment") is not None:
                try:
                    existing_treatment = encode_batch_assignment(
                        decode_batch_assignment(existing["treatment"])
                    )
                except ValueError:
                    existing_treatment = existing["treatment"]
                if existing_treatment == canonical_treatment:
                    return DiscreteAssignment(label=existing_treatment)

                raw_data = existing.get("raw_data")
                existing_method = (
                    raw_data.get("assignment_method") if isinstance(raw_data, dict) else None
                )
                has_outcomes = (
                    existing.get("response") is not None
                    or self._db.count_participant_observations(participant_id) > 0
                )
                if existing_method == "browser_uniform_fallback" or has_outcomes:
                    raise AssignmentConflictError(participant_id)

            if getattr(self._model, "phase", None) == "evaluation":
                raise ValueError("Uniform fallback is unavailable after the selection stage")

            uniform_probability = 1 / len(pair_labels)
            self._db.upsert_participant(
                participant_id,
                {
                    "raw_data": {"assignment_method": "browser_uniform_fallback"},
                    "processed_data": {},
                    "treatment": canonical_treatment,
                    "assignment_probs": dict.fromkeys(pair_labels, uniform_probability),
                    "model_version": None,
                },
            )

        logger.warning("Registered browser uniform fallback for participant %s", participant_id)
        return DiscreteAssignment(label=canonical_treatment)

    def validate_response(self, treatment: str, response: Any) -> None:
        """Validate an observation using the currently loaded model.

        The model hook is read-only and runs under the assignment-service lock
        so validation cannot race with a model reload.
        """
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        with self._lock:
            self._model.validate_response(treatment, response)

    @property
    def uses_observation_stream(self) -> bool:
        """Whether the loaded model accepts independently stored observations."""
        with self._lock:
            return bool(self._model and self._model.uses_observation_stream)

    def validate_observation(
        self,
        treatment: str,
        observation_id: str,
        response: Any,
    ) -> None:
        """Validate one model-defined observation without mutating model state."""
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        with self._lock:
            self._model.validate_observation(treatment, observation_id, response)

    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        """Expand a complete response using the loaded model's contract."""
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        with self._lock:
            return self._model.expand_response(treatment, response)

    def save_normalizer(self, version: str | None = None) -> None:
        """Persist the current normalizer state to storage.

        Supports both single-pipeline and per-covariate normalizer modes.
        Should be called after a batch of assignments to checkpoint the
        normalizer alongside the current model version.

        The lock is held while snapshotting normalizer state to prevent
        torn reads from concurrent ``assign()`` or ``load_model()`` calls.
        The actual storage write happens outside the lock since it only
        touches the (unshared) storage backend.

        Args:
            version: Version to save under.  Defaults to the currently
                loaded model version.

        Raises:
            RuntimeError: If no model version is loaded and *version* is
                not provided.
        """
        with self._lock:
            version = version or self._model_version
            if version is None:
                msg = "No model loaded — cannot save normalizer"
                raise RuntimeError(msg)
            if self._pipeline is not None:
                data = self._pipeline.to_json().encode()
            elif self._normalizers is not None:
                import json

                data = json.dumps(
                    {"normalizers": {name: n.to_dict() for name, n in self._normalizers.items()}}
                ).encode()
            else:
                return

        self._storage.save_normalizer(version, data)
        logger.info("Saved normalizer state for version %s", version)

    def predict(self, processed_covariates: dict[str, float]) -> dict[str, float]:
        """Compute treatment probabilities without assigning or persisting.

        Unlike ``assign``, this does **not** update normalizer state, mutate
        the model, or write to the database.  It is intended for read-only
        inspection of the model's current behaviour.

        The lock is acquired to ensure a consistent model snapshot is read,
        preventing torn reads during concurrent ``load_model()`` or
        ``assign()`` calls (some models mutate internal state on assign).

        Args:
            processed_covariates: Already-preprocessed covariate values
                (output of ``preprocess_covariates``).

        Returns:
            Dictionary mapping treatment labels to probabilities.

        Raises:
            RuntimeError: If no model is loaded.
        """
        # Safe outside lock: _model transitions None→model, never back to None.
        if self._model is None:
            msg = "No model loaded — call load_model() first"
            raise RuntimeError(msg)
        covariates_array = covariates_to_array(processed_covariates, self._feature_order)
        with self._lock:
            return self._model.compute_treatment_probs(covariates_array)

    @property
    def model_version(self) -> str | None:
        """Currently loaded model version, or ``None``."""
        return self._model_version


def _validate_uniform_fallback_batch(
    batch: BTBatchAssignment,
    *,
    pair_labels: tuple[str, ...],
    batch_size: Any,
) -> None:
    """Validate a uniform sample-without-replacement BT assignment payload."""
    if not pair_labels:
        raise ValueError("Uniform fallback requires configured discrete pair labels")
    if len(set(pair_labels)) != len(pair_labels):
        raise ValueError("Uniform fallback requires unique configured pair labels")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Uniform fallback requires a positive model batch size")
    if len(batch.pair_ids) != batch_size:
        raise ValueError(
            f"Uniform fallback batch has {len(batch.pair_ids)} pairs; expected {batch_size}"
        )
    pair_universe = set(pair_labels)
    unknown = [pair_id for pair_id in batch.pair_ids if pair_id not in pair_universe]
    if unknown:
        raise ValueError(f"Uniform fallback contains unknown pair IDs: {unknown}")

    pair_count = len(pair_labels)
    nominal_probability = 1 / pair_count
    for slot, (nominal, conditional) in enumerate(
        zip(
            batch.nominal_probabilities,
            batch.conditional_probabilities,
            strict=True,
        )
    ):
        conditional_probability = 1 / (pair_count - slot)
        if not math.isclose(nominal, nominal_probability, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"Uniform fallback has an invalid nominal probability in slot {slot + 1}"
            )
        if not math.isclose(
            conditional,
            conditional_probability,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Uniform fallback has an invalid conditional probability in slot {slot + 1}"
            )
