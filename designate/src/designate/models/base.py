"""
Base model interface for treatment assignment models.

This module defines the abstract base class that all treatment assignment
models must implement, ensuring a consistent interface for model training,
inference, and serialization.
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np

from designate.types import (
    AssignmentResult,
    Covariates,
    CovariatesBatch,
    DiscreteAssignment,
    Response,
)

logger = logging.getLogger(__name__)


class UpdateSemantics(StrEnum):
    """When a model's internal state is updated with new information.

    ``STATIC`` — never updates.  Assignment probabilities are fixed at
    construction (e.g. ``FixedProbabilityModel``).

    ``ASSIGNMENT_TIME`` — state updates inside ``assign_treatment()``.
    The model learns from each participant's covariates at the moment of
    assignment, before any outcome is observed.  Training replay must use
    ``created_at`` ordering and include all assigned units (even those
    without responses).

    ``OUTCOME_TIME`` — state updates via ``partial_fit()`` when an outcome
    arrives.  Training replay must use ``response_time`` ordering and include
    only units with observed responses.
    """

    STATIC = "static"
    ASSIGNMENT_TIME = "assignment_time"
    OUTCOME_TIME = "outcome_time"


@dataclass
class ModelMetadata:
    """Metadata for a trained model."""

    version: str
    trained_at: datetime
    n_training_samples: int
    n_features: int | None = None
    feature_names: list[str] | None = None
    treatment_labels: list[str] | None = None
    model_type: str | None = None
    hyperparameters: dict[str, Any] | None = None
    training_metrics: dict[str, float] | None = None
    additional_info: dict[str, Any] | None = None


class BaseModel(ABC):
    """Abstract base class for all treatment assignment models.

    All models must implement ``train``, ``compute_treatment_probs``,
    ``to_dict``, and ``from_dict``.  Models that support online updates
    should override ``partial_fit`` (the default raises
    ``NotImplementedError``).

    Subclasses must declare which treatment structures they support via
    the ``supported_structures`` class variable.

    Mutation semantics
    ------------------
    Each model declares its ``update_semantics`` to indicate *when* its
    learned state changes.  The three method groups have different purity
    contracts:

    * **``compute_treatment_probs``** — **pure query**.  Must not mutate
      learned parameters or counters.  Advancing a ``numpy.random.Generator``
      for Monte Carlo sampling is acceptable because it does not alter the
      model's statistical state, but no treatment counts, posterior
      parameters, or walk states may change.
    * **``assign_treatment``** — **may mutate** for ``ASSIGNMENT_TIME``
      models (e.g. ``BWDModel``), which update internal state as an
      inseparable part of the assignment step.  ``STATIC`` and
      ``OUTCOME_TIME`` models use the default implementation, which only
      sets ``last_assignment_probs``.
    * **``partial_fit``** — **mutates** for ``OUTCOME_TIME`` models, which
      update posteriors or loss accumulators when an outcome is observed.
      ``ASSIGNMENT_TIME`` models should no-op here.  ``STATIC`` models
      raise ``NotImplementedError``.
    """

    supported_structures: ClassVar[frozenset[str]] = frozenset({"discrete"})
    update_semantics: ClassVar[UpdateSemantics] = UpdateSemantics.OUTCOME_TIME
    uses_observation_stream: ClassVar[bool] = False
    uses_assignment_index: ClassVar[bool] = False

    def __init__(self):
        """Initialize the model with default metadata."""
        self.metadata = ModelMetadata(
            version="unversioned",
            trained_at=datetime.now(UTC),
            n_training_samples=0,
            model_type=self.__class__.__name__,
        )
        self._is_trained = False
        self.last_assignment_probs: dict[str, float] | None = None

    @abstractmethod
    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs,
    ) -> None:
        """Train the model on historical data (batch).

        Args:
            covariates: 2-D float array of shape ``(N, D)`` where *N* is the
                number of participants and *D* is the feature dimension.
            treatments: List of assigned treatments for each participant.
            responses: Optional list of participant responses.
            **kwargs: Additional model-specific training parameters.
        """
        pass

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
    ) -> None:
        """Update model state with a single observation (**mutates state**).

        This is the online-learning entry point used by ``OUTCOME_TIME``
        models to incorporate observed outcomes.  ``ASSIGNMENT_TIME`` models
        should override with a no-op (their state updates happen inside
        ``assign_treatment`` instead).  ``STATIC`` models should leave
        the default, which raises ``NotImplementedError``.

        Args:
            covariates: 1-D float array of shape ``(D,)`` for one participant.
            treatment: The treatment that was assigned.
            response: The observed outcome (may be ``None`` for models
                that don't use responses).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support online updates via partial_fit"
        )

    def validate_response(self, treatment: str, response: Any) -> None:
        """Validate one response before it is persisted.

        Models with structured treatments or outcomes can override this hook
        to enforce their observation contract at ingestion time. The default
        accepts any JSON-compatible response, preserving the existing runner
        behavior for ordinary models.

        This method must not mutate model state.

        Args:
            treatment: The participant's stored treatment.
            response: The proposed response payload.

        Raises:
            ValueError: If the treatment/response observation is invalid.
        """
        return None

    def validate_observation(
        self,
        treatment: str,
        observation_id: str,
        response: Any,
    ) -> None:
        """Validate one independently persisted observation.

        Models that set ``uses_observation_stream=True`` override this hook to
        define how a model-owned structured treatment maps an observation ID
        to one response. The stored participant treatment remains the source
        of truth; clients submit only the ID and response.

        This method must not mutate model state.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support observation-stream responses"
        )

    def expand_response(self, treatment: str, response: Any) -> list[tuple[str, Any]]:
        """Expand a complete response into independently stored observations.

        This lets the ordinary complete-response endpoint act as an
        idempotent reconciliation path for observation-stream models.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support observation-stream responses"
        )

    def train_observations(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        observation_ids: list[str],
        responses: list[Any],
    ) -> None:
        """Rebuild model state from the latest independent observations.

        Observation-stream models receive one aligned entry per stored
        observation. A participant may therefore appear more than once.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support observation-stream training"
        )

    @abstractmethod
    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Compute treatment assignment probabilities (**pure query**).

        This method must not mutate learned parameters, counters, or walk
        states.  Advancing a ``numpy.random.Generator`` for Monte Carlo
        sampling is acceptable.  Callers may invoke this method repeatedly
        for inspection or logging without affecting future assignments.

        Args:
            processed_covariates: 1-D float array of shape ``(D,)``.

        Returns:
            Dictionary mapping treatment labels to probabilities summing to 1.0.
        """
        pass

    def assign_treatment(self, covariates: Covariates) -> AssignmentResult:
        """Assign a treatment for a single participant (**may mutate state**).

        The default implementation calls ``compute_treatment_probs`` and
        samples from the resulting distribution.  It only mutates
        ``last_assignment_probs``.

        ``ASSIGNMENT_TIME`` models (e.g. ``BWDModel``) **must** override
        this method to perform their state update atomically with the
        assignment decision — their learned parameters change here rather
        than in ``partial_fit``.

        After assignment, ``last_assignment_probs`` holds the probability
        dict that was used for sampling.

        Args:
            covariates: 1-D float array of shape ``(D,)``.

        Returns:
            A typed assignment result (e.g. ``DiscreteAssignment``).
        """
        probs = self.compute_treatment_probs(covariates)
        self.last_assignment_probs = probs
        treatments = list(probs.keys())
        weights = np.array([probs[t] for t in treatments])
        rng: np.random.Generator = getattr(self, "_rng", np.random.default_rng())
        label = treatments[int(rng.choice(len(treatments), p=weights / weights.sum()))]
        return DiscreteAssignment(label=label)

    def assign_treatment_at(
        self,
        covariates: Covariates,
        assignment_index: int,
    ) -> AssignmentResult:
        """Assign using a durable zero-based position within a model version.

        Models with a prespecified sequence can set ``uses_assignment_index`` and
        override this method. Other models retain their ordinary assignment
        behavior.
        """
        if assignment_index < 0:
            raise ValueError("assignment_index must be nonnegative")
        return self.assign_treatment(covariates)

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize the model to a JSON-compatible dictionary.

        Returns:
            Dictionary with keys ``"version"``, ``"class"``, ``"config"``,
            and ``"state"``.  Config holds hyperparameters; state holds
            learned parameters.
        """
        pass

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseModel":
        """Reconstruct a model from a dictionary produced by ``to_dict``.

        Args:
            data: Dictionary previously returned by ``to_dict()``.

        Returns:
            A fully restored model instance.
        """
        pass

    def get_metadata(self) -> ModelMetadata:
        """Return the model's metadata."""
        return self.metadata

    def is_trained(self) -> bool:
        """Check if the model has been trained."""
        return self._is_trained

    def validate_probabilities(self, probs: dict[str, float]) -> bool:
        """Validate that probabilities sum to 1 and are non-negative.

        Args:
            probs: Dictionary of treatment probabilities.

        Returns:
            True if probabilities are valid.

        Raises:
            ValueError: If probabilities are invalid.
        """
        total = sum(probs.values())
        if not (0.99 <= total <= 1.01):  # Allow small numerical errors
            raise ValueError(f"Probabilities sum to {total}, not 1.0")

        for treatment, prob in probs.items():
            if not (0 <= prob <= 1):
                raise ValueError(f"Invalid probability {prob} for treatment {treatment}")

        return True

    def export_for_assignment(self, output_dir: str, version: str) -> None:
        """Export the model in a format suitable for the assignment service.

        Writes ``model.json``, ``version.txt``, and ``metadata.json`` to
        *output_dir*.

        Args:
            output_dir: Directory where assignment files should be written.
            version: Version string for this model (e.g., "v20250717T063830").
        """
        if not self._is_trained:
            raise RuntimeError("Cannot export untrained model")

        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Exporting model to {output_dir}")

        try:
            # Save model as JSON via to_dict
            model_path = os.path.join(output_dir, "model.json")
            with open(model_path, "w") as f:
                json.dump(self.to_dict(), f, indent=2)
            logger.debug(f"Saved model to {model_path}")

            # Write version file
            version_path = os.path.join(output_dir, "version.txt")
            with open(version_path, "w") as f:
                f.write(version)
            logger.debug(f"Saved version file: {version}")

            # Write metadata as JSON
            metadata_path = os.path.join(output_dir, "metadata.json")
            metadata_dict = {
                "version": self.metadata.version,
                "trained_at": self.metadata.trained_at.isoformat(),
                "n_training_samples": self.metadata.n_training_samples,
                "n_features": self.metadata.n_features,
                "feature_names": self.metadata.feature_names,
                "treatment_labels": self.metadata.treatment_labels,
                "model_type": self.metadata.model_type,
                "hyperparameters": self.metadata.hyperparameters,
                "training_metrics": self.metadata.training_metrics,
            }
            with open(metadata_path, "w") as f:
                json.dump(metadata_dict, f, indent=2)
            logger.debug(f"Saved metadata to {metadata_path}")

        except Exception as e:
            logger.error(f"Error exporting model: {e}")
            raise RuntimeError(f"Failed to export model: {e}") from e

        logger.info(f"Model exported successfully to {output_dir}")
