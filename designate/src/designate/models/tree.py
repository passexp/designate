"""
Tree-based model.

This model uses age and income features to make deterministic treatment decisions
using simple decision tree logic.
"""

import pickle
from datetime import UTC, datetime
from typing import Any

from .base import BaseModel


class TreeBasedModel(BaseModel):
    """
    Deterministic tree-based model for treatment assignment using age and income.

    Uses simple decision tree logic:
    - Young high earners -> Treatment1
    - Older high earners -> Treatment2
    - Lower income -> Control
    """

    def __init__(
        self,
        age_threshold: int = 35,
        income_threshold: float = 50000,
        treatments: list[str] | None = None,
    ):
        """
        Initialize tree-based model.

        Args:
            age_threshold: Age cutoff for young vs older participants
            income_threshold: Income cutoff for high vs low earners
            treatments: Available treatments.
                Defaults to ['Control', 'Treatment1', 'Treatment2'].
        """
        super().__init__()
        self.age_threshold = age_threshold
        self.income_threshold = income_threshold

        # Set treatment labels
        self.treatment_labels = treatments or ["Control", "Treatment1", "Treatment2"]

        # Update metadata immediately - no training required
        self._update_metadata()

    def train(
        self,
        covariates: dict[str, list[Any]],
        treatments: list[str],
        responses: list[Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Optional training - updates treatment labels if different from initialization.

        Args:
            covariates: Ignored for deterministic tree model
            treatments: Updates available treatments if different from init
            responses: Ignored for deterministic tree model
            **kwargs: Additional parameters
        """
        # Update treatment labels if they were provided in training data or kwargs
        if "treatments" in kwargs:
            self.treatment_labels = kwargs["treatments"]
        elif treatments:  # Only update if we have actual training data
            unique_treatments = sorted(set(treatments))
            if unique_treatments != self.treatment_labels:
                self.treatment_labels = unique_treatments

        # Update metadata
        self.metadata.n_training_samples = len(treatments)
        self._update_metadata()
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """
        Compute deterministic treatment assignment using tree logic.

        Args:
            processed_covariates: Must contain 'age' and 'income'

        Returns:
            Dictionary with deterministic probabilities (1.0 for chosen treatment, 0.0 for others)
        """
        if "age" not in processed_covariates or "income" not in processed_covariates:
            raise ValueError("TreeBasedModel requires 'age' and 'income' features")

        age = float(processed_covariates["age"])
        income = float(processed_covariates["income"])

        # Deterministic decision tree logic
        if income >= self.income_threshold:
            if age <= self.age_threshold:
                # Young high earners -> Treatment1
                chosen_treatment = (
                    self.treatment_labels[1]
                    if len(self.treatment_labels) > 1
                    else self.treatment_labels[0]
                )
            else:
                # Older high earners -> Treatment2
                chosen_treatment = (
                    self.treatment_labels[2]
                    if len(self.treatment_labels) > 2
                    else self.treatment_labels[-1]
                )
        else:
            # Low income -> Control
            chosen_treatment = self.treatment_labels[0]

        # Create deterministic probabilities (1.0 for chosen, 0.0 for others)
        probs = {
            treatment: 1.0 if treatment == chosen_treatment else 0.0
            for treatment in self.treatment_labels
        }

        return probs

    def save(self, filepath: str) -> None:
        """Save model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    def load(self, filepath: str) -> None:
        """Load model from disk."""
        with open(filepath, "rb") as f:
            loaded = pickle.load(f)

        # Copy attributes from loaded model
        self.age_threshold = loaded.age_threshold
        self.income_threshold = loaded.income_threshold
        self.treatment_labels = loaded.treatment_labels
        self.metadata = loaded.metadata
        self._is_trained = loaded._is_trained

    def _update_metadata(self) -> None:
        """Update model metadata."""
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "TreeBased"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.n_features = 2
        self.metadata.feature_names = ["age", "income"]
        self.metadata.hyperparameters = {
            "age_threshold": self.age_threshold,
            "income_threshold": self.income_threshold,
        }
        self.metadata.additional_info = {
            "uses_covariates": True,
            "required_features": ["age", "income"],
            "deterministic": True,
        }
        self._is_trained = True
