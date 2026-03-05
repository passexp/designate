"""
Fixed probability model.

This model assigns treatments with pre-specified fixed probabilities.
"""

from datetime import UTC, datetime
from typing import Any

from designate.types import Covariates, CovariatesBatch

from .base import BaseModel, ModelMetadata, UpdateSemantics


class FixedProbabilityModel(BaseModel):
    """A model that assigns treatments with fixed, pre-specified probabilities.

    This model is primarily useful for A/B testing and infrastructure testing.
    """

    update_semantics = UpdateSemantics.STATIC

    def __init__(
        self,
        treatments: list[str] | None = None,
        treatment_probs: dict[str, float] | None = None,
    ):
        """Initialize with fixed probabilities.

        Args:
            treatments: List of treatment labels.
                Defaults to ['Control', 'Treatment1', 'Treatment2'].
            treatment_probs: Dictionary mapping treatment labels to probabilities.
                           If not provided, will use equal probabilities across treatments.
                           If provided, must include all treatments from treatments list.
        """
        super().__init__()

        if treatments is None:
            treatments = ["Control", "Treatment1", "Treatment2"]

        if not treatments or not isinstance(treatments, list):
            raise ValueError("treatments must be a non-empty list")

        if len(treatments) != len(set(treatments)):
            raise ValueError("treatments must contain unique values")

        if treatment_probs is not None:
            if set(treatment_probs.keys()) != set(treatments):
                raise ValueError(
                    f"treatment_probs keys {set(treatment_probs.keys())} "
                    f"must match treatments {set(treatments)}"
                )
            self.treatment_probs = treatment_probs.copy()
        else:
            prob = 1.0 / len(treatments)
            self.treatment_probs = {t: prob for t in treatments}

        self.validate_probabilities(self.treatment_probs)

        self.metadata = ModelMetadata(
            version="initialized",
            trained_at=datetime.now(UTC),
            n_training_samples=0,
            n_features=0,
            feature_names=None,
            treatment_labels=list(self.treatment_probs.keys()),
            model_type=self.__class__.__name__,
            hyperparameters={"treatment_probs": self.treatment_probs},
            additional_info={"uses_covariates": False},
        )

        self._is_trained = True

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """No-op — probabilities are set at initialization."""
        pass

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Return the fixed probabilities."""
        return self.treatment_probs.copy()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "version": "1.0",
            "class": "FixedProbabilityModel",
            "config": {
                "treatments": list(self.treatment_probs.keys()),
                "treatment_probs": self.treatment_probs.copy(),
            },
            "state": {},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FixedProbabilityModel":
        """Reconstruct from a dictionary."""
        if data.get("class") != "FixedProbabilityModel":
            raise ValueError(f"Cannot deserialize {data.get('class')} as FixedProbabilityModel")
        config = data["config"]
        return cls(
            treatments=config["treatments"],
            treatment_probs=config["treatment_probs"],
        )
