"""
Thompson Sampling model for multi-armed bandits.

Implements standard Thompson Sampling with Beta-Binomial conjugate posteriors
for binary outcomes and a rescaled variant for bounded continuous outcomes.
"""

from datetime import UTC, datetime
from typing import Any

import numpy as np

from .base import BaseModel


def _serialize_rng_state(rng: np.random.Generator) -> dict:
    """Convert RNG bit_generator state to a JSON-serializable dict."""
    raw = rng.bit_generator.state
    s = raw["state"]
    return {
        "bit_generator": raw["bit_generator"],
        "state": {k: str(v) for k, v in s.items()},
        "has_uint32": raw["has_uint32"],
        "uinteger": raw["uinteger"],
    }


def _restore_rng_state(rng: np.random.Generator, data: dict) -> None:
    """Restore RNG bit_generator state from serialized dict."""
    rng.bit_generator.state = {
        "bit_generator": data["bit_generator"],
        "state": {k: int(v) for k, v in data["state"].items()},
        "has_uint32": data["has_uint32"],
        "uinteger": data["uinteger"],
    }


class ThompsonSamplingModel(BaseModel):
    """Standard Thompson Sampling for adaptive treatment assignment.

    Maintains independent Beta(alpha, beta) posteriors per treatment arm.
    Supports binary outcomes directly and bounded continuous outcomes via
    rescaling to [0, 1].
    """

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        outcome_min: float = 0.0,
        outcome_max: float = 1.0,
        seed: int | None = None,
    ):
        """
        Args:
            treatment_labels: Names of treatment arms. If None, inferred from
                training data.
            prior_alpha: Alpha parameter for Beta prior (default: uniform).
            prior_beta: Beta parameter for Beta prior (default: uniform).
            outcome_min: Minimum possible outcome value (for rescaling).
            outcome_max: Maximum possible outcome value (for rescaling).
            seed: Random seed for reproducibility.
        """
        super().__init__()
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.outcome_min = outcome_min
        self.outcome_max = outcome_max
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self.treatment_labels: list[str] = treatment_labels or []
        self.alphas: dict[str, float] = {}
        self.betas: dict[str, float] = {}

        if treatment_labels:
            self._init_posteriors(treatment_labels)

    def _init_posteriors(self, labels: list[str]) -> None:
        self.treatment_labels = labels
        self.alphas = {t: self.prior_alpha for t in labels}
        self.betas = {t: self.prior_beta for t in labels}

    def _rescale(self, y: float) -> float:
        """Rescale outcome from [outcome_min, outcome_max] to [0, 1]."""
        if self.outcome_max == self.outcome_min:
            return 0.5
        return (y - self.outcome_min) / (self.outcome_max - self.outcome_min)

    def train(
        self,
        covariates: dict[str, list[Any]],
        treatments: list[str],
        responses: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Train from historical treatment-response pairs.

        For binary outcomes, responses should be 0 or 1.
        For bounded continuous outcomes, responses are rescaled to [0, 1]
        and used as pseudo-successes (the mean of a Bernoulli).
        """
        if responses is None:
            msg = "ThompsonSamplingModel requires response data for training"
            raise ValueError(msg)
        if len(treatments) != len(responses):
            msg = f"treatments ({len(treatments)}) and responses ({len(responses)}) length mismatch"
            raise ValueError(msg)

        # Infer labels if not set
        if not self.treatment_labels:
            self._init_posteriors(sorted(set(treatments)))

        # Reset to priors
        self.alphas = {t: self.prior_alpha for t in self.treatment_labels}
        self.betas = {t: self.prior_beta for t in self.treatment_labels}

        for t, y in zip(treatments, responses, strict=True):
            if t not in self.alphas:
                continue
            r = self._rescale(float(y))
            r = max(0.0, min(1.0, r))
            self.alphas[t] += r
            self.betas[t] += 1.0 - r

        self._update_metadata(len(treatments))
        self._is_trained = True

    def partial_fit(
        self,
        covariates: dict[str, Any],
        treatment: str,
        response: Any = None,
    ) -> None:
        """Update posteriors with a single observation.

        Args:
            covariates: Ignored (Thompson Sampling is covariate-free).
            treatment: The treatment that was assigned.
            response: The observed outcome. Required.
        """
        if response is None:
            msg = "ThompsonSamplingModel requires a response for partial_fit"
            raise ValueError(msg)

        # Auto-init labels on first observation if needed
        if not self.treatment_labels:
            self._init_posteriors([treatment])
        elif treatment not in self.alphas:
            # New treatment arm discovered — add it with priors
            self.treatment_labels.append(treatment)
            self.alphas[treatment] = self.prior_alpha
            self.betas[treatment] = self.prior_beta

        r = self._rescale(float(response))
        r = max(0.0, min(1.0, r))
        self.alphas[treatment] += r
        self.betas[treatment] += 1.0 - r

        self.metadata.n_training_samples += 1
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Sample from Beta posteriors and return probabilities.

        The probability for each arm is estimated as the fraction of Monte
        Carlo draws in which that arm had the highest sampled value.
        """
        if not self._is_trained:
            msg = "Model must be trained first"
            raise ValueError(msg)

        n_samples = 1000
        counts = {t: 0 for t in self.treatment_labels}

        samples = {
            t: self._rng.beta(self.alphas[t], self.betas[t], size=n_samples)
            for t in self.treatment_labels
        }

        # Stack into matrix and find winner per draw
        labels = self.treatment_labels
        matrix = np.column_stack([samples[t] for t in labels])
        winners = np.argmax(matrix, axis=1)
        for idx in winners:
            counts[labels[idx]] += 1

        total = sum(counts.values())
        return {t: counts[t] / total for t in labels}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "version": "1.0",
            "class": "ThompsonSamplingModel",
            "config": {
                "treatment_labels": self.treatment_labels,
                "prior_alpha": self.prior_alpha,
                "prior_beta": self.prior_beta,
                "outcome_min": self.outcome_min,
                "outcome_max": self.outcome_max,
                "seed": self.seed,
            },
            "state": {
                "alphas": self.alphas.copy(),
                "betas": self.betas.copy(),
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": _serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThompsonSamplingModel":
        """Reconstruct from a dictionary."""
        if data.get("class") != "ThompsonSamplingModel":
            raise ValueError(f"Cannot deserialize {data.get('class')} as ThompsonSamplingModel")

        config = data["config"]
        instance = cls(
            treatment_labels=config["treatment_labels"],
            prior_alpha=config["prior_alpha"],
            prior_beta=config["prior_beta"],
            outcome_min=config["outcome_min"],
            outcome_max=config["outcome_max"],
            seed=config["seed"],
        )

        state = data["state"]
        instance.alphas = state["alphas"].copy()
        instance.betas = state["betas"].copy()
        instance._is_trained = state["is_trained"]
        instance.metadata.n_training_samples = state["n_training_samples"]
        if "rng_state" in state:
            _restore_rng_state(instance._rng, state["rng_state"])
        if instance._is_trained:
            instance._update_metadata(state["n_training_samples"])

        return instance

    def _update_metadata(self, n_samples: int) -> None:
        self.metadata.n_training_samples = n_samples
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "ThompsonSampling"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = {
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "outcome_min": self.outcome_min,
            "outcome_max": self.outcome_max,
            "seed": self.seed,
        }
        self.metadata.additional_info = {
            "uses_covariates": False,
            "n_treatments": len(self.treatment_labels),
            "posterior_params": {
                t: {"alpha": self.alphas[t], "beta": self.betas[t]} for t in self.treatment_labels
            },
        }
