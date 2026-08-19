"""
Double Thompson Sampling model for dueling bandits.

Implements the DTS algorithm for pairwise comparisons, balancing exploration
and exploitation through confidence bounds and Thompson sampling.
"""

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np

from designate.types import Covariates, CovariatesBatch, Response

from .base import BaseModel
from .rng import restore_rng_state, serialize_rng_state

logger = logging.getLogger(__name__)


class DoubleThompsonSamplingModel(BaseModel):
    """Double Thompson Sampling for adaptive pairwise comparisons.

    Two-phase algorithm:
    1. Select first candidate using confidence bounds
    2. Select second candidate based on pairwise comparisons
    """

    def __init__(self, alpha: float = 0.5, n_mc: int = 1000, seed: int | None = None):
        """
        Args:
            alpha: Confidence parameter for bounds calculation
            n_mc: Monte Carlo samples for probability estimation
            seed: Random seed for reproducibility
        """
        super().__init__()
        self.alpha = alpha
        self.n_mc = n_mc
        self.seed = seed

        # Initialize state
        self.K: int = 0
        self.wins: np.ndarray = np.empty((0, 0))
        self.losses: np.ndarray = np.empty((0, 0))
        self.t: int = 0
        self.treatment_labels: list[str] = []

        self._rng = np.random.default_rng(seed)

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Train from historical pairwise comparisons."""
        if responses is None:
            raise ValueError("DTS requires response data for training")

        # Initialize treatments
        self.treatment_labels = sorted(set(treatments))
        self.K = len(self.treatment_labels)
        self.wins = np.ones((self.K, self.K))  # Beta(1,1) priors
        self.losses = np.ones((self.K, self.K))
        self.t = 0

        # Create treatment index mapping
        idx_map = {t: i for i, t in enumerate(self.treatment_labels)}

        # Process pairwise comparisons
        for i in range(0, len(treatments), 2):
            if i + 1 >= len(treatments):
                break

            idx1 = idx_map[treatments[i]]
            idx2 = idx_map[treatments[i + 1]]

            # Update based on winner
            if responses[i] > responses[i + 1]:
                self._update_wins(idx1, idx2)
            elif responses[i + 1] > responses[i]:
                self._update_wins(idx2, idx1)

            self.t += 1

        # Update metadata
        self._update_metadata(len(treatments) // 2)
        self._is_trained = True

        logger.info(
            f"DTS trained: {self.K} treatments, {self.metadata.n_training_samples} comparisons"
        )

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
        propensity: float | None = None,  # unused; kept for interface parity
    ) -> None:
        """Update with a single pairwise comparison result.

        For DTS, ``treatment`` should be a string like ``"A,B"`` encoding
        the pair, and ``response`` should be ``1`` if the first arm won,
        ``-1`` if the second arm won, or ``0`` for a tie.

        Args:
            covariates: Ignored.
            treatment: Comma-separated pair, e.g. ``"A,B"``.
            response: ``1`` (first wins), ``-1`` (second wins), ``0`` (tie).
        """
        if response is None:
            raise ValueError("DTS partial_fit requires a response (1, -1, or 0)")

        parts = treatment.split(",")
        if len(parts) != 2:
            raise ValueError(f"Expected comma-separated pair, got {treatment!r}")
        arm_a, arm_b = parts[0].strip(), parts[1].strip()

        # Auto-init or expand treatment set
        new_labels = sorted(set(self.treatment_labels) | {arm_a, arm_b})
        if new_labels != self.treatment_labels:
            self._expand_to_labels(new_labels)

        idx_map = {t: i for i, t in enumerate(self.treatment_labels)}
        idx_a, idx_b = idx_map[arm_a], idx_map[arm_b]

        result = int(response)
        if result > 0:
            self._update_wins(idx_a, idx_b)
        elif result < 0:
            self._update_wins(idx_b, idx_a)

        self.t += 1
        self.metadata.n_training_samples += 1
        self._is_trained = True

    def _expand_to_labels(self, new_labels: list[str]) -> None:
        """Expand win/loss matrices to accommodate new treatment labels."""
        old_k = self.K
        new_k = len(new_labels)
        old_idx = {t: i for i, t in enumerate(self.treatment_labels)}

        new_wins = np.ones((new_k, new_k))
        new_losses = np.ones((new_k, new_k))

        # Copy existing data into new positions
        for old_label, old_i in old_idx.items():
            new_i = new_labels.index(old_label)
            for old_label2, old_j in old_idx.items():
                new_j = new_labels.index(old_label2)
                new_wins[new_i, new_j] = self.wins[old_i, old_j] if old_k > 0 else 1.0
                new_losses[new_i, new_j] = self.losses[old_i, old_j] if old_k > 0 else 1.0

        self.treatment_labels = new_labels
        self.K = new_k
        self.wins = new_wins
        self.losses = new_losses

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Compute treatment selection probabilities (pure query).

        Advances ``_rng`` state but does not mutate win/loss matrices.
        """
        if not self._is_trained:
            raise ValueError("Model must be trained first")

        pair_counts = self._sample_pairs()
        return self._pairs_to_treatment_probs(pair_counts)

    def get_pairwise_probabilities(self) -> dict[str, float]:
        """Get current pairwise win probability estimates."""
        if not self._is_trained:
            raise ValueError("Model must be trained first")

        win_rates = self.wins / (self.wins + self.losses)

        return {
            f"{self.treatment_labels[i]}_vs_{self.treatment_labels[j]}": float(win_rates[i, j])
            for i in range(self.K)
            for j in range(self.K)
            if i != j
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        return {
            "version": "1.0",
            "class": "DoubleThompsonSamplingModel",
            "config": {
                "alpha": self.alpha,
                "n_mc": self.n_mc,
                "seed": self.seed,
            },
            "state": {
                "K": self.K,
                "treatment_labels": self.treatment_labels,
                "wins": self.wins.tolist(),
                "losses": self.losses.tolist(),
                "t": self.t,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DoubleThompsonSamplingModel":
        """Reconstruct from a dictionary."""
        if data.get("class") != "DoubleThompsonSamplingModel":
            raise ValueError(
                f"Cannot deserialize {data.get('class')} as DoubleThompsonSamplingModel"
            )

        config = data["config"]
        instance = cls(
            alpha=config["alpha"],
            n_mc=config["n_mc"],
            seed=config["seed"],
        )

        state = data["state"]
        instance.K = state["K"]
        instance.treatment_labels = state["treatment_labels"]
        instance.wins = np.array(state["wins"])
        instance.losses = np.array(state["losses"])
        instance.t = state["t"]
        instance._is_trained = state["is_trained"]
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        # Restore metadata without overwriting trained_at with now()
        instance.metadata.n_training_samples = state["n_training_samples"]
        instance.metadata.treatment_labels = instance.treatment_labels
        instance.metadata.model_type = "DoubleThompsonSampling"
        instance.metadata.hyperparameters = {
            "alpha": instance.alpha,
            "n_mc": instance.n_mc,
            "seed": instance.seed,
        }

        return instance

    # --- Private helper methods ---

    def _update_wins(self, winner_idx: int, loser_idx: int):
        """Update win/loss matrices."""
        self.wins[winner_idx, loser_idx] += 1
        self.losses[loser_idx, winner_idx] += 1

    def _update_metadata(self, n_comparisons: int):
        """Update model metadata."""
        self.metadata.n_training_samples = n_comparisons
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "DoubleThompsonSampling"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = {"alpha": self.alpha, "n_mc": self.n_mc, "seed": self.seed}
        self.metadata.additional_info = {
            "uses_covariates": False,
            "pairwise_comparisons": True,
            "n_treatments": self.K,
        }

    def _sample_pairs(self) -> np.ndarray:
        """Sample treatment pairs using DTS algorithm."""
        pair_counts = np.zeros((self.K, self.K))

        for _ in range(self.n_mc):
            arm1 = self._select_first_arm()
            arm2 = self._select_second_arm(arm1)

            if arm1 != arm2:
                i, j = min(arm1, arm2), max(arm1, arm2)
                pair_counts[i, j] += 1

        return pair_counts

    def _select_first_arm(self) -> int:
        """Phase 1: Select first candidate using confidence bounds."""
        if self.t <= 1:
            return int(self._rng.integers(self.K))

        win_rates = self.wins / (self.wins + self.losses)
        n_comps = np.maximum(self.wins + self.losses, 1e-10)
        conf_width = np.sqrt(self.alpha * np.log(self.t) / n_comps)

        upper = win_rates + conf_width
        np.fill_diagonal(upper, 0)

        zeta = np.mean(upper > 0.5, axis=1)
        candidates = np.where(zeta == np.max(zeta))[0]

        sampled = self._sample_beta_matrix()
        win_counts = np.sum(sampled > 0.5, axis=1)[candidates]

        final = candidates[win_counts == np.max(win_counts)]
        return self._rng.choice(final)

    def _select_second_arm(self, arm1: int) -> int:
        """Phase 2: Select second candidate based on first."""
        prefs = np.array(
            [
                self._rng.beta(self.wins[j, arm1], self.losses[j, arm1]) if j != arm1 else 0
                for j in range(self.K)
            ]
        )

        win_rates = self.wins / (self.wins + self.losses)
        n_comps = np.maximum(self.wins + self.losses, 1e-10)
        conf_width = np.sqrt(self.alpha * np.log(max(self.t, 1)) / n_comps) if self.t > 1 else 0.0
        lower = win_rates - conf_width

        candidates = np.where((lower[:, arm1] < 0.5) & (np.arange(self.K) != arm1))[0]

        if len(candidates) == 0:
            candidates = np.arange(self.K)[np.arange(self.K) != arm1]

        if len(candidates) > 0:
            best = candidates[np.argmax(prefs[candidates])]
            return best

        return 0 if arm1 != 0 else 1  # Fallback

    def _sample_beta_matrix(self) -> np.ndarray:
        """Sample pairwise win probabilities from Beta posteriors."""
        sampled = np.zeros((self.K, self.K))

        for i in range(self.K):
            for j in range(i + 1, self.K):
                p = self._rng.beta(self.wins[i, j], self.losses[i, j])
                sampled[i, j] = p
                sampled[j, i] = 1 - p

        return sampled

    def _pairs_to_treatment_probs(self, pair_counts: np.ndarray) -> dict[str, float]:
        """Convert pair selection counts to treatment probabilities."""
        individual = np.zeros(self.K)
        total = np.sum(pair_counts)

        if total > 0:
            for i in range(self.K):
                for j in range(i + 1, self.K):
                    if pair_counts[i, j] > 0:
                        prob = pair_counts[i, j] / total
                        individual[i] += prob / 2
                        individual[j] += prob / 2

        if np.sum(individual) > 0:
            individual /= np.sum(individual)
        else:
            individual = np.ones(self.K) / self.K

        return {self.treatment_labels[i]: float(individual[i]) for i in range(self.K)}
