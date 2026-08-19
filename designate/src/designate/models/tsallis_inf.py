"""
Tsallis-INF model for adaptive treatment assignment.

Implements the Tsallis-INF algorithm (Zimmert & Seldin, 2021), an adversarial
multi-armed bandit method based on Follow-the-Regularized-Leader (FTRL) with
Tsallis entropy regularization at q=1/2.  Achieves optimal regret in both
stochastic and adversarial environments simultaneously ("best of both worlds").

The regularizer ψ(p) = −Σᵢ √pᵢ provides *implicit exploration*: arms are
never starved of probability mass, so no explicit ε-greedy or UCB bonus is
needed.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np

from designate.types import Covariates, CovariatesBatch, Response

from .base import BaseModel
from .rng import restore_rng_state, serialize_rng_state


class OutcomeMode(StrEnum):
    """How observed responses are interpreted."""

    REWARD = "reward"  # higher is better; converted to loss via 1 − rescaled
    LOSS = "loss"  # lower is better; used directly as loss


class TsallisInfModel(BaseModel):
    """Tsallis-INF for adaptive treatment assignment.

    Maintains cumulative importance-weighted loss estimates per treatment arm
    and computes assignment probabilities via FTRL with Tsallis-1/2 entropy
    regularization.

    Parameters
    ----------
    treatment_labels:
        Names of treatment arms.  If ``None``, inferred from training data.
        When supplied explicitly the arm set is *fixed*: encountering an
        unknown treatment label in ``partial_fit``/``train`` raises
        ``ValueError`` (the regret analysis assumes a fixed *K*).  When
        inferred, a newly seen arm is admitted with its cumulative loss
        initialised to the current minimum so it cannot dominate.
    outcome_mode:
        ``"reward"`` (default) interprets higher responses as better and
        converts to loss via ``1 − rescaled``.  ``"loss"`` uses responses
        directly as losses.
    outcome_min, outcome_max:
        Bounds for rescaling responses to [0, 1].
    seed:
        Random seed for reproducibility.
    """

    #: Tsallis-INF importance-weights by the propensity that was in force at
    #: assignment time, so the model update service passes ``propensity=`` to
    #: :meth:`partial_fit` and ``propensities=`` to :meth:`train`.
    uses_logged_propensity: ClassVar[bool] = True

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        outcome_mode: str = "reward",
        outcome_min: float = 0.0,
        outcome_max: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.outcome_mode = OutcomeMode(outcome_mode)
        self.outcome_min = outcome_min
        self.outcome_max = outcome_max
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self.treatment_labels: list[str] = treatment_labels or []
        self.cumulative_losses: dict[str, float] = {}
        self.t: int = 0  # number of completed observations
        # When labels were declared up front the arm set is fixed and
        # mid-experiment additions are rejected.
        self.treatment_labels_fixed: bool = bool(treatment_labels)

        if treatment_labels:
            self._init_arms(treatment_labels)

    # ── internal helpers ──────────────────────────────────────────────

    def _init_arms(self, labels: list[str]) -> None:
        self.treatment_labels = labels
        self.cumulative_losses = {t: 0.0 for t in labels}

    def _admit_arm(self, label: str) -> None:
        """Admit a treatment arm discovered mid-experiment.

        The fixed-*K* regret analysis does not cover arms appearing partway
        through, so if the caller declared ``treatment_labels`` up front the
        unknown label is rejected.  Otherwise the new arm is seeded with the
        current *minimum* cumulative loss rather than 0, so it does not
        immediately capture near-maximal probability mass.
        """
        if self.treatment_labels_fixed:
            msg = (
                f"Unknown treatment label {label!r}: arms "
                f"{sorted(self.treatment_labels)} were fixed at construction. "
                "Mid-experiment arm additions invalidate the fixed-K regret "
                "analysis; construct the model without `treatment_labels` to "
                "allow arms to be discovered."
            )
            raise ValueError(msg)

        min_loss = min(self.cumulative_losses.values(), default=0.0)
        self.treatment_labels.append(label)
        self.cumulative_losses[label] = min_loss

    def _rescale(self, y: float) -> float:
        """Rescale outcome from [outcome_min, outcome_max] to [0, 1]."""
        if self.outcome_max == self.outcome_min:
            return 0.5
        return (y - self.outcome_min) / (self.outcome_max - self.outcome_min)

    def _to_loss(self, response: float) -> float:
        """Convert a response to a loss in [0, 1]."""
        scaled = max(0.0, min(1.0, self._rescale(response)))
        if self.outcome_mode == OutcomeMode.REWARD:
            return 1.0 - scaled
        return scaled

    @staticmethod
    def _safe_sum(c_sq: float, losses: np.ndarray, lam: float) -> float:
        """Compute Σ c²/(lossesᵢ + λ)² with overflow protection."""
        denom = losses + lam
        # Use log-space for large denominators to avoid overflow in squaring
        log_terms = np.log(c_sq) - 2.0 * np.log(np.abs(denom))
        # Clip to avoid overflow when exponentiating back
        log_terms = np.minimum(log_terms, 700.0)
        return float(np.sum(np.exp(log_terms)))

    def _solve_lagrange(self, losses: np.ndarray, c_sq: float) -> float:
        """Find Lagrange multiplier λ via bisection.

        Solves  Σᵢ c² / (lossesᵢ + λ)² = 1  for λ > −min(losses).
        The left-hand side is strictly decreasing in λ and diverges to +∞
        as λ → −min(losses)⁺, so exactly one root exists.
        """
        lo = -float(np.min(losses)) + 1e-12
        hi = lo + np.sqrt(c_sq * len(losses))

        # Ensure upper bound is large enough
        while self._safe_sum(c_sq, losses, hi) > 1.0:
            hi *= 2.0

        for _ in range(100):  # sufficient for ~30 digits of precision
            mid = (lo + hi) / 2.0
            if self._safe_sum(c_sq, losses, mid) > 1.0:
                lo = mid
            else:
                hi = mid

        return (lo + hi) / 2.0

    def _compute_probs_at_round(self, t_round: int) -> dict[str, float]:
        """Compute FTRL probabilities for round *t_round*.

        Uses the Tsallis-1/2 regularizer with the learning rate of
        Theorem 1 of Zimmert & Seldin (2021) for the importance-weighted
        estimator, ηₜ = 2/√t (equivalently regularization strength
        αₜ = 1/ηₜ = √t/2).  The closed-form solution is
        pᵢ = C² / (L̂ᵢ + λ)² with C = 2/ηₜ = √t and λ chosen so the
        probabilities sum to 1.
        """
        K = len(self.treatment_labels)
        if K == 0:
            return {}
        if K == 1:
            return {self.treatment_labels[0]: 1.0}

        # C² = (2/ηₜ)² = (√t)² = t   with ηₜ = 2/√t
        c_sq = float(max(t_round, 1))
        losses = np.array([self.cumulative_losses[arm] for arm in self.treatment_labels])

        lam = self._solve_lagrange(losses, c_sq)

        # Compute probabilities in log-space for numerical stability
        denom = losses + lam
        log_probs = np.log(c_sq) - 2.0 * np.log(denom)
        log_probs -= np.max(log_probs)  # shift for numerical stability
        probs = np.exp(log_probs)

        # Floor to preserve implicit exploration under finite precision
        probs = np.maximum(probs, 1e-10 / K)
        probs = probs / probs.sum()

        return {arm: float(p) for arm, p in zip(self.treatment_labels, probs, strict=True)}

    def _update_metadata(self, n_samples: int) -> None:
        self.metadata.n_training_samples = n_samples
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "TsallisInf"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = {
            "outcome_mode": str(self.outcome_mode),
            "outcome_min": self.outcome_min,
            "outcome_max": self.outcome_max,
            "seed": self.seed,
        }
        self.metadata.additional_info = {
            "uses_covariates": False,
            "n_treatments": len(self.treatment_labels),
            "cumulative_losses": dict(self.cumulative_losses),
        }

    # ── BaseModel interface ───────────────────────────────────────────

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        propensities: Sequence[float | None] | None = None,
        **kwargs: Any,
    ) -> None:
        """Batch-train by replaying observations sequentially.

        Each (treatment, response) pair is processed through ``partial_fit``
        so that importance-weighted loss estimates are computed correctly.

        Args:
            covariates: Ignored (Tsallis-INF is covariate-free).
            treatments: Assigned treatment per observation.
            responses: Observed outcome per observation.  Required.
            propensities: Optional logged assignment probability of the
                *assigned* arm for each observation (the factual propensity
                recorded at assignment time).  Where a value is supplied it is
                used as the importance weight; where it is ``None`` (legacy
                rows without ``assignment_probs``) the probability is
                reconstructed from the model state reached at that point in
                the replay.  Given logged propensities the accumulated loss
                is order-invariant; the reconstruction fallback is not, so
                rows should be replayed in assignment order.
        """
        if responses is None:
            msg = "TsallisInfModel requires response data for training"
            raise ValueError(msg)
        if len(treatments) != len(responses):
            msg = f"treatments ({len(treatments)}) and responses ({len(responses)}) length mismatch"
            raise ValueError(msg)
        if propensities is not None and len(propensities) != len(treatments):
            msg = (
                f"treatments ({len(treatments)}) and propensities "
                f"({len(propensities)}) length mismatch"
            )
            raise ValueError(msg)

        # Infer labels if not set
        if not self.treatment_labels:
            self._init_arms(sorted(set(treatments)))

        # Reset state
        self.cumulative_losses = {arm: 0.0 for arm in self.treatment_labels}
        self.t = 0

        for i, (t, r) in enumerate(zip(treatments, responses, strict=True)):
            logged = None if propensities is None else propensities[i]
            self.partial_fit(
                covariates=np.empty(0),
                treatment=t,
                response=r,
                propensity=None if logged is None else float(logged),
            )

        self._update_metadata(len(treatments))
        self._is_trained = True

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
        propensity: float | None = None,
    ) -> None:
        """Update state with a single (treatment, response) observation.

        Args:
            covariates: Ignored (Tsallis-INF is covariate-free).
            treatment: The treatment that was assigned.
            response: The observed outcome.  Required.
            propensity: The *factual* logged assignment probability of
                *treatment* — the probability that was in force when the
                treatment was actually assigned.  When supplied it is used
                directly as the importance weight, which is what the
                estimator requires under batched or delayed feedback.  When
                ``None`` (e.g. legacy rows with no recorded
                ``assignment_probs``) the probability is reconstructed from
                the model's *current* state, which is only correct if
                feedback is immediate and replay follows assignment order.

        Raises:
            ValueError: If *response* is ``None``, if *propensity* is outside
                ``(0, 1]``, or if *treatment* is unknown and the arm set was
                fixed by passing ``treatment_labels`` explicitly.
        """
        if response is None:
            msg = "TsallisInfModel requires a response for partial_fit"
            raise ValueError(msg)
        if propensity is not None and not 0.0 < propensity <= 1.0:
            msg = f"propensity must lie in (0, 1], got {propensity}"
            raise ValueError(msg)

        # Auto-init on first observation if needed
        if not self.treatment_labels:
            self._init_arms([treatment])
        elif treatment not in self.cumulative_losses:
            self._admit_arm(treatment)

        # Importance weight: prefer the factual logged propensity; otherwise
        # reconstruct this round's probability from current state.
        if propensity is None:
            p_chosen = self._compute_probs_at_round(self.t + 1)[treatment]
        else:
            p_chosen = float(propensity)

        # Importance-weighted loss estimate
        loss = self._to_loss(float(response))
        self.cumulative_losses[treatment] += loss / p_chosen

        self.t += 1
        self.metadata.n_training_samples = self.t
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Return treatment probabilities for the next assignment round.

        This is a read-only operation; internal state is not modified.
        """
        if not self._is_trained:
            msg = "Model must be trained first"
            raise ValueError(msg)

        return self._compute_probs_at_round(self.t + 1)

    # ── serialization ─────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "version": "1.0",
            "class": "TsallisInfModel",
            "config": {
                "treatment_labels": self.treatment_labels,
                "treatment_labels_fixed": self.treatment_labels_fixed,
                "outcome_mode": str(self.outcome_mode),
                "outcome_min": self.outcome_min,
                "outcome_max": self.outcome_max,
                "seed": self.seed,
            },
            "state": {
                "cumulative_losses": dict(self.cumulative_losses),
                "t": self.t,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TsallisInfModel":
        """Reconstruct from a dictionary."""
        if data.get("class") != "TsallisInfModel":
            raise ValueError(f"Cannot deserialize {data.get('class')} as TsallisInfModel")

        config = data["config"]
        instance = cls(
            treatment_labels=config["treatment_labels"],
            outcome_mode=config["outcome_mode"],
            outcome_min=config["outcome_min"],
            outcome_max=config["outcome_max"],
            seed=config["seed"],
        )
        # Whether the arm set is closed is a property of how the model was
        # configured, not of the labels present in the serialized state.
        # Legacy payloads without the flag are treated as fixed when they
        # carry labels (the conservative choice).
        instance.treatment_labels_fixed = bool(
            config.get("treatment_labels_fixed", bool(config["treatment_labels"]))
        )

        state = data["state"]
        instance.cumulative_losses = dict(state["cumulative_losses"])
        instance.t = state["t"]
        instance._is_trained = state["is_trained"]
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        instance.metadata.n_training_samples = state["n_training_samples"]
        instance.metadata.treatment_labels = instance.treatment_labels
        instance.metadata.model_type = "TsallisInf"
        instance.metadata.hyperparameters = {
            "outcome_mode": str(instance.outcome_mode),
            "outcome_min": instance.outcome_min,
            "outcome_max": instance.outcome_max,
            "seed": instance.seed,
        }

        return instance
