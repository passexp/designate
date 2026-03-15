"""
Linear Thompson Sampling model for contextual treatment assignment.

Implements the disjoint linear model from Agrawal & Goyal (2013), where each
treatment arm maintains an independent Bayesian linear regression.  Assignment
probabilities are computed via Monte Carlo Thompson Sampling: sample weight
vectors from each arm's Gaussian posterior and count how often each arm
achieves the highest predicted reward.

Reference:
    Agrawal, S. & Goyal, N. (2013). Thompson Sampling for Contextual Bandits
    with Linear Payoffs. *ICML 2013*.
"""

from datetime import UTC, datetime
from typing import Any, ClassVar

import numpy as np
from scipy.linalg import solve_triangular

from designate.types import Covariates, CovariatesBatch, Response

from .base import BaseModel, UpdateSemantics
from .rng import restore_rng_state, serialize_rng_state


class LinearThompsonSamplingModel(BaseModel):
    """Linear Thompson Sampling for contextual treatment assignment.

    Maintains per-arm Bayesian linear regression with a Gaussian likelihood
    and a spherical Gaussian prior.  The posterior for each arm *a* is:

        θ_a | data  ~  N(B_a⁻¹ f_a,  α · B_a⁻¹)

    where ``B_a = λI + Σ xᵢ xᵢᵀ`` (precision) and ``f_a = Σ rᵢ xᵢ``
    (reward-weighted context sum).

    Parameters
    ----------
    treatment_labels:
        Names of treatment arms.  If ``None``, inferred from training data.
    D:
        Covariate dimension (before intercept).  If ``None``, inferred from
        the first observation.
    alpha:
        Exploration parameter — scales the posterior covariance.  Higher
        values encourage more exploration.
    lam:
        Ridge regularization strength (prior precision ``λI``).
    intercept:
        Whether to prepend a 1.0 to the feature vector.
    outcome_min, outcome_max:
        Bounds for rescaling responses to [0, 1].
    n_mc:
        Number of Monte Carlo samples for probability estimation.
    seed:
        Random seed for reproducibility.
    """

    update_semantics: ClassVar[UpdateSemantics] = UpdateSemantics.OUTCOME_TIME

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        D: int | None = None,
        alpha: float = 1.0,
        lam: float = 1.0,
        intercept: bool = True,
        outcome_min: float = 0.0,
        outcome_max: float = 1.0,
        n_mc: int = 1000,
        seed: int | None = None,
        feature_names: list[str] | None = None,
    ):
        super().__init__()
        self.D = D
        self.alpha = alpha
        self.lam = lam
        self.intercept = intercept
        self.outcome_min = outcome_min
        self.outcome_max = outcome_max
        self.n_mc = n_mc
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self.treatment_labels: list[str] = treatment_labels or []
        self.feature_names: list[str] | None = list(feature_names) if feature_names else None
        self._B: dict[str, np.ndarray] = {}
        self._f: dict[str, np.ndarray] = {}
        self._L: dict[str, np.ndarray] = {}  # cached Cholesky: L Lᵀ = B
        self.t: int = 0

        if treatment_labels and D is not None:
            self._init_arms(treatment_labels)

    # ── internal helpers ──────────────────────────────────────────────

    def _effective_dim(self) -> int:
        """Feature dimension including optional intercept."""
        if self.D is None:
            msg = "Covariate dimension D has not been set yet"
            raise RuntimeError(msg)
        return self.D + 1 if self.intercept else self.D

    @staticmethod
    def _cholupdate(L: np.ndarray, x: np.ndarray) -> None:
        """Rank-1 Cholesky update: L Lᵀ + x xᵀ = L' L'ᵀ.

        Modifies *L* in place.  O(d²) — avoids the O(d³) full
        re-factorisation that ``cho_factor`` would require.
        """
        x = x.copy()
        d = len(x)
        for k in range(d):
            r = np.hypot(L[k, k], x[k])
            c = r / L[k, k]
            s = x[k] / L[k, k]
            L[k, k] = r
            if k + 1 < d:
                L[k + 1 :, k] = (L[k + 1 :, k] + s * x[k + 1 :]) / c
                x[k + 1 :] = c * x[k + 1 :] - s * L[k + 1 :, k]

    def _init_arms(self, labels: list[str]) -> None:
        """Initialize (or reinitialize) per-arm state."""
        self.treatment_labels = labels
        d = self._effective_dim()
        sqrt_lam = np.sqrt(self.lam)
        for arm in labels:
            if arm not in self._B:
                self._B[arm] = self.lam * np.eye(d)
                self._f[arm] = np.zeros(d)
                self._L[arm] = sqrt_lam * np.eye(d)

    def _covariates_to_array(self, covariates: Covariates) -> np.ndarray:
        """Convert a covariate dict to a numpy array with consistent ordering.

        On the first call, captures ``feature_names`` from the dict keys
        (sorted) and infers ``D`` if it was not provided at construction.
        """
        if self.feature_names is None:
            self.feature_names = sorted(covariates.keys())
            if self.D is None:
                self.D = len(self.feature_names)
            elif len(self.feature_names) != self.D:
                msg = (
                    f"Expected {self.D} covariates but got "
                    f"{len(self.feature_names)}: {self.feature_names}"
                )
                raise ValueError(msg)
        else:
            incoming = set(covariates.keys())
            expected = set(self.feature_names)
            if incoming != expected:
                msg = (
                    f"Covariate keys mismatch: expected {sorted(expected)}, got {sorted(incoming)}"
                )
                raise ValueError(msg)

        x = np.array([covariates[k] for k in self.feature_names], dtype=float)
        if self.intercept:
            x = np.concatenate(([1.0], x))
        return x

    def _rescale(self, y: float) -> float:
        """Rescale outcome from [outcome_min, outcome_max] to [0, 1]."""
        if self.outcome_max == self.outcome_min:
            return 0.5
        return (y - self.outcome_min) / (self.outcome_max - self.outcome_min)

    def _update_metadata(self, n_samples: int) -> None:
        self.metadata.n_training_samples = n_samples
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "LinearThompsonSampling"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.n_features = self.D
        self.metadata.feature_names = self.feature_names
        self.metadata.hyperparameters = {
            "alpha": self.alpha,
            "lam": self.lam,
            "intercept": self.intercept,
            "outcome_min": self.outcome_min,
            "outcome_max": self.outcome_max,
            "n_mc": self.n_mc,
            "seed": self.seed,
        }

    # ── BaseModel interface ───────────────────────────────────────────

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Batch-train by replaying observations sequentially via ``partial_fit``."""
        if responses is None:
            msg = "LinearThompsonSamplingModel requires response data for training"
            raise ValueError(msg)
        if len(treatments) != len(responses):
            msg = f"treatments ({len(treatments)}) and responses ({len(responses)}) length mismatch"
            raise ValueError(msg)

        # Infer labels if not set
        if not self.treatment_labels:
            labels = sorted({str(t) for t in treatments})
            if self.D is not None:
                self._init_arms(labels)
            else:
                self.treatment_labels = labels

        # Reset state
        self.feature_names = None
        self._B = {}
        self._f = {}
        self._L = {}
        self.t = 0
        if self.D is not None:
            self._init_arms(self.treatment_labels)

        # Build per-participant covariate dicts from the batch format
        n = len(treatments)
        feature_keys = sorted(covariates.keys())
        for i in range(n):
            cov_i = {k: covariates[k][i] for k in feature_keys}
            self.partial_fit(cov_i, treatments[i], responses[i])

        self._update_metadata(n)
        self._is_trained = True

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
    ) -> None:
        """Update state with a single (context, treatment, reward) observation."""
        if response is None:
            msg = "LinearThompsonSamplingModel requires a response for partial_fit"
            raise ValueError(msg)

        treatment = str(treatment)
        x = self._covariates_to_array(covariates)

        # Auto-init arms if needed
        if not self.treatment_labels:
            self._init_arms([treatment])
        elif not self._B:
            # Arms were registered before dimension was known; now we can init
            self._init_arms(self.treatment_labels)

        if treatment not in self._B:
            self.treatment_labels.append(treatment)
            d = self._effective_dim()
            sqrt_lam = np.sqrt(self.lam)
            self._B[treatment] = self.lam * np.eye(d)
            self._f[treatment] = np.zeros(d)
            self._L[treatment] = sqrt_lam * np.eye(d)

        r = max(0.0, min(1.0, self._rescale(float(response))))

        self._B[treatment] += np.outer(x, x)
        self._f[treatment] += r * x
        self._cholupdate(self._L[treatment], x)

        self.t += 1
        self.metadata.n_training_samples = self.t
        self._is_trained = True

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Return treatment probabilities via Monte Carlo Thompson Sampling.

        For each MC sample, draw θ̃_a from the posterior of each arm and
        award a win to the arm with highest xᵀ θ̃_a.
        """
        if not self._is_trained:
            msg = "Model must be trained first"
            raise ValueError(msg)

        K = len(self.treatment_labels)
        if K == 0:
            return {}
        if K == 1:
            return {self.treatment_labels[0]: 1.0}

        x = self._covariates_to_array(processed_covariates)
        d = len(x)

        # Pre-compute posterior mean μ̂_a = B_a⁻¹ f_a  via cached Cholesky L_a.
        # Solve L_a y = f_a  then  L_aᵀ μ̂ = y  →  two O(d²) triangular solves.
        means = np.empty((K, d))
        for i, arm in enumerate(self.treatment_labels):
            L_a = self._L[arm]
            y = solve_triangular(L_a, self._f[arm], lower=True)
            means[i] = solve_triangular(L_a, y, lower=True, trans="T")

        # Monte Carlo: sample θ̃_a = μ̂_a + √α · L_a⁻ᵀ z  and score x^T θ̃_a.
        # L_a⁻ᵀ z is one O(d²) triangular solve per arm (batched over MC samples).
        wins = np.zeros(K)
        z = self._rng.standard_normal((self.n_mc, K, d))
        sqrt_alpha = np.sqrt(self.alpha)

        scores = np.empty((self.n_mc, K))
        for i, arm in enumerate(self.treatment_labels):
            L_a = self._L[arm]
            # Batch solve: L_aᵀ W = Z^T  →  W = L_a⁻ᵀ Z^T,  then w = W^T
            w = solve_triangular(L_a, z[:, i, :].T, lower=True, trans="T").T
            theta_samples = means[i] + sqrt_alpha * w  # (n_mc, d)
            scores[:, i] = theta_samples @ x

        # Count wins (ties broken by random permutation)
        for j in range(self.n_mc):
            perm = self._rng.permutation(K)
            best = perm[np.argmax(scores[j, perm])]
            wins[best] += 1

        probs = wins / self.n_mc
        # Floor to prevent zero probabilities
        probs = np.maximum(probs, 1e-10 / K)
        probs = probs / probs.sum()

        return {arm: float(p) for arm, p in zip(self.treatment_labels, probs, strict=True)}

    # ── serialization ─────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "version": "1.0",
            "class": "LinearThompsonSamplingModel",
            "config": {
                "treatment_labels": self.treatment_labels,
                "D": self.D,
                "alpha": self.alpha,
                "lam": self.lam,
                "intercept": self.intercept,
                "outcome_min": self.outcome_min,
                "outcome_max": self.outcome_max,
                "n_mc": self.n_mc,
                "seed": self.seed,
            },
            "state": {
                "B": {arm: self._B[arm].tolist() for arm in self.treatment_labels},
                "f": {arm: self._f[arm].tolist() for arm in self.treatment_labels},
                "feature_names": self.feature_names,
                "t": self.t,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearThompsonSamplingModel":
        """Reconstruct from a dictionary."""
        if data.get("class") != "LinearThompsonSamplingModel":
            msg = f"Cannot deserialize {data.get('class')} as LinearThompsonSamplingModel"
            raise ValueError(msg)

        config = data["config"]
        instance = cls(
            treatment_labels=config["treatment_labels"],
            D=config["D"],
            alpha=config["alpha"],
            lam=config["lam"],
            intercept=config["intercept"],
            outcome_min=config["outcome_min"],
            outcome_max=config["outcome_max"],
            n_mc=config["n_mc"],
            seed=config["seed"],
        )

        state = data["state"]
        instance.feature_names = state["feature_names"]
        instance.t = state["t"]
        instance._is_trained = state["is_trained"]
        instance._B = {arm: np.array(v) for arm, v in state["B"].items()}
        instance._f = {arm: np.array(v) for arm, v in state["f"].items()}
        # Recompute cached Cholesky factors from precision matrices
        instance._L = {arm: np.linalg.cholesky(B) for arm, B in instance._B.items()}
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        instance.metadata.n_training_samples = state["n_training_samples"]
        instance.metadata.treatment_labels = instance.treatment_labels
        instance.metadata.model_type = "LinearThompsonSampling"
        instance.metadata.n_features = instance.D
        instance.metadata.feature_names = instance.feature_names
        instance.metadata.hyperparameters = {
            "alpha": instance.alpha,
            "lam": instance.lam,
            "intercept": instance.intercept,
            "outcome_min": instance.outcome_min,
            "outcome_max": instance.outcome_max,
            "n_mc": instance.n_mc,
            "seed": instance.seed,
        }

        return instance
