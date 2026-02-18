"""BWD covariate-adaptive balancer as a designate model.

Wraps the BWD ``Online`` wrapper around ``BWD`` or ``MultiBWD`` so that
the balancing walk design can be used as a treatment assignment model
within the designate framework.  Because BWD's ``assign_next`` couples
probability computation with assignment (the walk state depends on the
outcome), this model overrides ``assign_treatment`` instead of relying
on the default ``compute_treatment_probs`` → ``random.choices`` path.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
from bwd.serialization import deserialize as bwd_deserialize
from bwd.serialization import serialize as bwd_serialize

from bwd import BWD, MultiBWD, Online

from .base import BaseModel


class BWDModel(BaseModel):
    """Covariate-adaptive treatment assignment via the Balancing Walk Design.

    For two treatments, wraps ``BWD`` inside ``Online`` (automatic
    sample-size expansion).  For three or more treatments, wraps
    ``MultiBWD`` inside ``Online``.

    Unlike bandit models, BWD cannot separate probability computation
    from assignment — the walk state changes as a consequence of the
    assignment.  ``assign_treatment`` returns the treatment directly.
    ``compute_treatment_probs`` is **not meaningful** for BWD and always
    raises ``NotImplementedError``.
    """

    def __init__(
        self,
        treatment_labels: list[str],
        *,
        D: int,
        delta: float = 0.05,
        q: float | list[float] = 0.5,
        intercept: bool = True,
        phi: float = 1.0,
        seed: int | None = None,
    ) -> None:
        """
        Args:
            treatment_labels: Treatment arm names (length >= 2).
            D: Covariate dimension (*before* intercept expansion).
            delta: Probability of failure bound.
            q: Target marginal probability.  A single float for binary
                treatment, or a list of probabilities for k treatments.
            intercept: Whether BWD adds an intercept term.
            phi: Robustness parameter (1 = balance, → 0 = pure random).
            seed: Random seed for reproducibility.
        """
        super().__init__()
        if len(treatment_labels) < 2:
            msg = "BWDModel requires at least 2 treatment labels"
            raise ValueError(msg)

        self.treatment_labels = list(treatment_labels)
        self.D = D
        self.delta = delta
        self.q = q
        self.intercept = intercept
        self.phi = phi
        self.seed = seed

        cls = MultiBWD if len(treatment_labels) > 2 else BWD
        self._balancer = Online(
            cls,
            N=1,
            D=D,
            delta=delta,
            q=q,
            intercept=intercept,
            phi=phi,
            seed=seed,
        )
        self._balancer_cls_name = cls.__name__

        self._is_trained = True
        self._update_metadata()

    # ── BaseModel interface ──────────────────────────────────────────

    def train(
        self,
        covariates: dict[str, list[Any]],
        treatments: list[str],
        responses: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """BWD is online-only — replay historical covariates through the walk.

        This feeds each covariate vector through ``assign_next`` to build
        up the walk state.  The *actual* historical treatment assignments
        are ignored because the walk must be replayed sequentially.
        """
        if not covariates:
            return
        keys = list(covariates.keys())
        n = len(covariates[keys[0]])
        for i in range(n):
            x = np.array([covariates[k][i] for k in keys], dtype=float)
            self._balancer.assign_next(x)
        self.metadata.n_training_samples = n
        self._is_trained = True
        self._update_metadata()

    def partial_fit(
        self,
        covariates: dict[str, Any],
        treatment: str,
        response: Any = None,
    ) -> None:
        """No-op — BWD state is updated inside ``assign_treatment``.

        The walk state is maintained as a side effect of assignment.
        There is nothing additional to learn from the response.
        """

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Not supported — BWD couples assignment with state update.

        Use ``assign_treatment`` instead.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "BWDModel does not support compute_treatment_probs. "
            "Use assign_treatment(covariates) instead."
        )

    def assign_treatment(self, covariates: dict[str, Any]) -> str:
        """Assign a treatment using the balancing walk.

        Feeds the covariate vector to the underlying BWD balancer's
        ``assign_next`` and maps the integer result to a treatment label.

        Args:
            covariates: Preprocessed (and normalized) covariate values.

        Returns:
            The assigned treatment label.
        """
        x = np.array(list(covariates.values()), dtype=float)
        idx = int(self._balancer.assign_next(x))
        self.metadata.n_training_samples += 1
        return self.treatment_labels[idx]

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the model to a JSON-compatible dictionary."""
        balancer_json = bwd_serialize(self._balancer.balancer)

        return {
            "version": "1.0",
            "class": "BWDModel",
            "config": {
                "treatment_labels": self.treatment_labels,
                "D": self.D,
                "delta": self.delta,
                "q": self.q,
                "intercept": self.intercept,
                "phi": self.phi,
                "seed": self.seed,
                "balancer_cls": self._balancer_cls_name,
            },
            "state": {
                "balancer": balancer_json,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BWDModel:
        """Reconstruct from a dictionary."""
        if data.get("class") != "BWDModel":
            msg = f"Cannot deserialize {data.get('class')} as BWDModel"
            raise ValueError(msg)

        config = data["config"]
        instance = cls(
            treatment_labels=config["treatment_labels"],
            D=config["D"],
            delta=config["delta"],
            q=config["q"],
            intercept=config["intercept"],
            phi=config["phi"],
            seed=config["seed"],
        )

        state = data["state"]
        # Restore the balancer from bwd's serialization
        restored_balancer = bwd_deserialize(state["balancer"])
        instance._balancer.balancer = restored_balancer
        instance._is_trained = state["is_trained"]
        instance.metadata.n_training_samples = state["n_training_samples"]
        instance._update_metadata()

        return instance

    # ── Internal ─────────────────────────────────────────────────────

    def _update_metadata(self) -> None:
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "BWD"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.hyperparameters = {
            "D": self.D,
            "delta": self.delta,
            "q": self.q,
            "intercept": self.intercept,
            "phi": self.phi,
            "seed": self.seed,
            "balancer_cls": self._balancer_cls_name,
        }
        self.metadata.additional_info = {
            "uses_covariates": True,
            "n_treatments": len(self.treatment_labels),
        }
