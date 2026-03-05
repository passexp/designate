"""Balancing Walk Design model for covariate-adaptive treatment assignment.

Native implementation of the Balancing Walk Design (Arbour et al., ICML 2022)
as a designate model.  Supports binary (k=2) and multi-treatment (k>2)
experiments.  Multi-treatment uses a binary tree of binary BWD walkers,
with each internal node balancing between the treatment groups on its
left and right subtrees.

The core probability formula is:

    p = q * (1 - phi * x·w / alpha)

where q is the target marginal probability, phi controls the balance–
randomisation trade-off, w is the running imbalance vector, and alpha
is a normalising constant that keeps p in [0, 1].
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np

from designate.types import (
    AssignmentResult,
    Covariates,
    CovariatesBatch,
    DiscreteAssignment,
    Response,
)

from .base import BaseModel, UpdateSemantics
from .rng import restore_rng_state, serialize_rng_state

# ── Internal binary walker ───────────────────────────────────────────


class _Walker:
    """A single binary BWD walker (internal, not a BaseModel).

    Implements the core balancing walk for a binary split with target
    probability *q* for the "right" branch.
    """

    __slots__ = (
        "N",
        "D",
        "delta",
        "q",
        "intercept",
        "phi",
        "seed",
        "_rng",
        "w",
        "iterations",
        "alpha",
        "_value_plus",
        "_value_minus",
    )

    def __init__(
        self,
        *,
        N: int,
        D: int,
        delta: float,
        q: float,
        intercept: bool,
        phi: float,
        seed: int | None,
    ) -> None:
        self.N = N
        self.D = D + int(intercept)
        self.delta = delta
        self.q = q
        self.intercept = intercept
        self.phi = phi
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._value_plus = 1.0 - q
        self._value_minus = -q
        self.w = np.zeros(self.D)
        self.iterations = 0
        self.alpha = self._compute_alpha(N)

    # ── Alpha / restart ──────────────────────────────────────────

    def _compute_alpha(self, remaining: int) -> float:
        if remaining <= 0:
            return float("inf")
        return math.sqrt(2.0 * self.D * math.log(2.0 * remaining / self.delta))

    def _expand_x(self, x: np.ndarray) -> np.ndarray:
        """Prepend intercept if configured."""
        if self.intercept:
            return np.concatenate(([1.0], x))
        return x

    def _maybe_restart(self, xf: np.ndarray) -> None:
        """Reset walk if |x·w| exceeds alpha."""
        dot = float(xf @ self.w)
        if abs(dot) > self.alpha:
            self.w = np.zeros(self.D)
            self.alpha = self._compute_alpha(self.N - self.iterations)

    # ── Auto-expand N ────────────────────────────────────────────

    def _ensure_capacity(self) -> None:
        """Double N if we've exhausted the current budget."""
        while self.iterations >= self.N:
            self.N *= 2
            self.alpha = self._compute_alpha(self.N - self.iterations)

    # ── Probability computation (read-only) ──────────────────────

    def treatment_prob(self, x: np.ndarray) -> float:
        """Return P(right | x) without mutating state.

        ``x`` should be the raw covariate vector (pre-intercept).
        """
        xf = self._expand_x(x)
        dot = float(xf @ self.w)
        if abs(dot) > self.alpha:
            # Would restart — after restart dot becomes 0 → p = q
            return self.q
        p = self.q * (1.0 - self.phi * dot / self.alpha)
        return max(0.0, min(1.0, p))

    # ── Assignment (mutates state) ───────────────────────────────

    def assign_and_update(self, x: np.ndarray) -> int:
        """Assign 0 or 1 and update the walk. Returns treatment index."""
        self._ensure_capacity()
        xf = self._expand_x(x)
        self._maybe_restart(xf)
        dot = float(xf @ self.w)
        p = max(0.0, min(1.0, self.q * (1.0 - self.phi * dot / self.alpha)))

        if self._rng.random() < p:
            self.w += self._value_plus * xf
            assignment = 1
        else:
            self.w += self._value_minus * xf
            assignment = 0
        self.iterations += 1
        return assignment

    def forced_update(self, x: np.ndarray, go_right: bool) -> None:
        """Update walk state as if a specific direction was chosen."""
        self._ensure_capacity()
        xf = self._expand_x(x)
        self._maybe_restart(xf)
        if go_right:
            self.w += self._value_plus * xf
        else:
            self.w += self._value_minus * xf
        self.iterations += 1

    # ── Serialization ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "w": self.w.tolist(),
            "iterations": self.iterations,
            "N": self.N,
            "alpha": self.alpha,
            "rng_state": serialize_rng_state(self._rng),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.w = np.array(state["w"], dtype=float)
        self.iterations = state["iterations"]
        self.N = state["N"]
        self.alpha = state["alpha"]
        if "rng_state" in state:
            restore_rng_state(self._rng, state["rng_state"])


# ── Tree helpers ─────────────────────────────────────────────────────


def _left(i: int) -> int:
    return 2 * i + 1


def _right(i: int) -> int:
    return 2 * (i + 1)


def _parent(i: int) -> int:
    return (i - 1) // 2


# ── BWDModel ─────────────────────────────────────────────────────────


class BWDModel(BaseModel):
    """Covariate-adaptive treatment assignment via the Balancing Walk Design.

    For two treatments, uses a single binary walker.  For three or more
    treatments, builds a binary tree of walkers (one per internal node)
    that ensures pairwise balance across all treatment groups.

    ``compute_treatment_probs`` returns the current assignment
    probabilities without mutating state.  ``assign_treatment`` computes
    probabilities, samples, and then advances the walk.
    """

    update_semantics = UpdateSemantics.ASSIGNMENT_TIME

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
        initial_N: int = 128,
        feature_names: list[str] | None = None,
    ) -> None:
        """
        Args:
            treatment_labels: Treatment arm names (length >= 2).
            D: Covariate dimension (*before* intercept expansion).
            delta: Probability of failure bound.
            q: Target marginal probability.  A single float for binary
                treatment, or a list of probabilities for k treatments.
            intercept: Whether to add an intercept term to covariates.
            phi: Robustness parameter (1 = full balance, 0 = pure random).
            seed: Random seed for reproducibility.
            initial_N: Initial horizon for the balancing walk.  The walk
                auto-expands by doubling when exhausted, but starting with
                a larger horizon gives tighter alpha bounds from the first
                assignment.  The paper's analysis assumes a fixed horizon,
                so auto-expansion provides weaker theoretical guarantees.
            feature_names: Optional ordered list of covariate names.  When
                provided, dict-based methods enforce that incoming keys match
                these names and use this ordering for the covariate vector.
                If ``None``, feature names are captured from the first call
                to ``assign_treatment``, ``compute_treatment_probs``, or
                ``train``.
        """
        super().__init__()
        if len(treatment_labels) < 2:
            msg = "BWDModel requires at least 2 treatment labels"
            raise ValueError(msg)
        if feature_names is not None and len(feature_names) != D:
            msg = f"feature_names length ({len(feature_names)}) must equal D ({D})"
            raise ValueError(msg)

        self.treatment_labels = list(treatment_labels)
        self.D = D
        self.delta = delta
        self.q = q
        self.intercept = intercept
        self.phi = phi
        self.seed = seed
        self.initial_N = initial_N
        self.feature_names: list[str] | None = list(feature_names) if feature_names else None

        self._rng = np.random.default_rng(seed)
        self._nodes: dict[int, _Walker | int] = {}
        self._build_tree()

        self._is_trained = True
        self._update_metadata()

    # ── Covariate ordering ─────────────────────────────────────

    def _covariates_to_array(self, covariates: Covariates) -> np.ndarray:
        """Convert a covariate dict to a numpy array with consistent ordering.

        On the first call, captures and stores ``feature_names`` from the
        dict keys (sorted).  Subsequent calls validate that the same keys
        are present and use the stored ordering.
        """
        if self.feature_names is None:
            self.feature_names = sorted(covariates.keys())
            if len(self.feature_names) != self.D:
                msg = (
                    f"Expected {self.D} covariates but got {len(self.feature_names)}: "
                    f"{self.feature_names}"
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
        return np.array([covariates[k] for k in self.feature_names], dtype=float)

    # ── Tree construction ────────────────────────────────────────

    def _normalised_probs(self) -> list[float]:
        """Return normalised per-treatment probabilities from q.

        For binary (K=2), q is P(right/treatment-1).  The returned list
        is ``[1 - q, q]``.  For K>2 with a scalar q, uniform ``1/K`` is
        used.  For K>2 with a list, probabilities are normalised to sum
        to 1.
        """
        q = self.q
        K = len(self.treatment_labels)
        if isinstance(q, (int, float)):
            fq = float(q)
            return [1.0 - fq, fq] if K == 2 else [1.0 / K] * K
        return [p / sum(q) for p in q]

    def _build_tree(self) -> None:
        """Build the binary tree of walkers."""
        qs = self._normalised_probs()
        K = len(qs)

        if K == 2:
            self._nodes = {
                0: _Walker(
                    N=self.initial_N,
                    D=self.D,
                    delta=self.delta,
                    q=qs[1],
                    intercept=self.intercept,
                    phi=self.phi,
                    seed=self.seed,
                ),
                1: 0,  # left leaf
                2: 1,  # right leaf
            }
            return

        # Multi-treatment: build a balanced binary tree
        child_rng = np.random.default_rng(self.seed)

        num_levels = int(np.ceil(np.log2(K)))
        num_leaves = int(2**num_levels)
        extra_leaves = num_leaves - K
        num_nodes = int(2 ** (num_levels + 1) - 1)

        weights: dict[int, float] = {}

        # Assign treatments to leaves
        trt_by_leaf: list[int] = []
        num_leaves_by_trt: list[int] = []
        for trt in range(K):
            if len(trt_by_leaf) % 2 == 0 and extra_leaves > 0:
                num_trt = 2 * (int(np.floor((extra_leaves - 1) / 2)) + 1)
                extra_leaves -= num_trt - 1
            else:
                num_trt = 1
            trt_by_leaf += [trt] * num_trt
            num_leaves_by_trt.append(num_trt)

        for leaf, trt in enumerate(trt_by_leaf):
            node_idx = num_nodes - num_leaves + leaf
            self._nodes[node_idx] = trt
            weights[node_idx] = qs[trt] / num_leaves_by_trt[trt]

        # Build internal nodes bottom-up
        for cur_node in range(num_nodes - 1, 0, -1):
            par = _parent(cur_node)
            left_idx = _left(par)
            right_idx = _right(par)

            if left_idx not in self._nodes or right_idx not in self._nodes:
                continue

            left_node = self._nodes[left_idx]
            right_node = self._nodes[right_idx]

            if left_node == right_node and isinstance(left_node, int):
                self._nodes[par] = left_node
                weights[par] = weights[left_idx] + weights[right_idx]
            elif par not in self._nodes:
                lw = weights[left_idx]
                rw = weights[right_idx]
                pr_right = rw / (lw + rw)
                child_seed = int(child_rng.integers(2**31)) if self.seed is not None else None
                self._nodes[par] = _Walker(
                    N=self.initial_N,
                    D=self.D,
                    delta=self.delta,
                    q=pr_right,
                    intercept=self.intercept,
                    phi=self.phi,
                    seed=child_seed,
                )
                weights[par] = lw + rw

    # ── BaseModel interface ──────────────────────────────────────

    def train(
        self,
        covariates: CovariatesBatch,
        treatments: list[str],
        responses: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Replay historical treatments through the walk to build state.

        Uses ``forced_update`` to replay the actual historical treatment
        assignments, so the walk state reflects the true experimental
        imbalance rather than re-randomised counterfactual assignments.
        """
        if not covariates:
            return
        keys = list(covariates.keys())
        n = len(covariates[keys[0]])

        # Capture or validate feature names from training data
        if self.feature_names is None:
            self.feature_names = sorted(keys)
            if len(self.feature_names) != self.D:
                msg = (
                    f"Expected {self.D} covariates but got {len(self.feature_names)}: "
                    f"{self.feature_names}"
                )
                raise ValueError(msg)
        else:
            incoming = set(keys)
            expected = set(self.feature_names)
            if incoming != expected:
                msg = (
                    f"Covariate keys mismatch: expected {sorted(expected)}, got {sorted(incoming)}"
                )
                raise ValueError(msg)

        label_to_idx = {label: i for i, label in enumerate(self.treatment_labels)}
        for i in range(n):
            x = np.array([covariates[k][i] for k in self.feature_names], dtype=float)
            trt_idx = label_to_idx[treatments[i]]
            self._update_walk_for_treatment(x, trt_idx)
        self.metadata.n_training_samples = n
        self._is_trained = True
        self._update_metadata()

    def partial_fit(
        self,
        covariates: Covariates,
        treatment: str,
        response: Response = None,
    ) -> None:
        """No-op — BWD state is updated inside ``assign_treatment``."""

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Compute assignment probabilities without mutating walk state."""
        x = self._covariates_to_array(processed_covariates)
        probs = self._compute_tree_probs(x)
        return {self.treatment_labels[i]: probs[i] for i in range(len(self.treatment_labels))}

    def assign_treatment(self, covariates: Covariates) -> AssignmentResult:
        """Walk the tree atomically, letting each walker decide and update.

        Each internal-node walker independently samples its direction and
        advances its own RNG, matching the BWD algorithm in Arbour et al.
        (2022).  This ensures walk updates are consistent with the
        stochastic decisions each walker actually made.

        After assignment, ``last_assignment_probs`` holds the probability
        dict computed before the walk advanced.
        """
        x = self._covariates_to_array(covariates)
        probs = self._compute_tree_probs(x)
        self.last_assignment_probs = {
            self.treatment_labels[i]: probs[i] for i in range(len(self.treatment_labels))
        }
        idx = self._assign_index(x)
        self.metadata.n_training_samples += 1
        return DiscreteAssignment(label=self.treatment_labels[idx])

    # ── Serialization ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the model to a JSON-compatible dictionary."""
        node_states: dict[str, Any] = {}
        for idx, node in self._nodes.items():
            if isinstance(node, _Walker):
                node_states[str(idx)] = node.to_dict()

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
                "initial_N": self.initial_N,
                "feature_names": self.feature_names,
            },
            "state": {
                "nodes": node_states,
                "rng_state": serialize_rng_state(self._rng),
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
            initial_N=config.get("initial_N", 128),
            feature_names=config.get("feature_names"),
        )

        state = data["state"]
        for idx_str, walker_state in state["nodes"].items():
            idx = int(idx_str)
            node = instance._nodes.get(idx)
            if isinstance(node, _Walker):
                node.restore_state(walker_state)

        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        instance._is_trained = state["is_trained"]
        instance.metadata.n_training_samples = state["n_training_samples"]
        instance._update_metadata()
        return instance

    # ── Internal ─────────────────────────────────────────────────

    def _compute_tree_probs(self, x: np.ndarray) -> list[float]:
        """Compute per-treatment probabilities by traversing the tree."""
        K = len(self.treatment_labels)
        probs = [0.0] * K
        self._accumulate_probs(0, x, 1.0, probs)
        total = sum(probs)
        if total > 0:
            return [p / total for p in probs]
        return [1.0 / K] * K

    def _accumulate_probs(
        self, idx: int, x: np.ndarray, path_prob: float, out: list[float]
    ) -> None:
        """Recursively accumulate treatment probabilities."""
        node = self._nodes.get(idx)
        if node is None:
            return
        if isinstance(node, int):
            out[node] += path_prob
            return
        p_right = node.treatment_prob(x)
        p_left = 1.0 - p_right
        self._accumulate_probs(_left(idx), x, path_prob * p_left, out)
        self._accumulate_probs(_right(idx), x, path_prob * p_right, out)

    def _assign_index(self, x: np.ndarray) -> int:
        """Walk the tree, calling assign_and_update at each internal node."""
        cur = 0
        while isinstance(self._nodes[cur], _Walker):
            walker: _Walker = self._nodes[cur]  # ty: ignore[invalid-assignment]
            assignment = walker.assign_and_update(x)
            cur = _right(cur) if assignment == 1 else _left(cur)
        result = self._nodes[cur]
        assert isinstance(result, int)
        return result

    def _update_walk_for_treatment(self, x: np.ndarray, target: int) -> None:
        """Update walk state along the path to a specific treatment leaf."""
        self._walk_path(0, x, target)

    def _walk_path(self, idx: int, x: np.ndarray, target: int) -> bool:
        """Recursively find and update the path to a target leaf. Returns True if found."""
        node = self._nodes.get(idx)
        if node is None:
            return False
        if isinstance(node, int):
            return node == target

        # Try left (go_right=False)
        if self._walk_path(_left(idx), x, target):
            node.forced_update(x, go_right=False)
            return True
        # Try right (go_right=True)
        if self._walk_path(_right(idx), x, target):
            node.forced_update(x, go_right=True)
            return True
        return False

    def _update_metadata(self) -> None:
        self.metadata.treatment_labels = self.treatment_labels
        self.metadata.model_type = "BWD"
        self.metadata.trained_at = datetime.now(UTC)
        self.metadata.n_features = self.D
        self.metadata.feature_names = self.feature_names
        self.metadata.hyperparameters = {
            "D": self.D,
            "delta": self.delta,
            "q": self.q,
            "intercept": self.intercept,
            "phi": self.phi,
            "seed": self.seed,
        }
        self.metadata.additional_info = {
            "uses_covariates": True,
            "n_treatments": len(self.treatment_labels),
        }
