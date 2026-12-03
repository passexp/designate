"""Balancing Walk Design model for covariate-adaptive treatment assignment.

Native implementation of the Balancing Walk Design (Arbour et al., ICML 2022).
Two treatments use a single binary walker; more than two use a binary tree of
walkers, each internal node balancing the treatment groups of its subtrees.

The core probability formula is:

    p = q * (1 - phi * x·w / alpha)

where q is the target marginal probability, phi controls the balance–
randomisation trade-off, w is the running imbalance vector, and alpha
is a normalising constant that keeps p in [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from pydantic import Field

from designate.types import AssignmentResult, Covariates, DiscreteAssignment, Observation

from .base import AssignmentTimeModel, CovariateModel, ModelParams

# ── Internal binary walker ───────────────────────────────────────────


class _Walker:
    """A single binary BWD walker with target probability *q* for "right".

    Walkers are deterministic: the model samples each direction and passes
    it to :meth:`step`.
    """

    __slots__ = ("N", "D", "delta", "q", "intercept", "phi", "w", "iterations", "alpha")

    def __init__(
        self,
        *,
        N: int,
        D: int,
        delta: float,
        q: float,
        intercept: bool,
        phi: float,
    ) -> None:
        self.N = N
        self.D = D + int(intercept)
        self.delta = delta
        self.q = q
        self.intercept = intercept
        self.phi = phi
        self.w = np.zeros(self.D)
        self.iterations = 0
        self.alpha = self._compute_alpha(N)

    def _compute_alpha(self, remaining: int) -> float:
        """Normalising constant ``log(2N/delta) * min(1/q, 9.32)`` (Corollary 2).

        Matches the reference implementation; dimension-free.
        """
        if remaining <= 0:
            return float("inf")
        return math.log(2.0 * remaining / self.delta) * min(1.0 / self.q, 9.32)

    def _expand_x(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate(([1.0], x)) if self.intercept else x

    def _next_step(self, xf: np.ndarray) -> tuple[int, float, np.ndarray, float]:
        """State the walker would use for the next unit: ``(N, alpha, w, p_right)``.

        Applies horizon doubling and the restart rule without mutating, so
        the probability that is logged is exactly the one that is sampled.
        """
        N, alpha, w = self.N, self.alpha, self.w
        while self.iterations >= N:
            N *= 2
            alpha = self._compute_alpha(N - self.iterations)
        dot = float(xf @ w)
        if abs(dot) > alpha:
            w = np.zeros(self.D)
            alpha = self._compute_alpha(N - self.iterations)
            dot = 0.0
        p = max(0.0, min(1.0, self.q * (1.0 - self.phi * dot / alpha)))
        return N, alpha, w, p

    def treatment_prob(self, x: np.ndarray) -> float:
        """P(right | x) for the next unit (read-only)."""
        return self._next_step(self._expand_x(x))[3]

    def step(self, x: np.ndarray, u: float | None = None, *, right: bool | None = None) -> bool:
        """Advance the walk by one unit and return the direction taken.

        Pass a uniform draw *u* to sample the direction (``u < P(right)``),
        or force it with *right* (history replay).
        """
        xf = self._expand_x(x)
        self.N, self.alpha, self.w, p = self._next_step(xf)
        if right is None:
            assert u is not None
            right = u < p
        self.w = self.w + (2.0 * (1.0 - self.q) if right else -2.0 * self.q) * xf
        self.iterations += 1
        return right

    def to_dict(self) -> dict[str, Any]:
        return {
            "w": self.w.tolist(),
            "iterations": self.iterations,
            "N": self.N,
            "alpha": self.alpha,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.w = np.array(state["w"], dtype=float)
        self.iterations = state["iterations"]
        self.N = state["N"]
        self.alpha = state["alpha"]


# ── Tree helpers ─────────────────────────────────────────────────────


def _left(i: int) -> int:
    return 2 * i + 1


def _right(i: int) -> int:
    return 2 * (i + 1)


# ── BWDModel ─────────────────────────────────────────────────────────


class BWDParams(ModelParams):
    """Hyperparameters for :class:`BWDModel`.

    Attributes:
        delta: Failure-probability bound.
        q: Target allocation — ``None`` for uniform, a float (probability
            of the second arm) for two treatments, or one weight per treatment.
        intercept: Add an intercept term to covariates.
        phi: Robustness (1 = full balance, 0 = pure randomisation).
        initial_N: Initial walk horizon.  The walk doubles its horizon when
            exhausted; a larger start gives tighter bounds from the first
            unit, while the paper's analysis assumes a fixed horizon.
    """

    delta: float = Field(default=0.05, gt=0, lt=1)
    q: float | list[float] | None = None
    intercept: bool = True
    phi: float = Field(default=1.0, ge=0, le=1)
    initial_N: int = Field(default=128, ge=1)


class BWDModel(CovariateModel, AssignmentTimeModel):
    """Covariate-adaptive assignment via the Balancing Walk Design.

    ``compute_treatment_probs`` is read-only; ``assign_treatment`` samples
    and advances the walk; ``absorb`` advances it by recorded assignments.
    """

    Params = BWDParams

    @property
    def params(self) -> BWDParams:
        return cast(BWDParams, self._params)

    def _target_probs(self) -> list[float]:
        """Per-treatment target probabilities from ``q``."""
        q, K = self.params.q, len(self.treatment_labels)
        if K < 2:
            msg = "BWDModel requires at least 2 treatment labels"
            raise ValueError(msg)
        if q is None:
            return [1.0 / K] * K
        if isinstance(q, float | int):
            if K != 2:
                msg = f"A scalar q only applies to 2 treatments; give {K} weights for {K}"
                raise ValueError(msg)
            if not 0.0 < q < 1.0:
                msg = f"q must lie in (0, 1), got {q}"
                raise ValueError(msg)
            return [1.0 - float(q), float(q)]
        if len(q) != K or any(p <= 0 for p in q):
            msg = f"q must have {K} positive weights, got {q}"
            raise ValueError(msg)
        return [p / sum(q) for p in q]

    def _walker(self, q: float) -> _Walker:
        p = self.params
        return _Walker(
            N=p.initial_N,
            D=self.D,
            delta=p.delta,
            q=q,
            intercept=p.intercept,
            phi=p.phi,
        )

    def _reset(self) -> None:
        """Build the tree of walkers (leaves are treatment indices)."""
        qs = self._target_probs()
        K = len(qs)
        self._nodes: dict[int, _Walker | int] = {}

        def build(idx: int, start: int, stop: int) -> float:
            if stop - start == 1:
                self._nodes[idx] = start
                return qs[start]
            # Each arm has exactly one leaf: its label then identifies every
            # walker updated by an assignment, including during history replay.
            middle = (start + stop) // 2
            lw = build(_left(idx), start, middle)
            rw = build(_right(idx), middle, stop)
            self._nodes[idx] = self._walker(rw / (lw + rw))
            return lw + rw

        build(0, 0, K)

    # ── Model interface ──────────────────────────────────────────

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        K = len(self.treatment_labels)
        probs = [0.0] * K
        self._accumulate_probs(0, processed_covariates, 1.0, probs)
        total = sum(probs)
        probs = [p / total for p in probs] if total > 0 else [1.0 / K] * K
        return dict(zip(self.treatment_labels, probs, strict=True))

    def assign_treatment(self, covariates: Covariates) -> AssignmentResult:
        """Walk the tree, letting each walker sample its direction and advance."""
        self.last_assignment_probs = self.compute_treatment_probs(covariates)
        cur = 0
        node = self._nodes[cur]
        while isinstance(node, _Walker):
            cur = _right(cur) if node.step(covariates, self._rng.random()) else _left(cur)
            node = self._nodes[cur]
        self.metadata.n_training_samples += 1
        return DiscreteAssignment(label=self.treatment_labels[node])

    def absorb(self, observations: Sequence[Observation]) -> None:
        """Advance the walk by forcing the recorded treatments, in order."""
        for obs in observations:
            self._walk_path(0, obs.covariates, self._label_index(obs.treatment))
        self.metadata.n_training_samples += len(observations)

    # ── Serialization ────────────────────────────────────────────

    def _get_state(self) -> dict[str, Any]:
        return {
            "tree_layout": "unique_leaves_v1",
            "walkers": {
                str(idx): node.to_dict()
                for idx, node in self._nodes.items()
                if isinstance(node, _Walker)
            },
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        if state.get("tree_layout") != "unique_leaves_v1":
            msg = "Unsupported BWD tree layout; rebuild the model from its assignment history"
            raise ValueError(msg)
        for idx_str, walker_state in state["walkers"].items():
            node = self._nodes[int(idx_str)]
            assert isinstance(node, _Walker)
            node.restore_state(walker_state)

    # ── Internal ─────────────────────────────────────────────────

    def _accumulate_probs(
        self, idx: int, x: np.ndarray, path_prob: float, out: list[float]
    ) -> None:
        node = self._nodes.get(idx)
        if node is None:
            return
        if isinstance(node, int):
            out[node] += path_prob
            return
        p_right = node.treatment_prob(x)
        self._accumulate_probs(_left(idx), x, path_prob * (1.0 - p_right), out)
        self._accumulate_probs(_right(idx), x, path_prob * p_right, out)

    def _walk_path(self, idx: int, x: np.ndarray, target: int) -> bool:
        """Force every walker on the root-to-*target* path; return True if found."""
        node = self._nodes.get(idx)
        if node is None:
            return False
        if isinstance(node, int):
            return node == target
        for child, right in ((_left(idx), False), (_right(idx), True)):
            if self._subtree_contains(child, target):
                node.step(x, right=right)
                return self._walk_path(child, x, target)
        return False

    def _subtree_contains(self, idx: int, target: int) -> bool:
        node = self._nodes.get(idx)
        if node is None:
            return False
        if isinstance(node, int):
            return node == target
        return self._subtree_contains(_left(idx), target) or self._subtree_contains(
            _right(idx), target
        )
