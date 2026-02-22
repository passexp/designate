"""Minimal standalone BWD for simulation notebooks.

This is a simplified version of the Balancing Walk Design algorithm
for use in onorm simulation notebooks. The full implementation lives
in designate-core (designate.models.bwd_model).
"""

import numpy as np


class BWD:
    """Balancing Walk Design with restarts (Arbour et al., ICML 2022)."""

    def __init__(
        self,
        N: int,
        D: int,
        delta: float = 0.05,
        q: float = 0.5,
        intercept: bool = True,
        phi: float = 1,
    ) -> None:
        self.q = q
        self.intercept = intercept
        self.delta = delta
        self.N = N
        self.D = D + int(self.intercept)
        self.value_plus = 2 * (1 - self.q)
        self.value_minus = -2 * self.q
        self.phi = phi
        self.reset()

    def set_alpha(self, N: int) -> None:
        self.alpha = np.log(2 * max(N, 1) / self.delta) * min(1 / self.q, 9.32)

    def assign_next(self, x: np.ndarray) -> int:
        if self.intercept:
            x = np.concatenate(([1], x))
        dot = x @ self.w_i
        if abs(dot) > self.alpha:
            self.w_i = np.zeros((self.D,))
            self.set_alpha(self.N - self.iterations)
            dot = x @ self.w_i

        p_i = self.q * (1 - self.phi * dot / self.alpha)

        if np.random.rand() < p_i:
            value = self.value_plus
            assignment = 1
        else:
            value = self.value_minus
            assignment = -1
        self.w_i += value * x
        self.iterations += 1
        return int((assignment + 1) / 2)

    def assign_all(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.assign_next(X[i, :]) for i in range(X.shape[0])])

    def reset(self):
        self.w_i = np.zeros((self.D,))
        self.set_alpha(self.N)
        self.iterations = 0
