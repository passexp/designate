"""Double Thompson Sampling for adaptive pairwise comparisons (dueling bandits).

Wu & Liu (2016).  Each assignment is a *pair* of arms to compare; the
response is the label of the winning arm, or ``"tie"``.  Pairwise win
counts ``wins[i, j]`` (``i`` beat ``j``) carry Beta(1, 1) priors.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from pydantic import Field

from designate.types import Observation, PairAssignment

from .base import ContextFreeModel, IncrementalModel, ModelParams

TIE = "tie"


class DoubleThompsonSamplingParams(ModelParams):
    """Hyperparameters for :class:`DoubleThompsonSamplingModel`.

    Attributes:
        alpha: Confidence-bound scale for candidate elimination.
        n_mc: Monte Carlo runs of the pair selection when a model version's
            probabilities are computed (once per version, not per request).
    """

    alpha: float = Field(default=0.5, gt=0)
    n_mc: int = Field(default=1000, ge=1)


class DoubleThompsonSamplingModel(ContextFreeModel, IncrementalModel):
    """Double Thompson Sampling over pairwise win counts.

    ``compute_treatment_probs`` returns probabilities over *pairs*, keyed by
    :meth:`PairAssignment.to_label` (``"A,B"``, in ``treatment_labels``
    order), so the logged propensity is that of the pair actually shown.
    They are the frequencies of ``n_mc`` runs of the selection procedure,
    computed once per model version from the version's generator.
    """

    Params = DoubleThompsonSamplingParams

    @property
    def params(self) -> DoubleThompsonSamplingParams:
        return cast(DoubleThompsonSamplingParams, self._params)

    result_type = PairAssignment

    def _reset(self) -> None:
        if len(self.treatment_labels) < 2:
            msg = "DoubleThompsonSamplingModel requires at least 2 treatment labels"
            raise ValueError(msg)
        invalid = [t for t in self.treatment_labels if not t or "," in t or t == TIE]
        if invalid:
            msg = (
                "DTS arm labels must be non-empty, contain no commas, and not be 'tie'; "
                f"got {invalid!r}"
            )
            raise ValueError(msg)
        K = len(self.treatment_labels)
        self.wins = np.ones((K, K))
        self.t = 0

    @property
    def K(self) -> int:
        return len(self.treatment_labels)

    def assignment_labels(self) -> list[str]:
        """Every unordered pair, as ``"A,B"`` in ``treatment_labels`` order."""
        return [self._pair_label(i, j) for i in range(self.K) for j in range(i + 1, self.K)]

    def _pair_label(self, i: int, j: int) -> str:
        i, j = min(i, j), max(i, j)
        return PairAssignment(self.treatment_labels[i], self.treatment_labels[j]).to_label()

    def validate_response(self, treatment: str, response: Any) -> None:
        pair = PairAssignment.from_label(treatment)
        if response not in (pair.first, pair.second, TIE):
            allowed = f"{pair.first!r}, {pair.second!r} or {TIE!r}"
            msg = f"DTS response must be {allowed}, got {response!r}"
            raise ValueError(msg)

    def _update(self, observation: Observation) -> None:
        self.validate_response(observation.treatment, observation.response)
        pair = PairAssignment.from_label(observation.treatment)
        a, b = self._label_index(pair.first), self._label_index(pair.second)
        if observation.response == pair.first:
            self.wins[a, b] += 1
        elif observation.response == pair.second:
            self.wins[b, a] += 1
        self.t += 1

    def _version_probs(self) -> dict[str, float]:
        """Frequencies of ``n_mc`` runs of the two-phase pair selection, vectorized over runs."""
        rng = self.version_rng()
        K, n = self.K, self.params.n_mc
        others = ~np.eye(K, dtype=bool)
        runs = np.arange(n)
        win_rates, width = self._bounds()

        # Phase 1: among the arms with the most upper bounds above 1/2, the
        # one winning the most sampled comparisons (ties broken at random).
        if self.t <= 1:
            arm1 = rng.integers(K, size=n)
        else:
            upper = np.where(others, win_rates + width, 0.0)
            zeta = np.mean(upper > 0.5, axis=1)
            draws = rng.beta(self.wins, self.wins.T, size=(n, K, K))  # P(i beats j), i < j
            beats = np.where(np.triu(others), draws, 1.0 - draws.transpose(0, 2, 1)) > 0.5
            wins = np.sum(beats & others, axis=2) + rng.random((n, K))
            arm1 = np.argmax(np.where(zeta == zeta.max(), wins, -1.0), axis=1)

        # Phase 2: among the arms *arm1* does not confidently beat (all others
        # if none), the one with the highest sampled preference over *arm1*.
        eligible = (win_rates - width).T < 0.5  # eligible[a, j]: j not confidently beaten by a
        eligible &= others
        none = ~eligible.any(axis=1)
        eligible[none] = others[none]
        # prefs[r, j] ~ Beta(wins[j, a], wins[a, j]) with a = arm1[r]
        prefs = rng.beta(self.wins, self.wins.T, size=(n, K, K))[runs, :, arm1]
        arm2 = np.argmax(np.where(eligible[arm1], prefs, -1.0), axis=1)

        pairs = np.minimum(arm1, arm2) * K + np.maximum(arm1, arm2)  # pair labels are unordered
        codes, counts = np.unique(pairs, return_counts=True)
        return {
            self._pair_label(int(code // K), int(code % K)): float(count) / n
            for code, count in zip(codes, counts, strict=True)
        }

    def _get_state(self) -> dict[str, Any]:
        return {"wins": self.wins.tolist(), "t": self.t}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.wins = np.array(state["wins"], dtype=float)
        self.t = state["t"]

    # ── DTS selection ────────────────────────────────────────────

    def _bounds(self) -> tuple[np.ndarray, np.ndarray | float]:
        """Pairwise win rates and confidence widths of the current version."""
        win_rates = self.wins / (self.wins + self.wins.T)
        n_comps = np.maximum(self.wins + self.wins.T, 1e-10)
        conf_width = np.sqrt(self.params.alpha * np.log(self.t) / n_comps) if self.t > 1 else 0.0
        return win_rates, conf_width
