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
    policy_version = 2  # per-version Monte Carlo (0.1.0 drew per request)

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
        rng = self.version_rng()
        counts: dict[str, int] = {}
        for _ in range(self.params.n_mc):
            arm1 = self._select_first_arm(rng)
            arm2 = self._select_second_arm(arm1, rng)
            key = self._pair_label(arm1, arm2)
            counts[key] = counts.get(key, 0) + 1
        return {k: c / self.params.n_mc for k, c in counts.items()}

    def _get_state(self) -> dict[str, Any]:
        return {"wins": self.wins.tolist(), "t": self.t}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.wins = np.array(state["wins"], dtype=float)
        self.t = state["t"]

    # ── DTS selection ────────────────────────────────────────────

    def _select_first_arm(self, rng: np.random.Generator) -> int:
        """Phase 1: Select first candidate using confidence bounds."""
        if self.t <= 1:
            return int(rng.integers(self.K))

        win_rates = self.wins / (self.wins + self.wins.T)
        n_comps = np.maximum(self.wins + self.wins.T, 1e-10)
        conf_width = np.sqrt(self.params.alpha * np.log(self.t) / n_comps)

        upper = win_rates + conf_width
        np.fill_diagonal(upper, 0)

        zeta = np.mean(upper > 0.5, axis=1)
        candidates = np.where(zeta == np.max(zeta))[0]

        sampled = self._sample_beta_matrix(rng)
        win_counts = np.sum(sampled > 0.5, axis=1)[candidates]

        final = candidates[win_counts == np.max(win_counts)]
        return int(rng.choice(final))

    def _select_second_arm(self, arm1: int, rng: np.random.Generator) -> int:
        """Phase 2: Select second candidate based on first."""
        prefs = np.array(
            [
                rng.beta(self.wins[j, arm1], self.wins.T[j, arm1]) if j != arm1 else 0
                for j in range(self.K)
            ]
        )

        win_rates = self.wins / (self.wins + self.wins.T)
        n_comps = np.maximum(self.wins + self.wins.T, 1e-10)
        conf_width = (
            np.sqrt(self.params.alpha * np.log(max(self.t, 1)) / n_comps) if self.t > 1 else 0.0
        )
        lower = win_rates - conf_width

        candidates = np.where((lower[:, arm1] < 0.5) & (np.arange(self.K) != arm1))[0]

        if len(candidates) == 0:
            candidates = np.arange(self.K)[np.arange(self.K) != arm1]

        if len(candidates) > 0:
            best = candidates[np.argmax(prefs[candidates])]
            return int(best)

        return 0 if arm1 != 0 else 1  # Fallback

    def _sample_beta_matrix(self, rng: np.random.Generator) -> np.ndarray:
        """Sample pairwise win probabilities from Beta posteriors."""
        sampled = np.zeros((self.K, self.K))

        for i in range(self.K):
            for j in range(i + 1, self.K):
                p = rng.beta(self.wins[i, j], self.wins.T[i, j])
                sampled[i, j] = p
                sampled[j, i] = 1 - p

        return sampled
