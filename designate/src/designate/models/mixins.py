"""Composable mixins for model serialization and exploration policy.

Mixins provide reusable building blocks so that custom models only need to
define their core ML logic.  Combine them via multiple inheritance::

    class RF_epsgreedy(JoblibMixin, EpsGreedyMixin, OutcomeModel): ...

**JoblibMixin** — joblib-encoded learned state for models that wrap
non-JSON-serializable objects (sklearn estimators, etc.).

**EpsGreedyMixin** — turns deterministic treatment scores into an
epsilon-greedy randomised policy.

**BootstrapTSMixin** — Bootstrap Thompson Sampling via Gamma(1, 1) online
reweighting (Eckles & Kaptein, 2014).  An :class:`IncrementalModel` over *B*
bootstrap replicas.

Requires the ``joblib`` optional dependency for ``JoblibMixin``::

    pip install designate-core[joblib]
"""

from __future__ import annotations

import base64
import io
import warnings
from abc import abstractmethod
from typing import Any, ClassVar, cast

import numpy as np
from pydantic import Field

from designate.types import Covariates, Observation

from .base import BaseModel, IncrementalModel, ModelParams


class EpsGreedyParams(ModelParams):
    """Base hyperparameters for :class:`EpsGreedyMixin` models."""

    epsilon: float = Field(default=0.1, ge=0, le=1)


class BootstrapTSParams(ModelParams):
    """Base hyperparameters for :class:`BootstrapTSMixin` models."""

    n_replicas: int = Field(default=100, ge=1)


class EpsGreedyMixin(BaseModel):
    """Convert deterministic treatment scores into an epsilon-greedy policy.

    Subclass ``Params`` from :class:`EpsGreedyParams` and implement
    :meth:`score_treatments` (higher is better).
    """

    Params = EpsGreedyParams

    @property
    def params(self) -> EpsGreedyParams:
        return cast(EpsGreedyParams, self._params)

    @abstractmethod
    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        """Deterministic score per treatment that the exploration policy wraps."""

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        """Epsilon-greedy policy over :meth:`score_treatments` (pure query).

        With probability ``1 - epsilon`` the best-scoring treatment is
        selected; with probability ``epsilon`` a treatment is chosen
        uniformly at random.  Does not mutate model state.
        """
        scores = self.score_treatments(processed_covariates)
        if not scores:
            raise ValueError("score_treatments() returned an empty dict")

        best = max(scores, key=scores.__getitem__)
        n = len(scores)
        epsilon = self.params.epsilon
        probs = {t: epsilon / n for t in scores}
        probs[best] += 1.0 - epsilon
        return probs


class BootstrapTSMixin(IncrementalModel):
    """Bootstrap Thompson Sampling via Gamma(1, 1) online reweighting.

    Implements the online bootstrap of Eckles & Kaptein (2014,
    arXiv:1410.4009).  The mixin keeps *B* bootstrap replicas; each
    observation reaches every replica with an independent Exponential(1)
    weight.  Assignment probabilities are the fraction of replicas under
    which each arm scores best, with ties split uniformly at random.

    Using one shared replica for all arms keeps comparisons coherent for
    jointly estimated effects (S-/X-learners); per-arm bandits work too.

    Subclass ``Params`` from :class:`BootstrapTSParams` and implement
    :meth:`score_replica`, :meth:`update_replica` and :meth:`init_replicas`.
    """

    Params = BootstrapTSParams

    @property
    def params(self) -> BootstrapTSParams:
        return cast(BootstrapTSParams, self._params)

    @property
    def n_replicas(self) -> int:
        return self.params.n_replicas

    @abstractmethod
    def score_replica(self, processed_covariates: Covariates, replica_idx: int) -> dict[str, float]:
        """Point estimate per treatment under replica *replica_idx* (higher is better)."""

    @abstractmethod
    def update_replica(self, replica_idx: int, observation: Observation, weight: float) -> None:
        """Update one replica with a weighted observation."""

    @abstractmethod
    def init_replicas(self) -> None:
        """(Re-)initialise all replica state to the prior."""

    def _reset(self) -> None:
        self.init_replicas()

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        labels = self.treatment_labels
        wins = np.zeros(len(labels))
        for b in range(self.n_replicas):
            scores = self.score_replica(processed_covariates, b)
            values = np.array([scores[t] for t in labels])
            best = np.flatnonzero(values == values.max())
            wins[best[int(self._rng.integers(len(best)))]] += 1
        return {t: float(w) / self.n_replicas for t, w in zip(labels, wins, strict=True)}

    def _update(self, observation: Observation) -> None:
        self._label_index(observation.treatment)
        weights = self._rng.standard_exponential(size=self.n_replicas)
        for b in range(self.n_replicas):
            self.update_replica(b, observation, float(weights[b]))


class JoblibMixin(BaseModel):
    """Serialize learned state with joblib for non-JSON objects (e.g. sklearn).

    List the attributes to persist in ``_joblib_state_attributes``; they are
    stored as a base64 joblib payload inside the regular JSON envelope.

    .. warning::

        joblib uses pickle.  Only load model artifacts from sources you
        fully trust.
    """

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ()

    def _get_state(self) -> dict[str, Any]:
        import joblib

        buf = io.BytesIO()
        joblib.dump({a: getattr(self, a) for a in self._joblib_state_attributes}, buf)
        return {"joblib": base64.b64encode(buf.getvalue()).decode("ascii")}

    def _set_state(self, state: dict[str, Any]) -> None:
        import joblib

        warnings.warn(
            f"{type(self).__name__} loads joblib (pickle) state. "
            "Only load model artifacts from trusted sources.",
            stacklevel=3,
        )
        for attr, value in joblib.load(io.BytesIO(base64.b64decode(state["joblib"]))).items():
            setattr(self, attr, value)
