"""Composable mixins for model serialization and exploration policy.

Mixins provide reusable building blocks so that custom models only need to
define their core ML logic.  Combine them via multiple inheritance::

    class RF_epsgreedy(JoblibMixin, EpsGreedyMixin, BaseModel): ...

**JoblibMixin** — joblib-based ``to_dict``/``from_dict`` for models that wrap
non-JSON-serializable objects (sklearn estimators, etc.).

**EpsGreedyMixin** — turns deterministic treatment scores into an
epsilon-greedy randomised policy.

**BootstrapTSMixin** — Bootstrap Thompson Sampling via Gamma(1, 1) online
reweighting (Eckles & Kaptein, 2014).  Maintains *B* bootstrap replicas and
provides ``compute_treatment_probs``, ``partial_fit``, and ``train``.

Requires the ``joblib`` optional dependency for ``JoblibMixin``::

    pip install designate-core[joblib]
"""

from __future__ import annotations

import base64
import io
import logging
import warnings
from typing import Any, ClassVar

import numpy as np

logger = logging.getLogger(__name__)


class EpsGreedyMixin:
    """Convert deterministic treatment scores into an epsilon-greedy policy.

    Subclasses must:

    - Set ``self.epsilon`` (float in [0, 1]) in ``__init__``.
    - Implement :meth:`score_treatments` returning a ``dict[str, float]``
      where higher values indicate better treatments.

    The mixin then provides :meth:`compute_treatment_probs` which satisfies
    the ``BaseModel`` abstract method.
    """

    def score_treatments(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Return a score for each treatment (higher = better).

        This is the deterministic prediction that the exploration policy
        wraps.  Subclasses **must** override this method.
        """
        raise NotImplementedError("Subclass must implement score_treatments()")

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Epsilon-greedy policy over :meth:`score_treatments`.

        With probability ``1 - epsilon`` the best-scoring treatment is
        selected; with probability ``epsilon`` a treatment is chosen
        uniformly at random.
        """
        scores = self.score_treatments(processed_covariates)
        if not scores:
            raise ValueError("score_treatments() returned an empty dict")

        best = max(scores, key=scores.__getitem__)
        n = len(scores)
        epsilon: float = self.epsilon  # type: ignore[attr-defined]
        probs = {t: epsilon / n for t in scores}
        probs[best] += 1.0 - epsilon
        return probs


class BootstrapTSMixin:
    """Bootstrap Thompson Sampling via Gamma(1, 1) online reweighting.

    Implements the online bootstrap procedure from Eckles & Kaptein (2014,
    arXiv:1410.4009) as a composable mixin.  The mixin maintains *B*
    bootstrap replicas of the model state.  On each observation every
    replica receives the same data point reweighted by an independent
    Gamma(1, 1) draw (equivalent to Exponential(1)).  For arm selection a
    single replica is drawn uniformly at random and its point estimates
    determine treatment probabilities.

    Using a single shared replica for all arms (rather than independent
    per-arm draws) keeps comparisons coherent for models where treatment
    effects are estimated jointly — S-learners, X-learners, and similar
    shared-parameter models.  T-learners and classic per-arm bandits also
    work correctly under this scheme.

    Subclasses must
    ~~~~~~~~~~~~~~~~

    - Set ``self.n_replicas`` (``int``, the number of bootstrap copies *B*)
      in ``__init__``.
    - Set ``self._rng`` (``numpy.random.Generator``) in ``__init__``.
    - Implement :meth:`score_replica` returning point estimates per treatment
      for a given replica index.
    - Implement :meth:`update_replica` to update one replica's state with a
      weighted observation.
    - Implement :meth:`init_replicas` to (re-)initialise all replica state
      (called at the start of :meth:`train`).

    The mixin provides
    ~~~~~~~~~~~~~~~~~~~

    - :meth:`compute_treatment_probs` — counts wins across all *B* replicas.
    - :meth:`partial_fit` — draws Gamma(1, 1) weights and distributes the
      observation to every replica.
    - :meth:`train` — resets replicas via :meth:`init_replicas`, then
      replays the batch through :meth:`partial_fit`.
    """

    # -- Subclass contract ------------------------------------------------

    def score_replica(
        self, processed_covariates: dict[str, Any], replica_idx: int
    ) -> dict[str, float]:
        """Return point estimates for each treatment under replica *replica_idx*.

        Higher values indicate better treatments.  Subclasses **must**
        override this method.
        """
        raise NotImplementedError("Subclass must implement score_replica()")

    def update_replica(
        self,
        replica_idx: int,
        covariates: dict[str, Any],
        treatment: str,
        response: Any,
        weight: float,
    ) -> None:
        """Update *replica_idx* with a single Gamma-reweighted observation.

        Subclasses **must** override this method.
        """
        raise NotImplementedError("Subclass must implement update_replica()")

    def init_replicas(self) -> None:
        """(Re-)initialise all replica state.

        Called at the start of :meth:`train` to reset replicas before
        replaying the batch.  Subclasses **must** override this method.
        """
        raise NotImplementedError("Subclass must implement init_replicas()")

    # -- Mixin-provided methods -------------------------------------------

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Count the fraction of replicas for which each arm is best.

        For each of the *B* replicas, the arm with the highest
        :meth:`score_replica` value is declared the winner.  The returned
        probabilities are the fraction of replicas won by each arm,
        ensuring all arms appear in the output (possibly with probability
        zero).
        """
        n_replicas: int = self.n_replicas  # type: ignore[attr-defined]
        rng: np.random.Generator = self._rng  # type: ignore[attr-defined]

        # Draw a single random permutation of replicas so that ties are
        # broken by replica ordering (arbitrary but deterministic per call).
        replica_order = rng.permutation(n_replicas)

        # Collect scores from every replica.
        all_arms: list[str] | None = None
        counts: dict[str, int] = {}
        for b in replica_order:
            scores = self.score_replica(processed_covariates, int(b))
            if all_arms is None:
                all_arms = list(scores.keys())
                counts = {arm: 0 for arm in all_arms}
            best = max(scores, key=scores.__getitem__)
            counts[best] += 1

        if all_arms is None:
            raise ValueError("score_replica() returned an empty dict")

        return {arm: counts[arm] / n_replicas for arm in all_arms}

    def partial_fit(
        self,
        covariates: dict[str, Any],
        treatment: str,
        response: Any = None,
    ) -> None:
        """Update every replica with a Gamma(1, 1)-reweighted observation.

        Each replica draws an independent weight from Gamma(1, 1) =
        Exponential(1) and receives the observation scaled by that weight.
        """
        n_replicas: int = self.n_replicas  # type: ignore[attr-defined]
        rng: np.random.Generator = self._rng  # type: ignore[attr-defined]

        weights = rng.standard_exponential(size=n_replicas)
        for b in range(n_replicas):
            self.update_replica(b, covariates, treatment, response, float(weights[b]))

        self.metadata.n_training_samples += 1  # type: ignore[attr-defined]
        self._is_trained = True

    def train(
        self,
        covariates: dict[str, list[Any]],
        treatments: list[str],
        responses: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Batch training via sequential online bootstrap updates.

        Calls :meth:`init_replicas` to reset state, then replays each
        observation through :meth:`partial_fit` with Gamma reweighting.
        """
        if responses is None:
            raise ValueError("BootstrapTSMixin requires response data for training")
        if len(treatments) != len(responses):
            msg = f"treatments ({len(treatments)}) and responses ({len(responses)}) length mismatch"
            raise ValueError(msg)

        self.init_replicas()

        # Build per-observation covariate dicts from the batch format.
        n = len(treatments)
        cov_keys = list(covariates.keys())
        for i in range(n):
            obs_covariates = {k: covariates[k][i] for k in cov_keys}
            self.partial_fit(obs_covariates, treatments[i], responses[i])

        self.metadata.n_training_samples = n  # type: ignore[attr-defined]
        self._is_trained = True


class JoblibMixin:
    """Provide joblib-based ``to_dict`` / ``from_dict`` for binary state.

    Subclasses must:

    - Set the class variable ``_joblib_state_attributes`` to a tuple of
      attribute names whose values need joblib serialization (e.g. an
      sklearn estimator).
    - Implement :meth:`get_config` returning a JSON-serializable dict of
      constructor keyword arguments sufficient to recreate a *skeleton*
      instance (before state is restored).

    Optionally override :meth:`get_state` / :meth:`set_state` for full
    control over what gets serialized and how it is restored.

    .. warning::

        joblib uses pickle internally.  Only deserialize model artifacts
        from sources you fully trust.
    """

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ()

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable constructor kwargs.

        The dict returned here is passed as ``cls(**config)`` during
        ``from_dict`` to recreate the skeleton instance before joblib
        state is restored.
        """
        raise NotImplementedError("Subclass must implement get_config()")

    def get_state(self) -> dict[str, Any]:
        """Collect attributes for joblib serialization.

        The default implementation reads every attribute listed in
        ``_joblib_state_attributes``.  Override for custom logic.
        """
        return {attr: getattr(self, attr) for attr in self._joblib_state_attributes}

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore attributes from joblib deserialization.

        The default implementation sets each key/value pair as an
        attribute.  Override for custom logic.
        """
        for attr, value in state.items():
            setattr(self, attr, value)

    def to_dict(self) -> dict[str, Any]:
        """Serialize using joblib + base64.

        Returns an envelope-compatible dict with ``format: "joblib"``
        and the base64-encoded payload.
        """
        import joblib

        buf = io.BytesIO()
        joblib.dump(self.get_state(), buf)
        payload_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "version": "1.0",
            "class": type(self).__name__,
            "format": "joblib",
            "config": self.get_config(),
            "state": {
                "is_trained": self._is_trained,  # type: ignore[attr-defined]
                "n_training_samples": self.metadata.n_training_samples,  # type: ignore[attr-defined]
            },
            "payload": payload_b64,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Any:
        """Restore from a joblib-serialized dict.

        .. warning::

            joblib uses pickle internally.  Loading untrusted payloads
            can execute arbitrary code.  Only deserialize model artifacts
            from sources you fully trust.
        """
        import joblib

        warnings.warn(
            f"{cls.__name__}.from_dict uses joblib (pickle) deserialization. "
            "Only load model artifacts from trusted sources.",
            stacklevel=2,
        )
        logger.warning(
            "Deserializing %s via joblib — ensure the artifact source is trusted",
            cls.__name__,
        )

        config = data["config"]
        instance = cls(**config)

        payload_b64 = data["payload"]
        raw = base64.b64decode(payload_b64)
        state = joblib.load(io.BytesIO(raw))
        instance.set_state(state)

        meta_state = data.get("state", {})
        instance._is_trained = meta_state.get("is_trained", True)  # type: ignore[attr-defined]
        instance.metadata.n_training_samples = meta_state.get(  # type: ignore[attr-defined]
            "n_training_samples", 0
        )
        return instance
