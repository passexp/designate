"""Composable mixins for model serialization and exploration policy.

Mixins provide reusable building blocks so that custom models only need to
define their core ML logic.  Combine them via multiple inheritance::

    class RF_epsgreedy(JoblibMixin, EpsGreedyMixin, BaseModel): ...

**JoblibMixin** — joblib-based ``to_dict``/``from_dict`` for models that wrap
non-JSON-serializable objects (sklearn estimators, etc.).

**EpsGreedyMixin** — turns deterministic treatment scores into an
epsilon-greedy randomised policy.

Requires the ``joblib`` optional dependency for ``JoblibMixin``::

    pip install designate-core[joblib]
"""

from __future__ import annotations

import base64
import io
import logging
import warnings
from typing import Any, ClassVar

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
