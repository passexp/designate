"""Joblib-based wrapper for third-party model serialization.

Wraps an arbitrary object (e.g. an sklearn estimator) so it can be stored
in the designate envelope format using joblib for binary serialization.
The joblib bytes are base64-encoded into the envelope payload string.

Requires the ``joblib`` optional dependency::

    pip install designate-core[joblib]
"""

from __future__ import annotations

import base64
import io
import logging
import warnings
from typing import Any

from designate.models.base import BaseModel

logger = logging.getLogger(__name__)


class JoblibModel(BaseModel):
    """Wrapper that serializes an arbitrary model via joblib.

    This is an adapter for third-party models (sklearn, XGBoost, etc.)
    that cannot implement ``to_dict``/``from_dict`` natively.  The wrapped
    object is serialized with ``joblib.dump`` and base64-encoded for
    storage in the JSON envelope.

    Parameters
    ----------
    model : object
        The model object to wrap.  Must be joblib-serializable.
    treatment_labels : list[str]
        Treatment labels this model predicts over.
    predict_method : str
        Name of the method on *model* that returns treatment probabilities
        given a feature dict.  Defaults to ``"predict_proba"``.
    """

    def __init__(
        self,
        model: Any,
        treatment_labels: list[str],
        predict_method: str = "predict_proba",
    ) -> None:
        super().__init__()
        self._model = model
        self._treatment_labels = list(treatment_labels)
        self._predict_method = predict_method
        self._is_trained = True  # Assumes the wrapped model is already fitted

    @property
    def treatment_labels(self) -> list[str]:
        return list(self._treatment_labels)

    def train(
        self,
        covariates: dict[str, list[Any]],
        treatments: list[str],
        responses: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError(
            "JoblibModel wraps a pre-trained model. Train the underlying model directly."
        )

    def compute_treatment_probs(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Delegate to the wrapped model's predict method.

        The predict method is expected to return a dict mapping treatment
        labels to probabilities, or a sequence of probabilities in the
        same order as ``treatment_labels``.
        """
        method = getattr(self._model, self._predict_method)
        result = method(processed_covariates)

        if isinstance(result, dict):
            return result

        # Assume sequence of probabilities in treatment_labels order
        return dict(zip(self._treatment_labels, result, strict=True))

    def to_dict(self) -> dict[str, Any]:
        """Serialize using joblib + base64.

        Returns an envelope-compatible dict with ``format: "joblib"``
        and the base64-encoded payload.
        """
        import joblib

        buf = io.BytesIO()
        joblib.dump(self._model, buf)
        payload_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "version": "1.0",
            "class": "JoblibModel",
            "format": "joblib",
            "config": {
                "treatment_labels": self._treatment_labels,
                "predict_method": self._predict_method,
            },
            "payload": payload_b64,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JoblibModel:
        """Restore from a joblib-serialized dict.

        .. warning::

            joblib uses pickle internally.  Loading untrusted payloads
            can execute arbitrary code.  Only deserialize model artifacts
            from sources you fully trust.
        """
        import joblib

        warnings.warn(
            "JoblibModel.from_dict uses joblib (pickle) deserialization. "
            "Only load model artifacts from trusted sources.",
            stacklevel=2,
        )
        logger.warning(
            "Deserializing JoblibModel via joblib — ensure the artifact source is trusted"
        )

        config = data["config"]
        payload_b64 = data["payload"]

        raw = base64.b64decode(payload_b64)
        buf = io.BytesIO(raw)
        model = joblib.load(buf)

        return cls(
            model=model,
            treatment_labels=config["treatment_labels"],
            predict_method=config.get("predict_method", "predict_proba"),
        )

    @property
    def wrapped_model(self) -> Any:
        """Access the underlying model object."""
        return self._model
