import json
from typing import Any

import numpy as np

from .normalization_base import Normalizer


class OneHotEncoder(Normalizer):
    """
    Stateless encoder that converts an integer category index to a one-hot vector.

    Takes a 1-D array of shape ``(1,)`` containing an integer category index in
    ``[0, n_categories)`` and returns a binary vector of shape ``(n_categories,)``
    with a ``1.0`` at the index position and ``0.0`` elsewhere.

    Since the set of categories is fixed at construction, this encoder is fully
    stateless — ``partial_fit`` is a no-op and no historical data is stored.

    Parameters
    ----------
    n_categories : int
        Number of possible categories. Determines the output dimension.

    Examples
    --------
    ```{python}
    from onorm import OneHotEncoder
    import numpy as np

    encoder = OneHotEncoder(n_categories=4)
    x = np.array([2.0])          # category index 2
    encoded = encoder.transform(x)
    # array([0., 0., 1., 0.])
    ```

    Notes
    -----
    - Input must be a 1-D array of shape ``(1,)`` with a non-negative integer value.
    - Output shape is ``(n_categories,)``, which differs from the input shape.
    - ``partial_fit`` and ``reset`` are no-ops since this encoder is stateless.
    - State is JSON-serializable via ``to_json()`` / ``from_json()``.
    """

    def __init__(self, n_categories: int) -> None:
        if n_categories < 1:
            msg = f"n_categories must be >= 1, got {n_categories}"
            raise ValueError(msg)
        self.n_dim = 1
        self.n_categories = n_categories

    def partial_fit(self, x: np.ndarray) -> None:
        """No-op: OneHotEncoder is stateless and requires no training.

        Parameters
        ----------
        x : np.ndarray
            Ignored. Accepted for API compatibility.
        """
        self._validate_input(x)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Encode an integer category index as a one-hot vector.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape ``(1,)`` containing the category index.

        Returns
        -------
        np.ndarray
            A 1-D array of shape ``(n_categories,)`` with ``1.0`` at the
            category index and ``0.0`` elsewhere.

        Raises
        ------
        ValueError
            If the index is out of range ``[0, n_categories)``.
        """
        self._validate_input(x)
        idx = int(round(x[0]))
        if idx < 0 or idx >= self.n_categories:
            msg = f"Category index {idx} out of range [0, {self.n_categories})"
            raise ValueError(msg)
        out = np.zeros(self.n_categories, dtype=np.float64)
        out[idx] = 1.0
        return out

    def partial_fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Fit (no-op) and transform in one step.

        Parameters
        ----------
        x : np.ndarray
            A 1-D array of shape ``(1,)`` containing the category index.

        Returns
        -------
        np.ndarray
            A 1-D array of shape ``(n_categories,)`` with the one-hot encoding.
        """
        self.partial_fit(x)
        return self.transform(x)

    def reset(self) -> None:
        """No-op: OneHotEncoder is stateless."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the encoder configuration to a dictionary.

        Returns
        -------
        dict
            Dictionary with JSON-serializable configuration. Since OneHotEncoder
            is stateless, only config is stored (no learned state).
        """
        return {
            "version": "1.0",
            "class": "OneHotEncoder",
            "config": {
                "n_categories": self.n_categories,
            },
            "state": {},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OneHotEncoder":
        """Deserialize an encoder from a dictionary.

        Parameters
        ----------
        data : dict
            Dictionary created by ``to_dict()``.

        Returns
        -------
        OneHotEncoder
            Deserialized encoder instance.
        """
        if data.get("class") != "OneHotEncoder":
            raise ValueError(f"Cannot deserialize {data.get('class')} as OneHotEncoder")
        config = data["config"]
        return cls(n_categories=config["n_categories"])

    def to_json(self) -> str:
        """Serialize the encoder to a JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "OneHotEncoder":
        """Deserialize an encoder from a JSON string."""
        return cls.from_dict(json.loads(json_str))
