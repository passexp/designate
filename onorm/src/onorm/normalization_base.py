"""Base classes for online normalizers and stateless transforms."""

from __future__ import annotations

import base64
import json
from abc import ABCMeta, abstractmethod
from typing import Any, ClassVar

import numpy as np

FORMAT_VERSION = "2"

_REGISTRY: dict[str, type[Normalizer]] = {}


class Normalizer(metaclass=ABCMeta):
    """
    Abstract base class for online (streaming) normalizers.

    A normalizer learns from one observation at a time with bounded memory
    (``partial_fit``) and maps an input vector of length ``n_dim`` to an
    output vector of length ``n_out`` (``transform``).

    Subclasses implement ``partial_fit``, ``transform`` and ``reset`` and
    declare, for serialization, the constructor arguments in
    ``_config_fields`` and the learned attributes in ``_state_fields``.
    Numpy arrays in the state are stored as base64.  Subclasses with
    non-array state override ``_get_state`` / ``_set_state``.  Every
    concrete subclass is registered by class name, so
    :func:`normalizer_from_dict` can restore any of them.

    Inputs must be finite 1-D arrays of length ``n_dim``; anything else
    raises ``ValueError`` (or ``TypeError`` for non-arrays), so a single bad
    observation cannot silently corrupt learned statistics.

    Examples
    --------
    ```{python}
    from onorm import MinMaxScaler
    import numpy as np
    scaler = MinMaxScaler(n_dim=3)
    for x in np.random.normal(size=(100, 3)):
        scaler.partial_fit(x)
    x_normalized = scaler.transform(np.array([1.0, 2.0, 3.0]))
    ```
    """

    n_dim: int
    _config_fields: ClassVar[tuple[str, ...]] = ("n_dim",)
    _state_fields: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _REGISTRY[cls.__name__] = cls

    # ── Contract ─────────────────────────────────────────────────────

    @abstractmethod
    def partial_fit(self, x: np.ndarray) -> None:
        """Incrementally update learned statistics with one observation."""

    @abstractmethod
    def transform(self, x: np.ndarray) -> np.ndarray:
        """Return the transformed observation (a new array; ``x`` is not modified)."""

    @abstractmethod
    def reset(self) -> None:
        """Clear learned statistics, as if no observations had been seen."""

    @property
    def n_out(self) -> int:
        """Length of the transformed vector (``n_dim`` for elementwise transforms)."""
        return self.n_dim

    def output_names(self, input_names: list[str], prefix: str = "") -> list[str]:
        """Names of the output features, given names for the inputs.

        Elementwise transforms keep the input names.  Transforms that change
        the width override this; those that mix inputs name their outputs
        ``{prefix}[i]`` (a :class:`~onorm.Graph` passes the node name).
        """
        return list(input_names)

    def partial_fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Update with ``x``, then transform it using the updated statistics."""
        self.partial_fit(x)
        return self.transform(x)

    def _validate_input(self, x: np.ndarray) -> None:
        """Raise unless ``x`` is a finite 1-D array of length ``n_dim``."""
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected numpy ndarray, got {type(x).__name__}")
        if x.ndim != 1 or x.shape[0] != self.n_dim:
            raise ValueError(f"Expected 1-D array of length {self.n_dim}, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{type(self).__name__} received non-finite input {x}")

    # ── Serialization ────────────────────────────────────────────────

    def _get_config(self) -> dict[str, Any]:
        return {f: _jsonable(getattr(self, f)) for f in self._config_fields}

    def _get_state(self) -> dict[str, Any]:
        return {f: _encode(getattr(self, f)) for f in self._state_fields}

    def _set_state(self, state: dict[str, Any]) -> None:
        for f, value in state.items():
            setattr(self, f, _decode(value))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration and learned state to a JSON-compatible dict."""
        return {
            "version": FORMAT_VERSION,
            "class": type(self).__name__,
            "config": self._get_config(),
            "state": self._get_state(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Normalizer:
        """Rebuild a normalizer serialized by :meth:`to_dict`."""
        if data.get("class") != cls.__name__:
            raise ValueError(f"Cannot deserialize {data.get('class')} as {cls.__name__}")
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported normalizer format version {data.get('version')!r}")
        instance = cls(**data["config"])
        instance._set_state(data["state"])
        return instance

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, json_str: str) -> Normalizer:
        """Deserialize from a JSON string produced by :meth:`to_json`."""
        return cls.from_dict(json.loads(json_str))


class StatelessTransform(Normalizer):
    """A transform with nothing to learn (encoders, hashing).

    ``partial_fit`` only validates its input and ``reset`` does nothing.
    """

    def partial_fit(self, x: np.ndarray) -> None:
        self._validate_input(x)

    def reset(self) -> None:
        pass


def normalizer_from_dict(data: dict[str, Any]) -> Normalizer:
    """Deserialize any registered normalizer from :meth:`Normalizer.to_dict` output.

    Raises
    ------
    ValueError
        If the ``"class"`` value is not a registered normalizer.
    """
    cls = _REGISTRY.get(data.get("class", ""))
    if cls is None or getattr(cls, "__abstractmethods__", None):
        raise ValueError(f"Unknown normalizer class: {data.get('class')}")
    return cls.from_dict(data)


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value, dtype=np.float64)
        return {
            "ndarray": base64.b64encode(arr.tobytes()).decode("ascii"),
            "shape": list(arr.shape),
        }
    return _jsonable(value)


def _decode(value: Any) -> Any:
    if isinstance(value, dict) and "ndarray" in value:
        flat = np.frombuffer(base64.b64decode(value["ndarray"]), dtype=np.float64)
        return flat.reshape(value["shape"]).copy()
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return sorted(value)
    return value
