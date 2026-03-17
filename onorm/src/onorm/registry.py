"""Normalizer class registry and deserialization factory."""

from __future__ import annotations

from typing import Any

from .normalization_base import Normalizer


def _build_class_map() -> dict[str, type[Normalizer]]:
    """Build the class name -> class mapping, with lazy imports."""
    from .hashing import FeatureHasher
    from .minmax import MinMaxScaler
    from .mvnorm import MultivariateNormalizer
    from .onehot import OneHotEncoder
    from .ordinal import OrdinalEncoder
    from .pipeline import Pipeline
    from .quantile import QuantileTransformer
    from .standard import StandardScaler
    from .winsorize import Winsorizer

    return {
        "StandardScaler": StandardScaler,
        "MinMaxScaler": MinMaxScaler,
        "MultivariateNormalizer": MultivariateNormalizer,
        "Winsorizer": Winsorizer,
        "QuantileTransformer": QuantileTransformer,
        "FeatureHasher": FeatureHasher,
        "OneHotEncoder": OneHotEncoder,
        "OrdinalEncoder": OrdinalEncoder,
        "Pipeline": Pipeline,
    }


def normalizer_from_dict(data: dict[str, Any]) -> Normalizer:
    """Deserialize any normalizer (including Pipeline) from a dictionary.

    Single authoritative factory for restoring normalizers from their
    serialized ``to_dict()`` representation.

    Parameters
    ----------
    data : dict
        Dictionary with at least a ``"class"`` key identifying the
        normalizer type, plus ``"config"`` and ``"state"`` keys as
        produced by ``Normalizer.to_dict()``.

    Returns
    -------
    Normalizer
        The deserialized normalizer instance.

    Raises
    ------
    ValueError
        If the ``"class"`` value is not a recognised normalizer type.

    Examples
    --------
    ```{python}
    from onorm import StandardScaler, normalizer_from_dict
    import numpy as np

    scaler = StandardScaler(n_dim=3)
    for x in np.random.randn(50, 3):
        scaler.partial_fit(x)

    data = scaler.to_dict()
    restored = normalizer_from_dict(data)
    ```
    """
    class_map = _build_class_map()
    cls_name = data.get("class", "")
    cls = class_map.get(cls_name)
    if cls is None:
        msg = f"Unknown normalizer class: {cls_name}"
        raise ValueError(msg)
    return cls.from_dict(data)
