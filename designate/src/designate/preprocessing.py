"""Build onorm normalizers from experiment configuration."""

from __future__ import annotations

from typing import Any

import numpy as np
from onorm import MinMaxScaler, QuantileTransformer, StandardScaler, Winsorizer
from onorm.normalization_base import Normalizer

from designate.config.schema import CovariateConfig, ExperimentConfig

_NORMALIZER_MAP: dict[str, type[Normalizer]] = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "winsorize": Winsorizer,
    "quantile": QuantileTransformer,
}


def build_normalizers(config: ExperimentConfig) -> dict[str, Normalizer]:
    """Build per-covariate normalizers from experiment config.

    Returns a dict mapping covariate name to its onorm normalizer instance.
    Only numeric/integer covariates with a ``normalization`` block are included.
    Each normalizer is initialized with ``n_dim=1``.

    Args:
        config: Validated experiment configuration.

    Returns:
        Dict of ``{covariate_name: Normalizer}`` ready for
        ``partial_fit`` / ``transform``.
    """
    normalizers: dict[str, Normalizer] = {}
    for name, cov in config.covariates.items():
        if cov.normalization is not None and cov.type in ("numeric", "integer"):
            cls = _NORMALIZER_MAP[cov.normalization.method]
            normalizers[name] = cls(n_dim=1)
    return normalizers


def get_normalizable_names(config: ExperimentConfig) -> list[str]:
    """Return the covariate names that will be normalized, in order."""
    return [
        name
        for name, cov in config.covariates.items()
        if cov.normalization is not None and cov.type in ("numeric", "integer")
    ]


def preprocess_covariates(
    raw: dict[str, Any],
    config: ExperimentConfig,
) -> dict[str, float]:
    """Validate, encode, and normalize raw covariates.

    Steps:
    1. Validate required covariates are present.
    2. Convert booleans to 0/1 floats.
    3. One-hot or ordinal encode categoricals.
    4. Pass numeric values through (normalization is handled by the
       pipeline separately so that ``partial_fit`` can be called
       incrementally by the service layer).

    Args:
        raw: Raw covariate values from a participant.
        config: Validated experiment configuration.

    Returns:
        Flat dict of processed covariate features as floats.

    Raises:
        ValueError: If a required covariate is missing or invalid.
    """
    processed: dict[str, float] = {}

    for name, cov_cfg in config.covariates.items():
        value = raw.get(name)

        # Check required
        if value is None:
            if cov_cfg.required:
                msg = f"Missing required covariate: {name}"
                raise ValueError(msg)
            continue

        processed.update(_encode_covariate(name, value, cov_cfg))

    return processed


def _encode_covariate(
    name: str,
    value: Any,
    cov_cfg: CovariateConfig,
) -> dict[str, float]:
    """Encode a single covariate value into one or more float features."""
    if cov_cfg.type == "boolean":
        return {name: float(bool(value))}

    if cov_cfg.type == "categorical":
        return _encode_categorical(name, value, cov_cfg)

    # numeric / integer
    try:
        return {name: float(value)}
    except (ValueError, TypeError) as exc:
        msg = f"Cannot convert covariate {name!r} value {value!r} to float"
        raise ValueError(msg) from exc


def _encode_categorical(
    name: str,
    value: Any,
    cov_cfg: CovariateConfig,
) -> dict[str, float]:
    """One-hot or ordinal encode a categorical covariate."""
    value_str = str(value)

    # Validate against allowed values if specified
    if cov_cfg.validation is not None:
        from designate.config.schema import CategoricalValidation

        if isinstance(cov_cfg.validation, CategoricalValidation):
            if value_str not in cov_cfg.validation.allowed_values:
                msg = (
                    f"Invalid value {value_str!r} for categorical covariate {name!r}. "
                    f"Allowed: {cov_cfg.validation.allowed_values}"
                )
                raise ValueError(msg)

    encoding = cov_cfg.encoding or "onehot"

    if encoding == "onehot":
        if cov_cfg.validation is None:
            msg = (
                f"One-hot encoding for {name!r} requires validation.allowed_values "
                f"to determine feature columns"
            )
            raise ValueError(msg)
        from designate.config.schema import CategoricalValidation

        if not isinstance(cov_cfg.validation, CategoricalValidation):
            msg = f"Expected CategoricalValidation for categorical covariate {name!r}"
            raise ValueError(msg)

        return {
            f"{name}_{cat}": float(value_str == cat)
            for cat in cov_cfg.validation.allowed_values
        }

    # ordinal
    if cov_cfg.validation is None or not hasattr(cov_cfg.validation, "allowed_values"):
        msg = f"Ordinal encoding for {name!r} requires validation.allowed_values"
        raise ValueError(msg)
    from designate.config.schema import CategoricalValidation

    if not isinstance(cov_cfg.validation, CategoricalValidation):
        msg = f"Expected CategoricalValidation for categorical covariate {name!r}"
        raise ValueError(msg)
    return {name: float(cov_cfg.validation.allowed_values.index(value_str))}
