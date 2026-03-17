"""Build onorm normalizers from experiment configuration."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from onorm.normalization_base import Normalizer

from designate.config.schema import (
    CovariateConfig,
    CovariateType,
    Encoding,
    ExperimentConfig,
    HashingConfig,
    MinMaxStep,
    Normalization,
    QuantileStep,
    StandardStep,
    WinsorizeStep,
)
from onorm import (
    FeatureHasher,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    QuantileTransformer,
    StandardScaler,
    Winsorizer,
)

__all__ = [
    "build_encoders",
    "build_normalizers",
    "build_pipeline",
    "covariates_batch_to_array",
    "covariates_to_array",
    "get_feature_order",
    "get_normalizable_names",
    "normalize_covariates",
    "preprocess_covariates",
]

_NORMALIZER_MAP: dict[Normalization, type[Normalizer]] = {
    Normalization.STANDARD: StandardScaler,
    Normalization.MINMAX: MinMaxScaler,
    Normalization.WINSORIZE: Winsorizer,
    Normalization.QUANTILE: QuantileTransformer,
}

# Single-step type: either a plain method string or a typed step model.
_SingleStep = Normalization | StandardStep | MinMaxStep | WinsorizeStep | QuantileStep


def _build_single_normalizer(step: _SingleStep, n_dim: int) -> Normalizer:
    """Instantiate a single normalizer from a step spec (string or step model)."""
    if isinstance(step, str):
        return _NORMALIZER_MAP[step](n_dim=n_dim)

    # Typed step model — extract params beyond ``name``
    kwargs: dict[str, Any] = {"n_dim": n_dim}
    if isinstance(step, StandardStep):
        kwargs.update(with_mean=step.with_mean, with_std=step.with_std, ddof=step.ddof)
    elif isinstance(step, WinsorizeStep):
        kwargs.update(clip_q=step.clip_q, max_centroids=step.max_centroids)
    elif isinstance(step, QuantileStep):
        kwargs.update(
            max_centroids=step.max_centroids,
            target_distribution=step.target_distribution,
        )
    # MinMaxStep has no extra params

    return _NORMALIZER_MAP[Normalization(step.name)](**kwargs)


def _resolve_method(
    method: _SingleStep | list[_SingleStep],
    n_dim: int,
) -> Normalizer:
    """Build a normalizer (or pipeline) from a NormalizationConfig.method value."""
    if isinstance(method, list):
        return Pipeline([_build_single_normalizer(s, n_dim) for s in method])
    return _build_single_normalizer(method, n_dim)


def build_normalizers(config: ExperimentConfig) -> dict[str, Normalizer]:
    """Build per-covariate normalizers from experiment config.

    Returns a dict mapping covariate name to its onorm normalizer instance.
    Only numeric/integer covariates with a ``normalization`` block are included.
    Each normalizer is initialized with ``n_dim=1``.

    When a covariate's method is a list of steps, the result is a
    :class:`Pipeline` wrapping those normalizers in order.

    Args:
        config: Validated experiment configuration.

    Returns:
        Dict of ``{covariate_name: Normalizer}`` ready for
        ``partial_fit`` / ``transform``.
    """
    _numeric = (CovariateType.NUMERIC, CovariateType.INTEGER)
    normalizers: dict[str, Normalizer] = {}
    for name, cov in config.covariates.items():
        if cov.normalization is not None and cov.type in _numeric:
            normalizers[name] = _resolve_method(cov.normalization.method, n_dim=1)
    return normalizers


def build_encoders(
    config: ExperimentConfig,
) -> dict[str, OneHotEncoder | OrdinalEncoder | FeatureHasher]:
    """Build per-covariate encoders from experiment config.

    Returns a dict mapping covariate name to its onorm encoder instance.
    Only categorical covariates are included. Encoders are stateless — this
    function exists to avoid re-allocating them on every assignment call.
    """
    from designate.config.schema import CategoricalValidation

    encoders: dict[str, OneHotEncoder | OrdinalEncoder | FeatureHasher] = {}
    for name, cov in config.covariates.items():
        if cov.type != CovariateType.CATEGORICAL:
            continue
        encoding = cov.encoding or Encoding.ONEHOT
        if encoding == Encoding.ONEHOT:
            if cov.validation and isinstance(cov.validation, CategoricalValidation):
                encoders[name] = OneHotEncoder(n_categories=len(cov.validation.allowed_values))
        elif encoding == Encoding.ORDINAL:
            if cov.validation and isinstance(cov.validation, CategoricalValidation):
                encoders[name] = OrdinalEncoder(n_categories=len(cov.validation.allowed_values))
        elif encoding == Encoding.HASHING:
            hashing_cfg = cov.hashing or HashingConfig()
            encoders[name] = FeatureHasher(
                n_dim=1, n_features_out=hashing_cfg.n_features_out, categorical=[0]
            )
    return encoders


def build_pipeline(config: ExperimentConfig) -> Pipeline | None:
    """Build a single multi-dimensional normalizer pipeline from config.

    Unlike :func:`build_normalizers` (which creates per-covariate normalizers),
    this constructs a single :class:`Pipeline` operating on a vector of all
    normalizable covariates at once.  The dimension ``n_dim`` is computed from
    the config — specifically, the number of numeric/integer covariates that
    have a normalization block.

    All normalizable covariates must share the same plain-string normalization
    method.  If different methods are needed per covariate, or if any covariate
    uses a parameterized step or pipeline chain, use :func:`build_normalizers`
    instead.

    Args:
        config: Validated experiment configuration.

    Returns:
        A ``Pipeline`` wrapping a single normalizer with the correct ``n_dim``,
        or ``None`` if no covariates require normalization.

    Raises:
        ValueError: If covariates specify different normalization methods,
            or if any covariate uses a pipeline chain or parameterized step.
    """
    names = get_normalizable_names(config)
    if not names:
        return None

    n_dim = len(names)

    # Collect distinct methods — only plain strings are eligible
    methods: set[str] = set()
    for name in names:
        cov = config.covariates[name]
        assert cov.normalization is not None  # guaranteed by get_normalizable_names
        method = cov.normalization.method
        if not isinstance(method, str):
            msg = (
                "build_pipeline requires plain string methods for all covariates. "
                f"Covariate {name!r} uses a parameterized step or pipeline chain. "
                "Use build_normalizers() for per-covariate normalizers."
            )
            raise ValueError(msg)
        methods.add(method)

    if len(methods) > 1:
        msg = (
            f"build_pipeline requires all covariates to share one normalization method, "
            f"but found {methods}. Use build_normalizers() for per-covariate normalizers."
        )
        raise ValueError(msg)

    method = methods.pop()
    cls = _NORMALIZER_MAP[Normalization(method)]
    return Pipeline([cls(n_dim=n_dim)])


def normalize_covariates(
    processed: dict[str, float],
    pipeline: Pipeline | None,
    normalizers: dict[str, Normalizer] | None,
    normalizable_names: list[str],
) -> None:
    """Incrementally normalize processed covariates in place.

    Applies ``partial_fit_transform`` using either a single multi-dimensional
    ``Pipeline`` or per-covariate ``Normalizer`` instances.  This is the
    shared normalization step used by both :class:`AssignmentService` and the
    analysis replay engine.

    Args:
        processed: Mutable dict of preprocessed covariate values (modified
            in place).
        pipeline: A multi-dimensional normalizer pipeline, or ``None``.
        normalizers: Per-covariate normalizer instances, or ``None``.
        normalizable_names: Ordered covariate names eligible for
            normalization.
    """
    if pipeline is not None and normalizable_names:
        x = np.array([processed[name] for name in normalizable_names])
        x_norm = pipeline.partial_fit_transform(x)
        for i, name in enumerate(normalizable_names):
            processed[name] = float(x_norm[i])
    elif normalizers is not None:
        for name, norm in normalizers.items():
            if name in processed:
                x = np.array([processed[name]])
                x_norm = norm.partial_fit_transform(x)
                processed[name] = float(x_norm[0])


def get_normalizable_names(config: ExperimentConfig) -> list[str]:
    """Return the covariate names that will be normalized, in order."""
    _numeric = (CovariateType.NUMERIC, CovariateType.INTEGER)
    return [
        name
        for name, cov in config.covariates.items()
        if cov.normalization is not None and cov.type in _numeric
    ]


def preprocess_covariates(
    raw: dict[str, Any],
    config: ExperimentConfig,
    *,
    encoders: dict[str, OneHotEncoder | OrdinalEncoder | FeatureHasher] | None = None,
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
        encoders: Optional pre-built encoders from :func:`build_encoders`.
            When provided, avoids re-instantiating encoders on every call.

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

        encoder = encoders.get(name) if encoders else None
        processed.update(_encode_covariate(name, value, cov_cfg, encoder=encoder))

    return processed


def _encode_covariate(
    name: str,
    value: Any,
    cov_cfg: CovariateConfig,
    *,
    encoder: OneHotEncoder | OrdinalEncoder | FeatureHasher | None = None,
) -> dict[str, float]:
    """Encode a single covariate value into one or more float features."""
    if cov_cfg.type == CovariateType.BOOLEAN:
        return {name: float(bool(value))}

    if cov_cfg.type == CovariateType.CATEGORICAL:
        return _encode_categorical(name, value, cov_cfg, encoder=encoder)

    # numeric / integer
    try:
        fval = float(value)
    except (ValueError, TypeError) as exc:
        msg = f"Cannot convert covariate {name!r} value {value!r} to float"
        raise ValueError(msg) from exc

    if cov_cfg.validation is not None:
        from designate.config.schema import NumericValidation

        if isinstance(cov_cfg.validation, NumericValidation):
            if cov_cfg.validation.min is not None and fval < cov_cfg.validation.min:
                msg = f"Covariate {name!r} value {fval} is below minimum {cov_cfg.validation.min}"
                raise ValueError(msg)
            if cov_cfg.validation.max is not None and fval > cov_cfg.validation.max:
                msg = f"Covariate {name!r} value {fval} is above maximum {cov_cfg.validation.max}"
                raise ValueError(msg)

    return {name: fval}


def _require_allowed_values(name: str, cov_cfg: CovariateConfig, encoding: str) -> list[str]:
    """Return allowed_values or raise if missing for onehot/ordinal encoding."""
    from designate.config.schema import CategoricalValidation

    if cov_cfg.validation is None:
        msg = f"{encoding} encoding for {name!r} requires validation.allowed_values"
        raise ValueError(msg)
    if not isinstance(cov_cfg.validation, CategoricalValidation):
        msg = f"Expected CategoricalValidation for categorical covariate {name!r}"
        raise ValueError(msg)
    return cov_cfg.validation.allowed_values


def _encode_categorical(
    name: str,
    value: Any,
    cov_cfg: CovariateConfig,
    *,
    encoder: OneHotEncoder | OrdinalEncoder | FeatureHasher | None = None,
) -> dict[str, float]:
    """One-hot, ordinal, or hashing encode a categorical covariate."""
    from designate.config.schema import CategoricalValidation

    value_str = str(value)

    # Validate against allowed values if specified
    if (
        isinstance(cov_cfg.validation, CategoricalValidation)
        and value_str not in cov_cfg.validation.allowed_values
    ):
        msg = (
            f"Invalid value {value_str!r} for categorical covariate {name!r}. "
            f"Allowed: {cov_cfg.validation.allowed_values}"
        )
        raise ValueError(msg)

    encoding = cov_cfg.encoding or Encoding.ONEHOT

    if encoding == Encoding.HASHING:
        hasher = encoder if isinstance(encoder, FeatureHasher) else None
        return _encode_hashing(name, value_str, cov_cfg, hasher=hasher)

    allowed = _require_allowed_values(name, cov_cfg, encoding)
    idx = allowed.index(value_str)

    n_cat = len(allowed)

    if encoding == Encoding.ONEHOT:
        onehot = (
            encoder if isinstance(encoder, OneHotEncoder) else OneHotEncoder(n_categories=n_cat)
        )
        encoded = onehot.transform(np.array([float(idx)]))
        return {f"{name}_{cat}": encoded[i] for i, cat in enumerate(allowed)}

    # ordinal
    ordinal = encoder if isinstance(encoder, OrdinalEncoder) else OrdinalEncoder(n_categories=n_cat)
    encoded = ordinal.transform(np.array([float(idx)]))
    return {name: encoded[0]}


def _encode_hashing(
    name: str,
    value_str: str,
    cov_cfg: CovariateConfig,
    *,
    hasher: FeatureHasher | None = None,
) -> dict[str, float]:
    """Hash-encode a categorical covariate using FeatureHasher.

    Uses a deterministic hash of the string value to produce a fixed-size
    numeric vector.  No ``allowed_values`` are required.
    """
    hashing_cfg = cov_cfg.hashing or HashingConfig()
    n_out = hashing_cfg.n_features_out

    # SHA-256 gives O(1) cost regardless of string length and 64-bit precision,
    # matching FeatureHasher's internal _hash_pair (which also uses digest[:8]).
    cat_int = int.from_bytes(hashlib.sha256(value_str.encode("utf-8")).digest()[:8], "big")
    if hasher is None:
        hasher = FeatureHasher(n_dim=1, n_features_out=n_out, categorical=[0])
    hashed = hasher.transform(np.array([float(cat_int)]))
    return {f"{name}_hash_{i}": hashed[i] for i in range(n_out)}


# ── Feature ordering & dict→array conversion ─────────────────────────


def get_feature_order(config: ExperimentConfig) -> list[str]:
    """Return the canonical ordering of processed feature names.

    This is the single source of truth for converting a ``dict[str, float]``
    produced by :func:`preprocess_covariates` into a 1-D numpy array.  The
    ordering is determined by iterating config covariates and expanding
    one-hot categoricals into their individual columns.

    Args:
        config: Validated experiment configuration.

    Returns:
        Sorted list of processed feature names in canonical order.
    """
    names: list[str] = []
    for name, cov_cfg in config.covariates.items():
        if cov_cfg.type == CovariateType.CATEGORICAL:
            encoding = cov_cfg.encoding or Encoding.ONEHOT
            if encoding == Encoding.HASHING:
                hashing_cfg = cov_cfg.hashing or HashingConfig()
                names.extend(f"{name}_hash_{i}" for i in range(hashing_cfg.n_features_out))
                continue
            if encoding == Encoding.ONEHOT and cov_cfg.validation is not None:
                from designate.config.schema import CategoricalValidation

                if isinstance(cov_cfg.validation, CategoricalValidation):
                    names.extend(f"{name}_{cat}" for cat in cov_cfg.validation.allowed_values)
                    continue
            # ordinal or no allowed_values: single column
            names.append(name)
        else:
            # numeric, integer, boolean: single column
            names.append(name)
    return names


def covariates_to_array(
    processed: dict[str, float],
    feature_order: list[str],
) -> np.ndarray:
    """Convert a processed covariate dict to a 1-D numpy array.

    Args:
        processed: Output of :func:`preprocess_covariates`.
        feature_order: Canonical feature ordering from :func:`get_feature_order`.

    Returns:
        1-D float64 array of shape ``(D,)``.
    """
    return np.array([processed.get(name, 0.0) for name in feature_order], dtype=np.float64)


def covariates_batch_to_array(
    rows: list[dict[str, float]],
    feature_order: list[str],
) -> np.ndarray:
    """Convert a list of processed covariate dicts to a 2-D numpy array.

    Args:
        rows: List of per-participant processed covariate dicts.
        feature_order: Canonical feature ordering from :func:`get_feature_order`.

    Returns:
        2-D float64 array of shape ``(N, D)``.
    """
    if not rows:
        return np.zeros((0, len(feature_order)), dtype=np.float64)
    return np.array(
        [[row.get(name, 0.0) for name in feature_order] for row in rows],
        dtype=np.float64,
    )
