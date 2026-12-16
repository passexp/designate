"""Turn raw features into the output features the assignment model sees.

The experiment config's ``transforms`` block describes a DAG of transforms
(see :class:`designate.config.schema.TransformConfig`).  :func:`build_graph`
compiles it to an :class:`onorm.Graph`; :class:`Preprocessor` validates raw
features and encodes them as input features, runs them through the graph,
and carries the graph's learned state.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from designate.config.schema import CategoricalFeature, OpenCategoricalFeature, Step
from onorm import (
    FeatureHasher,
    Graph,
    MinMaxScaler,
    MultivariateNormalizer,
    Node,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    QuantileTransformer,
    StandardScaler,
    Winsorizer,
)

if TYPE_CHECKING:
    from designate.config.schema import ExperimentConfig, TransformConfig

__all__ = ["Preprocessor", "build_graph", "features_to_array"]

# Steps that take ``n_dim`` plus their own keyword parameters.
_NUMERIC_STEPS: dict[Step, Callable[..., Normalizer]] = {
    Step.STANDARD: StandardScaler,
    Step.MINMAX: MinMaxScaler,
    Step.WINSORIZE: Winsorizer,
    Step.QUANTILE: QuantileTransformer,
    Step.WHITEN: MultivariateNormalizer,
}
_ENCODING_STEPS = {Step.ONEHOT, Step.ORDINAL, Step.HASH}
_DEFAULT_HASH_WIDTH = 32  # a `hash` step without n_features_out (and the default graph)
_CATEGORICAL = (CategoricalFeature, OpenCategoricalFeature)


def build_graph(config: ExperimentConfig) -> Graph:
    """Compile the config's feature graph (or the default one) to an :class:`onorm.Graph`.

    Without a ``transforms`` block, the default graph passes numeric,
    integer, boolean and vector raw features through unchanged, one-hot
    encodes ``categorical`` raw features and hashes ``open_categorical`` ones.

    Raises:
        ValueError: If the graph is invalid — unknown names, cycles, width
            mismatches, bad step parameters, or a categorical raw feature used
            anywhere but as the input of an encoding step.
    """
    raw_features = config.raw_features
    features = dict(config.transforms) if config.transforms else _default_transforms(config)
    raw_output = config.output if config.transforms else _default_output(config, features)
    output = [raw_output] if isinstance(raw_output, str) else list(raw_output or [])

    shadowed = sorted(set(features) & set(raw_features))
    if shadowed:
        msg = f"Names used for both raw features and transforms: {shadowed}; rename the transforms"
        raise ValueError(msg)
    for name in output:
        if isinstance(raw_features.get(name), _CATEGORICAL):
            msg = (
                f"Categorical raw feature {name!r} must be encoded (onehot, ordinal or hash) first"
            )
            raise ValueError(msg)

    widths = {name: raw.width for name, raw in raw_features.items()}
    input_names = {
        name: [name] if raw.width == 1 else [f"{name}[{i}]" for i in range(raw.width)]
        for name, raw in raw_features.items()
    }
    # Build parents before children so each transform knows its input width.
    built: dict[str, Node] = {}

    def build(name: str, path: tuple[str, ...]) -> None:
        if name in built or name not in features:
            return
        if name in path:
            cycle = " -> ".join((*path[path.index(name) :], name))
            msg = f"Graph has a cycle: {cycle}"
            raise ValueError(msg)
        for parent in features[name].inputs:
            build(parent, (*path, name))
        feature = features[name]
        built[name] = Node(feature.inputs, _build_transform(name, feature, config, built))

    for name in features:
        build(name, ())
    nodes = {name: built[name] for name in features}
    return Graph(widths, nodes, output, input_names)


def _default_output(
    config: ExperimentConfig, transforms: Mapping[str, TransformConfig]
) -> list[str]:
    """Default output order: each raw feature, or the transform that encodes it."""
    encoded = {t.inputs[0]: name for name, t in transforms.items()}
    return [encoded.get(name, name) for name in config.raw_features]


def _default_transforms(config: ExperimentConfig) -> dict[str, TransformConfig]:
    from designate.config.schema import TransformConfig

    transforms: dict[str, TransformConfig] = {}
    for name, raw in config.raw_features.items():
        if isinstance(raw, OpenCategoricalFeature):
            transforms[f"{name}_hash"] = TransformConfig(inputs=[name], steps=[Step.HASH])
        elif isinstance(raw, CategoricalFeature):
            transforms[f"{name}_onehot"] = TransformConfig(inputs=[name], steps=[Step.ONEHOT])
    return transforms


def _width(name: str, config: ExperimentConfig, nodes: Mapping[str, Node]) -> int:
    """Width of a raw feature or an already-built transform (unknown names report as 0)."""
    if name in config.raw_features:
        return config.raw_features[name].width
    node = nodes.get(name)
    if node is None:
        return 0
    if node.transform is not None:
        return node.transform.n_out
    return sum(_width(p, config, nodes) for p in node.inputs)


def _build_transform(
    node_name: str,
    feature: TransformConfig,
    config: ExperimentConfig,
    nodes: Mapping[str, Node],
) -> Normalizer | None:
    steps = feature.parsed_steps()
    # Column positions (in the node's concatenated input) fed by categorical raw features.
    categorical: list[int] = []
    offset = 0
    for name in feature.inputs:
        width = _width(name, config, nodes)
        if isinstance(config.raw_features.get(name), _CATEGORICAL):
            categorical.extend(range(offset, offset + width))
        offset += width
    first = steps[0][0] if steps else None
    if categorical and first not in _ENCODING_STEPS:
        msg = (
            f"Transform {node_name!r}: categorical inputs must be encoded by a first step "
            "of onehot, ordinal or hash"
        )
        raise ValueError(msg)

    width = sum(_width(p, config, nodes) for p in feature.inputs)
    transforms: list[Normalizer] = []
    for i, (step, params) in enumerate(steps):
        try:
            if step in _NUMERIC_STEPS:
                transform = _NUMERIC_STEPS[step](n_dim=width, **params)
            elif step == Step.HASH:
                cats = categorical if i == 0 else []
                params = {"n_features_out": _DEFAULT_HASH_WIDTH, **params}
                transform = FeatureHasher(n_dim=width, categorical=cats, **params)
            else:
                transform = _encoder(node_name, feature, config, step, params, i)
        except TypeError as exc:
            msg = f"Transform {node_name!r}: invalid parameters for step {step!s}: {exc}"
            raise ValueError(msg) from None
        transforms.append(transform)
        width = transform.n_out
    if not transforms:
        return None
    return transforms[0] if len(transforms) == 1 else Pipeline(transforms)


def _encoder(
    node_name: str,
    feature: TransformConfig,
    config: ExperimentConfig,
    step: Step,
    params: dict[str, Any],
    position: int,
) -> Normalizer:
    raw = config.raw_features.get(feature.inputs[0])
    if position != 0 or len(feature.inputs) != 1 or not isinstance(raw, CategoricalFeature):
        msg = (
            f"Transform {node_name!r}: {step!s} must be the first step of a transform whose "
            "single input is a `categorical` raw feature"
        )
        raise ValueError(msg)
    if step == Step.ONEHOT:
        return OneHotEncoder(n_categories=len(raw.values), categories=raw.values, **params)
    return OrdinalEncoder(n_categories=len(raw.values), **params)


def features_to_array(processed: Mapping[str, float], feature_names: list[str]) -> np.ndarray:
    """Order a stored ``processed_data`` mapping as the output-feature vector.

    An empty mapping (a uniform fallback registration, which has no
    features) gives a vector of NaN.
    """
    if not processed:
        return np.full(len(feature_names), np.nan)
    return np.array([processed[name] for name in feature_names], dtype=np.float64)


class Preprocessor:
    """Validate, encode and transform raw features for one experiment.

    Holds the learned state of the feature graph (running means, quantile
    digests, covariances); it is constant-memory and JSON-serializable.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self._raw_features = config.raw_features
        self.graph = build_graph(config)

    @property
    def feature_names(self) -> list[str]:
        """Names of the output features, in vector order."""
        return self.graph.output_names

    def encode(self, raw: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Validate raw features and encode each as an input feature (defaults applied)."""
        return {name: f.encode(name, raw.get(name)) for name, f in self._raw_features.items()}

    def partial_fit_transform(self, raw: Mapping[str, Any]) -> np.ndarray:
        """Update the graph's statistics with this participant and return the output features."""
        return self.graph.partial_fit_transform(self.encode(raw))

    def transform(self, raw: Mapping[str, Any]) -> np.ndarray:
        """Return the output features without updating any state."""
        return self.graph.transform(self.encode(raw))

    def as_dict(self, features: np.ndarray) -> dict[str, float]:
        """Label an output-feature vector with :attr:`feature_names` (for storage)."""
        return dict(zip(self.feature_names, features.tolist(), strict=True))

    def to_json(self) -> str:
        """Serialize the graph's structure and learned state."""
        return json.dumps(self.graph.to_dict())

    def load_json(self, data: str) -> None:
        """Restore learned state saved by :meth:`to_json` for the same feature graph."""
        graph = Graph.from_dict(json.loads(data))
        if graph.output_names != self.feature_names:
            msg = "Saved preprocessor state does not match this experiment's feature graph"
            raise ValueError(msg)
        self.graph = graph
