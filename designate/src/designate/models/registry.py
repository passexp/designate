"""Model registry and the single construction path from experiment config."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .base import BaseModel, CovariateModel
from .bt_set_disagreement import BTSetDisagreementModel
from .bwd_model import BWDModel
from .dts import DoubleThompsonSamplingModel
from .fixed import FixedProbabilityModel
from .linear_thompson_sampling import LinearThompsonSamplingModel
from .pairwise_rank_then_evaluate import PairwiseRankThenEvaluateModel
from .thompson_sampling import ThompsonSamplingModel
from .tsallis_inf import TsallisInfModel

if TYPE_CHECKING:
    from designate.config.schema import ExperimentConfig


class ModelType(StrEnum):
    """Names of the built-in models, as used in ``model.type``."""

    FIXED_PROBABILITY = "fixed_probability"
    DOUBLE_THOMPSON_SAMPLING = "double_thompson_sampling"
    THOMPSON_SAMPLING = "thompson_sampling"
    BWD = "bwd"
    TSALLIS_INF = "tsallis_inf"
    LINEAR_THOMPSON_SAMPLING = "linear_thompson_sampling"
    BT_SET_DISAGREEMENT = "bt_set_disagreement"
    PAIRWISE_RANK_THEN_EVALUATE = "pairwise_rank_then_evaluate"


_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    ModelType.FIXED_PROBABILITY: FixedProbabilityModel,
    ModelType.DOUBLE_THOMPSON_SAMPLING: DoubleThompsonSamplingModel,
    ModelType.THOMPSON_SAMPLING: ThompsonSamplingModel,
    ModelType.BWD: BWDModel,
    ModelType.TSALLIS_INF: TsallisInfModel,
    ModelType.LINEAR_THOMPSON_SAMPLING: LinearThompsonSamplingModel,
    ModelType.BT_SET_DISAGREEMENT: BTSetDisagreementModel,
    ModelType.PAIRWISE_RANK_THEN_EVALUATE: PairwiseRankThenEvaluateModel,
}


def register_model(name: str, cls: type[BaseModel]) -> None:
    """Make *cls* selectable as ``model.type: <name>`` in experiment configs."""
    _MODEL_REGISTRY[str(name)] = cls


def get_model_class(name: str) -> type[BaseModel]:
    """Look up a model class by its ``model.type`` name.

    Raises:
        KeyError: If *name* is not registered.
    """
    try:
        return _MODEL_REGISTRY[str(name)]
    except KeyError:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        msg = f"Unknown model type {name!r}. Available: {available}"
        raise KeyError(msg) from None


def model_type_for_params(params: Any) -> str:
    """Return the registered ``model.type`` whose ``Params`` class is ``type(params)``."""
    for name, cls in _MODEL_REGISTRY.items():
        if type(params) is cls.Params:
            return name
    msg = f"No registered model uses {type(params).__name__} as its Params"
    raise KeyError(msg)


def model_from_dict(data: dict[str, Any]) -> BaseModel:
    """Rebuild a model from :meth:`BaseModel.to_dict` output, dispatching on ``class``."""
    name = data.get("class")
    for cls in _MODEL_REGISTRY.values():
        if cls.__name__ == name:
            return cls.from_dict(data)
    available = ", ".join(sorted(c.__name__ for c in _MODEL_REGISTRY.values()))
    msg = f"Unknown model class {name!r}. Available: {available}"
    raise KeyError(msg)


def build_model(config: ExperimentConfig, *, seed: int | None = None) -> BaseModel:
    """Construct the experiment's model at its prior.

    This is the only place that turns config into a model: treatment labels
    come from ``treatments``, the feature dimension ``D`` (for
    :class:`CovariateModel`) from the preprocessing, hyperparameters from
    ``model.hyperparameters`` and the seed from *seed* or ``model.seed``.
    """
    from designate.preprocessing import build_graph

    cls = get_model_class(config.model.type)
    kwargs: dict[str, Any] = dict(config.model.hyperparameters)
    if issubclass(cls, CovariateModel):
        kwargs["D"] = build_graph(config).n_out
    return cls(
        config.treatment_labels,
        seed=config.model.seed if seed is None else seed,
        **kwargs,
    )
