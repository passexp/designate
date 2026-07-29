"""Treatment assignment models."""

from enum import StrEnum
from typing import Any

from designate.models.base import BaseModel, ModelMetadata, UpdateSemantics
from designate.models.bt_set_disagreement import BTSetDisagreementModel
from designate.models.bwd_model import BWDModel
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.linear_thompson_sampling import LinearThompsonSamplingModel
from designate.models.mixins import BootstrapTSMixin, EpsGreedyMixin, JoblibMixin
from designate.models.pairwise_rank_then_evaluate import PairwiseRankThenEvaluateModel
from designate.models.serialization import deserialize_model, peek_envelope, serialize_model
from designate.models.thompson_sampling import ThompsonSamplingModel
from designate.models.tsallis_inf import TsallisInfModel


class ModelType(StrEnum):
    """Built-in model type identifiers."""

    FIXED_PROBABILITY = "fixed_probability"
    DOUBLE_THOMPSON_SAMPLING = "double_thompson_sampling"
    THOMPSON_SAMPLING = "thompson_sampling"
    BWD = "bwd"
    TSALLIS_INF = "tsallis_inf"
    LINEAR_THOMPSON_SAMPLING = "linear_thompson_sampling"
    BT_SET_DISAGREEMENT = "bt_set_disagreement"
    PAIRWISE_RANK_THEN_EVALUATE = "pairwise_rank_then_evaluate"


_MODEL_REGISTRY: dict[ModelType, type[BaseModel]] = {
    ModelType.FIXED_PROBABILITY: FixedProbabilityModel,
    ModelType.DOUBLE_THOMPSON_SAMPLING: DoubleThompsonSamplingModel,
    ModelType.THOMPSON_SAMPLING: ThompsonSamplingModel,
    ModelType.BWD: BWDModel,
    ModelType.TSALLIS_INF: TsallisInfModel,
    ModelType.LINEAR_THOMPSON_SAMPLING: LinearThompsonSamplingModel,
    ModelType.BT_SET_DISAGREEMENT: BTSetDisagreementModel,
    ModelType.PAIRWISE_RANK_THEN_EVALUATE: PairwiseRankThenEvaluateModel,
}

# Mapping from class name (as written by to_dict) to concrete class.
_CLASS_REGISTRY: dict[str, type[BaseModel]] = {
    "FixedProbabilityModel": FixedProbabilityModel,
    "DoubleThompsonSamplingModel": DoubleThompsonSamplingModel,
    "ThompsonSamplingModel": ThompsonSamplingModel,
    "BWDModel": BWDModel,
    "TsallisInfModel": TsallisInfModel,
    "LinearThompsonSamplingModel": LinearThompsonSamplingModel,
    "BTSetDisagreementModel": BTSetDisagreementModel,
    "PairwiseRankThenEvaluateModel": PairwiseRankThenEvaluateModel,
}


def get_model_class(name: ModelType) -> type[BaseModel]:
    """Look up a model class by its registry name.

    Args:
        name: A ``ModelType`` member (e.g. ``ModelType.FIXED_PROBABILITY``).

    Returns:
        The corresponding ``BaseModel`` subclass.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    if name not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        msg = f"Unknown model type {name!r}. Available: {available}"
        raise KeyError(msg)
    return _MODEL_REGISTRY[name]


def register_model(name: ModelType, cls: type[BaseModel]) -> None:
    """Register a custom model class.

    Args:
        name: A ``ModelType`` member.
        cls: A ``BaseModel`` subclass.
    """
    _MODEL_REGISTRY[name] = cls
    _CLASS_REGISTRY[cls.__name__] = cls


def model_from_dict(data: dict[str, Any]) -> BaseModel:
    """Reconstruct a model from a ``to_dict()`` dictionary.

    Dispatches to the correct ``from_dict`` classmethod based on the
    ``"class"`` key in *data*.

    Args:
        data: Dictionary previously returned by ``BaseModel.to_dict()``.

    Returns:
        A fully restored model instance.

    Raises:
        KeyError: If the class name is not recognised.
    """
    class_name = data.get("class", "")
    if class_name not in _CLASS_REGISTRY:
        available = ", ".join(sorted(_CLASS_REGISTRY))
        msg = f"Unknown model class {class_name!r}. Available: {available}"
        raise KeyError(msg)
    return _CLASS_REGISTRY[class_name].from_dict(data)


__all__ = [
    "BWDModel",
    "BTSetDisagreementModel",
    "BaseModel",
    "BootstrapTSMixin",
    "DoubleThompsonSamplingModel",
    "EpsGreedyMixin",
    "FixedProbabilityModel",
    "JoblibMixin",
    "LinearThompsonSamplingModel",
    "ModelMetadata",
    "ModelType",
    "PairwiseRankThenEvaluateModel",
    "ThompsonSamplingModel",
    "TsallisInfModel",
    "UpdateSemantics",
    "deserialize_model",
    "get_model_class",
    "model_from_dict",
    "peek_envelope",
    "register_model",
    "serialize_model",
]
