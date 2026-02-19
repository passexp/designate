"""Treatment assignment models."""

from typing import Any

from designate.models.base import BaseModel, ModelMetadata
from designate.models.bwd_model import BWDModel
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.joblib_model import JoblibModel
from designate.models.serialization import deserialize_model, peek_envelope, serialize_model
from designate.models.thompson_sampling import ThompsonSamplingModel

_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "fixed_probability": FixedProbabilityModel,
    "double_thompson_sampling": DoubleThompsonSamplingModel,
    "thompson_sampling": ThompsonSamplingModel,
    "bwd": BWDModel,
    "joblib": JoblibModel,
}

# Mapping from class name (as written by to_dict) to concrete class.
_CLASS_REGISTRY: dict[str, type[BaseModel]] = {
    "FixedProbabilityModel": FixedProbabilityModel,
    "DoubleThompsonSamplingModel": DoubleThompsonSamplingModel,
    "ThompsonSamplingModel": ThompsonSamplingModel,
    "BWDModel": BWDModel,
    "JoblibModel": JoblibModel,
}


def get_model_class(name: str) -> type[BaseModel]:
    """Look up a model class by its registry name.

    Args:
        name: Registry key (e.g. ``"fixed_probability"``).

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


def register_model(name: str, cls: type[BaseModel]) -> None:
    """Register a custom model class.

    Args:
        name: Registry key.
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
    "BaseModel",
    "DoubleThompsonSamplingModel",
    "FixedProbabilityModel",
    "JoblibModel",
    "ModelMetadata",
    "ThompsonSamplingModel",
    "deserialize_model",
    "get_model_class",
    "model_from_dict",
    "peek_envelope",
    "register_model",
    "serialize_model",
]
