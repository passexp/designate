"""Treatment assignment models."""

from designate.models.base import BaseModel, ModelMetadata
from designate.models.dts import DoubleThompsonSamplingModel
from designate.models.fixed import FixedProbabilityModel
from designate.models.thompson_sampling import ThompsonSamplingModel

_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "fixed_probability": FixedProbabilityModel,
    "double_thompson_sampling": DoubleThompsonSamplingModel,
    "thompson_sampling": ThompsonSamplingModel,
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


__all__ = [
    "BaseModel",
    "DoubleThompsonSamplingModel",
    "FixedProbabilityModel",
    "ModelMetadata",
    "ThompsonSamplingModel",
    "get_model_class",
    "register_model",
]
