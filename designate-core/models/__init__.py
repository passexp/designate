"""
PASSEXP Models Module

This module provides the base interface for treatment assignment models
and includes example implementations.
"""

from .base import BaseModel, ModelMetadata
from .double_thompson_sampling import DoubleThompsonSamplingModel
from .fixed_model import FixedProbabilityModel

__all__ = [
    "BaseModel",
    "ModelMetadata",
    "FixedProbabilityModel",
    "DoubleThompsonSamplingModel",
]
