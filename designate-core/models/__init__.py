"""
PASSEXP Models Module

This module provides the base interface for treatment assignment models
and includes example implementations.
"""

from .base import BaseModel, ModelMetadata
from .fixed_model import FixedProbabilityModel
from .double_thompson_sampling import DoubleThompsonSamplingModel
from .tree_model import TreeBasedModel

__all__ = [
    'BaseModel',
    'ModelMetadata',
    'FixedProbabilityModel',
    'DoubleThompsonSamplingModel',
    'TreeBasedModel',
]