__version__ = "0.3.0"

from .hashing import FeatureHasher as FeatureHasher
from .minmax import MinMaxScaler as MinMaxScaler
from .mvnorm import MultivariateNormalizer as MultivariateNormalizer
from .normalization_base import Normalizer as Normalizer
from .onehot import OneHotEncoder as OneHotEncoder
from .ordinal import OrdinalEncoder as OrdinalEncoder
from .pipeline import Pipeline as Pipeline
from .quantile import QuantileTransformer as QuantileTransformer
from .quantile import TargetDistribution as TargetDistribution
from .registry import normalizer_from_dict as normalizer_from_dict
from .standard import StandardScaler as StandardScaler
from .winsorize import Winsorizer as Winsorizer

__all__ = [
    "__version__",
    "FeatureHasher",
    "MinMaxScaler",
    "MultivariateNormalizer",
    "Normalizer",
    "normalizer_from_dict",
    "OneHotEncoder",
    "OrdinalEncoder",
    "Pipeline",
    "TargetDistribution",
    "QuantileTransformer",
    "StandardScaler",
    "Winsorizer",
]
