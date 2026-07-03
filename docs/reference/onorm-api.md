# onorm API Reference

Full API documentation for [onorm](https://pypi.org/project/onorm/), the online
normalization library that powers designate's covariate preprocessing. All
normalizers update incrementally with constant memory — see the
[Normalization guide](../guides/normalization.md) for concepts and usage
patterns.

## Numeric Normalizers

::: onorm.StandardScaler

::: onorm.MinMaxScaler

::: onorm.Winsorizer

::: onorm.QuantileTransformer

::: onorm.TargetDistribution

::: onorm.MultivariateNormalizer

## Categorical Encoders

::: onorm.OneHotEncoder

::: onorm.OrdinalEncoder

::: onorm.FeatureHasher

## Composition & Serialization

::: onorm.Pipeline

::: onorm.normalizer_from_dict

## Base Class

::: onorm.Normalizer
