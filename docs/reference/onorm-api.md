# onorm API Reference

Full API documentation for [onorm](https://pypi.org/project/onorm/), the online
normalization library behind designate's feature graph. Every transform learns
one observation at a time with constant memory, rejects non-finite input with
`ValueError`, and serializes to JSON (`to_dict` / `to_json`, format version
`"2"`, arrays stored as base64). See
[Feature Graphs](../understand/feature-graph.md) for how designate chains these
transforms and which step name maps to which class, and
[Choose a Normalization](../use/choose-normalization.md) for picking steps.

## Feature Graph

::: onorm.Graph

::: onorm.Node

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

## Base Classes

::: onorm.Normalizer

::: onorm.StatelessTransform
