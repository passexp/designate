# Normalization

Designate normalizes covariates with [onorm](../reference/onorm-api.md), an online normalization
library whose transforms update one observation at a time in constant memory. Normalization is
configured as steps of a [feature graph](feature-graph.md) under `features:`, not on the covariates
themselves. The feature graph page describes the syntax, the validation rules, feature naming and
the default graph; [Choose a Normalization](../use/choose-normalization.md) helps you pick steps.

Nothing is normalized by default. Without a `features` block, numeric covariates reach the model on
their raw scales.

## Steps

Each numeric step is an online algorithm over one or more inputs:

| Step | Algorithm |
| ------ | ----------- |
| `standard` | Welford's online mean and variance, $z = (x - \mu)/\sigma$ |
| `minmax` | Running minimum and maximum, $z = (x - x_{\min})/(x_{\max} - x_{\min})$ |
| `winsorize` | Clip at running quantiles from a TDigest |
| `quantile` | Running marginal CDF from a TDigest |
| `whiten` | Running mean and covariance, inverse Cholesky with shrinkage |

Steps chain within a node, so `[{winsorize: {clip_q: [0.01, 0.99]}}, standard]` clips outliers
and then z-scores the clipped values. Categorical covariates are encoded, not normalized: `onehot`
and `ordinal` for closed vocabularies, `hash` for open ones.

## State

Each step keeps only running statistics (moments, TDigest sketches, a covariance matrix), never raw
observations. Its state is JSON-serializable and is stored with each model version, as described in
[How Nodes Learn](feature-graph.md#how-nodes-learn).

## About onorm

onorm installs with `designate-core`, or on its own:

```bash
pip install onorm
```

It provides `StandardScaler`, `MinMaxScaler`, `Winsorizer`, `QuantileTransformer`,
`MultivariateNormalizer`, the stateless encoders `OneHotEncoder`, `OrdinalEncoder` and
`FeatureHasher`, `Pipeline` for chaining transforms, and `Graph` for DAGs of them. Every transform
follows the same pattern: incremental update, transform, serialize.

```python
import numpy as np
from onorm import Pipeline, StandardScaler, Winsorizer, normalizer_from_dict

norm = Pipeline([Winsorizer(n_dim=2, clip_q=(0.05, 0.95)), StandardScaler(n_dim=2)])

rng = np.random.default_rng(0)
for x in rng.normal(size=(100, 2)):
    z = norm.partial_fit_transform(x)  # update statistics, then transform

state = norm.to_json()                  # JSON-serializable state, constant size
restored = Pipeline.from_json(state)    # restore exactly, no raw data needed
same = normalizer_from_dict(norm.to_dict())  # dispatch on the stored class name
```

Non-finite input raises `ValueError` in every transform.

Simulation studies of normalizer behavior live in
[`onorm/simulation`](https://github.com/passexp/designate/tree/main/onorm/simulation) on GitHub.

## Further Reading

- [Choose a Normalization](../use/choose-normalization.md) — which steps to use for which covariates
- [Feature Graphs](feature-graph.md) — building the graph, validation, feature names
- [onorm API Reference](../reference/onorm-api.md) — every transform, generated from docstrings
