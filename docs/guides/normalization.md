# Normalization

Designate normalizes numeric covariates incrementally using [onorm](../reference/onorm-api.md) — an online normalization library where all normalizers update with constant memory.

Normalization is configured per-covariate in your experiment config. It runs automatically during assignment: each incoming covariate value updates the normalizer's statistics and is then transformed before being passed to the assignment model.

## Methods

| Method | Config key | Algorithm | Best for |
|--------|-----------|-----------|----------|
| Standard Scaler | `standard` | Welford's online mean/variance | General-purpose z-scoring |
| Min-Max Scaler | `minmax` | Running min/max tracking | Bounded variables with known range |
| Winsorizer | `winsorize` | TDigest quantile clipping | Variables with outliers |
| Quantile Transformer | `quantile` | TDigest + inverse CDF | Heavy-tailed or skewed distributions |

All normalizers share the same API pattern: `partial_fit(x)` → `transform(x)` → `partial_fit_transform(x)`.

## Standard Scaler

Transforms values to zero mean and unit variance using Welford's online algorithm.

$$z = \frac{x - \mu}{\sigma}$$

The running mean $\mu$ and variance $\sigma^2$ update incrementally with each observation.

```yaml
covariates:
  age:
    type: numeric
    normalization:
      method: standard
```

**Use when:** You have an unbounded numeric variable and want standard z-scores. This is the default normalization in the Python API.

## Min-Max Scaler

Scales values to $[0, 1]$ based on the observed minimum and maximum.

$$z = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

```yaml
covariates:
  severity_score:
    type: integer
    validation:
      min: 0
      max: 10
    normalization:
      method: minmax
```

**Use when:** The variable has known bounds and you want values scaled to a fixed range.

## Winsorizer

Clips values at quantile bounds estimated online via TDigest.

```yaml
covariates:
  bmi:
    type: numeric
    normalization:
      method: winsorize
```

**Use when:** The variable has outliers that could distort normalization. Winsorization clips extreme values before scaling, making it robust to heavy tails.

## Quantile Transformer

Maps values to a target distribution (uniform or normal) using empirical quantiles estimated online via TDigest and inverse CDF.

```yaml
covariates:
  income:
    type: numeric
    normalization:
      method: quantile
```

**Use when:** The variable is heavily skewed or has a non-standard distribution. Quantile transformation produces approximately uniform or Gaussian marginals.

## Categorical Encoding

Categorical covariates are encoded into numeric features using one of three strategies, all backed by encoders in [onorm](../reference/onorm-api.md). Choose based on whether categories are known in advance and their cardinality.

| Encoding | Config key | onorm class | Best for |
|----------|-----------|-------------|----------|
| One-Hot | `onehot` | `OneHotEncoder` | Known categories, low cardinality (< ~20) |
| Ordinal | `ordinal` | `OrdinalEncoder` | Known categories with natural ordering |
| Hashing | `hashing` | `FeatureHasher` | Unknown/open-ended categories, high cardinality |

### One-Hot Encoding

Creates a binary column for each allowed value. Requires `allowed_values` to be specified.

```yaml
covariates:
  region:
    type: categorical
    validation:
      allowed_values: [north, south, east, west]
    encoding: onehot
```

**Use when:** Categories are known in advance and few. Produces exact, interpretable binary features. Each category gets its own column (e.g., `region_north`, `region_south`, ...).

### Ordinal Encoding

Maps each category to its position index in `allowed_values`. Compact single-column output.

```yaml
covariates:
  severity:
    type: categorical
    validation:
      allowed_values: [mild, moderate, severe]
    encoding: ordinal
```

**Use when:** Categories have a natural order (e.g., severity levels, education levels). The ordering in `allowed_values` determines the numeric mapping: mild → 0, moderate → 1, severe → 2.

### Hashing Encoding

Maps category values to a fixed-size numeric vector using the [hashing trick](https://en.wikipedia.org/wiki/Feature_hashing). No `allowed_values` required — works with any string value.

```yaml
covariates:
  user_segment:
    type: categorical
    encoding: hashing
    hashing:
      n_features_out: 64    # output dimensionality (default 32)
```

**Use when:** Categories are open-ended or high-cardinality (e.g., user IDs, browser types, free-text tags). The output dimensionality is fixed regardless of how many distinct categories appear. Trade-off: hash collisions can occur, and individual features are not directly interpretable.

## Which Normalizers Apply Where

Normalization is available for `numeric` and `integer` covariates. Categorical covariates use encoding instead of normalization, and boolean covariates are converted to 0/1 floats.

| Covariate type | Normalization | Encoding |
|----------------|:------------:|:--------:|
| `numeric` | Yes | No |
| `integer` | Yes | No |
| `categorical` | No | `onehot`, `ordinal`, `hashing` |
| `boolean` | No | No |

## Normalization and BWD

Normalization is particularly important when using the [Balancing Walk Design](models/bwd.md). BWD operates on the covariate vector directly, so covariates on different scales (e.g., age 18–80 vs. income 20k–200k) need to be normalized for the walk to balance them effectively.

A typical BWD config with normalization:

```yaml
covariates:
  age:
    type: numeric
    normalization:
      method: standard
  income:
    type: numeric
    normalization:
      method: winsorize
  severity:
    type: integer
    normalization:
      method: minmax

model:
  type: bwd
  hyperparameters:
    delta: 0.05
```

## Constant Memory Guarantee

All normalizers maintain only running statistics (mean, variance, min, max, TDigest sketches) — they never store raw data. This means memory usage is constant regardless of the number of participants processed. Normalizer state is JSON-serializable for storage and model versioning.

## Deserializing Normalizers

All normalizers serialize to JSON via `to_dict()` and can be restored with `from_dict()`. The `normalizer_from_dict` factory dispatches deserialization by class name, so you don't need to know the concrete type in advance:

```python
from onorm import normalizer_from_dict

# Restore any normalizer from its serialized dict
data = {"class": "StandardScaler", "config": {...}, "state": {...}}
scaler = normalizer_from_dict(data)
```

This factory recognizes all built-in normalizers (StandardScaler, MinMaxScaler, Winsorizer, QuantileTransformer, MultivariateNormalizer, FeatureHasher, OneHotEncoder, OrdinalEncoder) and Pipeline. It is the recommended way to deserialize normalizers from storage or model artifacts.

## About onorm

The normalization layer is provided by [onorm](https://pypi.org/project/onorm/), a standalone library developed alongside designate. It installs automatically with `designate-core`, or on its own:

```bash
pip install onorm
```

It ships nine building blocks: `StandardScaler` (z-score), `MinMaxScaler` (scale to [0, 1]), `Winsorizer` (quantile-based outlier clipping), `QuantileTransformer` (map to uniform/normal via marginal CDFs), `MultivariateNormalizer` (online decorrelation), `OneHotEncoder`, `OrdinalEncoder`, `FeatureHasher` (hashing trick for high-cardinality categoricals), and `Pipeline` (chain normalizers sequentially).

Every normalizer follows the same pattern — incremental update, transform, serialize:

```python
from onorm import Pipeline, StandardScaler, Winsorizer

norm = Pipeline([Winsorizer(n_dim=2), StandardScaler(n_dim=2)])

for x in stream:
    z = norm.partial_fit_transform(x)  # update statistics + transform in one call

state = norm.to_json()                  # JSON-serializable state, constant size
restored = Pipeline.from_json(state)    # restore exactly, no raw data needed
```

Simulation studies of normalizer behavior live in [`onorm/simulation`](https://github.com/passexp/designate/tree/main/onorm/simulation) on GitHub.

## Further Reading

- [onorm API Reference](../reference/onorm-api.md) — Full API documentation for every normalizer, generated from docstrings
- [Config Schema Reference](../reference/config-schema.md) — Complete normalization config syntax
