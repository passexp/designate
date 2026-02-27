# Normalization

Designate normalizes numeric covariates incrementally using [onorm](https://passexp.github.io/onorm/) — an online normalization library where all normalizers update with constant memory.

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

Clips values at quantile bounds estimated online via TDigest, then rescales.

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

## Which Normalizers Apply Where

Normalization is only available for `numeric` and `integer` covariates. Categorical and boolean covariates are not normalized (categorical covariates can be encoded via `onehot` or `ordinal` encoding instead).

| Covariate type | Normalization | Encoding |
|----------------|:------------:|:--------:|
| `numeric` | Yes | No |
| `integer` | Yes | No |
| `categorical` | No | `onehot`, `ordinal` |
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

balancer:
  type: bwd
  params:
    delta: 0.05
```

## Constant Memory Guarantee

All normalizers maintain only running statistics (mean, variance, min, max, TDigest sketches) — they never store raw data. This means memory usage is constant regardless of the number of participants processed. Normalizer state is JSON-serializable for storage and model versioning.

## Further Reading

- [onorm documentation](https://passexp.github.io/onorm/) — Full API reference, benchmarks, and advanced usage (Pipeline, MultivariateNormalizer)
- [Config Schema Reference](../configure/config-schema.md) — Complete normalization config syntax
