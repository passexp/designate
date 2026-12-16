# Choose a Normalization

Normalization is configured as steps of a [feature graph](../understand/feature-graph.md) under
`transforms:`. This page helps you pick steps for your raw features; the feature graph page explains
how steps are chained, what each one's parameters are and
[how their statistics are learned](../understand/feature-graph.md#how-transforms-learn).

Nothing is normalized by default. Without a `transforms` block, numeric raw features reach the model
on their raw scales.

## Choosing a Step

Every step is an online algorithm: it updates its statistics one participant at a time, in constant
memory.

| Step | Algorithm | Use when |
| ------ | ----------- | ---------- |
| `standard` | Welford's online mean and variance, $z = (x - \mu)/\sigma$ | General-purpose z-scoring of an unbounded numeric |
| `minmax` | Running minimum and maximum, $z = (x - x_{\min})/(x_{\max} - x_{\min})$ | Bounded variables; outputs lie in [0, 1] |
| `winsorize` | Clip at running quantiles from a TDigest | Variables with outliers; set `clip_q`, e.g. `[0.01, 0.99]` |
| `quantile` | Running marginal CDF from a TDigest | Heavy-tailed or skewed variables; uniform or normal marginals |
| `whiten` | Running mean and covariance, inverse Cholesky with shrinkage | Correlated features that a feature-based model should see as independent |

Steps chain within a transform, so `[{winsorize: {clip_q: [0.01, 0.99]}}, standard]` clips
outliers and then z-scores the clipped values. Parameters for every step are listed under
[Transforms and Steps](../understand/feature-graph.md#transforms-and-steps), with links to each
step's class in the [onorm API reference](../reference/onorm-api.md).

Categorical raw features are encoded, not normalized: `onehot` and `ordinal` for `categorical`
(closed vocabulary), `hash` for `open_categorical` (open vocabulary). Booleans enter as 0/1 and
vectors as given; either can feed a numeric step like any other input.

## Normalization and Feature-Based Models

[BWD](models/bwd.md) and [Linear Thompson Sampling](models/linear-thompson-sampling.md) use the
output features directly. A raw feature on a large scale (income in the tens of thousands)
dominates one on a small scale (a 0–10 severity score), so normalize numeric inputs for these
models. A `whiten` transform over all features also removes the correlation between them.

```yaml
transforms:
  age_z:    {inputs: [age],      steps: [standard]}
  income_w: {inputs: [income],   steps: [{winsorize: {clip_q: [0.01, 0.99]}}, standard]}
  sev_mm:   {inputs: [severity], steps: [minmax]}
output: [age_z, income_w, sev_mm]
```

The Thompson Sampling, Tsallis-INF, Double Thompson Sampling and Fixed Probability models ignore
the output features, so normalization does not change their assignments; see
[Whether a Model Uses Output Features](../understand/models/index.md#whether-a-model-uses-output-features).

## Further Reading

- [onorm API Reference](../reference/onorm-api.md): every transform, generated from docstrings.
  onorm installs with `designate-core`, or on its own with `pip install onorm`.
- Simulation studies of how the normalizers behave live in
  [`onorm/simulation`](https://github.com/passexp/designate/tree/main/onorm/simulation) on GitHub.
