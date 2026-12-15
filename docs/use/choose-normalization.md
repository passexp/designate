# Choose a Normalization

Normalization is configured as steps of a [feature graph](../understand/feature-graph.md) under `features:`. This page helps you pick steps for your covariates; [Normalization](../understand/normalization.md) explains what the steps do and how their state is kept.

Nothing is normalized by default. Without a `features` block, numeric covariates reach the model on
their raw scales.

## Choosing a Step

| Step | Use when |
| ------ | ---------- |
| `standard` | General-purpose z-scoring of an unbounded numeric |
| `minmax` | Bounded variables; outputs lie in [0, 1] |
| `winsorize` | Variables with outliers; set `clip_q`, e.g. `[0.01, 0.99]` |
| `quantile` | Heavy-tailed or skewed variables; uniform or normal marginals |
| `whiten` | Correlated features that a covariate-dependent model should see as independent |

Steps chain within a node, so `[{winsorize: {clip_q: [0.01, 0.99]}}, standard]` clips outliers
and then z-scores the clipped values. Parameters for every step are listed under
[Nodes and Steps](../understand/feature-graph.md#nodes-and-steps).

Categorical covariates are encoded, not normalized: `onehot` and `ordinal` for closed vocabularies,
`hash` for open ones. Booleans enter as 0/1 and vectors as given; either can feed a numeric step
like any other input.

## Normalization and Covariate-Dependent Models

[BWD](../understand/models/bwd.md) and [Linear Thompson Sampling](../understand/models/linear-thompson-sampling.md) use the
covariate vector directly. A covariate on a large scale (income in the tens of thousands) dominates
one on a small scale (a 0–10 severity score), so normalize numeric inputs for these models. A
`whiten` node over all features also removes the correlation between them.

```yaml
features:
  age_z:    {inputs: [age],      steps: [standard]}
  income_w: {inputs: [income],   steps: [{winsorize: {clip_q: [0.01, 0.99]}}, standard]}
  sev_mm:   {inputs: [severity], steps: [minmax]}
output: [age_z, income_w, sev_mm]
```

The Thompson Sampling, Tsallis-INF, Double Thompson Sampling and Fixed Probability models ignore
covariates, so normalization does not change their assignments.

