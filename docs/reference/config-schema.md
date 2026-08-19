# Config Schema Reference

The experiment config defines your experimental design: covariates, treatments, and model. It is loaded from a YAML or JSON file specified by `DESIGNATE_CONFIG`.

For annotated examples, see the [Experiment Configuration](../guides/configuration.md) guide.

## Schema Overview

```yaml
experiment:
  name: string          # required
  description: string   # optional, default ""

covariates:             # required, at least one
  <name>:
    type: numeric | categorical | boolean | integer
    required: bool          # default false
    description: string     # default ""
    validation: ...         # optional, type-dependent
    normalization: ...      # optional, numeric/integer only
    encoding: ...           # optional, categorical only

treatments:
  structure: discrete | factorial | continuous  # default "discrete"
  labels: [string, ...]    # discrete: required, min 2
  factors: {name: [...]}   # factorial: required
  range: [min, max]        # continuous: required
  name: string             # continuous: default "treatment"

outcome:                   # optional
  type: binary | continuous | ordinal
  min: float               # optional, not allowed for binary
  max: float               # optional, not allowed for binary

model:
  type: string             # required
  hyperparameters: {}      # optional, type-dependent

balancer:                  # optional
  type: string             # balancer type
  params: {}               # balancer-specific parameters

monitoring:                  # optional
  batch_size: int            # default 50
  retrain_threshold: int     # default 500
```

## Covariates

Each covariate has a name (the dict key) and a type that determines which validation and preprocessing options are available.

### Types

| Type | Description | Validation | Normalization | Encoding |
|------|-------------|-----------|---------------|----------|
| `numeric` | Continuous float | `min`, `max` | Yes | No |
| `integer` | Discrete int | `min`, `max` | Yes | No |
| `categorical` | Finite set of strings | `allowed_values` | No | `onehot`, `ordinal`, `hashing` |
| `boolean` | True/false | None | No | No |

### Numeric / Integer Validation

```yaml
covariates:
  age:
    type: numeric
    validation:
      min: 18
      max: 100
```

Both `min` and `max` are optional. If both are provided, `min` must be ≤ `max`.

### Categorical Validation and Encoding

```yaml
covariates:
  gender:
    type: categorical
    validation:
      allowed_values: ["M", "F", "Non-binary"]
    encoding: onehot
```

Encoding options:

| Encoding | Requires `allowed_values` | Output columns | Description |
|----------|:------------------------:|:--------------:|-------------|
| `onehot` | Yes | One per category | Binary columns via `OneHotEncoder` |
| `ordinal` | Yes | 1 | Integer index via `OrdinalEncoder` |
| `hashing` | No | `n_features_out` | Fixed-size vector via `FeatureHasher` |

For `hashing` encoding, an optional `hashing` block can specify the output dimensionality:

```yaml
covariates:
  browser:
    type: categorical
    encoding: hashing
    hashing:
      n_features_out: 64    # default 32
```

All encoding uses [onorm](onorm-api.md) encoders internally. See [Normalization](../guides/normalization.md) for guidance on choosing an encoding strategy.

### Normalization

Available for `numeric` and `integer` covariates only. All normalizers update incrementally with constant memory. See [Normalization](../guides/normalization.md) for details on each method.

```yaml
covariates:
  income:
    type: numeric
    normalization:
      method: standard
```

| Method | Description |
|--------|-------------|
| `standard` | Zero-mean, unit-variance (Welford's algorithm) |
| `minmax` | Scale to [0, 1] based on observed range |
| `winsorize` | Clip outliers at quantile bounds (TDigest-based) |
| `quantile` | Map to uniform/normal via empirical CDF (TDigest-based) |

### Parameterized Steps

Instead of a string shorthand, you can pass a step object with parameters:

```yaml
covariates:
  income:
    type: numeric
    normalization:
      method:
        name: winsorize
        clip_q: [0.05, 0.95]
        max_centroids: 500
```

Step parameters by type:

| Step | Parameters |
|------|-----------|
| `standard` | `with_mean` (bool, default true), `with_std` (bool, default true), `ddof` (int, default 1) |
| `minmax` | *(none)* |
| `winsorize` | `clip_q` (tuple, default [0.0, 1.0]), `max_centroids` (int, default 1000) |
| `quantile` | `max_centroids` (int, default 1000), `target_distribution` (`"uniform"` or `"normal"`, default `"uniform"`) |

### Pipeline Chaining

You can chain two or more steps into a pipeline:

```yaml
covariates:
  income:
    type: numeric
    normalization:
      method:
        - name: winsorize
          clip_q: [0.05, 0.95]
        - standard
```

A pipeline must have at least 2 steps. Steps execute in order.

## Treatments

The treatment config supports three structures via the `structure` field. The default is `discrete`.

### Discrete (default)

```yaml
treatments:
  labels: ["Control", "Treatment"]
```

At least two labels are required. Labels are strings used throughout the system to identify treatment arms.

### Factorial (reserved — not supported)

```yaml
treatments:
  structure: factorial
  factors:
    dosage: ["low", "high"]
    timing: ["morning", "evening"]
```

Each factor must have at least two levels. The treatment space is the Cartesian product of all factor levels.

!!! warning "Validated but not usable"

    No assignment model accepts factorial treatments. The `Experiment` API raises `TypeError`
    (`Model requires discrete treatment labels`) from `_discrete_labels`, and every model's
    `treatment_labels` hyperparameter is a flat list of strings. Use `structure: discrete` with the
    Cartesian product written out as explicit labels instead:

    ```yaml
    treatments:
      labels: ["low_morning", "low_evening", "high_morning", "high_evening"]
    ```

    You lose the factor structure, so any factor-level analysis has to be done by parsing labels
    yourself downstream.

### Continuous (reserved — not supported)

```yaml
treatments:
  structure: continuous
  range: [0.0, 1.0]
  name: dosage
```

`range` specifies the `[min, max]` interval. `name` defaults to `"treatment"`.

!!! warning "Validated but not usable"

    All assignment models are finite-armed and assign one label from a discrete set. Continuous
    treatments are rejected on the same path as factorial ones. Discretize the range into arms.

## Outcome

Optional. Defines the type and bounds of participant responses.

```yaml
outcome:
  type: continuous
  min: 0.0
  max: 100.0
```

| Type | Bounds | Notes |
|------|--------|-------|
| `binary` | Implicit [0, 1] | `min`/`max` not allowed |
| `continuous` | Optional `min`/`max` | `min` must be < `max` if both specified |
| `ordinal` | Optional `min`/`max` | `min` must be < `max` if both specified |

## Models

### `fixed_probability`

Assigns treatments with fixed probabilities. No training needed.

```yaml
model:
  type: fixed_probability
  hyperparameters:
    treatments: ["Control", "Treatment"]
    treatment_probs:              # optional — equal probability if omitted
      Control: 0.5
      Treatment: 0.5
```

### `thompson_sampling`

Monte Carlo probability matching over per-arm Beta posteriors. Adapts assignment probabilities based
on observed outcomes. See [Thompson Sampling](../guides/models/thompson-sampling.md) for what the
continuous-outcome update does and does not guarantee.

```yaml
model:
  type: thompson_sampling
  hyperparameters:
    treatment_labels: ["Control", "Treatment"]   # required via config
    prior_alpha: 1.0    # Beta prior shape (default 1.0)
    prior_beta: 1.0     # Beta prior shape (default 1.0)
    outcome_min: 0.0    # For rescaling continuous outcomes (default 0.0)
    outcome_max: 1.0    # For rescaling continuous outcomes (default 1.0)
    seed: 42            # Optional random seed
```

Continuous outcomes are rescaled to [0, 1] using `(y - outcome_min) / (outcome_max - outcome_min)`.

### `double_thompson_sampling` (experimental)

Dueling bandits via pairwise comparisons. Maintains Beta posteriors over win/loss ratios between treatment pairs.

```yaml
model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5      # Confidence parameter (default 0.5)
    n_mc: 1000      # Monte Carlo samples (default 1000)
    seed: 42        # Optional random seed
```

!!! danger "Cannot be configured for a live experiment"

    There is no `treatment_labels` hyperparameter. A DTS model built from config alone has an empty
    arm set and cannot assign any label from `treatments.labels`; arms are only ever populated by
    `train()` reading historical treatment data. DTS also requires pairwise preference feedback that
    the service does not collect. See
    [Double Thompson Sampling](../guides/models/double-thompson-sampling.md).

### `bwd`

Balancing Walk Design for covariate-adaptive treatment assignment. See [BWD](../guides/models/bwd.md) for details.

```yaml
model:
  type: bwd
  hyperparameters:
    treatment_labels: ["Control", "Treatment"]   # required
    D: 3              # Processed feature count, excluding intercept (required)
    delta: 0.05       # Imbalance tolerance (default 0.05)
    q: 0.5            # Target assignment probability (default 0.5)
    intercept: true   # Add intercept term (default true)
    phi: 1.0          # Balance-randomization tradeoff (default 1.0)
    seed: 42          # Optional random seed
    initial_N: 128    # Initial horizon (default 128)
```

`D` counts processed features, not config covariates: one-hot categoricals expand to one column per
allowed value and hashed categoricals to `n_features_out` columns. Compute it with
`len(get_feature_order(config))` from `designate.preprocessing`. Exclude the intercept; the model adds
it when `intercept: true`.

### `tsallis_inf`

Adversarial bandit using Tsallis-1/2 entropy regularization. See [Tsallis-INF](../guides/models/tsallis-inf.md) for details.

```yaml
model:
  type: tsallis_inf
  hyperparameters:
    treatment_labels: ["Control", "Treatment"]   # required
    outcome_mode: reward    # "reward" or "loss" (default "reward")
    outcome_min: 0.0        # For rescaling outcomes (default 0.0)
    outcome_max: 1.0        # For rescaling outcomes (default 1.0)
    seed: 42                # Optional random seed
```

### `linear_thompson_sampling`

Contextual bandit with per-arm Bayesian linear regression. See [Linear Thompson Sampling](../guides/models/linear-thompson-sampling.md) for details.

```yaml
model:
  type: linear_thompson_sampling
  hyperparameters:
    treatment_labels: ["Control", "Treatment"]   # required
    D: 3               # Processed feature count, excluding intercept (required)
    alpha: 1.0         # Exploration parameter (default 1.0)
    lam: 1.0           # Ridge regularization (default 1.0)
    intercept: true    # Add bias term (default true)
    outcome_min: 0.0   # For rescaling outcomes (default 0.0)
    outcome_max: 1.0   # For rescaling outcomes (default 1.0)
    n_mc: 1000         # Monte Carlo samples (default 1000)
    seed: 42           # Optional random seed
```

## Balancer (reserved — not consumed)

```yaml
balancer:
  type: string       # Balancer type
  params: {}         # Balancer-specific parameters
```

!!! warning "Validated but ignored"

    The `balancer` block is accepted by the schema and then never read. No service, model, or runner
    code path consumes it, so setting it has no effect on assignment. For covariate-adaptive
    assignment, use the [`bwd`](#bwd) model instead.

## Reserved and unsupported configuration

The schema accepts more than the runtime implements. These fields validate successfully and then
either raise later or do nothing:

| Field | Status | Use instead |
|-------|--------|-------------|
| `treatments.structure: factorial` | Rejected by every model | Discrete labels for the Cartesian product |
| `treatments.structure: continuous` | Rejected by every model | Discretized arms |
| `balancer` | Never read | The `bwd` model |
| `model.type` outside the built-in list | Rejected by the `ModelType` enum | No supported extension point — see [Custom Models](../development/custom-models.md) |

### Model hyperparameters are not derived from the config

`ModelUpdateService` constructs models with `model_cls(**config.model.hyperparameters)` and passes
nothing else. Treatment labels and covariate dimensions must be repeated inside `hyperparameters`
even though they also appear under `treatments` and `covariates`. The Python `Experiment` API does
derive them; this applies to the YAML/JSON path only.

## Monitoring

Optional. Configures the training trigger thresholds used by `MonitorService`. When present, these values are used instead of the built-in defaults. Environment variables (`BATCH_SIZE`, `RETRAIN_THRESHOLD`) override these when explicitly set.

```yaml
monitoring:
  batch_size: 25
  retrain_threshold: 200
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `batch_size` | int | `50` | Responses since the last checkpoint that trigger a batch update |
| `retrain_threshold` | int | `500` | Responses since the last checkpoint that trigger a full retrain |

`retrain_threshold` must be strictly greater than `batch_size`.

Both thresholds read the **same** counter — responses since the most recent checkpoint — and every
completed update writes a checkpoint. `retrain_threshold` therefore does not fire under steady
polling; see
[`BATCH_SIZE` and `RETRAIN_THRESHOLD`](environment-variables.md#batch_size-and-retrain_threshold).

This allows different experiments sharing a runner to have different thresholds, and lets you version-control training thresholds alongside the experiment definition.

## Complete Examples

### Simple A/B Test

```yaml
experiment:
  name: homepage-ab-test

covariates:
  age:
    type: numeric
  is_premium:
    type: boolean

treatments:
  labels: ["Control", "NewDesign"]

model:
  type: fixed_probability
  hyperparameters:
    treatments: ["Control", "NewDesign"]
```

### Adaptive Trial with Covariate Balancing

```yaml
experiment:
  name: adaptive-clinical-trial
  description: Bayesian adaptive assignment with covariate balance

covariates:
  age:
    type: numeric
    required: true
    validation:
      min: 18
      max: 100
    normalization:
      method: standard
  severity:
    type: categorical
    validation:
      allowed_values: ["mild", "moderate", "severe"]
    encoding: ordinal

treatments:
  labels: ["Placebo", "LowDose", "HighDose"]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: thompson_sampling
  hyperparameters:
    treatment_labels: ["Placebo", "LowDose", "HighDose"]
    prior_alpha: 1.0
    prior_beta: 1.0
    outcome_min: 0
    outcome_max: 100
```
