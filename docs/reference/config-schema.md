# Config Schema Reference

The experiment config defines your experimental design: covariates, treatments, and model. It is loaded from a YAML or JSON file specified by `DESIGNATE_CONFIG`.

For annotated examples, see the [Experiment Configuration](../guides/configuration.md) guide.

## Schema Overview

```yaml
experiment:
  name: string          # required
  description: string   # optional, default ""

covariates:             # required mapping; may be empty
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
  final_update_at: int       # optional cumulative final milestone
  update_mode: polling | response_barrier  # default polling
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

### Factorial

```yaml
treatments:
  structure: factorial
  factors:
    dosage: ["low", "high"]
    timing: ["morning", "evening"]
```

Each factor must have at least two levels. The treatment space is the Cartesian product of all factor levels.

### Continuous

```yaml
treatments:
  structure: continuous
  range: [0.0, 1.0]
  name: dosage
```

`range` specifies the `[min, max]` interval. `name` defaults to `"treatment"`.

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

Standard Thompson Sampling with Beta-Binomial posteriors. Adapts assignment probabilities based on observed outcomes.

```yaml
model:
  type: thompson_sampling
  hyperparameters:
    prior_alpha: 1.0    # Beta prior shape (default 1.0)
    prior_beta: 1.0     # Beta prior shape (default 1.0)
    outcome_min: 0.0    # For rescaling continuous outcomes (default 0.0)
    outcome_max: 1.0    # For rescaling continuous outcomes (default 1.0)
    seed: 42            # Optional random seed
```

Continuous outcomes are rescaled to [0, 1] using `(y - outcome_min) / (outcome_max - outcome_min)`.

### `double_thompson_sampling`

Dueling bandits via pairwise comparisons. Maintains Beta posteriors over win/loss ratios between treatment pairs.

```yaml
model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5      # Confidence parameter (default 0.5)
    n_mc: 1000      # Monte Carlo samples (default 1000)
    seed: 42        # Optional random seed
```

### `bt_set_disagreement`

Assigns distinct comparison-pair batches using a ridge Bradley--Terry posterior
set-disagreement rule. See
[BT Set-Disagreement](../guides/models/bt-set-disagreement.md).

### `pairwise_rank_then_evaluate`

Uses BT set-disagreement during selection, freezes a ridge Bradley--Terry
ranking at a cumulative observation milestone, and then assigns balanced
selected--challenger matchings. See
[Pairwise Rank Then Evaluate](../guides/models/pairwise-rank-then-evaluate.md).

### `bwd`

Balancing Walk Design for covariate-adaptive treatment assignment. See [BWD](../guides/models/bwd.md) for details.

```yaml
model:
  type: bwd
  hyperparameters:
    D: 3              # Covariate dimension (required)
    delta: 0.05       # Imbalance tolerance (default 0.05)
    q: 0.5            # Target assignment probability (default 0.5)
    intercept: true   # Add intercept term (default true)
    phi: 1.0          # Balance-randomization tradeoff (default 1.0)
    seed: 42          # Optional random seed
    initial_N: 128    # Initial horizon (default 128)
```

### `tsallis_inf`

Adversarial bandit using Tsallis-1/2 entropy regularization. See [Tsallis-INF](../guides/models/tsallis-inf.md) for details.

```yaml
model:
  type: tsallis_inf
  hyperparameters:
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
    alpha: 1.0         # Exploration parameter (default 1.0)
    lam: 1.0           # Ridge regularization (default 1.0)
    intercept: true    # Add bias term (default true)
    outcome_min: 0.0   # For rescaling outcomes (default 0.0)
    outcome_max: 1.0   # For rescaling outcomes (default 1.0)
    n_mc: 1000         # Monte Carlo samples (default 1000)
    seed: 42           # Optional random seed
```

## Balancer

Optional. Configures a covariate-adaptive balancer.

```yaml
balancer:
  type: string       # Balancer type
  params: {}         # Balancer-specific parameters
```

## Monitoring

Optional. Configures the training trigger thresholds used by `MonitorService`.
For ordinary models the unit is a participant response; for
observation-stream models it is an independently keyed observation. When
present, these values are used instead of the built-in defaults. Environment
variables (`BATCH_SIZE`, `RETRAIN_THRESHOLD`) override these when explicitly
set.

```yaml
monitoring:
  batch_size: 25
  retrain_threshold: 200
  final_update_at: 1425
  update_mode: polling
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `batch_size` | int | `50` | Number of new outcome units that triggers a batch update |
| `retrain_threshold` | int | `500` | Number of new outcome units that triggers a full retrain |
| `final_update_at` | positive int or null | `null` | Cumulative outcome-unit milestone that forces one final update and disables later threshold updates |
| `update_mode` | `polling` or `response_barrier` | `polling` | Whether the runner polls in the background or checks synchronously after ingestion |

`retrain_threshold` must be strictly greater than `batch_size`.

This allows different experiments sharing a runner to have different thresholds, and lets you version-control training thresholds alongside the experiment definition.

With `update_mode: response_barrier`, the runner persists a response or
observation batch, checks
the thresholds, performs any required update, and loads the resulting model
while holding the same coordination lock used by assignment. Once an outcome
unit reaches a threshold, no later assignment can use the prior model version.
When `final_update_at` is configured, reaching that cumulative count triggers
an update even if it is not a `batch_size` boundary. Once that update has been
checkpointed, later outcomes do not trigger additional updates.
For observation-stream models, changed values replace existing independently
keyed observations without advancing the outcome-unit count again.
This mode is appropriate when assignment distributions must change at exact
completed-response boundaries. It also adds model-update latency to the
threshold response request. The coordination lock is process-local, so deploy
one runner replica when exact barriers are required.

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
    prior_alpha: 1.0
    prior_beta: 1.0
    outcome_min: 0
    outcome_max: 100
```
