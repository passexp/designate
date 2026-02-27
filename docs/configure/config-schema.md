# Config Schema Reference

The experiment config defines your experimental design: covariates, treatments, model, and balancer. It is loaded from a YAML or JSON file specified by `DESIGNATE_CONFIG`.

For annotated examples, see the [Experiment Configuration](experiments.md) guide.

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
  labels: [string, ...]    # required, min 2

outcome:                   # optional
  type: binary | continuous | ordinal
  min: float               # optional, not allowed for binary
  max: float               # optional, not allowed for binary

model:
  type: string             # required
  hyperparameters: {}      # optional, type-dependent

balancer:                  # optional
  type: string
  params: {}
```

## Covariates

Each covariate has a name (the dict key) and a type that determines which validation and preprocessing options are available.

### Types

| Type | Description | Validation | Normalization | Encoding |
|------|-------------|-----------|---------------|----------|
| `numeric` | Continuous float | `min`, `max` | Yes | No |
| `integer` | Discrete int | `min`, `max` | Yes | No |
| `categorical` | Finite set of strings | `allowed_values` | No | `onehot`, `ordinal` |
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

`encoding` requires `allowed_values` to be present. Options:
- `onehot` — one-hot encode into binary columns
- `ordinal` — integer encode in order of `allowed_values`

### Normalization

Available for `numeric` and `integer` covariates only. All normalizers update incrementally with constant memory. See [Normalization](../design/normalization.md) for details on each method.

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

## Treatments

```yaml
treatments:
  labels: ["Control", "Treatment"]
```

At least two labels are required. Labels are strings used throughout the system to identify treatment arms.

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

## Balancer

Optional. Adds covariate-adaptive assignment balancing on top of the model's probabilities.

```yaml
balancer:
  type: bwd
  params:
    delta: 0.05
    q: 0.5
```

| Type | Description |
|------|-------------|
| `bwd` | Balancing Walk Design (binary treatments) |
| `bwd_random` | BWD with randomized tie-breaking |
| `multi_bwd` | Multi-arm BWD for k > 2 treatments |
| `online` | Auto-expanding wrapper for streaming settings |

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

balancer:
  type: multi_bwd
```
