# Experiment Configuration

Designate experiments are defined in YAML or JSON config files. This guide provides complete, annotated examples for common experiment types.

For the full field-by-field schema, see the [Config Schema Reference](../reference/config-schema.md).

!!! important "Model hyperparameters must repeat the treatment labels"

    The runtime builds the model from `model.hyperparameters` alone — see
    `ModelUpdateService` in
    [`model_update.py`](https://github.com/passexp/designate/blob/main/designate/src/designate/services/model_update.py).
    It does **not** read `treatments.labels` or the covariate list when constructing the model.

    Every example below therefore repeats the treatment labels inside `hyperparameters`, and models
    that take a covariate dimension repeat that too. If you omit them, the model falls back to its
    own defaults: `fixed_probability` silently assigns the built-in labels
    `["Control", "Treatment1", "Treatment2"]`, and the adaptive models either raise at construction
    or fail at assignment time.

    The Python [`Experiment`](../getting-started.md) API does derive these values from the
    experiment definition. This duplication requirement applies to the YAML/JSON config path only.

## Config Structure

Every config has four required sections and two optional ones:

```yaml
experiment:       # Required — name and description
covariates:       # Required — participant features
treatments:       # Required — treatment arm labels (min 2)
model:            # Required — assignment model type and hyperparameters
outcome:          # Optional — response variable type and bounds
balancer:         # Reserved — accepted by the schema but not consumed by any service
```

The `balancer` block is validated but never read at runtime. See
[Reserved configuration](../reference/config-schema.md#reserved-and-unsupported-configuration).

---

## Example 1: Simple A/B Test

The simplest possible experiment — two groups, equal probability, no adaptation.

```yaml
experiment:
  name: homepage-ab-test
  description: "Test whether the new homepage design improves conversion"

covariates:
  age:
    type: numeric
  device:
    type: categorical
    validation:
      allowed_values: ["mobile", "desktop", "tablet"]

treatments:
  labels: ["control", "new_design"]

outcome:
  type: binary  # converted or not

model:
  type: fixed_probability
  hyperparameters:
    treatments: ["control", "new_design"]  # Required — not derived from treatments.labels
```

**Behavior:** Every participant gets `control` or `new_design` with 50/50 probability, regardless of covariates or outcomes. The model never adapts. This is a standard randomized controlled trial.

Omitting `hyperparameters.treatments` does not produce a 50/50 split over these two labels. It
produces a uniform split over `Control`, `Treatment1`, and `Treatment2`, and the experiment's own
`treatments.labels` are never assigned.

**When to use:** You want an unbiased treatment-effect estimate under known, constant assignment
probabilities, and minimizing regret during the experiment is not a goal.

---

## Example 2: Multi-Arm Bandit with Thompson Sampling

Adaptive assignment that shifts probability toward better-performing treatments as outcomes accumulate.

```yaml
experiment:
  name: pricing-optimization
  description: "Find the best price point via adaptive assignment"

covariates:
  user_segment:
    type: categorical
    required: true
    validation:
      allowed_values: ["free", "basic", "premium"]
  account_age_days:
    type: integer
    validation:
      min: 0

treatments:
  labels: ["price_9", "price_19", "price_29", "price_49"]

outcome:
  type: continuous
  min: 0
  max: 100  # conversion rate as percentage

model:
  type: thompson_sampling
  hyperparameters:
    treatment_labels: ["price_9", "price_19", "price_29", "price_49"]  # Must match treatments.labels
    prior_alpha: 1.0       # Uniform Beta(1,1) prior — no initial bias
    prior_beta: 1.0
    outcome_min: 0         # Outcomes are rescaled to [0,1] internally
    outcome_max: 100
    seed: 42               # Reproducible sampling
```

**Behavior:** Starts with roughly equal assignment across all four prices. As participant responses arrive, the model updates Beta posteriors per arm and shifts probability toward prices with better outcomes. The `seed` ensures reproducible treatment selection.

**When to use:** You want to minimize regret during the experiment — quickly identifying the best option matters more than perfectly balanced groups.

---

## Example 3: Covariate-Adaptive Design with BWD

Uses the Balancing Walk Design to maintain covariate balance across treatment arms while normalizing covariates with onorm.

```yaml
experiment:
  name: clinical-trial-phase2
  description: "Covariate-balanced adaptive trial with normalized features"

covariates:
  age:
    type: numeric
    required: true
    validation:
      min: 18
      max: 85
    normalization:
      method: standard  # Welford's online z-score normalization
  bmi:
    type: numeric
    required: true
    normalization:
      method: winsorize  # Clip outliers via TDigest quantiles
  severity_score:
    type: integer
    required: true
    validation:
      min: 0
      max: 10
    normalization:
      method: minmax  # Scale to [0, 1]
  sex:
    type: categorical
    validation:
      allowed_values: ["M", "F"]
    encoding: onehot

treatments:
  labels: ["placebo", "treatment"]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: bwd
  hyperparameters:
    treatment_labels: ["placebo", "treatment"]  # Required
    D: 5         # Required — processed feature count, before the intercept column
    delta: 0.05  # Imbalance tolerance
    q: 0.5       # Target assignment probability
```

`D` counts **processed** features, not config covariates. One-hot categoricals expand to one column
per allowed value, so the four covariates above become five features:
`age`, `bmi`, `severity_score`, `sex_M`, `sex_F`. Hashed categoricals contribute
`hashing.n_features_out` columns. Do not include the intercept — `BWDModel` adds that itself when
`intercept: true`.

To confirm the count for your own config:

```python
from designate.config.loader import load_config
from designate.preprocessing import get_feature_order

print(len(get_feature_order(load_config("experiment.yaml"))))
```

**Behavior:** Incoming covariates are normalized incrementally (z-score for age, winsorization for BMI, min-max for severity). The BWD algorithm uses normalized covariates to make assignment decisions that maintain multivariate balance across treatment arms. No raw covariate data is stored in the normalizers — only running statistics.

**When to use:** You need balanced covariate distributions across arms (common in clinical trials), especially with continuous covariates that vary in scale.

---

## Example 4: Double Thompson Sampling (experimental)

!!! danger "Not usable through the YAML config path"

    `DoubleThompsonSamplingModel.__init__` accepts only `alpha`, `n_mc`, and `seed`. There is no
    hyperparameter that carries treatment labels, so a model built from config alone starts with an
    empty arm set and cannot assign any of the labels in `treatments.labels`. DTS only acquires arms
    from `train()`, which reads them off historical treatment data.

    DTS also expects pairwise preference feedback, which the service does not collect — see
    [Double Thompson Sampling](models/double-thompson-sampling.md) for the full gap between the
    implementation and the published method. The example below is kept for reference. Do not use it
    for a live experiment.

Pairwise comparison model that explores through confidence bounds and exploits through Thompson sampling.

```yaml
experiment:
  name: recommendation-duel
  description: "Dueling bandits to find the best recommendation algorithm"

covariates:
  user_id:
    type: categorical
  session_count:
    type: integer
    validation:
      min: 0
    normalization:
      method: standard

treatments:
  labels: ["algo_collaborative", "algo_content", "algo_hybrid"]

outcome:
  type: continuous
  min: 0
  max: 1  # click-through rate

model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5    # Confidence parameter — lower = more exploration
    n_mc: 1000    # Monte Carlo samples for probability estimation
    seed: 42
```

**Behavior:** DTS maintains pairwise win/loss statistics between all treatment pairs. In each round it
selects a champion by upper confidence bound, then a challenger by the Monte Carlo probability of
beating the champion.

In Designate, `train()` derives the arm set from observed treatments and forms comparisons by pairing
**adjacent rows** of the training data — participants who happen to be next to each other in
assignment order, not participants who were shown a duel. `partial_fit` likewise synthesizes a
comparison from consecutive responses.

**When to use:** Not in production. See the warning above.

---

## Weighted Assignment

For fixed-probability models, you can specify unequal assignment weights. `treatments` and the keys of
`treatment_probs` must be identical sets, or construction raises `ValueError`:

```yaml
model:
  type: fixed_probability
  hyperparameters:
    treatments: ["control", "treatment_a", "treatment_b"]
    treatment_probs:
      control: 0.5
      treatment_a: 0.25
      treatment_b: 0.25
```

This assigns 50% to control and 25% to each treatment arm.
