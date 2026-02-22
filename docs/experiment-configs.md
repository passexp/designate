# Experiment Configuration Guide

Designate experiments are defined in YAML or JSON config files. This guide provides complete, annotated examples for common experiment types.

For the full schema reference, see the [config reference](https://github.com/passexp/designate/blob/main/runner/docs/experiment-config.md).

## Config Structure

Every config has four required sections and two optional ones:

```yaml
experiment:       # Required — name and description
covariates:       # Required — participant features
treatments:       # Required — treatment arm labels (min 2)
model:            # Required — assignment model type and hyperparameters
outcome:          # Optional — response variable type and bounds
balancer:         # Optional — covariate-adaptive balancing
```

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
  # No hyperparameters needed — defaults to equal probability
```

**Behavior:** Every participant gets `control` or `new_design` with 50/50 probability, regardless of covariates or outcomes. The model never adapts. This is a standard randomized controlled trial.

**When to use:** You want a clean, unbiased estimate of the treatment effect and don't need to minimize regret during the experiment.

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

balancer:
  type: bwd
  params:
    delta: 0.05  # Imbalance tolerance
    q: 0.5       # Target assignment probability
```

**Behavior:** Incoming covariates are normalized incrementally (z-score for age, winsorization for BMI, min-max for severity). The BWD algorithm uses normalized covariates to make assignment decisions that maintain multivariate balance across treatment arms. No raw covariate data is stored in the normalizers — only running statistics.

**When to use:** You need balanced covariate distributions across arms (common in clinical trials), especially with continuous covariates that vary in scale.

**Normalization methods:**

| Method | Algorithm | Best For |
|--------|-----------|----------|
| `standard` | Welford's online mean/variance | General-purpose z-scoring |
| `minmax` | Running min/max tracking | Bounded variables with known range |
| `winsorize` | TDigest quantile clipping | Variables with outliers |
| `quantile` | TDigest + inverse CDF | Heavy-tailed or skewed distributions |

---

## Example 4: Dueling Bandits with Double Thompson Sampling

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

**Behavior:** DTS maintains pairwise win/loss statistics between all treatment pairs. In each round, it selects a "champion" based on upper confidence bounds, then selects a "challenger" based on the probability of beating the champion (estimated via Monte Carlo Thompson samples). This two-phase approach is effective when outcomes are relative rather than absolute.

**When to use:** You're comparing alternatives where the outcome is naturally a preference or ranking rather than an absolute score.

---

## Weighted Assignment

For fixed-probability models, you can specify unequal assignment weights:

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
