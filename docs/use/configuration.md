# Experiment Configuration

Designate experiments are defined in YAML or JSON config files. This guide provides complete,
annotated examples for common experiment types.

For the full field-by-field schema, see the [Config Schema Reference](../reference/config-schema.md).

## Config Structure

```yaml
experiment:   # Required — name and description
raw_features: # Required — the input schema: what each participant sends
transforms:   # Optional — the feature graph that turns raw features into output features
output:       # Required with transforms — the feature(s) that form the output features
treatments:   # Required — treatment arm labels (min 2)
model:        # Required — model type, hyperparameters and seed
outcome:      # Optional — response variable type and bounds
updates:      # Optional — when the runner updates the model
balancer:     # Reserved — accepted by the schema but not consumed by any service
```

Unknown keys are rejected at every level, so a misspelled field fails when the config is loaded.

### Values derived from the config

The model is built from the whole config:

- the arms come from `treatments.labels`,
- the dimension `D` of the output features, used by BWD and Linear Thompson Sampling, is the width
  of `output`,
- the random seed is `model.seed`.

`model.hyperparameters` holds only the model's own parameters. It is validated against the model's
parameter class when the config is loaded, and a config that repeats `treatment_labels`,
`treatments`, `D` or `seed` there is rejected.

`outcome` records the response type and bounds, and every submitted response is checked against it:
a response of the wrong type or outside `min`/`max` is rejected (HTTP 422 from the runner,
`ValueError` from the Python API). It does not configure the model: models that rescale outcomes
take their bounds from their own `outcome_min`/`outcome_max` hyperparameters.

### Raw features and transforms

`raw_features` declares types, bounds, vocabularies and defaults; it does not transform anything.
A raw feature with a `default` is optional, and one without is required.

```yaml
raw_features:
  age:      {type: numeric, min: 18, max: 85}
  visits:   {type: integer, min: 0, default: 0}
  member:   {type: boolean, default: false}
  device:   {type: categorical, values: [mobile, desktop, tablet]}
  referrer: {type: open_categorical}         # vocabulary not known in advance
  emb:      {type: vector, dim: 16}          # client-supplied embedding
```

A `categorical` must list its `values`; it can be encoded by `onehot`, `ordinal` or `hash`. An
`open_categorical` accepts any string and can only be encoded by `hash`.

Normalization and encoding are steps of the feature graph under `transforms`. Without a
`transforms` block, numeric, integer, boolean and vector raw features pass through unchanged,
`categorical` raw features are one-hot encoded and `open_categorical` ones are hashed to 32
columns. See [Feature Graphs](../understand/feature-graph.md) for the full syntax and
[Choose a Normalization](choose-normalization.md) for choosing steps.

### Updates

The runner checks `updates` every `MONITOR_POLL_INTERVAL` seconds. Both thresholds count responses:

```yaml
updates:
  incremental_every: 50   # default 50
  retrain_every: 500      # default 500
```

- A **full retrain** rebuilds the model from every relevant participant once `retrain_every`
  responses have arrived since the last full rebuild (or since the initial model).
- Otherwise an **incremental update** folds in the responses that no model version has used yet,
  once there are `incremental_every` of them. Models that cannot update incrementally are rebuilt
  instead.

Each version records which responses it used first (`participants.trained_version`), so an
incremental update applies every response exactly once, including responses that arrive while an
update is running. Fixed Probability never updates. The Python `Experiment` API has no monitor;
call `train()` yourself.

---

## Example 1: Simple A/B Test

The simplest possible experiment: two groups, equal probability, no adaptation.

```yaml
experiment:
  name: homepage-ab-test
  description: "Test whether the new homepage design improves conversion"

raw_features:
  age:
    type: numeric
  device:
    type: categorical
    values: [mobile, desktop, tablet]

treatments:
  labels: [control, new_design]

outcome:
  type: binary  # converted or not

model:
  type: fixed_probability
```

**Behavior:** Every participant gets `control` or `new_design` with probability 1/2, regardless of
features or outcomes. The model never adapts. This is a standard randomized controlled trial.
The raw features are validated and stored with each participant but do not affect assignment.

**When to use:** You want an unbiased treatment-effect estimate under known, constant assignment
probabilities, and minimizing regret during the experiment is not a goal.

---

## Example 2: Multi-Arm Bandit with Thompson Sampling

Adaptive assignment that shifts probability toward better-performing treatments as outcomes
accumulate.

```yaml
experiment:
  name: pricing-optimization
  description: "Find the best price point via adaptive assignment"

raw_features:
  user_segment:
    type: categorical
    values: [free, basic, premium]
  account_age_days:
    type: integer
    min: 0

treatments:
  labels: [price_9, price_19, price_29, price_49]

outcome:
  type: continuous
  min: 0
  max: 100  # conversion rate as percentage

model:
  type: thompson_sampling
  hyperparameters:
    prior_alpha: 1.0   # Uniform Beta(1,1) prior — no initial bias
    prior_beta: 1.0
    outcome_min: 0     # Outcomes are rescaled to [0, 1] with these bounds
    outcome_max: 100
  seed: 42             # Reproducible sampling

updates:
  incremental_every: 25
  retrain_every: 1000
```

**Behavior:** Starts with roughly equal assignment across all four prices. Every 25 responses the
runner folds the new responses into the Beta posteriors, shifting probability toward prices with
better outcomes. Every 1000 responses it rebuilds the posteriors from all responses. `model.seed`
makes treatment selection reproducible.

**When to use:** You want to minimize regret during the experiment, and quickly identifying the
best option matters more than perfectly balanced groups.

---

## Example 3: Covariate-Adaptive Design with BWD

Uses the Balancing Walk Design to maintain covariate balance across treatment arms, on raw features
normalized by a feature graph.

```yaml
experiment:
  name: clinical-trial-phase2
  description: "Covariate-balanced adaptive trial with normalized features"

raw_features:
  age:
    type: numeric
    min: 18
    max: 85
  bmi:
    type: numeric
  severity_score:
    type: integer
    min: 0
    max: 10
  sex:
    type: categorical
    values: [M, F]

transforms:
  age_z:
    inputs: [age]
    steps: [standard]                              # Welford's online z-score
  bmi_w:
    inputs: [bmi]
    steps: [{winsorize: {clip_q: [0.01, 0.99]}}, standard]  # clip outliers, then z-score
  severity_mm:
    inputs: [severity_score]
    steps: [minmax]                                # scale to [0, 1]
  sex_oh:
    inputs: [sex]
    steps: [onehot]

output: [age_z, bmi_w, severity_mm, sex_oh]

treatments:
  labels: [placebo, treatment]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: bwd
  hyperparameters:
    delta: 0.05   # Failure-probability bound
    q: 0.5        # Probability of the second arm (treatment)
```

The output features have five columns, `age`, `bmi`, `severity_score`, `sex=M` and `sex=F`, so BWD is
built with `D = 5`. To check the width and names for your own config:

```python
from designate.config import load_config
from designate.preprocessing import Preprocessor

pre = Preprocessor(load_config("experiment.yaml"))
print(len(pre.feature_names), pre.feature_names)
```

**Behavior:** Each participant's raw features update the feature graph's running statistics and are
then transformed (z-score for age, winsorization then z-score for BMI, min-max for severity, one-hot
for sex). BWD uses the output features to choose assignments that keep the arms balanced. The
feature graph stores only running statistics, never raw feature values.

**When to use:** You need balanced covariate distributions across arms (common in clinical trials),
especially with continuous raw features that vary in scale.

---

## Example 4: Pairwise Comparisons with Double Thompson Sampling

Each participant is shown two arms and reports which one they prefer.

```yaml
experiment:
  name: recommendation-duel
  description: "Dueling bandits to find the best recommendation algorithm"

raw_features:
  session_count:
    type: integer
    min: 0

treatments:
  labels: [algo_collaborative, algo_content, algo_hybrid]

model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5   # Confidence-bound scale — higher = wider bounds, more exploration
    n_mc: 1000   # Monte Carlo draws for pair probabilities
  seed: 42
```

**Behavior:** Every assignment is a pair of distinct arms, returned as one label such as
`"algo_collaborative,algo_hybrid"` (arms in `treatments.labels` order). The response is the label
of the preferred arm, or `"tie"`. DTS keeps pairwise win counts and chooses the next pair by
confidence bounds and Thompson sampling. The logged `assignment_probs` are probabilities over
pairs.

```bash
curl -X POST http://localhost:8000/submit-response \
  -H "Content-Type: application/json" \
  -d '{"participant_id": "user-001", "response": "algo_hybrid"}'
```

A response that is neither arm of the pair nor `"tie"` is rejected when it is submitted (`422` on
the runner, `ValueError` from `Experiment.submit_outcome`), and nothing is stored. Leave out the
`outcome` block for this model: its responses are arm labels, not numbers.

**When to use:** Participants can compare alternatives side by side but cannot score them on an
absolute scale. See [Double Thompson Sampling](models/double-thompson-sampling.md).

---

## Weighted Assignment

For fixed-probability models, you can specify unequal assignment weights. The keys of
`treatment_probs` must be exactly `treatments.labels`, or the model raises `ValueError` when it is
built:

```yaml
treatments:
  labels: [control, treatment_a, treatment_b]

model:
  type: fixed_probability
  hyperparameters:
    treatment_probs:
      control: 0.5
      treatment_a: 0.25
      treatment_b: 0.25
```

This assigns 50% to control and 25% to each treatment arm.
