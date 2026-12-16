# Config Schema Reference

An experiment config is a YAML or JSON document validated by
`designate.config.ExperimentConfig` (`designate/src/designate/config/schema.py`).
The runner loads it from the path in [`DESIGNATE_CONFIG`](environment-variables.md);
Python code loads it with `designate.config.load_config(path)` (`.json`,
`.yaml` or `.yml`; YAML needs `pyyaml`, installed by
`designate-core[yaml]`).

Every block rejects keys it does not define, so a misspelled or removed key
(for example `monitoring`, `normalization`, `encoding` or `required`) fails
validation. The feature graph and the model hyperparameters are checked when
the config is loaded, not at the first assignment.

For annotated walkthroughs, see [Configuring Experiments](../use/configuration.md)
and [Feature Graphs](../understand/feature-graph.md).

## Overview

```text
experiment:                 # required
  name: string              # required
  description: string       # default ""

raw_features:               # required: input schema, name -> raw feature
  <name>:
    type: numeric | integer | boolean | categorical | open_categorical | vector
    ...                     # kind-specific fields, see below

transforms:                 # optional: feature graph, transform name -> transform
  <transform>:
    inputs: [name, ...]     # raw features or other transforms, at least one
    steps: [step, ...]      # default []

output: name | [name, ...]  # required when transforms is non-empty

treatments:                 # required
  structure: discrete       # default; factorial and continuous are rejected
  labels: [string, ...]     # at least 2, unique

outcome:                    # optional
  type: binary | continuous | ordinal
  min: float                # not allowed for binary
  max: float                # not allowed for binary

model:                      # required
  type: string              # a registered model name
  hyperparameters: {}       # validated against the model's Params
  seed: int                 # default null

updates:                    # optional
  incremental_every: int    # default 50
  retrain_every: int        # default 500
  final_update_at: int      # default null
  mode: polling | response_barrier   # default polling

balancer:                   # optional, not used by any component
  type: string
  params: {}
```

## `experiment`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | string | required | Experiment name |
| `description` | string | `""` | Free text |

## `raw_features` { #raw-features }

The input schema: one entry per value a participant submits, keyed by the
name used in the request's `features` object. Raw features are only validated
and encoded (each becomes an *input feature*); they are not normalized.
Transformations belong in [`transforms`](#transforms).

A raw feature with a `default` is optional: the default is used when the
participant omits it or sends `null`. A raw feature without a `default` is
required, and a missing value is rejected (`Missing required raw feature: <name>`,
HTTP 422 from the runner). Keys in a submission that are not declared
raw features are ignored for assignment and stored unchanged in `raw_data`.

Fields shared by every kind:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | string | required | `numeric`, `integer`, `boolean`, `categorical`, `open_categorical` or `vector` |
| `description` | string | `""` | Free text |
| `default` | kind-specific | `null` | Value used when the raw feature is missing |

### Kinds

| `type` | Extra fields | Accepted values | Encoded as | Width |
|--------|--------------|-----------------|------------|-------|
| `numeric` | `min`, `max` (float, optional) | Anything `float()` accepts, finite, within `[min, max]` | The float | 1 |
| `integer` | `min`, `max` (float, optional) | A number with no fractional part (`3` or `3.0`), within `[min, max]` | The value as a float | 1 |
| `boolean` | — | `true`, `false`, `0`, `1` | `0.0` / `1.0` | 1 |
| `categorical` | `values` (list of strings, required) | One of `values` (compared as strings) | The index in `values` | 1 |
| `open_categorical` | — | Any value (converted to a string) | A stable 48-bit hash id of the string | 1 |
| `vector` | `dim` (int ≥ 1, required) | A list of exactly `dim` finite numbers | The vector | `dim` |

Load-time checks:

- `numeric` / `integer`: `min` ≤ `max` when both are given. An `integer`
  `default` must be an integer.
- `categorical`: `values` is present, non-empty and unique; a `default` must be
  one of `values`.
- `vector`: a `default` has length `dim`.

### `categorical` vs. `open_categorical`

Neither categorical kind is a number the model can use: each must be the
input of an encoding step before it reaches the model.

- `categorical` is a *closed* vocabulary: every value is listed in `values`,
  and anything else is rejected. It can be encoded by `onehot`, `ordinal` or
  `hash`, and the default graph one-hot encodes it.
- `open_categorical` is an *open* vocabulary: any string is accepted, so the
  set of categories is not known in advance. It can only be encoded by `hash`,
  and the default graph hashes it.

Use `categorical` whenever you can list the values; use `open_categorical`
for identifiers such as cities or referrers whose values you cannot enumerate.

```yaml
raw_features:
  age:      {type: numeric, min: 0, max: 120, default: 30.0}
  visits:   {type: integer, min: 0}
  member:   {type: boolean, default: false}
  country:  {type: categorical, values: [DE, FR, US]}   # closed vocabulary
  city:     {type: open_categorical}                    # open vocabulary
  text_emb: {type: vector, dim: 8}                      # client-supplied embedding
```

## `transforms` and `output` { #transforms }

`transforms` is a directed acyclic graph of named transforms. Each transform
concatenates its `inputs` (raw features or other transforms, in the order
listed) and applies its `steps` in sequence; with no steps the transform is a
plain concatenation. `output` names the transform(s) or raw feature(s) whose
values, concatenated in order, form the output features passed to the model.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `inputs` | list of strings | required (≥ 1) | Raw feature or transform names |
| `steps` | list of steps | `[]` | Transformations applied in order |

A step is a name (`standard`) or a mapping with exactly one key from the step
name to its parameters (`{winsorize: {clip_q: [0.01, 0.99]}}`).

Every transform is evaluated for every participant in dependency order, and
each stateful step learns from its parents' *transformed* values (a `whiten`
transform downstream of a `winsorize` transform learns from winsorized values). Learned state
is constant-memory and is stored with each model version.

```yaml
transforms:
  age_w:      {inputs: [age], steps: [{winsorize: {clip_q: [0.01, 0.99]}}]}
  numeric:    {inputs: [age_w, visits], steps: [standard]}
  country_oh: {inputs: [country], steps: [onehot]}
  city_h:     {inputs: [city], steps: [{hash: {n_features_out: 16}}]}
  x:          {inputs: [numeric, country_oh, city_h, text_emb, member], steps: [whiten]}
output: x
```

### Steps

Numeric steps receive the transform's input width as `n_dim` automatically and
accept the parameters below. Passing `n_dim` or any other unlisted parameter is
rejected.

| Step | onorm class | Parameters | Output |
|------|-------------|------------|--------|
| `standard` | `StandardScaler` | `with_mean` (bool, default `true`), `with_std` (bool, default `true`), `ddof` (int, default `1`) | Running z-score per column; zeros until more than `ddof` observations with `with_std: true` |
| `minmax` | `MinMaxScaler` | — | Scaled to `[0, 1]` by the running min and max; `0` for a constant column |
| `winsorize` | `Winsorizer` | `clip_q` (`[low, high]`, `0 ≤ low ≤ high ≤ 1`, default `[0.01, 0.99]`), `max_centroids` (int, default `1000`) | Values clipped to the running `low` / `high` quantiles |
| `quantile` | `QuantileTransformer` | `max_centroids` (int, default `1000`), `target_distribution` (`uniform` or `normal`, default `uniform`) | Running empirical CDF value, or its standard-normal quantile |
| `whiten` | `MultivariateNormalizer` | `shrinkage` (float in `[0, 1]` or `null`, default `null`) | `L⁻¹(x − μ̂)` with `LLᵀ = (1 − α)Σ̂ + α·(tr Σ̂ / d)·I`; `α = d/(n + d)` when `shrinkage` is `null`, `0` is exact whitening. Zeros before two observations |
| `onehot` | `OneHotEncoder` | — | One column per category in `values` |
| `ordinal` | `OrdinalEncoder` | `scale` (bool, default `false`) | The category index, or `index / (K − 1)` with `scale: true` |
| `hash` | `FeatureHasher` | `n_features_out` (int, default `32`), `seed` (int, default `0`) | Signed feature hashing into `n_features_out` columns |

Encoding rules, all checked at load time:

- A transform with a `categorical` or `open_categorical` input must start with
  an encoding step (`onehot`, `ordinal` or `hash`), and a categorical raw
  feature cannot appear in `output` directly.
- `onehot` and `ordinal` must be the first step of a transform whose single
  input is a `categorical` raw feature.
- `hash` as the first step treats its categorical inputs as categories (each
  value hashes to one signed bucket) and its numeric inputs as values (each
  column hashes to a fixed signed bucket, scaled by the value). As a later
  step, every input is numeric.
- An `open_categorical` raw feature can only be hashed.

### Structural rules

- Transform names must differ from raw feature names.
- Every input must name a raw feature or a transform; cycles are rejected.
- `output` is required when `transforms` is non-empty; each name must be a
  transform or a raw feature.
- The output feature names must be unique (listing a transform and one of its
  inputs, for example, repeats names).

### Default graph

When `transforms` is empty (or omitted), the output features are every raw
feature in declaration order: numeric, integer, boolean and vector raw
features pass through unchanged, a `categorical` is one-hot encoded by a
transform named `<name>_onehot`, and an `open_categorical` is hashed into 32
columns by a transform named `<name>_hash`. Setting `output` without
`transforms` is an error.

### Feature names

The output features form a plain vector; each position has a name, used as the key
in the stored `processed_data` and reported by
`AssignmentService.feature_names`:

| Source | Names |
|--------|-------|
| Width-1 raw feature, elementwise steps (`standard`, `minmax`, `winsorize`, `quantile`, `ordinal`) | The input names, unchanged (`age`) |
| `vector` raw feature | `<name>[i]` (`text_emb[0]`) |
| `onehot` | `<input>=<value>` (`country=DE`) |
| `hash` | `<input>#i` for a single input (`city#0`), `hash#i` for several |
| `whiten` | `<transform>[i]` (`x[0]`) |

`D`, the dimension of the output features, is the number of output names; it
is injected into models that use features automatically.

## `treatments`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `structure` | string | `discrete` | Only `discrete` is accepted by an experiment |
| `labels` | list of strings | required | Arm labels, at least 2, unique, in a fixed order |

```yaml
treatments:
  labels: [control, treatment]
```

Labels are the strings stored in the `treatment` column, returned by the
runner and used as keys of `assignment_probs`. Models that assign pairs
(`double_thompson_sampling`) store `"A,B"` pair labels instead.

## Reserved and unsupported configuration

The schema defines two further treatment structures, but an
`ExperimentConfig` containing either is rejected when it is loaded
(`<structure> treatments are reserved and not yet supported by any model; use structure: discrete`):

```yaml
treatments:
  structure: factorial
  factors: {dosage: [low, high], timing: [morning, evening]}   # each factor >= 2 levels
```

```yaml
treatments:
  structure: continuous
  min: 0.0
  max: 1.0            # min < max
  name: dosage        # default "treatment"
```

Write out a factorial design as discrete labels (`low_morning`,
`low_evening`, ...) and discretize a continuous treatment into arms.

`balancer` is validated but not read by any service, model or runner code
path. `outcome` only checks responses as they are submitted (below); the
response bounds a model rescales with are set in its hyperparameters (for
example `outcome_min` / `outcome_max`).

## `outcome`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | string | required | `binary`, `continuous` or `ordinal` |
| `min` | float | `null` | Lower bound; not allowed for `binary` |
| `max` | float | `null` | Upper bound; not allowed for `binary`; `min` < `max` when both are given |

```yaml
outcome:
  type: continuous
  min: 0
  max: 100
```

When `outcome` is set, every submitted response must be a finite number of that
type: `0` or `1` (or `true`/`false`) for `binary`, and within `min`/`max` when
they are given. An invalid response is rejected (`422` on the runner,
`ValueError` from `Experiment.submit_outcome`) and nothing is stored.
Independently of `outcome`, the model checks the response: outcome models need a
finite number, and `double_thompson_sampling` needs one of the two arms shown or
`"tie"` — so leave `outcome` out for it.

## `model`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | string | required | A name in the model registry: a built-in below, or one added with [`register_model`](../development/custom-models.md#registration) |
| `hyperparameters` | mapping | `{}` | Validated against the model's `Params` class; unknown keys are rejected |
| `seed` | int | `null` | Experiment seed. It keys every assignment (with the participant id) and seeds training; `null` draws one when the initial model is recorded, and every later version keeps it |

Treatment labels, the output-feature dimension `D` and the seed are derived from the
rest of the config. The keys `treatment_labels`, `treatments`, `D` and `seed`
are rejected inside `hyperparameters`.

Hyperparameters are checked at load time, including the checks that involve
the treatment labels (the keys of `treatment_probs`, the length of a `q` list):
loading the config constructs the model once.

### Built-in models

| `type` | Hyperparameters (default) |
|--------|---------------------------|
| `fixed_probability` | `treatment_probs` (mapping label → probability covering every label exactly and summing to 1; `null` = uniform) |
| `thompson_sampling` | `prior_alpha` (1.0), `prior_beta` (1.0), `outcome_min` (0.0), `outcome_max` (1.0) |
| `double_thompson_sampling` | `alpha` (0.5, > 0), `n_mc` (1000, ≥ 1) |
| `bwd` | `delta` (0.05, in (0, 1)), `q` (`null` = uniform; a float in (0, 1) = probability of the second arm, 2 arms only; or a list of one positive weight per arm), `intercept` (true), `phi` (1.0, in [0, 1]), `initial_N` (128, ≥ 1) |
| `linear_thompson_sampling` | `alpha` (1.0, > 0), `lam` (1.0, > 0), `intercept` (true), `outcome_min` (0.0), `outcome_max` (1.0), `n_mc` (1000, ≥ 1) |
| `tsallis_inf` | `outcome_mode` (`reward` or `loss`, default `reward`), `outcome_min` (0.0), `outcome_max` (1.0) |
| `bt_set_disagreement` | `batch_size` (15, ≥ 1, at most the number of pairs), `n_mc` (250, ≥ 1), `ridge_lambda` (0.3, > 0), `exploration_floor` (0.30, > 0), `initial_uniform_tasks` (300, ≥ 0) |
| `pairwise_rank_then_evaluate` | `batch_size` (15; must be `C(selected_count, 2) + selected_count`), `n_mc` (250), `selection_ridge_lambda` (0.3), `exploration_floor` (0.30, > 0), `initial_uniform_tasks` (300), `transition_after_observations` (1425, ≥ 1), `ranking_ridge_lambda` (1.0), `selected_count` (5, ≥ 2), `challenger_count` (5; must equal `selected_count`) |

`bwd` and `linear_thompson_sampling` read the output features; the others
ignore them. `thompson_sampling`, `linear_thompson_sampling` and `tsallis_inf`
rescale responses to `[0, 1]` with `outcome_min` / `outcome_max`, clipping
values outside. `tsallis_inf` importance-weights each response by its logged
assignment probability, which the assignment service always records.
`double_thompson_sampling` assigns a pair of arms (label `"A,B"`) and expects
the response to be the winning label or `"tie"`. `bt_set_disagreement` and
`pairwise_rank_then_evaluate` rank the treatment labels as items: each
participant gets a batch of pairs, and each pair's outcome is an
independently keyed observation (see
[BT Set-Disagreement](../use/models/bt-set-disagreement.md)); they need at
least three labels, reject an `outcome` block and reserve the raw feature name
`assignment_method`. `pairwise_rank_then_evaluate` also requires
`updates.final_update_at` to equal its `transition_after_observations`. See
[Choose a Model](../use/models/index.md) for what each model does.

```yaml
model:
  type: bwd
  hyperparameters:
    q: [1, 1, 2]    # 25% / 25% / 50% for three arms
    phi: 0.9
  seed: 42
```

## `updates`

When the runner updates the model, counted in outcome units: responses, or
stored observations for an observation-stream model (`bt_set_disagreement`
and `pairwise_rank_then_evaluate` count pair outcomes; a revised outcome is
not a new unit). Only models that learn are updated; `fixed_probability`
never is.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `incremental_every` | int ≥ 1 | `50` | Fold the units not yet used by any model version into the current model once this many have accumulated. Models that cannot update incrementally are rebuilt instead. |
| `retrain_every` | int ≥ 1 | `500` | Rebuild the model from every unit once this many have arrived since the last full rebuild (or the initial model). Takes precedence when both are due. |
| `final_update_at` | int ≥ 1 or `null` | `null` | Cumulative milestone: once this many units exist, one update is made even off the regular cadence, and none follows once a version has learned from that many. |
| `mode` | `polling` or `response_barrier` | `polling` | How the runner checks the thresholds (below). |

The two counters are independent: incremental updates do not reset the
`retrain_every` count. In `polling` mode the runner checks them every
[`MONITOR_POLL_INTERVAL`](environment-variables.md#monitor_poll_interval)
seconds.

In `response_barrier` mode there is no background check. The runner stores a
response or observation batch, checks the thresholds, and makes and loads any
due update before the request returns, all while holding the lock that
assignments also take. Once an outcome reaches a threshold, no later
assignment uses the previous model version. If the update itself fails, the
failure is logged, the request still succeeds and the next submission
retries; assignments in between use the previous version. This adds the update's latency to
that one request, and the lock is per process, so run a single runner replica
when exact barriers matter. At startup the runner also makes any update that
is already due (a response stored just before a restart).

```yaml
updates:
  incremental_every: 25
  retrain_every: 1000
```

## `balancer`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | string | required | Free-form |
| `params` | mapping | `{}` | Free-form |

Validated and otherwise ignored (see
[Reserved and unsupported configuration](#reserved-and-unsupported-configuration)).
For covariate-adaptive assignment, use the [`bwd`](#built-in-models) model.

## Complete Examples

### A/B test

```yaml
experiment:
  name: homepage-ab-test

raw_features:
  age: {type: numeric}
  is_premium: {type: boolean, default: false}

treatments:
  labels: [Control, NewDesign]

model:
  type: fixed_probability
  hyperparameters:
    treatment_probs: {Control: 0.5, NewDesign: 0.5}
```

### Adaptive trial with a continuous outcome

```yaml
experiment:
  name: adaptive-clinical-trial
  description: Bayesian adaptive assignment

raw_features:
  age: {type: numeric, min: 18, max: 100}
  severity: {type: categorical, values: [mild, moderate, severe]}

transforms:
  age_s: {inputs: [age], steps: [standard]}
  severity_o: {inputs: [severity], steps: [{ordinal: {scale: true}}]}
output: [age_s, severity_o]

treatments:
  labels: [Placebo, LowDose, HighDose]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: thompson_sampling
  hyperparameters:
    outcome_min: 0
    outcome_max: 100
  seed: 7

updates:
  incremental_every: 20
  retrain_every: 400
```

### Covariate-balanced assignment with a whitened feature vector

```yaml
experiment:
  name: balanced-onboarding

raw_features:
  age: {type: numeric, min: 0, max: 120, default: 30.0}
  visits: {type: integer, min: 0}
  member: {type: boolean, default: false}
  country: {type: categorical, values: [DE, FR, US]}
  city: {type: open_categorical}
  text_emb: {type: vector, dim: 8}

transforms:
  age_w: {inputs: [age], steps: [{winsorize: {clip_q: [0.01, 0.99]}}]}
  numeric: {inputs: [age_w, visits], steps: [standard]}
  country_oh: {inputs: [country], steps: [onehot]}
  city_h: {inputs: [city], steps: [{hash: {n_features_out: 16}}]}
  x: {inputs: [numeric, country_oh, city_h, text_emb, member], steps: [whiten]}
output: x

treatments:
  labels: [control, treatment]

model:
  type: bwd
  hyperparameters:
    phi: 1.0
  seed: 42
```

The output features here have 30 columns named `x[0]` … `x[29]`: 2 numeric, 3
one-hot, 16 hashed, 8 embedding and 1 boolean column, whitened together.
