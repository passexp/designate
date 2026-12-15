# Feature Graphs

A feature graph turns a participant's raw covariates into the vector the assignment model sees. It
is a directed acyclic graph of named nodes. Each node concatenates its inputs, which can be
covariates or other nodes, and applies a list of transformation steps. The config's `output` names
the node or nodes that form the model input.

The `covariates` block declares only what the client sends: each covariate's type, bounds,
vocabulary and default. All transformation happens in `features`.

## A Complete Example

This graph winsorizes each numeric covariate, one-hot encodes a closed-vocabulary categorical,
hashes an open-vocabulary one, and joins them with a client-supplied text embedding before
whitening the result:

```yaml
experiment:
  name: onboarding-flow

covariates:
  age:      {type: numeric, min: 0, max: 120}
  income:   {type: numeric, min: 0}
  visits:   {type: integer, min: 0, default: 0}
  member:   {type: boolean, default: false}
  country:  {type: categorical, values: [DE, FR, US]}   # closed vocabulary
  city:     {type: categorical}                         # open vocabulary
  text_emb: {type: vector, dim: 4}                      # embedding computed by the client

features:
  age_w:      {inputs: [age],     steps: [{winsorize: {clip_q: [0.01, 0.99]}}]}
  income_w:   {inputs: [income],  steps: [{winsorize: {clip_q: [0.01, 0.99]}}]}
  visits_w:   {inputs: [visits],  steps: [{winsorize: {clip_q: [0.0, 0.99]}}]}
  country_oh: {inputs: [country], steps: [onehot]}
  city_h:     {inputs: [city],    steps: [{hash: {n_features_out: 8}}]}
  x:
    inputs: [age_w, income_w, visits_w, member, country_oh, city_h, text_emb]
    steps: [whiten]

output: x

treatments:
  labels: [control, treatment]

model:
  type: bwd
  seed: 7
```

The graph evaluates like this for each participant:

```mermaid
graph LR
  age --> age_w
  income --> income_w
  visits --> visits_w
  country --> country_oh
  city --> city_h
  age_w --> x
  income_w --> x
  visits_w --> x
  member --> x
  country_oh --> x
  city_h --> x
  text_emb --> x
```

The model input `x` has 19 columns: three winsorized numerics, `member`, three one-hot columns,
eight hash buckets and four embedding dimensions, all whitened together. BWD receives `D = 19`
automatically. Do not put `D` in `model.hyperparameters`; the config is rejected if you do.

A participant request for this experiment looks like this:

```json
{
  "participant_id": "user-001",
  "covariates": {
    "age": 34,
    "income": 52000,
    "country": "FR",
    "city": "Lyon",
    "text_emb": [0.12, -0.40, 0.05, 0.31]
  }
}
```

`visits` and `member` are omitted and take their defaults.

## Covariates

| Type | Fields | Encoded as |
|------|--------|------------|
| `numeric` | `min`, `max`, `default` | one float |
| `integer` | `min`, `max`, `default` | one float; non-integer values are rejected |
| `boolean` | `default` | `0.0` or `1.0` |
| `categorical` | `values`, `default` | with `values`: the value's index; without: a stable hash id |
| `vector` | `dim` (required), `default` | `dim` floats |

Every type also accepts `description`. A covariate with a `default` is optional; without one it is
required. Values outside `min`/`max`, categories not in `values`, vectors of the wrong length and
non-finite numbers are rejected when the participant is assigned (HTTP 422 from the runner,
`ValueError` from the Python API). Unknown keys, including the old `normalization`, `encoding`,
`hashing`, `validation` and `required`, are rejected when the config is loaded.

## Nodes and Steps

A node has `inputs` (at least one) and `steps` (possibly empty). Inputs are concatenated in the
order listed. A node with no steps is a plain concatenation.

A step is either a name or a one-key mapping from the name to its parameters:

```yaml
features:
  age_z:    {inputs: [age],    steps: [standard]}      # name only
  income_z: {inputs: [income], steps: [{winsorize: {clip_q: [0.05, 0.95]}}, standard]}
output: [age_z, income_z]
```

`income_z` winsorizes with parameters, then z-scores the clipped values.

Steps within a node run in order, each on the previous step's output.

| Step | Transform | Parameters (defaults) | Output width |
|------|-----------|----------------------|--------------|
| `standard` | Online z-score (Welford) | `with_mean` (true), `with_std` (true), `ddof` (1) | same |
| `minmax` | Scale to [0, 1] by running min and max | — | same |
| `winsorize` | Clip at running quantiles (TDigest) | `clip_q` ([0.01, 0.99]), `max_centroids` (1000) | same |
| `quantile` | Map to the running marginal CDF (TDigest) | `max_centroids` (1000), `target_distribution` (`uniform` or `normal`) | same |
| `whiten` | Online decorrelation with adaptive shrinkage | `shrinkage` (adaptive) | same |
| `onehot` | One column per category | — | number of `values` |
| `ordinal` | Category index | `scale` (false; true maps to [0, 1]) | 1 |
| `hash` | Signed hashing trick | `n_features_out` (32), `seed` (0) | `n_features_out` |

The default `clip_q` of `[0.01, 0.99]` clips at the running 1st and 99th percentiles. `[0, 1]`
clips at the running minimum and maximum, which leaves every value seen so far unchanged.

`whiten` computes $z = L^{-1}(x - \hat\mu)$ with $LL^\top = (1-\alpha)\hat\Sigma + \alpha \bar{s} I$,
where $\bar{s} = \operatorname{tr}\hat\Sigma / d$ and, by default, $\alpha = d/(n+d)$. The shrinkage
keeps the transform defined while there are fewer observations than dimensions and when inputs are
collinear, as the columns of a one-hot block are. It vanishes as $n$ grows. `shrinkage: 0.0` gives
exact whitening and fails on a singular covariance. Before two observations, `whiten` returns zeros.

Every step keeps constant memory: running moments, quantile sketches or a covariance matrix, never
the observations themselves.

### Categorical covariates

A categorical covariate must be the input of an encoding step before anything else touches it:

- `onehot` and `ordinal` need a covariate with `values`, and it must be the node's only input.
- `hash` accepts categoricals with or without `values`. It is the only encoding for
  open-vocabulary categoricals.
- The encoding step must be the node's first step.

Give each categorical its own encoding node, as in the example above, and combine the encoded nodes
downstream.

## How Nodes Learn

Nodes are evaluated parents first. Each stateful step is updated with its parents' **transformed**
values, not the raw covariates. In the example, `x` learns its mean and covariance from winsorized
numerics, one-hot columns and hash buckets. The same rule applies between steps inside a node.

Statistics update on every assignment: the participant's values update each step, then pass through
it with the updated statistics. `Experiment.predict()` and the service's `predict()` transform
without updating.

The graph's learned state is stored with every model version (`model_versions.preprocessor`) and
when the runner shuts down. On startup the runner restores the state stored with the latest version,
and model reloads afterwards leave the in-memory statistics untouched.

## Feature Names

Each output column has a name, and the stored `processed_data` of every participant maps these names
to values.

| Source | Names |
|--------|-------|
| Scalar covariate, or elementwise step (`standard`, `minmax`, `winsorize`, `quantile`, `ordinal`) | the input names, unchanged: `age` |
| Vector covariate | `text_emb[0]`, `text_emb[1]`, ... |
| `onehot` | `country=DE`, `country=FR`, ... |
| `hash` with one input | `city#0`, `city#1`, ...; with several inputs, `hash#0`, ... |
| `whiten` | `<node>[i]`: `x[0]`, `x[1]`, ... |

Output names must be unique, so an input cannot appear twice in the output.

To list them for a config:

```python
from designate.config import load_config
from designate.preprocessing import Preprocessor

pre = Preprocessor(load_config("experiment.yaml"))
print(len(pre.feature_names))  # the model's D
print(pre.feature_names)
```

For the example above this prints `19` and `['x[0]', ..., 'x[18]']`. With `output` set to
`[age_w, income_w, visits_w, member, country_oh, city_h, text_emb]` instead, and no `whiten`
node, the names are `age`, `income`, `visits`, `member`, `country=DE`, `country=FR`,
`country=US`, `city#0` to `city#7` and `text_emb[0]` to `text_emb[3]`.

## The Default Graph

Without a `features` block, and without `output`, the graph:

- passes `numeric`, `integer`, `boolean` and `vector` covariates through unchanged,
- one-hot encodes each categorical with `values`, in a node named `<name>_onehot`,
- hashes each categorical without `values` to 32 columns, in a node named `<name>_hash`,

and outputs them in covariate order. Nothing is normalized. Covariate-dependent models (BWD,
Linear Thompson Sampling) see raw scales, so declare a feature graph for them.

`output` is required whenever `features` is present.

## Validation at Load Time

The whole graph is built when the config is loaded, so structural mistakes fail before the first
participant arrives. `load_config` and `ExperimentConfig.model_validate` raise a pydantic
`ValidationError` naming the problem, and the runner does not start.

| Mistake | Message |
|---------|---------|
| Input that is neither a covariate nor a node | `'x' references unknown input or node 'agee'` |
| `output` naming something unknown | `Output 'y' is not an input or node` |
| Cycle | `Graph has a cycle: age_w -> x -> age_w` |
| Node named like a covariate | `Names used for both inputs and nodes: ['age']; rename the feature nodes` |
| Categorical input whose node does not start with an encoding step | `Feature 'x': categorical inputs must be encoded by a first step of onehot, ordinal or hash` |
| Raw categorical in `output` | `Categorical covariate 'country' must be encoded (onehot, ordinal or hash) first` |
| `onehot` or `ordinal` on an open vocabulary, or with several inputs | ``Feature 'city_h': onehot must be the first step of a node whose single input is a categorical covariate with `values` `` |
| Unknown step parameter | `Feature 'age_w': invalid parameters for step winsorize: ...` |
| Invalid parameter value | the step's own message, e.g. `clip_q must satisfy 0 <= low <= high <= 1, got [0.9, 0.1]` |
| Step mapping with two keys | `A step mapping must have exactly one key, got [...]` |
| Repeated output columns | `Output feature names are not unique: [...]` |
| `features` without `output` | `` `output` must name the feature node(s) that form the model input `` |

A saved preprocessor state is also checked against the graph: loading state whose feature names
differ from the config's raises `ValueError`.

## Python API

The Python API takes the same nodes as `Feature` objects:

```python
from designate import (
    BWD, Boolean, Categorical, DiscreteTreatments, Experiment, Feature, Numeric, Vector,
)

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "treatment"]),
    covariates={
        "age": Numeric(min=0, max=120),
        "member": Boolean(default=False),
        "country": Categorical(values=["DE", "FR", "US"]),
        "city": Categorical(),
        "text_emb": Vector(dim=4),
    },
    features={
        "age_w": Feature(inputs=["age"], steps=[{"winsorize": {"clip_q": [0.01, 0.99]}}]),
        "country_oh": Feature(inputs=["country"], steps=["onehot"]),
        "city_h": Feature(inputs=["city"], steps=[{"hash": {"n_features_out": 8}}]),
        "x": Feature(
            inputs=["age_w", "member", "country_oh", "city_h", "text_emb"],
            steps=["whiten"],
        ),
    },
    output="x",
    model=BWD(),
    seed=7,
)

result = exp.assign(
    "user-001",
    {"age": 34, "country": "FR", "city": "Lyon", "text_emb": [0.12, -0.40, 0.05, 0.31]},
)
print(result.to_label())
```

## Using onorm Directly

The graph is an [`onorm.Graph`](../reference/onorm-api.md), usable without designate. Inputs are
named float vectors; categoricals arrive as indices.

```python
import numpy as np
from onorm import Graph, MultivariateNormalizer, Node, OneHotEncoder, Winsorizer

g = Graph(
    inputs={"age": 1, "country": 1, "emb": 4},
    nodes={
        "age_w": Node(["age"], Winsorizer(n_dim=1, clip_q=(0.01, 0.99))),
        "country_oh": Node(["country"], OneHotEncoder(n_categories=3)),
        "x": Node(["age_w", "country_oh", "emb"], MultivariateNormalizer(n_dim=8)),
    },
    output="x",
)
z = g.partial_fit_transform({"age": np.array([31.0]), "country": np.array([2.0]), "emb": np.zeros(4)})
state = g.to_dict()            # JSON-compatible structure and learned state
restored = Graph.from_dict(state)
```

Constructing a `Graph` checks names, references, cycles and each transform's `n_dim` against its
inputs' combined width.
