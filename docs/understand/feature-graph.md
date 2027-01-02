# Feature Graphs

A feature graph turns the raw data you provide into the numeric vector that assignment models can
see. It is structured as a directed acyclic graph of the computations to perform, and has three
components, each declared in its own block of the experiment config:

1. **Inputs** (`raw_features:`). What you know about your input data before it arrives: these
   invariants are enforced when the data is encoded. For instance, a value may be continuous with
   a minimum of 0 and a maximum of 100, or a string may take one of a list of values that you can
   give in advance. Each raw feature is validated and encoded as an **input feature**: a short
   vector of floats.
2. **Transformations** (`transforms:`). The transformations to apply. Each transform node has a
   name, a list of inputs and an ordered list of steps. Its inputs can be raw features (as declared
   above) or earlier transforms, which uses their output. Every node of the graph produces a
   **feature**.
3. **Outputs** (`output:`). The features passed out to the assignment model, concatenated into the
   **output features**. Because the input encodings and the transforms are declared up front,
   properties of the output can be reasoned about before any data arrives: its dimension and the
   name of every column are known when the config is loaded, and bounds such as an $L_1$ norm
   bound follow from the declared input ranges and steps.

In short: a client sends **raw features**, which are encoded as **input features**, which the
graph's transforms turn into **features**, of which `output` selects the **output features**.

## A Complete Example

The best way to get a sense for how this system works is to see an example configuration. In this
example, each numeric raw feature is winsorized, there's a closed-vocabulary categorical variable
and an open-vocabulary one, which is encoded using the
[hashing trick](https://en.wikipedia.org/wiki/Feature_hashing). These features are joined with a
client-supplied text embedding, and then the resulting vector is
[whitened](https://en.wikipedia.org/wiki/Whitening_transformation).

```yaml
experiment:
  name: onboarding-flow

raw_features:
  age:      {type: numeric, min: 0, max: 120}
  income:   {type: numeric, min: 0}
  visits:   {type: integer, min: 0, default: 0}
  member:   {type: boolean, default: false}
  country:  {type: categorical, values: [DE, FR, US]}   # closed vocabulary
  city:     {type: open_categorical}                    # open vocabulary
  text_emb: {type: vector, dim: 4}                      # embedding computed by the client

transforms:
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
  age([age]) --> age_w
  income([income]) --> income_w
  visits([visits]) --> visits_w
  country([country]) --> country_oh
  city([city]) --> city_h
  age_w --> x
  income_w --> x
  visits_w --> x
  member([member]) --> x
  country_oh --> x
  city_h --> x
  text_emb([text_emb]) --> x
  x --> out[/"output features"/]
```

The output features have dimension 19: three winsorized numerics, `member`, three one-hot columns,
eight hash buckets and four embedding dimensions, all whitened together. BWD receives `D = 19`
automatically. Do not put `D` in `model.hyperparameters`; the config is rejected if you do.

A participant request for this experiment sends the raw features:

```json
{
  "participant_id": "user-001",
  "features": {
    "age": 34,
    "income": 52000,
    "country": "FR",
    "city": "Lyon",
    "text_emb": [0.12, -0.40, 0.05, 0.31]
  }
}
```

`visits` and `member` are omitted and take their defaults.

## Raw Features

Each entry of `raw_features` declares one raw feature: its type and what is known about its values.
Nothing here is learned; a raw feature is only validated and encoded as an input feature.

| Type | Fields | Encoded as |
|------|--------|------------|
| `numeric` | `min`, `max`, `default` | one float |
| `integer` | `min`, `max`, `default` | one float; non-integer values are rejected |
| `boolean` | `default` | `0.0` or `1.0` |
| `categorical` | `values` (required), `default` | the value's index in `values` |
| `open_categorical` | `default` | a stable hash id of the string |
| `vector` | `dim` (required), `default` | `dim` floats |

Every type also accepts `description`. A raw feature with a `default` is optional; without one it is
required. Values outside `min`/`max`, categories not in `values`, vectors of the wrong length and
non-finite numbers are rejected when the participant is assigned (HTTP 422 with code
`invalid_features` from the runner, `ValueError` from the Python API). Unknown keys are rejected
when the config is loaded.

Use `categorical` when every possible value can be listed in advance, and `open_categorical` when
it cannot (a city, a referrer, a product ID). The two are encoded differently, as described under
[Categorical raw features](#categorical-raw-features).

## Transforms and Steps

A transform node has `inputs` (at least one) and `steps` (possibly empty). Its inputs are
concatenated in the order listed, and a node with no steps is a plain concatenation. Steps within a
node run in order, each on the previous step's output.

A step is either a name or a one-key mapping from the name to its parameters:

```yaml
transforms:
  age_z:    {inputs: [age],    steps: [standard]}      # name only
  income_z: {inputs: [income], steps: [{winsorize: {clip_q: [0.05, 0.95]}}, standard]}
output: [age_z, income_z]
```

`income_z` winsorizes with parameters, then z-scores the clipped values.

Each step is one of the following online transformations; its name links to the class in the
[onorm API reference](../reference/onorm-api.md) that implements it.

| Step | Transform | Parameters (defaults) | Output width |
|------|-----------|----------------------|--------------|
| [`standard`](../reference/onorm-api.md#onorm.StandardScaler) | Online z-score (Welford) | `with_mean` (true), `with_std` (true), `ddof` (1) | same |
| [`minmax`](../reference/onorm-api.md#onorm.MinMaxScaler) | Scale to [0, 1] by running min and max | — | same |
| [`winsorize`](../reference/onorm-api.md#onorm.Winsorizer) | Clip at running quantiles (TDigest) | `clip_q` ([0.01, 0.99]), `max_centroids` (1000) | same |
| [`quantile`](../reference/onorm-api.md#onorm.QuantileTransformer) | Map to the running marginal CDF (TDigest) | `max_centroids` (1000), `target_distribution` (`uniform` or `normal`) | same |
| [`whiten`](../reference/onorm-api.md#onorm.MultivariateNormalizer) | Online decorrelation with adaptive shrinkage | `shrinkage` (adaptive) | same |
| [`onehot`](../reference/onorm-api.md#onorm.OneHotEncoder) | One column per category | — | number of `values` |
| [`ordinal`](../reference/onorm-api.md#onorm.OrdinalEncoder) | Category index | `scale` (false; true maps to [0, 1]) | 1 |
| [`hash`](../reference/onorm-api.md#onorm.FeatureHasher) | Signed hashing trick | `n_features_out` (32), `seed` (0) | `n_features_out` |

The default `clip_q` of `[0.01, 0.99]` clips at the running 1st and 99th percentiles. `[0, 1]`
clips at the running minimum and maximum, which leaves every value seen so far unchanged.

`whiten` computes $z = L^{-1}(x - \hat\mu)$ with $LL^\top = (1-\alpha)\hat\Sigma + \alpha \bar{s} I$,
where $\bar{s} = \operatorname{tr}\hat\Sigma / d$ and, by default, $\alpha = d/(n+d)$. The shrinkage
keeps the transform defined while there are fewer observations than dimensions and when inputs are
collinear, as the columns of a one-hot block are. It vanishes as $n$ grows. `shrinkage: 0.0` gives
exact whitening and fails on a singular covariance.

These transformations are written to be efficient, online algorithms.

### Categorical raw features

A categorical raw feature must be the input of an encoding step before anything else touches it:

- `onehot` and `ordinal` need a `categorical` raw feature (one with `values`), and it must be the
  node's only input.
- `hash` accepts both `categorical` and `open_categorical` raw features. It is the only encoding for
  `open_categorical`.
- The encoding step must be the node's first step.

Give each categorical its own encoding node, as in the example above, and combine the encoded
features downstream.

## How Transforms Learn

Most steps are stateful: they keep running statistics (a mean and variance, a quantile sketch, a
covariance matrix) that change as participants arrive. Three rules say how.

**Parents before children.** Nodes are evaluated in dependency order, and each step learns from what
it actually receives: its parent's transformed output, not the raw feature. In the example, `x`
learns its mean and covariance from winsorized numerics, one-hot columns and hash buckets. The same
holds between steps inside a node: in `[{winsorize: ...}, standard]`, `standard` learns the
moments of the clipped values.

**Update, then transform.** When a participant is assigned, every step first updates its statistics
with that participant's values and then transforms the same values with the updated statistics.
Every step behaves this way, so a participant's features always reflect statistics that already
include them. One consequence: a covariance needs two observations, so `whiten` returns zeros for
the first participant.

**Predicting does not learn.** `Experiment.predict()` and the service's `predict()` transform with the
current statistics and update nothing.

The graph's learned state is part of the model. It is serialized with every model version and
restored with it: the runner restores it on startup, and the analysis package restores it when you
load a version. See
[What a Version Holds](model-versions.md#what-a-version-holds) and
[Loading the Preprocessor](../use/analysis/data-and-replay.md#loading-the-preprocessor).

## Feature Names

Each column of the output features has a name, and the stored `processed_data` of every participant
maps these names to values.

| Source | Names |
|--------|-------|
| Scalar raw feature, or elementwise step (`standard`, `minmax`, `winsorize`, `quantile`, `ordinal`) | the input names, unchanged: `age` |
| Vector raw feature | `text_emb[0]`, `text_emb[1]`, ... |
| `onehot` | `country=DE`, `country=FR`, ... |
| `hash` with one input | `city#0`, `city#1`, ...; with several inputs, `hash#0`, ... |
| `whiten` | `<node>[i]`: `x[0]`, `x[1]`, ... |

Output names must be unique, so an input cannot appear twice in the output.

To list the names for a config, build a `Preprocessor` from it. For the config at the top of this
page, saved as `experiment.yaml`:

```python
from designate.config import load_config
from designate.preprocessing import Preprocessor

pre = Preprocessor(load_config("experiment.yaml"))
print(len(pre.feature_names))  # the dimension of the output features
# 19
print(pre.feature_names)
# ['x[0]', 'x[1]', 'x[2]', 'x[3]', 'x[4]', 'x[5]', 'x[6]', 'x[7]', 'x[8]', 'x[9]',
#  'x[10]', 'x[11]', 'x[12]', 'x[13]', 'x[14]', 'x[15]', 'x[16]', 'x[17]', 'x[18]']
```

`whiten` mixes every input column into every output column, so its outputs are simply numbered.
If the config did not whiten, and instead output the encoded features directly
(`output: [age_w, income_w, visits_w, member, country_oh, city_h, text_emb]`, with no `x` node),
the output features would still have dimension 19, but each column would keep a name that says
where it came from, and the values would not be decorrelated. The same code would print:

```text
19
['age', 'income', 'visits', 'member', 'country=DE', 'country=FR', 'country=US',
 'city#0', 'city#1', 'city#2', 'city#3', 'city#4', 'city#5', 'city#6', 'city#7',
 'text_emb[0]', 'text_emb[1]', 'text_emb[2]', 'text_emb[3]']
```

Only the names change; the dimension of the output features, and so the model's `D`, is the same.

## The Default Graph

Without a `transforms` block, and without `output`, the graph:

- passes `numeric`, `integer`, `boolean` and `vector` raw features through unchanged,
- one-hot encodes each `categorical` raw feature, in a node named `<name>_onehot`,
- hashes each `open_categorical` raw feature to 32 columns, in a node named `<name>_hash`,

and outputs them in the order the raw features are declared. Nothing is normalized. Feature-based
models (BWD, Linear Thompson Sampling) see raw scales, so declare a feature graph for them; see
[Choose a Normalization](../use/choose-normalization.md).

`output` is required whenever `transforms` is present.

## Validation at Load Time

The whole graph is built when the config is loaded, so structural mistakes fail before the first
participant arrives. `load_config` and `ExperimentConfig.model_validate` raise a pydantic
`ValidationError` naming the problem, and the runner does not start.

| Mistake | Message |
|---------|---------|
| Input that is neither a raw feature nor a transform | `'x' references unknown input or node 'agee'` |
| `output` naming something unknown | `Output 'y' is not an input or node` |
| Cycle | `Graph has a cycle: age_w -> x -> age_w` |
| Transform named like a raw feature | `Names used for both raw features and transforms: ['age']; rename the transforms` |
| Categorical input whose transform does not start with an encoding step | `Transform 'x': categorical inputs must be encoded by a first step of onehot, ordinal or hash` |
| Raw categorical in `output` | `Categorical raw feature 'country' must be encoded (onehot, ordinal or hash) first` |
| `onehot` or `ordinal` on an `open_categorical`, or with several inputs | ``Transform 'city_h': onehot must be the first step of a transform whose single input is a `categorical` raw feature`` |
| `categorical` without `values` | `Field required` (at `raw_features.country.categorical.values`) |
| Unknown step parameter | `Transform 'age_w': invalid parameters for step winsorize: ...` |
| Invalid parameter value | the step's own message, e.g. `clip_q must satisfy 0 <= low <= high <= 1, got [0.9, 0.1]` |
| Step mapping with two keys | `A step mapping must have exactly one key, got [...]` |
| Repeated output columns | `Output feature names are not unique: [...]` |
| `transforms` without `output` | `` `output` must name the feature(s) that form the output features `` |

The first two messages come from [onorm](#using-onorm-directly), which builds the graph and calls
raw features *inputs* and transforms *nodes*.

A saved preprocessor state is also checked against the graph: loading state whose feature names
differ from the config's raises `ValueError`.

## Python API

The Python API takes the same blocks as keyword arguments, with `Transform` objects for the nodes:

```python
from designate import (
    BWD, Boolean, Categorical, DiscreteTreatments, Experiment, Numeric, OpenCategorical,
    Transform, Vector,
)

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "treatment"]),
    raw_features={
        "age": Numeric(min=0, max=120),
        "member": Boolean(default=False),
        "country": Categorical(values=["DE", "FR", "US"]),
        "city": OpenCategorical(),
        "text_emb": Vector(dim=4),
    },
    transforms={
        "age_w": Transform(inputs=["age"], steps=[{"winsorize": {"clip_q": [0.01, 0.99]}}]),
        "country_oh": Transform(inputs=["country"], steps=["onehot"]),
        "city_h": Transform(inputs=["city"], steps=[{"hash": {"n_features_out": 8}}]),
        "x": Transform(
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

The graph is an [`onorm.Graph`](../reference/onorm-api.md#onorm.Graph), usable without designate.
Inputs are named float vectors; categoricals arrive as indices.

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

Each transform can also be used on its own. Every one follows the same pattern: incremental update,
transform, serialize. `Pipeline` chains several, as a node's `steps` do:

```python
import numpy as np
from onorm import Pipeline, StandardScaler, Winsorizer, normalizer_from_dict

norm = Pipeline([Winsorizer(n_dim=2, clip_q=(0.05, 0.95)), StandardScaler(n_dim=2)])

rng = np.random.default_rng(0)
for x in rng.normal(size=(100, 2)):
    z = norm.partial_fit_transform(x)  # update statistics, then transform

state = norm.to_json()                  # JSON-serializable state, constant size
restored = Pipeline.from_json(state)    # restore exactly, no raw data needed
same = normalizer_from_dict(norm.to_dict())  # dispatch on the stored class name
```

Non-finite input raises `ValueError` in every transform. onorm installs with `designate-core`, or
on its own with `pip install onorm`.
