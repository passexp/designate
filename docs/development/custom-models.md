# Custom Models

A model maps a processed covariate vector to treatment probabilities, learns
at the point in time its base type fixes, and serializes its learned state to
JSON. A custom model is a subclass of one of the base types in
`designate.models`, registered under a name with `register_model`; configs then
select it with `model.type: <name>`.

Source files:

- `designate/src/designate/models/base.py` — base types, `ModelParams`, `ModelMetadata`
- `designate/src/designate/models/mixins.py` — `EpsGreedyMixin`, `BootstrapTSMixin`, `JoblibMixin`
- `designate/src/designate/models/registry.py` — `ModelType`, `register_model`, `build_model`, `model_from_dict`
- `designate/src/designate/models/serialization.py` — `serialize_model` / `deserialize_model`
- `designate/src/designate/types.py` — `Observation`, assignment result types

For choosing between the built-in models, see
[Choosing a Model](../guides/models/index.md).

## Choose a Base Type

Every model subclasses exactly one of these. The base type decides what
`ModelUpdateService` feeds the model and what the [replay
engine](../guides/analysis/data-and-replay.md) does with it.

| Base type | State changes | You implement | Full rebuild (`train`) | Incremental update |
|-----------|---------------|---------------|------------------------|--------------------|
| `StaticModel` | Never | `_reset`, `compute_treatment_probs` | Fresh model at its prior | Keeps the current version |
| `AssignmentTimeModel` | Inside `assign_treatment` | `_reset`, `compute_treatment_probs`, `assign_treatment`, `absorb(observations)` | Inherited `replay`: `_reset`, then `absorb` over every assigned participant, in assignment order | Falls back to a full rebuild |
| `OutcomeModel` | When outcomes are observed, in batch | `_reset`, `compute_treatment_probs`, `train(observations)` | `train` over every responded participant, in assignment order | Falls back to a full rebuild |
| `IncrementalModel` (an `OutcomeModel`) | One outcome at a time | `_reset`, `compute_treatment_probs`, `_update(observation)` | Inherited `train`: `_reset`, then `partial_fit` per observation | `partial_fit` for each response not yet used by any version |
| `ObservationStreamModel` (an `OutcomeModel`) | From independently keyed observations, in batch | `_reset`, `compute_treatment_probs`, `train(observations)`, `validate_observation` | `train` over every stored observation, in the order first recorded | Falls back to a full rebuild |

Add the `CovariateModel` mixin (listed before the base type) when the model
reads the covariate vector and needs its dimension: the constructor then takes
a keyword-only `D`, stored as `self.D`, which `build_model` fills in from the
feature graph's output width.

Add the `ContextFreeModel` mixin (also before the base type) when the
assignment probabilities do not depend on covariates, as for Thompson
Sampling: implement `_version_probs() → dict[str, float]` instead of
`compute_treatment_probs`. The vector is then computed once per model
version, in the background, stored with the version, and read by every
request; see [Per-version precomputation](#per-version-precomputation).

A model that is neither a `StaticModel`, an `AssignmentTimeModel` nor an
`OutcomeModel` makes `ModelUpdateService.train` raise `TypeError`. The replay
engine (`analysis.replay`) rebuilds versions with the same functions as the
update service (`designate.services.rebuild` and `fold`), so every base type
can be replayed.

## The Model Contract

### Construction

```text
Model(treatment_labels, *, seed=None, **params)          # BaseModel
Model(treatment_labels, *, D, seed=None, **params)       # with CovariateModel
```

`BaseModel.__init__` copies and checks the labels (non-empty, unique), stores
`seed`, validates `params` against the class's `Params`, creates
`self._rng = numpy.random.default_rng(seed)`, a fresh `self.metadata`
(`ModelMetadata(trained_at, n_training_samples)`) and
`self.last_assignment_probs = None`, and finally calls `self._reset()`.
Subclasses do not override `__init__`; everything a model needs is available
in `_reset` as `self.treatment_labels`, `self.params`, `self._rng` and (with
`CovariateModel`) `self.D`.

### Hyperparameters

Hyperparameters are a nested pydantic class named `Params` that subclasses
`ModelParams` (unknown keys rejected, instances frozen). The values in
`model.hyperparameters` are validated against it when the config is loaded,
and `self.params` holds the validated instance. Fields must be
JSON-serializable, because `to_dict` stores `params.model_dump(mode="json")`.

`self.params` is a read-only property typed as `ModelParams`. To give type
checkers the narrower type, override the property and cast the stored
instance (an annotation such as `params: Params` narrows a writable attribute,
which type checkers reject):

```python
@property
def params(self) -> Params:
    return cast("MyModel.Params", self._params)
```

The names `treatment_labels`, `treatments`, `D` and `seed` are rejected in
`model.hyperparameters`: labels come from `treatments`, `D` from the feature
graph and the seed from `model.seed`. Do not declare them as `Params` fields.

### Methods

| Method | Contract |
|--------|----------|
| `_reset()` | Set learned state to the prior. Called by `__init__` and by `IncrementalModel.train`. |
| `compute_treatment_probs(x) → dict[str, float]` | Probabilities for one participant, keyed by assignment label. Pure query (see [Mutation Contracts](#mutation-contracts)). |
| `assign_treatment(x) → AssignmentResult` | Default: sample from `compute_treatment_probs` with `self._rng`, store the probabilities in `last_assignment_probs`, return `result_type.from_label(label)`. `AssignmentTimeModel` subclasses must override it. |
| `_update(observation)` | `IncrementalModel` only: fold one observation into the state. `partial_fit` wraps it, rejects `response is None` and increments `metadata.n_training_samples`. |
| `train(observations)` | `OutcomeModel` only: reset to the prior and learn from the given observations. |
| `absorb(observations)` | `AssignmentTimeModel` only: advance the state by recorded assignments, in order, as if they had been made live, and add `len(observations)` to `metadata.n_training_samples`. The inherited `replay(observations)` is `_reset()`, fresh metadata, then `absorb`. |
| `validate_response(treatment, response)` | Raise `ValueError` unless `response` is a valid outcome for `treatment`; called before a response is stored. Default: any non-null value; `OutcomeModel` requires a finite number; `ObservationStreamModel` rejects every response. |
| `assignment_labels() → list[str]` | Every key `compute_treatment_probs` can return. Default: `treatment_labels`. Override it when assignments are not single arms (Double Thompson Sampling returns every `"A,B"` pair); the replay engine uses it for its probability columns. |
| `_get_state() → dict` / `_set_state(state)` | Learned state as JSON-compatible data, and its inverse. The defaults store nothing, which is correct only for models whose whole state is rebuilt by `_reset`. |

`x` is the processed covariate vector: a 1-D `numpy.ndarray` of shape `(D,)`
in the order of `AssignmentService.feature_names`. Models never see raw
covariates or feature names.

`self._label_index(label)` returns a label's position in `treatment_labels`
and raises `ValueError` for an unknown label.
`designate.models.validate_probabilities(probs)` raises unless the values lie
in `[0, 1]` and sum to 1 within 0.01; the assignment path does not call it.

### Observations

Updates receive `designate.types.Observation` instances:

| Field | Content |
|-------|---------|
| `covariates` | The processed vector stored in `processed_data` at assignment time |
| `treatment` | The stored treatment label |
| `response` | The recorded response, or `None` (assignment-time replay of unresponded participants) |
| `propensity` | The logged probability of `treatment` from `assignment_probs`, or `None` if it was not recorded or lies outside `(0, 1]` |
| `observation_id` | For an `ObservationStreamModel`, the key of the observation `response` belongs to; `None` for every other model |

## Independently Keyed Observations

Most models take one treatment and one response per participant. Subclass
`ObservationStreamModel` when the treatment defines several outcomes that can
arrive (and be corrected) separately, such as the comparisons in a batch:

```python
from designate.models import ObservationStreamModel


class MyTaskBatchModel(ObservationStreamModel):
    def validate_observation(self, treatment, observation_id, response):
        """ValueError unless observation_id belongs to treatment and response is valid."""
        ...

    def train(self, observations):
        self._reset()
        for treatment, observation_id, outcome in self.iter_outcomes(observations):
            ...
```

The runner then accepts outcomes one or many at a time at
[`POST /submit-observations`](../reference/rest-api.md#post-submit-observations),
stores the latest value per `(participant_id, observation_id)` in the
`observations` table, and validates every id against the participant's
stored treatment. Keyed observations are the model's only outcome format:
`validate_response` rejects every participant-level response, so
`POST /submit-response` answers `422` (`unsupported_for_model`).

Update thresholds count observations, not participants, and every update is
a full rebuild from the latest stored values (`incremental_update` delegates
to `train`), so a revised value replaces the one it revises and is not
counted again. `train` receives one `Observation` per stored observation,
with `observation_id` set; `iter_outcomes` validates each one and raises
`ValueError` for an observation without an id.

### Scheduled assignments

A model whose assignments follow a prespecified schedule sets the class
attribute `uses_assignment_index = True` and overrides
`assign_treatment_at(x, assignment_index)`. The assignment service then
passes each participant's zero-based position among the participants
already assigned by the loaded model version, counted from the database, so
the schedule survives restarts. `pairwise_rank_then_evaluate` uses this for
its evaluation stage.

### Client-drawn fallback assignments

A model can let a client that could not reach the service draw its own
treatment uniformly and register it with its first outcomes (the
`fallback_assignment` of
[`POST /submit-observations`](../reference/rest-api.md#uniform-fallback-assignments)).
By default no model accepts one. To accept them, override:

| Member | Contract |
|--------|----------|
| `uniform_fallback(treatment) → str` | Raise `ValueError` unless `treatment` is a valid uniform draw; return its canonical encoding, which is stored. |
| `allows_uniform_fallback` (property) | Whether a new fallback may be registered now (default `False`). |
| `canonical_treatment(treatment) → str` | A stored treatment in the encoding `uniform_fallback` returns, for comparing a retry with the stored row. Default: unchanged. |
| `uniform_probs() → dict[str, float]` | The distribution logged as `assignment_probs`. Default: uniform over `assignment_labels()`. |

A config whose model overrides `uniform_fallback` may not have a covariate
named `assignment_method`: that key marks fallback rows in `raw_data`.

## Example: Epsilon-Greedy Running Means

An `IncrementalModel` that tracks the mean response of each arm and exploits
the best one with probability `1 - epsilon`. `EpsGreedyMixin` supplies
`compute_treatment_probs`; the model supplies `score_treatments`.

```python
from typing import Any, cast

from designate.models import EpsGreedyMixin, EpsGreedyParams, IncrementalModel
from designate.types import Covariates, Observation


class RunningMeans(EpsGreedyMixin, IncrementalModel):
    """Epsilon-greedy over each arm's running mean response."""

    class Params(EpsGreedyParams):  # inherits epsilon (default 0.1)
        prior_mean: float = 0.0

    @property
    def params(self) -> Params:
        return cast("RunningMeans.Params", self._params)

    def _reset(self) -> None:
        self.n = {t: 0 for t in self.treatment_labels}
        self.mean = {t: self.params.prior_mean for t in self.treatment_labels}

    def _update(self, observation: Observation) -> None:
        t = self.treatment_labels[self._label_index(observation.treatment)]
        self.n[t] += 1
        self.mean[t] += (float(observation.response) - self.mean[t]) / self.n[t]

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        return dict(self.mean)

    def _get_state(self) -> dict[str, Any]:
        return {"n": self.n, "mean": self.mean}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.n = dict(state["n"])
        self.mean = dict(state["mean"])
```

Driving it directly:

```python
import numpy as np

model = RunningMeans(["control", "treatment"], seed=1, epsilon=0.2)
x = np.empty(0)  # this model ignores covariates
for response in (1.0, 0.0, 1.0):
    model.partial_fit(Observation(covariates=x, treatment="treatment", response=response))

print(model.compute_treatment_probs(x))
# {'control': 0.1, 'treatment': 0.9}
print(model.assign_treatment(x).to_label(), model.last_assignment_probs)
```

`EpsGreedyMixin` gives the best-scoring arm probability
`1 - epsilon + epsilon / K` and every other arm `epsilon / K`; ties go to the
first label in `treatment_labels`.

## Registration

`register_model(name, cls)` adds the class to the model registry under
`name`. The registry serves three lookups:

- `get_model_class(name)`, used when a config is validated and by
  `build_model` — this is what makes `model.type: <name>` valid;
- `model_type_for_params(params)`, used by the `Experiment` API to find the
  model whose `Params` class is exactly `type(params)`;
- `model_from_dict(data)`, used by `deserialize_model`, which matches the
  stored `"class"` against the registered classes' `__name__`.

Every process that validates a config naming the model or loads one of its
stored versions (runner, analysis notebooks, scripts) must import the module
that calls `register_model` first; an unregistered name fails config
validation with `Unknown model type ...`, and an unregistered stored class
fails `deserialize_model` with `KeyError`.

```python
from designate.models import register_model

register_model("running_means", RunningMeans)
```

### From a config

```yaml
experiment:
  name: running-means-demo
covariates:
  age: {type: numeric}
treatments:
  labels: [control, treatment]
outcome:
  type: binary
model:
  type: running_means
  hyperparameters:
    epsilon: 0.2
  seed: 7
```

`build_model(config)` constructs the model at its prior with the labels from
`treatments`, the seed from `model.seed` and the hyperparameters from
`model.hyperparameters`:

```python
from designate.config import ExperimentConfig
from designate.models import build_model, deserialize_model, serialize_model

config = ExperimentConfig.model_validate(
    {
        "experiment": {"name": "running-means-demo"},
        "covariates": {"age": {"type": "numeric"}},
        "treatments": {"labels": ["control", "treatment"]},
        "outcome": {"type": "binary"},
        "model": {"type": "running_means", "hyperparameters": {"epsilon": 0.2}, "seed": 7},
    }
)
model = build_model(config)
print(type(model).__name__, model.treatment_labels, model.params)
# RunningMeans ['control', 'treatment'] epsilon=0.2 prior_mean=0.0

restored = deserialize_model(serialize_model(model))
assert restored.to_dict()["state"] == model.to_dict()["state"]
```

### From the Experiment API

`Experiment(model=...)` takes a `Params` instance and looks up the registered
model that uses that class:

```python
from designate import DiscreteTreatments, Experiment, Numeric

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "treatment"]),
    covariates={"age": Numeric()},
    model=RunningMeans.Params(epsilon=0.2),
    seed=0,
)
for i in range(20):
    exp.assign(f"u{i}", {"age": 30 + i})
    exp.submit_outcome(f"u{i}", 1 if exp.get_treatment(f"u{i}").to_label() == "treatment" else 0)
exp.train()
print(exp.predict({"age": 40}))
# {'control': 0.1, 'treatment': 0.9}
```

### Under the runner

The runner imports the modules listed in `DESIGNATE_PLUGINS` (comma-separated)
before it loads `DESIGNATE_CONFIG`, so a module that calls `register_model` at
import time makes its models available to `model.type`:

```bash
DESIGNATE_PLUGINS=my_models uvicorn runner.main:app --host 0.0.0.0 --port 8000
```

The module must be importable by the runner (installed in its environment, or
on `PYTHONPATH`).

## Example: Bootstrap Thompson Sampling

`BootstrapTSMixin` is an `IncrementalModel` that keeps `n_replicas` copies of
the model state. Each observation reaches every replica with an independent
Exponential(1) weight (Eckles & Kaptein, 2014,
[arXiv:1410.4009](https://arxiv.org/abs/1410.4009)); an arm's assignment
probability is the fraction of replicas under which it scores best, with ties
split uniformly at random. The mixin implements `_reset` (it calls
`init_replicas`), `_update` and `compute_treatment_probs`; `n_replicas`
(default 100) comes from `BootstrapTSParams`.

```python
from designate.models import BootstrapTSMixin, BootstrapTSParams


class BootstrapBeta(BootstrapTSMixin):
    """Beta-Bernoulli posterior means per replica, updated with bootstrap weights."""

    class Params(BootstrapTSParams):  # inherits n_replicas
        prior_alpha: float = 1.0
        prior_beta: float = 1.0

    @property
    def params(self) -> Params:
        return cast("BootstrapBeta.Params", self._params)

    def init_replicas(self) -> None:
        shape = (self.n_replicas, len(self.treatment_labels))
        self.a = np.full(shape, self.params.prior_alpha)
        self.b = np.full(shape, self.params.prior_beta)

    def update_replica(self, replica_idx: int, observation: Observation, weight: float) -> None:
        j = self._label_index(observation.treatment)
        r = float(observation.response)
        self.a[replica_idx, j] += weight * r
        self.b[replica_idx, j] += weight * (1.0 - r)

    def score_replica(self, processed_covariates: Covariates, replica_idx: int) -> dict[str, float]:
        means = self.a[replica_idx] / (self.a[replica_idx] + self.b[replica_idx])
        return dict(zip(self.treatment_labels, means.tolist(), strict=True))

    def _get_state(self) -> dict[str, Any]:
        return {"a": self.a.tolist(), "b": self.b.tolist()}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.a = np.array(state["a"])
        self.b = np.array(state["b"])


register_model("bootstrap_beta", BootstrapBeta)

model = BootstrapBeta(["A", "B"], seed=0, n_replicas=200)
model.train([Observation(x, "A", 1), Observation(x, "B", 0)] * 10)
print(model.compute_treatment_probs(x))  # most mass on "A"
```

`init_replicas`, `update_replica` and `score_replica` are the three abstract
methods; `update_replica` receives the whole `Observation`, so contextual
replicas can read `observation.covariates`.

## Example: Random Forest with Joblib State

An `OutcomeModel` that fits a scikit-learn random forest on covariates plus a
one-hot treatment indicator, then acts epsilon-greedily on the predicted
outcomes. `CovariateModel` supplies `D`; `JoblibMixin` stores the forest,
which is not JSON-serializable. This example needs `scikit-learn` and
`joblib` (`pip install "designate-core[joblib]" scikit-learn`).

```python
from typing import ClassVar

from designate.models import CovariateModel, JoblibMixin, OutcomeModel
from sklearn.ensemble import RandomForestRegressor


class ForestEpsGreedy(JoblibMixin, EpsGreedyMixin, CovariateModel, OutcomeModel):
    """Random-forest outcome predictions with epsilon-greedy exploration."""

    class Params(EpsGreedyParams):
        n_estimators: int = 100

    @property
    def params(self) -> Params:
        return cast("ForestEpsGreedy.Params", self._params)

    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("forest",)

    def _reset(self) -> None:
        self.forest: RandomForestRegressor | None = None

    def _design(self, x: np.ndarray, treatment: str) -> np.ndarray:
        onehot = np.zeros(len(self.treatment_labels))
        onehot[self._label_index(treatment)] = 1.0
        return np.concatenate([x, onehot])

    def train(self, observations) -> None:
        self._reset()
        X = np.array([self._design(o.covariates, o.treatment) for o in observations])
        y = np.array([float(o.response) for o in observations])
        seed = int(self._rng.integers(2**31))
        self.forest = RandomForestRegressor(n_estimators=self.params.n_estimators, random_state=seed)
        self.forest.fit(X, y)
        self.metadata.n_training_samples = len(observations)

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        if self.forest is None:  # the prior: uniform until the first training run
            return {t: 1.0 / len(self.treatment_labels) for t in self.treatment_labels}
        return super().compute_treatment_probs(processed_covariates)

    def score_treatments(self, processed_covariates: Covariates) -> dict[str, float]:
        assert self.forest is not None
        rows = np.array([self._design(processed_covariates, t) for t in self.treatment_labels])
        return dict(zip(self.treatment_labels, self.forest.predict(rows).tolist(), strict=True))


register_model("forest_eps_greedy", ForestEpsGreedy)

rng = np.random.default_rng(0)
data = []
for t in ("A", "B") * 50:
    xi = rng.normal(size=2)
    data.append(Observation(covariates=xi, treatment=t, response=float(t == "B" and xi[0] > 0)))
model = ForestEpsGreedy(["A", "B"], D=2, seed=0, n_estimators=20)
model.train(data)
probs = model.compute_treatment_probs(np.array([1.0, 0.0]))
print({t: round(p, 3) for t, p in probs.items()})
# {'A': 0.05, 'B': 0.95}

restored = deserialize_model(serialize_model(model))  # warns: joblib state is pickle
assert restored.compute_treatment_probs(np.array([1.0, 0.0])) == probs
```

`JoblibMixin` implements `_get_state` / `_set_state`: it `joblib.dump`s the
attributes named in `_joblib_state_attributes` and stores the base64 payload as
`{"joblib": "<base64>"}` in the model's `state`, so the stored model is still
one JSON document. `_set_state` emits a `UserWarning` on every load, because
joblib uses pickle; load only model versions from sources you trust.

The class order matters: `JoblibMixin` and `EpsGreedyMixin` first (they
override `_get_state`/`_set_state` and `compute_treatment_probs`), then
`CovariateModel`, then the base type. The resolved order here is
`ForestEpsGreedy → JoblibMixin → EpsGreedyMixin → CovariateModel →
OutcomeModel → BaseModel`, so `super().compute_treatment_probs` reaches the
epsilon-greedy policy.

Because it is not an `IncrementalModel`, every update of this model is a full
rebuild from all responses. Exact replication (`analysis.replay.replicate`)
needs that rebuild to be deterministic given the model's seed, which is why the
forest's `random_state` is drawn from `self._rng`.

## Example: Permuted Blocks

An `AssignmentTimeModel` whose state changes as treatments are assigned. Each
block contains every arm `block_size` times in random order; the probability
of an arm is its share of the slots left in the current block.

```python
from pydantic import Field

from designate.models import AssignmentTimeModel, ModelParams
from designate.types import DiscreteAssignment


class PermutedBlocks(AssignmentTimeModel):
    """Randomize in blocks that contain every arm ``block_size`` times."""

    class Params(ModelParams):
        block_size: int = Field(default=1, ge=1)

    @property
    def params(self) -> Params:
        return cast("PermutedBlocks.Params", self._params)

    def _reset(self) -> None:
        self.remaining = {t: self.params.block_size for t in self.treatment_labels}

    def compute_treatment_probs(self, processed_covariates: Covariates) -> dict[str, float]:
        total = sum(self.remaining.values())
        return {t: n / total for t, n in self.remaining.items()}

    def _consume(self, label: str) -> None:
        self.remaining[label] -= 1
        if not any(self.remaining.values()):
            self._reset()  # start the next block

    def assign_treatment(self, covariates: Covariates) -> DiscreteAssignment:
        probs = self.compute_treatment_probs(covariates)
        self.last_assignment_probs = probs  # logged as assignment_probs
        label = str(self._rng.choice(list(probs), p=list(probs.values())))
        self._consume(label)
        self.metadata.n_training_samples += 1
        return DiscreteAssignment(label)

    def absorb(self, observations) -> None:
        for observation in observations:
            self._consume(self.treatment_labels[self._label_index(observation.treatment)])
        self.metadata.n_training_samples += len(observations)

    def _get_state(self) -> dict[str, Any]:
        return {"remaining": self.remaining}

    def _set_state(self, state: dict[str, Any]) -> None:
        self.remaining = dict(state["remaining"])


register_model("permuted_blocks", PermutedBlocks)

model = PermutedBlocks(["A", "B", "C"], seed=3, block_size=2)
labels = [model.assign_treatment(x).to_label() for _ in range(6)]
assert sorted(labels) == ["A", "A", "B", "B", "C", "C"]

twin = PermutedBlocks(["A", "B", "C"], block_size=2)
twin.replay([Observation(x, label) for label in labels[:4]])
assert twin.remaining == {t: 2 - labels[:4].count(t) for t in "ABC"}
```

An overriding `assign_treatment` sets `last_assignment_probs` itself; the
assignment service stores whatever it holds as the participant's
`assignment_probs`, which later becomes `Observation.propensity`.

`metadata.n_training_samples` must count the assignments the state reflects:
`assign_treatment` adds one, `absorb` adds `len(observations)`. When
`AssignmentService.load_model` loads an `AssignmentTimeModel` version, it
passes the assigned participants beyond that count (in `created_at` order) to
`absorb`, so a version built before a retrain finished, or before a restart,
is brought up to date with the assignments made since.

## Update Semantics

The base type is the only declaration of when a model learns. The services
and the replay engine dispatch on it with `isinstance`:

| Base type | `ModelUpdateService.train` | `ModelUpdateService.incremental_update` | `analysis.replay` |
|-----------|---------------------------|----------------------------------------|-------------------|
| `StaticModel` | Records a fresh model | Returns the current version unchanged | Assigns only |
| `AssignmentTimeModel` | `replay` over assigned participants (`treatment IS NOT NULL`), ordered by `created_at` | Delegates to `train` | Assigns every participant in order; state advances inside `assign_treatment` |
| `OutcomeModel` | `train` over responded participants, ordered by `created_at`; `RuntimeError` if there are none | Delegates to `train` | Rebuilds each full version from the responses it used |
| `IncrementalModel` | As `OutcomeModel` | Loads the latest version and calls `partial_fit` for each response with `trained_version IS NULL`, ordered by `created_at`; `RuntimeError` if there are none | As `OutcomeModel`, plus `partial_fit` at each incremental version with the responses it consumed |
| `ObservationStreamModel` | `train` over every stored observation, ordered by first-recorded time; `n_responses` counts observations | Delegates to `train` | Rebuilds each full version from the observations it used, in first-recorded order; exact replication only |

Every version keeps the experiment's seed (a full rebuild uses the seed of the
initial model), and services assign through `BaseModel.assign(x, key=participant_id)`,
which draws from a generator keyed by `(seed, participant_id)` and leaves the
model's own generator to training. Keep all randomness in `self._rng` so both
hold for a custom model.

`MonitorService` never schedules an update for a `StaticModel`. See
[Internals](internals.md#update-flow) for how versions and `trained_version`
are recorded.

## Per-version precomputation

Assignment requests are latency-sensitive; model updates run in the
background. Work that depends only on the learned state, such as Monte Carlo
estimates over a posterior, belongs in `prepare()`, not in
`compute_treatment_probs`:

| Member | Contract |
|--------|----------|
| `_compute_prepared() → Any` | Precompute from the current learned state; the result is kept in `self._prepared`. Default: nothing. |
| `prepare()` | Calls `_compute_prepared` unless already prepared for the current state. `AssignmentService.load_model` calls it before swapping a version in (and `to_dict` before storing one, with `_store_prepared`), so requests only read `self._prepared`. Call it at the top of `compute_treatment_probs` too, for the `Experiment` API and replay. |
| `version_rng(stream=0)` | A generator keyed by `(seed, metadata.n_training_samples, stream)`. Draw all randomness in `_compute_prepared` from it, so every process that builds or loads a version, including the replay engine, gets the same result. Never use `self._rng` there. |
| `_store_prepared` | Class attribute. `True` stores `self._prepared` (which must then be JSON-compatible) in the version's blob, so loading the version skips the computation. Leave it `False` for large or non-JSON data; it is recomputed when the version loads. |

The prepared data is recomputed when `metadata.n_training_samples` changes or
`metadata` is replaced. The built-in base types keep to that (`train` and
`replay` assign `self.metadata = ModelMetadata()`, `partial_fit` and `absorb`
count each unit), so a model that overrides `_compute_prepared` must change its
learned state only through them, or reset `metadata` itself when it does.

`ContextFreeModel` is this pattern for probabilities that do not depend on
covariates: its `_compute_prepared` is `_version_probs()`, it stores the
vector (`_store_prepared = True`), and its `compute_treatment_probs` returns
it, so every participant under a version logs the same vector. A subclass can
override `compute_treatment_probs` (for example to add an exploration floor);
start from `super().compute_treatment_probs(...)` so requests keep reading the
precomputed vector instead of recomputing it. Linear Thompson
Sampling shows the contextual case: it prepares its posterior weight draws
(not stored), and a request scores the covariates against them.

## Mutation Contracts

| Method | Contract |
|--------|----------|
| `compute_treatment_probs` | **Pure query.** Must not change learned state. Advancing `self._rng` (Monte Carlo estimates) is allowed, but work that depends only on the version belongs in `prepare` (see [Per-version precomputation](#per-version-precomputation)). `AssignmentService.predict`, `Experiment.predict` and the replay engine call it without assigning. |
| `assign_treatment` | Mutates only in an `AssignmentTimeModel`. Other base types use the default, which changes only `last_assignment_probs`. Services call it through `assign(x, key=...)`, which swaps in the keyed generator for the call. |
| `partial_fit` / `_update` | Mutates learned state (`IncrementalModel`). |
| `train` / `replay` | Reset to the prior, then rebuild; the result must not depend on state from before the call. |
| `absorb` | Mutates like the equivalent sequence of `assign_treatment` calls, minus the sampling. |
| `_get_state` | Must capture everything `_reset` does not rebuild, so `from_dict(to_dict())` gives a model that assigns identically. |

## Serialization

`BaseModel.to_dict()` produces:

```json
{
  "format_version": 2,
  "class": "RunningMeans",
  "init": {"treatment_labels": ["control", "treatment"], "seed": 7, "epsilon": 0.2, "prior_mean": 0.0},
  "state": {"n": {"control": 0, "treatment": 0}, "mean": {"control": 0.0, "treatment": 0.0}},
  "rng_state": {"bit_generator": "PCG64", "state": {"...": "..."}, "has_uint32": 0, "uinteger": 0},
  "trained_at": "2026-09-29T12:00:00+00:00",
  "n_training_samples": 0,
  "policy_version": 1
}
```

`init` holds the constructor arguments (labels, seed, every `Params` field and,
for a `CovariateModel`, `D`). `from_dict` rejects any other `format_version`
and a mismatched `class`, calls `cls(**init)` (which runs `_reset`), then
`_set_state(state)`, restores the RNG and the metadata. A model with
`_store_prepared` also writes `"prepared"` (its precomputed data, computed
first if needed), and `from_dict` restores it; without that key it is
recomputed on first use.

`policy_version` is the class attribute `policy_version` (default 1). Bump it
when a release changes how the same learned state maps to assignment
probabilities: `AssignmentService.load_model` refuses a version whose blob
records another policy (a blob without the key has policy 1), so a running
experiment is never served under a new policy with an old version id.
`from_dict` itself still loads such blobs, for analysis. A model whose
`policy_version` is above 1 is written with `format_version` 3, which
designate-core 0.1.0 refuses, so an older worker cannot serve it under the old
policy either; `from_dict` reads formats 2 and 3. A stored model version
is the UTF-8 JSON of this dict (`serialize_model`); `deserialize_model`
dispatches on `class` through the registry.

## Adding a Built-in Model

Built-in models are selectable without `register_model` and have an
`Experiment` API constructor.

1. Add a module under `designate/src/designate/models/` with the model class
   and its `Params` class.
2. In `designate/src/designate/models/registry.py`, add a `ModelType` member
   and an entry in `_MODEL_REGISTRY`.
3. Export the class from `designate/src/designate/models/__init__.py`.
4. In `designate/src/designate/experiment.py`, alias the `Params` class under
   the user-facing name (as `ThompsonSampling = ThompsonSamplingParams`), add
   it to `__all__`, and export it from `designate/src/designate/__init__.py`.
5. Add tests under `designate/tests/`: default and custom hyperparameters,
   valid probabilities, `train`/`replay`/`partial_fit` behaviour, and a
   `to_dict` → `from_dict` round trip that assigns identically.
6. Add a page under `docs/guides/models/` and list it in `mkdocs.yml`.

## Design Constraints

- **Array interface** — models receive `np.ndarray` covariates of width `D`
  and never store feature names.
- **JSON state** — `_get_state` returns data that survives `json.dumps` /
  `json.loads`; use `JoblibMixin` for objects that do not.
- **Constant memory** — store sufficient statistics, not participant
  records. (`OutcomeModel.train` receives every response as a list, but the
  model should not keep it.)
- **Seeded randomness** — draw only from `self._rng`; its state is saved with
  the model.
