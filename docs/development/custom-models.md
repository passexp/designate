# Custom Models

Custom assignment models are built by composing mixins. You write the core ML logic; mixins handle serialization and exploration policy.

## Mixins

| Mixin | What it provides | What you implement |
|-------|------------------|--------------------|
| `EpsGreedyMixin` | `compute_treatment_probs` (epsilon-greedy exploration) | `score_treatments(covariates) → dict[str, float]`, `self.epsilon` |
| `BootstrapTSMixin` | `compute_treatment_probs`, `partial_fit`, `train` (Bootstrap Thompson Sampling) | `score_replica(covariates, idx)`, `update_replica(idx, covariates, treatment, response, weight)`, `init_replicas()` |
| `JoblibMixin` | `to_dict` / `from_dict` (joblib serialization) | `get_config() → dict`, `_joblib_state_attributes` class var |

You can use one or combine them. Combine via multiple inheritance with `BaseModel` always last:

```python
class MyModel(JoblibMixin, EpsGreedyMixin, BaseModel):
    ...
```

## Example: Random Forest with Epsilon-Greedy

This model predicts the expected outcome under each treatment using a random forest, then applies epsilon-greedy exploration.

```python
from typing import Any, ClassVar

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from designate.models import register_model
from designate.models.base import BaseModel
from designate.models.mixins import EpsGreedyMixin, JoblibMixin


class RFEpsGreedy(JoblibMixin, EpsGreedyMixin, BaseModel):
    """Random-forest model with epsilon-greedy exploration.

    Predicts the expected outcome under each treatment, then
    assigns the best treatment with probability 1-epsilon and
    a random treatment with probability epsilon.
    """

    # Attributes that need joblib serialization (sklearn can't go to JSON)
    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("_model",)

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        epsilon: float = 0.1,
        n_estimators: int = 100,
        seed: int | None = None,
    ):
        super().__init__()
        self.epsilon = epsilon
        self._n_estimators = n_estimators
        self._seed = seed
        self._treatment_labels = list(treatment_labels or [])
        self.metadata.treatment_labels = self._treatment_labels
        self._model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed
        )

    def train(self, covariates, treatments, responses=None, **kwargs):
        """Train on historical data with treatment indicators as features."""
        if responses is None:
            raise ValueError("RFEpsGreedy requires response data")

        n = len(treatments)
        feature_names = sorted(covariates.keys())
        K = len(self._treatment_labels)

        # Build feature matrix: covariates + one-hot treatment indicators
        X = np.zeros((n, len(feature_names) + K))
        for j, name in enumerate(feature_names):
            X[:, j] = covariates[name]
        for i, t in enumerate(treatments):
            col = self._treatment_labels.index(t)
            X[i, len(feature_names) + col] = 1.0

        self._model.fit(X, responses)
        self._is_trained = True
        self.metadata.n_training_samples = n

    def score_treatments(self, processed_covariates: dict[str, Any]) -> dict[str, float]:
        """Predict expected outcome under each treatment."""
        feature_names = sorted(processed_covariates.keys())
        K = len(self._treatment_labels)
        base = [processed_covariates[name] for name in feature_names]

        scores = {}
        for idx, t in enumerate(self._treatment_labels):
            row = base + [0.0] * K
            row[len(feature_names) + idx] = 1.0
            scores[t] = float(self._model.predict([row])[0])
        return scores

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor kwargs."""
        return {
            "treatment_labels": self._treatment_labels,
            "epsilon": self.epsilon,
            "n_estimators": self._n_estimators,
            "seed": self._seed,
        }


# Register so it can be used in config files and deserialized from storage
register_model("rf_eps_greedy", RFEpsGreedy)  # type: ignore[arg-type]
```

### What you get for free

- **Exploration**: `EpsGreedyMixin` wraps your `score_treatments` into a valid `compute_treatment_probs` — no manual probability bookkeeping.
- **Serialization**: `JoblibMixin` handles `to_dict` / `from_dict` using joblib for the sklearn model and JSON for config — no manual base64 encoding.
- **Assignment**: `BaseModel.assign_treatment` samples from the probability distribution.
- **Envelope support**: `serialize_model` / `deserialize_model` work automatically once registered.

### What you implement

| Method / attribute | Purpose |
|--------------------|---------|
| `_joblib_state_attributes` | Tuple of attribute names that need binary serialization (e.g. `("_model",)`) |
| `__init__` | Set `self.epsilon`, call `super().__init__()`, store hyperparameters |
| `train` | Fit the underlying model on historical data |
| `score_treatments` | Return `dict[str, float]` of predicted outcomes per treatment (higher = better) |
| `get_config` | Return JSON dict of constructor kwargs for skeleton reconstruction |

If your model updates state inside `assign_treatment()` rather than `partial_fit()`, set `update_semantics = UpdateSemantics.ASSIGNMENT_TIME`. If it never updates, set `STATIC`. The default `OUTCOME_TIME` is correct for models that learn from responses via `partial_fit()`.

Regardless of update semantics, `compute_treatment_probs` must remain a **pure query** — it must not mutate learned parameters or counters. State changes should only happen in `assign_treatment` (for `ASSIGNMENT_TIME` models) or `partial_fit` (for `OUTCOME_TIME` models). See [Update Semantics](#update-semantics) and [Mutation Contracts](#mutation-contracts) for details.

## Example: Beta-Bernoulli with Bootstrap Thompson Sampling

This model maintains *B* bootstrap replicas of Beta posteriors per arm. Each replica receives Gamma-reweighted updates, creating diversity without storing historical data. The mixin handles exploration, online updates, and batch training.

```python
from typing import Any

import numpy as np

from designate.models import register_model
from designate.models.base import BaseModel
from designate.models.mixins import BootstrapTSMixin
from designate.models.rng import restore_rng_state, serialize_rng_state


class BootstrapBeta(BootstrapTSMixin, BaseModel):
    """Beta-Bernoulli model with Bootstrap Thompson Sampling."""

    def __init__(
        self,
        treatment_labels: list[str] | None = None,
        n_replicas: int = 100,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        outcome_min: float = 0.0,
        outcome_max: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.treatment_labels = list(treatment_labels or [])
        self.n_replicas = n_replicas
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.outcome_min = outcome_min
        self.outcome_max = outcome_max
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.metadata.treatment_labels = self.treatment_labels
        self._alphas: list[dict[str, float]] = []
        self._betas: list[dict[str, float]] = []
        self.init_replicas()

    def init_replicas(self) -> None:
        self._alphas = [
            {t: self.prior_alpha for t in self.treatment_labels}
            for _ in range(self.n_replicas)
        ]
        self._betas = [
            {t: self.prior_beta for t in self.treatment_labels}
            for _ in range(self.n_replicas)
        ]

    def score_replica(
        self, processed_covariates: dict[str, Any], replica_idx: int
    ) -> dict[str, float]:
        a = self._alphas[replica_idx]
        b = self._betas[replica_idx]
        return {t: a[t] / (a[t] + b[t]) for t in self.treatment_labels}

    def update_replica(
        self, replica_idx: int, covariates: dict[str, Any],
        treatment: str, response: Any, weight: float,
    ) -> None:
        r = (float(response) - self.outcome_min) / (self.outcome_max - self.outcome_min)
        r = max(0.0, min(1.0, r))
        self._alphas[replica_idx][treatment] += weight * r
        self._betas[replica_idx][treatment] += weight * (1.0 - r)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "class": "BootstrapBeta",
            "config": {
                "treatment_labels": self.treatment_labels,
                "n_replicas": self.n_replicas,
                "prior_alpha": self.prior_alpha,
                "prior_beta": self.prior_beta,
                "outcome_min": self.outcome_min,
                "outcome_max": self.outcome_max,
                "seed": self.seed,
            },
            "state": {
                "alphas": self._alphas,
                "betas": self._betas,
                "is_trained": self._is_trained,
                "n_training_samples": self.metadata.n_training_samples,
                "rng_state": serialize_rng_state(self._rng),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BootstrapBeta":
        instance = cls(**data["config"])
        state = data["state"]
        instance._alphas = state["alphas"]
        instance._betas = state["betas"]
        instance._is_trained = state["is_trained"]
        instance.metadata.n_training_samples = state["n_training_samples"]
        if "rng_state" in state:
            restore_rng_state(instance._rng, state["rng_state"])
        return instance


register_model("bootstrap_beta", BootstrapBeta)  # type: ignore[arg-type]
```

### What you get for free

- **Exploration**: `BootstrapTSMixin` generates Gamma-reweighted replicas and computes assignment probabilities from replica wins.
- **Online updates**: `partial_fit` works immediately — no need to store history or retrain.
- **Batch training**: `train` resets replicas and replays observations through `partial_fit`.
- **Assignment**: `BaseModel.assign_treatment` samples from the probability distribution.
- **Constant memory**: Each replica holds only sufficient statistics (alpha, beta per arm), not historical data.

### What you implement

| Method / attribute | Purpose |
|--------------------|---------|
| `__init__` | Set `self.n_replicas`, `self._rng`, call `super().__init__()`, store hyperparameters |
| `init_replicas` | Allocate or reset all replica state to priors |
| `score_replica` | Return `dict[str, float]` of point estimates from a single replica (higher = better) |
| `update_replica` | Update one replica's sufficient statistics with a weighted observation |
| `to_dict` / `from_dict` | Serialize and restore replica state (JSON-serializable by design) |

## How the Mixins Work

### EpsGreedyMixin

Given your `score_treatments` output, `compute_treatment_probs` returns:

- **Best treatment**: probability `(1 - epsilon) + epsilon / K`
- **All other treatments**: probability `epsilon / K`

where K is the number of treatments. When `epsilon=0` the policy is purely greedy; when `epsilon=1` it is uniform random.

### BootstrapTSMixin

Implements the online bootstrap procedure from [Eckles & Kaptein (2014)](https://arxiv.org/abs/1410.4009). Maintains *B* bootstrap replicas of the model state. On each observation, every replica receives the data point reweighted by an independent $\text{Gamma}(1, 1) = \text{Exponential}(1)$ draw.

**`compute_treatment_probs(covariates)`** calls `score_replica` on every replica, finds each replica's best arm, and returns the fraction of replicas won by each arm as probabilities.

**`partial_fit(covariates, treatment, response)`** draws *B* independent $\text{Gamma}(1, 1)$ weights and calls `update_replica(b, covariates, treatment, response, weight)` for each replica *b*.

**`train(covariates, treatments, responses)`** resets all replicas via `init_replicas()`, then replays every observation through `partial_fit`.

Uses a single shared replica for all arms per assignment (rather than independent per-arm draws), keeping comparisons coherent for S-learners, X-learners, and other shared-parameter models. T-learners and classic per-arm bandits also work correctly under this scheme.

### JoblibMixin

**`to_dict()`** collects `_joblib_state_attributes` into a dict, serializes with `joblib.dump`, and base64-encodes the result. Config from `get_config()` and metadata (`is_trained`, `n_training_samples`) are stored as JSON alongside the payload.

**`from_dict(data)`** calls `cls(**config)` to create a skeleton instance, then restores the joblib state and metadata.

You can override `get_state()` / `set_state(state)` for custom serialization logic beyond the simple attribute collection.

### Method Resolution Order

```
RFEpsGreedy → JoblibMixin → EpsGreedyMixin → BaseModel → ABC
```

Python's MRO ensures:

- `compute_treatment_probs` → resolved from `EpsGreedyMixin`
- `to_dict` / `from_dict` → resolved from `JoblibMixin`
- `train`, `score_treatments`, `get_config` → your implementations

## Using Only One Mixin

### JoblibMixin without exploration

If your model computes probabilities directly (not via `score_treatments`), use `JoblibMixin` alone and implement `compute_treatment_probs` yourself:

```python
class MyDirectModel(JoblibMixin, BaseModel):
    _joblib_state_attributes: ClassVar[tuple[str, ...]] = ("_model",)

    def compute_treatment_probs(self, processed_covariates):
        return self._model.predict_proba(processed_covariates)

    def get_config(self):
        return {"treatment_labels": self._treatment_labels}

    def train(self, covariates, treatments, responses=None, **kwargs):
        ...
```

### EpsGreedyMixin without joblib

If your model state is JSON-serializable, use `EpsGreedyMixin` alone and implement `to_dict` / `from_dict` yourself:

```python
class MyJsonModel(EpsGreedyMixin, BaseModel):
    def score_treatments(self, processed_covariates):
        return {t: self._weights[t] for t in self._treatment_labels}

    def to_dict(self):
        return {"version": "1.0", "class": "MyJsonModel", "config": {...}, "state": {...}}

    @classmethod
    def from_dict(cls, data):
        ...
```

## Registration

Register a custom model so that saved artifacts can be restored from storage:

```python
from designate.models import register_model

register_model("my_model", MyModel)
```

`register_model` writes two entries: the name into the model-type registry, and `MyModel.__name__`
into the class registry that `model_from_dict` uses when deserializing. The second is what makes
round-tripping a custom model through `StorageBackend` work.

!!! warning "Custom types cannot be named in a config file"

    `ModelConfig.type` is typed as the `ModelType` enum, which is closed over the six built-in
    models. `register_model` does not extend it — the call succeeds at runtime, but loading a config
    with `type: my_model` fails Pydantic validation:

    ```
    Input should be 'fixed_probability', 'double_thompson_sampling', 'thompson_sampling',
    'bwd', 'tsallis_inf' or 'linear_thompson_sampling'
    ```

    So the YAML below does **not** work, and neither does running a custom model under the FastAPI
    runner, which builds its model from `config.model.type`:

    ```yaml
    # Not supported — fails config validation
    model:
      type: my_model
      hyperparameters:
        epsilon: 0.1
        n_estimators: 200
    ```

    What does work today: constructing your model directly in Python, driving it through the service
    layer yourself, and persisting/restoring it via `serialize_model` / `deserialize_model` after
    calling `register_model`. Adding a genuinely config-selectable model requires editing the
    `ModelType` enum in `designate/src/designate/models/__init__.py` — that is,
    [adding a built-in](#adding-a-built-in-model), not registering an external one.

## Covariate Data Format

Models receive covariates as `np.ndarray`:

- **`train(covariates, ...)`** — 2-D array of shape `(N, D)` where N is the number of observations and D is the covariate dimension.
- **`partial_fit(covariates, ...)`** — 1-D array of shape `(D,)` for a single observation.
- **`compute_treatment_probs(processed_covariates)`** — 1-D array of shape `(D,)`.

The service layer converts user-provided `dict[str, float]` covariates into arrays using a canonical feature ordering derived from the experiment config. Models should never store or depend on feature names — use the `D` constructor parameter to know the covariate dimension.

Covariate-free models (e.g., Thompson Sampling, Tsallis-INF) receive the covariates parameter but can ignore it.

## Experiment API Integration

If your model is a **built-in** shipped with designate-core, you must also add a high-level constructor in `designate/src/designate/experiment.py` so it works with the interactive `Experiment()` API. See [Adding a Built-in Model](#adding-a-built-in-model) below for details.

Third-party models registered via `register_model()` work with config files and the runner but do not need an Experiment API entry.

## The Model Interface in Depth

Everything above builds on the `BaseModel` interface. This section documents that interface in full — what every model must implement, the registries, and the serialization format.

Source files:

- `designate/src/designate/models/base.py` — `BaseModel` abstract base class, `ModelMetadata`
- `designate/src/designate/models/__init__.py` — registries, `ModelType` enum, `register_model`
- `designate/src/designate/models/serialization.py` — envelope serialization

For choosing between the built-in models from a user perspective, see [Choosing a Model](../guides/models/index.md).

### BaseModel Interface

Every model must implement four abstract methods:

```python
class BaseModel(ABC):
    supported_structures: ClassVar[frozenset[str]] = frozenset({"discrete"})

    @abstractmethod
    def train(self, covariates, treatments, responses=None, **kwargs) -> None: ...

    @abstractmethod
    def compute_treatment_probs(self, processed_covariates) -> dict[str, float]: ...

    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data) -> "BaseModel": ...
```

| Method | Purpose |
|--------|---------|
| `train` | Batch training on historical data. Receives covariates as a 2-D `np.ndarray` of shape `(N, D)`, treatments as `list[str]`, and optional responses. |
| `compute_treatment_probs` | Return a `dict[str, float]` mapping treatment labels to probabilities (must sum to 1.0) for a single participant. Receives covariates as a 1-D `np.ndarray` of shape `(D,)`. |
| `to_dict` | Serialize to a JSON-compatible dict with keys `version`, `class`, `config` (hyperparameters), and `state` (learned parameters). |
| `from_dict` | Classmethod to reconstruct a model from the dict produced by `to_dict`. |

#### Optional Methods

**`partial_fit(covariates, treatment, response=None)`** — Online learning entry point for a single observation. Covariates are a 1-D `np.ndarray`. The default raises `NotImplementedError`. Models that are naturally online (Thompson Sampling, BWD) should override this. `ModelUpdateService` catches `NotImplementedError` and falls back to full retrain automatically.

A model that needs the propensity under which the treatment was assigned (e.g. `TsallisInfModel`, which importance-weights by it) sets the class variable `uses_logged_propensity = True` and accepts a fourth argument, `propensity: float | None = None`. `ModelUpdateService` then selects the persisted `assignment_probs` column, replays in `created_at` order, and passes the factual probability of the assigned arm as `propensity=` (`None` for rows with no recorded probability). Models that leave `uses_logged_propensity = False` are never called with that argument.

**`assign_treatment(covariates) → AssignmentResult`** — The default implementation calls `compute_treatment_probs` and samples from the distribution. Models where assignment is inseparable from state update (e.g., BWD's random walk) should override `assign_treatment` to combine sampling with state update. BWD also provides a read-only `compute_treatment_probs` for inspection without mutating walk state.

#### Class Variables

**`supported_structures`** — A `frozenset[str]` declaring which treatment structures the model supports (e.g., `{"discrete"}`, `{"discrete", "factorial"}`). Defaults to `{"discrete"}`.

#### Update Semantics

**`update_semantics`** — A `ClassVar[UpdateSemantics]` declaring when the model's internal state is updated with new information:

| Value | Meaning | Training order | Includes unresponded? |
|-------|---------|---------------|----------------------|
| `STATIC` | Never updates | N/A | N/A |
| `ASSIGNMENT_TIME` | Updates in `assign_treatment()` | `created_at` | Yes |
| `OUTCOME_TIME` | Updates in `partial_fit()` | `response_time` (`created_at` when `uses_logged_propensity`) | No |

Defaults to `OUTCOME_TIME`. Models that update state during assignment (like BWD) must override to `ASSIGNMENT_TIME`. Static models (like FixedProbability) should set `STATIC`.

The `ModelUpdateService` uses this to determine query ordering, filtering, and update strategy. The replay engine uses it to decide whether to feed outcomes during replication.

#### Mutation Contracts

Each method group has a specific purity contract that subclasses must respect:

| Method | Contract | Details |
|--------|----------|---------|
| `compute_treatment_probs` | **Pure query** | Must not mutate learned parameters, counters, or walk states. Advancing a `numpy.random.Generator` for Monte Carlo sampling is acceptable since it does not alter the model's statistical state. |
| `assign_treatment` | **May mutate** (ASSIGNMENT_TIME only) | `ASSIGNMENT_TIME` models (e.g. `BWDModel`) update internal state as an inseparable part of the assignment step. `STATIC` and `OUTCOME_TIME` models use the default implementation, which only sets `last_assignment_probs`. |
| `partial_fit` | **Mutates** (OUTCOME_TIME only) | `OUTCOME_TIME` models update posteriors or loss accumulators when an outcome is observed. `ASSIGNMENT_TIME` models should no-op here. `STATIC` models raise `NotImplementedError`. |

These contracts ensure that read-only operations (probability inspection, monitoring) never have side effects, while state-changing operations happen through the correct method for each model type.

#### Metadata

Every model carries a `ModelMetadata` dataclass:

```python
@dataclass
class ModelMetadata:
    version: str
    trained_at: datetime
    n_training_samples: int
    n_features: int | None = None
    treatment_labels: list[str] | None = None
    model_type: str | None = None
    hyperparameters: dict[str, Any] | None = None
    training_metrics: dict[str, float] | None = None
    additional_info: dict[str, Any] | None = None
```

Metadata is initialized with defaults in `BaseModel.__init__` and should be updated by the model during `train` or `partial_fit`.

### Model Registry

Two registries dispatch model lookup:

- **`_MODEL_REGISTRY`** — maps `ModelType` enum values to classes. Used by `get_model_class()` when creating models from config.
- **`_CLASS_REGISTRY`** — maps class name strings to classes. Used by `model_from_dict()` during deserialization.

```python
class ModelType(StrEnum):
    FIXED_PROBABILITY = "fixed_probability"
    THOMPSON_SAMPLING = "thompson_sampling"
    DOUBLE_THOMPSON_SAMPLING = "double_thompson_sampling"
    BWD = "bwd"
    TSALLIS_INF = "tsallis_inf"
    LINEAR_THOMPSON_SAMPLING = "linear_thompson_sampling"
```

`register_model` (shown in [Registration](#registration) above) adds a class to both registries, so it can be instantiated from config (`model.type: my_model`) and deserialized from storage.

### Serialization

Models are serialized through a two-layer process:

1. **Model layer**: `model.to_dict()` produces a dict with `version`, `class`, `config`, and `state` keys.
2. **Envelope layer**: `serialize_model(model)` wraps the dict in a versioned envelope (see [Serialization Envelope](internals.md#serialization-envelope)).

Deserialization reverses this:

1. `deserialize_model(data)` parses the envelope, identifies the `format` and `class`.
2. For JSON payloads, it calls `model_from_dict(payload)`.
3. `model_from_dict` looks up the class in `_CLASS_REGISTRY` and calls `cls.from_dict(data)`.

The `peek_envelope(data)` function reads envelope metadata (`format_version`, `format`, `class`) without deserializing the payload — useful for inspecting stored models.

### Built-in Models

| Model | Updates at | Online | Assignment | Key Idea |
|-------|-----------|--------|------------|----------|
| `FixedProbabilityModel` | Never | No | Probability sampling | Static probabilities, no learning |
| `ThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Beta-Bernoulli posteriors, adapts to outcomes |
| `DoubleThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Pairwise Beta posteriors for dueling bandits |
| `BWDModel` | Assignment time | Via `assign_treatment` (`partial_fit` is no-op) | Custom `assign_treatment` | Covariate-adaptive balance via random walk |
| `TsallisInfModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Tsallis-INF for adversarial bandits |
| `LinearThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Per-arm Bayesian linear regression, contextual bandits |

### Adding a Built-in Model

The mixin approach above is recommended for third-party models. For models with fully JSON-serializable state — especially built-ins shipped with designate-core — implement `BaseModel` directly:

#### 1. Create the module

Add a new file in `designate/src/designate/models/` (e.g., `my_model.py`).

If your model updates state inside `assign_treatment()` rather than `partial_fit()`, set `update_semantics = UpdateSemantics.ASSIGNMENT_TIME`. If it never updates, set `STATIC`. The default `OUTCOME_TIME` is correct for models that learn from responses via `partial_fit()`.

```python
from typing import Any, ClassVar
from designate.models.base import BaseModel, UpdateSemantics

class MyModel(BaseModel):
    supported_structures: ClassVar[frozenset[str]] = frozenset({"discrete"})
    # update_semantics = UpdateSemantics.OUTCOME_TIME  # default; override if needed

    def __init__(self, *, alpha: float = 1.0, seed: int | None = None) -> None:
        super().__init__()
        self._alpha = alpha
        self.metadata.hyperparameters = {"alpha": alpha}

    def train(self, covariates, treatments, responses=None, **kwargs) -> None:
        self._is_trained = True
        self.metadata.n_training_samples = len(treatments)

    def compute_treatment_probs(self, processed_covariates) -> dict[str, float]:
        return {"Control": 0.5, "Treatment": 0.5}

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "class": "MyModel",
            "config": {"alpha": self._alpha},
            "state": {},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MyModel":
        config = data.get("config", {})
        model = cls(alpha=config.get("alpha", 1.0))
        model._is_trained = True
        return model
```

#### 2. Register in `__init__.py`

Add the import and register in both registries:

```python
from designate.models.my_model import MyModel

class ModelType(StrEnum):
    # ... existing entries ...
    MY_MODEL = "my_model"

_MODEL_REGISTRY[ModelType.MY_MODEL] = MyModel
_CLASS_REGISTRY["MyModel"] = MyModel
```

Add `MyModel` to the `__all__` list.

#### 3. Add tests

Create `designate/tests/test_my_model.py` covering:

- Construction with default and custom hyperparameters
- `train` on sample data, verify `is_trained()` is `True`
- `compute_treatment_probs` returns valid probabilities (non-negative, sum to 1.0)
- Round-trip serialization: `from_dict(model.to_dict())` produces equivalent state
- `partial_fit` if supported (or verify it raises `NotImplementedError`)

#### 4. Add an Experiment API entry (built-in models only)

If your model is a built-in (shipped with designate-core), you must also register it in the high-level `Experiment()` API so users can use it interactively:

1. **Add a frozen dataclass** in `designate/src/designate/experiment.py` that exposes the model's user-facing hyperparameters:

    ```python
    @dataclass(frozen=True)
    class MyModel:
        alpha: float = 1.0
    ```

2. **Add it to the `ModelSpec` union type** so the `Experiment(model=...)` parameter accepts it.

3. **Add a case in `_model_to_config()`** to map the dataclass to a `ModelConfig` with the correct `type` and `hyperparameters`.

4. **Export** the dataclass from `designate/__init__.py`.

Without this step, users can still use the model via config files and the runner, but not via the interactive `Experiment()` API.

### Design Constraints

- **Numeric covariate interface**: Models receive covariates as `np.ndarray`, never as dicts with feature names. The service layer handles the dict-to-array conversion using the canonical feature ordering from config. Models should accept a `D` parameter for covariate dimension and should not store feature names.
- **JSON-serializable state**: `to_dict()` must return a dict that survives `json.dumps` / `json.loads`. Use `JoblibMixin` for non-serializable state (sklearn, XGBoost, etc.).
- **Constant memory**: Models should not store raw participant data. Store only sufficient statistics.
- **Deterministic from seed**: If the model uses randomness, accept a `seed` parameter and use `numpy.random.Generator` for reproducibility.
- **`class` key must match**: The `"class"` value in `to_dict()` must exactly match the class name in `_CLASS_REGISTRY`.
