# Model System

The model system is designate's primary extension point. All treatment assignment models implement the `BaseModel` interface, register themselves in a class registry, and serialize to a JSON-compatible envelope format for storage and versioning.

Source files:

- `designate/src/designate/models/base.py` — `BaseModel` abstract base class, `ModelMetadata`
- `designate/src/designate/models/__init__.py` — registries, `ModelType` enum, `register_model`
- `designate/src/designate/models/serialization.py` — envelope serialization

For choosing between the built-in models from a user perspective, see [Choosing a Model](../design/models/index.md).

## BaseModel Interface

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

### Optional Methods

**`partial_fit(covariates, treatment, response=None)`** — Online learning entry point for a single observation. Covariates are a 1-D `np.ndarray`. The default raises `NotImplementedError`. Models that are naturally online (Thompson Sampling, BWD) should override this. `ModelUpdateService` catches `NotImplementedError` and falls back to full retrain automatically.

**`assign_treatment(covariates) → AssignmentResult`** — The default implementation calls `compute_treatment_probs` and samples from the distribution. Models where assignment is inseparable from state update (e.g., BWD's random walk) should override `assign_treatment` to combine sampling with state update. BWD also provides a read-only `compute_treatment_probs` for inspection without mutating walk state.

### Class Variables

**`supported_structures`** — A `frozenset[str]` declaring which treatment structures the model supports (e.g., `{"discrete"}`, `{"discrete", "factorial"}`). Defaults to `{"discrete"}`.

#### Update Semantics

**`update_semantics`** — A `ClassVar[UpdateSemantics]` declaring when the model's internal state is updated with new information:

| Value | Meaning | Training order | Includes unresponded? |
|-------|---------|---------------|----------------------|
| `STATIC` | Never updates | N/A | N/A |
| `ASSIGNMENT_TIME` | Updates in `assign_treatment()` | `created_at` | Yes |
| `OUTCOME_TIME` | Updates in `partial_fit()` | `response_time` | No |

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

### Metadata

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

## Model Registry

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

### Registering a Custom Model

```python
from designate.models import ModelType, register_model

register_model(ModelType("my_model"), MyModel)
```

`register_model` adds the class to both registries, so it can be instantiated from config (`model.type: my_model`) and deserialized from storage.

## Serialization

Models are serialized through a two-layer process:

1. **Model layer**: `model.to_dict()` produces a dict with `version`, `class`, `config`, and `state` keys.
2. **Envelope layer**: `serialize_model(model)` wraps the dict in a versioned envelope (see [Storage Backends](storage.md#serialization-envelope)).

Deserialization reverses this:

1. `deserialize_model(data)` parses the envelope, identifies the `format` and `class`.
2. For JSON payloads, it calls `model_from_dict(payload)`.
3. `model_from_dict` looks up the class in `_CLASS_REGISTRY` and calls `cls.from_dict(data)`.

The `peek_envelope(data)` function reads envelope metadata (`format_version`, `format`, `class`) without deserializing the payload — useful for inspecting stored models.

## Built-in Models

| Model | Updates at | Online | Assignment | Key Idea |
|-------|-----------|--------|------------|----------|
| `FixedProbabilityModel` | Never | No | Probability sampling | Static probabilities, no learning |
| `ThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Beta-Bernoulli posteriors, adapts to outcomes |
| `DoubleThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Pairwise Beta posteriors for dueling bandits |
| `BWDModel` | Assignment time | Via `assign_treatment` (`partial_fit` is no-op) | Custom `assign_treatment` | Covariate-adaptive balance via random walk |
| `TsallisInfModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Tsallis-INF for adversarial bandits |
| `LinearThompsonSamplingModel` | Outcome time | Yes (`partial_fit`) | Probability sampling | Per-arm Bayesian linear regression, contextual bandits |

## Adding a New Model

There are two approaches depending on whether your model state is JSON-serializable.

### Using mixins (recommended for third-party models)

If your model wraps a non-JSON-serializable object (e.g., an sklearn estimator), use the **mixin system**. See the full guide: [Custom Models](custom-models.md).

Mixins let you compose serialization and exploration policy:

```python
from designate.models.base import BaseModel
from designate.models.mixins import BootstrapTSMixin, EpsGreedyMixin, JoblibMixin

# Epsilon-greedy with joblib serialization
class RFEpsGreedy(JoblibMixin, EpsGreedyMixin, BaseModel):
    _joblib_state_attributes = ("_model",)

    def __init__(self, treatment_labels, epsilon=0.1, ...):
        super().__init__()
        self.epsilon = epsilon
        ...

    def score_treatments(self, processed_covariates):
        ...  # deterministic prediction

    def train(self, covariates, treatments, responses=None, **kwargs):
        ...  # fit the model

    def get_config(self):
        return {"treatment_labels": ..., "epsilon": ...}

# Bootstrap Thompson Sampling (Eckles & Kaptein, 2014)
class BootstrapBeta(BootstrapTSMixin, BaseModel):
    def __init__(self, treatment_labels, n_replicas=100, seed=None, ...):
        super().__init__()
        self.n_replicas = n_replicas
        self._rng = np.random.default_rng(seed)
        ...

    def score_replica(self, covariates, replica_idx):
        ...  # point estimates from one replica

    def update_replica(self, replica_idx, covariates, treatment, response, weight):
        ...  # weighted update to one replica

    def init_replicas(self):
        ...  # reset all replicas to priors
```

### From scratch (JSON-serializable state)

For models whose state can be fully represented in JSON:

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
