# Custom Models

Designate's mixin system lets you build custom assignment models from composable building blocks. You define your core ML logic; mixins handle serialization and exploration policy.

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

Regardless of update semantics, `compute_treatment_probs` must remain a **pure query** — it must not mutate learned parameters or counters. State changes should only happen in `assign_treatment` (for `ASSIGNMENT_TIME` models) or `partial_fit` (for `OUTCOME_TIME` models). See [Update Semantics](models.md#update-semantics) and [Mutation Contracts](models.md#mutation-contracts) for details.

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

- **Exploration**: `BootstrapTSMixin` generates Gamma-reweighted replicas and computes assignment probabilities from replica wins — no manual bookkeeping.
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

Custom models must be registered to be used in config-driven experiments or deserialized from storage:

```python
from designate.models import register_model

register_model("my_model", MyModel)
```

After registration, the model can be referenced in experiment config:

```yaml
model:
  type: my_model
  hyperparameters:
    epsilon: 0.1
    n_estimators: 200
```

## Covariate Data Format

Models receive covariates as `np.ndarray`:

- **`train(covariates, ...)`** — 2-D array of shape `(N, D)` where N is the number of observations and D is the covariate dimension.
- **`partial_fit(covariates, ...)`** — 1-D array of shape `(D,)` for a single observation.
- **`compute_treatment_probs(processed_covariates)`** — 1-D array of shape `(D,)`.

The service layer converts user-provided `dict[str, float]` covariates into arrays using a canonical feature ordering derived from the experiment config. Models should never store or depend on feature names — use the `D` constructor parameter to know the covariate dimension.

Covariate-free models (e.g., Thompson Sampling, Tsallis-INF) receive the covariates parameter but can ignore it.

## Experiment API Integration

If your model is a **built-in** shipped with designate-core, you must also add a high-level constructor in `designate/src/designate/experiment.py` so it works with the interactive `Experiment()` API. See [Adding a New Model — Step 4](models.md#4-add-an-experiment-api-entry-built-in-models-only) for details.

Third-party models registered via `register_model()` work with config files and the runner but do not need an Experiment API entry.
