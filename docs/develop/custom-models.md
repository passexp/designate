# Custom Models

Designate's mixin system lets you build custom assignment models from composable building blocks. You define your core ML logic; mixins handle serialization and exploration policy.

## Mixins

| Mixin | What it provides | What you implement |
|-------|------------------|--------------------|
| `EpsGreedyMixin` | `compute_treatment_probs` (epsilon-greedy exploration) | `score_treatments(covariates) → dict[str, float]`, `self.epsilon` |
| `JoblibMixin` | `to_dict` / `from_dict` (joblib serialization) | `get_config() → dict`, `_joblib_state_attributes` class var |

You can use one or both. Combine them via multiple inheritance with `BaseModel` always last:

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

## How the Mixins Work

### EpsGreedyMixin

Given your `score_treatments` output, `compute_treatment_probs` returns:

- **Best treatment**: probability `(1 - epsilon) + epsilon / K`
- **All other treatments**: probability `epsilon / K`

where K is the number of treatments. When `epsilon=0` the policy is purely greedy; when `epsilon=1` it is uniform random.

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
