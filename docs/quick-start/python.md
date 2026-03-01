# Quick Start: Python Library

Run an adaptive experiment entirely in Python — no server required.

## Install

```bash
pip install designate-core
```

This installs `designate-core` along with its dependency `onorm`.

## Define an Experiment

```python
from designate import (
    Experiment,
    Numeric,
    Categorical,
    DiscreteTreatments,
    ThompsonSampling,
    BinaryOutcome,
)

exp = Experiment(
    treatments=DiscreteTreatments(labels=("control", "treatment")),
    covariates={
        "age": Numeric(min=18, max=80),
        "income": Numeric(),
        "country": Categorical(values=("us", "uk", "de")),
    },
    name="my-first-experiment",
    model=ThompsonSampling(prior_alpha=1.0, prior_beta=1.0),
    outcome=BinaryOutcome(),
    seed=42,
)
```

Sensible defaults are built in — `ThompsonSampling()` and `BinaryOutcome()` are the defaults if omitted. In-memory SQLite and in-memory storage are used automatically.

## Assign a Treatment

```python
result = exp.assign("user-001", {"age": 32, "income": 50_000, "country": "us"})
print(result.label)  # "control" or "treatment"
```

The `assign` method validates covariates, normalizes them incrementally, computes treatment probabilities from the current model, samples a treatment, and persists the result.

## Record an Outcome

```python
exp.submit_outcome("user-001", 1)  # 1 = success, 0 = failure
```

## Retrain the Model

After collecting outcomes, retrain to update the model's posteriors:

```python
version = exp.train()
print(f"New model version: {version}")
```

The model shifts assignment probabilities toward better-performing treatments. Assign more participants to see the adaptation in action:

```python
result = exp.assign("user-002", {"age": 45, "income": 60_000, "country": "uk"})
```

## Look Up a Treatment

```python
treatment = exp.get_treatment("user-001")
print(treatment.label)
```

## Inspect Probabilities

Preview what the model would assign without creating a participant record:

```python
probs = exp.predict({"age": 55, "income": 70_000, "country": "de"})
print(probs)  # {"control": 0.48, "treatment": 0.52}
```

Check how many participants have been assigned:

```python
print(exp.n_participants)
```

## Next Steps

- [Experiment API Example](../examples/experiment-api.ipynb) — Interactive notebook walkthrough with the high-level API
- [Power-User Example](../examples/power-user.ipynb) — Full notebook walkthrough with services, backends, and models
- [Choosing a Model](../design/models/index.md) — Compare assignment models
- [Experiment Configuration](../configure/experiments.md) — YAML config examples for the runner
- [Quick Start: Online (Runner)](runner.md) — Deploy as a web service
