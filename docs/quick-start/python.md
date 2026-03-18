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

Now that you can assign treatments, the natural next question is "how do I go from here to a complete experiment with valid conclusions?"

- [End-to-End Experiment](../examples/end-to-end.ipynb) — Walk through the full lifecycle: assign, collect outcomes, retrain, analyze, and draw conclusions
- [Choosing a Model](../design/models/index.md) — Thompson Sampling is just one option — compare all six models
- [Experiment API Example](../examples/experiment-api.ipynb) — Interactive notebook walkthrough with the high-level API
- [Quick Start: Online (Runner)](runner.md) — Deploy as a web service instead of running in Python
