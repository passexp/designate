# Tutorial: Running an Experiment End to End

This tutorial walks through a complete adaptive experiment — from defining your design to analyzing results and drawing conclusions. By the end, you'll understand the full lifecycle of a Designate experiment.

We'll build a pricing experiment: an e-commerce company wants to find the best price point for a product, adapting assignments as outcomes arrive so that fewer customers see the worst prices.

## 1. Define the Experiment

Start by thinking about what you're testing and what you'll measure:

- **Treatments:** Three price points — $9, $19, and $29
- **Covariates:** Customer attributes that may affect purchasing behavior
- **Outcome:** Revenue per customer (continuous, $0–$100)
- **Model:** Thompson Sampling — adapts toward the best price as data arrives

```python
from designate import (
    Experiment,
    DiscreteTreatments,
    Numeric,
    Categorical,
    ThompsonSampling,
    ContinuousOutcome,
)

exp = Experiment(
    name="pricing-experiment",
    treatments=DiscreteTreatments(labels=("price_9", "price_19", "price_29")),
    covariates={
        "account_age_days": Numeric(min=0),
        "lifetime_purchases": Numeric(min=0),
        "region": Categorical(values=("us", "eu", "apac")),
    },
    model=ThompsonSampling(
        prior_alpha=1.0,
        prior_beta=1.0,
        outcome_min=0.0,
        outcome_max=100.0,
    ),
    outcome=ContinuousOutcome(min=0, max=100),
    seed=42,
)
```

At this point the model hasn't seen any data, so it assigns all three prices with roughly equal probability.

## 2. Assign Treatments

As customers arrive, assign each one a price based on their covariates:

```python
# First customer
result = exp.assign("customer-001", {
    "account_age_days": 365,
    "lifetime_purchases": 12,
    "region": "us",
})
print(f"Assigned: {result.label}")  # e.g., "price_19"
```

Behind the scenes, `assign()` does four things:

1. Validates and encodes the covariates
2. Normalizes numeric covariates incrementally (streaming, constant memory)
3. Samples from the model's current posterior to pick a treatment
4. Persists the assignment to the database

You can preview what the model would assign without creating a record:

```python
probs = exp.predict({
    "account_age_days": 100,
    "lifetime_purchases": 3,
    "region": "eu",
})
print(probs)  # {"price_9": 0.33, "price_19": 0.34, "price_29": 0.33}
```

Early on, these probabilities are nearly uniform. That changes after training.

## 3. Collect Outcomes

After each customer completes their session, record the outcome:

```python
exp.submit_outcome("customer-001", 19.0)   # bought at the assigned price
exp.submit_outcome("customer-002", 0.0)    # didn't buy
exp.submit_outcome("customer-003", 29.0)   # bought at full price
```

Outcomes must match the scale you defined — here, 0 to 100. If a customer didn't buy, the outcome is 0.

## 4. Retrain the Model

After collecting a batch of outcomes, retrain the model to update its beliefs:

```python
version = exp.train()
print(f"Model version: {version}")  # e.g., "v20260307T143022"
```

Training replays all participants with recorded outcomes, updating the Beta posteriors for each arm. After training, the model shifts assignment probability toward higher-performing prices.

You can see the effect immediately:

```python
probs = exp.predict({
    "account_age_days": 200,
    "lifetime_purchases": 5,
    "region": "us",
})
print(probs)  # e.g., {"price_9": 0.15, "price_19": 0.55, "price_29": 0.30}
```

The model now favors price_19 — it's seen the best outcomes there.

## 5. Iterate: Assign, Collect, Retrain

The experiment continues in a loop:

```python
import random

# Simulate 100 more customers
for i in range(100):
    pid = f"customer-{i + 10:04d}"
    covariates = {
        "account_age_days": random.randint(0, 1000),
        "lifetime_purchases": random.randint(0, 50),
        "region": random.choice(["us", "eu", "apac"]),
    }

    # Assign treatment
    result = exp.assign(pid, covariates)

    # Simulate outcome (in practice, this comes from your application)
    if result.label == "price_19":
        outcome = random.gauss(25, 10)  # best-performing price
    elif result.label == "price_9":
        outcome = random.gauss(15, 10)
    else:
        outcome = random.gauss(10, 15)

    outcome = max(0.0, min(100.0, outcome))
    exp.submit_outcome(pid, outcome)

# Retrain after the batch
exp.train()
```

Each time you retrain, the model becomes more confident. Assignment shifts further toward the best arm while still exploring the others enough to detect if things change.

## 6. Analyze Results

Once the experiment has enough data, use the analysis package to estimate treatment effects properly. Adaptive experiments require special estimators — naive difference-in-means is biased because the model deliberately assigns more participants to better arms.

### Load the Data

```python
from analysis.data import connect_db, load_participants
from designate.config import load_config

db = connect_db("sqlite:///designate.db")  # or your DoltgreSQL/PostgreSQL URL
participants = load_participants(db)
config = load_config("experiment.yaml")
```

**Note:** The `Experiment` class uses an in-memory SQLite database by default,
which is not accessible via `connect_db`. To analyze results after the fact,
configure the experiment with a file-backed database (e.g.
`sqlite:///designate.db`) or access the experiment object's database directly
via `exp.db`. For a production experiment using the runner, point to your
DoltgreSQL instance.

### Estimate Marginal Probabilities

The replay engine re-runs the assignment pipeline many times with shuffled participant orderings. This produces order-independent marginal probabilities suitable for inverse probability weighting (IPW):

```python
from analysis.replay import replay

result = replay(
    config=config,
    participants=participants,
    n_replications=1000,
    shuffle=True,
    seed=42,
)

print(result.treatment_labels)       # ["price_9", "price_19", "price_29"]
print(result.marginal_probs.shape)   # (n_participants, 3)
```

### Compute IPW Estimates

With marginal probabilities in hand, compute inverse probability weighted treatment effect estimates:

```python
import numpy as np

probs = result.marginal_probs       # (n, K)
labels = result.treatment_labels
Y = np.array(participants.responses)
T = np.array(participants.treatments)

# IPW estimate for each arm
for k, label in enumerate(labels):
    mask = T == label
    weights = 1.0 / probs[mask, k]
    ipw_mean = np.average(Y[mask], weights=weights)
    print(f"{label}: IPW mean = {ipw_mean:.2f}")
```

This accounts for the adaptive assignment mechanism. Arms that received more participants (because the model favored them) are down-weighted; arms that received fewer are up-weighted.

## 7. Draw Conclusions

Compare the IPW estimates across arms to identify the best treatment. In our pricing example, you might find:

- `price_9`: IPW mean revenue = $14.80
- `price_19`: IPW mean revenue = $24.50
- `price_29`: IPW mean revenue = $9.20

The $19 price point generates the most revenue. Because we used IPW estimation with marginal probabilities from the replay engine, this conclusion accounts for the adaptive assignment — unlike a naive comparison, which would be biased toward arms that received more traffic.

## Running This as a Web Service

Everything above also works through the runner API. The lifecycle is the same — only the interface changes:

| Step | Python API | Runner API |
|------|-----------|------------|
| Define experiment | `Experiment(...)` | `experiment.yaml` + `DESIGNATE_CONFIG` |
| Assign | `exp.assign(pid, covs)` | `POST /assign` |
| Record outcome | `exp.submit_outcome(pid, val)` | `POST /submit-response` |
| Retrain | `exp.train()` | `POST /train` |
| Analyze | Same analysis package | Same analysis package |

See the [Runner Quick Start](../quick-start/runner.md) for the HTTP workflow.

## Next Steps

- [Choosing a Model](../design/models/index.md) — pick the right model for your experiment (Thompson Sampling is just one option)
- [Experiment Configuration](../configure/experiments.md) — annotated YAML config examples for different experiment types
- [Replay Engine](../analysis/replay.md) — deep dive into Monte Carlo replay for valid inference
- [Deployment](../operate/deployment.md) — production setup with Docker, PostgreSQL, and monitoring
