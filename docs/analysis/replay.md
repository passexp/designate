# Replay Engine

The `analysis.replay` module estimates marginal treatment probabilities by
replaying the assignment pipeline with shuffled participant orderings and fresh
model seeds.

## Why Replay?

In adaptive experiments, treatment assignment probabilities depend on the order
participants arrive. A participant assigned early sees different model state
than one assigned late. This makes raw assignment probabilities
order-dependent and unsuitable for causal estimators like inverse probability
weighting (IPW).

Replay solves this by running many replications — each with a different random
participant ordering and model seed — and averaging the resulting probabilities.
The output is an order-independent marginal probability for each participant and
treatment, suitable for IPW and sensitivity analysis.

## Update Semantics and Replay

The replay engine handles different model types automatically based on their
[update semantics](../develop/models.md#update-semantics):

- **Assignment-time models** (BWD) update state during each assignment call.
  Shuffling arrival order produces different walk states, which is exactly
  what's needed to integrate out order dependence.
- **Outcome-time models** (Thompson Sampling, DTS, Tsallis-INF, Linear Thompson Sampling) receive outcome
  feedback after each assignment within the replication ("immediate outcome"
  model). Different orderings produce different outcome histories, yielding
  order-independent marginal probabilities suitable for IPW.
- **Static models** (Fixed Probability) never update. Probabilities are constant
  across all orderings.

You don't need to configure this — the engine reads `update_semantics` from
the model automatically.

## Getting Started

The typical workflow loads data from the experiment database and passes it
directly to the replay engine:

```python
from analysis.data import connect_db, load_participants
from analysis.replay import replay
from designate.config import load_config

db = connect_db("postgresql://...")
config = load_config("experiment.yaml")
participants = load_participants(db)

result = replay(config, participants, n_replications=1000)
```

## Single Replication

`run_replication` runs one full assignment sequence through the production
pipeline: preprocess → normalize → compute probabilities → assign. For
outcome-time models, it also feeds each participant's response to the model
after assignment.

```python
from analysis.data import ParticipantData
from analysis.replay import run_replication
from designate.config import load_config

config = load_config("experiment.yaml")
participants = ParticipantData.from_covariates(
    [{"age": 32, "score": 0.8}, {"age": 45, "score": 0.6}],
    responses=[1.0, 0.0],
)

result = run_replication(config, participants, seed=42)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `ExperimentConfig` | — | Experiment configuration |
| `participants` | `ParticipantData` | — | Structured participant data (covariates + responses) |
| `seed` | `int` | `42` | Random seed for the model |
| `order` | `list[int] \| None` | `None` | Processing order as participant indices. `None` uses original order `[0, 1, ..., n-1]` |

### `ReplicationResult`

| Field | Type | Description |
|-------|------|-------------|
| `order` | `list[int]` | Participant indices in the processing order used |
| `probs` | `ndarray` | Treatment probabilities at the moment of assignment, shape `(n_participants, n_treatments)`. Rows are in original participant order |
| `assignments` | `list[str]` | Treatment label assigned to each participant, in original order |
| `treatment_labels` | `list[str]` | Ordered treatment label names corresponding to columns of `probs` |

## Monte Carlo Replay

`replay` runs many replications, accumulating only marginal probabilities in
O(n_participants × n_treatments) memory regardless of how many replications
you run.

```python
from analysis.data import load_participants
from analysis.replay import replay

participants = load_participants(db)
result = replay(
    config=config,
    participants=participants,
    n_replications=1000,
    shuffle=True,
    seed=42,
)

print(result.treatment_labels)
# ["control", "treatment"]

print(result.marginal_probs.shape)
# (n_participants, n_treatments)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `ExperimentConfig` | — | Experiment configuration |
| `participants` | `ParticipantData` | — | Structured participant data |
| `n_replications` | `int` | `1000` | Number of Monte Carlo replications |
| `seed` | `int` | `42` | Master random seed for reproducibility |
| `shuffle` | `bool` | `True` | Permute participant order each replication. `False` keeps original order and varies only the model seed |
| `n_jobs` | `int` | `1` | Parallel workers. `1` runs sequentially; `> 1` uses `ProcessPoolExecutor` |

### `ReplayResult`

| Field | Type | Description |
|-------|------|-------------|
| `treatment_labels` | `list[str]` | Ordered treatment label names corresponding to columns of `marginal_probs` |
| `marginal_probs` | `ndarray` | Mean treatment probabilities averaged over replications, shape `(n_participants, n_treatments)` |
| `assignment_counts` | `ndarray` | Number of times each treatment was assigned per participant, shape `(n_participants, n_treatments)` |
| `n_replications` | `int` | Total replications executed |

### Shuffle Modes

- **`shuffle=True`** (default): varies both participant order and model seed
  each replication. Produces order-independent marginal probabilities — the
  standard choice for IPW estimators.
- **`shuffle=False`**: fixed original order, varies only the model seed.
  Useful for analyzing the assignment mechanism itself (e.g., how BWD
  probabilities evolve along a fixed sequence).

## Visualization Example

Plot per-participant marginal probabilities with matplotlib:

```python
import matplotlib.pyplot as plt

result = replay(config, participants, n_replications=1000)

fig, ax = plt.subplots()
for t, label in enumerate(result.treatment_labels):
    ax.plot(result.marginal_probs[:, t], label=label, alpha=0.7)

ax.set_xlabel("Participant index")
ax.set_ylabel("Marginal probability")
ax.legend()
ax.set_title("Treatment assignment probabilities (1000 replications)")
plt.show()
```

!!! note
    `matplotlib` is not installed by default. Install the plotting extra:
    `pip install designate-analysis[plotting]`
