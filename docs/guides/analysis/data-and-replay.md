# Data Extraction & Replay

The `analysis.data` module provides data extraction utilities for connecting to
designate's database and storage backends, loading participant data, and
accessing model state. The `analysis.replay` module then takes that data and
estimates marginal treatment probabilities by replaying the assignment pipeline.
This page covers the full workflow: connect, load, replay.

## Connecting

### Database

`connect_db` creates a database backend from a connection URL. SQLite,
PostgreSQL, and DoltgreSQL (`dolt://`) URLs are supported.

```python
from analysis.data import connect_db

# DoltgreSQL (production with time-travel)
db = connect_db("dolt://designate:secret@localhost:5432/designate")

# PostgreSQL (typical when connecting to a running experiment)
db = connect_db("postgresql://designate:secret@localhost:5432/designate")

# SQLite (local files or in-memory)
db = connect_db("sqlite:///path/to/experiment.db")
```

Returns a `DatabaseBackend` instance.

### Storage

`connect_storage` creates a filesystem storage backend for model artifacts.

```python
from analysis.data import connect_storage

storage = connect_storage("/data/model_storage")
```

Returns a `FilesystemStorage` instance.

## Loading Participants

`load_participants` queries the participant table and returns a `ParticipantData`
instance sorted by assignment time (`created_at`). This is the primary entry
point for feeding data to the replay engine.

```python
from analysis.data import load_participants

participants = load_participants(db)
len(participants)  # number of participants
```

### `ParticipantData`

A structured dataclass carrying covariates, outcomes, and timestamps:

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | `list[str]` | Unique participant identifiers |
| `covariates` | `list[dict[str, Any]]` | Raw covariate dicts |
| `treatments` | `list[str \| None]` | Assigned treatment labels |
| `responses` | `list[Any]` | Outcomes (`None` if not yet observed) |
| `created_at` | `list[str \| None]` | Assignment timestamps (ISO 8601 UTC) |
| `response_time` | `list[str \| None]` | Outcome timestamps (ISO 8601 UTC) |
| `extra` | `dict[str, list[Any]]` | Additional columns requested via `extra_columns` |

For ad-hoc pandas analysis:

```python
df = participants.to_dataframe()
df[df.treatment == "A"].describe()
```

For manual construction (simulations, testing):

```python
from analysis.data import ParticipantData

participants = ParticipantData.from_covariates(
    covariates=[{"age": 32}, {"age": 45}],
    responses=[1.0, 0.0],
)
```

### Extra Columns

For analysis needing additional database columns (`processed_data`,
`assignment_probs`, `model_version`), pass `extra_columns`:

```python
participants = load_participants(db, extra_columns=["processed_data", "assignment_probs"])

# Access via the extra dict
participants.extra["processed_data"]  # list of processed covariate dicts

# Or convert to DataFrame (extra columns are included automatically)
df = participants.to_dataframe()
df["assignment_probs"]
```

## Loading Model State

### Specific or Latest Version

`load_model` deserializes a model snapshot from storage.

```python
from analysis.data import load_model

# Latest version
model = load_model(storage)

# Specific version
model = load_model(storage, version="v20260215T120000")
```

Returns a `BaseModel` instance with the full internal state restored.

### Listing Versions

`list_versions` returns all available version strings in chronological order.

```python
from analysis.data import list_versions

versions = list_versions(storage)
# ["v20260215T120000", "v20260216T080000", ...]
```

## Loading Normalizer State

`load_normalizer` deserializes normalizer state from storage.

```python
from analysis.data import load_normalizer

normalizer = load_normalizer(storage)
```

The return type depends on how normalization was configured for the experiment:

- **Pipeline** — returned when the experiment uses a shared normalizer pipeline
  across all covariates.
- **dict[str, Normalizer]** — returned when the experiment uses per-covariate
  normalizers. Keys are covariate names.

Pass `version` to load a specific snapshot:

```python
normalizer = load_normalizer(storage, version="v20260215T120000")
```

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

## Update Semantics and Replay

The replay engine handles different model types automatically based on their
[update semantics](../../development/custom-models.md#update-semantics):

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
