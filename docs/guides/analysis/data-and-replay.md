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

# SQLite: three slashes for a relative path, four for an absolute one
db = connect_db("sqlite:///experiment.db")           # ./experiment.db
db = connect_db("sqlite:////data/experiment.db")     # /data/experiment.db
```

Returns a `DatabaseBackend` instance. A database created by an older release of Designate is
rejected with a `RuntimeError`.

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
| `created_at` | `list[datetime \| None]` | Assignment times (timezone-aware, UTC) |
| `response_time` | `list[datetime \| None]` | Times the responses were recorded (timezone-aware, UTC) |

Both timestamps are set by the server when the row is written; clients cannot supply them.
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
`assignment_probs`, `model_version`, `trained_version`), pass `extra_columns`:

```python
participants = load_participants(db, extra_columns=["processed_data", "assignment_probs"])

# Access via the extra dict
participants.extra["processed_data"]  # list of {feature name: value} dicts

# Or convert to DataFrame (extra columns are included automatically)
df = participants.to_dataframe()
df["assignment_probs"]
```

## Model Versions

The database records every model version in the `model_versions` table, and storage holds one model
blob per version. Each participant row carries two version columns:

- `model_version` — the version that assigned the participant.
- `trained_version` — the first version whose training used the participant's response, or `None`
  if no version has used it yet. Incremental updates consume exactly the responses with no
  `trained_version`, so each response enters incremental updates once.

### Listing Versions

`list_versions` returns the `ModelVersion` rows, oldest first:

```python
from analysis.data import list_versions

for v in list_versions(db):
    print(v.version, v.version_time, v.kind, v.n_responses)
# v20260215T120000000000  2026-02-15 12:00:00+00:00  initial      0
# v20260215T180000000000  2026-02-15 18:00:00+00:00  incremental  50
```

| Field | Type | Description |
|-------|------|-------------|
| `version` | `str` | Version identifier, also the model blob's storage key |
| `version_time` | `datetime` | When the version was recorded (UTC) |
| `kind` | `VersionKind` | `initial` (the prior), `full` (rebuilt from all data) or `incremental` (previous version plus new responses) |
| `n_responses` | `int` | Total responses the model had learned from |
| `preprocessor` | `str \| None` | JSON of the feature graph state saved with the version |

### Loading a Model

`load_model` reads a version's blob from storage and deserializes it. Which versions exist is read
from the database.

```python
from analysis.data import load_model

model = load_model(db, storage)                                 # latest version
model = load_model(db, storage, version="v20260215T120000000000")
```

Returns a `BaseModel` instance with its full internal state restored.

### Loading the Preprocessor

`load_preprocessor` rebuilds the experiment's feature graph from its config and restores the state
stored with a version:

```python
from analysis.data import load_preprocessor
from designate.config import load_config

config = load_config("experiment.yaml")
pre = load_preprocessor(config, db)                              # latest version
pre = load_preprocessor(config, db, version="v20260215T120000000000")

pre.feature_names                        # model-input column names
pre.transform({"age": 32, "score": 0.8}) # feature vector, without updating state
```

It raises `RuntimeError` if no state was stored with the version, and `ValueError` if the stored
state belongs to a different feature graph than `config` describes.

## Logged assignments and factual propensities

Every assignment records the probability vector that was in force at the moment it was made. This is
written to the `assignment_probs` column from `BaseModel.last_assignment_probs`, before any state
update triggered by that assignment.

These logged values are the **factual propensities**: for participant $i$ assigned treatment $A_i$,
$e_i = \Pr(A_i \mid \mathcal{H}_{i-1}, X_i)$ conditional on the history that actually preceded them.
They are what IPW and AIPW estimators for adaptive experiments require
([Hadad et al. 2021](https://doi.org/10.1214/21-AOS2060);
[Zhan et al. 2021](https://arxiv.org/abs/2106.02029)).

```python
participants = load_participants(db, extra_columns=["assignment_probs"])

probs = participants.extra["assignment_probs"]
e = [p[t] for p, t in zip(probs, participants.treatments)]   # factual propensity per participant
```

For BWD these values are exact. `compute_treatment_probs` reads each walker's pre-update state, and
only walkers on the assignment path advance, so the recorded probability is the true conditional
assignment probability rather than an approximation. For Thompson Sampling, Linear Thompson
Sampling and Double Thompson Sampling the vector is a Monte Carlo estimate (1000 draws for Thompson
Sampling, `n_mc` for the others), so propensities are quantized to multiples of the inverse draw
count; check for zero or near-zero values before inverting them. For Double Thompson Sampling the
keys are pair labels such as `"A,B"`, matching the stored treatment.

!!! warning "Check positivity before weighting"

    Adaptive models can drive an arm's probability arbitrarily close to zero. When the model update
    service reads logged propensities for training, it treats values outside $(0, 1]$ as missing;
    your analysis should apply a comparable rule. Inverting a propensity of $10^{-4}$ gives one participant a weight of
    10,000 and will dominate any estimate.

### A worked estimator

The normalized (Hájek) estimator of the mean outcome under arm $a$:

$$\hat{\mu}_a^{\text{H\'ajek}} = \frac{\sum_i \mathbb{1}\{A_i = a\}\, Y_i / e_i}{\sum_i \mathbb{1}\{A_i = a\}\, / e_i}$$

```python
import numpy as np

Y = np.array(participants.responses, dtype=float)
A = np.array(participants.treatments)
e = np.array([p[t] for p, t in zip(probs, A)], dtype=float)

for label in set(A):
    m = (A == label) & np.isfinite(Y)
    w = 1.0 / e[m]
    hajek = np.average(Y[m], weights=w)          # normalized — weights sum to 1
    ht = (Y[m] * w).sum() / len(Y)               # Horvitz-Thompson — divides by total N
    print(label, hajek, ht)
```

The two differ. **Horvitz–Thompson** divides by the total sample size and is unbiased for
$E[Y(a)]$ under correct propensities, but has high variance when some $e_i$ are small.
**Hájek** divides by the sum of weights; it is only consistent, not unbiased, but is far more stable
and is invariant to a constant rescaling of the weights. `np.average(..., weights=...)` computes the
Hájek estimator — label it as such rather than calling it Horvitz–Thompson.

Both target $E[Y(a)]$ under consistency, positivity, and sequential ignorability given the recorded
history. Under adaptive assignment the classical variance formulas do not apply; use the
adaptively-weighted constructions of Hadad et al. or Zhan et al. for confidence intervals.

## What replay is for

Replay re-runs the assignment mechanism under fresh random draws and, optionally, permuted arrival
orders. It answers questions about the **design**:

- How much does a participant's assignment probability depend on when they arrived?
- How much covariate imbalance would BWD have produced across orderings?
- How would a different configuration have behaved on this covariate stream?

!!! danger "Do not use replay output as propensities for IPW"

    Earlier versions of this page recommended replay's marginal probabilities as the weights for IPW.
    That guidance was wrong and has been removed.

    Within a replication, `run_replication` samples a **counterfactual** treatment
    (`model.assign_treatment(...)`) and then feeds the participant's **factual** observed response to
    `partial_fit` under that counterfactual treatment. The model is therefore updated with an
    outcome that was never observed under the arm it is being attributed to. Doing this is only
    justified under a sharp null ($Y_i(a) = Y_i$ for all $a$) or an explicit potential-outcome model,
    and Designate assumes neither.

    The averaged `marginal_probs` are consequently not the propensities any adaptive-inference result
    is stated for. Hadad et al. and Zhan et al. both condition on the realized history; averaging
    over counterfactual histories targets a different quantity, and one whose relationship to
    $E[Y(a)]$ is undefined without further assumptions.

    Use the logged `assignment_probs` described above instead.

The workflow for loading data and running replications:

```python
from analysis.data import connect_db, load_participants
from analysis.replay import replay
from designate.config import load_config

db = connect_db("postgresql://...")
config = load_config("experiment.yaml")
participants = load_participants(db)

result = replay(config, participants, n_replications=1000)
```

## Model Types and Replay

The replay engine handles different model types automatically based on their base class:

- **Assignment-time models** (BWD) update state during each assignment call.
  Shuffling arrival order produces different walk states, which is exactly
  what's needed to integrate out order dependence.
- **Incremental outcome models** (Thompson Sampling, Double Thompson Sampling, Tsallis-INF, Linear
  Thompson Sampling) receive outcome feedback after each assignment within the replication
  ("immediate outcome" model), weighted by the propensity of the replayed assignment. Note that the response fed back is the participant's factual response paired with a
  counterfactual treatment — see the warning above. It also assumes outcomes arrive immediately,
  which no real experiment with delayed feedback satisfies.
- **Static models** (Fixed Probability) never update. Probabilities are constant
  across all orderings.

You don't need to configure this. An outcome model that is not an `IncrementalModel` cannot be
replayed and raises `TypeError`.

For Double Thompson Sampling the response fed back is the participant's recorded winner. A replayed
pair that does not contain that arm makes the update raise `ValueError`, and replayed pairs differ
from the ones shown, so replaying recorded DTS data fails unless every response is `"tie"` or
`None`.

## Single Replication

`run_replication` runs one full assignment sequence through the production
pipeline: a fresh feature graph and a fresh model at its prior, then for each participant
transform → compute probabilities → assign. For incremental outcome models, it also feeds each
participant's response to the model after assignment.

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
| `treatment_labels` | `list[str]` | Assignment labels for the columns of `probs`: arm labels, or every `"A,B"` pair for Double Thompson Sampling |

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
| `treatment_labels` | `list[str]` | Assignment labels for the columns of `marginal_probs`: arm labels, or every `"A,B"` pair for Double Thompson Sampling |
| `marginal_probs` | `ndarray` | Mean treatment probabilities averaged over replications, shape `(n_participants, n_treatments)` |
| `assignment_counts` | `ndarray` | Number of times each treatment was assigned per participant, shape `(n_participants, n_treatments)` |
| `n_replications` | `int` | Total replications executed |

### Shuffle Modes

- **`shuffle=True`** (default): varies both participant order and model seed
  each replication. Produces order-averaged marginal probabilities, for
  characterizing how order-sensitive the design is. Not propensities for IPW.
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
ax.set_title("Order-averaged assignment probabilities (1000 replications)")
plt.show()
```

!!! note
    `matplotlib` is not installed by default. Install the plotting extra:
    `pip install designate-analysis[plotting]`
