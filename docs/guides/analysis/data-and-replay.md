# Data Extraction & Replay

The `analysis.data` module provides data extraction utilities for connecting to
designate's database and storage backends, loading participant data, and
accessing model state. The `analysis.replay` module then re-runs the assignment
process on that data: exactly, to check that production can be reproduced, or
with other seeds, to get the design's randomization distribution under the
sharp null. This page covers the full workflow: connect, load, replay.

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

`load_participants` queries the assigned participants and returns a `ParticipantData`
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
| `processed` | `list[dict[str, float] \| None]` | The logged model input (`processed_data`), keyed by feature name |
| `assignment_probs` | `list[dict[str, float] \| None]` | The logged assignment probabilities |
| `model_version` | `list[str \| None]` | The version that assigned the participant |
| `trained_version` | `list[str \| None]` | The first version that learned from the response |
| `extra` | `dict[str, list[Any]]` | Additional columns requested via `extra_columns` |
| `observations` | `list[ObservationRecord]` | Independently keyed outcomes of an observation-stream model, in first-recorded order (empty for other models) |

Both timestamps are set by the server when the row is written; clients cannot supply them.

For ad-hoc pandas analysis:

```python
df = participants.to_dataframe()
df[df.treatment == "A"].describe()
```

### Observations

`bt_set_disagreement` and `pairwise_rank_then_evaluate` record one outcome per pair instead
of one response per participant, so `responses` is all `None` and the outcomes are in
`participants.observations`. Each `ObservationRecord` has `participant_id`,
`observation_id` (the pair id), `response`, `recorded_at` (when the pair was first answered;
a revision keeps it) and `trained_version`.

```python
obs = participants.observations_to_dataframe()
obs.groupby("observation_id").response.mean()   # share of wins of each pair's first item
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

For analysis needing other database columns (for example `raw_data` variants a
custom backend adds), pass `extra_columns`; they land in `participants.extra` and in
`to_dataframe()`:

```python
participants = load_participants(db, extra_columns=["my_column"])
participants.extra["my_column"]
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
Sampling and Double Thompson Sampling the vector comes from `n_mc` Monte Carlo draws made once per
model version, from a generator keyed by the experiment seed and the version's training data.
The treatment is then drawn from that logged vector, so it is the exact assignment probability of
the design as run. Its values are multiples of `1/n_mc`, and an arm with probability zero is never
assigned. For Thompson Sampling and Double Thompson Sampling, every participant under a version
logs the same vector; for Linear Thompson Sampling it also depends on the participant's covariates.
Check for near-zero values before inverting them. For Double Thompson Sampling the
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

Replay re-runs the assignment process over the recorded participants, in the order they
arrived. It reuses what production logged: each participant's model input
(`processed_data`), the version that assigned them and the version that first learned from
their response. Two things make this reproducible:

- **Keyed randomness.** Every assignment draws from a generator keyed by
  `(experiment seed, participant_id)`, so it depends only on the model version's state, the
  covariates and the participant — not on restarts, reloads or which process served it. The
  experiment seed is stored in every model blob (`experiment_seed(db, storage)`).
- **The logged update schedule.** `Schedule.from_db` reads which responses each version
  learned from (`trained_version`), so the simulation rebuilds every version exactly as the
  update service did.

Replay has two uses:

- **Exact replication** (`replicate`): with the production seed, nothing differs from
  production, so every simulated treatment and probability must equal the logged one. Use
  it to audit an experiment.
- **The randomization distribution under the sharp null** (`replay`): the same simulation
  with other seeds. Responses are held fixed — each participant's logged response is reused
  whatever treatment the simulation assigns, which is exactly the sharp null
  $Y_i(a) = Y_i$ for all $a$. Evaluate a test statistic on each replication for
  randomization inference, or read the marginal assignment probabilities of the design.

!!! danger "Replay probabilities are not IPW propensities"

    The marginal probabilities from `replay` average over counterfactual histories
    generated under the sharp null. Adaptive-inference results (Hadad et al., Zhan et al.)
    condition on the realized history; use the logged `assignment_probs` for weighting.

Double Thompson Sampling logs the winner of the pair actually shown, which means nothing for a
different pair, so it supports exact replication only: `replay` raises `ValueError` as soon as a
simulated pair differs from the logged one for a participant whose response is learned from.
The same holds for `bt_set_disagreement` and `pairwise_rank_then_evaluate`, whose outcomes are
keyed by the pairs of the logged batch.

For those two models, `Schedule.from_db` also reads which version first learned from each
observation, and replication rebuilds every version from the observations in the order they
were first recorded, as the update service does. `pairwise_rank_then_evaluate` participants
get their position within the frozen version, so the evaluation schedule is reproduced. A
participant registered through a [uniform fallback](../../reference/rest-api.md#uniform-fallback-assignments)
was not assigned by any version and keeps its logged batch.

## Exact Replication

```python
from analysis.data import connect_db, connect_storage, load_participants
from analysis.replay import Schedule, replicate
from designate.config import load_config
from designate.services import experiment_seed

db = connect_db("postgresql://...")
storage = connect_storage("/data/model_storage")
config = load_config("experiment.yaml")

data = load_participants(db)
schedule = Schedule.from_db(db, data)
report = replicate(config, data, schedule, seed=experiment_seed(db, storage))

report.ok                       # True if every treatment and probability was reproduced
report.treatment_mismatches     # participant indices whose treatment differs
report.probability_mismatches   # ... whose logged probabilities differ (rtol=1e-9)
```

A mismatch means production did something the simulation does not: a config that differs from
the one the experiment ran with, a custom model whose training is not deterministic given its
seed, or rows edited in the database. For the pair-batch models there is one more cause: an
outcome revised after a version had learned from it, because replay sees only the latest value.

## Sharp-Null Randomization Distribution

```python
import numpy as np
from analysis.replay import Schedule, replay

def difference_in_means(result, data):
    y = np.array(data.responses, dtype=float)
    treated = np.array([a == "treatment" for a in result.assignments])
    responded = ~np.isnan(y)
    return y[treated & responded].mean() - y[~treated & responded].mean()

result = replay(
    config,
    data,
    Schedule.from_db(db, data),
    n_replications=1000,
    seed=42,
    statistic=difference_in_means,
)

observed = difference_in_means(replicate(config, data, schedule, seed=...).result, data)
p_value = np.mean(np.abs(result.statistics) >= abs(observed))
```

Replication *r* uses seed `seed + r + 1`; participants, their order, their responses and the
update schedule stay fixed. Memory is O(n_participants × n_labels) plus one float per
replication for the statistic.

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `ExperimentConfig` | — | Experiment configuration |
| `data` | `ParticipantData` | — | Participants in assignment order |
| `schedule` | `Schedule` | — | `Schedule.from_db(db, data)`, or `Schedule.from_updates(config, data)` for data without a logged schedule |
| `n_replications` | `int` | `1000` | Number of replications |
| `seed` | `int` | `42` | Base seed; replication *r* uses `seed + r + 1` |
| `statistic` | `Callable[[ReplicationResult, ParticipantData], float] \| None` | `None` | Evaluated on each replication; must be picklable when `n_jobs > 1` |
| `n_jobs` | `int` | `1` | Worker processes. `1` runs sequentially; `> 1` uses `ProcessPoolExecutor` |

Custom models registered in the calling process are also available to parallel
replay workers: replay serializes the selected model class with cloudpickle and
registers it when each worker starts. This includes classes defined in a notebook.
Any external libraries used by a custom model must also be installed in the
worker environment. The `statistic` callable must still be picklable when
`n_jobs > 1`.

### `ReplayResult`

| Field | Type | Description |
|-------|------|-------------|
| `treatment_labels` | `list[str]` | Labels for the columns: arm labels, or every `"A,B"` pair for Double Thompson Sampling |
| `marginal_probs` | `ndarray` | Mean assignment probabilities over replications, shape `(n_participants, n_labels)` |
| `assignment_counts` | `ndarray` | Times each label was assigned per participant |
| `n_replications` | `int` | Replications executed |
| `statistics` | `ndarray` | The statistic per replication (empty without one) |

## Single Simulation and Synthetic Data

`simulate(config, data, schedule, seed=...)` runs one replication and returns a
`ReplicationResult` (`probs`, `assignments`, `treatment_labels`, rows in participant order).

For data that was never served — a planned covariate stream, say — build `ParticipantData`
with `from_covariates`. Nothing was logged, so replay fits a fresh preprocessor on the raw
covariates, and `Schedule.from_updates(config, data)` gives the schedule production follows in
`updates.mode: response_barrier` if every response arrived right after its assignment: after each
response it checks the thresholds with the rule `MonitorService` applies (including
`updates.final_update_at`) and makes the update `ModelUpdateService` would make:

```python
from analysis.data import ParticipantData
from analysis.replay import Schedule, simulate

data = ParticipantData.from_covariates(
    [{"age": 32, "score": 0.8}, {"age": 45, "score": 0.6}],
    responses=[1.0, 0.0],
)
result = simulate(config, data, Schedule.from_updates(config, data), seed=0)
```

How each base type is simulated follows production:

- **Static models** (Fixed Probability) never change.
- **Assignment-time models** (BWD) learn from every assignment, in order.
- **Outcome models** are rebuilt at each full version from every response it used and
  updated at each incremental version with the responses it consumed, in assignment order.

Each version is built with `designate.services.build_version`, the function
`ModelUpdateService` uses, then serialized and reloaded as production stores and loads it; the
reloaded model assigns and is the base of the next incremental version.

Replay builds every version of every replication, so the per-version work of a model (for
example Thompson Sampling's `n_mc` posterior draws per arm) is paid once per version per
replication. With frequent versions and many replications, a smaller `n_mc` makes replay much
faster; for `replicate`, `n_mc` must be the value production used.

## Visualization Example

Plot per-participant marginal probabilities with matplotlib:

```python
import matplotlib.pyplot as plt

result = replay(config, data, schedule, n_replications=1000)

fig, ax = plt.subplots()
for t, label in enumerate(result.treatment_labels):
    ax.plot(result.marginal_probs[:, t], label=label, alpha=0.7)

ax.set_xlabel("Participant index")
ax.set_ylabel("Marginal probability")
ax.legend()
ax.set_title("Marginal assignment probabilities under the sharp null (1000 replications)")
plt.show()
```

!!! note
    `matplotlib` is not installed by default. Install the plotting extra:
    `pip install designate-analysis[plotting]`
