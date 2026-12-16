# How Designate Works

Designate's API is small: assign a participant, submit an outcome, and occasionally train. Behind
those calls, each participant's raw features are transformed as they arrive, a model chooses a
treatment, and every model version is stored so the experiment can be audited and replayed. This page explains how the
pieces fit together. Each section links to a page with more detail.

## The Big Picture

```mermaid
flowchart LR
    app(["Your app<br/>or survey"]) <-->|"HTTP"| runner["designate-runner<br/>web service"]
    runner --> core["designate-core<br/>assignment, models,<br/>versions, storage"]
    core --> onorm["onorm<br/>online feature<br/>transforms"]
    core --> rec[("Experiment<br/>record")]
    rec --> analysis["designate-analysis<br/>audit, replay,<br/>inference"]
```

Designate is four Python packages:

| Package | Role |
|---------|------|
| `onorm` | Online transforms: scaling, winsorizing, quantiles, whitening, encoders, and the feature graph that chains them. Each transform learns one observation at a time in constant memory. |
| `designate-core` | The experiment itself: config, raw-feature schema, assignment models, versioning, database and storage. Includes the Python `Experiment` API. |
| `designate-runner` | The same experiment served over HTTP with FastAPI, with automatic background model updates. |
| `designate-analysis` | Post-hoc analysis: load participant data, check that assignments can be reproduced exactly, run randomization inference. |

## The Core Abstractions

| Concept | What it is | More |
|---------|------------|------|
| **Experiment** | One config: raw features, feature graph, treatments, outcome, assignment model and update schedule, plus the experiment seed. | [Configure an Experiment](../use/configuration.md) |
| **Participant** | One unit of assignment, identified by a client-supplied `participant_id`. Assigned exactly once. The record holds the raw features, the output features, the treatment, the assignment probabilities, the assigning version and, once submitted, the outcome. | [What Gets Recorded](#what-gets-recorded) |
| **Raw features** | The attributes submitted with an assignment request, declared under `raw_features:`. Each is validated and encoded as an input feature; nothing here is learned. | [Feature Graphs](feature-graph.md#raw-features) |
| **Feature graph** | A directed acyclic graph of online transforms that turns input features into the output features the model sees. Its state is the running statistics of each transform. | [Feature Graphs](feature-graph.md) |
| **Treatments** | What can be assigned: arms, pairs of arms for dueling designs, or batches of pairs for pair-batch designs. | [Config Schema](../reference/config-schema.md#treatments) |
| **Assignment model** | The design. Maps the output features to a probability for each treatment and draws one. Its state is its learned parameters, serialized to JSON. | [Assignment Models](models/index.md) |
| **Outcome** | The response recorded for a participant after assignment, with a server timestamp. Adaptive models learn from outcomes. | [Config Schema](../reference/config-schema.md#outcome) |
| **Model version** | An immutable snapshot of the assignment model and feature-graph state. Every assignment records the version that made it; every outcome records the first version that learned from it. | [Model Versions & Updates](model-versions.md) |

## Assigning and Learning

Designate runs two loops. Assignment happens live, one participant at a time, against the
currently active model version. Learning happens separately: outcomes accumulate in the database,
and an update trains a new version from them, which then replaces the active one.

```mermaid
flowchart LR
    cov(["raw features"]) --> fg["Feature graph"] --> active["Active model<br/>version"] --> trt(["treatment"])
    trt -. "logged" .-> db
    out(["outcome"]) --> db[("Database")] --> upd["Model update<br/>(background)"] --> new["New version"]
    new -->|"becomes active"| active
```

An assignment never reads past participants from the database: everything it needs is in the
active version and the feature graph. The probabilities logged with each assignment are exactly
the ones its treatment was drawn from, which is what valid inference for adaptive designs needs.

## What Gets Recorded

Everything the experiment does is written to the database as it happens, and every timestamp is
set by the server in UTC (stored as integer microseconds).

| Record | Holds |
|--------|-------|
| **Participant** (`participants`) | `raw_data`: the raw features as sent. `processed_data`: the output features, keyed by [feature name](feature-graph.md#feature-names). `treatment`, `assignment_probs` (the distribution it was drawn from) and `model_version` (the version that assigned it). Once submitted, `response` and its `response_time`, and `trained_version`, the first version that learned from it. `created_at` is the assignment time. |
| **Observation** (`observations`) | For pair-batch models, one row per keyed outcome (`participant_id`, `observation_id`), with `recorded_at` and its own `trained_version`. |
| **Model version** (`model_versions`) | The version's name and `version_time`, its kind (initial, incremental or full), how many responses (or observations) it learned from, and the feature-graph state. The assignment model's state is a JSON blob in model storage under the same name. |

Logging both the raw and the output features means an analysis has the values the client sent
alongside exactly what the model saw. See
[Model Versions & Updates](model-versions.md) for how versions link to responses, and
[Data Extraction & Replay](../use/analysis/data-and-replay.md) for loading these records.

## How the Model Learns

A **model version** is a snapshot of everything the assignment process has learned: the assignment
model's parameters and the running statistics of every feature-graph transform. Each version is named by
the server time at which it was recorded, stored as a JSON blob in model storage, and registered by
a row in the database. Versions are never modified or deleted.

```mermaid
flowchart LR
    v1["v1 · initial<br/>the prior"] --> v2["v2 · incremental"] --> v3["v3 · incremental"] --> v4["v4 · full"]
    r1(["new responses"]) --> v2
    r2(["new responses"]) --> v3
    r3(["all responses"]) --> v4
```

Models never change in place. When enough new responses have arrived (the counts are set in the
config's [`updates`](../reference/config-schema.md#updates) block), or a retrain is requested
explicitly, an update makes a new version and new assignments switch
to it. An **incremental** update takes an existing model and updates it with the new data points,
while a **full** retrain discards the existing model and retrains it on all data from scratch. See
[Model Versions & Updates](model-versions.md).

Two links tie the data to the versions. Each participant records the version that assigned them
(`model_version`), and each response records the first version that learned from it
(`trained_version`). An incremental update consumes exactly the responses that no version has
learned from yet, so nothing is counted twice or skipped.

## From Raw Features to Output Features

The [feature graph](feature-graph.md) turns what a client sends into what the model sees, in three
parts: **raw features** are declared under `raw_features:` and encoded as input features;
**transforms** under `transforms:` apply steps such as winsorizing, z-scoring or whitening, each
taking raw features or earlier transforms as input; and `output:` selects the **output features**
passed to the assignment model.

```mermaid
flowchart LR
    age([age]) --> age_w["age_w<br/>winsorize"]
    income([income]) --> income_w["income_w<br/>winsorize → standard"]
    country([country]) --> country_oh["country_oh<br/>one-hot"]
    member([member]) --> x
    age_w --> x["x<br/>whiten"]
    income_w --> x
    country_oh --> x
    x --> out[/"output features"/]
```

Every transform is learned online, one participant at a time, and keeps only running statistics.
Those statistics are saved with each model version. [Feature Graphs](feature-graph.md) covers the
syntax and how transforms learn; to pick steps, see
[Choose a Normalization](../use/choose-normalization.md).

## Two Ways to Run It

**In Python**, `Experiment()` runs everything in-process. Use it to design and simulate, or to embed
assignment in your own service. You call `train()` yourself.

```mermaid
flowchart LR
    nb["Notebook or script"] --> exp["Experiment()"] --> mem[("In-memory SQLite<br/>and storage, by default")]
```

**As a web service**, the runner exposes the same operations over HTTP, persists to PostgreSQL or
DoltgreSQL, and updates the model in the background on the schedule in your config. With
DoltgreSQL, every model version is also a database commit you can query later.

```mermaid
flowchart LR
    app["Your app"] -->|HTTP| runner["designate-runner<br/>(FastAPI)"]
    runner --> pg[("PostgreSQL or<br/>DoltgreSQL")]
    runner --> files[("Model storage")]
    pg --> lab["designate-analysis<br/>(JupyterLab)"]
    files --> lab
```

Both use the same services underneath, so an experiment behaves identically in either.

## Reproducibility

Every element of an experiment is logged with the time it occurred: each assignment (with its
raw features, output features, probabilities, treatment and assigning version), each outcome, and
each model version (with which responses it learned from; see
[What Gets Recorded](#what-gets-recorded)). The server sets every timestamp, so the log
records the true order of events and clients cannot back-date anything.

Randomness is part of that record too. Each assignment draws from a random number generator keyed
by the experiment seed and the participant, so a draw depends only on logged data, never on which
process served the request or when it restarted.

Together, these make the whole experiment deterministically replayable: re-running the logged
events in order rebuilds every model version and reproduces every probability and treatment
exactly. The analysis package uses this to audit an experiment, and replays it under other seeds
for randomization inference. See [Reproducibility](reproducibility.md).

## Going Deeper

- [Architecture](../development/architecture.md) and [Internals](../development/internals.md): services, storage and the database at the implementation level.
- [Custom Models](../development/custom-models.md): the model contract, for writing your own.
