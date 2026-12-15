# How Designate Works

Designate's API is small: assign a participant, submit an outcome, and occasionally train. Behind
those calls, covariates are transformed as they arrive, a model chooses a treatment, and every
model version is stored so the experiment can be audited and replayed. This page explains how the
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
| `designate-core` | The experiment itself: config, covariate schema, assignment models, versioning, database and storage. Includes the Python `Experiment` API. |
| `designate-runner` | The same experiment served over HTTP with FastAPI, with automatic background model updates. |
| `designate-analysis` | Post-hoc analysis: load participant data, check that assignments can be reproduced exactly, run randomization inference. |

## The Core Abstractions

| Concept | What it is | More |
|---------|------------|------|
| **Experiment** | One config: covariates, feature graph, treatments, outcome, assignment model and update schedule, plus the experiment seed. | [Configure an Experiment](../use/configuration.md) |
| **Participant** | One unit of assignment, identified by a client-supplied `participant_id`. Assigned exactly once. The record holds the covariates, the model input, the treatment, the assignment probabilities, the assigning version and, once submitted, the outcome. | [REST API](../reference/rest-api.md) |
| **Covariates** | The raw attributes submitted with an assignment request. The covariate schema validates and encodes them and holds no learned state. | [Feature Graphs](feature-graph.md#covariates) |
| **Feature graph** | A directed acyclic graph of online transforms that turns encoded covariates into the model's input vector. Its state is the running statistics of each transform. | [Feature Graphs](feature-graph.md), [Normalization](normalization.md) |
| **Treatments** | The arms that can be assigned: labels, or pairs of labels for pairwise designs. | [Config Schema](../reference/config-schema.md#treatments) |
| **Assignment model** | The design. Maps a feature vector to a probability for each treatment and draws one. Its state is its learned parameters, serialized to JSON. | [Assignment Models](models/index.md) |
| **Outcome** | The response recorded for a participant after assignment, with a server timestamp. Adaptive models learn from outcomes. | [Config Schema](../reference/config-schema.md#outcome) |
| **Model version** | An immutable snapshot of the assignment model and feature-graph state. Every assignment records the version that made it; every outcome records the first version that learned from it. | [Model Versions & Updates](model-versions.md) |

## Assigning and Learning

Designate runs two loops. Assignment happens live, one participant at a time, against the
currently active model version. Learning happens separately: outcomes accumulate in the database,
and an update trains a new version from them, which then replaces the active one.

```mermaid
flowchart LR
    cov(["covariates"]) --> fg["Feature graph"] --> active["Active model<br/>version"] --> trt(["treatment"])
    trt -. "logged" .-> db
    out(["outcome"]) --> db[("Database")] --> upd["Model update<br/>(background)"] --> new["New version"]
    new -->|"becomes active"| active
```

An assignment never reads past participants from the database: everything it needs is in the
active version and the feature graph. The probabilities logged with each assignment are exactly
the ones its treatment was drawn from, which is what valid inference for adaptive designs needs.

## How the Model Learns

A **model version** is a snapshot of everything the assignment process has learned: the assignment
model's parameters and the running statistics of every feature-graph node. Each version is named by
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

## From Covariates to Features

The feature graph defines a directed acyclic graph defining all feature transformations that should
be performed. Each node can take raw feature data or the result from an earlier transformation.

```mermaid
flowchart LR
    age([age]) --> age_w["age_w<br/>winsorize"]
    income([income]) --> income_w["income_w<br/>winsorize → standard"]
    country([country]) --> country_oh["country_oh<br/>one-hot"]
    member([member]) --> x
    age_w --> x["x<br/>whiten"]
    income_w --> x
    country_oh --> x
    x --> out[/"model input"/]
```

Every node corresponds to a transformation which is learned online, one participant at a time.
Transformations keep only running statistics (specific to the transformation). State for each
transformation is saved as part of the model versioning system. [Feature Graphs](feature-graph.md)
covers the syntax and [Normalization](normalization.md) the algorithms. To pick steps, see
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
covariates, model input, probabilities, treatment and assigning version), each outcome, and each
model version (with which responses it learned from). The server sets every timestamp, so the log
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
