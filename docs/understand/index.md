# How Designate Works

Designate's API is small: assign a participant, submit an outcome, and occasionally train. Behind
those calls, covariates are transformed as they arrive, a model chooses a treatment, and every
model version is stored so the experiment can be audited and replayed. This page explains how the
pieces fit together. Each section links to a page with more detail.

## The Big Picture

```mermaid
flowchart LR
    client(["Your app or survey"])
    subgraph core["designate-core"]
        direction LR
        pre["Covariate schema<br/>validate + encode"]
        fg["Feature graph<br/>(onorm)<br/>transform + learn"]
        model["Assignment model<br/>choose a treatment"]
        pre --> fg --> model
    end
    db[("Database<br/>participants, versions")]
    store[("Model storage<br/>one blob per version")]
    analysis["designate-analysis<br/>load, replicate, replay"]

    client -->|"covariates"| pre
    model -->|"treatment"| client
    model --> db
    client -->|"outcome"| db
    db -->|"untrained responses"| update["Model update"]
    update --> store
    update --> db
    db --> analysis
    store --> analysis
```

Designate is four Python packages:

| Package | Role |
|---------|------|
| `onorm` | Online transforms: scaling, winsorizing, quantiles, whitening, encoders, and the feature graph that chains them. Each transform learns one observation at a time in constant memory. |
| `designate-core` | The experiment itself: config, covariate schema, assignment models, versioning, database and storage. Includes the Python `Experiment` API. |
| `designate-runner` | The same experiment served over HTTP with FastAPI, with automatic background model updates. |
| `designate-analysis` | Post-hoc analysis: load participant data, check that assignments can be reproduced exactly, run randomization inference. |

## The Core Abstractions

These are the ideas worth keeping in mind when you reason about an experiment.

| Concept | What it is | More |
|---------|------------|------|
| **Experiment** | One config: covariates, features, treatments, outcome, model and update schedule. | [Configure an Experiment](../use/configuration.md) |
| **Participant** | One unit of assignment, named by your `participant_id`. Assigned once; their treatment can be looked up again. | [REST API](../reference/rest-api.md) |
| **Covariates** | What you send about a participant. The schema only validates and encodes them; it never learns. | [Feature Graphs](feature-graph.md#covariates) |
| **Feature graph** | A graph of online transforms that turns covariates into the model's input vector, updating its statistics with every participant. | [Feature Graphs](feature-graph.md), [Normalization](normalization.md) |
| **Treatments** | The arms you assign: labels, or pairs of labels for pairwise designs. | [Config Schema](../reference/config-schema.md#treatments) |
| **Assignment model** | The design: maps a feature vector to treatment probabilities and draws a treatment. | [Assignment Models](models/index.md) |
| **Outcome** | The response you submit later. Adaptive models learn from it. | [Config Schema](../reference/config-schema.md#outcome) |
| **Model version** | A saved snapshot of the model and feature-graph state. Every assignment records the version that made it. | [Model Versions & Updates](model-versions.md) |

## Life of an Assignment

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as Designate
    participant G as Feature graph
    participant M as Model
    participant D as Database
    C->>S: assign(participant, covariates)
    S->>S: validate + encode against the covariate schema
    S->>G: encoded covariates
    G->>G: update running statistics
    G->>M: feature vector
    M->>M: compute probabilities, draw a treatment
    S->>D: covariates, features, treatment, probabilities, version
    S-->>C: treatment
    Note over C,D: later
    C->>S: submit outcome
    S->>D: response, with server timestamp
```

Everything in one assignment happens in a single call: there is no separate batch step. The server
sets every timestamp, so clients cannot back-date a record. The probabilities stored with each
assignment are exactly the ones the treatment was drawn from, which is what valid inference for
adaptive designs needs.

## From Covariates to Features

The feature graph is where covariates are cleaned, scaled and combined. Each node takes covariates
or other nodes as input and applies a chain of steps:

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

Every node learns online, from one participant at a time, and keeps only running statistics
(moments, quantile sketches, a covariance matrix). Its state is saved with each model version.
[Feature Graphs](feature-graph.md) covers the syntax and [Normalization](normalization.md) the
algorithms. To pick steps, see [Choose a Normalization](../use/choose-normalization.md).

## How the Model Learns

```mermaid
flowchart LR
    v1["v1 · initial"] --> v2["v2 · incremental"] --> v3["v3 · incremental"] --> v4["v4 · full"]
    a1(["assignments"]) -.- v1
    a2(["assignments"]) -.- v2
    a3(["assignments"]) -.- v3
    r1["responses used first by v2"] --> v2
    r2["responses used first by v3"] --> v3
```

Models never change in place. When enough new responses have arrived, an update makes a new
version and assignments switch to it. An **incremental** update adds exactly the responses no
version has used yet; a **full** retrain rebuilds from all of them. Each response records the first
version that learned from it (`trained_version`), so nothing is counted twice. See
[Model Versions & Updates](model-versions.md).

## Two Ways to Run It

```mermaid
flowchart TB
    subgraph py["In Python"]
        direction LR
        nb["Notebook or script"] --> exp["Experiment()"]
        exp --> mem[("In-memory SQLite<br/>+ storage, by default")]
    end
    subgraph web["As a web service"]
        direction LR
        app["Your app"] -->|HTTP| runner["designate-runner<br/>(FastAPI)"]
        runner --> pg[("PostgreSQL or<br/>DoltgreSQL")]
        runner --> files[("Model storage")]
        pg --> lab["designate-analysis<br/>(JupyterLab)"]
    end
```

- **Python.** `Experiment()` runs everything in-process. Use it to design and simulate, or to embed
  assignment in your own service. You call `train()` yourself.
- **Web service.** The runner exposes the same operations over HTTP, persists to PostgreSQL or
  DoltgreSQL, and updates the model in the background on the schedule in your config. With
  DoltgreSQL, every model version is also a database commit you can query later.

Both use the same services underneath, so an experiment behaves identically in either.

## Why You Can Trust the Record

Three records make an experiment reconstructible after the fact: the logged assignment
probabilities, the stored model versions, and assignment randomness keyed by experiment seed and
participant. Together they let the analysis package replay an experiment and check that every
treatment and probability is reproduced exactly. See [Reproducibility](reproducibility.md).

## Going Deeper

- [Architecture](../development/architecture.md) and [Internals](../development/internals.md): services, storage and the database at the implementation level.
- [Custom Models](../development/custom-models.md): the model contract, for writing your own.
