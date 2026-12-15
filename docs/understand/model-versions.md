# Model Versions & Updates

A model in Designate never changes in place. Each time it learns, the result is saved as a new
**model version**, and assignments switch to it. Old versions are kept, so you can always say which
version assigned a participant and what that version knew.

## What a Version Holds

Each version has a name built from the time it was recorded, such as `v20260217T120000123456`.
It holds two things:

- the **model state**: the learned parameters of the assignment model, serialized to JSON and
  stored as a blob in model storage;
- the **feature-graph state**: the running statistics of every [feature graph](feature-graph.md)
  node at that moment, stored with the version's database row.

The database row in `model_versions` is what makes a version exist. Storage holds blobs by
version name only. Restoring both kinds of state reproduces the model exactly as it was.

## Kinds of Version

| Kind | Made by | Learns from |
|------|---------|-------------|
| `initial` | Startup, when the database has no versions yet | Nothing: the model's prior |
| `incremental` | An incremental update | The previous version, plus the responses no version has used yet |
| `full` | A full retrain | Every recorded response, from the prior |

Models that cannot update incrementally are rebuilt in full instead, and
[Fixed Probability](models/fixed-probability.md) never updates at all. Which models learn in which
way is listed under [Model Types](models/index.md#model-types).

## Which Version Learned from Which Response

Every participant row carries two version columns:

- `model_version`: the version that **assigned** the participant;
- `trained_version`: the **first** version that learned from the participant's response, or empty
  if none has yet.

A response belongs to the first version that trained on it. An incremental update reads exactly
the responses whose `trained_version` is empty, learns from them, and stamps them with its own
name in the same database transaction that records the version. Each response therefore enters the
incremental chain exactly once, including responses that arrive while an update is running.

```mermaid
flowchart LR
    v1["v1 · initial<br/>prior only"]
    r1["responses 1–50<br/>trained_version = v2"]
    v2["v2 · incremental"]
    r2["responses 51–100<br/>trained_version = v3"]
    v3["v3 · incremental"]
    r3["responses 101–…<br/>trained_version empty"]
    v1 --> v2 --> v3
    r1 -.-> v2
    r2 -.-> v3
    r3 -.->|next update| next(("…"))
```

A full retrain learns from every response, but stamps only those that no version had used before,
so `trained_version` always names the version where a response first entered a model.

## When Updates Happen

```mermaid
stateDiagram-v2
    [*] --> Serving: initial version recorded
    Serving --> Serving: assign participants
    Serving --> Updating: threshold reached, or train requested
    Updating --> Serving: new version recorded and loaded
```

- **Web service.** The runner counts responses (or observations, for pair-batch models) against
  the config's [`updates`](../reference/config-schema.md#updates) thresholds:
  `incremental_every` for incremental updates, `retrain_every` for full retrains, and an optional
  `final_update_at` milestone. It checks them in the background, or after every stored response with
  `mode: response_barrier`. `POST /train` forces a full retrain.
- **Python.** The `Experiment` API has no monitor: call `exp.train()` when you want a new version.

## Why It Works This Way

- **Auditability.** Every assignment can be traced to the exact model that made it.
- **Reproducibility.** Replay rebuilds every version from the same responses in the same order;
  see [Reproducibility](reproducibility.md).
- **Constant memory.** A version stores sufficient statistics, never participant history, so
  versions stay small however long the experiment runs.

The implementation (services, transactions, storage layout) is described in
[Architecture](../development/architecture.md#model-lifecycle).
