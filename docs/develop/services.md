# Service Layer

The three core services in designate-core are **synchronous orchestrators** that coordinate models, storage, and the database. The runner wraps them in an async layer (`AsyncOrchestrator`) for deployment.

### Thread-safety contracts

| Service | Thread-safe? | Mechanism |
|---------|-------------|-----------|
| `AssignmentService` | **Yes** | Internal `threading.Lock` protects all mutable state (model, pipeline, normalizers). The read → assign → persist sequence is atomic. |
| `MonitorService` | **Yes** | Stateless after construction — all attributes are effectively immutable. |
| `ModelUpdateService` | **No** | Caller must synchronize. The `AsyncOrchestrator` serializes calls behind an `asyncio.Lock`. |

If you use these services **outside** the `AsyncOrchestrator`, `AssignmentService` and `MonitorService` are safe to call from multiple threads with no additional synchronization. `ModelUpdateService` requires external locking to prevent concurrent training.

Source files:

- `designate/src/designate/services/assignment.py` — `AssignmentService`
- `designate/src/designate/services/model_update.py` — `ModelUpdateService`
- `designate/src/designate/services/monitor.py` — `MonitorService`
- `runner/src/runner/orchestration.py` — `AsyncOrchestrator`

For the high-level architecture, see [Architecture](../design/architecture.md).

## AssignmentService

The hot path — every participant assignment flows through this service.

### Construction

```
AssignmentService(config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend)
```

On init, the service builds an onorm normalizer pipeline (or per-covariate normalizers) from the experiment config. It first attempts a single multi-dimensional `Pipeline`; if that fails (e.g., mixed normalization methods), it falls back to individual normalizers per covariate.

### Assignment Flow

`assign(participant_id, covariates) → AssignmentResult`:

```mermaid
flowchart TD
    A[Raw covariates] --> D[Preprocess: validate + encode]
    D --> B{Duplicate check}
    B -->|Existing| C[Return prior assignment]
    B -->|New| E{Normalizers configured?}
    E -->|Pipeline| F[partial_fit_transform via Pipeline]
    E -->|Per-covariate| G[partial_fit_transform per normalizer]
    E -->|None| H[Skip normalization]
    F --> I
    G --> I
    H --> I[model.assign_treatment]
    I --> J[upsert_participant to DB]
    J --> K[Return AssignmentResult]
```

Note: Preprocessing runs **before** the lock is acquired (it is a pure function with no shared state). The duplicate check, normalization, assignment, and persistence all run **inside** the lock to ensure the read→assign→persist sequence is atomic.

Key details:

- **Duplicate rejection**: If a `participant_id` already has a treatment in the database, the existing assignment is returned without re-running the model.
- **Preprocessing** (`preprocess_covariates`): Validates covariate types against the config schema, applies categorical encoding (one-hot or ordinal), and coerces values to their declared types. This is a pure function with no shared state.
- **Normalization**: Updates the normalizer's running statistics and transforms in one call (`partial_fit_transform`). This means the normalizer learns incrementally from each participant.
- **Assignment**: Calls `model.assign_treatment(processed_covariates)`. Most models use the default implementation (compute probabilities, then sample), but models like BWD override this entirely.
- **Persistence**: Writes `raw_data`, `processed_data`, `treatment`, `model_version`, and (when available) `assignment_probs` to the database.

### Read-Only Prediction

`predict(processed_covariates) → dict[str, float]`:

Computes treatment probabilities without assigning, mutating model state, or writing to the database. The `processed_covariates` argument should be the output of `preprocess_covariates` (already validated and encoded). Raises `RuntimeError` if no model is loaded.

### Properties

- `model_version → str | None`: The version string of the currently loaded model, or `None` if no model is loaded.

### Model Loading

`load_model(version=None)`:

1. Fetches the model artifact from storage (latest version if not specified).
2. Deserializes via the envelope format.
3. Attempts to load the normalizer state for that version from storage.
4. If no persisted normalizer exists, builds fresh normalizers from config.
5. Swaps the model and normalizer atomically under the lock.

### Normalizer Persistence

`save_normalizer(version=None)`:

Serializes the current normalizer state (pipeline or per-covariate dict) to storage. Called by the orchestrator before training (to checkpoint the state) and when carrying normalizer state forward to a new model version.

## ModelUpdateService

Handles model training — both full retrains and incremental updates.

### Construction

```
ModelUpdateService(config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend)
```

### Full Retrain

`train() → str` (returns the new version string):

The query and ordering depend on the model's `update_semantics`:

- **STATIC**: No training data needed. Instantiates a fresh model and saves immediately.
- **ASSIGNMENT_TIME**: Queries all assigned participants ordered by `created_at`. Includes units without responses. The model reconstructs its state from the full assignment history.
- **OUTCOME_TIME**: Queries participants with responses ordered by `response_time` where `response_time < version_time`.

Common steps:

1. Generates a new version from the current UTC time.
2. Queries training data (see above for semantics-dependent behavior).
3. Prepares training data: returns a `TrainingData` namedtuple with `covariates` as a 2-D numpy array of shape `(N, D)`, `treatments: list[str]`, and `responses: list[float] | None`.
4. Instantiates a fresh model from the config (`get_model_class` + hyperparameters).
5. Calls `model.train(covariates, treatments, responses)`.
6. Serializes and saves to storage.
7. Inserts a checkpoint into the database.

### Incremental Update

`batch_update() → str` (returns the new version string):

Behavior depends on the model's `update_semantics`:

- **STATIC**: Returns the existing latest version (or trains if none exists).
- **ASSIGNMENT_TIME**: Falls through to full retrain — state can only be reconstructed by replaying all assignments.
- **OUTCOME_TIME**: Queries new responses since the last checkpoint and calls `partial_fit()`.

For OUTCOME_TIME models:

1. Checks for a prior checkpoint. If none exists, falls back to `train()`.
2. Loads the latest model from storage.
3. Queries only participants with responses **after** the last checkpoint.
4. Calls `model.partial_fit()` for each new observation individually.
5. If `partial_fit` raises `NotImplementedError` (model doesn't support online updates), falls back to `train()`.
6. If `partial_fit` raises any other exception, logs a warning and falls back to `train()`.
7. Serializes and saves the updated model as a new version.

The automatic fallback from `partial_fit` to full retrain means models don't need to support online learning to work with `batch_update` — they just won't get the efficiency benefit.

### Training Data Partitioning

For outcome-time models, the `response_time < version_time` predicate ensures a consistent snapshot: only responses recorded before the training timestamp are included. For assignment-time models, `created_at < version_time` serves the same purpose. This prevents a race condition where new data arrives during training.

## MonitorService

A stateless threshold checker. It never triggers side effects — it simply reports what action the caller should take.

### Construction

```
MonitorService(
    config: ExperimentConfig,
    db: DatabaseBackend,
    *,
    batch_size: int | None = None,
    retrain_threshold: int | None = None,
)
```

Threshold resolution (highest priority first):

1. Explicit keyword arguments (used by the runner to forward env-var overrides).
2. Values from `config.monitoring`, if the experiment config includes a `monitoring` section.
3. Built-in defaults (batch_size=50, retrain_threshold=500).

### Threshold Logic

`check_thresholds() → MonitorAction` (import: `from designate.services import MonitorAction`):

1. Gets the latest checkpoint timestamp from the database.
2. Counts participants with responses since that checkpoint (or all responses if no checkpoint exists).
3. Returns a `MonitorAction`:

| Condition | Action |
|-----------|--------|
| `count >= retrain_threshold` | `FULL_RETRAIN` |
| `count >= batch_size` | `BATCH_UPDATE` |
| Otherwise | `NONE` |

The retrain threshold takes priority — if both are met, only `FULL_RETRAIN` is returned.

## AsyncOrchestrator

The runner's `AsyncOrchestrator` wraps the three synchronous services for deployment. It is **not part of designate-core** — it lives in the runner package.

### Thread Pool

All synchronous service calls are dispatched to a `ThreadPoolExecutor` via `loop.run_in_executor()` to avoid blocking the FastAPI event loop. The pool size is configured via `RuntimeConfig.max_workers`.

### Background Loops

Two `asyncio.Task`s run continuously:

**Monitor loop** (interval: `monitor_poll_interval`):

1. Calls `MonitorService.check_thresholds()`.
2. If the action is not `NONE`, acquires the orchestrator's `asyncio.Lock`.
3. Checkpoints the normalizer state before training.
4. Dispatches `train()` or `batch_update()` to the thread pool.
5. Carries the normalizer forward to the new version.
6. Reloads the assignment service with the new model.

**Model refresh loop** (interval: `model_refresh_interval`):

1. Checks storage for a newer model version.
2. If a new version exists (different from the currently loaded one), acquires the lock and reloads. This supports external training — a separate process can train a model and save it to storage, and the runner will pick it up automatically.

### Locking

The orchestrator uses a single `asyncio.Lock` to prevent concurrent training and model refresh operations. Assignment is **not** gated by this lock — it runs freely in the thread pool. The `AssignmentService` has its own `threading.Lock` for protecting mutable normalizer and model state during concurrent assignments.

```
asyncio.Lock (orchestrator)     threading.Lock (AssignmentService)
├── train / batch_update         ├── normalize + assign_treatment
├── model reload                 └── model + normalizer swap
└── normalizer checkpoint
```

### Manual Training

`manual_train() → str`:

Triggered by the runner's `POST /train` endpoint. Acquires the orchestrator lock, checkpoints the normalizer, runs a full retrain, carries the normalizer forward, and reloads the model — identical to the monitor loop's retrain path.

## Service Interaction Summary

```mermaid
graph TB
    subgraph Runner
        O[AsyncOrchestrator]
        ML[Monitor Loop]
        RL[Refresh Loop]
    end

    subgraph "designate-core"
        AS[AssignmentService]
        MS[MonitorService]
        MU[ModelUpdateService]
    end

    subgraph Backends
        DB[(Database)]
        ST[(Storage)]
    end

    O --> AS
    O --> MS
    O --> MU
    ML --> MS
    ML --> MU
    RL --> ST

    AS -->|read/write participants| DB
    AS -->|load model + normalizer| ST
    MS -->|count responses| DB
    MU -->|query training data| DB
    MU -->|save model| ST
    MU -->|insert checkpoint| DB
```
