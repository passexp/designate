# Internals

How designate persists and coordinates state. This page covers the three
internal layers: the **database** (participant records and checkpoints),
**storage backends** (model artifacts and normalizer state), and the
**service layer** that coordinates them.

## Database Schemas

Designate uses a relational database to persist participant records and model version checkpoints. Three backends are provided: **SQLite** (default, zero-config), **PostgreSQL** (production), and **DoltgreSQL** (production with Git-style versioning).

All backends share a common `DatabaseBackend` base class and auto-create tables on first connection using `CREATE TABLE IF NOT EXISTS`. There is no migration system — schema changes are handled by adding columns with defaults or creating new tables.

Source files:

- `designate/src/designate/db/__init__.py` — `connect_db` factory, lazy imports
- `designate/src/designate/db/base.py` — abstract base, `Dialect`, predicates
- `designate/src/designate/db/sqlite.py` — SQLite implementation
- `designate/src/designate/db/postgres.py` — PostgreSQL implementation
- `designate/src/designate/db/dolt.py` — DoltgreSQL implementation (extends PostgresBackend)

### Connecting to a Database

Use `connect_db` to create a backend from a connection URL. It dispatches to the correct backend based on the URL scheme:

```python
from designate.db import connect_db

# SQLite (local dev / testing)
db = connect_db("sqlite:///path/to/experiment.db")
db = connect_db("sqlite://")  # in-memory

# PostgreSQL (production)
db = connect_db("postgresql://user:pass@host:5432/designate")

# DoltgreSQL (production with versioning)
db = connect_db("dolt://user:pass@host:5432/designate")
```

| URL scheme | Backend | Notes |
|------------|---------|-------|
| `sqlite://` | `SQLiteBackend` | Empty path gives `:memory:` |
| `postgresql://` or `postgres://` | `PostgresBackend` | Standard Postgres |
| `dolt://` | `DoltBackend` | Prefix replaced with `postgresql://` for psycopg |

### Tables

#### `participants`

Stores one row per participant. Written by `AssignmentService` on treatment assignment and updated when a response is recorded.

| Column | SQLite Type | PostgreSQL Type | Description |
|--------|------------|-----------------|-------------|
| `participant_id` | `TEXT PRIMARY KEY` | `TEXT PRIMARY KEY` | Unique participant identifier |
| `raw_data` | `TEXT` | `JSONB` | Original covariate values as submitted |
| `processed_data` | `TEXT` | `JSONB` | Covariates after validation, encoding, and normalization |
| `treatment` | `TEXT` | `TEXT` | Assigned treatment label |
| `assignment_probs` | `TEXT` | `JSONB` | Treatment probability distribution at assignment time |
| `model_version` | `TEXT` | `TEXT` | Model version used for this assignment |
| `response` | `TEXT` | `TEXT` | Participant outcome (nullable until response is recorded) |
| `created_at` | `TEXT` (ISO 8601) | `TIMESTAMPTZ` | Assignment timestamp (auto-populated) |
| `response_time` | `TEXT` (ISO 8601) | `TIMESTAMPTZ` | When the response was recorded (nullable) |

**Indexes:**

- `idx_participants_created_at` on `created_at`
- `idx_participants_response_time` on `response_time`

Both timestamp indexes support the predicate-based queries used by `MonitorService` and `ModelUpdateService` to efficiently partition training data by time.

#### `model_checkpoints`

Tracks when model versions were trained. Used by `MonitorService` to determine how many new responses have arrived since the last training run, and by `ModelUpdateService` to scope incremental updates.

| Column | SQLite Type | PostgreSQL Type | Description |
|--------|------------|-----------------|-------------|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | `SERIAL PRIMARY KEY` | Auto-incrementing row ID |
| `version_time` | `TEXT NOT NULL` | `TIMESTAMPTZ NOT NULL UNIQUE` | Timestamp when the model version was trained |

**Indexes:**

- `idx_model_checkpoints_version_time` on `version_time`

### Dialect Abstraction

The `Dialect` dataclass encapsulates the SQL differences between SQLite and PostgreSQL so that all query logic in `DatabaseBackend` is backend-agnostic.

```python
@dataclass(frozen=True, slots=True)
class Dialect:
    placeholder: str             # "?" (SQLite) or "%s" (Postgres)
    json_placeholder: str        # "?" (SQLite) or "%s::jsonb" (Postgres)
    serialize_datetime: bool     # True (SQLite: ISO strings) or False (Postgres: native)
    deserialize_json: bool       # True (SQLite: json.loads) or False (Postgres: auto)
    deserialize_datetime: bool   # True (SQLite: fromisoformat) or False (Postgres: native)
    row_key_access: bool         # True (SQLite Row) or False (Postgres tuple)
    use_excluded: bool = True    # False for DoltgreSQL (no EXCLUDED pseudotable)
```

| Concern | SQLite | PostgreSQL |
|---------|--------|------------|
| Parameter placeholders | `?` | `%s` |
| JSON columns | Stored as `TEXT`, serialized/deserialized with `json.dumps`/`json.loads` | Stored as `JSONB`, cast via `%s::jsonb`, auto-deserialized by psycopg |
| Timestamps | Stored as ISO 8601 `TEXT`, parsed with `datetime.fromisoformat` | Native `TIMESTAMPTZ`, returned as `datetime` objects |
| Row access | Key-based via `sqlite3.Row` factory | Positional (tuple index) |
| Autocommit | Explicit `conn.commit()` after each write | Enabled by default via `psycopg.connect(autocommit=True)` |

### Predicate System

Queries use a named `Predicate` enum rather than raw SQL fragments. This prevents SQL injection while keeping the query API expressive.

```python
class Predicate(StrEnum):
    RESPONSE_IS_NOT_NULL = "response_is_not_null"
    RESPONSE_TIME_BEFORE = "response_time_before"
    RESPONSE_TIME_AFTER  = "response_time_after"
    CREATED_BEFORE       = "created_before"
    CREATED_AFTER        = "created_after"
```

Predicates are passed as a dict to `query_participants` and `count_participants`:

```python
# Count participants with responses since the last checkpoint
count = db.count_participants(where={
    Predicate.RESPONSE_IS_NOT_NULL: True,
    Predicate.RESPONSE_TIME_AFTER: last_checkpoint,
})
```

Internally, `_build_where` maps each predicate to its SQL clause:

| Predicate | SQL Fragment |
|-----------|-------------|
| `RESPONSE_IS_NOT_NULL` | `response IS NOT NULL` |
| `RESPONSE_TIME_BEFORE` | `response_time < ?` |
| `RESPONSE_TIME_AFTER` | `response_time > ?` |
| `CREATED_BEFORE` | `created_at < ?` |
| `CREATED_AFTER` | `created_at > ?` |

### Column Validation

All user-provided column names are validated against a whitelist (`VALID_COLUMNS`) before being interpolated into SQL. This is a defense-in-depth measure since column names cannot use parameterized placeholders.

```python
VALID_COLUMNS = frozenset({
    "participant_id", "raw_data", "processed_data", "treatment",
    "assignment_probs", "model_version", "response", "created_at",
    "response_time",
})
```

JSON-typed columns (`raw_data`, `processed_data`, `assignment_probs`) are tracked separately in `JSON_COLUMNS` so the upsert logic knows to use `json_placeholder` and `json.dumps` for those values.

### Thread Safety

- **SQLite**: Uses thread-local storage (`threading.local()`) to give each thread its own `sqlite3.Connection`. Tables are initialized per-connection via `executescript`. This is necessary because the runner dispatches assignments to a `ThreadPoolExecutor`.

- **PostgreSQL**: Uses a single `psycopg.connect()` connection with autocommit mode. psycopg v3 connections are thread-safe in autocommit mode since each `execute` call is an independent transaction.

### Data Flow Through the Database

```mermaid
sequenceDiagram
    participant API as Runner API
    participant AS as AssignmentService
    participant DB as Database
    participant MS as MonitorService
    participant MU as ModelUpdateService

    API->>AS: assign(participant_id, covariates)
    AS->>DB: upsert_participant(id, raw_data, processed_data, treatment, model_version)

    API->>DB: upsert_participant(id, response, response_time)
    Note over DB: Response recorded

    MS->>DB: count_participants(RESPONSE_IS_NOT_NULL, RESPONSE_TIME_AFTER)
    MS-->>API: MonitorAction.BATCH_UPDATE

    MU->>DB: query_participants(RESPONSE_TIME_AFTER checkpoint)
    MU->>DB: insert_checkpoint(version_time)
```

### Implementing a New Backend

To add a new database backend (e.g., DynamoDB, CockroachDB):

1. Subclass `DatabaseBackend` in a new module under `designate/src/designate/db/`.
2. Define a `Dialect` instance describing how your backend handles placeholders, JSON, datetimes, and row access.
3. Set `_dialect` and `_conn` in `__init__`.
4. Write `_INIT_SQL` for your backend's DDL (matching the column names and semantics above).
5. Implement `health_check()`.
6. Override `_commit()` if your backend uses autocommit.

The base class provides all CRUD and query logic — you only need to handle connection management and dialect configuration.

### DoltgreSQL Backend

[DoltgreSQL](https://github.com/dolthub/doltgresql) is Dolt's Postgres-compatible server. It speaks the Postgres wire protocol, so `DoltBackend` inherits all CRUD, dialect, and health-check behavior from `PostgresBackend` — same DDL, same `psycopg` driver, same SQL syntax.

```
DatabaseBackend (ABC)
├── SQLiteBackend          — local dev, in-memory testing
├── PostgresBackend        — vanilla Postgres production
│   └── DoltBackend        — DoltgreSQL: Postgres + Git-style versioning
```

#### URL Convention

Use the `dolt://` URL prefix to signal DoltgreSQL:

```
DATABASE_URL=dolt://postgres:password@doltgresql:5432/designate
```

The runner (and analysis package) strip the `dolt://` prefix and replace it with `postgresql://` for `psycopg`, while instantiating `DoltBackend` instead of `PostgresBackend`.

#### Versioning Methods

`DoltBackend` adds five methods beyond the standard `DatabaseBackend` interface:

**Versioning:**

- **`dolt_commit(message)`** — Creates a Dolt commit snapshotting all current changes. Returns the commit hash.
- **`dolt_log(limit=10)`** — Returns recent commit history as a list of dicts with `hash`, `committer`, `message`, and `date`.
- **`dolt_diff(from_ref, to_ref, table="participants")`** — Returns row-level diffs between two refs (commit hashes, branches, or tags).

**Time-travel queries:**

- **`query_participants_as_of(ref, fields, *, order_by=None)`** — Query the participants table as it existed at a specific Dolt ref (commit hash, branch, tag, or relative ref like `"main~3"`). Returns a list of tuples.
- **`count_participants_as_of(ref, group_by)`** — Count participants grouped by a field at a specific Dolt ref. Returns a list of `(value, count)` tuples.

**Server info:**

- **`server_version()`** — Returns a dict with `"dolt"` and `"postgres"` version strings.

#### Auto-Commit on Checkpoint

When `auto_commit_on_checkpoint=True` (the default), `DoltBackend.insert_checkpoint()` automatically creates a Dolt commit after recording each model checkpoint. This means every model version boundary is an atomic database snapshot.

```python
# These happen atomically:
db.insert_checkpoint(version_time)
# → INSERT INTO model_checkpoints ...
# → SELECT dolt_commit('-Am', 'Model checkpoint 2025-08-24T04:47:52+00:00')
```

#### When to Use DoltgreSQL

| Use case | Backend |
|----------|---------|
| Local development and testing | SQLite |
| Production without audit needs | PostgreSQL |
| Production with audit trail and reproducibility | DoltgreSQL |

DoltgreSQL is the recommended production backend for experiments where you need:

- Full audit trail of every participant assignment and response
- Point-in-time state reconstruction (using `AS OF` queries)
- Row-level diffs between model versions for debugging
- Branch-based what-if analysis (future)

#### Implementation Notes

**EXCLUDED pseudotable:** DoltgreSQL does not support the `EXCLUDED` pseudotable in `ON CONFLICT ... DO UPDATE SET col = EXCLUDED.col`. `DoltBackend.upsert_participant()` works around this by repeating values in the SET clause with fresh parameter placeholders.

**TIMESTAMPTZ precision:** DoltgreSQL truncates `TIMESTAMPTZ` to second precision. The monitor and model-update services rely on microsecond-precision boundaries to partition responses by model version. `DoltBackend` adds companion TEXT columns (`response_time_us`, `version_time_us`) that store full-precision ISO 8601 strings. Query predicates use a hybrid strategy: the indexed TIMESTAMPTZ column handles the fast path (strictly before/after by second), and falls back to TEXT comparison for same-second disambiguation.

**psycopg compatibility:** psycopg-binary's bundled `libpq` segfaults when parsing DoltgreSQL's TIMESTAMPTZ wire format. The runner and analysis Dockerfiles set `PSYCOPG_IMPL=python` to use the pure-Python psycopg implementation with the system `libpq5` package, which handles the format correctly.

## Storage Backends

Storage backends persist **model artifacts** (serialized model blobs) and **normalizer state** (JSON pipelines). They are separate from the [database](#database-schemas), which handles participant records and checkpoints.

Source files:

- `designate/src/designate/storage/base.py` — `StorageBackend` abstract base class
- `designate/src/designate/storage/filesystem.py` — `FilesystemStorage`
- `designate/src/designate/storage/memory.py` — `MemoryStorage`
- `designate/src/designate/models/serialization.py` — envelope format

### StorageBackend Interface

All storage backends implement six methods:

```python
class StorageBackend(ABC):
    def save_model(self, version: str, data: bytes) -> None: ...
    def load_model(self, version: str) -> bytes: ...
    def save_normalizer(self, version: str, data: bytes) -> None: ...
    def load_normalizer(self, version: str) -> bytes: ...
    def get_latest_version(self) -> str | None: ...
    def list_versions(self) -> list[str]: ...
```

| Method | Purpose |
|--------|---------|
| `save_model` | Store serialized model bytes under a version key |
| `load_model` | Retrieve model bytes by version (raises `KeyError` if missing) |
| `save_normalizer` | Store normalizer JSON bytes alongside a model version |
| `load_normalizer` | Retrieve normalizer bytes by version (raises `KeyError` if missing) |
| `get_latest_version` | Return the most recent version string, or `None` if empty |
| `list_versions` | Return all versions sorted oldest to newest |

Models and normalizers are paired by version — when `AssignmentService` loads a model, it also loads the normalizer for the same version.

### Version Format

Versions follow the pattern `vYYYYMMDDTHHMMSSμμμμμμ` (e.g., `v20250824T044752123456`). This format is chosen so that **lexicographic sort equals chronological order**, which simplifies `list_versions` and `get_latest_version` implementations.

`ModelUpdateService` generates versions from the current UTC time:

```python
version_time = datetime.now(UTC)
version = f"v{version_time.strftime('%Y%m%dT%H%M%S%f')}"
```

### Built-in Backends

#### FilesystemStorage

```python
FilesystemStorage(root_dir: str | Path)
```

Stores artifacts as files in versioned subdirectories:

```
root_dir/
├── v20250824T044752123456/
│   ├── model.bin          # Serialized model envelope (JSON bytes)
│   └── normalizer.json    # Normalizer pipeline state
└── v20250825T120000654321/
    ├── model.bin
    └── normalizer.json
```

- Creates the root directory on init (`mkdir -p` semantics).
- `list_versions` scans subdirectories, filters for those containing `model.bin`, and sorts lexicographically.
- No locking — assumes a single writer (the orchestrator holds an `asyncio.Lock`).

#### MemoryStorage

In-memory dict-based storage for testing, notebooks, and scripts. Data does not survive process restart.

- `_store: dict[str, bytes]` for models
- `_normalizers: dict[str, bytes]` for normalizers
- `_order: list[str]` maintains insertion order for `list_versions`

### Serialization Envelope

Model artifacts are wrapped in a JSON envelope before being passed to `save_model`. The envelope allows inspecting model metadata without full deserialization.

```json
{
  "format_version": "1.0",
  "format": "json",
  "class": "ThompsonSamplingModel",
  "payload": { ... }
}
```

| Field | Description |
|-------|-------------|
| `format_version` | Envelope schema version (currently `"1.0"`) |
| `format` | Payload encoding: `"json"` (inline dict) or `"joblib"` (base64 binary) |
| `class` | Model class name, used to dispatch to the correct `from_dict` |
| `payload` | The model's serialized state (from `to_dict()`) |

Key functions in `designate.models.serialization`:

- `serialize_model(model) → bytes` — wraps `model.to_dict()` in an envelope
- `deserialize_model(data) → BaseModel` — unwraps and dispatches to `model_from_dict`
- `peek_envelope(data) → dict` — reads `format_version`, `format`, and `class` without deserializing the payload

### Normalizer Persistence

Normalizer state is stored as JSON bytes alongside each model version. The format depends on the normalization mode:

**Pipeline mode** (all covariates share one normalization method):

```json
{
  "class": "Pipeline",
  "normalizers": [
    {"class": "Winsorizer", "n": 150, ...},
    {"class": "StandardScaler", "n": 150, ...}
  ]
}
```

**Per-covariate mode** (different methods per covariate):

```json
{
  "normalizers": {
    "age": {"class": "StandardScaler", "n": 150, ...},
    "income": {"class": "MinMaxScaler", "n": 150, ...}
  }
}
```

`AssignmentService` distinguishes the two formats by checking for a top-level `"normalizers"` key that maps to a dict (per-covariate) vs. a list (pipeline).

### Implementing a New Backend

To add a storage backend (e.g., S3, GCS, Redis):

1. Create a new module in `designate/src/designate/storage/`.
2. Subclass `StorageBackend` and implement all six abstract methods.
3. Ensure `list_versions` returns versions in chronological order.
4. Raise `KeyError` from `load_model` and `load_normalizer` when a version doesn't exist.
5. Export the class from `designate/src/designate/storage/__init__.py`.

Example skeleton:

```python
from designate.storage.base import StorageBackend

class S3Storage(StorageBackend):
    def __init__(self, bucket: str, prefix: str = "models/") -> None:
        self._bucket = bucket
        self._prefix = prefix

    def save_model(self, version: str, data: bytes) -> None:
        key = f"{self._prefix}{version}/model.bin"
        ...  # upload to S3

    def load_model(self, version: str) -> bytes:
        key = f"{self._prefix}{version}/model.bin"
        ...  # download from S3, raise KeyError if not found

    def get_latest_version(self) -> str | None:
        versions = self.list_versions()
        return versions[-1] if versions else None

    def list_versions(self) -> list[str]:
        ...  # list S3 prefixes, filter, sort lexicographically

    def save_normalizer(self, version: str, data: bytes) -> None:
        key = f"{self._prefix}{version}/normalizer.json"
        ...  # upload to S3

    def load_normalizer(self, version: str) -> bytes:
        key = f"{self._prefix}{version}/normalizer.json"
        ...  # download from S3, raise KeyError if not found
```

## Service Layer

The three core services in designate-core are **synchronous orchestrators** that coordinate models, storage, and the database. The runner wraps them in an async layer (`AsyncOrchestrator`) for deployment.

#### Thread-safety contracts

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

For the high-level architecture, see [Architecture](architecture.md).

### AssignmentService

The hot path — every participant assignment flows through this service.

#### Construction

```
AssignmentService(config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend)
```

On init, the service builds an onorm normalizer pipeline (or per-covariate normalizers) from the experiment config. It first attempts a single multi-dimensional `Pipeline`; if that fails (e.g., mixed normalization methods), it falls back to individual normalizers per covariate.

#### Assignment Flow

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

#### Read-Only Prediction

`predict(processed_covariates) → dict[str, float]`:

Computes treatment probabilities without assigning, mutating model state, or writing to the database. The `processed_covariates` argument should be the output of `preprocess_covariates` (already validated and encoded). Raises `RuntimeError` if no model is loaded.

#### Properties

- `model_version → str | None`: The version string of the currently loaded model, or `None` if no model is loaded.

#### Model Loading

`load_model(version=None)`:

1. Fetches the model artifact from storage (latest version if not specified).
2. Deserializes via the envelope format.
3. Attempts to load the normalizer state for that version from storage.
4. If no persisted normalizer exists, builds fresh normalizers from config.
5. Swaps the model and normalizer atomically under the lock.

#### Normalizer Persistence

`save_normalizer(version=None)`:

Serializes the current normalizer state (pipeline or per-covariate dict) to storage. Called by the orchestrator before training (to checkpoint the state) and when carrying normalizer state forward to a new model version.

### ModelUpdateService

Handles model training — both full retrains and incremental updates.

#### Construction

```
ModelUpdateService(config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend)
```

#### Full Retrain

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

#### Incremental Update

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

#### Training Data Partitioning

For outcome-time models, the `response_time < version_time` predicate ensures a consistent snapshot: only responses recorded before the training timestamp are included. For assignment-time models, `created_at < version_time` serves the same purpose. This prevents a race condition where new data arrives during training.

### MonitorService

A stateless threshold checker. It never triggers side effects — it simply reports what action the caller should take.

#### Construction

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

#### Threshold Logic

`check_thresholds() → MonitorAction` (import: `from designate.services import MonitorAction`):

1. Gets the latest checkpoint timestamp from the database.
2. Counts participant responses, or independent observations for an
   observation-stream model, since that checkpoint.
3. Returns a `MonitorAction`:

| Condition | Action |
|-----------|--------|
| Final cumulative milestone reached, but not yet checkpointed | `BATCH_UPDATE` |
| Final cumulative milestone already checkpointed | `NONE` |
| `count >= retrain_threshold` | `FULL_RETRAIN` |
| `count >= batch_size` | `BATCH_UPDATE` |
| Otherwise | `NONE` |

The optional `monitoring.final_update_at` milestone takes priority over the
ordinary cadence. It forces one final update and then disables later
threshold-triggered updates. Without a final milestone, the retrain threshold
takes priority.

### AsyncOrchestrator

The runner's `AsyncOrchestrator` wraps the three synchronous services for deployment. It is **not part of designate-core** — it lives in the runner package.

#### Thread Pool

All synchronous service calls are dispatched to a `ThreadPoolExecutor` via `loop.run_in_executor()` to avoid blocking the FastAPI event loop. The pool size is configured via `RuntimeConfig.max_workers`.

#### Background Loops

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

#### Locking

The orchestrator uses a single `asyncio.Lock` to prevent concurrent training and model refresh operations. Assignment is **not** gated by this lock — it runs freely in the thread pool. The `AssignmentService` has its own `threading.Lock` for protecting mutable normalizer and model state during concurrent assignments.

```
asyncio.Lock (orchestrator)     threading.Lock (AssignmentService)
├── train / batch_update         ├── normalize + assign_treatment
├── model reload                 └── model + normalizer swap
└── normalizer checkpoint
```

#### Manual Training

`manual_train() → str`:

Triggered by the runner's `POST /train` endpoint. Acquires the orchestrator lock, checkpoints the normalizer, runs a full retrain, carries the normalizer forward, and reloads the model — identical to the monitor loop's retrain path.

### Service Interaction Summary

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
