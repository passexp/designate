# Internals

How designate persists and coordinates state: the **database** (participant
records and model versions), **storage** (model blobs), **serialization**,
**preprocessing** (the feature graph), and the **service layer** that ties them
together. For the package-level picture, see [Architecture](architecture.md).

## Database

The database is the single authority for participants and for which model
versions exist. One implementation, `DatabaseBackend`
(`designate/src/designate/db/base.py`), holds all SQL; the backends differ only
in how they connect, their parameter placeholder, their DDL column types and
(for DoltgreSQL) how an upsert names its new values.

Source files:

- `designate/src/designate/db/__init__.py` — `connect_db`, lazy imports of the PostgreSQL and Dolt backends
- `designate/src/designate/db/base.py` — `DatabaseBackend`, `ModelVersion`, `VersionKind`, `Predicate`, `ResponseAlreadyRecordedError`
- `designate/src/designate/db/sqlite.py` — `SQLiteBackend`
- `designate/src/designate/db/postgres.py` — `PostgresBackend` (psycopg 3)
- `designate/src/designate/db/dolt.py` — `DoltBackend` (extends `PostgresBackend`)

### Connecting

```python
from designate.db import connect_db

db = connect_db("sqlite:///experiment.db")      # relative to the working directory
db = connect_db("sqlite:////var/lib/exp.db")    # absolute path
db = connect_db("sqlite://")                    # in memory
# connect_db("postgresql://user:pass@host:5432/designate")  -> PostgresBackend
# connect_db("dolt://user:pass@host:5432/designate")        -> DoltBackend
```

| URL | Backend | Notes |
|-----|---------|-------|
| `sqlite:///<path>`, `sqlite:////<abs path>`, `sqlite://` | `SQLiteBackend` | Three slashes relative, four absolute; empty or `:memory:` is in memory |
| `postgresql://…`, `postgres://…` | `PostgresBackend` | Needs `designate-core[postgres]` |
| `dolt://…` | `DoltBackend` | Prefix rewritten to `postgresql://`; needs `designate-core[dolt]` |

Constructing a backend creates the tables and indexes (`CREATE … IF NOT
EXISTS`) and then checks that `participants.trained_version`,
`observations.trained_version` and `model_versions.n_responses` exist. A database created by an older version of
designate fails that check with `RuntimeError`; there is no migration, so start
from a new database.

### Storage conventions

These hold in every backend:

- **Timestamps** are integer UTC microseconds since the epoch, taken from the
  server process's clock (`designate.db.base.now()`). Callers read and write
  timezone-aware `datetime` objects; a naive `datetime` is rejected.
- **JSON columns** (`raw_data`, `processed_data`, `assignment_probs`,
  `response`, `model_versions.preprocessor`) are `TEXT` holding JSON.
- **`trained_version`** names the first model version whose training included
  the participant's response; `NULL` means no version has used it yet.

### `participants`

One row per participant, written by `AssignmentService.assign` (or
`register_uniform_fallback`) and updated by `record_response`.

| Column | SQLite | PostgreSQL / Dolt | Content |
|--------|--------|-------------------|---------|
| `participant_id` | `TEXT PRIMARY KEY` | `TEXT PRIMARY KEY` | Participant identifier |
| `raw_data` | `TEXT` | `TEXT` | Covariates as submitted (JSON); a uniform fallback registration adds `"assignment_method": "browser_uniform_fallback"` |
| `processed_data` | `TEXT` | `TEXT` | Model input as a feature-name → value object (JSON) |
| `treatment` | `TEXT` | `TEXT` | Assignment label |
| `assignment_probs` | `TEXT` | `TEXT` | The model's probabilities at assignment, keyed by label (JSON) |
| `model_version` | `TEXT` | `TEXT` | Version that made the assignment; `NULL` for a uniform fallback registration |
| `response` | `TEXT` | `TEXT` | Response (JSON), `NULL` until recorded (always `NULL` for an observation-stream model) |
| `created_at` | `INTEGER NOT NULL` | `BIGINT NOT NULL` | Insert time, µs |
| `response_time` | `INTEGER` | `BIGINT` | Time the response was recorded, µs |
| `trained_version` | `TEXT` | `TEXT` | First version that learned from the response |

Indexes: `idx_participants_created_at` (`created_at`),
`idx_participants_trained` (`trained_version`),
`idx_participants_model_version` (`model_version`).

### `observations`

Independently keyed outcomes of an `ObservationStreamModel` (for the
pair-batch models, one row per answered pair), written by
`AssignmentService.record_observations`. These models have no
participant-level response: `participants.response` stays `NULL`.

| Column | SQLite | PostgreSQL / Dolt | Content |
|--------|--------|-------------------|---------|
| `participant_id` | `TEXT NOT NULL`, references `participants` | same | Participant identifier |
| `observation_id` | `TEXT NOT NULL` | `TEXT NOT NULL` | Model-defined key within the participant's treatment |
| `response` | `TEXT NOT NULL` | `TEXT NOT NULL` | Latest value (canonical JSON) |
| `recorded_at` | `INTEGER NOT NULL` | `BIGINT NOT NULL` | Time the key was first stored, µs; a revision keeps it |
| `trained_version` | `TEXT` | `TEXT` | First version that learned from the observation |

Primary key `(participant_id, observation_id)`. Indexes:
`idx_observations_recorded_at`, `idx_observations_trained`.

### `model_versions`

One row per model version. A version exists exactly when it has a row here.

| Column | SQLite | PostgreSQL / Dolt | Content |
|--------|--------|-------------------|---------|
| `version` | `TEXT PRIMARY KEY` | `TEXT PRIMARY KEY` | Version string, also the storage key |
| `version_time` | `INTEGER NOT NULL` | `BIGINT NOT NULL` | Creation time, µs |
| `kind` | `TEXT NOT NULL` | `TEXT NOT NULL` | `initial`, `full` or `incremental` |
| `n_responses` | `INTEGER NOT NULL` | `BIGINT NOT NULL` | Responses (observations, for an observation-stream model) the model had learned from |
| `preprocessor` | `TEXT` | `TEXT` | JSON of the feature graph's state, or `NULL` |

Index: `idx_model_versions_time` (`version_time`). Rows are read back as
`ModelVersion(version, version_time, kind, n_responses, preprocessor)`.

### API

| Method | Behaviour |
|--------|-----------|
| `upsert_participant(pid, fields)` | Insert or update, writing only the given columns; `created_at` is set to now on insert unless given |
| `get_participant(pid, fields)` | Selected columns as a dict, or `None` |
| `query_participants(fields, where=(), order_by=None)` | Rows matching every `Predicate`, decoded; `order_by` adds `participant_id` as a tie-breaker |
| `count_participants(where=())` | Row count matching every `Predicate` |
| `record_response(pid, response)` | Sets `response` and `response_time = now()` only if the participant has a treatment and no response; returns the time. `KeyError` if absent or unassigned, `ResponseAlreadyRecordedError` if a response exists, `ValueError` for `None` |
| `count_assigned(version)` | Participants with a treatment whose `model_version` is `version` (the schedule position for `uses_assignment_index` models) |
| `upsert_observations(pid, [(observation_id, response), …])` | In one transaction: inserts new keys stamped `recorded_at = now()`, leaves identical values alone and replaces changed ones (keeping `recorded_at` and `trained_version`); returns `ObservationWrite(created, updated, unchanged)` |
| `query_observations(fields, untrained=False)` | Observations joined to their participant (`fields` may include `processed_data`, `treatment`, `assignment_probs`), ordered by `recorded_at`, `participant_id`, `observation_id` |
| `count_observations(untrained=False)` / `has_observations(pid)` | Observation counts |
| `insert_version(version, trained_participants=(), trained_observations=())` | Inserts the `model_versions` row and sets `trained_version` on the listed participants (and `(participant_id, observation_id)` keys) whose `trained_version` is `NULL`, in one transaction |
| `set_preprocessor(version, json)` | Replaces a version's preprocessor snapshot |
| `latest_version(kinds=None)` | Newest row by `version_time` (then `version`), optionally restricted to kinds |
| `get_version(version)` | The row; `KeyError` if absent |
| `list_versions()` | All rows, oldest first |
| `health_check()` | `True` if `SELECT 1` succeeds |
| `close()` | Closes the connection |

`Predicate` names the only filters:

| Predicate | SQL |
|-----------|-----|
| `ASSIGNED` | `treatment IS NOT NULL` |
| `RESPONDED` | `response IS NOT NULL` |
| `UNTRAINED` | `trained_version IS NULL` |

Column names passed as `fields` or `order_by` are checked against the
participants columns before they are interpolated into SQL.

### Concurrency

Each backend holds one connection behind a re-entrant lock, so a backend
instance can be shared by threads (the runner's thread pool, FastAPI's thread
pool). Writes run in a transaction that commits on success and rolls back on
error. `PostgresBackend` uses an autocommit connection and wraps writes in
`connection.transaction()`. Several processes can share a PostgreSQL or
DoltgreSQL database; `record_response`'s conditional `UPDATE` makes a second
response for the same participant fail regardless of which process sends it.

### Implementing a backend

Subclass `DatabaseBackend` and set:

- `_connect()` — return a DB-API connection;
- `placeholder` — the parameter marker (`"?"` or `"%s"`); SQL is written with
  `?` and translated;
- `_ddl` — `CREATE TABLE/INDEX IF NOT EXISTS` statements matching the columns above;
- `use_excluded` — `False` if the database lacks the `EXCLUDED` pseudo-table
  in `ON CONFLICT … DO UPDATE`;
- optionally `_transaction()` (a context manager) and `_after_version(version)`
  (runs after a version is committed).

Everything else is inherited.

### DoltgreSQL backend

[DoltgreSQL](https://github.com/dolthub/doltgresql) is Dolt's
PostgreSQL-compatible server. `DoltBackend` is a `PostgresBackend` with the
same DDL, plus:

- `use_excluded = False`: upserts repeat the new values as parameters instead
  of using `EXCLUDED`;
- `DoltBackend(conninfo, *, commit_on_version=True)`: after every
  `insert_version` it runs `dolt_commit('-Am', 'Model version <version> (<kind>)')`,
  so each model version is a commit of both tables;
- time travel: `query_participants_as_of(ref, fields, *, order_by=None)`
  returns decoded dicts like `query_participants`;
  `count_participants_as_of(ref, group_by)` returns `(value, count)` tuples
  (JSON columns cannot be grouped);
- history: `dolt_commit(message)` (returns the hash), `dolt_log(limit=10)`
  (`hash`, `committer`, `message`, `date`), `dolt_diff(from_ref, to_ref, table)`
  for `participants` or `model_versions`;
- `server_version()` → `{"dolt": …, "postgres": …}`.

Because timestamps are integer columns, DoltgreSQL's second-precision
`TIMESTAMPTZ` plays no role. The runner image sets `PSYCOPG_IMPL=python` and
installs `libpq5`, using psycopg's pure-Python implementation.

The analysis package builds on these methods; see
[Time-Travel Snapshots](../guides/analysis/time-travel.md).

## Storage

Storage holds serialized model blobs keyed by version string, and nothing
else. Which versions exist, which is current, and the preprocessor state are
in the database.

Source files:

- `designate/src/designate/storage/base.py` — `StorageBackend`
- `designate/src/designate/storage/filesystem.py` — `FilesystemStorage`
- `designate/src/designate/storage/memory.py` — `MemoryStorage`

```python
class StorageBackend(ABC):
    def save_model(self, version: str, data: bytes) -> None: ...  # atomic
    def load_model(self, version: str) -> bytes: ...              # KeyError if absent
```

`FilesystemStorage(root_dir)` creates `root_dir` and stores each blob as
`<root_dir>/<version>/model.bin`. `save_model` writes a temporary file in the
version directory and renames it into place with `os.replace`, so a reader
never sees a partial blob. `MemoryStorage()` keeps blobs in a dict (tests,
notebooks, the `Experiment` API).

A new version's blob is written before its database row. If the process stops
between the two, the blob is an orphan: no row names it, so it is never
loaded.

A new backend (S3, GCS, …) implements the two methods with the same contract:
`save_model` must be atomic for readers, and `load_model` must raise
`KeyError` for an unknown version.

## Serialization

### Models

A stored model is the UTF-8 JSON of `BaseModel.to_dict()`
(`serialize_model` / `deserialize_model` in
`designate/src/designate/models/serialization.py`):

| Key | Content |
|-----|---------|
| `format_version` | `2`; any other value is rejected |
| `class` | Class name, resolved through the model registry |
| `init` | Constructor arguments: `treatment_labels`, `seed`, every hyperparameter, and `D` for covariate models |
| `state` | The model's `_get_state()` |
| `rng_state` | The numpy `Generator` state |
| `trained_at`, `n_training_samples` | `ModelMetadata` |

Models with non-JSON state (`JoblibMixin`) store a base64 joblib payload
inside `state`, so there is one format. See
[Custom Models](custom-models.md#serialization).

### Preprocessor

The feature graph's state is the JSON of `onorm.Graph.to_dict()`, stored in
`model_versions.preprocessor`. It contains the graph's inputs, their feature
names, every node's inputs and transform, and the output:

```json
{
  "version": "2",
  "class": "Graph",
  "inputs": {"age": 1, "country": 1},
  "input_names": {"age": ["age"], "country": ["country"]},
  "nodes": {
    "age_s": {"inputs": ["age"], "transform": {"version": "2", "class": "StandardScaler",
              "config": {"n_dim": 1, "with_mean": true, "with_std": true, "ddof": 1},
              "state": {"n": 12, "mean": {"ndarray": "<base64>", "shape": [1]}, "M": {"ndarray": "<base64>", "shape": [1]}}}},
    "country_oh": {"inputs": ["country"], "transform": {"version": "2", "class": "OneHotEncoder",
                   "config": {"n_categories": 2, "categories": ["DE", "FR"]}, "state": {}}}
  },
  "output": ["age_s", "country_oh"]
}
```

Each transform is `{"version": "2", "class", "config", "state"}`; numpy arrays
in `state` are `{"ndarray": <base64 float64 bytes>, "shape": [...]}`.
`onorm.normalizer_from_dict` restores any transform by class name.
`Preprocessor.load_json` rejects a snapshot whose output feature names differ
from the current config's graph.

## Preprocessing

`designate/src/designate/preprocessing.py` turns raw covariates into the model
input:

- `build_graph(config)` compiles the config's `features` / `output` (or the
  [default graph](../reference/config-schema.md#default-graph)) to an
  `onorm.Graph`. `ExperimentConfig` calls it during validation, so graph
  errors surface when the config is loaded.
- `Preprocessor(config)` owns the graph. `encode(raw)` validates each
  covariate against its schema and encodes it as a float vector (defaults
  applied); `partial_fit_transform(raw)` updates every node and returns the
  model input; `transform(raw)` returns it without learning; `feature_names`
  lists the output names; `as_dict(x)` labels a vector for `processed_data`;
  `to_json()` / `load_json()` serialize the graph.
- `features_to_array(processed, feature_names)` turns a stored
  `processed_data` object back into a vector in feature order.

The graph evaluates nodes in dependency order and fits each transform on its
parents' transformed values. Its memory is constant in the number of
participants.

### State lifecycle

The `AssignmentService` owns the live preprocessor:

1. On the first `load_model`, the preprocessor state stored with that version
   (if any) is restored.
2. Every assignment updates it (`partial_fit_transform`) under the service's
   lock.
3. Later `load_model` calls swap only the model; the live state is never
   replaced by an older snapshot.
4. Every new version records a snapshot taken when the update starts
   (`preprocessor_state()`), and `save_preprocessor()` overwrites the loaded
   version's snapshot with the current state; the runner calls it on shutdown.

`processed_data` stores each participant's model input as it was computed at
assignment time, so rebuilding a model from the database reuses exactly the
vectors that were assigned on, whatever the preprocessor has learned since.

## Service Layer

The three services in `designate.services` are synchronous. The runner's
`AsyncOrchestrator` wraps them for deployment; the `Experiment` API calls them
directly.

| Service | Thread-safe | Mechanism |
|---------|-------------|-----------|
| `AssignmentService` | Yes | One `threading.Lock` guards the model, the preprocessor and the loaded version; `assign` holds it for read → assign → persist |
| `MonitorService` | Yes | Reads the database only |
| `ModelUpdateService` | No | The caller serializes updates (the orchestrator holds an `asyncio.Lock`) |

Source files:

- `designate/src/designate/services/assignment.py` — `AssignmentService`
- `designate/src/designate/services/model_update.py` — `ModelUpdateService`
- `designate/src/designate/services/monitor.py` — `MonitorService`, `MonitorAction`
- `runner/src/runner/orchestration.py` — `AsyncOrchestrator`

### AssignmentService

`AssignmentService(config, db, storage)`

- `load_model(version=None)` — reads the version's row (the latest if
  `None`; `RuntimeError` if there are none, `KeyError` for an unknown
  version), deserializes its blob, prepares it and swaps it in. It raises
  `RuntimeError` for a blob whose `policy_version` differs from the model
  class's (a version stored by a release with a different assignment
  policy), rather than serve it under another policy with the same version
  id. For an
  `AssignmentTimeModel`, it first passes the assigned participants beyond the
  model's `metadata.n_training_samples` (in `created_at` order) to
  `model.absorb`, so a version built before a retrain finished or before a
  restart includes the assignments made since.
- `assign(participant_id, covariates)` — encodes the covariates (raising
  `ValueError` before taking the lock), then under the lock: returns the
  stored treatment if the participant already has one; otherwise updates the
  preprocessor, calls `model.assign(features, key=participant_id)` (with
  `assignment_index=db.count_assigned(version)` for a
  `uses_assignment_index` model), and upserts `raw_data`,
  `processed_data`, `treatment`, `model_version` and (when the model set
  `last_assignment_probs`) `assignment_probs`.
- `record_response(participant_id, response)` — validates the response
  against the model and the config's `outcome` block and stores it once.
  Returns `False` for a retry of the stored response; raises
  `ResponseAlreadyRecordedError` for a different one and
  `UnsupportedSubmissionError` for an `ObservationStreamModel`.
- `record_observations(participant_id, [(observation_id, response), …])` —
  for an `ObservationStreamModel` only (`UnsupportedSubmissionError`
  otherwise): validates every pair against the participant's stored
  treatment, then calls `upsert_observations`.
- `register_uniform_fallback(participant_id, treatment)` — stores a batch the
  client drew itself, if the model overrides `uniform_fallback` and
  `allows_uniform_fallback` is true (`UnsupportedSubmissionError` otherwise,
  `InvalidFallbackError` for a batch that is not a uniform draw). The row gets
  the `assignment_method` marker in `raw_data`, the uniform distribution as
  `assignment_probs` and no model version. It replaces a service assignment
  only while that has no response or observation, keeping the stored
  covariates and `processed_data`; any other existing assignment raises
  `AssignmentConflictError`.
- `predict(covariates)` — `compute_treatment_probs` on
  `preprocessor.transform(...)`; no state changes, nothing written.
- `preprocessor_state()`, `save_preprocessor()`, `model_version`,
  `feature_names`.

### ModelUpdateService

`ModelUpdateService(config, db, storage)` creates versions. Every version is
committed the same way: the blob is written to storage, then
`insert_version` records the row and stamps `trained_version` on the
participants (for an observation-stream model, the observations) whose
responses it used for the first time, in one transaction. The row is the
commit point.

Version strings are `v` + the UTC creation time as `%Y%m%dT%H%M%S%f`
(`v20260929T120000123456`).

- `ensure_initial_model(preprocessor=None)` — if no version exists, records
  `build_model(config)` at its prior as kind `initial` with `n_responses = 0`;
  returns the latest version.
- `train(preprocessor=None)` — builds a fresh model and rebuilds it by base
  type: `StaticModel` uses no data; `AssignmentTimeModel.replay` receives
  every assigned participant; `OutcomeModel.train` receives every responded
  participant (`RuntimeError` if there are none). Rows are ordered by
  `created_at`. Records kind `full`; `n_responses` is the number of responded
  rows used. An `ObservationStreamModel` is instead trained on every row of
  `observations`, in `recorded_at` order, and `n_responses` counts those
  rows.
- `incremental_update(preprocessor=None)` — loads the latest version. A
  `StaticModel` keeps it (the current version is returned); a model that is
  not an `IncrementalModel` is rebuilt with `train`. Otherwise every responded
  participant with `trained_version IS NULL` is passed to `partial_fit` in
  `created_at` order (`RuntimeError` if there are none), and the result is
  recorded as kind `incremental` with `n_responses` = previous + new.

The model of every kind of version comes from `build_version(config, kind,
observations, previous=..., seed=...)` (`designate.services`): the prior for
`initial`, `rebuild` over every unit for `full`, and the previous version as
loaded from its blob with `fold` over the new units for `incremental`.
`incremental_update` picks the kind with `update_kind`, as replay does. The
replay engine builds its versions with the same function, then stores and
reloads each one as production does.

Errors propagate to the caller; nothing falls back silently.

Observations are built from stored rows: `covariates` from `processed_data`
via the current feature names, `treatment`, `response`, and `propensity` =
`assignment_probs[treatment]` when that is a number in `(0, 1]`, else `None`.
An observation-stream `Observation` also has its `observation_id` and no
propensity. An empty `processed_data` (a uniform fallback registration made
without covariates) gives a vector of NaN.

### MonitorService

`MonitorService(config, db).check_thresholds()` returns a `MonitorAction`.
It applies `due_update(updates, total=..., untrained=..., latest=...,
baseline=...)`, a pure function the replay engine also uses. Each count is
a zero-argument callable (a database query for the monitor), called only
when the rule reaches it; `update_kind(action, model_class)` gives the kind of version that
`ModelUpdateService` then records (`full` for an incremental update of a
model that is not an `IncrementalModel`, none for a `StaticModel`). The rule:

1. `NONE` for a `StaticModel`.
2. With `updates.final_update_at`: `NONE` if the latest version's
   `n_responses` is at least that milestone; otherwise `INCREMENTAL_UPDATE`
   if the total count has reached it.
3. `FULL_RETRAIN` if the number of responded participants minus the
   `n_responses` of the latest `full` or `initial` version is at least
   `updates.retrain_every`.
4. `INCREMENTAL_UPDATE` if at least `updates.incremental_every` responded
   participants have `trained_version IS NULL`.
5. `NONE` otherwise.

For an `ObservationStreamModel` every count is of stored observations
instead of responded participants.

The counters are independent: an incremental update stamps
`trained_version` (resetting the second count) but does not change the first,
which only a full rebuild resets.

### Update flow

```mermaid
sequenceDiagram
    participant API as Runner API
    participant AS as AssignmentService
    participant DB as Database
    participant ST as Storage
    participant MS as MonitorService
    participant MU as ModelUpdateService

    API->>AS: assign(pid, covariates)
    AS->>DB: upsert_participant(raw_data, processed_data, treatment, assignment_probs, model_version)
    API->>DB: record_response(pid, response)  [response_time = now]
    MS->>DB: count_participants(RESPONDED), latest_version(full|initial)
    MS->>DB: count_participants(RESPONDED, UNTRAINED)
    MS-->>API: INCREMENTAL_UPDATE
    MU->>DB: latest_version()
    MU->>ST: load_model(latest)
    MU->>DB: query_participants(RESPONDED, UNTRAINED)
    MU->>ST: save_model(new version, blob)
    MU->>DB: insert_version(row) + stamp trained_version  [one transaction]
    AS->>DB: get_version(new)
    AS->>ST: load_model(new)
```

A response recorded while an update runs is either in that update's query
(and stamped by it) or not (and left `NULL` for the next one), so each
response is applied to the incremental chain exactly once.

### AsyncOrchestrator

`AsyncOrchestrator(runtime_config, experiment_config, db, storage)` lives in the
runner package.

- **Start** — `ensure_initial_model` with the fresh preprocessor's state,
  `load_model()`, then two background tasks.
- **Thread pool** — assignments, threshold checks, updates and model loads run
  in a `ThreadPoolExecutor(max_workers)`. Response and observation
  submissions run in asyncio's default thread pool instead, except in
  `response_barrier` mode.
- **Monitor loop** — every `monitor_poll_interval` seconds, runs
  `check_thresholds` and then `train` or `incremental_update`.
- **Refresh loop** — every `model_refresh_interval` seconds, reads
  `db.latest_version()` and loads it if it differs from the loaded version
  (versions recorded by other processes).
- **Updates** — the monitor loop, `manual_train` (`POST /train`) and refresh
  reloads share one `asyncio.Lock`. An update takes a preprocessor snapshot,
  runs the update, and loads the new version. Assignments are not gated by
  this lock, except in `updates.mode: response_barrier`: there the monitor
  loop is not started, and assignments, response and observation
  submissions all take the lock; a submission checks the thresholds and
  makes and loads the due update before releasing it. If that update fails,
  the failure is logged, the submission still succeeds (it is already
  stored) and the next submission retries. Startup also makes an update that
  is already due.
- **Background assignments** — `submit_in_background` keeps one task per
  participant until it finishes; a second submission returns `False`, and
  `submit_and_assign` for a pending participant awaits the same task. Waiters
  use `asyncio.shield`, so a timeout does not cancel the assignment.
- **Stop** — cancels the loops, waits for pending assignments, shuts the pool
  down and calls `save_preprocessor()`.

```text
asyncio.Lock (orchestrator)       threading.Lock (AssignmentService)
├── train / incremental_update    ├── preprocess + assign_treatment + persist
├── load new version              ├── model swap (+ assignment-time catch-up)
└── refresh reload                └── preprocessor snapshot
```

`Metrics` (`runner/src/runner/metrics.py`) records assignment and update
durations and counts; see [`GET /metrics`](../reference/rest-api.md#get-metrics).
