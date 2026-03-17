# Database Schemas

Designate uses a relational database to persist participant records and model version checkpoints. Three backends are provided: **SQLite** (default, zero-config), **PostgreSQL** (production), and **DoltgreSQL** (production with Git-style versioning).

All backends share a common `DatabaseBackend` base class and auto-create tables on first connection using `CREATE TABLE IF NOT EXISTS`. There is no migration system — schema changes are handled by adding columns with defaults or creating new tables.

Source files:

- `designate/src/designate/db/__init__.py` — `connect_db` factory, lazy imports
- `designate/src/designate/db/base.py` — abstract base, `Dialect`, predicates
- `designate/src/designate/db/sqlite.py` — SQLite implementation
- `designate/src/designate/db/postgres.py` — PostgreSQL implementation
- `designate/src/designate/db/dolt.py` — DoltgreSQL implementation (extends PostgresBackend)

## Connecting to a Database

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

## Tables

### `participants`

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

### `model_checkpoints`

Tracks when model versions were trained. Used by `MonitorService` to determine how many new responses have arrived since the last training run, and by `ModelUpdateService` to scope incremental updates.

| Column | SQLite Type | PostgreSQL Type | Description |
|--------|------------|-----------------|-------------|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | `SERIAL PRIMARY KEY` | Auto-incrementing row ID |
| `version_time` | `TEXT NOT NULL` | `TIMESTAMPTZ NOT NULL UNIQUE` | Timestamp when the model version was trained |

**Indexes:**

- `idx_model_checkpoints_version_time` on `version_time`

## Dialect Abstraction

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

## Predicate System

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

## Column Validation

All user-provided column names are validated against a whitelist (`VALID_COLUMNS`) before being interpolated into SQL. This is a defense-in-depth measure since column names cannot use parameterized placeholders.

```python
VALID_COLUMNS = frozenset({
    "participant_id", "raw_data", "processed_data", "treatment",
    "assignment_probs", "model_version", "response", "created_at",
    "response_time",
})
```

JSON-typed columns (`raw_data`, `processed_data`, `assignment_probs`) are tracked separately in `JSON_COLUMNS` so the upsert logic knows to use `json_placeholder` and `json.dumps` for those values.

## Thread Safety

- **SQLite**: Uses thread-local storage (`threading.local()`) to give each thread its own `sqlite3.Connection`. Tables are initialized per-connection via `executescript`. This is necessary because the runner dispatches assignments to a `ThreadPoolExecutor`.

- **PostgreSQL**: Uses a single `psycopg.connect()` connection with autocommit mode. psycopg v3 connections are thread-safe in autocommit mode since each `execute` call is an independent transaction.

## Data Flow Through the Database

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

## Implementing a New Backend

To add a new database backend (e.g., DynamoDB, CockroachDB):

1. Subclass `DatabaseBackend` in a new module under `designate/src/designate/db/`.
2. Define a `Dialect` instance describing how your backend handles placeholders, JSON, datetimes, and row access.
3. Set `_dialect` and `_conn` in `__init__`.
4. Write `_INIT_SQL` for your backend's DDL (matching the column names and semantics above).
5. Implement `health_check()`.
6. Override `_commit()` if your backend uses autocommit.

The base class provides all CRUD and query logic — you only need to handle connection management and dialect configuration.

## DoltgreSQL Backend

[DoltgreSQL](https://github.com/dolthub/doltgresql) is Dolt's Postgres-compatible server. It speaks the Postgres wire protocol, so `DoltBackend` inherits all CRUD, dialect, and health-check behavior from `PostgresBackend` — same DDL, same `psycopg` driver, same SQL syntax.

```
DatabaseBackend (ABC)
├── SQLiteBackend          — local dev, in-memory testing
├── PostgresBackend        — vanilla Postgres production
│   └── DoltBackend        — DoltgreSQL: Postgres + Git-style versioning
```

### URL Convention

Use the `dolt://` URL prefix to signal DoltgreSQL:

```
DATABASE_URL=dolt://postgres:password@doltgresql:5432/designate
```

The runner (and analysis package) strip the `dolt://` prefix and replace it with `postgresql://` for `psycopg`, while instantiating `DoltBackend` instead of `PostgresBackend`.

### Versioning Methods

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

### Auto-Commit on Checkpoint

When `auto_commit_on_checkpoint=True` (the default), `DoltBackend.insert_checkpoint()` automatically creates a Dolt commit after recording each model checkpoint. This means every model version boundary is an atomic database snapshot.

```python
# These happen atomically:
db.insert_checkpoint(version_time)
# → INSERT INTO model_checkpoints ...
# → SELECT dolt_commit('-Am', 'Model checkpoint 2025-08-24T04:47:52+00:00')
```

### When to Use DoltgreSQL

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

### Implementation Notes

**EXCLUDED pseudotable:** DoltgreSQL does not support the `EXCLUDED` pseudotable in `ON CONFLICT ... DO UPDATE SET col = EXCLUDED.col`. `DoltBackend.upsert_participant()` works around this by repeating values in the SET clause with fresh parameter placeholders.

**TIMESTAMPTZ precision:** DoltgreSQL truncates `TIMESTAMPTZ` to second precision. The monitor and model-update services rely on microsecond-precision boundaries to partition responses by model version. `DoltBackend` adds companion TEXT columns (`response_time_us`, `version_time_us`) that store full-precision ISO 8601 strings. Query predicates use a hybrid strategy: the indexed TIMESTAMPTZ column handles the fast path (strictly before/after by second), and falls back to TEXT comparison for same-second disambiguation.

**psycopg compatibility:** psycopg-binary's bundled `libpq` segfaults when parsing DoltgreSQL's TIMESTAMPTZ wire format. The runner and analysis Dockerfiles set `PSYCOPG_IMPL=python` to use the pure-Python psycopg implementation with the system `libpq5` package, which handles the format correctly.
