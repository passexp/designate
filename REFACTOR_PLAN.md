# Designate Refactor Plan

## Process

This refactor follows a three-step planning process:

1. **Iterate on this planning document** — define the target architecture, key design decisions, and high-level epics. *(This document — iterate until solid.)*
2. **Break epics into granular tasks** — for each epic, enumerate concrete, actionable tasks with clear acceptance criteria. Add them to beads as issues organized under their parent epic.
3. **Load tasks into beads** — each task becomes a bead with dependencies wired up so work can proceed in the right order. Use `bd epic` and `bd create` to structure the tracker.

**Steps 1 and 2 are complete.** All 11 epics have been broken into 46 granular tasks with acceptance criteria and loaded into beads with dependency chains wired up. We are now on **step 3** — executing tasks in dependency order starting with Epic 1.

---

## Goal

Separate the reusable library logic from the FastAPI deployment app, producing three independently publishable PyPI packages plus a deployment-only runner, all in a uv workspace monorepo:

| Package dir | PyPI name | Import name | Description |
|---|---|---|---|
| `designate/` | `designate-core` | `designate` | Primary package for adaptive experimental designs |
| `onorm/` | `onorm` | `onorm` | Online normalization for streaming data |
| `bwd/` | `bwd` | `bwd` | Balancing Walk Design for covariate-adaptive assignment |
| `runner/` | *(not published)* | `runner` | FastAPI deployment app |

A single `uv.lock` at the workspace root ensures version consistency. Each package has its own PEP 621 `pyproject.toml` and is independently publishable.

Secondary goals:
- Adopt consistent linting/typechecking/formatting (ruff + ty) across the entire codebase
- Platform-agnostic deployment via Docker Compose on any infrastructure

**Note**: This is research code, not yet in production. There is no persistent data that needs migration. Breaking changes during intermediate steps are acceptable.

---

## Current → Target Structure

### Current

```
designate/                          # monorepo root
├── designate-core/                 # Monolith: FastAPI + services + models + DB
│   ├── backend/
│   │   ├── main.py                 # FastAPI app
│   │   ├── covariate_schema.json   # ad-hoc schema config
│   │   └── app/                    # assignment, model_update, monitor, database, preprocessing,
│   │                               # config (env vars only), schema_manager, metrics
│   ├── models/                     # BaseModel, Fixed, Tree, DTS
│   ├── database/                   # SQL schema
│   └── s3_model_storage/           # Versioned model artifacts
├── onorm/                          # Online normalization (Poetry)
└── balancer-package/               # BWD (Poetry)
```

### Target

```
designate/                            # uv workspace root
├── pyproject.toml                    # workspace definition + shared tool config
├── uv.lock                          # single lockfile
│
├── designate/                        # PyPI: designate-core
│   ├── pyproject.toml
│   ├── src/designate/
│   │   ├── __init__.py
│   │   ├── config/                   # validated experiment configuration
│   │   │   ├── __init__.py
│   │   │   ├── schema.py            # Pydantic models for experiment config
│   │   │   └── loader.py            # load/validate JSON or YAML config files
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── fixed.py
│   │   │   ├── tree.py
│   │   │   └── dts.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── assignment.py         # synchronous assignment logic
│   │   │   ├── model_update.py       # synchronous training pipeline
│   │   │   └── monitor.py            # threshold-checking logic (no polling loop)
│   │   ├── storage/
│   │   │   ├── __init__.py
│   │   │   ├── base.py              # StorageBackend ABC
│   │   │   ├── filesystem.py
│   │   │   └── memory.py
│   │   ├── db/
│   │   │   ├── __init__.py
│   │   │   ├── base.py              # DatabaseBackend ABC
│   │   │   ├── postgres.py          # psycopg (v3)
│   │   │   └── sqlite.py            # lightweight default
│   │   ├── preprocessing.py
│   │   └── types.py
│   └── tests/
│
├── onorm/                            # PyPI: onorm (migrated to uv)
├── bwd/                              # PyPI: bwd (renamed from balancer-package)
│
├── runner/                           # deployment only
│   ├── pyproject.toml
│   ├── src/runner/
│   │   ├── main.py                   # FastAPI app + async orchestration
│   │   ├── config.py                 # runtime config (env vars, polling intervals, etc.)
│   │   ├── orchestration.py          # async loops, queues, hot-swap, monitor polling
│   │   └── metrics.py
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── .env.example
│   ├── database/
│   │   └── 01-init-schema.sql
│   ├── docs/
│   │   └── deployment.md            # platform-agnostic deployment guide
│   └── tests/
│
├── tests/                            # workspace-level integration tests
│   ├── conftest.py
│   └── test_end_to_end.py
│
├── designate-core/                   # old monolith (reference, delete when done)
└── CLAUDE.md
```

Key structural differences from v1 of this plan:
- **No `normalizers/` or `balancers/` re-export modules** — users import `onorm` and `bwd` directly. The config system references them by name via registries; no second import path to maintain.
- **`sqlite.py` instead of `memory.py`** for the default database backend — real SQL semantics without Postgres, avoids reimplementing relational queries in dicts.
- **`runner/orchestration.py`** — all async patterns (queues, polling loops, hot-swap) live in the runner, not the library.
- **Workspace-level `tests/`** — integration tests that exercise cross-package interactions.

---

## Concurrency Model

The `designate` library is **synchronous**. The `runner` owns all async orchestration. This is the most important architectural boundary in the refactor.

### Library (designate): synchronous, no event loop

Services are plain classes with synchronous methods:

```python
class AssignmentService:
    def __init__(self, config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend): ...
    def load_model(self, version: str | None = None) -> None: ...
    def assign(self, participant_id: str, covariates: dict) -> str: ...

class ModelUpdateService:
    def __init__(self, config: ExperimentConfig, db: DatabaseBackend, storage: StorageBackend): ...
    def train(self) -> str: ...          # returns version string
    def batch_update(self) -> str: ...   # returns version string

class MonitorService:
    def __init__(self, config: ExperimentConfig, db: DatabaseBackend): ...
    def check_thresholds(self) -> MonitorAction: ...  # returns what to do, doesn't do it
```

The library never starts threads, creates tasks, or polls. `MonitorService.check_thresholds()` returns a value (`NONE`, `BATCH_UPDATE`, `FULL_RETRAIN`) — the caller decides what to do with it.

### Runner (runner): async orchestration

The runner wraps library services with async infrastructure:

```python
# runner/orchestration.py

class AsyncOrchestrator:
    """Owns all background loops, queues, and model hot-swap."""

    def __init__(self, assignment: AssignmentService, update: ModelUpdateService,
                 monitor: MonitorService, config: RuntimeConfig): ...

    async def start(self) -> None: ...   # launches background tasks
    async def stop(self) -> None: ...    # graceful shutdown

    # Background loops (asyncio.create_task)
    async def _monitor_loop(self) -> None:
        """Polls monitor.check_thresholds() on interval, triggers training."""
    async def _model_refresh_loop(self) -> None:
        """Polls storage for new versions, calls assignment.load_model()."""

    # Request handling
    async def submit_and_assign(self, participant_id: str, covariates: dict) -> str:
        """Preprocess → assign → return treatment. Runs sync service in thread pool."""
```

### Runner data flow

```mermaid
flowchart LR
    Frontend[Frontend]
    API[Backend API<br/>FastAPI]
    DB[(Database<br/>PostgreSQL)]
    Storage[Model Storage<br/>Filesystem]
    Training[Model Training<br/>Scheduled]

    Frontend -->|1. Submit Covariates| API
    API -->|2. Store Data| DB
    API -->|3. Get Treatment| Frontend
    Frontend -->|4. Submit Response| API
    API -->|5. Store Response| DB

    Training -->|6. Query Data| DB
    Training -->|7. Save Model| Storage
    API -->|8. Load Model| Storage

    DB -.->|Monitor<br/>Threshold| Training
```

### Why this split matters

- **Library consumers** (notebooks, scripts, other frameworks) use synchronous calls with no hidden background work. No event loop required.
- **Runner** owns the complexity: polling intervals, queue depth, hot-swap timing, graceful shutdown. All in one file (`orchestration.py`).
- **Testing**: library services are trivially testable (call method, check result). Runner orchestration tested separately with async test fixtures.
- **No version.txt polling in the library**: the current dual-slot system polls a file. In the refactored architecture, the runner's `_model_refresh_loop` checks storage for new versions and calls `assignment.load_model()` directly. The file-polling mechanism is an artifact of the old deployment and is not carried forward.

---

## Configuration System

Configuration is split into two layers: **experiment config** (what the experiment is) and **runtime config** (how it's deployed).

### Experiment config (library)

Defines the experiment itself. Portable across environments. Validated by `designate`.

```yaml
# experiment.yaml
experiment:
  name: "passexp-v1"
  description: "Treatment assignment experiment"

covariates:
  age:
    type: numeric
    required: true
    description: "Participant age in years"
    validation:
      min: 0
      max: 120
    normalization:
      method: minmax
  income:
    type: numeric
    required: false
    validation:
      min: 0
      max: 1000000
    normalization:
      method: standard
  category:
    type: categorical
    required: false
    validation:
      allowed_values: [premium, standard, basic]
    encoding: onehot
  previous_engagement:
    type: boolean
    required: false

treatments:
  labels: [Control, Treatment1, Treatment2]

model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 1.0
    n_mc: 1000

balancer:
  type: multibwd
  params:
    threshold: 0.5
```

### Experiment config validation (Pydantic)

```python
class CovariateConfig(BaseModel):
    type: Literal["numeric", "categorical", "boolean", "integer"]
    required: bool = False
    description: str = ""
    validation: NumericValidation | CategoricalValidation | None = None
    normalization: NormalizationConfig | None = None
    encoding: Literal["onehot", "ordinal"] | None = None

class ModelConfig(BaseModel):
    type: str  # validated against model registry
    hyperparameters: dict[str, Any] = {}

class ExperimentConfig(BaseModel):
    experiment: ExperimentMetadata
    covariates: dict[str, CovariateConfig]
    treatments: TreatmentConfig
    model: ModelConfig
    balancer: BalancerConfig | None = None
```

Loading: `config = ExperimentConfig.from_file("experiment.yaml")` validates everything upfront. The config object is passed to services at construction time.

### Runtime config (runner)

Deployment-specific settings. Configured via env vars and/or a separate file. Never part of the experiment definition.

```bash
# .env (runner)
DESIGNATE_CONFIG=./experiment.yaml    # path to experiment config
DATABASE_URL=postgresql://user:pass@host:5432/db
STORAGE_PATH=./model_storage

# Orchestration tuning
MONITOR_POLL_INTERVAL=300             # seconds between threshold checks
MODEL_REFRESH_INTERVAL=30            # seconds between model version checks
BATCH_SIZE=50                        # responses before batch update
RETRAIN_THRESHOLD=500                # responses before full retrain

# Server
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
```

The runner loads experiment config from `DESIGNATE_CONFIG`, constructs library services, then wraps them with async orchestration parameterized by the runtime config.

---

## Platform-Agnostic Deployment

### Design principles

The runner makes **zero assumptions** about the underlying infrastructure:

- **No cloud-specific SDKs** in the runner or designate package (no boto3, azure-sdk, etc.)
- **No cloud-specific storage**: model artifacts use local filesystem (mountable volumes), not S3/Blob directly. Cloud object storage is exposed to containers via volume mounts or FUSE.
- **Database via connection string**: `DATABASE_URL` env var — works with any PostgreSQL provider (RDS, Azure Database, DigitalOcean Managed DB, self-hosted, local)
- **Docker Compose as the deployment primitive**: works identically on any machine that runs Docker (VPS, bare metal, cloud VM, local dev machine)
- **Configuration via files + env vars**: experiment config is a YAML/JSON file mounted into the container. Deployment-specific settings (database URL, ports) are env vars.

### Deployment guide outline (`runner/docs/deployment.md`)

1. **Prerequisites**: Docker, Docker Compose, a PostgreSQL database (managed or self-hosted)
2. **Quick start**: `docker compose up` with bundled postgres
3. **Configuration**: How to write an experiment config file, env vars reference
4. **Production deployment on any VPS/VM**:
   - Provision a machine (any provider: AWS EC2, Azure VM, DigitalOcean Droplet, Hetzner, Linode, bare metal)
   - Install Docker + Compose
   - Clone repo, configure `.env` and experiment config
   - `docker compose up -d`
   - Optional: managed PostgreSQL instead of docker postgres (just change `DATABASE_URL`)
   - Optional: reverse proxy (nginx/caddy) for HTTPS
5. **Persistent storage**: volume mounts for model artifacts and database data
6. **Monitoring**: health check endpoints, log access
7. **Upgrading**: pull new images, `docker compose up -d`

---

## Database Abstraction

### Design rationale

The library provides a `DatabaseBackend` ABC with a **consolidated interface** — 7 methods covering all current operations (down from 13 ad-hoc functions). Two implementations ship with the library:

- **`SQLiteBackend`** — default for local use, notebooks, and testing. Real SQL semantics without external infrastructure. No dict-based reimplementation of relational queries.
- **`PostgresBackend`** — optional dependency (`pip install designate-core[postgres]`). Uses `psycopg` (v3) for native async support in the runner.

### ABC interface

```python
class DatabaseBackend(ABC):
    """Minimal database operations for experimental design."""

    # ── Participant CRUD ──

    @abstractmethod
    def upsert_participant(self, participant_id: str, fields: dict[str, Any]) -> None:
        """Insert or update participant record. Consolidates save_covariates,
        update_processed_data, update_assignment_results, save_response."""

    @abstractmethod
    def get_participant(self, participant_id: str, fields: list[str]) -> dict[str, Any] | None:
        """Retrieve specific fields for a participant by ID.
        Consolidates get_treatment, get_participant_for_assignment."""

    @abstractmethod
    def query_participants(
        self,
        fields: list[str],
        where: dict[str, Any] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query participants with filters. Consolidates load_training_data."""

    @abstractmethod
    def count_participants(self, where: dict[str, Any] | None = None) -> int:
        """Count participants matching criteria. Consolidates get_new_data_count_since."""

    # ── Model checkpoints ──

    @abstractmethod
    def insert_checkpoint(self, version_time: datetime) -> None:
        """Record a new model version checkpoint."""

    @abstractmethod
    def get_latest_checkpoint(self) -> datetime | None:
        """Get the most recent checkpoint timestamp."""

    # ── Utility ──

    @abstractmethod
    def health_check(self) -> bool:
        """Test database connectivity."""
```

### Where filter convention

The `where` parameter uses a simple dict convention:

```python
# Equality
db.count_participants(where={"response_is_not_null": True})

# Temporal filters
db.query_participants(
    fields=["participant_id", "processed_data", "treatment", "response"],
    where={"response_time_before": version_time, "response_is_not_null": True},
    order_by="response_time",
)
```

Filters are a fixed set of named predicates (not arbitrary SQL). Each backend maps them to its query language. This keeps the ABC simple while avoiding a full query builder.

---

## uv Workspace Configuration

### Root `pyproject.toml`

```toml
[project]
name = "designate-workspace"
version = "0.0.0"
requires-python = ">=3.12"

[tool.uv.workspace]
members = ["designate", "onorm", "bwd", "runner"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.format]
quote-style = "double"

[tool.ruff.lint]
select = ["E", "W", "F", "C90", "I", "UP", "B", "SIM"]
```

### Cross-package dependencies

```toml
# designate/pyproject.toml
[project]
name = "designate-core"
version = "0.1.0"
dependencies = ["onorm>=0.3", "bwd>=0.2", "numpy>=1.22", "pydantic>=2.5"]

[project.optional-dependencies]
postgres = ["psycopg[binary]>=3.1"]
yaml = ["pyyaml>=6.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.uv.sources]
onorm = { workspace = true }
bwd = { workspace = true }
```

```toml
# runner/pyproject.toml
[project]
name = "designate-runner"
dependencies = [
    "designate-core[postgres,yaml]",
    "fastapi>=0.104",
    "uvicorn[standard]>=0.24",
    "python-dotenv>=1.0",
]

[tool.uv.sources]
designate-core = { workspace = true }
```

---

## Key Design Decisions

### 1. Synchronous library, async runner

The `designate` library is fully synchronous — plain classes with plain methods. The runner owns all async orchestration (polling loops, queues, hot-swap, background tasks). This means the library works in notebooks, scripts, and any framework without requiring an event loop. See [Concurrency Model](#concurrency-model).

### 2. Experiment config vs. runtime config

Experiment configuration (covariates, treatments, model, balancer) is a portable YAML/JSON file validated by the library. Runtime configuration (polling intervals, database URLs, storage paths) is env vars owned by the runner. The two are never mixed. See [Configuration System](#configuration-system).

### 3. Consolidated database abstraction

A 7-method `DatabaseBackend` ABC covers all operations. `SQLiteBackend` is the default (real SQL, no infrastructure). `PostgresBackend` is an optional dependency using `psycopg` v3. Named predicate filters instead of arbitrary SQL. See [Database Abstraction](#database-abstraction).

### 4. Storage abstraction

- **`StorageBackend` ABC**: `save_model()`, `load_model()`, `get_latest_version()`, `list_versions()`
- **`MemoryStorage`**: default for interactive/notebook use
- **`FilesystemStorage`**: for runner and persistent use

### 5. No re-export wrappers for onorm/bwd

Users import `onorm` and `bwd` directly. The config system references normalizers and balancers by name via registries — that's the integration point. No `designate.normalizers` or `designate.balancers` modules to keep in sync.

### 6. Platform-agnostic deployment

Docker Compose is the deployment primitive. No cloud-specific code or SDKs. Database via connection string, storage via volume mounts.

### 7. Component placement

| Component | `designate` | `runner` |
|---|---|---|
| Experiment config schema + validation | x | |
| Runtime config (env vars, intervals) | | x |
| Models + model registry | x | |
| Services (assignment, model_update, monitor) | x | |
| Preprocessing | x | |
| StorageBackend + impls | x | |
| DatabaseBackend + impls | x | |
| Async orchestration (loops, queues, hot-swap) | | x |
| FastAPI app, endpoints | | x |
| Deployment metrics | | x |
| Docker/compose | | x |
| SQL schema | | x |
| Deployment documentation | | x |

### 8. Tooling

- **ruff** for linting + formatting (workspace root config)
- **ty** for type checking
- **uv** for package management
- Drop: black, isort, pylint, pyright, basedpyright, mypy

---

## Versioning Strategy

### Workspace lockfile

A single `uv.lock` at the workspace root pins all transitive dependencies. Any deployment built from a given commit gets identical dependency versions. This is the primary reproducibility mechanism.

### Package versions

Each package has its own version in its `pyproject.toml`. For PyPI releases:
- `onorm` and `bwd` are independently versioned and released (they have their own GitHub repos and release cadences).
- `designate-core` specifies minimum version bounds on `onorm` and `bwd` (`onorm>=0.3`, `bwd>=0.2`). Within the workspace, `tool.uv.sources` overrides these to use the local workspace copies.
- The runner is not published to PyPI. It pins `designate-core` via workspace source.

### Deployment reproducibility

A deployment is fully defined by:
1. The git commit (pins all source code including `uv.lock`)
2. The experiment config file
3. The runtime env vars

No additional version coordination needed. The lockfile handles dependency consistency.

---

## Testing Strategy

### Per-package unit tests

Each package has its own `tests/` directory with unit tests:

```bash
uv run --package onorm pytest onorm/tests/
uv run --package bwd pytest bwd/tests/
uv run --package designate-core pytest designate/tests/
uv run --package designate-runner pytest runner/tests/
```

`designate` tests use `SQLiteBackend` and `MemoryStorage` by default — no external infrastructure needed.

### Workspace integration tests

Top-level `tests/` exercises cross-package interactions:

```bash
uv run pytest tests/
```

These test the full flow: config loading → service construction → assignment → response → training → model reload. Uses in-memory/SQLite backends.

### bwd test cleanup

The current `bwd` tests use `pytest-order` with `global` state, which is a test smell. As part of the tooling migration (Epic 1), refactor these to use proper fixtures.

---

## CI/CD

### Per-package CI

Each package gets a GitHub Actions workflow that triggers **only when that package is modified** (path filters):

```yaml
# .github/workflows/onorm.yml
on:
  push:
    paths: ['onorm/**']
  pull_request:
    paths: ['onorm/**']
```

Each runs: `uv sync` → `ruff check` → `ruff format --check` → `ty check` → `pytest`.

### Workspace CI

A workspace-level workflow triggers on **any** change:

```yaml
# .github/workflows/workspace.yml
on: [push, pull_request]
```

Runs: full `uv sync` → workspace-wide `ruff` + `ty` → all package tests → integration tests.

### PyPI publishing

Separate release workflows per package, triggered by git tags (`onorm-v*`, `bwd-v*`, `designate-core-v*`). Uses `uv build` + `uv publish` (or trusted publishers).

---

## Epics

### Epic 1: Workspace scaffolding & tooling migration
- Create root `pyproject.toml` with workspace config and shared ruff/ty settings
- Migrate `onorm` from Poetry → uv/PEP 621
- Rename `balancer-package/` → `bwd/`, migrate Poetry → uv/PEP 621
- Clean up `bwd` tests: replace `pytest-order` + global state with fixtures
- Verify `uv sync`, all existing tests pass
- Initialize beads

### Epic 2: Create `designate` package skeleton + config system
- Create `designate/pyproject.toml` (name: `designate-core`), `src/designate/__init__.py`
- Design and implement `ExperimentConfig` Pydantic models (experiment config only — no runtime settings)
- Config file loader (JSON + YAML)
- Workspace dependencies on onorm and bwd
- Unit tests for config validation

### Epic 3: Extract models
- Move models to `designate/src/designate/models/`
- Create model registry (config references models by name)
- Clean up, type annotate
- Unit tests

### Epic 4: Create storage abstraction
- `StorageBackend` ABC, `MemoryStorage`, `FilesystemStorage`
- Unit tests

### Epic 5: Extract and refactor services (synchronous)
- Move assignment, model_update, monitor to `designate/src/designate/services/`
- **All services are synchronous** — no asyncio, no threads, no polling loops
- `MonitorService.check_thresholds()` returns an action enum, doesn't trigger anything
- `AssignmentService.load_model()` is a synchronous method, no hot-swap loop
- Services constructed from `ExperimentConfig` + `DatabaseBackend` + `StorageBackend`
- Extract preprocessing (driven by covariate config)
- Unit tests with SQLite + MemoryStorage backends

### Epic 6: Create database abstraction
- `DatabaseBackend` ABC (7-method consolidated interface)
- `SQLiteBackend` implementation
- `PostgresBackend` implementation (psycopg v3, optional dep)
- Named predicate filters for `where` clauses
- Unit tests for both backends

### Epic 7: Build the runner app
- FastAPI app importing from `designate`
- Runtime config from env vars (`runner/config.py`)
- `AsyncOrchestrator` with monitor polling loop, model refresh loop, assignment handling
- Port endpoints from current monolith
- Docker Compose, Dockerfile, SQL schema
- Integration tests

### Epic 8: CI/CD setup
- Per-package GitHub Actions workflows (path-filtered triggers)
- Workspace-level CI workflow
- ruff + ty + pytest in all workflows
- Pre-commit hooks

### Epic 9: Deployment documentation
- Platform-agnostic deployment guide (Docker Compose on any VPS/VM)
- Quick start guide
- Experiment config reference
- Runtime config reference (env vars)

### Epic 10: Code quality pass
- ruff + ty across entire codebase, fix all issues
- Update CLAUDE.md for new structure

### Epic 11: Cleanup
- Delete `designate-core/`
- Final documentation review
