# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing across a uv workspace of four packages.

## Architecture

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization (streaming covariate preprocessing)
├── runner/                   # FastAPI deployment app (not published)
├── analysis/                 # PyPI: designate-analysis — JupyterLab analysis environment
├── pyproject.toml            # Workspace config, shared ruff/ty settings
└── .github/workflows/        # CI + PyPI publishing
```

**Data flow:** Participant covariates arrive via the runner API → onorm normalizes them incrementally → designate assigns treatment (via its built-in BWD model) while maintaining covariate balance → designate persists results and manages model lifecycle.

## Package Summaries

### designate (PyPI: `designate-core`)

Core library for adaptive experimental design. Provides models, services, storage backends, and configuration loading.

Key imports:
```python
from designate.models import BaseModel, FixedProbabilityModel, DoubleThompsonSamplingModel
from designate.models import EpsGreedyMixin, BootstrapTSMixin, JoblibMixin
from designate.services import AssignmentService, MonitorService, ModelUpdateService
from designate.storage import StorageBackend, FilesystemStorage, MemoryStorage
from designate.db import DatabaseBackend, SQLiteBackend, PostgresBackend
from designate.config import load_config, ExperimentConfig
```

Key paths:
- `designate/src/designate/models/` — pluggable model system (fixed probability, Thompson sampling, dueling bandits, Balancing Walk Design, Tsallis-INF) with composable mixins (EpsGreedyMixin, BootstrapTSMixin, JoblibMixin)
- `designate/src/designate/services/` — assignment, monitoring, model update orchestration
- `designate/src/designate/storage/` — filesystem and in-memory model artifact backends
- `designate/src/designate/db/` — SQLite and PostgreSQL participant/checkpoint storage
- `designate/src/designate/config/` — experiment schema, YAML/JSON config loading
- `designate/tests/` — comprehensive test suite

### onorm (PyPI: `onorm`)

Online normalization library for streaming data. All normalizers update incrementally with constant memory.

- **Normalizers:** StandardScaler (Welford's), MinMaxScaler, Winsorizer (TDigest), QuantileTransformer (TDigest + inverse CDF), MultivariateNormalizer (online covariance + Cholesky), FeatureHasher (hashing trick)
- **Pipeline:** Chain normalizers sequentially via `Pipeline`
- **API pattern:** `partial_fit(x)` → `transform(x)` → `partial_fit_transform(x)` with JSON serialization (`to_json`/`from_json`)

Key paths:
- `onorm/src/onorm/` — normalizer implementations
- `onorm/tests/` — test suite per normalizer

Core dependencies: numpy, scipy, fastdigest

### runner (PyPI: `designate-runner`)

FastAPI deployment app that wires designate-core and onorm into a web service.

Key imports:
```python
from runner.main import app
from runner.config import Settings
from runner.orchestration import Orchestrator
from runner.metrics import MetricsCollector
```

Key paths:
- `runner/src/runner/` — app entry point, config, metrics, middleware, and orchestration
- `runner/tests/` — test suite

### analysis (PyPI: `designate-analysis`)

JupyterLab analysis environment for post-hoc experiment analysis. Connects to an experiment's database and model storage, loads participant data into pandas DataFrames, and runs Monte Carlo replays to estimate marginal treatment probabilities.

Key imports:
```python
from analysis.data import connect_db, connect_storage, load_participants, load_model, load_normalizer
from analysis.replay import replay, run_replication, ReplayResult
from analysis.snapshots import load_participants_at, load_state_timeline, diff_between_versions
from analysis.environ import session_info
from analysis.plots import plot_state_timeline
```

Key paths:
- `analysis/src/analysis/` — data extraction, replay engine, snapshots, environment reporting, plots
- `analysis/tests/` — test suite
- `analysis/notebooks/` — getting started notebook

Core dependencies: designate-core, onorm, pandas, jupyterlab

## Tooling

### Task Tracking
- **beads** for task management across the workspace

### Python Quality (Astral)
- **uv** — package/project management and virtual environments
- **ruff** — linting and formatting
- **ty** — type checking

Do not introduce other package managers, linters, formatters, or type checkers.

### Common Commands

```bash
# Dependencies
uv sync                     # Install/sync all workspace packages
uv sync --all-packages      # Sync all packages in the workspace

# Code quality
uv run ruff check .         # Lint
uv run ruff check --fix .   # Lint with auto-fix
uv run ruff format .        # Format
uv run ty check             # Type check

# Testing
uv run pytest               # Run all tests
uv run pytest onorm/tests/  # Run package-specific tests

# Task tracking
bd ready                    # Show available work
bd list                     # All open issues
```

### Ruff Configuration (workspace root pyproject.toml)
- Line length: 100
- Quote style: double
- Target: Python 3.12
- Lint rules: E, W, F, C90, I, UP, B, SIM

## Development Guidelines

- Each package is independent with its own `pyproject.toml`
- designate-core depends on onorm; runner depends on designate-core; analysis depends on designate-core and onorm
- Balancing Walk Design (BWD) is implemented natively in designate-core (`designate.models.bwd_model`), not as an external dependency
- All normalizer and balancer state must be JSON-serializable for storage and model versioning
- Timestamps are always UTC; version boundaries use `response_time < version_time`
- Models, normalizers, and balancers must be restorable from serialized state
- Never store raw historical data in normalizers or balancers — constant memory only

## CI/CD

- **Per-package CI:** Triggers on changes to each package directory (ruff check, format, ty, pytest)
- **Workspace CI:** Runs on all PRs (full lint, format, type check, all tests)
- **PyPI publishing:** Tag-triggered (`onorm-v*`, `designate-core-v*`, `designate-runner-v*`, `designate-analysis-v*`) via trusted publishers
- **Pre-commit:** ruff (check + format) and ty hooks configured in `.pre-commit-config.yaml`
