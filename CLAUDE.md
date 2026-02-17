# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing across a uv workspace of four packages.

## Architecture

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization (streaming covariate preprocessing)
├── bwd/                      # PyPI: bwd — Balancing Walk Design (covariate-adaptive assignment)
├── runner/                   # FastAPI deployment app (not published)
├── pyproject.toml            # Workspace config, shared ruff/ty settings
└── .github/workflows/        # CI + PyPI publishing
```

**Data flow:** Participant covariates arrive via the runner API → onorm normalizes them incrementally → bwd assigns treatment while maintaining covariate balance → designate persists results and manages model lifecycle.

## Package Summaries

### designate (PyPI: `designate-core`)

Core library for adaptive experimental design. Provides models, services, storage backends, and configuration loading.

Key imports:
```python
from designate.models import BaseModel, FixedProbabilityModel, DoubleThompsonSamplingModel
from designate.services import AssignmentService, MonitorService, ModelUpdateService
from designate.storage import StorageBackend, FilesystemStorage, MemoryStorage
from designate.db import DatabaseBackend, SQLiteBackend, PostgresBackend
from designate.config import load_config, ExperimentConfig
```

Key paths:
- `designate/src/designate/models/` — pluggable model system (fixed probability, Thompson sampling, dueling bandits)
- `designate/src/designate/services/` — assignment, monitoring, model update orchestration
- `designate/src/designate/storage/` — filesystem and in-memory model artifact backends
- `designate/src/designate/db/` — SQLite and PostgreSQL participant/checkpoint storage
- `designate/src/designate/config/` — experiment schema, YAML/JSON config loading
- `designate/tests/` — comprehensive test suite

### onorm (PyPI: `onorm`)

Online normalization library for streaming data. All normalizers update incrementally with constant memory.

- **Normalizers:** StandardScaler (Welford's), MinMaxScaler, Winsorizer (TDigest), QuantileTransformer (TDigest + inverse CDF), MultivariateNormalizer (online covariance + Cholesky)
- **Pipeline:** Chain normalizers sequentially via `Pipeline`
- **API pattern:** `partial_fit(x)` → `transform(x)` → `partial_fit_transform(x)` with JSON serialization (`to_json`/`from_json`)

Key paths:
- `onorm/src/onorm/` — normalizer implementations
- `onorm/tests/` — test suite per normalizer

Core dependencies: numpy, scipy, fastdigest

### bwd (PyPI: `bwd`)

Balancing Walk Design for covariate-adaptive online treatment assignment. Reference implementation of Arbour et al. (ICML 2022).

- **Classes:** `BWD`, `BWDRandom`, `MultiBWD` (k>2 treatments), `Online` (auto-expanding wrapper)
- **API pattern:** `assign_next(x)` returns treatment; `assign_all(X)` for batch
- **Serialization:** `bwd.serialization.serialize`/`deserialize`

Key paths:
- `bwd/src/bwd/` — BWD implementations and serialization
- `bwd/tests/` — empirical imbalance reduction validation

Core dependency: numpy

### runner

FastAPI deployment app that wires designate, onorm, and bwd into a web service. Not published to PyPI.

Key paths:
- `runner/src/` — app entry point and config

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
uv sync --all-packages      # Include all optional deps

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
- designate-core depends on both onorm and bwd; runner depends on designate-core
- All normalizer and balancer state must be JSON-serializable for storage and model versioning
- Timestamps are always UTC; version boundaries use `response_time < version_time`
- Models, normalizers, and balancers must be restorable from serialized state
- Never store raw historical data in normalizers or balancers — constant memory only

## CI/CD

- **Per-package CI:** Triggers on changes to each package directory (ruff check, format, ty, pytest)
- **Workspace CI:** Runs on all PRs (full lint, format, type check, all tests)
- **PyPI publishing:** Tag-triggered (`onorm-v*`, `bwd-v*`, `designate-core-v*`) via trusted publishers
- **Pre-commit:** ruff (check + format) and ty hooks configured in `.pre-commit-config.yaml`
