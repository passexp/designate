# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing across three integrated repositories.

## Architecture

```
designate/
├── designate-core/     # Orchestration layer: FastAPI backend, model management, DB
├── onorm/              # Online normalization: streaming covariate preprocessing
└── balancer-package/   # Covariate-adaptive assignment: Balancing Walk Design (BWD)
```

**Data flow:** Participant covariates arrive via the designate-core API → onorm normalizes them incrementally → balancer-package (bwd) assigns treatment while maintaining covariate balance → designate-core persists results and manages model lifecycle.

## Repository Summaries

### designate-core (private — passexp/designate-core)

Orchestration backend built on FastAPI + PostgreSQL. Handles the full experiment lifecycle:

- **API endpoints:** `/submit-covariates`, `/get-treatment`, `/submit-response`, `/train`, `/health`
- **Assignment service:** Async queue-based with hot-swap dual-slot model architecture (polls `version.txt` every 30s for zero-downtime updates)
- **Monitor service:** Background polling that triggers batch updates (default 50 responses) or full retraining (default 500 responses)
- **Model system:** Pluggable `BaseModel` interface with implementations for fixed probability, tree-based rules, and Double Thompson Sampling (dueling bandits)
- **Versioning:** UTC timestamp versions (e.g. `v20250824T044752`); training data filtered by `response_time < version_time` for reproducible snapshots
- **Database:** PostgreSQL with `participants` and `model_checkpoints` tables
- **Deployment:** Docker Compose (postgres + backend + jupyter)

Key paths:
- `backend/main.py` — FastAPI app and lifecycle
- `backend/app/` — assignment, monitor, model_update, preprocessing, config, database, schema_manager, metrics
- `models/` — BaseModel, FixedProbabilityModel, TreeBasedModel, DoubleThompsonSamplingModel
- `database/01-init-schema.sql` — PostgreSQL schema
- `backend/covariate_schema.json` — dynamic covariate validation config

### onorm (passexp/onorm)

Online normalization library for streaming data. All normalizers update incrementally with constant memory — no historical data stored.

- **Normalizers:** StandardScaler (Welford's), MinMaxScaler, Winsorizer (TDigest), QuantileTransformer (TDigest + inverse CDF), MultivariateNormalizer (online covariance + Cholesky)
- **Pipeline:** Chain normalizers sequentially via `Pipeline`
- **API pattern:** `partial_fit(x)` → `transform(x)` → `partial_fit_transform(x)` with full JSON serialization (`to_json`/`from_json`)
- **Docs:** https://passexp.github.io/onorm/

Key paths:
- `src/onorm/` — all normalizer implementations
- `tests/` — comprehensive test suite per normalizer
- `pyproject.toml` — Poetry config, Python 3.12+

Core dependencies: numpy, scipy, fastdigest

### balancer-package (ddimmery/balancer-package, PyPI: `bwd`)

Balancing Walk Design for covariate-adaptive online treatment assignment. Reference implementation of Arbour et al. (ICML 2022).

- **Classes:** `BWD` (restart on threshold), `BWDRandom` (revert to Bernoulli), `MultiBWD` (k>2 treatments via binary tree), `Online` (auto-expanding sample size wrapper)
- **API pattern:** `assign_next(x)` returns treatment assignment; `assign_all(X)` for batch
- **Serialization:** `bwd.serialization.serialize`/`deserialize` for JSON persistence
- **Docs:** https://ddimmery.github.io/balancer-package/

Key paths:
- `src/bwd/` — BWD implementations and serialization
- `tests/` — empirical imbalance reduction validation
- `pyproject.toml` — Poetry config, Python 3.12+

Core dependency: numpy (only runtime dep)

## Tooling

All repositories use the following shared toolchain:

### Task Tracking
- **beads** for task management across all repos

### Python Quality (Astral)
- **uv** — package/project management and virtual environments (replaces pip/poetry)
- **ruff** — linting and formatting (replaces black, isort, pylint, flake8)
- **ty** — type checking (replaces pyright/mypy)

When making changes, always use `uv` for dependency management, `ruff check` and `ruff format` for code quality, and `ty` for type checking. Do not introduce other linters, formatters, or type checkers.

### Ruff Configuration

Use these defaults unless a repo's `pyproject.toml` specifies otherwise:
- Line length: 100
- Quote style: double
- Target: Python 3.12

### Common Commands

```bash
# Dependencies
uv sync                     # Install/sync dependencies
uv add <package>            # Add a dependency
uv run <command>            # Run within the project venv

# Code quality
uv run ruff check .         # Lint
uv run ruff check --fix .   # Lint with auto-fix
uv run ruff format .        # Format
uv run ty check             # Type check

# Testing
uv run pytest               # Run tests

# Task tracking
beads                       # View/manage tasks
```

## Development Guidelines

- Each repo is an independent Python package with its own `pyproject.toml`
- designate-core depends on both onorm and bwd as packages
- All normalizer and balancer state must be JSON-serializable for database storage and model versioning
- Timestamps are always UTC; version boundaries use `response_time < version_time`
- Models, normalizers, and balancers should all be restorable from serialized state for reproducibility
- Never store raw historical data in normalizers or balancers — they must operate in constant memory
