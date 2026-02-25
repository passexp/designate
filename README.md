# Designate

[![CI](https://github.com/passexp/designate/actions/workflows/workspace.yml/badge.svg)](https://github.com/passexp/designate/actions/workflows/workspace.yml)
[![PyPI - designate-core](https://img.shields.io/pypi/v/designate-core?label=designate-core)](https://pypi.org/project/designate-core/)
[![PyPI - onorm](https://img.shields.io/pypi/v/onorm?label=onorm)](https://pypi.org/project/onorm/)
[![Python](https://img.shields.io/pypi/pyversions/designate-core)](https://pypi.org/project/designate-core/)
[![License](https://img.shields.io/pypi/l/designate-core)](https://pypi.org/project/designate-core/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

An online experimental design platform. Designate orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing.

## Workspace Layout

```
designate/
├── designate/    # designate-core — models, services, storage, config
├── onorm/        # onorm — online normalization for streaming covariates
└── runner/       # FastAPI deployment app (not published)
```

## Data Flow

```
Participant covariates → onorm (normalize) → designate-core (assign treatment + persist)
```

1. Covariates arrive via the runner API
2. **onorm** normalizes them incrementally (constant memory)
3. **designate-core** assigns treatment using pluggable models (fixed probability, Thompson sampling, Balancing Walk Design, etc.)
4. **designate-core** persists results and manages model lifecycle

## Packages

| Package | Install | Description |
|---------|---------|-------------|
| [designate-core](designate/) | `pip install designate-core` | Adaptive assignment models, services, storage backends, and experiment configuration |
| [onorm](onorm/) | `pip install onorm` | Online normalization algorithms for streaming data (constant memory) |
| [runner](runner/) | not published | FastAPI app that wires designate-core and onorm into a deployable web service |

## Development

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-packages          # Install all workspace packages
uv run pytest                   # Run all tests
uv run ruff check .             # Lint
uv run ruff format .            # Format
uv run ty check                 # Type check
```

## Documentation

- [Getting Started](docs/getting-started.md) — from zero to a running experiment
- [Architecture](docs/architecture.md) — system design, data flow, model lifecycle
- [Experiment Configs](docs/experiment-configs.md) — configuration examples and reference
- [Runner API](runner/README.md) — endpoints and deployment

## License

Apache-2.0
