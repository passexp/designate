# Designate

[![CI](https://github.com/passexp/designate/actions/workflows/workspace.yml/badge.svg)](https://github.com/passexp/designate/actions/workflows/workspace.yml)
[![PyPI - designate-core](https://img.shields.io/pypi/v/designate-core?label=designate-core)](https://pypi.org/project/designate-core/)
[![PyPI - onorm](https://img.shields.io/pypi/v/onorm?label=onorm)](https://pypi.org/project/onorm/)
[![Python](https://img.shields.io/pypi/pyversions/designate-core)](https://pypi.org/project/designate-core/)
[![License](https://img.shields.io/pypi/l/designate-core)](https://pypi.org/project/designate-core/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

Designate handles treatment assignment for experiments. Covariates are normalized on the fly, groups stay balanced, and models adapt as outcomes arrive. Model retraining, versioning, and normalization happen automatically — you define the experiment and Designate runs it.

## Use Cases

**Fixed-probability trial** — Assign participants with static probabilities across any number of arms.

**Adaptive bandit** — Thompson sampling shifts allocation toward better-performing arms as outcomes arrive. Minimizes participant exposure to worse treatments.

**Covariate-balanced trial** — Balancing Walk Design maintains multivariate covariate balance across treatment arms as participants enroll.

**Pairwise comparisons** — Double Thompson sampling for head-to-head preferences, where the outcome is naturally a comparison rather than an absolute score.

## Workspace Layout

```
designate/
├── designate/    # designate-core — models, services, storage, config
├── onorm/        # onorm — online normalization for streaming covariates
└── runner/       # FastAPI deployment app (not published)
```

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

- [Quick Start](docs/quick-start/python.md) — From zero to a running experiment
- [Architecture](docs/design/architecture.md) — System design, data flow, model lifecycle
- [Experiment Configuration](docs/configure/experiments.md) — Configuration examples and reference
- [API Reference](docs/operate/api-reference.md) — REST endpoints

## License

Apache-2.0
