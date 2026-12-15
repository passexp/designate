<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner-light.svg" alt="Scattered points converging and condensing into the Designate wordmark" width="100%">
  </picture>
</p>

[![Status: Beta](https://img.shields.io/badge/status-beta-orange)](https://design-ate.dev/)
[![CI](https://github.com/passexp/designate/actions/workflows/workspace.yml/badge.svg)](https://github.com/passexp/designate/actions/workflows/workspace.yml)
[![PyPI - designate-core](https://img.shields.io/pypi/v/designate-core?label=designate-core)](https://pypi.org/project/designate-core/)
[![PyPI - onorm](https://img.shields.io/pypi/v/onorm?label=onorm)](https://pypi.org/project/onorm/)
[![PyPI - designate-runner](https://img.shields.io/pypi/v/designate-runner?label=designate-runner)](https://pypi.org/project/designate-runner/)
[![PyPI - designate-analysis](https://img.shields.io/pypi/v/designate-analysis?label=designate-analysis)](https://pypi.org/project/designate-analysis/)
[![Python](https://img.shields.io/pypi/pyversions/designate-core)](https://pypi.org/project/designate-core/)
[![License](https://img.shields.io/pypi/l/designate-core)](https://pypi.org/project/designate-core/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

Designate handles treatment assignment for experiments. Covariates pass through a configurable graph of streaming transforms (winsorizing, encoding, whitening, ...), groups stay balanced, and models adapt as outcomes arrive. Model retraining, versioning, and normalization happen automatically once an experiment is running.

Designate is in **beta**. The pipeline works end-to-end, but this release is aimed at early adopters: running a deployed experiment takes some DevOps experience (Docker, PostgreSQL, a server you can administer). It will get easier; it is not easy yet.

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
├── runner/       # designate-runner — FastAPI deployment app
└── analysis/     # designate-analysis — JupyterLab analysis environment
```

## Packages

| Package | Install | Description |
|---------|---------|-------------|
| [designate-core](designate/) | `pip install designate-core` | Adaptive assignment models, services, storage backends, and experiment configuration |
| [onorm](onorm/) | `pip install onorm` | Online normalization algorithms for streaming data (constant memory) |
| [designate-runner](runner/) | `pip install designate-runner` | FastAPI app that wires designate-core and onorm into a deployable web service |
| [designate-analysis](analysis/) | `pip install designate-analysis` | JupyterLab analysis environment for post-hoc experiment analysis |

> **Recommended:** Clone the repository and use `uv sync` to install all packages together. This ensures cross-package version compatibility. Use `pip install` for standalone use of individual packages.

## Development

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-packages          # Install all workspace packages
uv run pytest                   # Run all tests
uv run ruff check .             # Lint
uv run ruff format .            # Format
uv run ty check                 # Type check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full setup, testing and pull request workflow.

## Documentation

Full documentation lives at **[design-ate.dev](https://design-ate.dev)**:

- [Get Started](https://design-ate.dev/use/getting-started/) — From zero to a running experiment
- [Examples](https://design-ate.dev/use/examples/) — Runnable notebooks for every experiment type
- [Understand](https://design-ate.dev/understand/) — How Designate works: feature graphs, normalization, assignment models, versioning
- [Use](https://design-ate.dev/use/getting-started/) — Choosing a model and normalization, configuration, deployment, analysis
- [Reference](https://design-ate.dev/reference/config-schema/) — Config schema, environment variables, REST API, onorm API

## License

Apache-2.0
