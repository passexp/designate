# Contributing

Thanks for your interest in contributing to designate. This guide covers
the development setup and workflow for the workspace.

All contributors are expected to follow the [Code of Conduct](https://design-ate.dev/development/code-of-conduct/).

## Setup

```bash
git clone https://github.com/passexp/designate.git
cd designate
uv sync --all-packages
```

This installs all workspace packages (designate-core, onorm, runner, analysis)
in editable mode inside a single virtual environment, together with the `dev`
dependency group (ruff, ty, joblib, matplotlib). Add `--all-extras` for the
optional PostgreSQL/DoltgreSQL, YAML and joblib extras, and `--group docs` to
build the documentation.

## Code Quality

The workspace uses [ruff](https://docs.astral.sh/ruff/) for linting and
formatting, and [ty](https://docs.astral.sh/ty/) for type checking. The
[pre-commit](https://pre-commit.com/) hooks in `.pre-commit-config.yaml` run
both on every commit once installed (`uvx pre-commit install`), but you can
invoke them manually:

```bash
# Lint
uv run ruff check .

# Lint with auto-fix
uv run ruff check --fix .

# Format
uv run ruff format .

# Type check
uv run ty check
```

All four commands must pass before a PR will be merged. CI type-checks the
whole workspace, tests included, with the same `uv run ty check`. Suppress a
diagnostic only where a test calls something with a wrong type on purpose, with
`# ty: ignore[<rule>]`.

## Documentation

The site at [design-ate.dev](https://design-ate.dev) is built with MkDocs from
`docs/`; this page is the repository's `CONTRIBUTING.md`, included into the
site from the repository root, so edit it there. API pages use mkdocstrings
and the example notebooks under `docs/examples/` are executed during the build:

```bash
uv sync --all-packages --all-extras --group docs
uv run mkdocs build --strict
```

## Testing

The unit tests are the baseline for every change. Two larger suites sit above
them, and any substantively important change should be run against both before
you open a pull request — that means anything that alters assignment, training
or model versioning, normalization, storage or the database schema, the REST
API, or how the packages fit together:

- the [integration tests](#integration-tests), which CI also runs on every
  pull request, and
- the [deployment tests](#deployment-tests), which CI runs only on a schedule,
  so a pull request will not catch a regression there unless you run them
  yourself.

If a change touches a hot path, also [profile it](#performance).

### Unit Tests

Run the full test suite or target a specific package:

```bash
# All tests
uv run pytest

# Package-specific
uv run pytest designate/tests/
uv run pytest onorm/tests/
uv run pytest runner/tests/
uv run pytest analysis/tests/
```

### Integration Tests

Cross-package end-to-end tests live in `integration_tests/`. They exercise the
assign → respond → update cycle through the services without Docker:

```bash
uv run pytest integration_tests/
```

### Deployment Tests

Docker-based tests live in `deployment_tests/`. They start DoltgreSQL and the
runner with `deployment_tests/docker-compose.test.yml` and exercise the REST
API against the running container.

**Requires Docker.**

```bash
uv run pytest deployment_tests/ -v
```

The fixtures in `deployment_tests/conftest.py` start and stop the containers
with `docker compose`; the tests are skipped when Docker is not available.

CI runs deployment tests on a schedule (every 3 days) and on manual dispatch,
not on pull requests. Run them locally for any substantively important change,
and always before submitting changes to `runner/`, `deployment_tests/`, or any
deployment infrastructure (Dockerfiles, Compose files, CI workflows).

## Performance

Assignment runs once per participant, in real time, so changes with performance
implications should be profiled rather than reasoned about. That covers the
per-participant path (preprocessing and normalization in `onorm`, assignment
models, persistence), training and model updates, and replay in `analysis`.

The profiling harness lives in `profiling/`. `profiling/driver.py` defines
three synthetic workloads, and `profiling/Makefile` runs each under
[tachyon](https://docs.python.org/3.15/library/profiling.sampling.html), the
sampling profiler in Python 3.15's standard library:

```bash
make -C profiling setup         # One-time: Python 3.15 environment, separate from the workspace
make -C profiling assign-loop   # Per-participant assign hot path
make -C profiling assign-train  # assign → submit_outcome → train cycles
make -C profiling replay        # analysis.replay.replay()
make -C profiling all           # All three
```

Binary profiles and flamegraphs land in `profiling/artifacts/`. Run the relevant
workload on `main` and on your branch, and include the before/after throughput
in the pull request description. If your change is not exercised by an existing
workload, add a mode to `profiling/driver.py`.

`make setup` currently builds the compiled dependencies from source, which
needs `gfortran` and `libopenblas-dev`; see the header of `profiling/Makefile`.
[`PERFORMANCE.md`](https://github.com/passexp/designate/blob/main/PERFORMANCE.md)
records an earlier baseline and the hot spots found then.

## Workspace Structure

Designate is a [uv workspace](https://docs.astral.sh/uv/concepts/workspaces/)
with four packages:

| Package | PyPI name | Description |
|---------|-----------|-------------|
| `designate/` | `designate-core` | Models, services, storage, config |
| `onorm/` | `onorm` | Online normalization (streaming covariate preprocessing) |
| `runner/` | `designate-runner` | FastAPI deployment app |
| `analysis/` | `designate-analysis` | JupyterLab analysis environment |

Each package has its own `pyproject.toml`. designate-core depends on onorm;
runner depends on designate-core; analysis depends on designate-core and onorm.

See [Architecture](https://design-ate.dev/development/architecture/) for details on data flow and
package responsibilities.

## Issues

When opening an issue, include:

- A clear description of the problem or feature request
- Steps to reproduce (for bugs)
- A minimal reproducible example where possible
- Python version and OS

## Pull Requests

1. Fork the repository and create a branch from `main`.
2. Make your changes and add tests where appropriate.
3. Ensure all checks pass:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run ty check
   uv run pytest
   ```
4. For a substantively important change, also run the
   [integration and deployment tests](#testing); for one with performance
   implications, [profile it](#performance) and report the numbers.
5. Open a pull request against `main` with a clear description of what changed
   and why.
