# Contributing

Thanks for your interest in contributing to designate. This guide covers
the development setup and workflow for the workspace.

All contributors are expected to follow the [Code of Conduct](code-of-conduct.md).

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
formatting, and [ty](https://docs.astral.sh/ty/) for type checking. Pre-commit
hooks run both automatically, but you can invoke them manually:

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

The site is built with MkDocs; API pages use mkdocstrings and the example
notebooks under `docs/examples/` are executed during the build:

```bash
uv sync --all-packages --all-extras --group docs
uv run mkdocs build --strict
```

## Testing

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

CI runs deployment tests on a schedule (every 3 days) and on manual dispatch. Run them locally before
submitting changes to `runner/`, `deployment_tests/`, or any deployment
infrastructure (Dockerfiles, Compose files, CI workflows).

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

See [Architecture](architecture.md) for details on data flow and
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
4. Open a pull request against `main` with a clear description of what changed
   and why.
