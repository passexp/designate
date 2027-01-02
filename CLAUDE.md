# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, feature normalization, and adaptive treatment balancing across a uv workspace of four packages.

## Architecture

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization (streaming feature preprocessing)
├── runner/                   # PyPI: designate-runner — FastAPI deployment app
├── analysis/                 # PyPI: designate-analysis — JupyterLab analysis environment
├── pyproject.toml            # Workspace config, shared ruff/ty settings
└── .github/workflows/        # CI + PyPI publishing
```

**Data flow:** Participant raw features arrive via the runner API → the feature graph (onorm) turns them into output features incrementally → designate assigns treatment while maintaining covariate balance → designate persists results and manages model lifecycle.

**Dependencies:** designate-core depends on onorm; runner depends on designate-core; analysis depends on designate-core and onorm.

## Tooling

- **uv** — package/project management and virtual environments
- **ruff** — linting and formatting
- **ty** — type checking

Do not introduce other package managers, linters, formatters, or type checkers.

```bash
uv sync --all-packages      # Install all workspace packages
uv run ruff check .         # Lint (--fix for auto-fix)
uv run ruff format .        # Format
uv run ty check             # Type check
uv run pytest               # Run all tests
uv run pytest onorm/tests/  # Run package-specific tests
```

## Development Guidelines

- Each package is independent with its own `pyproject.toml`
- All normalizer and balancer state must be JSON-serializable for storage and model versioning
- Timestamps are always UTC, set by the server, and stored as integer microseconds
- A response belongs to the first model version that trained on it (`participants.trained_version`); incremental updates consume exactly the untrained responses
- Models, normalizers, and balancers must be restorable from serialized state
- Never store raw historical data in normalizers or balancers — constant memory only
- Record user-facing changes under `## [Unreleased]` in each affected package's `CHANGELOG.md` (`designate/`, `onorm/`, `runner/`, `analysis/`); internal refactors, tests, CI, and docs-only changes need no entry
- PR descriptions follow `.github/pull_request_template.md`: leave the human **Summary** for the author to write, and put any AI-generated summary inside the collapsed `<details>` section

## CI/CD

- **Per-package CI:** Triggers on changes to each package directory (ruff check, format, ty, pytest)
- **Workspace CI:** Runs on all PRs (full lint, format, type check, all tests)
- **PyPI publishing:** Tag-triggered (`onorm-v*`, `designate-core-v*`, `designate-runner-v*`, `designate-analysis-v*`) via trusted publishers; the same workflow creates a GitHub release from the package's changelog section for that version (see "Releasing" in `CONTRIBUTING.md`)
- **Pre-commit:** ruff (check + format) and ty hooks configured in `.pre-commit-config.yaml`

## Issue tracking

Granular, ready-to-act tasks are tracked as GitHub Issues
(https://github.com/passexp/designate/issues). Each issue has a short
imperative title and a 1–3 sentence description naming files/lines and the
expected outcome; reference related issues by number. Classify every new
issue with a type, area labels, and a status label where one applies, as
defined under "Issue triage" in `CONTRIBUTING.md` (set the type with
`gh api -X PATCH repos/passexp/designate/issues/N -f type=Task`). Close the
issue when the work lands (e.g. `Closes #N` in the PR). Open a new issue
(`gh issue create`) whenever a follow-up surfaces that is specific enough to act on
without further scoping.
