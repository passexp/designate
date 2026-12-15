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
and the example notebooks under `docs/use/examples/` are executed during the build:

```bash
uv sync --all-packages --all-extras --group docs
uv run mkdocs build --strict
```

Link between pages by source path — `../guides/deployment.md`,
`power-user.ipynb` — in notebooks as well as Markdown pages, never by site URL
(`../../guides/deployment/`). Source paths also work when the file is read on
GitHub. MkDocs rewrites and checks them in Markdown pages, and
`docs_hooks/notebook_links.py` does the same for notebooks, so a dead link or
anchor fails the strict build.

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

If a change touches a hot path, also [benchmark it](#performance).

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

### Lowest Supported Versions

Each package's `pyproject.toml` declares lower bounds (`numpy>=1.26`,
`fastapi>=0.117`, ...), and these are kept as low as they can go. CI and
`uv.lock` only test the newest versions, and Dependabot only updates `uv.lock`
(it never raises a bound), so check the bounds yourself whenever a change adds
a dependency, changes a version requirement, or uses an API that is newer than
a dependency's lower bound:

```bash
uv run --isolated --resolution lowest-direct --all-packages --all-extras pytest onorm/tests designate/tests runner/tests analysis/tests integration_tests
```

This installs every direct dependency at its lower bound into a temporary
environment, on the default Python (3.12), and leaves `uv.lock` untouched. If
it fails, raise the bound of the dependency at fault to the oldest version
that passes, and record the change in the package's `CHANGELOG.md`.

The `dependency-versions` workflow runs the same check weekly and on manual
dispatch, not on pull requests, together with a run at the newest releases
(`--resolution highest --upgrade`), which catches a breaking upstream release
before the next monthly lockfile update. It opens an issue when either fails.

## Performance

Assignment runs once per participant, in real time, so changes with performance
implications should be profiled rather than reasoned about. That covers the
per-participant path (preprocessing and normalization in `onorm`, assignment
models, persistence), training and model updates, and replay in `analysis`.

The harness lives in `profiling/`. `profiling/driver.py` defines three synthetic
workloads: the per-participant assign hot path (`assign-loop`), assign →
submit_outcome → train cycles (`assign-train-cycle`), and
`analysis.replay.replay()` (`replay`). It keeps its own Python 3.15 environment
in `profiling/.venv`, synced from the workspace lockfile on first use, so
nothing below disturbs your development environment.

### Benchmarks

`make bench` times every workload on your working tree and on a base revision,
and prints a Markdown table of the difference:

```bash
make -C profiling bench                  # Against the merge-base with main
make -C profiling bench BASE=<ref> ROUNDS=9
```

**Paste the table into the pull request description.** It takes a few minutes;
close other work while it runs. A change marked `~` is within run-to-run noise.
Both revisions run the same driver with the same installed dependencies, so the
table isolates the effect of your source changes; see the docstring of
`profiling/bench.py` for the details. If your change is not exercised by an
existing workload, add a mode to `profiling/driver.py`.

### Profiling

To see where the time goes, run a workload under
[tachyon](https://docs.python.org/3.15/library/profiling.sampling.html), the
sampling profiler in Python 3.15's standard library:

```bash
make -C profiling assign-loop   # Or: assign-train, replay, all
```

Binary profiles and flamegraphs land in `profiling/artifacts/`. On macOS the
profiler must run as root to sample a process, so add `SUDO=sudo`.

[`PERFORMANCE.md`](https://github.com/passexp/designate/blob/main/PERFORMANCE.md)
is the checked-in baseline: the timings and hottest functions of each workload
at a recent commit. Compare your profile against it to see what moved. It is
generated, so do not edit it; when a change moves the numbers materially,
regenerate it and commit the result:

```bash
make -C profiling report        # Profiles and times every workload
```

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

Open issues with the bug report or feature request form; they ask for the
affected package, a minimal reproducible example, and your environment.

**Do not report security vulnerabilities in a public issue.** Follow the
[security policy](https://github.com/passexp/designate/blob/main/SECURITY.md)
instead.

### Issue triage

Every issue is classified along separate axes. A new issue arrives with a type
set by its form and the `status: needs triage` label; a maintainer confirms the
type, adds areas, and removes `status: needs triage`.

**Type** (exactly one, set as the GitHub issue type, not a label):

| Type | Use for |
|------|---------|
| Bug | Behavior that contradicts the documentation or a stated guarantee, including incorrect statistical results and broken docs |
| Feature | A new user-facing capability or API |
| Task | Refactors, performance work, CI, documentation, and release chores |

**Area** (one or more labels):

| Label | Covers |
|-------|--------|
| `area: core` | designate-core (`designate/`) |
| `area: onorm` | onorm (`onorm/`) |
| `area: runner` | designate-runner (`runner/`) |
| `area: analysis` | designate-analysis (`analysis/`) |
| `area: docs` | The documentation site, package READMEs, and example notebooks |
| `area: ci` | GitHub Actions workflows and release tooling |
| `area: deps` | Dependency bounds and Dependabot configuration |

**Status** (at most one label; an open issue without one is accepted and ready
to work on):

| Label | Meaning |
|-------|---------|
| `status: needs triage` | New; type and area not yet confirmed |
| `status: needs info` | Waiting on the reporter for a reproduction, versions, or configuration |
| `status: needs decision` | A maintainer must choose a design before work starts |
| `status: blocked` | Waiting on other work; a comment names the blocking issue |

**Contributor labels:**

- `good first issue`: small in scope, names the files to change, needs no
  design decision, and a maintainer is ready to review it.
- `help wanted`: accepted and ready, but no maintainer plans to work on it soon.

Close duplicates and declined requests with GitHub's "duplicate" and "not
planned" close reasons rather than labels. Close fixed issues from the pull
request that fixes them (`Closes #N`). Plan releases with milestones; the
project does not use priority labels.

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
   implications, [benchmark it](#performance) and report the table.
5. Record user-facing changes in the [changelog](#changelogs) of each package
   you touched.
6. Open a pull request against `main` and fill in the template.

### Pull request descriptions

The **Summary** at the top of the template is a few sentences, written by a
human in their own words, saying what the change does and why. It is required
for external contributors. If an AI tool helped, put any summary or explanation
it generated inside the collapsed **AI-generated details** section below it,
not in the Summary. Reviewers read your summary first and expand the details
only when they need them.

Every pull request needs approval from a maintainer listed in
[`.github/CODEOWNERS`](https://github.com/passexp/designate/blob/main/.github/CODEOWNERS).

## Changelogs

Each package keeps its own `CHANGELOG.md` (`designate/`, `onorm/`, `runner/`,
`analysis/`) in [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
format. When a pull request changes something a user of a package can notice
(new features, changed or removed behavior, bug fixes, security fixes, or a
change to supported Python or dependency versions), add a line to the
`## [Unreleased]` section of that package's changelog, under `Added`,
`Changed`, `Deprecated`, `Removed`, `Fixed`, or `Security`. Internal
refactors, tests, CI, and docs-only changes do not need an entry.

## Releasing

Each package is versioned and released on its own. To release one:

1. Bump `version` in the package's `pyproject.toml`.
2. In its `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`,
   add a new empty `## [Unreleased]` above it, and update the link references
   at the bottom.
3. Merge that change, then tag the merge commit `<pypi-name>-vX.Y.Z` (e.g.
   `onorm-v0.5.0`, `designate-core-v0.2.0`) and push the tag.

The `Publish` workflow builds the package, publishes it to PyPI, and creates a
GitHub release whose notes are that version's changelog section. It fails
before publishing if the changelog has no section for the tagged version.
