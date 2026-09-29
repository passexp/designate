# designate-analysis

[![PyPI](https://img.shields.io/pypi/v/designate-analysis)](https://pypi.org/project/designate-analysis/)

JupyterLab analysis environment for designate experiments: load participants and
model versions from an experiment's database, restore the preprocessor stored
with a version (`load_preprocessor`), estimate marginal assignment probabilities
by replaying the assignment process, and query DoltgreSQL snapshots per model
version.

## Install

**Recommended:** Clone the workspace for cross-package version compatibility:

```bash
git clone https://github.com/passexp/designate.git
cd designate
uv sync --all-packages
```

Or install standalone:

```bash
pip install designate-analysis
```

For plotting support (matplotlib):

```bash
pip install designate-analysis[plotting]
```

## Documentation

- [Analysis overview](https://design-ate.dev/guides/analysis/) — Overview, quick example, Docker setup
- [Data extraction and replay](https://design-ate.dev/guides/analysis/data-and-replay/) — Database and storage connections, Monte Carlo replay
- [Time-travel snapshots](https://design-ate.dev/guides/analysis/time-travel/) — Dolt-based experiment history
