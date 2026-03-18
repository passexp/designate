# designate-analysis

[![PyPI](https://img.shields.io/pypi/v/designate-analysis)](https://pypi.org/project/designate-analysis/)

JupyterLab analysis environment for designate experiments.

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

For plotting support (matplotlib, seaborn):

```bash
pip install designate-analysis[plotting]
```

## Documentation

- [Getting Started](https://design-ate.dev/analysis/) — Overview, quick example, Docker setup
- [Data Extraction](https://design-ate.dev/analysis/data/) — Database and storage connections
- [Replay Engine](https://design-ate.dev/analysis/replay/) — Monte Carlo treatment probability estimation
- [Time-Travel Snapshots](https://design-ate.dev/analysis/snapshots/) — Dolt-based experiment history
