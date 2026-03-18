# designate-runner

[![PyPI](https://img.shields.io/pypi/v/designate-runner)](https://pypi.org/project/designate-runner/)

FastAPI deployment app for designate experiments.

## Install

**Recommended:** Clone the workspace for cross-package version compatibility:

```bash
git clone https://github.com/passexp/designate.git
cd designate
uv sync --all-packages
```

Or install standalone:

```bash
pip install designate-runner
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/submit-covariates` | Submit participant covariates, receive treatment assignment |
| GET | `/get-treatment/{id}` | Look up assigned treatment |
| POST | `/submit-response` | Record participant outcome |
| POST | `/train` | Manually trigger model retrain |
| GET | `/health` | Health check |
| GET | `/schema` | Experiment config as JSON |
| GET | `/metrics` | Runner performance metrics |

## Documentation

- [Deployment guide](docs/deployment.md) — Infrastructure provisioning, pricing, Docker setup
- [Experiment config reference](docs/experiment-config.md) — Covariates, models, balancers
- [Runtime config reference](docs/runtime-config.md) — Environment variables and defaults
