# Getting Started

This guide walks you from zero to a running experiment in under 5 minutes.

## Install

```bash
pip install designate-core
```

This installs `designate-core` along with its dependencies `onorm` and `bwd`.

For YAML config support, add the optional extra:

```bash
pip install 'designate-core[yaml]'
```

## Create an Experiment Config

Create a file called `experiment.yaml`:

```yaml
experiment:
  name: "my-first-experiment"
  description: "A simple A/B test"

covariates:
  age:
    type: numeric
    required: true
    validation:
      min: 18
      max: 100
    normalization:
      method: standard
  country:
    type: categorical
    validation:
      allowed_values: ["us", "uk", "de", "fr"]

treatments:
  labels: ["control", "treatment"]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: fixed_probability
```

This configures:

- **Two covariates**: `age` (numeric, z-score normalized) and `country` (categorical)
- **Two treatment arms**: `control` and `treatment` with equal probability
- **Continuous outcome** on a 0–100 scale

??? note "Available model types"
    | Model Type | Description |
    |-----------|-------------|
    | `fixed_probability` | Static equal-probability assignment |
    | `thompson_sampling` | Bayesian bandit with Beta-Bernoulli posteriors |
    | `double_thompson_sampling` | Dueling bandits variant |
    | `bwd` | Covariate-adaptive Balancing Walk Design |

## Run the API Server

Clone the repository and start the runner:

```bash
git clone https://github.com/passexp/designate.git
cd designate
uv sync
```

Set the config path and start the server:

```bash
export DESIGNATE_CONFIG=experiment.yaml
uv run uvicorn runner.src.runner.main:app --host 0.0.0.0 --port 8000
```

The server starts with a local SQLite database (`designate.db`) and filesystem model storage (`./model_storage/`). Both are created automatically.

## Submit a Participant

Assign a treatment by posting covariates:

```bash
curl -X POST http://localhost:8000/submit-covariates \
  -H "Content-Type: application/json" \
  -d '{
    "participant_id": "user-001",
    "covariates": {"age": 32, "country": "us"}
  }'
```

Response:

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v00000000T000000"
}
```

## Check the Assignment

Look up a participant's treatment at any time:

```bash
curl http://localhost:8000/get-treatment/user-001
```

## Record a Response

After the participant completes the experiment, submit their outcome:

```bash
curl -X POST http://localhost:8000/submit-response \
  -H "Content-Type: application/json" \
  -d '{
    "participant_id": "user-001",
    "response": 73.5
  }'
```

Returns `204 No Content` on success.

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| POST | `/submit-covariates` | Submit covariates, receive treatment assignment |
| GET | `/get-treatment/{id}` | Look up assigned treatment |
| POST | `/submit-response` | Record participant outcome |
| POST | `/train` | Manually trigger model retrain |
| GET | `/health` | Health check |
| GET | `/schema` | Experiment config as JSON |
| GET | `/metrics` | Runner performance metrics |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DESIGNATE_CONFIG` | *(required)* | Path to experiment config file |
| `DATABASE_URL` | `sqlite:///designate.db` | Database connection string |
| `STORAGE_PATH` | `./model_storage` | Model artifact storage directory |
| `MONITOR_POLL_INTERVAL` | `30` | Seconds between monitor checks |
| `MODEL_REFRESH_INTERVAL` | `30` | Seconds between model reload checks |
| `BATCH_SIZE` | `50` | Responses to trigger batch update |
| `RETRAIN_THRESHOLD` | `500` | Responses to trigger full retrain |
| `MAX_WORKERS` | `4` | Thread pool workers |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Bind port |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Next Steps

- [Architecture](architecture.md) — Understand the data flow and model lifecycle
- [Example Configs](https://github.com/passexp/designate) — More experiment configurations
- Deployment guides for [AWS](https://github.com/passexp/designate), [DigitalOcean](https://github.com/passexp/designate), and [VPS](https://github.com/passexp/designate)
