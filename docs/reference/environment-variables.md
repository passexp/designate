# Environment Variables

The runner is configured entirely through environment variables. Set these in your `.env` file or container environment.

## Variables

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DESIGNATE_CONFIG` | path | **required** | Path to experiment config file (YAML or JSON) |
| `DATABASE_URL` | string | `sqlite:///designate.db` | Database connection string |
| `STORAGE_PATH` | string | `./model_storage` | Directory for serialized model artifacts |
| `MONITOR_POLL_INTERVAL` | float | `30.0` | Seconds between threshold checks |
| `MODEL_REFRESH_INTERVAL` | float | `30.0` | Seconds between model reload checks |
| `BATCH_SIZE` | int | config or `50` | Number of outcome units that trigger a batch update |
| `RETRAIN_THRESHOLD` | int | config or `500` | Number of outcome units that trigger a full retrain |
| `MAX_WORKERS` | int | `4` | Thread pool size for async orchestrator |
| `HOST` | string | `0.0.0.0` | Server bind address |
| `PORT` | int | `8000` | Server bind port |
| `LOG_LEVEL` | string | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `CORS_ALLOWED_ORIGINS` | comma-separated URLs | empty | Exact browser origins allowed to call the API |

## Details

### `DESIGNATE_CONFIG`

Path to your experiment YAML or JSON file. This is the only required variable.

In Docker, the compose file mounts `runner/config/` to `/app/config/`, so a typical value is:

```
DESIGNATE_CONFIG=/app/config/experiment.yaml
```

### `DATABASE_URL`

Connection string for participant and checkpoint storage.

**SQLite** (development):
```
DATABASE_URL=sqlite:///designate.db
```

**PostgreSQL** (production):
```
DATABASE_URL=postgresql://user:password@host:5432/designate
```

**DoltgreSQL** (production with versioning):
```
DATABASE_URL=dolt://postgres@doltgresql:5432/designate
```

The `dolt://` prefix tells the runner to use `DoltBackend` (which inherits from `PostgresBackend` and adds Git-style versioning). The URL is internally rewritten to `postgresql://` for the `psycopg` driver.

The Docker Compose setup defaults to DoltgreSQL. To use vanilla PostgreSQL instead, change the prefix to `postgresql://` and swap the database service.

### `STORAGE_PATH`

Directory where model artifacts (JSON model state) are stored. Each model version is a separate file named by its version timestamp.

In Docker, this is backed by a named volume at `/data/model_storage`.

### `MONITOR_POLL_INTERVAL`

How often the background monitor loop checks whether the model needs retraining. The monitor checks:
- Whether `BATCH_SIZE` new outcome units have arrived → triggers a batch update
- Whether `RETRAIN_THRESHOLD` new outcome units have arrived → triggers a full retrain

### `MODEL_REFRESH_INTERVAL`

How often the background refresh loop checks the storage directory for a newer model version. This allows multiple runner instances to share a storage volume — when one instance trains a new model, others pick it up within this interval.

### `BATCH_SIZE` and `RETRAIN_THRESHOLD`

These control the model update schedule. An outcome unit is a participant
response for ordinary models and an independently keyed observation for an
observation-stream model:

- After every `BATCH_SIZE` new outcome units, the monitor triggers a batch update.
- After `RETRAIN_THRESHOLD` new outcome units, the monitor triggers a full retrain from all data.

Set `RETRAIN_THRESHOLD` higher than `BATCH_SIZE`. Ordinary outcome-time models
may use incremental updates at the smaller threshold; observation-stream
models replay the latest snapshot so revisions cannot be double-counted.

**Priority:** These environment variables act as overrides. If the experiment config includes a [`monitoring`](config-schema.md#monitoring) section, those values are used by default. When the environment variables are explicitly set, they take precedence over the config file values. If neither is provided, the built-in defaults (50 / 500) apply.

### `CORS_ALLOWED_ORIGINS`

Comma-separated browser origins that may make cross-origin requests to the
runner. Set this when a browser-hosted survey such as Qualtrics calls the API:

```bash
CORS_ALLOWED_ORIGINS=https://survey.example.org,https://preview.example.org
```

Use exact origins, including the `https://` scheme and excluding paths. Leave
the variable unset to disable cross-origin access. Do not use `*` for a public
deployment.

## Example Production Configuration

These values are a reasonable starting point. Adjust polling intervals, batch sizes, and worker counts based on your experiment's traffic volume and infrastructure.

```bash
# Required
DESIGNATE_CONFIG=/app/config/experiment.yaml

# Database (DoltgreSQL — recommended for production)
DATABASE_URL=dolt://postgres:${DOLT_PASSWORD:-}@doltgresql:5432/designate

# Storage
STORAGE_PATH=/data/model_storage

# Tuning (adjust based on traffic)
MONITOR_POLL_INTERVAL=30
MODEL_REFRESH_INTERVAL=30
BATCH_SIZE=50
RETRAIN_THRESHOLD=500
MAX_WORKERS=4

# Server
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
CORS_ALLOWED_ORIGINS=https://survey.example.org
```

For high-traffic experiments, consider lowering `MONITOR_POLL_INTERVAL` and raising `BATCH_SIZE` to reduce retraining frequency.
