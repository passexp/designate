# Runtime Configuration Reference

The runner is configured entirely through environment variables. Set these in your `.env` file or container environment.

## Variables

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DESIGNATE_CONFIG` | path | **required** | Path to experiment config file (YAML or JSON) |
| `DATABASE_URL` | string | `sqlite:///designate.db` | Database connection string |
| `STORAGE_PATH` | string | `./model_storage` | Directory for serialized model artifacts |
| `MONITOR_POLL_INTERVAL` | float | `30.0` | Seconds between threshold checks |
| `MODEL_REFRESH_INTERVAL` | float | `30.0` | Seconds between model reload checks |
| `BATCH_SIZE` | int | config or `50` | Number of responses that trigger a batch update |
| `RETRAIN_THRESHOLD` | int | config or `500` | Number of responses that trigger a full retrain |
| `MAX_WORKERS` | int | `4` | Thread pool size for async orchestrator |
| `HOST` | string | `0.0.0.0` | Server bind address |
| `PORT` | int | `8000` | Server bind port |
| `LOG_LEVEL` | string | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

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
DATABASE_URL=dolt://user:password@doltgresql:5432/designate
```

The `dolt://` prefix is stripped and replaced with `postgresql://` for the psycopg driver, while the runner instantiates `DoltBackend` instead of `PostgresBackend`. Ensure `DOLT_PASSWORD` is set in the environment for DoltgreSQL connections.

The Docker Compose setup overrides this to point at the bundled PostgreSQL service.

### `STORAGE_PATH`

Directory where model artifacts (JSON model state) are stored. Each model version is a separate file named by its version timestamp.

In Docker, this is backed by a named volume at `/data/model_storage`.

### `MONITOR_POLL_INTERVAL`

How often the background monitor loop checks whether the model needs retraining. The monitor checks:
- Whether `BATCH_SIZE` new responses have arrived → triggers a batch update
- Whether `RETRAIN_THRESHOLD` total responses have arrived → triggers a full retrain

### `MODEL_REFRESH_INTERVAL`

How often the background refresh loop checks the storage directory for a newer model version. This allows multiple runner instances to share a storage volume — when one instance trains a new model, others pick it up within this interval.

### `BATCH_SIZE` and `RETRAIN_THRESHOLD`

These control the model update schedule:
- After every `BATCH_SIZE` new responses, the monitor triggers an incremental batch update
- After `RETRAIN_THRESHOLD` total responses, the monitor triggers a full retrain from all data

Set `RETRAIN_THRESHOLD` higher than `BATCH_SIZE`. For example, with defaults (50 / 500), the model gets 10 batch updates before a full retrain.

**Priority:** These environment variables act as overrides. If the experiment config includes a `monitoring` section, those values are used by default. When the environment variables are explicitly set, they take precedence over the config file values. If neither is provided, the built-in defaults (50 / 500) apply.

## Recommended Production Values

```bash
# Required
DESIGNATE_CONFIG=/app/config/experiment.yaml
POSTGRES_PASSWORD=<strong-random-password>

# Database
DATABASE_URL=postgresql://designate:${POSTGRES_PASSWORD}@postgres:5432/designate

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
```

For high-traffic experiments, consider lowering `MONITOR_POLL_INTERVAL` (e.g., 10 seconds) and raising `BATCH_SIZE` to reduce retraining frequency.
