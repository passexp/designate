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
| `BATCH_SIZE` | int | config or `50` | Responses since the last checkpoint that trigger a batch update |
| `RETRAIN_THRESHOLD` | int | config or `500` | Responses since the last checkpoint that trigger a full retrain |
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
DATABASE_URL=dolt://postgres@doltgresql:5432/designate
```

The `dolt://` prefix tells the runner to use `DoltBackend` (which inherits from `PostgresBackend` and adds Git-style versioning). The URL is internally rewritten to `postgresql://` for the `psycopg` driver.

The Docker Compose setup defaults to DoltgreSQL. To use vanilla PostgreSQL instead, change the prefix to `postgresql://` and swap the database service.

### `STORAGE_PATH`

Directory where model artifacts (JSON model state) are stored. Each model version is a separate file named by its version timestamp.

In Docker, this is backed by a named volume at `/data/model_storage`.

### `MONITOR_POLL_INTERVAL`

How often the background monitor loop checks whether the model needs updating. On each poll the
monitor counts responses recorded since the most recent checkpoint and compares that single count to
both thresholds — `RETRAIN_THRESHOLD` first, then `BATCH_SIZE`.

### `MODEL_REFRESH_INTERVAL`

How often the background refresh loop checks the storage directory for a newer model version. This allows multiple runner instances to share a storage volume — when one instance trains a new model, others pick it up within this interval.

### `BATCH_SIZE` and `RETRAIN_THRESHOLD`

Both thresholds are compared against **the same counter**: the number of responses recorded since the
most recent checkpoint. `MonitorService.check_thresholds()` returns `FULL_RETRAIN` if that count is at
or above `RETRAIN_THRESHOLD`, otherwise `BATCH_UPDATE` if it is at or above `BATCH_SIZE`, otherwise
`NONE`.

Every completed update — batch or full — writes a new checkpoint, which resets the counter to zero.

!!! warning "The retrain threshold is unreachable under steady polling"

    Because the counter resets at each batch update, it can only reach `RETRAIN_THRESHOLD` if more
    than `RETRAIN_THRESHOLD` responses arrive between two consecutive polls. With the defaults
    (`BATCH_SIZE=50`, `RETRAIN_THRESHOLD=500`, `MONITOR_POLL_INTERVAL=30`), the monitor fires a batch
    update at 50 and resets; an automatic full retrain will not normally occur.

    This is current behaviour, not a documented design goal. If you need periodic full retrains
    today, drive `ModelUpdateService.full_retrain()` yourself on your own schedule rather than
    relying on `RETRAIN_THRESHOLD`. Setting `RETRAIN_THRESHOLD` below `BATCH_SIZE` makes *every*
    update a full retrain, since the retrain branch is checked first.

**Priority:** These environment variables act as overrides. If the experiment config includes a
[`monitoring`](config-schema.md#monitoring) section, those values are used by default. When the
environment variables are explicitly set, they take precedence over the config file values. If
neither is provided, the built-in defaults (50 / 500) apply.

## Example Production Configuration

Starting point for an experiment receiving on the order of a few responses per second. Adjust
polling intervals, batch sizes, and worker counts to your own traffic volume and infrastructure.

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
```

If updates are consuming more capacity than you want, raise `BATCH_SIZE` so each update covers more
responses. Note that `RETRAIN_THRESHOLD` will not trigger on its own at these values — see the
warning above.
