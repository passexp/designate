# Environment Variables

The runner reads its runtime settings from environment variables
(`runner/src/runner/config.py`, `RuntimeConfig.from_env`). What the
experiment is, and when the model updates, is in the
[experiment config](config-schema.md) (`updates:`), not the environment.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DESIGNATE_CONFIG` | path | **required** | Experiment config file (`.yaml`, `.yml` or `.json`) |
| `DATABASE_URL` | string | `sqlite:///designate.db` | Database connection URL |
| `STORAGE_PATH` | path | `./model_storage` | Directory for model version blobs |
| `MONITOR_POLL_INTERVAL` | float (seconds) | `30.0` | Interval between update-threshold checks |
| `MODEL_REFRESH_INTERVAL` | float (seconds) | `30.0` | Interval between checks for a newer model version |
| `MAX_WORKERS` | int ≥ 4 | `4` | Size of the orchestrator's thread pool |
| `LOG_LEVEL` | string | `INFO` | Python logging level name (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `DESIGNATE_PLUGINS` | comma-separated module names | empty | Modules imported before the config is loaded, to register custom models |
| `CORS_ALLOWED_ORIGINS` | comma-separated origins | empty | Browser origins allowed to call the API cross-origin |
| `RUNNER_API_KEYS_FILE` | path | unset (auth off) | File of API keys accepted in the `X-API-Key` header, one per line |
| `SECRETS_RELOAD_INTERVAL` | float (seconds) > 0 | `900.0` | Interval between background re-reads of `RUNNER_API_KEYS_FILE` |

Startup fails with `ValueError` if `DESIGNATE_CONFIG` is unset or empty, if a
numeric variable does not parse, if `MAX_WORKERS` is below 4, if
`SECRETS_RELOAD_INTERVAL` is not positive, or if `RUNNER_API_KEYS_FILE` is set
but empty or the file is missing, holds no keys, or holds a key shorter than 16
characters. No other variables are read by the
runner. The listen address and port are arguments to `uvicorn`; the image's
command is `uvicorn runner.main:app --host 0.0.0.0 --port 8000`.

## Details

### `DESIGNATE_CONFIG`

Path to the experiment config, loaded and validated at startup; an invalid
config stops the runner. The Docker Compose file mounts `runner/config/`
read-only at `/app/config/`:

```bash
DESIGNATE_CONFIG=/app/config/experiment.yaml
```

### `DATABASE_URL`

Where participant records and model versions are stored. The scheme selects
the backend (`designate.db.connect_db`):

| URL | Backend |
|-----|---------|
| `sqlite:///relative/path.db` | SQLite, path relative to the working directory |
| `sqlite:////absolute/path.db` | SQLite, absolute path |
| `sqlite://` or `sqlite:///:memory:` | SQLite, in memory (lost on exit) |
| `postgresql://…` or `postgres://…` | PostgreSQL |
| `dolt://…` | DoltgreSQL; rewritten to `postgresql://` for psycopg, with a Dolt commit after every model version |

```bash
DATABASE_URL=postgresql://user:password@db:5432/designate
DATABASE_URL=dolt://postgres:${DOLT_PASSWORD}@doltgresql:5432/designate
```

The Docker image sets `DATABASE_URL=sqlite:////data/designate.db`. A
`dolt://` URL without a password logs a warning at startup. A database
created by an older, incompatible version of designate is rejected at startup;
start from a new database.

### `STORAGE_PATH`

Root directory for model blobs, one `<version>/model.bin` per version, written
atomically. Which versions exist is recorded in the database; the directory is
only read by version name. Runners that share a database must share this
directory. The Docker image sets it to `/data/model_storage`.

### `MONITOR_POLL_INTERVAL`

Every this many seconds the runner compares the response counts with the
experiment's [`updates`](config-schema.md#updates) thresholds and, if one is
reached, runs a full rebuild (`retrain_every`, checked first) or an
incremental update (`incremental_every`). A threshold therefore triggers up to
one interval after it is reached. Models that never learn
(`fixed_probability`) are never updated. Not used with
`updates.mode: response_barrier`, which checks after every stored response
instead.

### `MODEL_REFRESH_INTERVAL`

Every this many seconds the runner reads the latest model version from the
database and loads it if it differs from the loaded one. This picks up
versions recorded by another process sharing the database and storage (for
example a second runner, or a retrain run from a script). Versions produced by
the runner itself are loaded immediately.

### `MAX_WORKERS`

Threads available to the orchestrator. Assignments, update-threshold checks,
updates and model loads all run in this pool; the minimum of 4 keeps background
work from starving assignments, and smaller values stop startup.

### `DESIGNATE_PLUGINS`

Comma-separated module names, imported in order when the application starts and
before the experiment config is loaded. A module that calls
`designate.models.register_model` at import time makes its models usable as
`model.type` (see [Custom Models](../development/custom-models.md#under-the-runner)).
An import error stops startup.

### `CORS_ALLOWED_ORIGINS`

Comma-separated browser origins that may call the runner cross-origin, for
example a survey page that requests assignments and posts outcomes directly:

```bash
CORS_ALLOWED_ORIGINS=https://survey.example.org,https://preview.example.org
```

Give exact origins: scheme and host (and port), no path. Empty entries and
surrounding whitespace are ignored. Unset, cross-origin requests are not
allowed. `GET` and `POST` with `Content-Type` and `X-API-Key` headers are
permitted and `X-Request-ID` is exposed. Do not use `*` for a public deployment
(see the [deployment guide](../guides/deployment.md)).
The variable is read when the application module is imported.

### `RUNNER_API_KEYS_FILE`

Path to a file of API keys, one per line; blank lines and surrounding
whitespace are ignored, and each key must be at least 16 characters. When
set, every endpoint except `GET /health` needs an `X-API-Key` header equal to
one of the keys, and returns `401` with code `unauthorized` otherwise. Unset,
authentication is off and the runner logs a warning at startup; set to an
empty value, startup fails.

```bash
RUNNER_API_KEYS_FILE=/run/secrets/designate/api_keys
```

The file is read at startup and then re-read every
`SECRETS_RELOAD_INTERVAL` seconds in the background, so keys can be added
and removed without a restart. A reload that finds the file unreadable or
invalid keeps the current keys and logs an error. See
[API keys](../guides/deployment.md#api-keys).

### `SECRETS_RELOAD_INTERVAL`

Seconds between background re-reads of the secret files the runner reloads
while running; currently only `RUNNER_API_KEYS_FILE`. A change to the file
takes effect at most this long after it is written; a restart applies it at
once. Requests never read these files.

### `LOG_LEVEL`

Passed to `logging.basicConfig`. Each request is logged at `INFO` with its
method, path, status, duration and request id.

## Docker Compose

`runner/docker-compose.yml` runs the runner with a DoltgreSQL server. It reads
`runner/.env` (template: `runner/.env.example`) twice: as the runner's
`env_file`, and for substitution in the compose file itself. Two variables are
used only by Compose and never read by the runner:

| Variable | Default | Used for |
|----------|---------|----------|
| `PORT` | `8000` | Host port published for the runner's port 8000 (`"${PORT:-8000}:8000"`) |
| `DOLT_PASSWORD` | `password` (the image default) | The DoltgreSQL super-user password: passed to the `doltgresql` service and inserted into the default `DATABASE_URL` |

The compose file gives `DATABASE_URL`
(`dolt://postgres:${DOLT_PASSWORD:-password}@doltgresql:5432/designate`) and
`STORAGE_PATH` (`/data/model_storage`) as defaults; the same keys in `.env`
take precedence.

## Example

```bash
# Required
DESIGNATE_CONFIG=/app/config/experiment.yaml

# Backends
DATABASE_URL=postgresql://designate:secret@db:5432/designate
STORAGE_PATH=/data/model_storage

# Background loops
MONITOR_POLL_INTERVAL=30
MODEL_REFRESH_INTERVAL=30
MAX_WORKERS=4

LOG_LEVEL=INFO
# CORS_ALLOWED_ORIGINS=https://survey.example.org

# Authentication: one key per line (generate with `openssl rand -hex 32`)
# RUNNER_API_KEYS_FILE=/run/secrets/designate/api_keys
# SECRETS_RELOAD_INTERVAL=900
```
