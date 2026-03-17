# Analysis Deployment

The analysis package includes a Docker Compose configuration that runs
JupyterLab alongside a running designate experiment. It connects to the
runner's DoltgreSQL database (which speaks the PostgreSQL wire protocol) and
mounts its model storage volume read-only.

## Prerequisites

A running runner deployment. See [Deployment](../operate/deployment.md) for
setup instructions.

## Quick Start

```bash
cd analysis/

# Create your environment file
cp .env.example .env
# Edit .env — set POSTGRES_PASSWORD (must match runner/.env) and JUPYTER_TOKEN

# Start JupyterLab
docker compose up -d
```

Open `http://localhost:8888` and enter the token you set in `.env`.

The `notebooks/` directory is mounted into the container, so any notebooks you
create or edit persist on the host.

## Environment Variables

Set these in `analysis/.env`:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `POSTGRES_PASSWORD` | Yes | — | Password for the runner's DoltgreSQL instance. Must match `POSTGRES_PASSWORD` in `runner/.env` |
| `JUPYTER_TOKEN` | Yes | — | Access token for JupyterLab (acts as a password) |
| `JUPYTER_PORT` | No | `8888` | Port to expose JupyterLab on the host |

## How It Works

The analysis container connects to the runner's infrastructure without
duplicating any services:

- **Database access** — joins the runner's Docker network (`runner_default`) and
  connects to DoltgreSQL at `postgres:5432` using the shared password. DoltgreSQL
  speaks the PostgreSQL wire protocol, so standard PostgreSQL clients work
  transparently. Use a `dolt://` URL scheme if you need snapshot/time-travel
  features.
- **Model storage** — mounts the runner's `runner_model_storage` volume at
  `/data/model_storage` in read-only mode. This gives access to all serialized
  model and normalizer snapshots.
- **Notebooks** — mounts `./notebooks/` from the host for live editing.
  Changes are saved directly to your local filesystem.

The `DATABASE_URL` and `STORAGE_PATH` environment variables are set
automatically by the Compose file — notebooks can use them directly:

```python
import os
from analysis.data import connect_db, connect_storage

db = connect_db(os.environ["DATABASE_URL"])
storage = connect_storage(os.environ["STORAGE_PATH"])
```

## Stopping

```bash
cd analysis/
docker compose down
```

The runner and its database keep running. Analysis can be restarted at any
time with `docker compose up -d`.
