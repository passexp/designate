# Deployment Guide

This guide covers the full process of deploying the designate runner — from
provisioning infrastructure through to a running production service.

!!! danger "The runner's own security boundary is minimal — supply the rest"

    By default the runner is an **unauthenticated internal service**. Before exposing it to anything,
    be explicit about what it does and does not do:

    - **Authentication is optional and off by default.** Unless `RUNNER_API_KEYS_FILE` is set, there
      is no credential check on any endpoint, and every route is open to anyone who can reach the port.
      With it set, every endpoint except `GET /health` needs a valid `X-API-Key` header (see
      [API keys](#api-keys)).
    - **No authorization.** There are no roles or scopes. Any caller with a valid key (or any caller
      at all, with auth off) who can assign a treatment can also read participant data, trigger a
      retrain via `POST /train`, and read the full experiment config from `GET /schema`.
    - **No rate limiting.** Nothing bounds request volume from a single client. `POST /train` is
      expensive and can be called in a loop.
    - **No TLS.** An API key travels in a request header, so terminate TLS in front of the runner
      (see [Reverse Proxy and TLS](#reverse-proxy-and-tls)).

    Without API keys, treat reaching the runner's port as equivalent to full control of the
    experiment. Either way, deploy it on a private network or behind a reverse proxy or gateway that
    adds TLS, rate limiting and any authorization you need. Do not bind it to a public interface
    without API keys and TLS.

    Provide the same protection for the database port: DoltgreSQL in the shipped Compose file has no
    password set.

!!! warning "Beta operational limitations"

    Beyond the security boundary, the following are not covered and are your responsibility:

    | Area | Status |
    |------|--------|
    | Multiple runner replicas | Not safe — see [Scaling](#scaling-and-replicas) |
    | Backup and restore | Manual `pg_dump` only; no tested restore procedure |
    | Rollback | No supported procedure for reverting a model version |
    | Schema migrations | None; a database created by an older release is rejected at startup |
    | Model-artifact/database backups | Must be taken together — see [Persistent Storage](#persistent-storage) |

!!! note "DevOps experience expected"
    This guide assumes you can provision a server, point DNS, and read Docker
    logs. That is the expected experience for the beta; easier deployment
    paths will come later.

## Prerequisites

- A Linux server or cloud account (see [Infrastructure Planning](#infrastructure-planning))
- Docker and Docker Compose installed on the server
- An experiment configuration file (YAML or JSON)
- A domain name (recommended for HTTPS)

## Quick Start (Local)

To test locally before deploying to a server:

```bash
cd runner/

# Create your environment file
cp .env.example .env
# Edit .env — set DESIGNATE_CONFIG and DOLT_PASSWORD

# Place your experiment config
mkdir -p config
cp /path/to/experiment.yaml config/

# Start services
docker compose up -d
```

The runner starts on port 8000 by default. Verify with:

```bash
curl http://localhost:8000/health
```

## Architecture

Docker Compose runs two services:

- **doltgresql** — [DoltgreSQL](https://github.com/dolthub/doltgresql) for participant and model-version records with Git-style versioning
- **runner** — FastAPI application serving the designate API

The runner waits for DoltgreSQL to pass health checks before starting. On startup it creates its tables (`participants` and `model_versions`) if they do not exist and records an initial model version if there is none. DoltgreSQL speaks the Postgres wire protocol, so all standard PostgreSQL tools (psql, pg_dump, etc.) work with it.

!!! note "Why DoltgreSQL?"
    DoltgreSQL provides automatic audit trails for your experiment. Every model version creates a Dolt commit that snapshots the entire database state. You can query historical states with `AS OF` syntax, diff between model versions, and reconstruct the exact experiment state at any point in time. See the [Database Schemas](../development/internals.md#doltgresql-backend) docs for details.

## Configuration

### Environment Variables

Set these in your `.env` file. See [Environment Variables](../reference/environment-variables.md) for the full reference.

Required:
- `DESIGNATE_CONFIG` — path to experiment config (inside container: `/app/config/experiment.yaml`)

Optional: `DATABASE_URL`, `STORAGE_PATH`, `MONITOR_POLL_INTERVAL`, `MODEL_REFRESH_INTERVAL`,
`MAX_WORKERS`, `LOG_LEVEL` and `DESIGNATE_PLUGINS`. Update thresholds are set in the experiment config's
[`updates`](configuration.md#updates) block, not in the environment. `PORT` in `.env` is read by
Docker Compose only, as the host port published for the runner.

`DATABASE_URL` accepts `dolt://...`, `postgresql://...` and SQLite URLs. For SQLite, three slashes
give a path relative to the working directory (`sqlite:///designate.db`, the default outside
Docker) and four give an absolute path (`sqlite:////data/designate.db`, the default in the runner
image).

!!! warning "Set your own database password"
    `DOLT_PASSWORD` in `.env` is the DoltgreSQL super-user's password: the compose file passes it
    to the `doltgresql` service (`DOLTGRES_PASSWORD`) and puts it in the runner's `DATABASE_URL`.
    Unset, both use the image's default, `password`, which anyone who can reach port 5432 can
    guess. Set it before exposing the database to any network, and give the analysis stack
    (`analysis/.env`) the same value.

`DATABASE_URL` and `STORAGE_PATH` in the compose files are defaults: values set in `.env` take
precedence, which is how [Using a Managed PostgreSQL](#using-a-managed-postgresql) below points the
runner elsewhere. Verify what the container actually got:

```bash
docker compose exec runner printenv DATABASE_URL
```

### Experiment Config

Place your experiment YAML/JSON in `runner/config/`. This directory is mounted read-only into the container at `/app/config/`. See the [Config Schema Reference](../reference/config-schema.md) for the full schema.

## Infrastructure Planning

> **Already have a server?** Skip to [Production Deployment](#production-deployment).

### What You Need

To run designate in production you need four things:

1. **Linux server** (VPS or VM) — runs the Docker containers
2. **PostgreSQL 17 database** — either on the same server (bundled via Docker Compose) or a managed instance
3. **Domain name** — needed for HTTPS and for participants to reach your API
4. **TLS certificate** — free via Let's Encrypt, automated by Caddy or certbot

### Sizing Guidelines

Designate is lightweight by design. Feature-graph steps use constant-memory algorithms
(Welford's, TDigest), participant rows hold small JSON documents, model updates
are infrequent, and traffic is bursty but low-throughput.

| Resource | Small (up to 2k participants) | Medium (2k–20k participants) |
|----------|-------------------------------|------------------------------|
| CPU      | 1 vCPU                        | 2 vCPU                       |
| RAM      | 1–2 GB                        | 4 GB                         |
| Disk     | 20 GB SSD                     | 40 GB SSD                    |
| Database | Local PostgreSQL (Docker)      | Managed PostgreSQL            |

A **small tier** server is sufficient for most experiments. Use the **medium
tier** when you expect over 2,000 participants or need managed database backups
and high availability.

### Approximate Costs

> Prices are approximate and were last verified in February 2026. Check each
> provider's pricing page for current rates.

| Component     | Small tier              | Medium tier               |
|---------------|-------------------------|---------------------------|
| Compute (VPS) | ~$4–7/mo                | ~$7–15/mo                 |
| Database      | included (local PG)     | ~$15–30/mo (managed)      |
| Domain        | ~$10–15/yr              | ~$10–15/yr                |
| TLS           | free (Let's Encrypt)    | free (Let's Encrypt)      |
| **Total**     | **~$5–8/mo**            | **~$25–45/mo**            |

**Small tier** runs PostgreSQL locally via the bundled Docker Compose config.
This is fine for most experiments — backup commands are covered in the
[Persistent Storage](#persistent-storage) section. **Medium tier** uses a managed
database for automatic backups and failover.

## Provisioning Infrastructure

### Option A: VPS with Local PostgreSQL

This is the simplest and cheapest path. It works with any VPS provider.

1. **Create a VPS.** Pick a 1–2 vCPU, 2 GB RAM instance running Ubuntu 24.04.
   Representative pricing:

   | Provider     | Plan                  | Price     |
   |--------------|-----------------------|-----------|
   | Hetzner      | CX22 (2 vCPU, 4 GB)  | ~€4/mo    |
   | DigitalOcean | Basic Droplet (1/2 GB)| ~$6/mo    |
   | Vultr        | Cloud Compute (1/2 GB)| ~$6/mo    |

2. **Configure the firewall.** Allow inbound SSH (22), HTTP (80), and HTTPS (443).
   Most providers have a web-based firewall UI, or use `ufw` on the server:
   ```bash
   sudo ufw allow OpenSSH
   sudo ufw allow 80/tcp
   sudo ufw allow 443/tcp
   sudo ufw enable
   ```

3. **Install Docker.** SSH into your server and follow Docker's official install
   guide for Ubuntu: https://docs.docker.com/engine/install/ubuntu/

4. PostgreSQL runs locally inside Docker Compose — no separate database setup
   needed. Proceed to [Production Deployment](#production-deployment).

### Option B: AWS

**Lightsail (simplest AWS option):**

1. Open the [Lightsail console](https://lightsail.aws.amazon.com/) and create an
   instance:
   - OS: Ubuntu 24.04
   - Plan: 2 GB RAM (~$10/mo)
   - Networking: allow SSH, HTTP, HTTPS in the instance firewall

2. SSH in and install Docker (same as Option A, step 3).

3. For a **small experiment**, run PostgreSQL locally via Docker Compose (no
   further setup). For a **medium experiment**, continue to the managed database
   step below.

**RDS for managed PostgreSQL (medium tier):**

4. Open the [RDS console](https://console.aws.amazon.com/rds/) and create a
   PostgreSQL 17 instance:
   - Instance class: `db.t4g.micro` (free-tier eligible) or `db.t4g.small`
   - Storage: 20 GB gp3
   - Single-AZ for cost savings, Multi-AZ for availability
   - Estimated cost: ~$15–30/mo

5. In the RDS security group, allow inbound PostgreSQL (port 5432) from your
   Lightsail instance's IP only.

6. Note the RDS endpoint — you'll use it as `DATABASE_URL` during deployment:
   ```
   DATABASE_URL=postgresql://designate:<password>@<rds-endpoint>:5432/designate
   ```

7. No schema step is needed: the runner creates its tables on first start.

**AWS pricing summary:** ~$10/mo (Lightsail only) to ~$25–40/mo (Lightsail + RDS).

### Option C: Google Cloud

**Compute Engine:**

1. Open the [VM instances page](https://console.cloud.google.com/compute/instances)
   and create a VM:
   - Machine type: `e2-small` (2 vCPU, 2 GB) — ~$7/mo with sustained-use discount
   - Boot disk: Ubuntu 24.04, 20 GB SSD
   - Firewall: allow HTTP and HTTPS traffic

2. SSH in and install Docker (same as Option A, step 3).

3. For a **small experiment**, run PostgreSQL locally via Docker Compose. For a
   **medium experiment**, continue to Cloud SQL below.

**Cloud SQL for managed PostgreSQL (medium tier):**

4. Open [Cloud SQL](https://console.cloud.google.com/sql) and create a
   PostgreSQL 17 instance:
   - Machine type: `db-f1-micro` (shared core) or `db-custom-1-3840`
   - Storage: 10 GB SSD
   - Estimated cost: ~$10–25/mo

5. Under **Connections**, authorize your Compute Engine VM's internal IP.

6. Note the connection string from the Cloud SQL overview page and use it as
   `DATABASE_URL` during deployment.

7. No schema step is needed: the runner creates its tables on first start.

**GCP pricing summary:** ~$7/mo (Compute Engine only) to ~$20–30/mo (Compute Engine + Cloud SQL).

### Domain and DNS

1. **Register a domain** if you don't already have one. Common registrars:
   Namecheap, Cloudflare, Porkbun. A `.com` domain typically costs ~$10–15/yr.

2. **Create an A record** pointing your chosen subdomain to your server's public
   IP address. In your registrar or DNS provider's dashboard:
   ```
   experiment.yourdomain.com    A    203.0.113.42
   ```

3. **Verify** the record propagated:
   ```bash
   dig experiment.yourdomain.com
   ```

### TLS Certificates

**Caddy (recommended)** handles TLS automatically — no manual certificate setup:

1. Install Caddy on the server: https://caddyserver.com/docs/install
2. Create `/etc/caddy/Caddyfile`:
   ```
   experiment.yourdomain.com {
       reverse_proxy localhost:8000
   }
   ```
3. Start Caddy:
   ```bash
   sudo systemctl enable --now caddy
   ```

Caddy obtains and renews Let's Encrypt certificates automatically.

**Alternative: certbot with nginx:**

```bash
sudo apt install nginx certbot python3-certbot-nginx
sudo certbot --nginx -d experiment.yourdomain.com
```

certbot configures nginx and sets up automatic renewal via a systemd timer.

## Production Deployment

These steps assume you have a server provisioned via one of the options above,
with Docker installed.

### Deploy to Your Server

1. Clone the repository on your server:
   ```bash
   git clone https://github.com/passexp/designate.git
   cd designate/runner
   ```

2. Create and configure `.env`:
   ```bash
   cp .env.example .env
   echo "DESIGNATE_CONFIG=/app/config/experiment.yaml" >> .env
   ```

3. Place your experiment config in `config/`.

4. Build and start:
   ```bash
   docker compose up -d --build
   ```

5. Verify the deployment:
   ```bash
   curl http://localhost:8000/health
   # {"status": "healthy", "model_version": "v...", "database": true, "ready": true}
   ```

### Using a Managed PostgreSQL

To use an external PostgreSQL instance without Dolt versioning (e.g., AWS RDS, Cloud SQL, Supabase):

1. Remove the `doltgresql` service from `docker-compose.yml`, along with the runner's `depends_on`
   block that waits for it.
2. Set `DATABASE_URL` in `.env`; it takes precedence over the compose file's default:
   ```bash
   DATABASE_URL=postgresql://user:password@your-host:5432/designate
   ```
This uses `PostgresBackend` without Dolt versioning. The runner creates its tables on first start;
you lose audit trails and time-travel queries.

### API keys

The runner reads API keys from a file, one key per line, named by `RUNNER_API_KEYS_FILE`. With it
set, every endpoint except `GET /health` (which load balancers and the Compose healthcheck call
without credentials) requires an `X-API-Key` header equal to one of the keys. `/docs`, `/redoc` and
`/openapi.json` stay open; they describe the API but hold no experiment data.

1. Generate a key of at least 16 characters and write it to `runner/secrets/api_keys`. Everything
   in `runner/secrets/` except its `.gitignore` is ignored by git.

   ```bash
   openssl rand -hex 32 > runner/secrets/api_keys
   ```

2. Point the runner at it in `runner/.env`. The shipped Compose file mounts `runner/secrets/`
   read-only at `/run/secrets/designate`:

   ```bash
   RUNNER_API_KEYS_FILE=/run/secrets/designate/api_keys
   ```

3. Recreate the runner (`docker compose up -d runner`) and send the key on every request:

   ```bash
   curl -H "X-API-Key: $(cat runner/secrets/api_keys)" https://experiment.example.com/schema
   ```

A missing or wrong key returns `401` with code `unauthorized` and a `WWW-Authenticate: ApiKey`
header. Every key unlocks every endpoint; the keys are interchangeable. Startup fails if the file
is missing, holds no keys, or holds a key shorter than 16 characters.

#### Rotating a key

The runner re-reads the file in the background every `SECRETS_RELOAD_INTERVAL` seconds (default
900, i.e. 15 minutes) and logs `API keys reloaded` with the fingerprints of the keys added and removed. Requests never
read the file. Rotation needs no restart:

1. Add the new key as a second line. Write the new file next to the old one and move it into
   place, so a reload never reads a half-written key:

   ```bash
   cd runner/secrets
   { cat api_keys; openssl rand -hex 32; } > api_keys.new && mv api_keys.new api_keys
   ```

2. Wait for the `API keys reloaded` log line (at most one interval, 15 minutes by default; on
   every replica, if several share the file).
3. Move every client to the new key. Each request's log line names the key it used by fingerprint
   (`api_key=1a2b3c4d`, the first 8 hex digits of the key's SHA-256), so you can see when nothing
   uses the old key any more.
4. Remove the old key the same way (for example
   `grep -vx '<old key>' api_keys > api_keys.new && mv api_keys.new api_keys`) and wait for the
   reload again.

To revoke a leaked key immediately rather than at the next reload, delete its line and restart
the runner (`docker compose restart runner`), which reads the file at startup.

If the file becomes unreadable or invalid (empty, a short key, or briefly missing while an editor
saves it), the runner keeps the keys it has and logs an error: a bad edit neither turns
authentication off nor locks clients out.

Mount the directory that holds the file, not the file itself. A single-file bind mount keeps
showing the old file after it is replaced (by `mv`, or by an editor's save), so the runner would
never see the change.
Kubernetes secret volumes and directory mounts update in place.

Browser clients calling the runner cross-origin (`CORS_ALLOWED_ORIGINS`) may send `X-API-Key`, but a
key shipped to a browser is visible to every participant; prefer calling the runner from your
own backend.

### Reverse Proxy and TLS

Place a reverse proxy in front of the runner for TLS termination. The simplest
option is Caddy (see [TLS Certificates](#tls-certificates) above). For nginx:

```nginx
upstream designate {
    server 127.0.0.1:8000;
}

server {
    listen 443 ssl;
    server_name experiment.example.com;

    ssl_certificate     /etc/ssl/certs/experiment.pem;
    ssl_certificate_key /etc/ssl/private/experiment.key;

    location / {
        proxy_pass http://designate;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

## Persistent Storage

Docker Compose defines two named volumes:

| Volume | Purpose | Mount point |
|--------|---------|-------------|
| `doltdata` | DoltgreSQL data | `/var/lib/doltgresql` |
| `model_storage` | Serialized model blobs, one per version | `/data/model_storage` |

Both persist across container restarts. Back them up with:

```bash
# Database backup (DoltgreSQL supports standard pg_dump)
docker compose exec doltgresql pg_dump -U postgres designate > backup.sql
# Model artifacts backup
docker compose cp runner:/data/model_storage ./model_storage_backup
```

!!! warning "Take both backups together"
    The database says which model versions exist (`model_versions`), and storage holds one blob per
    version. A new version writes its blob first and then its database row, so a running system
    never lists a version without a blob. Backups taken separately while the runner is serving
    traffic do not have that guarantee: a database backup newer than the storage backup lists
    versions whose blobs are missing, and the runner fails to load them.

    Designate ships no restore procedure and no rollback command. Before relying on these backups:

    1. Stop the runner (`docker compose stop runner`) before taking both snapshots, so the pair is
       consistent. Stopping also saves the feature graph's current statistics with the loaded
       version.
    2. Test the restore path end to end on a scratch environment. An untested backup is not a backup.
    3. The runner always loads the latest version recorded in the database. Deleting blobs from
       `STORAGE_PATH` does not revert to an earlier model; it makes the runner fail to load.

    There is no schema migration tooling. A database created by an older release of Designate is
    rejected at startup with an error asking you to start from a new database.

## Monitoring

### Health Endpoint

```bash
curl http://localhost:8000/health
# {"status": "healthy", "model_version": "v20260217T120000123456", "database": true, "ready": true}
```

The runner is healthy when the database answers a query and a model version is loaded. Otherwise
`/health` returns HTTP 503 with the same fields under `detail` (and `"code": "service_unavailable"`), `status` set to `degraded`, and
`database` or `ready` false. A 503 from `/health` means assignment requests will fail, so the
endpoint can serve directly as a load-balancer or orchestrator readiness probe.

### Model Updates

The runner's monitor loop checks the experiment's `updates` thresholds every
`MONITOR_POLL_INTERVAL` seconds (default 30) and runs an incremental update or a full retrain when
one is due. See [Updates](configuration.md#updates). A failed update is logged
(`Error in monitor loop`) and retried at the next poll; the runner keeps assigning with the current
version.

## Scaling and Replicas

!!! danger "Run one runner replica per experiment"
    The runner keeps state in-process that is not shared across replicas — most importantly the
    feature graph statistics that `AssignmentService` updates on every assignment. Two replicas normalize the
    same raw-feature stream against divergent running statistics, so identical participants can receive
    different assignment probabilities depending on which replica served them, and the logged
    propensities become inconsistent with each other.

    `MODEL_REFRESH_INTERVAL` lets replicas pick up new model versions from the shared database, but
    that only synchronizes models — not feature graph statistics, and not the monitor loop, which
    runs independently on every replica and can trigger concurrent conflicting updates.

    Scale vertically (`MAX_WORKERS`, larger instance) rather than horizontally until this is
    addressed.

!!! warning "One experiment per runner and storage namespace"
    A runner is bound to a single `DESIGNATE_CONFIG`, and model versions are keyed by timestamp with
    no experiment identifier. Pointing two runners with different experiment configs at the same
    `STORAGE_PATH` or database causes them to load each other's model versions. Give every
    experiment its own database and storage volume.

### Metrics Endpoint

```bash
curl http://localhost:8000/metrics
```

Returns counters since the runner started (`assignments_total`, `responses_total`,
`training_runs_total`, which counts every model update), the current model version, and summaries
of assignment latency and training duration.

## Upgrading

```bash
cd designate/
git pull
cd runner/
docker compose up -d --build
```

The runner seeds an initial model on first start. Existing models and data are preserved across
upgrades via the named volumes, provided the release does not change the database schema; a
database from an older schema is rejected at startup.

## Troubleshooting

**Runner won't start:** Check logs with `docker compose logs runner`. Common causes:
- Missing `DESIGNATE_CONFIG` or invalid config file
- Database not ready (the health check should handle this, but check `docker compose logs doltgresql`)
- `This database was created by an older version of designate` — the database predates the
  current schema; point `DATABASE_URL` at a new database

**Database connection errors:** Verify `DATABASE_URL` matches your database credentials. Ensure `DOLT_PASSWORD` is the same in `runner/.env` and `analysis/.env`, and that it has not changed since the `doltgresql` volume was created (the password is set when the database is first initialised).

**Model not updating:** The monitor loop checks thresholds every `MONITOR_POLL_INTERVAL` seconds.
An incremental update needs `updates.incremental_every` responses that no version has used yet; a
full retrain needs `updates.retrain_every` responses since the last full rebuild. Fixed Probability
never updates. Update errors appear in `docker compose logs runner` as `Error in monitor loop`.

**DNS or TLS not working:** Verify the A record resolves (`dig experiment.yourdomain.com`). Check that ports 80 and 443 are open in the firewall. If using Caddy, check `journalctl -u caddy`. If using certbot, check `sudo certbot certificates`.

**Runner crashes with SIGSEGV (exit 139):** psycopg-binary's bundled `libpq` crashes on DoltgreSQL's TIMESTAMPTZ wire format. Ensure `PSYCOPG_IMPL=python` is set and the system `libpq5` package is installed. Both are pre-configured in the provided Dockerfiles.

## Deploying the Analysis Environment

The analysis package includes a Docker Compose configuration that runs
JupyterLab alongside a running designate experiment (deployed as above). It
connects to the runner's DoltgreSQL database (which speaks the PostgreSQL wire
protocol) and mounts its model storage volume read-only.

### Starting JupyterLab

```bash
cd analysis/

# Create your environment file
cp .env.example .env
# Edit .env — set JUPYTER_TOKEN and the runner's DOLT_PASSWORD

# Start JupyterLab
docker compose up -d
```

Open `http://localhost:8888` and enter the token you set in `.env`.

The `notebooks/` directory is mounted into the container, so any notebooks you
create or edit persist on the host.

### Analysis Environment Variables

Set these in `analysis/.env`:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `JUPYTER_TOKEN` | Yes | — | Access token for JupyterLab (acts as a password) |
| `DOLT_PASSWORD` | No | `password` (image default) | Password for the runner's DoltgreSQL instance. Must match `DOLT_PASSWORD` in `runner/.env` |
| `JUPYTER_PORT` | No | `8888` | Port to expose JupyterLab on the host |

### How It Works

The analysis container connects to the runner's infrastructure without
duplicating any services:

- **Database access** — joins the runner's Docker network (`runner_default`) and
  connects to DoltgreSQL at `doltgresql:5432` using the shared password. DoltgreSQL
  speaks the PostgreSQL wire protocol, so standard PostgreSQL clients work
  transparently. Use a `dolt://` URL scheme if you need snapshot/time-travel
  features.
- **Model storage** — mounts the runner's `runner_model_storage` volume at
  `/data/model_storage` in read-only mode. This gives access to every model
  version's blob. Feature graph snapshots are stored in the database with each
  version.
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

### Stopping

```bash
cd analysis/
docker compose down
```

The runner and its database keep running. Analysis can be restarted at any
time with `docker compose up -d`.
