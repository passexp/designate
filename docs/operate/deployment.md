# Deployment Guide

This guide covers deploying the designate runner as a containerized service.

## Prerequisites

- Docker and Docker Compose
- An experiment configuration file (YAML or JSON)

## Quick Start

```bash
cd runner/

# Create your environment file
cp .env.example .env
# Edit .env — set POSTGRES_PASSWORD and DESIGNATE_CONFIG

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

- **postgres** — PostgreSQL 17 for participant and checkpoint storage
- **runner** — FastAPI application serving the designate API

The runner waits for PostgreSQL to pass health checks before starting.

## Configuration

### Environment Variables

Set these in your `.env` file. See [Environment Variables](../configure/environment-variables.md) for the full reference.

Required:
- `DESIGNATE_CONFIG` — path to experiment config (inside container: `/app/config/experiment.yaml`)
- `POSTGRES_PASSWORD` — database password

### Experiment Config

Place your experiment YAML/JSON in `runner/config/`. This directory is mounted read-only into the container at `/app/config/`. See the [Config Schema Reference](../configure/config-schema.md) for the full schema.

## Production Deployment

### On a VPS or VM

1. Clone the repository on your server:
   ```bash
   git clone https://github.com/passexp/designate.git
   cd designate/runner
   ```

2. Create and configure `.env`:
   ```bash
   cp .env.example .env
   # Use a strong password
   echo "POSTGRES_PASSWORD=$(openssl rand -base64 32)" >> .env
   echo "DESIGNATE_CONFIG=/app/config/experiment.yaml" >> .env
   ```

3. Place your experiment config in `config/`.

4. Build and start:
   ```bash
   docker compose up -d --build
   ```

### Managed PostgreSQL

To use an external PostgreSQL instance (e.g., AWS RDS, Cloud SQL, Supabase):

1. Remove the `postgres` service from `docker-compose.yml` or override it.
2. Set `DATABASE_URL` directly in `.env`:
   ```
   DATABASE_URL=postgresql://user:password@your-host:5432/designate
   ```
3. Apply the schema manually:
   ```bash
   psql $DATABASE_URL < database/01-init-schema.sql
   ```

### Reverse Proxy

Place nginx, Caddy, or Traefik in front of the runner for TLS termination. Example nginx upstream:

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
| `pgdata` | PostgreSQL data | `/var/lib/postgresql/data` |
| `model_storage` | Serialized model artifacts | `/data/model_storage` |

Both persist across container restarts. Back them up with:

```bash
docker compose exec postgres pg_dump -U designate designate > backup.sql
docker compose cp runner:/data/model_storage ./model_storage_backup
```

## Monitoring

### Health Endpoint

```bash
curl http://localhost:8000/health
# {"status": "healthy", "model_version": "v20260217T120000", "database": true}
```

Status values:
- `healthy` — database connected, model loaded
- `degraded` — database check failed

### Metrics Endpoint

```bash
curl http://localhost:8000/metrics
```

Returns counters and histograms for assignment latency, training duration, and throughput.

## Upgrading

```bash
cd designate/
git pull
cd runner/
docker compose up -d --build
```

The runner seeds an initial model on first start. Existing models and data are preserved across upgrades via the named volumes.

## Troubleshooting

**Runner won't start:** Check logs with `docker compose logs runner`. Common causes:
- Missing `DESIGNATE_CONFIG` or invalid config file
- PostgreSQL not ready (the health check should handle this, but check `docker compose logs postgres`)

**Database connection errors:** Verify `DATABASE_URL` matches your PostgreSQL credentials. For the bundled PostgreSQL, ensure `POSTGRES_PASSWORD` is set consistently.

**Model not training:** The monitor loop checks thresholds every `MONITOR_POLL_INTERVAL` seconds. A full retrain requires `RETRAIN_THRESHOLD` responses. Check `/metrics` to see current counts.
