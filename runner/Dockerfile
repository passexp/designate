# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.10-python3.12-trixie-slim AS builder

WORKDIR /app

# Copy workspace root config. This library workspace intentionally does not
# commit uv.lock, so deployment images resolve from the committed manifests.
COPY pyproject.toml ./

# Copy all workspace packages (needed for workspace resolution)
COPY onorm/ onorm/
COPY designate/ designate/
COPY runner/ runner/
COPY analysis/ analysis/

# Install runner and all workspace dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --package designate-runner

# ── Runtime stage ─────────────────────────────────────────────────
FROM python:3.12-slim-trixie

WORKDIR /app

# Install libpq for psycopg pure-Python mode (avoids psycopg-binary segfault with DoltgreSQL)
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 && rm -rf /var/lib/apt/lists/*

# Copy the virtual environment and workspace sources from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/runner/src /app/runner/src
COPY --from=builder /app/designate/src /app/designate/src
COPY --from=builder /app/onorm/src /app/onorm/src
ENV PATH="/app/.venv/bin:$PATH"

# Create directories for runtime data
RUN mkdir -p /data/model_storage

# Default environment
ENV PSYCOPG_IMPL=python \
    STORAGE_PATH=/data/model_storage \
    DATABASE_URL=sqlite:///data/designate.db \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

CMD ["uvicorn", "runner.main:app", "--host", "0.0.0.0", "--port", "8000"]
