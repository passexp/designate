# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.10-python3.12-trixie-slim AS builder

WORKDIR /app

# Copy workspace root config
COPY pyproject.toml uv.lock ./

# Copy all workspace packages (needed for workspace resolution)
COPY onorm/ onorm/
COPY designate/ designate/
COPY analysis/ analysis/

# Install analysis package and all workspace dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package designate-analysis

# ── Runtime stage ─────────────────────────────────────────────────
FROM python:3.12-slim-trixie

WORKDIR /app

# Install libpq for psycopg pure-Python mode (avoids psycopg-binary segfault with DoltgreSQL)
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 && rm -rf /var/lib/apt/lists/*

# Copy the virtual environment and workspace sources from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/analysis/src /app/analysis/src
COPY --from=builder /app/designate/src /app/designate/src
COPY --from=builder /app/onorm/src /app/onorm/src
ENV PATH="/app/.venv/bin:$PATH"

# Copy notebooks into the image (also mounted as a volume for live editing)
COPY analysis/notebooks/ /app/notebooks/

# Create directories for runtime data
RUN mkdir -p /data/model_storage

# JupyterLab password via token
ENV PSYCOPG_IMPL=python
ENV JUPYTER_TOKEN=""
ENV STORAGE_PATH=/data/model_storage
ENV DATABASE_URL=dolt://postgres:password@doltgresql:5432/designate

EXPOSE 8888

CMD ["jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root", \
     "--notebook-dir=/app/notebooks"]
