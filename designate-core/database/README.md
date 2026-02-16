
# Database Structure and Setup Guide

## Overview

This project uses a **PostgreSQL database** to manage user covariates, assignment results, and model versioning for online experimentation. While any PostgreSQL-compatible service can be used (e.g., Docker-based local instance, Heroku, or AWS RDS), the database must meet the structural and accessibility requirements described here.

### Minimum Requirements

- Database name: `passexp_dev`
- Two required tables: `participants` and `model_checkpoints`
- UTC-based timestamping for full reproducibility and compatibility with versioned model updates

---

## 1. Database Tables and Field Roles

### Table: `participants`

Tracks each participant's interaction with the experiment, including input covariates, treatment results, and final response.

```sql
CREATE TABLE participants (
  participant_id TEXT PRIMARY KEY,
  raw_data TEXT NOT NULL,
  processed_data TEXT NOT NULL,
  treatment TEXT,
  assignment_probs JSONB,
  model_version TEXT,
  response TEXT,
  created_at TIMESTAMPTZ DEFAULT timezone('UTC', now()),
  response_time TIMESTAMPTZ
);
```

#### Explanation of Key Timestamps

- **`created_at`**  
  Automatically generated when covariates are first submitted.  
  **Purpose:**
  - Ensures that MinMax scaling for a participant only uses past data.
  - Maintains temporal consistency in normalization logic.
  - Anchors the order of data entry.

- **`response_time`**  
  Logged when a participant submits their final response.  
  **Purpose:**
  - Defines which participants' data are eligible for training in the next model version.
  - Used by the **Monitor Service** to detect if new data has accumulated.
  - Used by the **Model Update Service** to select a snapshot of data for training (i.e., only `response_time < version_time`).

---

### Table: `model_checkpoints`

Stores each version's UTC timestamp (`version_time`), which acts as the global checkpoint and training cutoff.

```sql
CREATE TABLE model_checkpoints (
  id SERIAL PRIMARY KEY,
  version_time TIMESTAMPTZ NOT NULL DEFAULT timezone('UTC', now())
);
```

#### Explanation of `version_time`

- Generated and written **only by the Model Update Service** when a new model is trained.
- Serves three roles:
  1. **Model identifier** — used as the folder name (e.g., `v20250715T060315`)
  2. **Data cutoff point** — only rows with `response_time < version_time` are used for training.
  3. **Audit checkpoint** — allows tracing exactly which responses were included in a model version.

---

## 2. Local Setup Instructions

You may use Docker to run PostgreSQL locally:

### Step 1: Start PostgreSQL container

```bash
docker run --name pgtest   -e POSTGRES_PASSWORD=mypass   -e POSTGRES_DB=passexp_dev   -p 5432:5432   -d postgres
```

### Step 2: Configure Environment

The unified backend uses a single environment configuration:

```bash
# Copy the backend environment template
cd backend/
cp .env.example .env
```

Example `.env` content for docker-compose:
```env
DATABASE_URL=postgresql://postgres:mypass@postgres:5432/passexp_dev
MODEL_STORAGE_PATH=../s3_model_storage
VERSION_FILE=../s3_model_storage/latest/version.txt
```

For development without Docker, use localhost:
```env
DATABASE_URL=postgresql://postgres:mypass@localhost:5432/passexp_dev
```

### Step 3: Create the tables

You can do this interactively:

```bash
docker exec -it pgtest psql -U postgres -d passexp_dev
```

Then paste the `CREATE TABLE` SQL statements shown above.

Or connect using any GUI client (DBeaver, PgAdmin, etc.).
