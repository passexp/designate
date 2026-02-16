# Model Update Layer README (Updated)

## Overview

The **Model Update Layer** is a backend service responsible for retraining inference models using collected experimental data. Once retrained, it packages model artifacts, saves them to local directories (or S3), and prepares the latest model for deployment to an inference layer. It is supposed to be a service on AWS lambda, mounting on the S3 model storage.

## Architecture Overview

```
+----------------------+     +---------------------------+
| Monitor/Trigger Layer| --> |  update_runner.py         |
+----------------------+     +------------+--------------+
                                      |
                            Generate version_time
                                      |
                   +------------------v------------------+
                   | load_training_data(version_time)    |
                   |  → SELECT * FROM participants       |
                   |    WHERE response_time < version_time |
                   +------------------+------------------+
                                      |
                   +------------------v------------------+
                   | train(data) → writes to models/v{version}/ |
                   +------------------+------------------+
                                      |
          +---------------------------v---------------------------+
          | upload_model_artifacts() → also sync to models/latest/|
          +---------------------------+---------------------------+
                                      |
          +---------------------------v---------------------------+
          | update_model_checkpoint(version_time)                 |
          +-------------------------------------------------------+
```

## Major Updates

- **Uses version_time as single source of truth**: Model version tag, data cutoff, and checkpoint
    So that each model's training data range is clear and recoverable
- **Supports versioned model uploads**: Files saved to `/models/{version}/` and synced to `/models/latest/`
    For inference layer to sync
---

## Data Structure

This system depends on a PostgreSQL database with two core tables:

### `participants`

Stores incoming user data and treatment assignments.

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

### `model_checkpoints`

Tracks the version time of each model update.

```sql
CREATE TABLE model_checkpoints (
  id SERIAL PRIMARY KEY,
  version_time TIMESTAMPTZ NOT NULL DEFAULT timezone('UTC', now())
);
```

---

## How It Works

### 1. `update_runner.py`

- Entrypoint for model update. Generates a UTC timestamp `version_time`
- Loads data before `version_time` using `load_training_data(version_time)`
- Trains model and saves artifacts to `models/{version}/`
- Copies artifacts to `models/latest/`
- Records the `version_time` to `model_checkpoints`

### 2. `utils/train.py`

- Generates `inference_model.py` with `compute_treatment_probs()`
- Outputs metadata like number of rows (`trained_on = -N`)
- Writes to `models/{version}/`

### 3. `utils/db_interface.py`

- Uses `SessionLocal()` to interact with PostgreSQL
- `load_training_data(version_time)`: pulls all rows with `response_time < version_time`
- `update_model_checkpoint(version_time)`: saves the cutoff timestamp used for that model

### 4. `utils/storage_interface.py`

- Copies model artifacts from `models/{version}/` to `models/latest/`
- Includes:
  - `inference_model.py`
  - `version.txt`
  - `requirements-model.txt`
  - `model.pkl`

---

## Local Testing

Run locally with:

```bash
python update_runner.py
```

Ensure you:

- Have a PostgreSQL container running
- Populated `utils/db.env` with `DATABASE_URL`
- Inserted rows into `participants` with `response_time`

---

## Deployment Notes

- On AWS, this layer can be triggered via Lambda or a scheduled job
- Artifacts can be synced to S3 or mounted to the inference layer
- Inference checks `models/latest/version.txt` for model updates

---

## Directory Structure

```
model-update-layer/
├── update_runner.py
├── models/
│   ├── latest/                   # Mounted by inference
│   └── vYYYYMMDDTHHMMSS/        # Versioned folders
├── utils/
│   ├── train.py
│   ├── db_interface.py
│   └── storage_interface.py
├── .env
```

---

## Environment Variables

- `DATABASE_URL` – PostgreSQL connection string
- `MODEL_VERSION` – Automatically generated per run

---

## Notes

- Models are named by version time (UTC)
- `version_time` ensures traceable, reproducible model training

---

## Future Plans
- Push to real S3 bucket with access control