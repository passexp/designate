# Local Inference Server Test Guide (Dual-Model Hot Reload, UTC Timestamped Versioning)

This guide walks you through testing a Dockerized inference server that supports thread-safe model hot-swapping based on version detection. The models are mounted from a local directory, and the versioning is based on **UTC timestamps**, allowing you to trace exactly when the model was trained and which data it includes.

---

## Prerequisites

- Docker is running
- If using a Docker-created PostgreSQL database, make sure the container is running and the tables are set up correctly as described in `database/README.md`.
- If using a database created another way (e.g., PostgreSQL installed locally on Ubuntu, or hosted online on services like Heroku), make sure:
  - The database is accepting external connections from your machine
  - You have created the required tables
  - You have the correct connection URL in your `.env` file

- `.env` file should contain something like:
  ```env
  MODEL_PATH=/app/models/inference_model.py
  VERSION_FILE=/app/models/version.txt
  DATABASE_URL=postgresql://postgres:mypass@host.docker.internal:5432/passexp_dev # This should be replaced to your actual link to database
  ```

---

## Folder Structure

```
s3-model-storage/
└── latest/
    ├── inference_model.py
    ├── version.txt               # should contain a UTC string like: v20250715T060315
    └── requirements-model.txt     # optional

inference-layer/
├── main.py
├── utils/dualModelLoader.py
├── utils/db_interface.py
├── requirements.txt
├── .env
```

---

## Terminal Layout

Open **3 terminals**:

- **Terminal 1**: Run the Docker container (observe logs)
- **Terminal 2**: Connect to PostgreSQL to monitor DB updates
                  # If using docker PostgreSQL, access via "docker exec -it pgtest psql -U postgres -d passexp_dev" 
                  # You may want to clean participants table before continuing with "DELETE FROM participants;"
- **Terminal 3**: Send test requests via `curl`

---

## Step 1: Build Docker Image

In `inference-layer/`, run:

```bash
docker build -t inference-server .
```

---

## Step 2: Run Docker Container

From inside `inference-layer/`, run: 

```bash
docker run -it \
  --name inference-server \
  --env-file .env \
  -v $(pwd)/../s3-model-storage/latest:/app/models \
  -p 9000:9000 \
  inference-server
```
Note: `^` is the line break for Windows CMD. Use `\` for MacOS/Linux or `` ` `` for PowerShell.


---

## Step 3: Run the 3-Step Model Hot Reload Test

### Test 1: Inference Using Baseline Model (v0)

1. Set `version.txt`:
```
v20250715T000000
```

2. `inference_model.py`:
```python
def compute_treatment_probs(processed_covariates: dict):
    return {"1": 1.0, "2": 0.0}
```

3. In **Terminal 3**, run:
```bash
curl -X POST http://localhost:9000/infer ^
 -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"test1\", \"covariates\": {\"age\": 25}}"
```

** Here note that on macOS/Windows powershell you technically can use another style to wrap up the 3rd line with single quotes,
But the previous one will also work.
```bash
'{"key": "value"}'
```

4. In **Terminal 2**, run:
```sql
SELECT * FROM participants WHERE participant_id = 'test1';
```

You should see treatment "1", version `v20250715T000000`, and correct assignment_probs.

---

### Test 2: Simulate Reload While Sending

1. Update `version.txt`:
```
v20250715T123456
```

2. Update `inference_model.py`:
```python
def compute_treatment_probs(processed_covariates: dict):
    return {"1": 0.2, "2": 0.8}
```

3. run:
```bash
curl -X POST http://localhost:9000/infer ^
  -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"test2\", \"covariates\": {\"age\": 25}}"
```

4. In DB:
```sql
SELECT * FROM participants WHERE participant_id = 'test2';
```

You should still see the **old model's** output and version (`v20250715T000000`), since the reloading takes 2 seconds in background, confirming the reload was done in background.

---

### Test 3: Confirm New Model Is Active

Wait ~2 seconds (for reload to complete), then run:

```bash
curl -X POST http://localhost:9000/infer ^
  -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"test2\", \"covariates\": {\"age\": 25}}"
```

In DB:
```sql
SELECT * FROM participants WHERE participant_id = 'test3';
```

You should see treatment assigned by **new model** and version `v20250715T123456`.

---

## Summary

- Models are versioned by UTC timestamp, allowing alignment with training cutoff
- Docker server dynamically reloads models without downtime
- Each participant gets logged with:
  - assigned treatment
  - full probability distribution
  - model version (based on `version.txt`)
  - submission and response timestamps

This guide allows you to validate the dual-model reload system is working correctly and that your models are traceable and reproducible by time.