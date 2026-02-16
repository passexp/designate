# Local Test Guide: PASSEXP Monitor Layer

This guide walks you through testing the monitor layer locally using Docker and an existing PostgreSQL database.

---

## Prerequisites

- Docker is installed and running.
- Your PostgreSQL database is already set up and reachable.
  - The `participants` and `model_checkpoints` tables in passexp_dev database should already exist (see `database/README.md`).
- Your `.env` file in the monitor directory should contain:
  ```env
  DATABASE_URL=postgresql://postgres:mypass@host.docker.internal:5432/passexp_dev # or your actual link
  RETRAIN_THRESHOLD=2
  POLL_INTERVAL=10 # you can adjust this if 10 seconds is too fast
  MODEL_UPDATE_URL=http://localhost:8001/train
  ```

---

## Step 1: Build and Run the Monitor Service

### Build the image:

```bash
docker build -t monitor-service .
```

### Run the container:

```bash
docker run -it --rm ^
  --env-file .env ^
  monitor-service
```

> Use `-it` to observe logs live. Adjust `RETRAIN_THRESHOLD` and `POLL_INTERVAL` in `.env` to speed up testing.

---

## Step 2: Insert Test Data

Open another terminal and connect to the database:

```bash
psql -U postgres -d passexp_dev -h localhost
```

Insert new participants (example):

```sql
INSERT INTO participants (
  participant_id, raw_data, processed_data, treatment,
  assignment_probs, model_version, response, response_time
) VALUES
  ('testA', '{}', '{}', 'A', '{"A": 0.5, "B": 0.5}', 'v1', 'ok', now()),
  ('testB', '{}', '{}', 'B', '{"A": 0.5, "B": 0.5}', 'v1', 'ok', now());
```

---

## Step 3: Observe Monitor Logs

You should see output similar to:

```
New rows since 2025-07-12T00:55:00.416501: 2
Triggering model update...
[Mock POST] Pretending to POST to: http://localhost:8001/train
Model retrained. New checkpoint saved: 2025-07-12T01:06:39.331819
```

---

## Important: Manual Version Time Update Required

 **This monitor layer does not write back to the database. The model update layer handles it in reality**

To stop it from retriggering the model update on the same data, you must manually update `version_time` in `model_checkpoints`:

```sql
INSERT INTO model_checkpoints (version_time)
VALUES (now());
```

You can re-run this anytime after adding new data and confirming a mock update was triggered.

---

## Step 4: Continue Testing

Add more rows with later `response_time` to simulate new data:

```sql
INSERT INTO participants (
  participant_id, raw_data, processed_data, treatment,
  assignment_probs, model_version, response, response_time
) VALUES
  ('testC', '{}', '{}', 'A', '{"A": 0.5, "B": 0.5}', 'v1', 'ok', now());
```

Then update the checkpoint again:

```sql
INSERT INTO model_checkpoints (version_time)
VALUES (now());
```

Repeat as needed to test retraining triggers.