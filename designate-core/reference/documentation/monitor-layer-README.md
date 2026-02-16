# PASSEXP Monitor Layer

The **PASSEXP Monitor Layer** is a lightweight polling service that monitors the database for new responses and triggers a model update when enough new data is available.

This service is designed to run as a background process or a Docker container and integrates with the PASSEXP model update infrastructure.
Check local test guide for local testing
---

## Purpose

- Automatically detect when a sufficient number of new participant responses have been submitted.
- Trigger the Model Update Layer via HTTP POST when `RETRAIN_THRESHOLD` is exceeded.
- **Does not write back to the database.** Version control is handled exclusively by the Model Update Layer to ensure precise reproducibility.

---

## Why It Doesn't Write Back

To ensure that **each model version is trained only on data submitted before a known UTC timestamp**, the **Model Update Layer** is solely responsible for writing the corresponding `version_time` to the `model_checkpoints` table.

This decouples data detection from training execution, ensuring that the checkpoint reflects the exact data cutoff known only at training time.

---

## System Diagram

```
+-----------------------------+
|    monitor_runner.py       |
+-----------------------------+
           |
[ every POLL_INTERVAL secs ]
           |
           v
SELECT COUNT(*) FROM participants
WHERE response_time > (SELECT MAX(version_time) FROM model_checkpoints);
           |
           v
If count >= RETRAIN_THRESHOLD:
    POST to MODEL_UPDATE_URL
```

---

## Folder Structure

```
monitor_layer/
├── main.py                  # Main loop: checks for new data and triggers updates
├── utils/
│   └── db_interface.py      # PostgreSQL access helpers
├── .env                     # Environment variables (runtime config)
├── Dockerfile               # Docker setup
├── requirements.txt         # Python dependencies
└── monitor_test_guide_UPDATED.md  # Refer to this file for testing instructions
```

---

## Environment Variables

Set in `.env` or passed via `--env-file`:

```env
DATABASE_URL=postgresql://postgres:mypass@host.docker.internal:5432/passexp_dev
RETRAIN_THRESHOLD=500
POLL_INTERVAL=300
MODEL_UPDATE_URL=http://localhost:8001/train
```

- `DATABASE_URL`: PostgreSQL connection string
- `RETRAIN_THRESHOLD`: Minimum number of new rows to trigger retraining
- `POLL_INTERVAL`: Interval between polling cycles (in seconds)
- `MODEL_UPDATE_URL`: HTTP endpoint that initiates model update

---

## Running with Docker

### Build the container:

```bash
docker build -t monitor-service .
```

### Run it:

```bash
docker run -it --rm --env-file .env monitor-service
```

---

## Dependencies

- Python 3.10+
- `sqlalchemy`
- `psycopg2-binary`
- `requests`
- `python-dotenv`

Install manually (optional):

```bash
pip install -r requirements.txt
```

---

## License

Part of the PASSEXP experimental backend infrastructure. Use and reproduction subject to project terms.