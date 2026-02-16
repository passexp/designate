# Local Inference Server Test Guide  
(Dual-Model Hot Reload, UTC Timestamped Versioning)

This guide walks you through testing a Dockerized model update pipeline. It supports version-based hot-swapping and produces UTC-timestamped folders under `s3-model-storage`. It assumes the code lives in `model-update-layer/` and model artifacts are stored in `../s3-model-storage/`.

---

##  Prerequisites

- Docker is installed and running
- PostgreSQL database is available and has proper structure:
  - You may run it locally or inside Docker (see `database/README.md`)
- `.env` file exists inside `model-update-layer/` with:

  ```env
  DATABASE_URL=postgresql://postgres:mypass@host.docker.internal:5432/passexp_dev
  ```

  Or your actual connection string.

- Optional: clean your `participants` table before testing:
  ```sql
  DELETE FROM participants;
  ```

---

##  Directory Layout

Your root project structure for testing should look like:

```
root/
├── s3-model-storage/
│   ├── latest/
│   └── vYYYYMMDDTHHMMSS/
└── model-update-layer/
    ├── update_runner.py
    ├── utils/
    ├── .env
    └── ...
```

---

##  Run the Model Update Container

Open a terminal and navigate into `model-update-layer/`:

```cmd
cd C:\2025winter\Backend_Design\model_update_layer
```

Then build the Docker image:

```cmd
docker build -t model-update .
```

To run the update and write model files into `../S3_Model_Storage/`:

```cmd
docker run --rm ^
  --env-file .env ^
  -v %cd%\..\S3_Model_Storage:/app/models ^
  model-update
```

>  On macOS/Linux use different syntax (`\` becomes `/` and `^` becomes `\` or line breaks)

---

##  What to Expect

If everything works, you'll see output like:

```
[INFO] Triggered model update — version: v20250717T000000
[INFO] Connecting to DB...
[INFO] Retrieved 0 rows for training.
[INFO] Wrote model version v20250717T000000 using 0 rows.
[INFO] Copied inference_model.py to latest/
[INFO] New version time recorded.
```

- The row number depends on how many rows in the DB have a valid `response_time`
- If you cleaned the table, this should be 0
- Check the following structure:

```
s3-model-storage/
├── latest/
│   ├── inference_model.py
│   ├── model.pkl
│   ├── requirements-model.txt
│   └── version.txt
└── v20250717T000000/
    ├── ...
```

---

##  Insert Sample Rows for Testing

You can add some rows to your database like this:

```sql
INSERT INTO participants (
  participant_id, raw_data, processed_data, treatment,
  assignment_probs, model_version, response, response_time
) VALUES
  ('user_001', '{}', '{}', '1', '{"1": 0.5, "2": 0.5}', '', 'ok', timezone('UTC', now())),
  ('user_002', '{}', '{}', '2', '{"1": 0.3, "2": 0.7}', '', 'yes', timezone('UTC', now()));
```

Then run the Docker command again. Now you'll see:

```
[INFO] Retrieved 2 rows for training.
```

You can also verify the version times:

```sql
SELECT * FROM model_checkpoints;
```

---

##  About `train.py`

This script is a **stub model trainer** that generates mock model artifacts. It creates:

- `inference_model.py` — a dummy function with a metadata field `trained_on = -N`
- `model.pkl` — an empty placeholder binary file
- `requirements-model.txt` — empty
- `version.txt` — stores the model version string

This setup helps you test the pipeline without needing a real ML model. Example function:

```python
def compute_treatment_probs(processed_covariates: dict) -> dict:
    return {"1": 0.5, "2": 0.5, "trained_on": {row # of train data}}
```
You can also verify the generated inference_model.py in S3_Model_Storage\{version_number} 
to verify the training behaves as expected

---

##  Summary

You now have a fully working test loop:

1. Clean database (optional)
2. Insert test data
3. Run update container
4. Observe versioned model artifacts
5. Confirm entries in `model_checkpoints`