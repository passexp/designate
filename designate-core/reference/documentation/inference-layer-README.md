# PASSEXP Inference Server

This is a local test version of a production-ready inference server designed for adaptive experimentation. It supports **hot model swapping**, **background computation**, and **PostgreSQL logging**, using a **dual-buffer** model loader system.

Check `test_guide.md` for local test guidance.

## Key Features

- **FastAPI** backend for concurrent inference requests
- **Dual-slot model loader** with atomic version switching
- **Hot model reloads** using version tracking (`version.txt`)
- **No downtime** during model update
- **Models synced externally** (e.g., from S3) into a mounted directory
- **Results saved to PostgreSQL**, including:
  - assigned treatment
  - full assignment probabilities
  - model version used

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

## Environment Variables (`.env`)


example
```env
MODEL_PATH=/app/models/inference_model.py # These two lines marks where model is loaded externally
VERSION_FILE=/app/models/version.txt      # Will be assigned when locally or online deploy
DATABASE_URL=postgresql://username:password@host.docker.internal:5432/passexp_dev
```

---

## Model Requirements

Each model must expose this function:

```python
def compute_treatment_probs(processed_covariates: dict) -> dict[str, float]
```

The model must return a dictionary of treatment-to-probability mappings. The server assigns the treatment with the highest probability and logs the result.

---

## Model Reload Mechanism

### Normal Flow

1. Only `active_slot` is used for inference.
2. `check_and_reload()` is called before each computation.
3. If `version.txt` has changed, a new model is loaded into `standby_slot`.
4. Once fully ready, a **thread-safe lock** swaps `standby` to `active`.
5. Old model is discarded without interrupting any request.

### Dual-Model Architecture

```text
+--------------------+     locked swap     +--------------------+
|   active_slot      | <------------------ |   standby_slot     |
| status: ready      |                    | status: ready      |
| version: v1        |                    | version: v2        |
+--------------------+                    +--------------------+
        |
        | used for inference
        | Standby empty after swap
        v
compute_treatment_probs()
```

## Design Question for Future Development

> Currently, `standby_slot` is only used during updates (hot reload).  
> **Should we also allow inference tasks to load-balance between `active_slot` and `standby_slot` when both point to the same version?**  
> This would enable multi-threaded performance scaling if models are heavy.


---

## API (Asynchronous)

**POST /infer**
example:
```json
{
  "participant_id": "abc123",
  "covariates": {
    "age": 25,
  }
}
```

Returns:

```json
{"status": "received"}
```

- The server returns immediately.
- Inference is run in the background.
- Results are written to PostgreSQL.

---

## Database Logging

Upon inference completion, the following fields are updated in the `participants` table:

- `treatment`: the assigned treatment
- `assignment_probs`: full probability dictionary (JSON)
- `model_version`: version used for this inference
- `response_time`: automatically populated if designed

---

## Docker Usage
Check `test_guide.md`
```bash
docker run -it \
  --name inference-server \
  --env-file .env \
  -v $(pwd)/../s3-model-storage/latest:/app/models \
  -p 9000:9000 \
  inference-server
```

> Ensure your model folder is synced from S3 or manually updated.

---

## Deployment Notes

- Use `aws s3 sync` or a cron-based sync job to keep `/model-sync/` up-to-date.
- Container reads model files from the mounted volume at runtime.
- Models can define per-model dependencies via `requirements-model.txt`.

---

## Status

- Background-safe
- Thread-safe model reload
- DB logging
- No model downtime
- Open design question: shared load between identical-version slots?

---