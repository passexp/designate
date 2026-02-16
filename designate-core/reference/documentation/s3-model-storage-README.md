# Fake S3 Model Storage for Local Testing

This README describes the current **local storage setup** for emulating S3-style model versioning and serving in the PASSEXP system. The same directory structure and interaction pattern will be preserved for future cloud deployments (e.g., real S3 buckets or EFS volumes).

---

## Directory Structure

The root folder `s3-model-storage/` acts as a **fake S3 bucket** and contains model artifacts saved under versioned folders:

```
s3-model-storage/
├── latest/                     # Always holds the currently deployed model
│   ├── inference_model.py
│   ├── version.txt             # Example: v20250717T014523
│   ├── requirements-model.txt
│   └── model.pkl
├── v20250715T060315/          # Archived versioned models
│   ├── inference_model.py
│   ├── version.txt
│   ├── requirements-model.txt
│   └── model.pkl
```

---

## Model Update Flow (Local)

The **Model Update Layer** writes model artifacts to this directory:

1. Trains on rows in `participants` where `response_time < version_time`
2. Saves to `models/v{version_time}/` (e.g., `v20250717T014523`)
3. Copies to `models/latest/` for inference consumption

This process is defined in:

- `update_runner.py`
- `train()` in `utils/train.py`
- `upload_model_artifacts()` in `utils/storage_interface.py`

---

## Why Use Timestamps for Versioning?

Each model version (e.g., `v20250717T014523`) is generated using the UTC timestamp at the moment of training. This timestamp plays a dual role:

- Version ID for tracking and deployment
- Data cutoff for reproducibility

Because the system only trains on data where `response_time < version_time`, the model version inherently encodes its training data boundary. This allows future recovery of the exact training set via:

```sql
SELECT * FROM participants WHERE response_time < '2025-07-17T01:45:23Z';
```

---

## Inference Layer Integration

The **Inference Server** uses the `latest/` directory as its live model source:

- Mounts `s3-model-storage/latest` to `/app/models` inside the container
- Loads `inference_model.py` and `version.txt` at runtime
- Supports hot model reloading using dual-slot architecture

See `inference-layer/README.md` for details.

---

## Example Mount in Docker (Local)

```bash
docker run -it \
  --env-file .env \
  -v $(pwd)/s3-model-storage/latest:/app/models \
  -p 9000:9000 \
  inference-server
```

---

## Future Deployment (Cloud)

In production:

- `s3-model-storage/` will map to an actual S3 bucket or shared volume
- `latest/` will be updated using `aws s3 sync` or an automated process
- Versioned folders (`vYYYYMMDDTHHMMSS`) will allow rollback, auditing, and reproducibility

The inference server requires no internal changes to switch between local and cloud setups—just remount the volume or update environment paths.