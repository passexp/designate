# Model Storage for PASSEXP Backend

This directory provides versioned model storage for the PASSEXP unified backend system. It emulates S3-style storage locally and can be easily migrated to cloud storage (S3, EFS, etc.) in production.

---

## Directory Structure

```
s3_model_storage/
├── latest/                     # Currently deployed model
│   ├── model.pkl              # Pickled model object  
│   ├── version.txt            # Version identifier (e.g., v20250824T044752)
│   ├── requirements-model.txt # Model-specific dependencies
│   └── metadata.json          # Model training metadata
├── v20250824T044752/          # Archived versioned models
│   ├── model.pkl
│   ├── version.txt
│   ├── requirements-model.txt
│   └── metadata.json
└── README.md                  # This file
```

---

## How It Works

### Model Training & Deployment

The unified backend's **Model Update Service** handles the complete model lifecycle:

1. **Training**: Uses data from `participants` table where `response_time < version_time`
2. **Versioning**: Creates timestamped folder (e.g., `v20250824T044752`)
3. **Deployment**: Copies artifacts to `latest/` directory
4. **Hot-swap**: Assignment service detects new version and reloads automatically

### Assignment Service Integration

The **Assignment Service** monitors the `latest/` directory:

- Reads `version.txt` every 30 seconds
- Loads `model.pkl` when version changes
- Uses dual-slot architecture for zero-downtime updates
- Validates models before deployment

---

## Model Artifacts

### Required Files

- **`model.pkl`**: Serialized model object (must inherit from `BaseModel`)
- **`version.txt`**: Version identifier used for tracking updates

### Optional Files

- **`requirements-model.txt`**: Model-specific Python dependencies
- **`metadata.json`**: Model training metadata and hyperparameters

### Model Requirements

All models must:
- Inherit from `BaseModel` class
- Implement `compute_treatment_probs(processed_covariates)`
- Be serializable with pickle
- Pass validation checks in assignment service

---

## Version Time System

Version identifiers use UTC timestamps (e.g., `v20250824T044752`) which serve dual purposes:

1. **Version tracking**: Unique identifier for each model
2. **Data cutoff**: Training boundary for reproducibility

This allows exact training data recovery:

```sql
SELECT * FROM participants 
WHERE response_time < '2025-08-24T04:47:52Z';
```

---

## Development Workflow

### Using Jupyter Notebook

The Docker setup includes Jupyter for model development:

```bash
# Access Jupyter at http://localhost:8888 (token: passexp123)
# Models directory is mounted at /home/jovyan/models
```

### Manual Model Deployment

```python
from models import YourModel

# Train model
model = YourModel()
model.train(covariates, treatments, responses)

# Export for deployment
version = f"v{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
model.export_for_assignment("s3_model_storage/latest", version)
```

### Automatic Deployment

Models are automatically retrained when:
- Response threshold is reached (default: 500 responses)
- Manual training is triggered via `/train` API endpoint

---

## Docker Integration

The storage directory is mounted in docker-compose.yml:

```yaml
volumes:
  - ../s3_model_storage:/app/s3_model_storage
```

This allows the backend service to access models and the Jupyter service to develop new ones.

---

## Production Deployment

For cloud deployment:

1. **S3 Bucket**: Replace local directory with S3 bucket
2. **EFS Volume**: Use shared filesystem for multi-instance deployments  
3. **Environment**: Update `MODEL_STORAGE_PATH` in configuration
4. **Access**: Ensure proper IAM permissions for model artifacts

The backend code requires no changes - only mount points and environment variables.
