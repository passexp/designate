# PASSEXP Backend

Single unified backend service for online experiments. Handles participant data, model-based treatment assignment, and automated retraining.

## Configuration Reference

**Environment Variables** (configured in `.env`):

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | - |
| `VERSION_FILE` | Path to model version tracking file | `../s3_model_storage/latest/version.txt` |
| `MODEL_STORAGE_PATH` | Path to model artifacts directory | `../s3_model_storage` |
| `RETRAIN_THRESHOLD` | Number of responses to trigger retraining | 500 |
| `POLL_INTERVAL` | Monitoring check frequency (seconds) | 300 |
| `MODEL_UPDATE_URL` | Internal endpoint for model updates | `http://localhost:8000/train` |
| `HOST` | Server bind address | `0.0.0.0` |
| `PORT` | Server port | 8000 |
| `LOG_LEVEL` | Logging verbosity | `INFO` |

## Service Architecture

The backend consists of four integrated services:

- **Web API**: FastAPI routes for participant interaction
- **Assignment Service**: Asynchronous treatment assignment with hot-swappable models
- **Monitor Service**: Background polling for retraining triggers
- **Model Update Service**: Automated training and model versioning

## Model Integration

Models must inherit from `BaseModel` class and implement:
- `compute_treatment_probs(processed_covariates)` method
- Be serializable with pickle
- Pass validation checks during deployment

Model deployment happens automatically when artifacts are placed in `MODEL_STORAGE_PATH/latest/`:
- Assignment service polls `version.txt` every 30 seconds
- Uses dual-slot architecture for zero-downtime updates
- Validates models before switching active version

## Development Notes

- See main README for setup and deployment instructions
- Jupyter development environment details in main README
- Database schema documentation in `database/README.md`
- Model storage details in `s3_model_storage/README.md`