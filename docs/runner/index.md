# Runner

FastAPI deployment app that wires designate, onorm, and bwd into a web service. Not published to PyPI.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/submit-covariates` | Submit participant covariates, receive treatment assignment |
| GET | `/get-treatment/{id}` | Look up assigned treatment |
| POST | `/submit-response` | Record participant outcome |
| POST | `/train` | Manually trigger model retrain |
| GET | `/health` | Health check |
| GET | `/schema` | Experiment config as JSON |
| GET | `/metrics` | Runner performance metrics |
