# Quick Start: Online (Runner)

Deploy an adaptive experiment as a web service using the FastAPI runner.

## Install

Clone the repository and install dependencies:

```bash
git clone https://github.com/passexp/designate.git
cd designate
uv sync
```

## Create an Experiment Config

Create a file called `experiment.yaml`:

```yaml
experiment:
  name: "my-first-experiment"
  description: "A simple A/B test"

covariates:
  age:
    type: numeric
    required: true
    validation:
      min: 18
      max: 100
    normalization:
      method: standard
  country:
    type: categorical
    validation:
      allowed_values: ["us", "uk", "de", "fr"]

treatments:
  labels: ["control", "treatment"]

outcome:
  type: continuous
  min: 0
  max: 100

model:
  type: fixed_probability
```

This configures:

- **Two covariates**: `age` (numeric, z-score normalized) and `country` (categorical)
- **Two treatment arms**: `control` and `treatment` with equal probability
- **Continuous outcome** on a 0–100 scale

## Run the API Server

Set the config path and start the server:

```bash
export DESIGNATE_CONFIG=experiment.yaml
uv run uvicorn runner.main:app --host 0.0.0.0 --port 8000
```

The server starts with a local SQLite database (`designate.db`) and filesystem model storage (`./model_storage/`). Both are created automatically.

## Assign a Treatment

Submit covariates and get a treatment assignment in a single call:

```bash
curl -X POST http://localhost:8000/assign \
  -H "Content-Type: application/json" \
  -d '{
    "participant_id": "user-001",
    "covariates": {"age": 32, "country": "us"}
  }'
```

Response:

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v00000000T000000"
}
```

## Look Up a Treatment

Retrieve a participant's assigned treatment at any time:

```bash
curl http://localhost:8000/get-treatment/user-001
```

??? note "Async alternative: submit-covariates + assign-treatment"
    For high-throughput scenarios where you want to decouple submission from assignment, use the async two-step pattern:

    **Step 1:** Submit covariates (returns immediately with `202 Accepted`):

    ```bash
    curl -X POST http://localhost:8000/submit-covariates \
      -H "Content-Type: application/json" \
      -d '{
        "participant_id": "user-002",
        "covariates": {"age": 45, "country": "uk"}
      }'
    ```

    **Step 2:** Poll for the assignment result:

    ```bash
    curl http://localhost:8000/assign-treatment/user-002
    ```

    This is useful when assignment is expensive or you want to batch-process requests. See the [API Reference](../operate/api-reference.md) for details.

## Record a Response

After the participant completes the experiment, submit their outcome:

```bash
curl -X POST http://localhost:8000/submit-response \
  -H "Content-Type: application/json" \
  -d '{
    "participant_id": "user-001",
    "response": 73.5
  }'
```

Returns `204 No Content` on success.

## Next Steps

You've assigned a treatment and recorded an outcome. Next, learn how the complete experiment lifecycle works — including model retraining and analysis:

- [End-to-End Experiment](../examples/end-to-end.ipynb) — Complete experiment lifecycle from design to drawing conclusions
- [Choosing a Model](../design/models/index.md) — Compare assignment models (fixed_probability is just the simplest)
- [Deployment](../operate/deployment.md) — Docker, PostgreSQL, and production setup
- [API Reference](../operate/api-reference.md) — Full endpoint documentation
- [Experiment Configuration](../configure/experiments.md) — Annotated config examples for different experiment types
