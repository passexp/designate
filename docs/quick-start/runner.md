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

## Submit a Participant

Submit covariates to start treatment assignment:

```bash
curl -X POST http://localhost:8000/submit-covariates \
  -H "Content-Type: application/json" \
  -d '{
    "participant_id": "user-001",
    "covariates": {"age": 32, "country": "us"}
  }'
```

Response (`202 Accepted`):

```json
{
  "participant_id": "user-001"
}
```

Assignment runs in the background. Retrieve the result by polling:

```bash
curl http://localhost:8000/assign-treatment/user-001
```

Response:

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v00000000T000000"
}
```

For a single blocking call that submits covariates and returns the treatment in one step, use `POST /assign` instead (see [API Reference](../operate/api-reference.md)).

## Check the Assignment

Look up a participant's treatment at any time:

```bash
curl http://localhost:8000/get-treatment/user-001
```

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

- [Quick Start: Python Library](python.md) — Run experiments in Python without a server
- [Choosing a Model](../design/models/index.md) — Compare assignment models
- [Experiment Configuration](../configure/experiments.md) — Annotated config examples
- [Deployment](../operate/deployment.md) — Docker, PostgreSQL, and production setup
- [API Reference](../operate/api-reference.md) — Full endpoint documentation
- [Environment Variables](../configure/environment-variables.md) — All runtime settings
