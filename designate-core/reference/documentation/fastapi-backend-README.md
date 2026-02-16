# FastAPI Backend Layer – Participant Experiment with MinMax Scaling

This FastAPI application is designed to manage participant-based experiments by:

- Accepting covariates from users
- Dynamically normalizing them via time-aware MinMax scaling
- Routing them to an inference layer (mocked or real)
- Returning and storing treatment assignments
- Recording final user responses

It uses PostgreSQL as the backend database and is packaged for deployment via Docker.

---

## Features

- **Three-stage API structure** (`submit-covariates`, `get-treatment`, `submit-response`)
- **Time-aware MinMaxScaler** that only considers prior data at the time of submission
- **Persistent storage** of raw, processed, and response data
- Designed for modular use with an external model inference server

---

## Endpoints

### 1. `POST /submit-covariates`

Accepts raw covariates and does the following:

- Stores raw input
- Retrieves prior covariates up to `created_at` from DB
- Normalizes using MinMax scaling
- Stores processed covariates
- Sends processed covariates to the inference server (mocked or disabled by default)

**Example input:**

```json
{
  "participant_id": "p1",
  "age": "25"
}
```

---

### 2. `GET /get-treatment?participant_id=...`

Returns the treatment assignment saved in the DB (or `"Not Found"` if inference hasn't occurred).

---

### 3. `POST /submit-response`

Stores the final user response and timestamps it.

**Example input:**

```json
{
  "participant_id": "p1",
  "treatment": "A",
  "response": "I liked it"
}
```

---

## How the MinMaxScaler Works

This scaler ensures each participant is normalized using only the data available up to their `created_at`.

### Scaling Rules:

- For the first participant, raw values are preserved if no prior bounds exist.
- For each new participant, it queries prior rows' `raw_data` and calculates the min/max of each covariate (e.g., `age`).
- If `min == max`, raw values are returned.
- Otherwise, values are normalized to a 0–1 scale.

---

## Database Schema

**Table: **``

| Column            | Type        | Description                       |
| ----------------- | ----------- | --------------------------------- |
| participant\_id   | TEXT (PK)   | Unique ID per participant         |
| raw\_data         | TEXT (JSON) | Original covariates               |
| processed\_data   | TEXT (JSON) | Scaled covariates                 |
| treatment         | TEXT        | Assigned treatment                |
| assignment\_probs | JSONB       | Probabilities from model          |
| model\_version    | TEXT        | Version of model used             |
| response          | TEXT        | Final user response               |
| created\_at       | TIMESTAMPTZ | Auto-generated timestamp          |
| response\_time    | TIMESTAMPTZ | When final response was submitted |

---

## .env Format

```env
DATABASE_URL=postgresql://<user>:<password>@<host>:5432/<database>
```

- If running both FastAPI and PostgreSQL in Docker: use container name as hostname.
- If PostgreSQL is local (e.g., Ubuntu): use `localhost`
- If using Heroku: paste the full connection URL provided by Heroku.

---

## Local Testing

For full manual testing instructions, refer to `test_guide.md`.

---

## Running the Server

```bash
docker build -t fastapi-exp-backend .
docker run --name fastapi-test \
  -p 8000:8000 \
  --env-file .env \
  fastapi-exp-backend
```

---

## Notes

- `make_inference()` is disabled by default. You can mock it or re-enable when the inference server is online.
- To support more covariates, extend the `SCALER_COLUMNS` list in `preprocess.py`.
- Ensure time separation between participants if testing locally, to simulate proper scaling over time.