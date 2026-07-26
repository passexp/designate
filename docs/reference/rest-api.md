# API Reference

The designate runner exposes a REST API for participant assignment, outcome collection, and model management.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | [`/submit-covariates`](#post-submit-covariates) | Submit covariates, start background assignment |
| POST | [`/assign`](#post-assign) | Synchronous assignment (submit + assign in one call) |
| GET | [`/assign-treatment/{id}`](#get-assign-treatmentid) | Wait for and return a pending assignment |
| GET | [`/get-treatment/{id}`](#get-get-treatmentid) | Look up an existing treatment assignment |
| POST | [`/submit-response`](#post-submit-response) | Record participant outcome |
| POST | [`/train`](#post-train) | Manually trigger model retrain |
| GET | [`/health`](#get-health) | Health check |
| GET | [`/schema`](#get-schema) | Experiment config as JSON |
| GET | [`/metrics`](#get-metrics) | Runner performance metrics |

---

### POST `/submit-covariates`

Submit participant covariates and start treatment assignment in the background.

**Request:**

```json
{
  "participant_id": "user-001",
  "covariates": {"age": 32, "country": "us"}
}
```

**Response** (`202 Accepted`):

```json
{
  "participant_id": "user-001"
}
```

Assignment runs asynchronously. Use [`GET /assign-treatment/{id}`](#get-assign-treatmentid) to wait for the result.

---

### POST `/assign`

Synchronous assignment — submits covariates and returns the treatment in a single blocking call.

**Request:**

```json
{
  "participant_id": "user-001",
  "covariates": {"age": 32, "country": "us"}
}
```

**Response** (`200 OK`):

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v20260217T120000"
}
```

---

### GET `/assign-treatment/{id}`

Wait for a pending assignment to complete and return it. Supports a `timeout` query parameter (seconds, default 30.0, max 300).

**Example:**

```bash
curl "http://localhost:8000/assign-treatment/user-001?timeout=30"
```

**Response** (`200 OK`):

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v20260217T120000"
}
```

**Error responses:**

| Status | Condition |
|--------|-----------|
| `404 Not Found` | Participant was never submitted |
| `408 Request Timeout` | Assignment did not complete within the timeout |
| `503 Service Unavailable` | Background assignment failed |

---

### GET `/get-treatment/{id}`

Look up the treatment assigned to a participant.

**Example:**

```bash
curl http://localhost:8000/get-treatment/user-001
```

**Response** (`200 OK`):

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v20260217T120000"
}
```

Returns `404` if the participant has not been assigned.

---

### POST `/submit-response`

Record a participant's outcome.

**Request:**

```json
{
  "participant_id": "user-001",
  "response": 73.5,
  "response_time": "2026-03-17T12:00:00Z"
}
```

The `response_time` field is optional (ISO 8601 datetime). If omitted, it defaults to the current UTC time.

**Response:** `204 No Content`

Submitting the same response again is idempotent and preserves the original
`response_time`. A different second response for the same participant returns
`409 Conflict`. Models may validate structured responses at ingestion; an
invalid response returns `422 Unprocessable Entity` and is not persisted.

---

### POST `/train`

Manually trigger a model retrain. Trains a new model version from all labeled data.

**Response** (`200 OK`):

```json
{
  "version": "v20260217T130000"
}
```

---

### GET `/health`

Health check endpoint.

**Response** (`200 OK`):

```json
{
  "status": "healthy",
  "model_version": "v20260217T120000",
  "database": true
}
```

Status values:
- `healthy` — database connected, model loaded
- `degraded` — database check failed

---

### GET `/schema`

Returns the current experiment configuration as JSON.

---

### GET `/metrics`

Returns runner performance metrics including assignment latency, training duration, and throughput counters.
