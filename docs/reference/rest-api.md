# REST API

The runner (`runner/src/runner/main.py`) exposes these endpoints. Request and
response bodies are JSON. Every response carries an `X-Request-ID` header: the
value sent by the client in that header, or a generated 16-character id.

| Method | Path | Success | Description |
|--------|------|---------|-------------|
| POST | [`/assign`](#post-assign) | `200` | Assign a participant and return the treatment |
| POST | [`/submit-covariates`](#post-submit-covariates) | `202` | Start an assignment in the background |
| GET | [`/assign-treatment/{participant_id}`](#get-assign-treatmentparticipant_id) | `200` | Wait for a background assignment, then return the treatment |
| GET | [`/get-treatment/{participant_id}`](#get-get-treatmentparticipant_id) | `200` | Look up a stored treatment |
| POST | [`/submit-response`](#post-submit-response) | `204` | Record a participant's response |
| POST | [`/train`](#post-train) | `200` | Rebuild the model from all data and switch to it |
| GET | [`/health`](#get-health) | `200` | Readiness check |
| GET | [`/schema`](#get-schema) | `200` | The experiment config |
| GET | [`/metrics`](#get-metrics) | `200` | In-process counters and timings |

## Errors

Errors raised by the endpoints have the body `{"detail": "<message>"}`.
Requests whose body or query does not match the declared schema (a missing
field, a wrong type, `timeout` out of range) get FastAPI's standard `422`
body, where `detail` is a list of validation errors.

| Status | Meaning |
|--------|---------|
| `404` | The participant has no treatment |
| `408` | A background assignment is still running after `timeout` seconds |
| `409` | A response was already recorded for the participant |
| `422` | Invalid covariates, or a request that does not match the schema |
| `400` | `POST /train` has nothing to train on |
| `503` | No model is loaded, or the service is not initialized; `/health` when not ready |

## The treatment object

`/assign`, `/assign-treatment/{participant_id}` and `/get-treatment/{participant_id}`
return:

```json
{
  "participant_id": "user-001",
  "treatment": "control",
  "model_version": "v20260929T120000123456"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | string | As submitted |
| `treatment` | string | The stored assignment label: an arm label, or `"A,B"` for models that assign pairs (`double_thompson_sampling`) |
| `model_version` | string or null | `/assign`: the version currently loaded. The lookup endpoints: the version stored with the participant's assignment |

Model versions have the form `vYYYYMMDDTHHMMSSffffff` (UTC).

---

## POST `/assign`

Validate the covariates, assign a treatment and store it, in one call.

**Request:**

```json
{
  "participant_id": "user-001",
  "covariates": {"age": 32, "country": "DE"}
}
```

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | string | Unique participant identifier |
| `covariates` | object | Covariate name → value, validated against the config's [`covariates`](config-schema.md#covariates) |

**Response** (`200 OK`): the [treatment object](#the-treatment-object).

A participant that already has a treatment gets the stored treatment back;
the model is not consulted again and nothing is updated. A request for a
participant whose background assignment is still running waits for that
assignment and returns its result.

| Status | Condition |
|--------|-----------|
| `422` | A covariate is missing, out of bounds, not in `values`, of the wrong kind or non-finite (`detail` names it), or the body is malformed |
| `503` | No model is loaded |

---

## POST `/submit-covariates`

Start assigning a participant in the background and return immediately.
Retrieve the result with [`GET /assign-treatment/{participant_id}`](#get-assign-treatmentparticipant_id).

**Request:** the same body as [`POST /assign`](#post-assign).

**Response** (`202 Accepted`):

```json
{
  "participant_id": "user-001",
  "status": "accepted"
}
```

`status` is `"accepted"` when a background assignment was started and
`"already_pending"` when one for that participant is already running (no second
one is started).

| Status | Condition |
|--------|-----------|
| `422` | Invalid covariates (checked before anything starts; `detail` names the problem) or a malformed body |

If the background assignment fails later (for example no model is loaded),
the error is kept and returned by the next
`/assign-treatment/{participant_id}` lookup.

---

## GET `/assign-treatment/{participant_id}`

If a background assignment for the participant is running, wait for it; then
return the stored treatment.

| Query parameter | Type | Default | Constraint |
|-----------------|------|---------|------------|
| `timeout` | float (seconds) | `30.0` | `0 < timeout ≤ 300` |

```bash
curl "http://localhost:8000/assign-treatment/user-001?timeout=10"
```

**Response** (`200 OK`): the [treatment object](#the-treatment-object).

| Status | Condition |
|--------|-----------|
| `404` | The participant has no stored treatment and no failed background assignment to report (never submitted, or its failure was already reported) |
| `408` | The background assignment is still running after `timeout` seconds. It keeps running; repeat the request |
| `422` | `timeout` is out of range |
| `503` | The background assignment failed because no model is loaded |
| `500` | The background assignment failed with an unexpected error (for example a database error) |

A background failure is reported to the request waiting on it and to the first lookup
after it; later lookups get `404`.

---

## GET `/get-treatment/{participant_id}`

Return the stored treatment without waiting.

```bash
curl http://localhost:8000/get-treatment/user-001
```

**Response** (`200 OK`): the [treatment object](#the-treatment-object).

| Status | Condition |
|--------|-----------|
| `404` | The participant has no stored treatment (including while a background assignment is still running) |

---

## POST `/submit-response`

Record a participant's response. The server stamps `response_time` with its
own UTC clock; the request cannot set it.

**Request:**

```json
{
  "participant_id": "user-001",
  "response": 1
}
```

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | string | A participant that has a treatment |
| `response` | any JSON value except `null` | The outcome, stored as JSON. Numeric for most models; the winning arm label or `"tie"` for `double_thompson_sampling` |

**Response:** `204 No Content`.

| Status | Condition |
|--------|-----------|
| `404` | The participant does not exist or has no treatment |
| `409` | A response is already recorded for the participant; the first one is kept |
| `422` | `response` or `participant_id` is missing; `response` is `null`; or it is not valid for the model (a finite number for outcome models, one of the pair or `"tie"` for `double_thompson_sampling`) or the config's [`outcome`](config-schema.md#outcome) block |

Recording a response does not update the model; see
[`updates`](config-schema.md#updates) for when updates run.

---

## POST `/train`

Rebuild the model from all data, record it as a new version and switch to it.
Runs under the same lock as the automatic updates, so it waits for an update
in progress. Assignments continue meanwhile.

**Request:** no body.

**Response** (`200 OK`):

```json
{
  "version": "v20260929T130000654321"
}
```

| Status | Condition |
|--------|-----------|
| `400` | The model learns from outcomes and no response has been recorded (`"No training data available"`) |

For `fixed_probability`, the new version is a fresh copy of the model. For
`bwd`, the new version replays every stored assignment.

---

## GET `/health`

Readiness check.

**Response** (`200 OK`) when the database answers a trivial query and a model
is loaded:

```json
{
  "status": "healthy",
  "model_version": "v20260929T120000123456",
  "database": true,
  "ready": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | `"healthy"` or `"degraded"` |
| `model_version` | string or null | The loaded version |
| `database` | bool | The database answered `SELECT 1` |
| `ready` | bool | A model version is loaded |

Otherwise the status is `503 Service Unavailable` and the same object, with
`"status": "degraded"`, is returned under `detail`:

```json
{
  "detail": {"status": "degraded", "model_version": null, "database": true, "ready": false}
}
```

---

## GET `/schema`

The loaded experiment config as JSON, with every default filled in
(`ExperimentConfig.model_dump(mode="json")`), for example
`"features": {}`, `"output": null`, `"outcome": null`, `"balancer": null`
and `"updates": {"incremental_every": 50, "retrain_every": 500}` when those
blocks were omitted.

---

## GET `/metrics`

In-process metrics since the runner started. They are not persisted and are
per process.

```json
{
  "assignments_total": 5,
  "responses_total": 1,
  "training_runs_total": 2,
  "current_model_version": "v20260929T130000654321",
  "assignment_latency": {"count": 5, "total": 0.006018, "min": 0.000193, "max": 0.003676, "mean": 0.001204},
  "training_duration": {"count": 2, "total": 0.002991, "min": 0.000908, "max": 0.002083, "mean": 0.001496}
}
```

| Field | Description |
|-------|-------------|
| `assignments_total` | Successful calls to the assignment service (`/assign` and background assignments), including ones that returned an existing treatment; failed ones (for example invalid covariates) are not counted |
| `responses_total` | Responses recorded successfully |
| `training_runs_total` | Completed model updates: `POST /train`, automatic full rebuilds and incremental updates; failed ones are not counted |
| `current_model_version` | The loaded version as of startup, the last successful assignment or the last update (a reload by the refresh loop shows up at the next assignment) |
| `assignment_latency` | Seconds per successful assignment: `count`, `total`, `min`, `max`, `mean` (`null` while `count` is 0) |
| `training_duration` | Seconds per completed update, same fields |
