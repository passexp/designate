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
| POST | [`/submit-observations`](#post-submit-observations) | `200` | Record independently keyed outcomes (observation-stream models) |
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
| `409` | A different response was already recorded for the participant, or a fallback assignment conflicts with the stored one |
| `422` | Invalid covariates, responses or observations, or a request that does not match the schema |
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
| `treatment` | string | The stored assignment label: an arm label, `"A,B"` for models that assign pairs (`double_thompson_sampling`), or a JSON batch payload for `bt_set_disagreement` and `pairwise_rank_then_evaluate` (see [BT Set-Disagreement](../guides/models/bt-set-disagreement.md)) |
| `model_version` | string or null | The version stored with the participant's assignment (for a participant assigned earlier, the version that assigned them); `null` for a [uniform fallback](#uniform-fallback-assignments) |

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
| `response` | any JSON value except `null` | The outcome, stored as JSON. Numeric for most models; the winning arm label or `"tie"` for `double_thompson_sampling`; the aligned vector of pair outcomes (e.g. `[1, 0, 1]`) for `bt_set_disagreement` and `pairwise_rank_then_evaluate` |
| `fallback_assignment` | object, optional | A [uniform fallback](#uniform-fallback-assignments) to register before the response |

**Response:** `204 No Content`.

Resubmitting the stored response is a no-op (`204`, and `response_time` is
unchanged), so a client can retry safely. For an observation-stream model the
complete response is split into its observations and stored as with
[`POST /submit-observations`](#post-submit-observations); a different vector
revises them and replaces the stored complete response.

| Status | Condition |
|--------|-----------|
| `404` | The participant does not exist or has no treatment |
| `409` | A different response is already recorded for the participant (the first one is kept), or `fallback_assignment` conflicts with the stored assignment |
| `422` | `response` or `participant_id` is missing; `response` is `null`; or it is not valid for the model (a finite number for outcome models, one of the pair or `"tie"` for `double_thompson_sampling`, a vector of `0`/`1` with one entry per assigned pair for the pair-batch models) or the config's [`outcome`](config-schema.md#outcome) block; or `fallback_assignment` is invalid |

Recording a response does not update the model in `polling` mode; see
[`updates`](config-schema.md#updates) for when updates run. In
`response_barrier` mode the update that the response makes due is made and
loaded before the request returns.

### Uniform fallback assignments

A client of a pair-batch model (`bt_set_disagreement`, or
`pairwise_rank_then_evaluate` during selection) that could not obtain an
assignment may draw its own batch: `batch_size` distinct pairs, uniformly
without replacement over all pairs. It sends the batch with the outcomes, on
`POST /submit-response` or `POST /submit-observations`:

```json
{
  "participant_id": "user-002",
  "response": [1, 0, 1],
  "fallback_assignment": {
    "method": "browser_uniform_fallback",
    "treatment": "{\"conditional_probabilities\":[0.0667,0.0714,0.0769],\"nominal_probabilities\":[0.0667,0.0667,0.0667],\"pair_ids\":[\"pair:1:2\",\"pair:3:5\",\"pair:2:6\"],\"schema\":\"designate.bt_set_disagreement.batch.v1\"}"
  }
}
```

The server registers the batch before it validates the outcomes against it.
It is accepted only if every pair is known and the reported probabilities are
exactly uniform: nominal `1 / n_pairs` in every slot and conditional
`1 / (n_pairs - slot)` in slot `slot = 0, 1, …`. The participant is stored
with no model version, `raw_data` `{"assignment_method":
"browser_uniform_fallback"}` and the uniform distribution as
`assignment_probs`.

Resending the same batch is a no-op. An assignment made by the service is
replaced only while it has no response or observation (its result was lost in
transit); otherwise, and for a different fallback batch, the request fails
with `409`. Models that take no fallback, and `pairwise_rank_then_evaluate`
after its ranking is frozen, reject it with `422`.

---

## POST `/submit-observations`

Record one or more independently keyed outcomes for a model that takes them
(`bt_set_disagreement`, `pairwise_rank_then_evaluate`: one observation per
pair, keyed by its pair id, with outcome `1` if the first item of the pair
won and `0` if the second did).

**Request:**

```json
{
  "participant_id": "user-001",
  "observations": [
    {"observation_id": "pair:1:4", "response": 1},
    {"observation_id": "pair:2:3", "response": 0}
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | string | A participant that has a treatment |
| `observations` | list | At least one `{observation_id, response}`; ids unique within the request |
| `fallback_assignment` | object, optional | A [uniform fallback](#uniform-fallback-assignments) to register first |

The participant's stored treatment is authoritative: every id must belong to
it. The whole request is validated before anything is stored, then stored in
one transaction. An observation is keyed by `(participant_id,
observation_id)`; the server stamps the time it is first stored. Resending
the stored value is a no-op; a different value replaces it but keeps its
original time, so a revision does not count toward the update thresholds
again.

**Response** (`200 OK`):

```json
{
  "participant_id": "user-001",
  "created": 2,
  "updated": 0,
  "unchanged": 0
}
```

| Status | Condition |
|--------|-----------|
| `404` | The participant does not exist or has no treatment |
| `409` | `fallback_assignment` conflicts with the stored assignment |
| `422` | The model does not take observations; an id is repeated or not in the assignment; an outcome is invalid; or `fallback_assignment` is invalid |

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
  "observations_total": 0,
  "training_runs_total": 2,
  "current_model_version": "v20260929T130000654321",
  "assignment_latency": {"count": 5, "total": 0.006018, "min": 0.000193, "max": 0.003676, "mean": 0.001204},
  "training_duration": {"count": 2, "total": 0.002991, "min": 0.000908, "max": 0.002083, "mean": 0.001496}
}
```

| Field | Description |
|-------|-------------|
| `assignments_total` | Successful calls to the assignment service (`/assign` and background assignments), including ones that returned an existing treatment; failed ones (for example invalid covariates) are not counted |
| `responses_total` | Responses recorded successfully (retries of a stored response are not counted) |
| `observations_total` | Observations created or revised by `POST /submit-observations` |
| `training_runs_total` | Completed model updates: `POST /train`, automatic full rebuilds and incremental updates; failed ones are not counted |
| `current_model_version` | The loaded version as of startup, the last successful assignment or the last update (a reload by the refresh loop shows up at the next assignment) |
| `assignment_latency` | Seconds per successful assignment: `count`, `total`, `min`, `max`, `mean` (`null` while `count` is 0) |
| `training_duration` | Seconds per completed update, same fields |
