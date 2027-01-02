# REST API

The runner (`runner/src/runner/main.py`) exposes these endpoints. Request and
response bodies are JSON. Every response carries an `X-Request-ID` header: the
value sent by the client in that header, or a generated 16-character id.

| Method | Path | Success | Description |
|--------|------|---------|-------------|
| POST | [`/assign`](#post-assign) | `200` | Assign a participant and return the treatment |
| POST | [`/submit-features`](#post-submit-features) | `202` | Start an assignment in the background |
| GET | [`/assign-treatment/{participant_id}`](#get-assign-treatmentparticipant_id) | `200` | Wait for a background assignment, then return the treatment |
| GET | [`/get-treatment/{participant_id}`](#get-get-treatmentparticipant_id) | `200` | Look up a stored treatment |
| POST | [`/submit-response`](#post-submit-response) | `204` | Record a participant's response, once |
| POST | [`/submit-observations`](#post-submit-observations) | `200` | Record independently keyed outcomes (observation-stream models) |
| POST | [`/train`](#post-train) | `200` | Rebuild the model from all data and switch to it |
| GET | [`/health`](#get-health) | `200` | Readiness check |
| GET | [`/schema`](#get-schema) | `200` | The experiment config |
| GET | [`/metrics`](#get-metrics) | `200` | In-process counters and timings |

## Authentication

Authentication is off unless the runner is started with
[`RUNNER_API_KEYS_FILE`](environment-variables.md#runner_api_keys_file). With it
set, every endpoint except `GET /health` requires an `X-API-Key` header equal
to one of the keys in that file:

```bash
curl -H "X-API-Key: $RUNNER_API_KEY" http://localhost:8000/schema
```

A missing or wrong key returns `401` with code `unauthorized` and a
`WWW-Authenticate: ApiKey` header. The key is checked before the request's
fields are validated, so an unauthenticated request with an invalid body gets
`401`, not `422`; a body that is not JSON at all is rejected with `422`
`invalid_request` first.
`/docs`, `/redoc` and `/openapi.json` never need a key. See
[API keys](../use/deployment.md#api-keys).

## Errors

Every error the endpoints return has the body

```json
{"detail": "Participant 'user-001' already has a response", "code": "response_conflict"}
```

`code` is stable and is what a client should branch on; `detail` is a message
for people and may change. Each code has one HTTP status, and each endpoint
declares the codes it can return in the OpenAPI schema (`/openapi.json`,
browsable at `/docs`), which is the authoritative contract.

| Code | Status | Meaning |
|------|--------|---------|
| `unauthorized` | `401` | API keys are configured and the request has no valid `X-API-Key` header (every endpoint except `/health`) |
| `invalid_request` | `422` | The body, path or query does not match the endpoint's schema (a missing field, a wrong type, an unknown field in a `fallback_assignment`, `timeout` out of range). `detail` is FastAPI's list of validation errors |
| `invalid_features` | `422` | A raw feature is missing or invalid for the config's `raw_features` |
| `invalid_response` | `422` | A response is `null` or not valid for the model or the config's `outcome` block |
| `invalid_observation` | `422` | An observation id is repeated or not in the participant's assignment, or an outcome is invalid |
| `invalid_fallback` | `422` | A fallback assignment is not a valid uniform draw for the model |
| `unsupported_for_model` | `422` | The experiment's model does not take this kind of submission: a response for an observation-stream model, observations for any other model, or a fallback the model (or its current stage) does not accept |
| `participant_not_assigned` | `404` | The participant has no treatment |
| `response_conflict` | `409` | A different response is already recorded for the participant; the first one is kept |
| `fallback_conflict` | `409` | A fallback assignment conflicts with the participant's stored assignment |
| `assignment_pending` | `408` | A background assignment is still running after `timeout` seconds |
| `training_failed` | `400` | `POST /train` has nothing to train on |
| `service_unavailable` | `503` | No model is loaded, or the service is not initialized; `/health` when not ready |

An unexpected failure (for example a database error) is a `500` without a
code.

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
| `treatment` | string | The stored assignment label: an arm label, `"A,B"` for models that assign pairs (`double_thompson_sampling`), or a JSON batch payload for `bt_set_disagreement` and `pairwise_rank_then_evaluate` (see [BT Set-Disagreement](../use/models/bt-set-disagreement.md)) |
| `model_version` | string or null | The version stored with the participant's assignment (for a participant assigned earlier, the version that assigned them); `null` for a [uniform fallback](#uniform-fallback-assignments) |

Model versions have the form `vYYYYMMDDTHHMMSSffffff` (UTC).

---

## POST `/assign`

Validate the raw features, assign a treatment and store it, in one call.

**Request:**

```json
{
  "participant_id": "user-001",
  "features": {"age": 32, "country": "DE"}
}
```

| Field | Type | Description |
|-------|------|-------------|
| `participant_id` | string | Unique participant identifier |
| `features` | object | Raw feature name → value, validated against the config's [`raw_features`](config-schema.md#raw-features) |

**Response** (`200 OK`): the [treatment object](#the-treatment-object).

A participant that already has a treatment gets the stored treatment back;
the model is not consulted again and nothing is updated. A request for a
participant whose background assignment is still running waits for that
assignment and returns its result.

| Status | Condition |
|--------|-----------|
| `422` | A raw feature is missing, out of bounds, not in `values`, of the wrong kind or non-finite (`detail` names it), or the body is malformed |
| `503` | No model is loaded |

---

## POST `/submit-features`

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
| `422` | Invalid raw features (checked before anything starts; `detail` names the problem) or a malformed body |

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

A response is written once. Resubmitting the stored response is a no-op
(`204`, and `response_time` is unchanged), so a client can retry safely; a
different one is refused and the first is kept.

The observation-stream models (`bt_set_disagreement`,
`pairwise_rank_then_evaluate`) take no participant-level response: every
outcome, a full batch included, goes to
[`POST /submit-observations`](#post-submit-observations), and this endpoint
answers `422` `unsupported_for_model`.

| Status | Code | Condition |
|--------|------|-----------|
| `404` | `participant_not_assigned` | The participant does not exist or has no treatment |
| `409` | `response_conflict` | A different response is already recorded for the participant |
| `422` | `invalid_request` | `response` or `participant_id` is missing |
| `422` | `invalid_response` | `response` is `null`, or not valid for the model (a finite number for outcome models, one of the pair or `"tie"` for `double_thompson_sampling`) or the config's [`outcome`](config-schema.md#outcome) block |
| `422` | `unsupported_for_model` | The model is an observation-stream model |

Recording a response does not update the model in `polling` mode; see
[`updates`](config-schema.md#updates) for when updates run. In
`response_barrier` mode the update that the response makes due is made and
loaded before the request returns.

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

| Status | Code | Condition |
|--------|------|-----------|
| `404` | `participant_not_assigned` | The participant does not exist or has no treatment |
| `409` | `fallback_conflict` | `fallback_assignment` conflicts with the stored assignment |
| `422` | `invalid_request` | A field is missing, `observations` is empty, or `fallback_assignment` is malformed |
| `422` | `invalid_observation` | An id is repeated or not in the assignment, or an outcome is invalid |
| `422` | `invalid_fallback` | `fallback_assignment` is not a valid uniform draw |
| `422` | `unsupported_for_model` | The model does not take observations, or does not accept a fallback (now) |

In `response_barrier` mode the update that the observations make due is made
and loaded before the request returns (see [`updates`](config-schema.md#updates)).

### Uniform fallback assignments

A client of a pair-batch model (`bt_set_disagreement`, or
`pairwise_rank_then_evaluate` during selection) that could not obtain an
assignment may draw its own batch: `batch_size` distinct pairs, uniformly
without replacement over all pairs. It sends the batch with the outcomes:

```json
{
  "participant_id": "user-002",
  "observations": [
    {"observation_id": "pair:1:2", "response": 1},
    {"observation_id": "pair:3:5", "response": 0}
  ],
  "fallback_assignment": {
    "method": "browser_uniform_fallback",
    "treatment": {
      "schema": "designate.bt_set_disagreement.batch.v1",
      "pair_ids": ["pair:1:2", "pair:3:5", "pair:2:6"],
      "nominal_probabilities": [0.0667, 0.0667, 0.0667],
      "conditional_probabilities": [0.0667, 0.0714, 0.0769]
    }
  }
}
```

(The probabilities are rounded here; send them at full precision.)

| Field | Type | Description |
|-------|------|-------------|
| `method` | `"browser_uniform_fallback"` | The only fallback method |
| `treatment.schema` | `"designate.bt_set_disagreement.batch.v1"` | The batch format |
| `treatment.pair_ids` | list of strings, at least one | The pairs, in display order |
| `treatment.nominal_probabilities` | list of numbers | Aligned with `pair_ids` |
| `treatment.conditional_probabilities` | list of numbers | Aligned with `pair_ids` |

`treatment` is the same object that `/assign` returns JSON-encoded in its
`treatment` string. Unknown fields, a different `schema` and vectors that are
not aligned are `invalid_request`.

The server registers the batch before it validates the outcomes against it.
It is accepted only if every pair is known and the reported probabilities are
exactly uniform: nominal `1 / n_pairs` in every slot and conditional
`1 / (n_pairs - slot)` in slot `slot = 0, 1, …` (otherwise
`invalid_fallback`). The participant is stored with no model version,
`"assignment_method": "browser_uniform_fallback"` in `raw_data` and the
uniform distribution as `assignment_probs`.

Resending the same batch is a no-op. An assignment made by the service is
replaced only while it has no observation (its result was lost in transit),
and the raw features stored with it are kept;
otherwise, and for a different fallback batch, the request fails with
`fallback_conflict`. Models that take no fallback, and
`pairwise_rank_then_evaluate` after its ranking is frozen, reject it with
`unsupported_for_model`.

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
  "detail": {"status": "degraded", "model_version": null, "database": true, "ready": false},
  "code": "service_unavailable"
}
```

---

## GET `/schema`

The loaded experiment config as JSON, with every default filled in
(`ExperimentConfig.model_dump(mode="json")`). The input schema is under
`"raw_features"`; omitted blocks appear with their defaults, for example
`"transforms": {}`, `"output": null`, `"outcome": null`, `"balancer": null`
and `"updates": {"incremental_every": 50, "retrain_every": 500}`.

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
| `assignments_total` | Successful calls to the assignment service (`/assign` and background assignments), including ones that returned an existing treatment; failed ones (for example invalid raw features) are not counted |
| `responses_total` | Responses recorded successfully (retries of a stored response are not counted) |
| `observations_total` | Observations created or revised by `POST /submit-observations` |
| `training_runs_total` | Completed model updates: `POST /train`, automatic full rebuilds and incremental updates; failed ones are not counted |
| `current_model_version` | The loaded version as of startup, the last successful assignment or the last update (a reload by the refresh loop shows up at the next assignment) |
| `assignment_latency` | Seconds per successful assignment: `count`, `total`, `min`, `max`, `mean` (`null` while `count` is 0) |
| `training_duration` | Seconds per completed update, same fields |
