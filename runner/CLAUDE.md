# designate-runner

FastAPI app that serves one experiment. At startup it reads its environment
(`RuntimeConfig.from_env`: `DESIGNATE_CONFIG` required; `DATABASE_URL`,
`STORAGE_PATH`, `MONITOR_POLL_INTERVAL`, `MODEL_REFRESH_INTERVAL`,
`MAX_WORKERS` (≥ 4), `LOG_LEVEL`, `DESIGNATE_PLUGINS`, `RUNNER_API_KEYS_FILE`,
`SECRETS_RELOAD_INTERVAL`; `CORS_ALLOWED_ORIGINS` is read at import), imports the plugin modules, loads and validates the experiment config, connects
the database (`designate.db.connect_db`) and `FilesystemStorage`, and starts an
`AsyncOrchestrator`. The orchestrator records the initial model if none exists,
loads the latest version, runs assignments and model updates in a thread pool,
and runs two background loops: the monitor loop (`MonitorService` thresholds
from the config's `updates:` block → full or incremental update) and the refresh
loop (loads newer versions recorded by other processes). On shutdown it saves
the preprocessor state.

Endpoints: `POST /assign`, `POST /submit-features` (202; body
`{participant_id, features}`, as for `/assign`; invalid raw features → 422 `invalid_features`),
`GET /assign-treatment/{id}`, `GET /get-treatment/{id}`,
`POST /submit-response` (204; write-once; server stamps `response_time`; identical
retries are no-ops; 422 for observation-stream models), `POST /submit-observations`
(observation-stream models only; keyed upsert; optional typed `fallback_assignment`),
`POST /train`, `GET /health` (503 unless the DB answers and a model is loaded),
`GET /schema`, `GET /metrics`. Every error is `{"detail", "code"}` with a stable
`ErrorCode` (`runner/errors.py`; one status per code, declared per route). With
`RUNNER_API_KEYS_FILE` set, every route but `/health` depends on `runner.auth.require_api_key`
(`X-API-Key` header; missing or wrong → 401 `unauthorized`), which compares against
`app.state.api_keys` in memory; a lifespan task re-reads the file every
`SECRETS_RELOAD_INTERVAL` seconds (an invalid file keeps the current keys). Invalid
input → 422, unknown participant → 404, a different second response or conflicting
`fallback_assignment` → 409, no model → 503, background assignment still running → 408.
`tests/openapi_contract.json` pins the OpenAPI schema; regenerate it deliberately with
`UPDATE_OPENAPI_CONTRACT=1 uv run pytest runner/tests/test_contract.py`. With `updates.mode: response_barrier`
the monitor loop is off; assignments and submissions take the update lock and a
submission makes the due update before returning (a failed update is logged and
retried by the next submission).

## Key Imports

```python
from runner.main import app                       # FastAPI app (lifespan builds everything)
from runner.config import RuntimeConfig           # env-var settings
from runner.orchestration import AsyncOrchestrator
from runner.metrics import Metrics                # in-process counters for GET /metrics
from runner.middleware import RequestLoggingMiddleware  # X-Request-ID + request logging
```

## Key Paths

- `src/runner/main.py` — app, lifespan, request/response schemas, endpoints
- `src/runner/errors.py` — `ErrorCode`, `ErrorResponse`, `ApiError`, `error_responses`
- `src/runner/config.py` — `RuntimeConfig`, `cors_allowed_origins_from_env`
- `src/runner/auth.py` — `require_api_key`, `read_api_keys`, `reload_api_keys` (optional API keys from a file)
- `src/runner/orchestration.py` — `AsyncOrchestrator` (thread pool, `asyncio.Lock` around updates, background assignments)
- `src/runner/metrics.py` — `Metrics`
- `src/runner/middleware.py` — `RequestLoggingMiddleware`
- `Dockerfile`, `docker-compose.yml`, `.env.example` — container image and DoltgreSQL deployment
- `tests/` — test suite

## Design Notes

- Custom models are registered (`designate.models.register_model`) by modules
  listed in `DESIGNATE_PLUGINS`, which the lifespan imports before loading the
  experiment config.
- Requests never read secret files. Secrets that change at runtime (only the API
  key file so far) are re-read by a background task every
  `SECRETS_RELOAD_INTERVAL` seconds (default 900).
- The image runs `uvicorn runner.main:app --host 0.0.0.0 --port 8000`; host and
  port are not environment settings.
