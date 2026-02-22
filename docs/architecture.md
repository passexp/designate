# Architecture

Designate is a uv workspace of four packages that together provide online adaptive experimental design.

## Workspace Structure

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization
├── bwd/                      # PyPI: bwd — Balancing Walk Design
├── runner/                   # FastAPI deployment app (not published)
└── pyproject.toml            # Workspace config
```

**Dependency graph:**

```
runner → designate-core → onorm
                        → bwd
```

The runner depends on designate-core, which depends on both onorm and bwd. The three library packages (designate-core, onorm, bwd) are independently installable from PyPI.

## Data Flow

```mermaid
graph LR
    A[Participant covariates] -->|POST /submit-covariates| B[Runner API]
    B --> C[onorm: normalize]
    C --> D[bwd: assign treatment]
    D --> E[designate-core: persist]
    E --> F[Database]
    E --> G[Storage]
```

1. **Covariates arrive** via the runner's `/submit-covariates` endpoint as a JSON dict
2. **onorm normalizes** them incrementally — each normalizer maintains running statistics (mean/variance, min/max, quantile digests) with constant memory
3. **bwd assigns treatment** using the Balancing Walk Design algorithm, which maintains covariate balance across treatment arms
4. **designate-core persists** the assignment (participant record, model version, treatment probabilities) to the database and manages model artifacts in storage

## Model Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Created: Seed from config
    Created --> Active: Load into AssignmentService
    Active --> Active: Assign participants
    Active --> Training: MonitorService triggers retrain
    Training --> Checkpointed: ModelUpdateService saves new version
    Checkpointed --> Active: AssignmentService refreshes
```

1. **Create** — On startup, if no model exists in storage, the runner seeds one from the experiment config (model type + hyperparameters)
2. **Assign** — `AssignmentService` loads the latest model version and uses it to compute treatment probabilities for each incoming participant
3. **Monitor** — `MonitorService` polls the database to check if enough new responses have accumulated (controlled by `batch_size` and `retrain_threshold`)
4. **Retrain** — `ModelUpdateService` pulls training data from the database, fits the model, and saves a new version to storage
5. **Refresh** — `AssignmentService` periodically checks storage for newer model versions and hot-swaps them in

All model state is JSON-serializable. Models are stored as envelope-wrapped JSON blobs with format versioning, enabling inspection without full deserialization.

## Pluggable Model System

Models implement the `BaseModel` interface:

```python
class BaseModel(ABC):
    def train(self, covariates, treatments, responses=None, **kw): ...
    def compute_treatment_probs(self, processed_covariates) -> dict[str, float]: ...
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, data) -> BaseModel: ...
```

Built-in models:

| Model | Registry Key | Description |
|-------|-------------|-------------|
| `FixedProbabilityModel` | `fixed_probability` | Static treatment probabilities (e.g. 50/50) |
| `ThompsonSamplingModel` | `thompson_sampling` | Bayesian bandit with Beta-Bernoulli posteriors |
| `DoubleThompsonSamplingModel` | `double_thompson_sampling` | Dueling bandits variant of Thompson sampling |
| `BWDModel` | `bwd` | Covariate-adaptive assignment via Balancing Walk Design |

Custom models can be registered via `register_model("name", MyModelClass)`.

## Services

The three core services in designate-core orchestrate the assignment pipeline:

- **`AssignmentService`** — Loads the current model, preprocesses incoming covariates (validation, normalization via onorm, encoding), computes treatment probabilities, samples a treatment, and persists the result
- **`MonitorService`** — Periodically checks whether enough responses have been collected to trigger a batch update or full retrain
- **`ModelUpdateService`** — Performs the actual model training: queries historical data from the database, fits the model, serializes it, and saves to storage with a versioned key

## Storage and Database

**Storage backends** persist model artifacts (serialized model blobs):

- `FilesystemStorage` — Writes model versions as files to a directory
- `MemoryStorage` — In-memory dict for testing

**Database backends** persist participant records and checkpoints:

- `SQLiteBackend` — Thread-safe via per-thread connections; stores JSON as TEXT, timestamps as ISO strings
- `PostgresBackend` — Uses psycopg v3; JSONB columns, native TIMESTAMPTZ, autocommit mode

Both backends share a common `DatabaseBackend` base class with a `Dialect` system that abstracts differences in placeholders (`?` vs `%s`), JSON handling (TEXT vs JSONB), and datetime serialization.

## Key Design Decisions

- **Online algorithms only** — Normalizers and balancers never store raw data, maintaining constant memory regardless of participant count
- **JSON-serializable state** — All model, normalizer, and balancer state serializes to JSON for storage and versioning
- **UTC timestamps** — All timestamps are UTC; version boundaries use `response_time < version_time` to partition training data
- **Envelope serialization** — Models are wrapped in a versioned envelope format that supports both JSON and binary (joblib) payloads
- **Thread pool for sync services** — The runner wraps synchronous designate-core services in a `ThreadPoolExecutor` to avoid blocking the async FastAPI event loop
