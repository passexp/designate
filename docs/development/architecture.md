# Architecture

Designate is a uv workspace of four packages that together provide online adaptive experimental design.

## Workspace Structure

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization
├── runner/                   # FastAPI deployment app (not published)
├── analysis/                 # PyPI: designate-analysis — JupyterLab analysis environment
└── pyproject.toml            # Workspace config
```

**Dependency graph:**

```
runner   → designate-core → onorm
analysis → designate-core → onorm
```

Note: `analysis` also directly imports from `onorm` (e.g., `Pipeline`, `Normalizer` types used in `load_normalizer` return values).

The runner depends on designate-core, which depends on onorm. Balancing Walk Design (BWD) is implemented natively in designate-core — there is no external BWD dependency.

## Data Flow

```mermaid
graph LR
    A[Participant covariates] -->|POST /submit-covariates| B[Runner API]
    B --> C[onorm: normalize]
    C --> D[designate-core: assign treatment]
    D --> E[designate-core: persist]
    E --> F[Database]
    E --> G[Storage]
```

1. **Covariates arrive** via the runner's `/submit-covariates` endpoint as a JSON dict
2. **onorm normalizes** them incrementally — each normalizer maintains running statistics (mean/variance, min/max, quantile digests) with constant memory
3. **designate-core assigns treatment** using its pluggable model system (which includes a native BWD implementation for covariate-adaptive balance)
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
3. **Monitor** — `MonitorService` polls the database to check if enough new responses have accumulated (or independent observations for models that opt into that contract), controlled by `batch_size` and `retrain_threshold`
4. **Retrain** — `ModelUpdateService` pulls training data from the database, fits the model, and saves a new version to storage
5. **Refresh** — `AssignmentService` periodically checks storage for newer model versions and hot-swaps them in

All model state is JSON-serializable. Models are stored as envelope-wrapped JSON blobs with format versioning, enabling inspection without full deserialization.

## Pluggable Model System

Models implement the `BaseModel` interface. See [Choosing a Model](../guides/models/index.md) for details on each built-in model.

| Model | Registry Key | Description |
|-------|-------------|-------------|
| `FixedProbabilityModel` | `fixed_probability` | Static treatment probabilities (e.g. 50/50) |
| `ThompsonSamplingModel` | `thompson_sampling` | Bayesian bandit with Beta-Bernoulli posteriors |
| `DoubleThompsonSamplingModel` | `double_thompson_sampling` | Dueling bandits variant of Thompson sampling |
| `BWDModel` | `bwd` | Covariate-adaptive assignment via Balancing Walk Design |
| `TsallisInfModel` | `tsallis_inf` | Adversarial bandit with Tsallis-1/2 entropy regularization |
| `LinearThompsonSamplingModel` | `linear_thompson_sampling` | Contextual bandit with per-arm Bayesian linear regression |
| `BTSetDisagreementModel` | `bt_set_disagreement` | Batched pairwise ranking with posterior set disagreement |
| `PairwiseRankThenEvaluateModel` | `pairwise_rank_then_evaluate` | Adaptive pairwise selection followed by frozen balanced evaluation |

Custom models can be registered via `register_model(ModelType("name"), MyModelClass)`.

## Services

The three core services in designate-core orchestrate the assignment pipeline:

- **`AssignmentService`** — Loads the current model, preprocesses incoming covariates (validation, normalization via onorm, encoding), computes treatment probabilities, samples a treatment, and persists the result
- **`MonitorService`** — Checks whether enough responses have been collected to trigger a batch update or full retrain (called periodically by the runner's orchestrator)
- **`ModelUpdateService`** — Performs the actual model training: queries historical data from the database, fits the model, serializes it, and saves to storage with a versioned key

## Storage and Database

**Storage backends** persist model artifacts (serialized model blobs):

- `FilesystemStorage` — Writes model versions as files to a directory
- `MemoryStorage` — In-memory dict for testing

**Database backends** persist participant records, optional independently
keyed observations, and checkpoints:

- `SQLiteBackend` — Thread-safe via per-thread connections; stores JSON as TEXT, timestamps as ISO strings
- `PostgresBackend` — Uses psycopg v3; JSONB columns, native TIMESTAMPTZ, autocommit mode
- `DoltBackend` — Extends PostgresBackend for DoltgreSQL with Git-style versioning, time-travel queries, and auto-commit on checkpoint

All backends share a common `DatabaseBackend` base class with a `Dialect`
system that abstracts differences in placeholders (`?` vs `%s`), JSON
handling (TEXT vs JSONB), and datetime serialization. Observation rows are
keyed by `(participant_id, observation_id)` and join back to the authoritative
participant assignment.

## Key Design Decisions

- **Online algorithms only** — Normalizers and models never store raw data, maintaining constant memory regardless of participant count
- **JSON-serializable state** — All model and normalizer state serializes to JSON for storage and versioning
- **UTC timestamps** — All timestamps are UTC; version boundaries use `response_time < version_time` to partition training data
- **Envelope serialization** — Models are wrapped in a versioned envelope format that supports both JSON and binary (joblib) payloads
- **Thread pool for sync services** — The runner wraps synchronous designate-core services in a `ThreadPoolExecutor` to avoid blocking the async FastAPI event loop

## Next Steps

- [Choosing a Model](../guides/models/index.md) — Understand the assignment models and how to pick the right one
- [Custom Models](custom-models.md) — Build your own model using the mixin system
- [Deployment](../guides/deployment.md) — Run Designate in production with Docker and PostgreSQL
