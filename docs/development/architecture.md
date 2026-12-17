# Architecture

Designate is a uv workspace of four packages that together run online
adaptive experiments.

## Workspace Structure

```text
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — config, preprocessing, models, services, db, storage
├── onorm/                    # PyPI: onorm — online transforms and the feature graph (Graph)
├── runner/                   # PyPI: designate-runner — FastAPI deployment app
├── analysis/                 # PyPI: designate-analysis — data extraction, replay, Dolt snapshots
└── pyproject.toml            # Workspace config, shared ruff/ty settings
```

**Dependencies:**

```text
runner   → designate-core → onorm
analysis → designate-core, onorm
```

Balancing Walk Design (BWD) is implemented in designate-core
(`designate.models.bwd_model`); there is no external BWD dependency.

## Data Flow

```mermaid
graph LR
    A[Participant raw features] -->|POST /assign| B[Runner API]
    B --> C[Preprocessor: validate + encode]
    C --> D[onorm Graph: transform + learn]
    D --> E[Model: assign treatment]
    E --> F[(Database: participants)]
    G[Responses] -->|POST /submit-response| F
    K[Keyed observations] -->|POST /submit-observations| L[(Database: observations)]
    L --> H
    F --> H[ModelUpdateService]
    H --> I[(Storage: model blob)]
    H --> J[(Database: model_versions)]
```

1. **Raw features arrive** at `POST /assign` (or `/submit-features`) as a JSON
   object.
2. **The preprocessor validates and encodes** each raw feature against the
   config's input schema (`raw_features`): bounds, category sets, vector length,
   defaults for missing optional values.
3. **The feature graph transforms** the encoded values: an `onorm.Graph`
   compiled from the config's `transforms` / `output`, whose transforms (scaling,
   winsorizing, quantile mapping, whitening, one-hot, hashing) update their
   statistics with every participant in constant memory.
4. **The model assigns** a treatment from the resulting output features, and
   the participant's raw features, output features, treatment, assignment
   probabilities and model version are written to the database.
5. **Responses** are recorded with a server timestamp. An observation-stream
   model instead takes independently keyed observations (one per pair of a
   batch), stored in their own table. Model updates read
   the stored output features and responses, write a new model blob to storage
   and record the version in the database.

## Model Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Initial: ensure_initial_model (no versions yet)
    Initial --> Loaded: AssignmentService.load_model
    Loaded --> Loaded: assign participants
    Loaded --> Updating: MonitorService threshold or POST /train
    Updating --> Recorded: ModelUpdateService writes blob, then version row
    Recorded --> Loaded: load new version
```

1. **Initial** — on startup, if the database has no model versions, the model
   is built from the config at its prior and recorded as kind `initial`.
2. **Assign** — `AssignmentService` loads the latest version and assigns with
   it. The live preprocessor state is restored once from that version and then
   kept in memory.
3. **Monitor** — `MonitorService` compares response counts (observation
   counts, for an observation-stream model) with the config's
   `updates.incremental_every`, `updates.retrain_every` and
   `updates.final_update_at`, in the background or, with
   `updates.mode: response_barrier`, right after each stored response.
4. **Update** — `ModelUpdateService.incremental_update` folds unused
   responses into the latest model; `ModelUpdateService.train` rebuilds from
   all data. Each writes the blob to storage and then, in one database
   transaction, records the `model_versions` row and stamps
   `trained_version` on the responses (or observations) it used for the
   first time.
5. **Refresh** — the runner loads its own new versions immediately and polls
   the database for versions recorded by other processes.

The database is the authority for which versions exist; storage holds blobs by
version name only. Models and the feature graph serialize to JSON (model
`format_version` 3, onorm format `"2"`).

## Model Types

Every model subclasses one base type, which fixes when it learns and how it is
rebuilt; see [Custom Models](custom-models.md#choose-a-base-type).

| Model | `model.type` | Base type | Uses features |
|-------|--------------|-----------|---------------|
| `FixedProbabilityModel` | `fixed_probability` | `StaticModel` | No |
| `ThompsonSamplingModel` | `thompson_sampling` | `IncrementalModel` | No |
| `DoubleThompsonSamplingModel` | `double_thompson_sampling` | `IncrementalModel` | No |
| `BWDModel` | `bwd` | `AssignmentTimeModel` + `FeatureModel` | Yes |
| `TsallisInfModel` | `tsallis_inf` | `IncrementalModel` | No |
| `LinearThompsonSamplingModel` | `linear_thompson_sampling` | `IncrementalModel` + `FeatureModel` | Yes |
| `BTSetDisagreementModel` | `bt_set_disagreement` | `ObservationStreamModel` | No |
| `PairwiseRankThenEvaluateModel` | `pairwise_rank_then_evaluate` | `ObservationStreamModel` | No |

`build_model(config)` is the only path from config to model: it supplies the
treatment labels, the output-feature dimension `D` and the seed. Custom models are
added with `register_model(name, cls)` and selected with `model.type: name`.

## Services

- **`AssignmentService`** — owns the preprocessor and the loaded model;
  validates, transforms, assigns and persists each participant; validates
  and stores responses, keyed observations and client-drawn fallback
  assignments; `predict` computes probabilities without side effects.
- **`MonitorService`** — reports whether an incremental update or a full
  rebuild is due.
- **`ModelUpdateService`** — `ensure_initial_model`, `train`,
  `incremental_update`.

The runner's `AsyncOrchestrator` runs them in a thread pool, polls the
monitor, serializes updates behind an `asyncio.Lock` and exposes them through
FastAPI. The `Experiment` class in designate-core drives the same services
synchronously for notebooks and scripts.

## Storage and Database

- **Database** (`designate.db`) — one `DatabaseBackend` implementation with
  thin SQLite, PostgreSQL and DoltgreSQL backends. Tables `participants` and
  `model_versions`; timestamps are integer UTC microseconds from the server
  clock and JSON is stored as `TEXT`. `DoltBackend` commits after every model
  version, enabling `AS OF` queries per version.
- **Storage** (`designate.storage`) — `FilesystemStorage` (atomic
  `<version>/model.bin` files) and `MemoryStorage`; only
  `save_model` / `load_model`.

Details are in [Internals](internals.md).

## Key Design Decisions

- **Input schema separate from transformations** — `raw_features` only
  validates and encodes; all learned transformations are explicit
  transforms of the feature graph.
- **Constant memory** — transforms and models keep sufficient statistics,
  never participant history.
- **JSON state** — every model and transform serializes to JSON, and restores
  from it.
- **The database decides** — versions exist when their row does; responses
  are applied to the incremental chain exactly once via `trained_version`.
- **Server-side time** — `created_at`, `response_time` and `version_time` are
  set by the server process in UTC; clients cannot supply them.
- **Synchronous core, async runner** — designate-core services are
  synchronous and thread-safe where documented; the runner wraps them in a
  `ThreadPoolExecutor` so the event loop never blocks.

## Next Steps

- [Choose a Model](../use/models/index.md)
- [Custom Models](custom-models.md)
- [Deployment](../use/deployment.md)
