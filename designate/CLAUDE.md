# designate-core

Core library for adaptive experimental design: experiment config schema,
preprocessing (feature graph), assignment models, services, database and storage
backends, and the interactive `Experiment` API.

## Key Imports

```python
from designate import Experiment, DiscreteTreatments, Numeric, Integer, Boolean, Categorical, Vector, Feature
from designate import ThompsonSampling, BWD, FixedProbability, DoubleThompsonSampling, LinearThompsonSampling, TsallisInf
from designate.config import load_config, ExperimentConfig
from designate.preprocessing import Preprocessor, build_graph, features_to_array
from designate.models import (
    BaseModel, StaticModel, AssignmentTimeModel, OutcomeModel, IncrementalModel, CovariateModel, ContextFreeModel,
    ObservationStreamModel, BTSetDisagreementModel, PairwiseRankThenEvaluateModel,
    ModelParams, build_model, register_model, get_model_class, serialize_model, deserialize_model,
    EpsGreedyMixin, EpsGreedyParams, BootstrapTSMixin, BootstrapTSParams, JoblibMixin,
)
from designate.services import AssignmentService, ModelUpdateService, MonitorService, MonitorAction
from designate.services import build_version, due_update, update_kind  # shared with analysis.replay
from designate.db import connect_db, DatabaseBackend, SQLiteBackend, PostgresBackend, DoltBackend
from designate.db import ModelVersion, VersionKind, Predicate, ResponseAlreadyRecordedError, ObservationWrite
from designate.storage import StorageBackend, FilesystemStorage, MemoryStorage
from designate.types import Observation, DiscreteAssignment, PairAssignment
```

`PostgresBackend` and `DoltBackend` are imported lazily and need the
`postgres` / `dolt` extras (psycopg).

## Key Paths

- `src/designate/config/` — `schema.py` (covariates = input schema, `features`/`output` graph, treatments, model, updates; unknown keys rejected), `loader.py` (JSON/YAML)
- `src/designate/preprocessing.py` — `build_graph` (config → `onorm.Graph`, default graph), `Preprocessor` (validate/encode/transform, JSON state)
- `src/designate/models/` — `base.py` (base types, `ModelParams`), `registry.py` (`ModelType`, `register_model`, `build_model`), `mixins.py`, `serialization.py`, one module per built-in model (fixed, Thompson sampling, DTS, BWD, linear TS, Tsallis-INF, BT set-disagreement, pairwise rank-then-evaluate)
- `src/designate/services/` — `assignment.py`, `model_update.py`, `monitor.py`
- `src/designate/db/` — `base.py` (all SQL, `DatabaseBackend`), `sqlite.py`, `postgres.py`, `dolt.py`
- `src/designate/storage/` — model blob storage (filesystem, memory)
- `src/designate/experiment.py` — `Experiment` and the constructor aliases
- `src/designate/types.py` — `Observation`, assignment result types
- `tests/` — test suite

## Design Notes

- The database is the authority for model versions: a version exists iff it has a `model_versions` row (`version, version_time, kind [initial|full|incremental], n_responses, preprocessor`). Storage only holds blobs by version (`save_model`/`load_model`, atomic on the filesystem); a blob without a row is ignored.
- `participants.trained_version` is the first version that used a response; incremental updates consume exactly the responses with `trained_version IS NULL` and stamp them in the same transaction as the version row.
- `ObservationStreamModel`s (the pair-batch models) take independently keyed outcomes stored in `observations` (one row per `(participant_id, observation_id)`, latest value, `recorded_at` = first stored, own `trained_version`). Keyed observations are their only outcome format: `record_response` raises `UnsupportedSubmissionError` and `participants.response` stays `NULL`. They are always rebuilt from the latest snapshot, and thresholds count observations; a revision is never a new unit.
- `updates.mode: response_barrier` and `updates.final_update_at` are config; `uses_assignment_index` models get their position within the loaded version (`db.count_assigned`). `pairwise_rank_then_evaluate` requires `final_update_at == transition_after_observations`.
- Client-drawn uniform fallbacks: a model opts in by overriding `BaseModel.uniform_fallback` (+ `allows_uniform_fallback`, `canonical_treatment`, `uniform_probs`); `AssignmentService.register_uniform_fallback` stores the row with `raw_data["assignment_method"]` (a reserved covariate name for such models) and no model version.
- Timestamps are integer UTC microseconds set by the server clock; JSON columns are TEXT. Old databases are rejected at connect.
- `covariates` only validates/encodes; every learned transformation is a node of the feature graph in `preprocessing.py` (onorm `Graph`). The graph is compiled during config validation. The live preprocessor state belongs to `AssignmentService` and is snapshotted into each version row.
- Models subclass exactly one of `StaticModel`, `AssignmentTimeModel` (implements `assign_treatment` + `absorb`), `OutcomeModel` (`train`), `IncrementalModel` (`_update`) or `ObservationStreamModel` (`train`, `validate_observation`); `CovariateModel` adds `D`. Hyperparameters are a nested `Params(ModelParams)`. `build_model(config)` is the only config → model path (injects labels, `D`, seed). Stored model = JSON of `to_dict()` (`format_version` 2, or 3 for a class with `policy_version` > 1 so 0.1.0 readers refuse it), with the class's `policy_version`; `AssignmentService.load_model` refuses a blob stored under another policy (TS, DTS and Linear TS are policy 2; blobs without the key are policy 1).
- `compute_treatment_probs` is a pure query (RNG may advance). Work that depends only on the version goes in `prepare()` (random draws from `version_rng()`, keyed by `(seed, n_training_samples)`); the cache is dropped when `n_training_samples` changes or `metadata` is replaced. `to_dict` prepares models with `_store_prepared` (and copies the data in and out of blobs) and `AssignmentService.load_model` prepares every loaded version, so requests only read the result. `ContextFreeModel`s (TS, DTS, Tsallis-INF, fixed) precompute their whole probability vector and store it in the version blob; Linear TS precomputes its posterior draws.
- Balancing Walk Design (BWD) is implemented natively (`designate.models.bwd_model`), not as an external dependency.
