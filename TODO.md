# Architecture Cohesion TODOs

## 1. Centralize database backend factory

Database backend instantiation logic (URL scheme parsing for `dolt://`, `postgresql://`, `sqlite:///`) is duplicated in `runner/src/runner/main.py` and `analysis/src/analysis/data.py`. A shared `connect_db(url) -> DatabaseBackend` factory should live in `designate.db` so both consumers use a single code path. Adding a new backend currently requires updating two places.

## 2. Consolidate normalizer deserialization

Normalizer restoration from serialized state exists in three places: `onorm.Pipeline.from_dict()` (its own class map), `designate.services.assignment._normalizer_from_dict()` (another class map), and `designate.preprocessing` (builder functions). onorm should export a single `normalizer_from_dict(data) -> Normalizer` factory so consumers don't maintain their own class registries. Adding a new normalizer to onorm currently requires updating maps in multiple packages.

## 3. Move monitor thresholds into ExperimentConfig

`batch_size` and `retrain_threshold` are environment variables in runner's `RuntimeConfig`, not part of `ExperimentConfig`. Users can't version-control training thresholds alongside their experiment definition, and different experiments sharing a runner can't have different thresholds. Add an optional `training` or `monitoring` section to `ExperimentConfig`, with environment variables as overrides.

## 4. Extract shared assignment pipeline

`analysis/src/analysis/replay.py`'s `run_replication()` re-implements the same normalize → encode → assign pipeline that `AssignmentService.assign()` performs (~100 lines of duplicated logic). If the assignment pipeline in designate-core changes, the replay engine could silently diverge from production behavior. Extract the core preprocess → normalize → assign pipeline from `AssignmentService` into a pure function that both the service and replay engine can call.

## 5. Clarify model mutation semantics

`BaseModel`'s ABC documents `compute_treatment_probs` as read-only, but `assign_treatment()` mutates state for `ASSIGNMENT_TIME` models like `BWDModel`. The `UpdateSemantics` enum helps, but the distinction between "read-only probability query" and "stateful assignment" could be more explicit in the base class. Document or enforce which methods are pure vs. side-effecting.

## 6. Document service thread-safety contracts

`AssignmentService` uses a `threading.Lock()` internally, `AsyncOrchestrator` uses `asyncio.Lock()` externally, and `MonitorService`/`ModelUpdateService` rely on the caller for concurrency control. The concurrency contract is implicit — someone instantiating services outside the orchestrator wouldn't know which are thread-safe. Document thread-safety guarantees per service class, or make all services explicitly non-thread-safe with the orchestrator owning all locking.
