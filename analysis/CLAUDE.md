# designate-analysis

Post-hoc analysis of designate experiments: connects to an experiment's database
and model storage, loads participants and model versions, reconstructs the
preprocessor stored with a version, replicates the logged assignments exactly,
replays the design under the sharp null, and (with DoltgreSQL) queries the
database as of any model version.

## Key Imports

```python
from analysis.data import (
    connect_db, connect_storage, load_participants, load_model, load_preprocessor,
    list_versions, ParticipantData,
)
from analysis.replay import (
    Schedule, simulate, replicate, replay, ReplicationResult, ReplicationReport, ReplayResult,
)
from designate.services import experiment_seed
from analysis.snapshots import load_participants_at, load_state_timeline, diff_between_versions
from analysis.environ import session_info
from analysis.plots import plot_state_timeline
```

## Signatures

- `connect_db(url)` — same URLs as `designate.db.connect_db` (`sqlite:///rel.db`, `sqlite:////abs.db`, `postgresql://…`, `dolt://…`); `connect_storage(path)` → `FilesystemStorage`.
- `load_participants(db, extra_columns=None) -> ParticipantData` — assigned participants in assignment order; fields `raw_features` (as sent, from `raw_data`), `treatments`, `responses`, `created_at` / `response_time` (aware UTC `datetime`s), `processed` (logged output features, from `processed_data`), `assignment_probs`, `model_version`, `trained_version`; extra columns land in `.extra`; `.to_dataframe()`. Observation-stream models: `.observations` (`ObservationRecord`s in first-recorded order; `.responses` is all `None`), `.observations_to_dataframe()`. `ParticipantData.from_raw_features(raw_features, responses=None)` builds one from plain raw-feature dicts (synthetic data; nothing logged).
- `load_model(db, storage, version=None)` — the latest version by default, via the database's `model_versions` rows.
- `load_preprocessor(config, db, version=None) -> designate.preprocessing.Preprocessor` — restores the feature-graph state stored with the version (`RuntimeError` if none was stored).
- `list_versions(db) -> list[designate.db.ModelVersion]` — oldest first.
- `Schedule.from_db(db, data)` (the versions and `trained_version` stamps production followed) / `Schedule.from_updates(config, data)` (production's `response_barrier` schedule if responses arrive right after assignment: `designate.services.due_update` per response, incl. `final_update_at`, and `update_kind`; for synthetic data; not for observation-stream models).
- `simulate(config, data, schedule, *, seed) -> ReplicationResult` — re-runs production: logged `processed` output features (or a fresh `Preprocessor` for synthetic data), versions built with `designate.services.build_version` and stored/reloaded as production does, assignments keyed by `(seed, participant_id)`, logged responses reused (sharp null). DTS and observation-stream models raise when a simulated treatment differs from the logged one for an outcome they learn from. Observation-stream versions are rebuilt from `data.observations` (`schedule.observations_trained_by`); `uses_assignment_index` models get each participant's position within its version; fallback participants (`assigned_with` `None`) keep their logged treatment.
- `replicate(config, data, schedule, *, seed, rtol=1e-9) -> ReplicationReport` — `seed=experiment_seed(db, storage)`; `.ok`, `.treatment_mismatches`, `.probability_mismatches`; for DTS and observation-stream models a mismatched participant is reported and learned from under its logged treatment.
- `replay(config, data, schedule, *, n_replications=1000, seed=42, statistic=None, n_jobs=1) -> ReplayResult` — sharp-null randomization distribution (seed `seed + r + 1` per replication); `marginal_probs`, `assignment_counts`, `statistics`; columns are `model.assignment_labels()` (pair labels for DTS).
- `load_participants_at(db, ref, extra_columns=None)`, `load_state_timeline(db, field="treatment", limit=50)`, `diff_between_versions(db, from_ref, to_ref, table="participants")` — `DoltBackend` only.

## Key Paths

- `src/analysis/data.py` — connections, `ParticipantData`, loaders
- `src/analysis/replay.py` — replay engine
- `src/analysis/snapshots.py`, `src/analysis/plots.py` — Dolt time travel and its plot
- `src/analysis/environ.py` — `session_info` (package/DB versions)
- `notebooks/` — getting-started notebook
- `tests/` — test suite

## Dependencies

designate-core, onorm, pandas, numpy, jupyterlab; `[plotting]` adds matplotlib.
