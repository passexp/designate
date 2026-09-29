# designate-analysis

Post-hoc analysis of designate experiments: connects to an experiment's database
and model storage, loads participants and model versions, reconstructs the
preprocessor stored with a version, runs Monte Carlo replays of the assignment
process, and (with DoltgreSQL) queries the database as of any model version.

## Key Imports

```python
from analysis.data import (
    connect_db, connect_storage, load_participants, load_model, load_preprocessor,
    list_versions, ParticipantData,
)
from analysis.replay import replay, run_replication, ReplayResult, ReplicationResult
from analysis.snapshots import load_participants_at, load_state_timeline, diff_between_versions
from analysis.environ import session_info
from analysis.plots import plot_state_timeline
```

## Signatures

- `connect_db(url)` — same URLs as `designate.db.connect_db` (`sqlite:///rel.db`, `sqlite:////abs.db`, `postgresql://…`, `dolt://…`); `connect_storage(path)` → `FilesystemStorage`.
- `load_participants(db, extra_columns=None) -> ParticipantData` — assignment order; `created_at` / `response_time` are aware UTC `datetime`s; extra columns (e.g. `processed_data`, `assignment_probs`, `model_version`, `trained_version`) land in `.extra`; `.to_dataframe()`.
- `load_model(db, storage, version=None)` — the latest version by default, via the database's `model_versions` rows.
- `load_preprocessor(config, db, version=None) -> designate.preprocessing.Preprocessor` — restores the feature-graph state stored with the version (`RuntimeError` if none was stored).
- `list_versions(db) -> list[designate.db.ModelVersion]` — oldest first.
- `run_replication(config, participants, seed=42, order=None)` / `replay(config, participants, n_replications=1000, seed=42, shuffle=True, n_jobs=1)` — use `build_model` and a fresh `Preprocessor`; outcome models must be `IncrementalModel` (fed each response right after its assignment); result columns are `model.assignment_labels()` (pair labels for DTS).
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
