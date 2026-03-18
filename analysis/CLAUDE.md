# designate-analysis

JupyterLab analysis environment for post-hoc experiment analysis. Connects to an experiment's database and model storage, loads participant data into pandas DataFrames, and runs Monte Carlo replays to estimate marginal treatment probabilities.

## Key Imports

```python
from analysis.data import connect_db, connect_storage, load_participants, load_model, load_normalizer
from analysis.replay import replay, run_replication, ReplayResult
from analysis.snapshots import load_participants_at, load_state_timeline, diff_between_versions
from analysis.environ import session_info
from analysis.plots import plot_state_timeline
```

## Key Paths

- `src/analysis/` — data extraction, replay engine, snapshots, environment reporting, plots
- `tests/` — test suite
- `notebooks/` — getting started notebook

## Dependencies

designate-core, onorm, pandas, jupyterlab
