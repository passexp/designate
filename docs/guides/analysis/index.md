# Analysis

The analysis package provides a JupyterLab-based environment for post-hoc
analysis of designate experiments. It connects to an experiment's database and
model storage, loads participant data into pandas DataFrames, replicates the
logged assignments exactly, and replays the design under the sharp null for
randomization inference.

## Install

=== "Workspace (Recommended)"

    Clone the repository and sync all packages together. This ensures
    cross-package version compatibility between designate-core, onorm, and
    analysis.

    ```bash
    git clone https://github.com/passexp/designate.git
    cd designate
    uv sync --all-packages
    ```

=== "pip"

    ```bash
    pip install designate-analysis
    ```

=== "uv"

    ```bash
    uv add designate-analysis
    ```

For plotting support (matplotlib, seaborn):

```bash
pip install designate-analysis[plotting]
```

## Quick Example

```python
import os
from analysis.data import connect_db, connect_storage, load_model, load_participants
from analysis.replay import Schedule, replay, replicate
from designate.config import load_config
from designate.services import experiment_seed

# Connect to experiment infrastructure (set DATABASE_URL and STORAGE_PATH in env)
db = connect_db(os.environ["DATABASE_URL"])
storage = connect_storage(os.environ["STORAGE_PATH"])

# Load data
participants = load_participants(db)
config = load_config("experiment.yaml")
model = load_model(db, storage)  # latest model version

# Check that production's assignments are reproduced exactly
schedule = Schedule.from_db(db, participants)
report = replicate(config, participants, schedule, seed=experiment_seed(db, storage))
print(report.ok)

# The design's randomization distribution under the sharp null
result = replay(config, participants, schedule, n_replications=1000, seed=42)
print(result.treatment_labels)
print(result.marginal_probs.shape)
```

## Docker Setup

A Docker Compose configuration is included for running JupyterLab alongside a
deployed experiment. It connects to the runner's DoltgreSQL instance and mounts
its model storage volume — no extra infrastructure needed. See
[Deploying the Analysis Environment](../deployment.md#deploying-the-analysis-environment)
for the full setup guide.

## Recording Your Environment

The `analysis.environ` module provides `session_info()`, a reproducibility utility
analogous to R's `sessionInfo()`. It collects Python version, package versions,
database backend info, and OS details into a single snapshot — useful for logging
at the top of analysis notebooks or attaching to reports.

```python
import os
from analysis.data import connect_db
from analysis.environ import session_info

db = connect_db(os.environ["DATABASE_URL"])
info = session_info(db)
print(info)
```

Output:

```
Python 3.12.4 (main, Jun  7 2025, 00:00:00) [GCC 14.2.1]
Platform: Linux-6.12.5-x86_64 (x86_64)
OS: #1 SMP PREEMPT_DYNAMIC ...

Packages:
  designate-core 0.4.0
  onorm 0.3.1
  designate-analysis 0.2.0
  numpy 2.1.0
  pandas 2.2.3

Optional packages:
  matplotlib 3.9.2
  jupyterlab 4.3.0

Database backend: DoltBackend
  dolt: 0.15.0
  postgres: PostgreSQL 15.8
```

The `db` argument is optional — without it, the database section is simply
omitted. The returned `SessionInfo` dataclass exposes every field shown above
plus `to_dict()` for a JSON-serializable version.

## Next Steps

- [Data Extraction & Replay](data-and-replay.md) — connecting to databases,
  loading participants, model versions, models and preprocessor state, exact replication and
  sharp-null replay
- [Time-Travel Snapshots](time-travel.md) — querying historical database states,
  tracking experiment evolution over Dolt commits, and visualizing it
- [Deployment](../deployment.md#deploying-the-analysis-environment) — running
  JupyterLab alongside a deployed experiment
