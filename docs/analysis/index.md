# Analysis

The analysis package provides a JupyterLab-based environment for post-hoc
analysis of designate experiments. It connects to an experiment's database and
model storage, loads participant data into pandas DataFrames, and runs Monte
Carlo replays to estimate marginal treatment probabilities.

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
from analysis.data import connect_db, connect_storage, load_participants
from analysis.replay import replay
from designate.config import load_config

# Connect to experiment infrastructure (set DATABASE_URL in env, e.g. dolt://...)
db = connect_db(os.environ["DATABASE_URL"])
storage = connect_storage("/data/model_storage")

# Load data
participants = load_participants(db)
config = load_config("experiment.yaml")

# Estimate marginal treatment probabilities via Monte Carlo replay
result = replay(
    config=config,
    participants=participants,
    n_replications=1000,
    shuffle=True,
    seed=42,
)

print(result.treatment_labels)
print(result.marginal_probs.shape)
```

## Docker Setup

A Docker Compose configuration is included for running JupyterLab alongside a
deployed experiment. It connects to the runner's DoltgreSQL instance and mounts
its model storage volume — no extra infrastructure needed.

```bash
cd analysis/
cp .env.example .env
docker compose up -d
# Open http://localhost:8888
```

See [Analysis Deployment](deployment.md) for the full setup guide.

## Next Steps

- [Data Extraction](data.md) — connecting to databases, loading participants,
  models, and normalizers
- [Replay Engine](replay.md) — Monte Carlo estimation of marginal treatment
  probabilities
- [Time-Travel Snapshots](snapshots.md) — querying historical database states
  and tracking experiment evolution over Dolt commits
- [Deployment](deployment.md) — running JupyterLab alongside a deployed
  experiment
- [Environment Reporting](environ.md) — `session_info()` for reproducibility
  snapshots (Python, package versions, database info)
- [Plotting Utilities](plots.md) — visualization functions for Dolt time-travel
  analysis
