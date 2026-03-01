# Analysis

The analysis package provides a JupyterLab-based environment for post-hoc
analysis of designate experiments. It connects to an experiment's database and
model storage, loads participant data into pandas DataFrames, and runs Monte
Carlo replays to estimate marginal treatment probabilities.

## Install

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
from analysis.data import connect_db, connect_storage, load_participants
from analysis.replay import replay
from designate.config import load_config

# Connect to experiment infrastructure
db = connect_db("postgresql://designate:secret@localhost:5432/designate")
storage = connect_storage("/data/model_storage")

# Load data
participants = load_participants(db)
config = load_config("experiment.yaml")

# Estimate marginal treatment probabilities via Monte Carlo replay
result = replay(
    config=config,
    participants=participants["raw_data"].tolist(),
    n_replications=1000,
    shuffle=True,
    seed=42,
)

print(result.treatment_labels)
print(result.marginal_probs.shape)
```

## Docker Setup

A Docker Compose configuration is included for running JupyterLab alongside a
deployed experiment. It connects to the runner's PostgreSQL instance and mounts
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
- [Deployment](deployment.md) — running JupyterLab alongside a deployed
  experiment
