# designate-core

Adaptive experimental design platform — orchestration, models, and configuration.

`pip install designate-core`

## Components

- **Models** — pluggable assignment models (fixed probability, Thompson sampling, dueling bandits, Balancing Walk Design)
- **Services** — assignment, monitoring, and model update orchestration
- **Storage** — filesystem and in-memory model artifact backends
- **Database** — SQLite and PostgreSQL participant/checkpoint storage
- **Config** — experiment schema, YAML/JSON config loading

## Key Imports

```python
from designate.models import BaseModel, FixedProbabilityModel, DoubleThompsonSamplingModel
from designate.services import AssignmentService, MonitorService, ModelUpdateService
from designate.storage import StorageBackend, FilesystemStorage, MemoryStorage
from designate.db import DatabaseBackend, SQLiteBackend, PostgresBackend
from designate.config import load_config, ExperimentConfig
```
