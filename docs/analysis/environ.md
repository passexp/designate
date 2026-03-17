# Environment Reporting

The `analysis.environ` module provides `session_info()`, a reproducibility utility
analogous to R's `sessionInfo()`. It collects Python version, package versions,
database backend info, and OS details into a single snapshot — useful for logging
at the top of analysis notebooks or attaching to reports.

## Usage

```python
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
  doltgresql_version: 0.15.0
  postgres_version: 15.8
```

## `session_info()`

```python
session_info(db: DatabaseBackend | None = None) -> SessionInfo
```

**Args:**

- `db` — Optional database backend. If provided, queries the server for version
  information (e.g. DoltgreSQL version, PostgreSQL wire-protocol version).

**Returns:** A `SessionInfo` dataclass.

## `SessionInfo`

Dataclass with the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `python` | `str` | Python version string |
| `platform` | `str` | Platform identifier |
| `architecture` | `str` | CPU architecture |
| `os_version` | `str` | OS version string |
| `packages` | `dict[str, str]` | Installed core package versions |
| `optional_packages` | `dict[str, str]` | Installed optional package versions |
| `db_backend` | `str \| None` | Database backend class name |
| `db_server` | `dict[str, str]` | Server version info (populated when `db` is provided) |
| `psycopg_impl` | `str \| None` | Value of `PSYCOPG_IMPL` env var, if set |

**Methods:**

- `__str__()` — Human-readable multi-line summary (shown above).
- `to_dict()` — JSON-serializable dictionary of all fields.

## Without a Database

`session_info()` works without a database connection — it simply omits the
database section:

```python
from analysis.environ import session_info

info = session_info()
print(info)
```
