# Phase C — advisor issue (local tracker, no GitHub issue yet)

This folder marks work that belongs to the **advisor’s planned GitHub issue**: generating
Qualtrics / call-site templates from `experiment.yaml` (JavaScript sketch + Web Service JSON
for `POST /assign`). The issue is **not opened** for now; implementation lives in-tree so
you can demo and later link a real issue or PR.

## Where the code is

| Piece | Location |
|-------|----------|
| Generator module | [`designate/src/designate/qualtrics_snippet.py`](../designate/src/designate/qualtrics_snippet.py) |
| Tests | [`designate/tests/test_qualtrics_snippet.py`](../designate/tests/test_qualtrics_snippet.py) |
| CLI entry point | `designate-qualtrics-snippet` in [`designate/pyproject.toml`](../designate/pyproject.toml) |
| Operator doc | [`docs/operate/qualtrics-snippet.md`](../docs/operate/qualtrics-snippet.md) |

## Run

From the workspace root (with a working venv):

```bash
uv run designate-qualtrics-snippet path/to/experiment.yaml \
  --assign-url 'http://YOUR_RUNNER:8000/assign' \
  --profile-label-shim p1
```

(`--profile-label-shim` optional; drop it when production no longer needs it.)

## When an issue is opened

1. Open it on the **designate** monorepo that owns `designate-core` (same remote you merge into).
2. Replace or shorten this folder: e.g. add `Closes #N` on the PR and delete this tracker, or keep one line here pointing to the issue URL.
