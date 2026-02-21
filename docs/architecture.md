# Architecture

*This page is a placeholder — see [designate-1c6](https://github.com/passexp/designate) for the full architecture guide.*

## Workspace Structure

```
designate/                    # Workspace root
├── designate/                # PyPI: designate-core — models, services, storage, config
├── onorm/                    # PyPI: onorm — online normalization
├── bwd/                      # PyPI: bwd — Balancing Walk Design
├── runner/                   # FastAPI deployment app (not published)
└── pyproject.toml            # Workspace config
```

## Key Design Decisions

- **Online algorithms only** — normalizers and balancers never store raw data, maintaining constant memory
- **JSON-serializable state** — all model, normalizer, and balancer state serializes to JSON for storage and versioning
- **UTC timestamps** — all timestamps are UTC; version boundaries use `response_time < version_time`
- **Pluggable models** — the model registry supports fixed probability, Thompson sampling, and dueling bandits
