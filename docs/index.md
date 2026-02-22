# Designate

Designate is an online experimental design platform. It orchestrates real-time participant assignment, covariate normalization, and adaptive treatment balancing.

## Packages

The platform is composed of two published packages and a deployment app:

| Package | PyPI | Description |
|---------|------|-------------|
| [designate-core](designate-core/index.md) | `pip install designate-core` | Models (including BWD), services, storage, and configuration |
| [onorm](onorm/index.md) | `pip install onorm` | Online normalization for streaming covariates |

A [runner](runner/index.md) FastAPI app wires these together into a deployable web service.

## Data Flow

```
Participant covariates → onorm (normalize) → designate-core (assign treatment + persist)
```

1. Covariates arrive via the runner API
2. **onorm** normalizes them incrementally (constant memory)
3. **designate-core** assigns treatment using its built-in models (fixed probability, Thompson sampling, BWD, etc.) while maintaining covariate balance
4. **designate-core** persists results and manages model lifecycle

## Quick Links

- [Getting Started](getting-started.md)
- [Architecture](architecture.md)
- [Runner API](runner/index.md)
- [GitHub](https://github.com/passexp/designate)
