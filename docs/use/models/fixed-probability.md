# Fixed Probability

Static treatment assignment with pre-specified probabilities. The simplest model — no adaptation, no dependence on participant features.

**Registry key:** `fixed_probability`
**Base class:** `StaticModel` — never updates

## When to Use

- Standard randomized controlled trials (A/B tests)
- You want an unbiased estimate of the treatment effect
- Simplicity of inference matters more than minimizing regret or optimizing precision

## How It Works

Each participant is assigned independently with fixed probabilities. By default, all treatments receive equal probability ($1/K$ for $K$ arms). You can override with custom weights.

The model never updates — assignment probabilities remain constant regardless of outcomes.

## Configuration

### Equal probability (default)

```yaml
model:
  type: fixed_probability
```

Assigns 50/50 for two arms, 33/33/33 for three, etc.

### Weighted assignment

```yaml
treatments:
  labels: [control, treatment_a, treatment_b]

model:
  type: fixed_probability
  hyperparameters:
    treatment_probs:
      control: 0.5
      treatment_a: 0.25
      treatment_b: 0.25
```

The keys must be exactly `treatments.labels`, each probability must lie in [0, 1], and they must sum
to 1 (within 0.01). Otherwise the model raises `ValueError` when it is built.

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, FixedProbability

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "treatment"]),
    raw_features={"age": Numeric()},
    model=FixedProbability(),  # equal probability
)

# Or with custom weights:
exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "low_dose", "high_dose"]),
    raw_features={"age": Numeric()},
    model=FixedProbability(treatment_probs={"control": 0.5, "low_dose": 0.25, "high_dose": 0.25}),
)
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `treatment_probs` | dict[str, float] \| None | `None` (equal) | Per-arm probabilities (must sum to 1) |

The arms come from `treatments.labels`.

## What to Watch For

- **Sample size planning:** Since this model never adapts, you need enough participants per arm to detect your minimum effect size. Standard power calculators apply directly.
- **Inference is straightforward:** Difference-in-means, OLS, and other standard estimators are unbiased without adjustment. This is the simplest model for inference — no IPW correction needed.
- **Consider BWD for better precision:** If you have covariates that predict the outcome, [Balancing Walk Design](bwd.md) maintains covariate balance across arms, which reduces variance in your treatment effect estimate without complicating inference.
