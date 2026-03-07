# Fixed Probability

Static treatment assignment with pre-specified probabilities. The simplest model — no adaptation, no covariate dependence.

**Registry key:** `fixed_probability`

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
model:
  type: fixed_probability
  hyperparameters:
    treatments: ["control", "treatment_a", "treatment_b"]
    treatment_probs:
      control: 0.5
      treatment_a: 0.25
      treatment_b: 0.25
```

Probabilities must sum to 1.0.

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, FixedProbability

exp = Experiment(
    treatments=DiscreteTreatments(labels=("control", "treatment")),
    covariates={"age": Numeric()},
    model=FixedProbability(),  # equal probability
)

# Or with custom weights:
exp = Experiment(
    treatments=DiscreteTreatments(labels=("control", "low_dose", "high_dose")),
    covariates={"age": Numeric()},
    model=FixedProbability(treatment_probs={"control": 0.5, "low_dose": 0.25, "high_dose": 0.25}),
)
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `treatments` | list[str] | from config | Treatment arm labels |
| `treatment_probs` | dict[str, float] | equal | Per-arm probabilities (must sum to 1) |

## What to Watch For

- **Sample size planning:** Since this model never adapts, you need enough participants per arm to detect your minimum effect size. Standard power calculators apply directly.
- **Inference is straightforward:** Difference-in-means, OLS, and other standard estimators are unbiased without adjustment. This is the simplest model for inference — no IPW correction needed.
- **Consider BWD for better precision:** If you have covariates that predict the outcome, [Balancing Walk Design](bwd.md) maintains covariate balance across arms, which reduces variance in your treatment effect estimate without complicating inference.
