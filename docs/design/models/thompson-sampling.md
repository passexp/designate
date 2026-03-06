# Thompson Sampling

Bayesian adaptive assignment using Beta-Bernoulli posteriors. Shifts probability toward better-performing treatments as outcomes arrive.

**Registry key:** `thompson_sampling`

**Update semantics:** `OUTCOME_TIME` — model state changes when outcomes arrive via `partial_fit()`. Training uses only responded units in `response_time` order.

## When to Use

- You want to minimize regret — quickly reducing assignment to inferior treatments
- You want to reduce assignment to inferior treatments during the experiment, accepting noisier treatment effect estimates as a trade-off
- Outcomes are binary or bounded continuous values
- You don't need covariate-adaptive balance

## How It Works

Thompson Sampling maintains a Beta posterior distribution for each treatment arm. On each assignment:

1. Sample from each arm's Beta posterior: $\theta_k \sim \text{Beta}(\alpha_k, \beta_k)$
2. Assign the participant to the arm with the highest sample: $a = \arg\max_k \theta_k$
3. When an outcome is observed, update the chosen arm's posterior

With uniform priors ($\alpha = \beta = 1$), assignment starts at roughly 50/50. As the model observes that one arm has better outcomes, it shifts probability toward that arm.

**Continuous outcomes** are rescaled to $[0, 1]$ using `(y - outcome_min) / (outcome_max - outcome_min)` before updating posteriors.

!!! note "Approximation for continuous outcomes"
    The Beta-Bernoulli model assumes binary outcomes. Rescaling continuous values to $[0, 1]$ is a common approximation that preserves the ordering of arms but misspecifies the likelihood — posterior uncertainty will be miscalibrated. For continuous outcomes where calibrated uncertainty matters, consider [Linear Thompson Sampling](linear-thompson-sampling.md), which uses a Gaussian likelihood.

## Configuration

```yaml
model:
  type: thompson_sampling
  hyperparameters:
    prior_alpha: 1.0       # Uniform Beta(1,1) prior — no initial bias
    prior_beta: 1.0
    outcome_min: 0         # For rescaling continuous outcomes
    outcome_max: 100
    seed: 42               # Reproducible sampling
```

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, ThompsonSampling, ContinuousOutcome

exp = Experiment(
    treatments=DiscreteTreatments(labels=("price_9", "price_19", "price_29")),
    covariates={"account_age": Numeric()},
    model=ThompsonSampling(
        prior_alpha=1.0,
        prior_beta=1.0,
        outcome_min=0.0,
        outcome_max=100.0,
    ),
    outcome=ContinuousOutcome(min=0, max=100),
    seed=42,
)
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prior_alpha` | float | 1.0 | Beta prior shape (higher = more prior "successes") |
| `prior_beta` | float | 1.0 | Beta prior shape (higher = more prior "failures") |
| `outcome_min` | float | 0.0 | Minimum possible outcome (for rescaling to [0,1]) |
| `outcome_max` | float | 1.0 | Maximum possible outcome (for rescaling to [0,1]) |
| `seed` | int | None | Random seed for reproducible sampling |

## Behavior Over Time

- **Early:** With few observations, posteriors are wide and assignment is roughly uniform
- **Mid:** As data accumulates, the better arm's posterior shifts right and receives more assignments
- **Late:** Assignment strongly favors the best arm, but exploration never fully stops (posterior tails overlap)

To start with a stronger prior (e.g., you believe all arms are initially equal and good), increase both `prior_alpha` and `prior_beta`. Higher values slow down adaptation but make the model more robust to early noise.
