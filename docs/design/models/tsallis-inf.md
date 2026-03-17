# Tsallis-INF

Adversarial bandit algorithm using Follow-the-Regularized-Leader (FTRL) with Tsallis-1/2 entropy. Achieves optimal regret in both stochastic and adversarial settings without knowing which regime applies.

**Registry key:** `tsallis_inf`

**Update semantics:** `OUTCOME_TIME` — model state changes when outcomes arrive via `partial_fit()`. Training uses only responded units in `response_time` order.

## When to Use

- The reward-generating process may change over time or respond to your assignments (adversarial setting)
- You want worst-case regret guarantees without assuming stochastic rewards
- You're running an experiment where external factors (competitors, seasonality, user behavior shifts) may alter the outcome distribution mid-experiment
- You want a single algorithm that works well in both stochastic and adversarial environments

## How It Works

Tsallis-INF maintains cumulative importance-weighted losses for each treatment arm. On each assignment, it computes a probability distribution by solving a regularized optimization problem:

1. **Accumulate losses:** For each arm $k$, track the cumulative importance-weighted loss $\hat{L}_{k,t} = \sum_{s=1}^{t} \frac{\ell_s}{p_{k,s}} \cdot \mathbb{1}[A_s = k]$
2. **Solve FTRL:** Minimize $\langle p, \hat{L}_t \rangle - \alpha_t \cdot H_{1/2}(p)$ where $H_{1/2}$ is the Tsallis-1/2 entropy
3. **Assign:** Sample the next treatment from the resulting distribution

The Tsallis-1/2 regularizer provides implicit exploration — it ensures that no arm's probability drops to zero, preventing the catastrophic under-exploration that can occur with standard entropy regularization in adversarial settings.

The regularization strength $\alpha_t = 4\sqrt{t}$ grows with time, which controls the exploration-exploitation trade-off automatically.

## Configuration

```yaml
model:
  type: tsallis_inf
  hyperparameters:
    outcome_mode: reward    # "reward" or "loss"
    outcome_min: 0          # For rescaling outcomes
    outcome_max: 100
    seed: 42
```

### Outcome Mode

- **`reward`** (default): Higher outcome values are better. Internally converted to losses via $\ell = 1 - \text{rescaled}(y)$
- **`loss`**: Lower outcome values are better. Used directly after rescaling to $[0, 1]$

### Python API

Tsallis-INF is available through direct model instantiation or config-driven setup. It does not have a high-level `Experiment()` spec (unlike Thompson Sampling or BWD), because its hyperparameters (`outcome_mode`, `outcome_min`, `outcome_max`) don't map to the `ModelSpec` union.

```python
import numpy as np
from designate.models.tsallis_inf import TsallisInfModel

model = TsallisInfModel(
    treatment_labels=["strategy_a", "strategy_b", "strategy_c"],
    outcome_mode="reward",
    outcome_min=0.0,
    outcome_max=100.0,
    seed=42,
)

# Train on initial data before querying probabilities
model.train(covariates=np.empty((1, 0)), treatments=["strategy_a"], responses=[75.0])

# Assignment (requires training first)
probs = model.compute_treatment_probs(np.empty(0))
result = model.assign_treatment(np.empty(0))

# Online update
model.partial_fit(
    covariates=np.empty(0),
    treatment="strategy_a",
    response=75.0,
)
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `outcome_mode` | str | `"reward"` | Whether outcomes represent rewards (higher=better) or losses (lower=better) |
| `outcome_min` | float | 0.0 | Minimum possible outcome (for rescaling to [0,1]) |
| `outcome_max` | float | 1.0 | Maximum possible outcome (for rescaling to [0,1]) |
| `seed` | int | None | Random seed for reproducible sampling |

## Behavior Over Time

- **Early:** Assignment is roughly uniform — the algorithm explores all arms broadly
- **Mid:** As cumulative losses diverge between arms, the algorithm shifts probability toward arms with lower loss
- **Late:** Assignment concentrates on the best arm, but the Tsallis regularizer maintains a minimum exploration probability for every arm (unlike Thompson Sampling, which can reduce exploration to near-zero)

## Tsallis-INF vs. Other Models

| Aspect | Thompson Sampling | Tsallis-INF |
|--------|-------------------|-------------|
| Assumption | Stochastic rewards | None (works in stochastic and adversarial) |
| Regret guarantee | $O(\sqrt{KT \ln K})$ (stochastic) | $O(\sqrt{KT})$ (worst-case optimal) |
| Exploration | Via posterior uncertainty | Via Tsallis regularizer (implicit) |
| Uses covariates? | No | No |
| Best for | Stochastic environments | Non-stationary or adversarial environments |

If you're confident that reward distributions don't change over time (pure stochastic), [Thompson Sampling](thompson-sampling.md) may adapt slightly faster due to tighter posterior tracking. If rewards might shift — for example, due to competitor actions, seasonal effects, or user behavior changes — Tsallis-INF provides robust guarantees regardless.

## Further Reading

- [Zimmert & Seldin (2021)](https://jmlr.org/papers/v22/19-530.html) — "Tsallis-INF: An Optimal Algorithm for Stochastic and Adversarial Bandits"
- [Tsallis-INF Example Notebook](../../examples/tsallis-inf-assignment.ipynb) — Interactive walkthrough
