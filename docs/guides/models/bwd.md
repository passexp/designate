# Balancing Walk Design (BWD)

Covariate-adaptive online treatment assignment based on [Arbour et al. (ICML 2022)](https://proceedings.mlr.press/v162/arbour22a.html). Implemented natively in designate-core as `BWDModel`.

**Update semantics:** `ASSIGNMENT_TIME` — BWD's model state changes inside `assign_treatment()`, not when outcomes arrive. Training replays all assigned units in `created_at` order, including those without responses.

## When to Use

- You need balanced covariate distributions across treatment arms
- Common in clinical trials, social science experiments, and any setting where comparable groups are critical
- Covariates vary in scale and you want multivariate balance
- You don't need outcome-adaptive assignment — BWD ignores outcomes

## How It Works

BWD maintains covariate balance across treatment arms by adjusting assignment probabilities based on a running imbalance vector. It supports both binary ($K=2$) and multi-treatment ($K>2$) experiments.

The core probability formula is:

$$p = q \cdot (1 - \phi \cdot x \cdot w / \alpha)$$

where $q$ is the target marginal probability, $\phi$ controls the balance–randomization trade-off, $w$ is the running imbalance vector, and $\alpha$ is a normalizing constant.

**Key properties:**

- Assignment probabilities depend on the current participant's covariates and the accumulated imbalance
- No raw covariate data is stored — only the running walk vector (constant memory)
- BWD is ready immediately after creation — no training phase required

## Configuration

```yaml
model:
  type: bwd
  hyperparameters:
    delta: 0.05  # Imbalance tolerance
    q: 0.5       # Target assignment probability
```

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, BWD

exp = Experiment(
    treatments=DiscreteTreatments(labels=("placebo", "treatment")),
    covariates={
        "age": Numeric(min=18, max=85),
        "bmi": Numeric(),
        "severity": Numeric(min=0, max=10),
    },
    model=BWD(delta=0.05, q=0.5, phi=1.0),
)
```

Or using the model directly:

```python
import numpy as np
from designate.models.bwd_model import BWDModel

model = BWDModel(
    treatment_labels=["control", "treatment"],
    D=2,           # covariate dimension (must match number of covariates)
    delta=0.05,    # imbalance tolerance
    q=0.5,         # target assignment probability
    phi=1.0,       # balance-randomization tradeoff (1=full balance)
)

treatment = model.assign_treatment(np.array([0.3, -0.5]))
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `D` | int | *required* | Covariate dimension before intercept expansion |
| `delta` | float | 0.05 | Probability-of-failure bound. Lower values tighten the balance guarantee |
| `q` | float | 0.5 | Target marginal probability for each arm (0.5 = equal allocation) |
| `intercept` | bool | True | Add an intercept term to the covariate vector |
| `phi` | float | 1.0 | Robustness parameter. 1.0 = full balance, 0.0 = pure random |
| `seed` | int | None | Random seed for reproducibility |
| `initial_N` | int | 128 | Initial horizon for the walk (auto-expands by doubling) |

!!! note "Horizon and theoretical guarantees"
    The finite-sample balance guarantees in [Arbour et al. (2022)](https://proceedings.mlr.press/v162/arbour22a.html) assume a fixed horizon. The auto-doubling heuristic preserves balance empirically but does not carry the same formal bounds. If your experiment has a known sample size, set `initial_N` to that value.

## Multi-Treatment ($K > 2$)

For experiments with more than two arms, BWDModel uses a binary tree of walkers. Each internal node balances between the treatment groups on its left and right subtrees.

```yaml
model:
  type: bwd
```

## BWD vs. Other Models

| Aspect | Fixed Probability | Thompson Sampling | BWD |
|--------|-------------------|-------------------|-----|
| Covariate balance | By chance only | By chance only | Actively maintained |
| Outcome-adaptive | No | Yes | No |
| Use case | Standard RCT | Regret minimization | Balanced trials |

BWD pairs well with normalization — use `standard`, `minmax`, or `winsorize` normalization on numeric covariates to ensure the walk operates on comparable scales. See [Normalization](../normalization.md).

## What to Watch For

- **Normalize your covariates.** BWD's balance quality depends on covariates being on comparable scales. If one covariate ranges from 0–1 and another from 0–100,000, the walk will be dominated by the larger one. Use `standard` or `winsorize` normalization.
- **BWD ignores outcomes.** This is a feature, not a bug — it means standard estimators (difference-in-means, OLS) are valid without IPW adjustment. But it also means BWD won't adapt toward better treatments. If you want both balance and adaptation, consider combining BWD with post-hoc analysis using the [replay engine](../analysis/data-and-replay.md).
- **Set `initial_N` if you know your sample size.** The theoretical balance guarantees assume a fixed horizon. If your experiment has a planned sample size, set `initial_N` to that value for the tightest balance guarantees. Otherwise, the auto-doubling default adapts the horizon automatically.
- **`phi` controls the balance-randomization trade-off.** At `phi=1.0` (default), the model actively balances covariates. At `phi=0.0`, it reduces to pure random assignment. Values in between provide partial balance with more randomness.
