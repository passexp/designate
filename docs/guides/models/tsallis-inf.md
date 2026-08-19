# Tsallis-INF

Adversarial bandit algorithm using Follow-the-Regularized-Leader (FTRL) with Tsallis-1/2 entropy. Achieves optimal regret in both stochastic and adversarial settings without knowing which regime applies.

**Registry key:** `tsallis_inf`

**Update semantics:** `OUTCOME_TIME` — model state changes when outcomes arrive via `partial_fit()`. Training uses only responded units, replayed in assignment (`created_at`) order because importance weights are tied to the propensity in force at assignment time.

## When to Use

- The reward-generating process may change over time or respond to your assignments (adversarial setting)
- You want worst-case regret guarantees without assuming stochastic rewards
- You're running an experiment where external factors (competitors, seasonality, user behavior shifts) may alter the outcome distribution mid-experiment
- You want a single algorithm that works well in both stochastic and adversarial environments

## How It Works

Tsallis-INF maintains cumulative importance-weighted losses for each treatment arm. On each assignment, it computes a probability distribution by solving a regularized optimization problem:

1. **Accumulate losses:** For each arm $k$, track the cumulative importance-weighted loss $\hat{L}_{k,t} = \sum_{s=1}^{t} \frac{\ell_s}{p_{k,s}} \cdot \mathbb{1}[A_s = k]$, where $p_{k,s}$ is the *factual* logged propensity — the probability recorded in `assignment_probs` when the treatment was assigned. When a row has no recorded propensity (e.g. data predating that column) the probability is reconstructed from the model state reached at that point in the replay.
2. **Solve FTRL:** Minimize $\langle p, \hat{L}_t \rangle - \alpha_t \cdot H_{1/2}(p)$ where $H_{1/2}$ is the Tsallis-1/2 entropy
3. **Assign:** Sample the next treatment from the resulting distribution

The Tsallis-1/2 regularizer provides implicit exploration — it ensures that no arm's probability drops to zero, preventing the catastrophic under-exploration that can occur with standard entropy regularization in adversarial settings.

The learning rate follows Theorem 1 of Zimmert & Seldin (2021) for the importance-weighted estimator, $\eta_t = 2/\sqrt{t}$, so the closed-form weights are $p_i = t / (\hat{L}_i + \lambda)^2$ with $\lambda$ chosen so the probabilities sum to 1. The implied regularization strength $\alpha_t = 1/\eta_t = \sqrt{t}/2$ grows with time, which controls the exploration-exploitation trade-off automatically.

## Configuration

```yaml
model:
  type: tsallis_inf
  hyperparameters:
    treatment_labels: ["arm_a", "arm_b", "arm_c"]  # Required via config
    outcome_mode: reward    # "reward" or "loss"
    outcome_min: 0          # For rescaling outcomes
    outcome_max: 100
    seed: 42
```

### Outcome Mode

- **`reward`** (default): Higher outcome values are better. Internally converted to losses via $\ell = 1 - \text{rescaled}(y)$
- **`loss`**: Lower outcome values are better. Used directly after rescaling to $[0, 1]$

### Python API

Tsallis-INF is available through direct model instantiation, config-driven setup, or the
high-level `Experiment()` API via the `TsallisInf` spec, which carries `outcome_mode`,
`outcome_min`, and `outcome_max`.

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

Passing `treatment_labels` fixes the arm set: an unrecognised treatment label raises `ValueError`, because mid-experiment arm additions invalidate the fixed-$K$ regret analysis. If labels are left unset they are discovered from the data, and a newly discovered arm enters with the current *minimum* cumulative loss so it does not immediately take near-maximal probability.

!!! note "The learning rate advances per observed outcome, not per assignment"

    `TsallisInfModel` increments `t` only in `partial_fit`, when an outcome arrives. $\eta_t$
    therefore tracks the number of **observed responses**, not the number of assignments made, and
    every assignment served between two model reloads shares a single probability vector.

    Zimmert & Seldin (2021) define the schedule per round, with the learning rate advancing on every
    play. Under delayed or partial feedback the two diverge: Designate explores at the rate implied
    by outcomes received so far, which is more conservative than the paper's schedule. The regret
    bounds above are stated for the per-round schedule and do not transfer unchanged.

    This does not affect logged propensities or IPW-based inference. The probability vector in force
    at assignment time is the one recorded, so the logged propensity remains the exact factual
    assignment probability.

## Behavior Over Time

- **Early:** Assignment is roughly uniform — the algorithm explores all arms broadly
- **Mid:** As cumulative losses diverge between arms, the algorithm shifts probability toward arms with lower loss
- **Late:** Assignment concentrates on the best arm, but the Tsallis regularizer maintains a minimum exploration probability for every arm (unlike Thompson Sampling, which can reduce exploration to near-zero)

## Tsallis-INF vs. Other Models

| Aspect | Thompson Sampling | Tsallis-INF |
|--------|-------------------|-------------|
| Assumption | Stochastic rewards | None — stochastic *and* adversarial |
| Stochastic regret | $O\!\left(\sum_{i \neq i^*} \frac{\ln T}{\Delta_i}\right)$ | $O\!\left(\sum_{i \neq i^*} \frac{\ln T}{\Delta_i}\right)$ |
| Adversarial regret | No guarantee | $O(\sqrt{KT})$ — minimax optimal up to constants |
| Exploration | Via posterior uncertainty | Via Tsallis regularizer (implicit) |
| Uses covariates? | No | No |
| Best for | Stochastic environments | Non-stationary or adversarial environments |

Both rows are asymptotic and refer to the published algorithms, not necessarily to Designate's
implementations — see the caveats below and on the
[Thompson Sampling](thompson-sampling.md) page.

Tsallis-INF's "best of both worlds" result is exactly this pair: logarithmic
$\sum_{i \neq i^*} \ln T / \Delta_i$ regret in the stochastic regime with gaps $\Delta_i$, *and*
$O(\sqrt{KT})$ in the adversarial regime, with no prior knowledge of which regime holds
(Zimmert & Seldin 2021, Theorems 1 and 4). It is not $\sqrt{KT}$ in the stochastic case.

The Thompson Sampling column is the Beta-Bernoulli asymptotic bound of
[Kaufmann, Korda & Munos (2012)](https://doi.org/10.1007/978-3-642-34106-9_18), which matches the
Lai–Robbins lower bound. $O(\sqrt{KT \ln K})$ is EXP3's *adversarial* bound
([Auer et al. 2002](https://doi.org/10.1137/S0097539701398375)) and is not a Thompson Sampling
stochastic guarantee.

If reward distributions are stable, [Thompson Sampling](thompson-sampling.md) may adapt faster
because it tracks posteriors directly rather than routing everything through importance-weighted
loss estimates. If rewards can shift — competitor actions, seasonal effects, changing user
behaviour — Tsallis-INF retains a guarantee where Thompson Sampling has none.

## Further Reading

- [Zimmert & Seldin (2021)](https://jmlr.org/papers/v22/19-753.html) — "Tsallis-INF: An Optimal Algorithm for Stochastic and Adversarial Bandits"
- [Tsallis-INF Example Notebook](../../examples/tsallis-inf-assignment.ipynb) — Interactive walkthrough
