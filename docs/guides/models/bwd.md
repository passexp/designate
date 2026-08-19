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

The normalizing constant is

$$\alpha = \log\!\left(\frac{2N}{\delta}\right) \cdot \min\!\left(\frac{1}{q},\ 9.32\right)$$

taken from Corollary 2 of Arbour et al. This is **dimension-free** — it does not depend on $D$ — and
matches the paper and the reference implementation exactly. `TestBWDPaperConformance` pins the
formula, so a change to it fails the test suite.

**Key properties:**

- Assignment probabilities depend on the current participant's covariates and the accumulated imbalance
- No raw covariate data is stored — only the running walk vector (constant memory)
- BWD is ready immediately after creation — no training phase required

### Conformance to the paper

Designate's implementation follows [Arbour et al. (2022)](https://proceedings.mlr.press/v162/arbour22a.html)
with one departure: the **auto-doubling horizon** described under
[Hyperparameters](#hyperparameters). Everything else — the probability formula, the $\alpha$
constant, the walk update, and the multi-treatment tree — conforms.

One implementation note for readers comparing against the reference package
[`ddimmery/balancer-package`](https://github.com/ddimmery/balancer-package): for **unequal** target
probabilities across more than two arms, Designate's tree weighting differs from that reference.
Designate's version corrects the published implementation; the two agree when target probabilities
are equal. Do not treat a numerical mismatch there as a Designate bug.

### Logged assignment probabilities are exact

BWD's logged propensities are the true conditional assignment probabilities, not estimates.
`_compute_tree_probs` reads each node's state *before* any update, and only nodes on the realized
assignment path advance, so the vector written to `assignment_probs` is exactly
$\Pr(A_i \mid \mathcal{H}_{i-1}, X_i)$.

This is stronger than the Monte Carlo propensities logged by Thompson Sampling and Linear Thompson
Sampling, which are quantized to `1/n_mc` and can round to zero. See
[Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).

## Configuration

```yaml
model:
  type: bwd
  hyperparameters:
    treatment_labels: ["placebo", "treatment"]  # Required — not read from treatments.labels
    D: 3         # Required — processed feature count, excluding the intercept
    delta: 0.05  # Imbalance tolerance
    q: 0.5       # Target assignment probability
```

`D` counts **processed** features, so one-hot categoricals contribute one column per allowed value.
Verify with `len(get_feature_order(config))` from `designate.preprocessing`. See
[Configuring Experiments](../configuration.md).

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

!!! note "Horizon and theoretical guarantees — the one departure from the paper"
    This is the **only** place Designate's BWD deviates from
    [Arbour et al. (2022)](https://proceedings.mlr.press/v162/arbour22a.html).

    The paper's finite-sample balance guarantees assume a fixed, known horizon $N$, which enters
    $\alpha$ directly. When the horizon is exceeded, Designate doubles $N$ and recomputes $\alpha$
    from the remaining sample. This preserves balance empirically but is not covered by the paper's
    bounds. If your experiment has a planned sample size, set `initial_N` to it and the guarantees
    apply as stated.

## Multi-Treatment ($K > 2$)

For experiments with more than two arms, BWDModel uses a binary tree of walkers. Each internal node balances between the treatment groups on its left and right subtrees.

```yaml
model:
  type: bwd
  hyperparameters:
    treatment_labels: ["placebo", "low_dose", "high_dose"]
    D: 3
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
- **BWD ignores outcomes.** Assignment depends on covariates and assignment history, never on
  responses, so standard estimators (difference-in-means, OLS with covariate adjustment) are valid
  without weighting. The cost is that BWD does not shift traffic toward better-performing arms. Its
  logged assignment probabilities are exact (see below), so weighted estimators are available if you
  want them.
- **Set `initial_N` if you know your sample size.** The paper's balance guarantees assume a fixed
  horizon and are the one thing auto-doubling costs you. Setting `initial_N` to your planned sample
  size restores them.
- **`phi` controls the balance-randomization trade-off.** At `phi=1.0` (default), the model actively balances covariates. At `phi=0.0`, it reduces to pure random assignment. Values in between provide partial balance with more randomness.
