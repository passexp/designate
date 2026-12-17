# Balancing Walk Design (BWD)

Covariate-adaptive online treatment assignment based on [Arbour et al. (ICML 2022)](https://proceedings.mlr.press/v162/arbour22a.html). Implemented natively in designate-core as `BWDModel`.

**Base class:** `AssignmentTimeModel` — BWD's state changes inside `assign_treatment()`, not when
outcomes arrive. A full retrain replays every assigned participant in assignment (`created_at`)
order, including those without responses. Whenever a version is loaded for assignment, the
assignments recorded after that version was built are replayed into it, so the walk includes every
assignment made during a retrain or before a restart.

## When to Use

- You need balanced covariate distributions across treatment arms
- Common in clinical trials, social science experiments, and any setting where comparable groups are critical
- Your raw features vary in scale and you want multivariate balance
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

- Assignment probabilities depend on the current participant's output features and the accumulated imbalance
- No participant feature data is stored — only the running walk vector (constant memory)
- BWD is ready immediately after creation — no training phase required

### Conformance to the paper

Designate's implementation follows [Arbour et al. (2022)](https://proceedings.mlr.press/v162/arbour22a.html)
— the probability formula, the $\alpha$ constant and the walk update conform — with two
departures:

- The **auto-doubling horizon** described under [Hyperparameters](#hyperparameters).
- The **multi-treatment tree** gives each arm exactly one leaf. The arms are split in half
  recursively, and each walker's target is the share of the target probability on its right
  subtree, so every arm's marginal probability is still its `q`. The reference package
  [`ddimmery/balancer-package`](https://github.com/ddimmery/balancer-package) instead pads the tree
  to a power of two by duplicating leaves. With duplicated leaves, a recorded label does not say
  which path the walk took, so a model rebuilt from the assignment history (a full retrain, restart
  catch-up, or [exact replication](../analysis/data-and-replay.md#exact-replication)) could diverge
  from the live one. With one leaf per arm, the label identifies every walker it moved (see
  [Stored tree state](#stored-tree-state)).

The two trees coincide only when the number of arms is a power of two and the target probabilities
are equal. Otherwise the walkers balance different splits: with three arms, Designate's root
separates arm 1 from arms 2–3 with $q = 2/3$, where the reference's root separates two copies of
arm 1 from arms 2–3 with $q = 1/2$. Do not treat a numerical mismatch there as a Designate bug.

### Logged assignment probabilities are exact

BWD's logged propensities are the true conditional assignment probabilities, not estimates.
`compute_treatment_probs` reads each walker's state *before* any update, applying the same horizon
and restart rules the walker will apply when it steps, and only walkers on the realized assignment
path advance. The vector written to `assignment_probs` is therefore exactly
$\Pr(A_i \mid \mathcal{H}_{i-1}, X_i)$.

Thompson Sampling and Linear Thompson Sampling log Monte Carlo propensities instead: the
distribution each treatment was drawn from, estimated once per model version from `n_mc` posterior
draws and therefore quantized to `1/n_mc`. See
[Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).

## Configuration

```yaml
raw_features:
  age:      {type: numeric, min: 18, max: 85}
  bmi:      {type: numeric}
  severity: {type: integer, min: 0, max: 10}

transforms:
  x:
    inputs: [age, bmi, severity]
    steps: [{winsorize: {clip_q: [0.01, 0.99]}}, standard]

output: x

treatments:
  labels: [placebo, treatment]

model:
  type: bwd
  hyperparameters:
    delta: 0.05  # Failure-probability bound
    q: 0.5       # Probability of the second arm (treatment)
```

The arms come from `treatments.labels`, and `D`, the dimension of the output features, is the width of `output`
(3 here), so neither appears under `hyperparameters`. One-hot categoricals contribute one column per
value. Check the width with `len(Preprocessor(config).feature_names)` from `designate.preprocessing`;
see [Feature Graphs](../../understand/feature-graph.md#feature-names).

### Python API

```python
from designate import BWD, DiscreteTreatments, Experiment, Numeric, Transform

exp = Experiment(
    treatments=DiscreteTreatments(labels=["placebo", "treatment"]),
    raw_features={
        "age": Numeric(min=18, max=85),
        "bmi": Numeric(),
        "severity": Numeric(min=0, max=10),
    },
    transforms={"x": Transform(inputs=["age", "bmi", "severity"], steps=["standard"])},
    output="x",
    model=BWD(delta=0.05, q=0.5, phi=1.0),
)
```

Or using the model directly:

```python
import numpy as np
from designate.models.bwd_model import BWDModel

model = BWDModel(
    ["control", "treatment"],
    D=2,           # output-feature dimension (length of the vectors passed in)
    delta=0.05,    # failure-probability bound
    q=0.5,         # probability of the second arm
    phi=1.0,       # balance-randomization tradeoff (1=full balance)
    seed=0,
)

treatment = model.assign_treatment(np.array([0.3, -0.5]))
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `delta` | float | 0.05 | Probability-of-failure bound, in (0, 1). Lower values tighten the balance guarantee |
| `q` | float \| list[float] \| None | `None` | Target allocation. `None` is uniform; a float is the probability of the second arm (two arms only); a list gives one positive weight per arm, normalized to sum to 1 |
| `intercept` | bool | True | Add an intercept term to the output-feature vector |
| `phi` | float | 1.0 | Robustness parameter in [0, 1]. 1.0 = full balance, 0.0 = pure random |
| `initial_N` | int | 128 | Initial horizon for the walk (auto-expands by doubling) |

`D`, the output-feature dimension before the intercept, is supplied from the feature graph. The seed is
set with `model.seed` in a config, or `seed=` in the Python API.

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
treatments:
  labels: [placebo, low_dose, high_dose]

model:
  type: bwd
  hyperparameters:
    q: [2, 1, 1]   # half the participants to placebo
```

## BWD vs. Other Models

| Aspect | Fixed Probability | Thompson Sampling | BWD |
|--------|-------------------|-------------------|-----|
| Covariate balance | By chance only | By chance only | Actively maintained |
| Outcome-adaptive | No | Yes | No |
| Use case | Standard RCT | Regret minimization | Balanced trials |

BWD pairs well with normalization. Without a feature graph, raw features reach the walk on their raw
scales; use `standard`, `minmax`, `winsorize` or `whiten` steps so the walk operates on comparable
scales. See [Choose a Normalization](../choose-normalization.md).

## What to Watch For

- **Normalize your features.** BWD's balance quality depends on the output features being on comparable
  scales. If one feature ranges from 0–1 and another from 0–100,000, the walk will be dominated by
  the larger one. Nothing is normalized by default; add `standard`, `winsorize` or `whiten` steps.
- **BWD ignores outcomes.** Assignment depends on the output features and assignment history, never on
  responses, so standard estimators (difference-in-means, OLS with covariate adjustment) are valid
  without weighting. The cost is that BWD does not shift traffic toward better-performing arms. Its
  logged assignment probabilities are exact (see below), so weighted estimators are available if you
  want them.
- **Set `initial_N` if you know your sample size.** The paper's balance guarantees assume a fixed
  horizon and are the one thing auto-doubling costs you. Setting `initial_N` to your planned sample
  size restores them.
- **`phi` controls the balance-randomization trade-off.** At `phi=1.0` (default), the model actively balances covariates. At `phi=0.0`, it reduces to pure random assignment. Values in between provide partial balance with more randomness.

### Stored tree state

Each treatment occupies one leaf, so its recorded label identifies the path taken
through the walkers. This makes full retraining and restart catch-up reconstruct
the live walk, including experiments with non-power-of-two treatment counts.

Snapshots record the `unique_leaves_v1` tree layout. Earlier BWD snapshots are
rejected; rebuild them from the recorded assignment history before loading them
with this implementation.
