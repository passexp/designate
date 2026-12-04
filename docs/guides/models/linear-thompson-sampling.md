# Linear Thompson Sampling

Contextual bandit with per-arm Bayesian linear regression. Uses participant covariates to personalise treatment assignment while learning from outcomes.

**Registry key:** `linear_thompson_sampling`

**Base class:** `IncrementalModel` — state changes when outcomes arrive, via `partial_fit()`. A full
retrain replays responded participants in assignment (`created_at`) order; an incremental update
folds in the responses no version has used yet.

## When to Use

- You believe treatment effects depend on participant characteristics (covariates)
- You want to personalise assignment — different participants may benefit from different treatments
- Outcomes are continuous or bounded (rescaled to [0, 1] internally)
- You have numeric covariates that linearly predict reward per arm

!!! note "Model dependence"
    Linear TS learns a per-arm conditional mean reward, not a treatment effect directly. "Personalisation" is correct to the extent that the linear reward model is well-specified. If the true reward function is nonlinear or involves interactions not in the feature vector, the model may assign suboptimally. See the [custom model system](../../development/custom-models.md) for richer function classes.

## How It Works

Linear Thompson Sampling maintains an independent Bayesian linear regression for each treatment arm. For arm $a$:

- **Precision matrix:** $B_a = \lambda I + \sum_i x_i x_i^\top$ (accumulated over observations assigned to arm $a$)
- **Reward-weighted contexts:** $f_a = \sum_i r_i \cdot x_i$
- **Posterior:** $\theta_a \mid \text{data} \sim \mathcal{N}(B_a^{-1} f_a,\; \alpha \cdot B_a^{-1})$

On each assignment:

1. For each arm, sample $\tilde\theta_a$ from its Gaussian posterior
2. Compute predicted reward $x^\top \tilde\theta_a$ for the current participant's context $x$
3. Assign the treatment with the highest predicted reward

The probability returned by `compute_treatment_probs()` is estimated via Monte Carlo: the fraction of `n_mc` posterior weight draws per arm under which each arm scores highest for the participant's $x$. The posterior is fixed within a model version, so the draws are made once per version, from a generator keyed by the experiment seed and the version's training data, when the background update builds the version or a runner loads it. A request only scores its covariates against the stored draws (an `n_mc` × K × d product) and takes the argmax; it does no sampling or triangular solves. Two participants with the same covariates under the same version log the same probabilities, and the treatment is drawn from that logged vector.

**Why it works:** Early on, posteriors are wide (high uncertainty), so the algorithm explores broadly. As data accumulates, posteriors concentrate around the true reward function, and the algorithm converges to the best arm for each context.

## Configuration

```yaml
covariates:
  age:              {type: numeric, min: 18, max: 100}
  engagement_score: {type: numeric}

features:
  x: {inputs: [age, engagement_score], steps: [standard]}

output: x

treatments:
  labels: [control, personalised_a, personalised_b]

model:
  type: linear_thompson_sampling
  hyperparameters:
    alpha: 1.0          # Exploration (posterior variance scale)
    lam: 1.0            # Ridge regularization (prior precision)
    intercept: true     # Add bias term to feature vector
    outcome_min: 0      # For rescaling continuous outcomes
    outcome_max: 100
  seed: 42
```

The covariate dimension `D` is the width of `output` (2 here) and is supplied automatically. See
[Feature Graphs](../feature-graph.md).

### Python API

```python
from designate import (
    ContinuousOutcome, DiscreteTreatments, Experiment, Feature, LinearThompsonSampling, Numeric,
)

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "personalised_a", "personalised_b"]),
    covariates={
        "age": Numeric(),
        "engagement_score": Numeric(),
        "tenure_days": Numeric(min=0),
    },
    features={
        "x": Feature(inputs=["age", "engagement_score", "tenure_days"], steps=["standard"]),
    },
    output="x",
    model=LinearThompsonSampling(
        alpha=1.0,
        lam=1.0,
        outcome_min=0.0,
        outcome_max=100.0,
    ),
    outcome=ContinuousOutcome(min=0, max=100),
    seed=42,
)
```

Or using the model directly:

```python
import numpy as np
from designate.models.linear_thompson_sampling import LinearThompsonSamplingModel
from designate.types import Observation

model = LinearThompsonSamplingModel(
    ["control", "treatment"],
    D=3,            # covariate dimension
    alpha=1.0,      # exploration parameter
    lam=1.0,        # ridge regularization
    intercept=True, # add bias feature
    seed=42,
)

# Online update
model.partial_fit(
    Observation(covariates=np.array([0.3, 0.8, -0.5]), treatment="treatment", response=0.75)
)

# Assignment
probs = model.compute_treatment_probs(np.array([0.1, 0.5, 0.2]))
result = model.assign_treatment(np.array([0.1, 0.5, 0.2]))
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `alpha` | float | 1.0 | Exploration parameter — scales the posterior covariance. Higher values encourage more exploration |
| `lam` | float | 1.0 | Ridge regularization (prior precision $\lambda I$). Higher values shrink weights toward zero |
| `intercept` | bool | True | Whether to prepend a 1.0 to the feature vector (bias term) |
| `outcome_min` | float | 0.0 | Minimum possible outcome (for rescaling to [0,1]) |
| `outcome_max` | float | 1.0 | Maximum possible outcome (for rescaling to [0,1]) |
| `n_mc` | int | 1000 | Posterior weight draws per arm, made once per model version. Probabilities are multiples of `1/n_mc`; a request costs an `n_mc` × K × d product |

`D` is supplied from the feature graph. The seed is set with `model.seed` in a config, or `seed=` in
the Python API.

## Behavior Over Time

- **Early:** Wide posteriors lead to roughly uniform assignment — the algorithm explores all arms across different contexts
- **Mid:** As data accumulates, the model learns which arms work best for which covariate profiles and shifts probability accordingly
- **Late:** Assignment becomes highly personalised — participants with different covariates receive different treatments with high confidence

## Linear Thompson Sampling vs. Other Models

| Aspect | Thompson Sampling | Linear Thompson Sampling | BWD |
|--------|-------------------|--------------------------|-----|
| Uses covariates for assignment? | No | Yes | Yes |
| Learns from outcomes? | Yes | Yes | No |
| Personalised assignment? | No (same probs for everyone) | Yes (context-dependent) | No |
| Reward model | Beta-Bernoulli per arm | Linear regression per arm | None |
| Best for | Simple regret minimization | Personalised treatment | Covariate balance |

Linear Thompson Sampling is the right choice when you believe the optimal treatment varies by participant. If all participants benefit equally from the same arm, standard [Thompson Sampling](thompson-sampling.md) is simpler and sufficient. If you need covariate balance without outcome adaptation, use [BWD](bwd.md).

## What to Watch For

- **The linear assumption matters.** Linear TS assumes reward is a linear function of covariates. If the true relationship is nonlinear (e.g., age has a U-shaped effect), the model will learn a best-fitting linear approximation, which may miss important patterns. Consider feature engineering (squared terms or interactions, supplied as additional covariates) or the [custom model system](../../development/custom-models.md) for richer function classes.
- **More covariates = slower convergence.** Each arm maintains a $D \times D$ precision matrix, where $D$ is the covariate dimension. High-dimensional covariates require more data to learn reliable reward functions. Start with the most predictive covariates and add more if the model converges too slowly.
- **Set `outcome_min` / `outcome_max` correctly.** Outcomes are rescaled to [0, 1] internally. Incorrect bounds distort the reward signal and can cause the model to over- or under-explore.
- **`alpha` controls exploration.** Higher values of `alpha` widen the posterior, encouraging more exploration. If the model is exploiting too aggressively early on, increase `alpha`. If it's still exploring after many observations, decrease it.
- **Inference requires weighting.** As an outcome-adaptive model, naive estimates are biased. Weight
  by the **logged** `assignment_probs` recorded at assignment time, not by replay output. Like
  Thompson Sampling's, these probabilities come from `n_mc` Monte Carlo draws, so they are quantized
  to multiples of `1/n_mc`. An arm at zero is never assigned, but small values give large weights —
  check the minimum before inverting. See
  [Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).
