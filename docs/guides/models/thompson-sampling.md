# Thompson Sampling

Bayesian adaptive assignment using Beta-Bernoulli posteriors. Shifts probability toward better-performing treatments as outcomes arrive.

**Registry key:** `thompson_sampling`

**Base class:** `IncrementalModel` — state changes when outcomes arrive, via `partial_fit()`. A full
retrain replays responded participants in assignment (`created_at`) order; an incremental update
folds in the responses no version has used yet.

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

### Probabilities are computed once per model version

Textbook Thompson Sampling draws one $\theta_k$ per arm per assignment and takes the argmax, which
implements probability matching exactly: arm $k$ is played with probability
$\Pr(k = \arg\max_j \theta_j)$. Designate needs that probability *vector* to log as the propensity,
so it computes the vector and then samples the arm from it.

There is no closed form for $\Pr(k = \arg\max_j \theta_j)$ over Beta posteriors, so it is estimated
by simulation: `n_mc` draws per arm (default 10,000), counting how often each arm has the largest
draw. The posteriors are fixed within a model version, and so is this vector. It is computed once,
when the version is built by the background update, from a random generator keyed by the
experiment seed and the number of responses the version learned from. It is stored with the
version, and every assignment under that version reads it. A request does no simulation.

The consequences:

- Every participant assigned under a version logs the same `assignment_probs`.
- The logged vector is exactly the distribution the arm was drawn from, so it is the true
  assignment probability of the design that ran, not an estimate of it. Monte Carlo error only
  affects how closely that design follows ideal Thompson Sampling.
- Probabilities are multiples of $1/n_{\text{mc}}$. An arm whose true probability is well below
  $1/n_{\text{mc}}$ usually gets probability zero for that version. It is then never assigned, so
  no assigned participant has a propensity of zero, but the design excludes that arm until a later
  version gives it mass.
- Larger `n_mc` gives finer probabilities and follows Thompson Sampling more closely, at a cost
  paid once per version (about $n_{\text{mc}} \times K$ Beta draws). The cost matters when versions
  are frequent, for example with an update after every response, and above all with
  `updates.mode: response_barrier`, where assignments wait for the update. Replay rebuilds every
  version of every replication, so it pays the cost too.
- [`replicate`](../analysis/data-and-replay.md) rebuilds each version from the same data and seed,
  so it reproduces the logged probabilities exactly.

Small propensities still give large inverse weights. Check the minimum logged propensity before
weighting — see
[Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).

### Continuous outcomes use a pseudo-likelihood

Continuous outcomes are rescaled to $[0, 1]$ via
`(y - outcome_min) / (outcome_max - outcome_min)`, clipped, and then applied as a **fractional**
posterior update: $\alpha_k \mathrel{+}= r$ and $\beta_k \mathrel{+}= 1 - r$.

!!! warning "This is a heuristic, not a Beta posterior"
    A Beta posterior is conjugate to Bernoulli data, where each observation contributes an integer
    count to $\alpha$ or $\beta$. Adding fractional pseudo-counts is not Bayesian updating under any
    likelihood for continuous $Y$; it is a heuristic that happens to match the Beta-Bernoulli update
    in expectation when $Y \in \{0, 1\}$.

    The resulting distribution ranks arms by their mean rescaled outcome, which is usually what you
    want for assignment. But it is not the posterior over $E[Y_k]$, its spread does not reflect the
    outcome's actual variance, and no regret guarantee for Beta-Bernoulli Thompson Sampling covers
    it. Outcomes outside `[outcome_min, outcome_max]` are silently clipped, so a misconfigured range
    compresses real differences between arms.

    For continuous outcomes where calibrated uncertainty matters, use
    [Linear Thompson Sampling](linear-thompson-sampling.md), which has a Gaussian likelihood.

## Configuration

```yaml
treatments:
  labels: [control, treatment]

model:
  type: thompson_sampling
  hyperparameters:
    prior_alpha: 1.0       # Uniform Beta(1,1) prior — no initial bias
    prior_beta: 1.0
    outcome_min: 0         # For rescaling continuous outcomes
    outcome_max: 100
  seed: 42                 # Reproducible sampling
```

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, ThompsonSampling, ContinuousOutcome

exp = Experiment(
    treatments=DiscreteTreatments(labels=["price_9", "price_19", "price_29"]),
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
| `n_mc` | int | 10000 | Posterior draws per arm when a version's assignment probabilities are computed (once per version). Probabilities are multiples of `1/n_mc` |

The seed is set with `model.seed` in a config, or `seed=` in the Python API.

## Behavior Over Time

- **Early:** With few observations, posteriors are wide and assignment is roughly uniform
- **Mid:** As data accumulates, the better arm's posterior shifts right and receives more assignments
- **Late:** Assignment strongly favors the best arm, but exploration never fully stops (posterior tails overlap)

To start with a stronger prior (e.g., you believe all arms are initially equal and good), increase both `prior_alpha` and `prior_beta`. Higher values slow down adaptation but make the model more robust to early noise.

## What to Watch For

- **Updates are batched.** Assignments use the loaded model version, which changes only when a new
  version is built. The runner builds one automatically according to the config's
  [`updates`](../configuration.md#updates) thresholds, or on `POST /train`. The Python `Experiment`
  API updates only when you call `train()`; without it, assignment stays at the prior.
- **Set `outcome_min` / `outcome_max` correctly.** For continuous outcomes, these bounds determine how values are rescaled to [0, 1]. If actual outcomes fall outside these bounds, the rescaled value is clipped, which can distort the posterior. Use bounds that cover the range of plausible outcomes.
- **Inference requires weighting.** Naive difference-in-means is biased because the model assigns
  more participants to better-performing arms. Weight by the **logged** `assignment_probs` — the
  factual propensity recorded at assignment time — and use estimators valid under adaptive designs.
  See [Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).
  Do not use replay output as propensities.
- **Early stopping is tempting but risky.** Thompson Sampling can show large treatment differences early due to posterior noise. If you plan to stop early based on results, pre-register your stopping rule and use appropriate sequential testing methods.
