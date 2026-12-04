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

### Probabilities are computed exactly

Textbook Thompson Sampling draws one $\theta_k$ per arm per assignment and takes the argmax, which
implements probability matching exactly: arm $k$ is played with probability
$\Pr(k = \arg\max_j \theta_j)$. Designate needs that probability *vector* to log as the propensity,
so it computes it and then samples the arm from it. The two procedures assign with the same
probabilities.

There is no closed form for $\Pr(k = \arg\max_j \theta_j)$ over Beta posteriors, but it is the
one-dimensional integral

$$\Pr(k = \arg\max_j \theta_j) = \int f_k(y) \prod_{j \ne k} F_j(y)\, dy,$$

where $f_k$ is the density of $\operatorname{logit}(\theta_k)$ and $F_j$ the CDF of
$\operatorname{logit}(\theta_j)$. `compute_treatment_probs` evaluates it by deterministic
quadrature:

- On the logit scale every Beta density is smooth and log-concave with exponentially decaying tails.
  Each density is integrated over the interval where it is within $e^{-700}$ of its peak, near the
  bottom of double precision. Its CDF is never truncated to 0, so a dominated arm's tiny probability
  keeps its relative accuracy.
- The integration range is cut into panels. Near any arm's mode, panels are narrower than that arm's
  posterior width, so a sharply peaked arm (one with many responses) is resolved even inside a
  diffuse arm's integral. Each panel is integrated with 16- and 32-point Gauss–Legendre rules and
  bisected until the two agree to $10^{-12}$ relative.
- CDFs are evaluated with scipy's regularized incomplete beta function. $\theta$ and $1 - \theta$
  are both computed from the logit directly, so tails near 0 and 1 keep full precision.
- The probabilities must sum to 1 within $10^{-9}$ before they are normalized, or the computation
  raises instead of logging a wrong propensity.

The test suite checks the result against closed forms (integer two-arm posteriors, and
$\operatorname{Beta}(a_k, 1)$ arms with non-integer $a_k$, where the answer is $a_k / \sum_j a_j$)
to a relative error of $10^{-9}$, including propensities as small as $10^{-120}$, and against Monte
Carlo for posteriors with up to $10^7$ pseudo-counts per arm. In a randomized sweep of posteriors
mixing 1 to $10^{7.5}$ pseudo-counts across up to 8 arms, the closed-form cases matched to
$2 \times 10^{-15}$ relative and the median computation took 15 ms (99th percentile 65 ms). The
consequences:

- Logged propensities are the exact assignment probabilities under the version's posteriors, not
  estimates, and are not quantized. An arm is logged at exactly zero only when its probability is
  negligible: in the sweep above every such arm's true probability was below $10^{-106}$, and
  values down to $10^{-120}$ are reproduced to full relative accuracy in tests. An arm at zero
  cannot be drawn, so the logged propensity of the treatment actually assigned is always positive.
- Propensities are **positive but can be extremely small**: an arm that has clearly lost can log
  $10^{-20}$ or less. Such a unit is rarely assigned, but if it is, its inverse weight is
  enormous. Positivity is a property of the design, not of the logging, so still check the
  minimum logged propensity before weighting — see
  [Logged assignments and factual propensities](../analysis/data-and-replay.md#logged-assignments-and-factual-propensities).
- The probabilities depend only on the posteriors, so they are computed once per model version
  (typically 5–60 ms) and reused for every assignment it makes. Computing them uses no
  randomness: the participant's keyed generator is used only to draw the arm.
- [`replicate`](../analysis/data-and-replay.md) rebuilds each version and recomputes the same
  deterministic function, so it reproduces logged propensities, not just the treatments.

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
