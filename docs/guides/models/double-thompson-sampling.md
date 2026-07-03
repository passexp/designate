# Double Thompson Sampling

Dueling bandits algorithm for pairwise comparisons. Explores through confidence bounds and exploits through Thompson sampling.

**Registry key:** `double_thompson_sampling`

## When to Use

- Outcomes are naturally pairwise preferences or rankings
- You're comparing recommendation algorithms, UI variants, or other alternatives where relative performance matters more than absolute scores
- You want principled exploration that accounts for uncertainty in pairwise comparisons

## How It Works

Double Thompson Sampling (DTS) maintains Beta posteriors over pairwise win/loss ratios between all treatment pairs. Each round proceeds in two phases:

1. **Select champion:** Pick the arm with the highest upper confidence bound (UCB) on its average win rate
2. **Select challenger:** From the remaining arms, pick the one most likely to beat the champion (estimated via Monte Carlo Thompson samples)

The participant is then assigned to one of these two arms. This two-phase approach balances exploration (via UCB) with exploitation (via Thompson sampling on the probability of winning).

## Configuration

```yaml
model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5    # Confidence parameter — lower = more exploration
    n_mc: 1000    # Monte Carlo samples for probability estimation
    seed: 42
```

### Python API

```python
from designate import Experiment, DiscreteTreatments, Numeric, DoubleThompsonSampling

exp = Experiment(
    treatments=DiscreteTreatments(labels=("algo_a", "algo_b", "algo_c")),
    covariates={"session_count": Numeric()},
    model=DoubleThompsonSampling(alpha=0.5, n_mc=1000),
    seed=42,
)
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `alpha` | float | 0.5 | Confidence parameter for UCB calculation. Lower values widen confidence intervals, increasing exploration |
| `n_mc` | int | 1000 | Number of Monte Carlo samples for estimating the probability of beating the champion. Higher values give more accurate estimates at the cost of computation |
| `seed` | int | None | Random seed for reproducibility |

## Compared to Thompson Sampling

| Aspect | Thompson Sampling | Double Thompson Sampling |
|--------|-------------------|--------------------------|
| Outcome model | Absolute arm performance | Pairwise win/loss ratios |
| Selection | Sample from each arm's posterior | Champion (UCB) + challenger (TS) |
| Best for | Absolute metrics (CTR, revenue) | Relative preferences (A vs B) |
| State size | $O(K)$ | $O(K^2)$ pairwise statistics |

## What to Watch For

- **State grows quadratically.** With $K$ arms, DTS tracks $O(K^2)$ pairwise statistics. For experiments with many arms (>10), this increases memory and computation. Prefer standard Thompson Sampling for large arm counts.
- **Outcomes must be pairwise.** DTS expects outcomes that represent relative comparisons. If your outcomes are absolute scores (revenue, conversion rate), standard [Thompson Sampling](thompson-sampling.md) is more appropriate.
- **Inference requires IPW.** Like all outcome-adaptive models, naive treatment effect estimates are biased. Use the [replay engine](../analysis/data-and-replay.md) for valid inference.
