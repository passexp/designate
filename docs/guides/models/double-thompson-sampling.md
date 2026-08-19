# Double Thompson Sampling

Dueling bandits algorithm for pairwise comparisons. Explores through confidence bounds and exploits through Thompson sampling.

**Registry key:** `double_thompson_sampling`
**Status:** experimental — not usable for a live experiment

!!! danger "Do not use DTS in production"

    The published Double Thompson Sampling method
    ([Wu & Liu 2016](https://papers.neurips.cc/paper/6157-double-thompson-sampling-for-dueling-bandits))
    takes **pair-valued actions** and consumes **observed duel outcomes**. Designate's assignment and
    feedback pipeline provides neither:

    - **Actions are single-valued.** `AssignmentService.assign()` samples one label and stores one
      `treatment` per participant. A participant is never shown a duel, so no comparison is ever
      actually observed.
    - **Comparisons are synthesized from arrival order.** `train()` walks the training data two rows
      at a time (`for i in range(0, len(treatments), 2)`) and scores a "win" for whichever of two
      **adjacent participants** had the larger response. These participants have no relationship
      beyond being consecutive in assignment order.
    - **Incremental updates never apply.** `partial_fit` expects `treatment="A,B"` and
      `response ∈ {1, -1, 0}`. `ModelUpdateService.batch_update()` passes a single label and a raw
      outcome, so `partial_fit` raises, the exception is caught, and the service silently falls back
      to a full retrain every time.
    - **Arms cannot be configured.** There is no `treatment_labels` hyperparameter, so a model built
      from a config file has an empty arm set and cannot assign any of the labels declared under
      `treatments.labels`.

    Consequently the regret guarantees of Wu & Liu do not apply to this implementation, and the
    win/loss matrix does not estimate any pairwise preference. Use
    [Thompson Sampling](thompson-sampling.md) for absolute outcomes.

    Resolving this needs a real pairwise assignment and feedback API — a package change, not a
    documentation one.

## When to Use

Not currently recommended for any live experiment. The pairwise contract it needs is described above;
until that exists, the model is useful only for offline experimentation against data that already
contains genuine duels, driven directly through `partial_fit` in Python.

## How It Works

Double Thompson Sampling (DTS) maintains Beta posteriors over pairwise win/loss ratios between all treatment pairs. Each round proceeds in two phases:

1. **Select champion:** Pick the arm with the highest upper confidence bound (UCB) on its average win rate
2. **Select challenger:** From the remaining arms, pick the one most likely to beat the champion (estimated via Monte Carlo Thompson samples)

In Wu & Liu the pair $(\text{champion}, \text{challenger})$ *is* the action, and the environment
returns which of the two won. Designate instead runs the pair selection as a Monte Carlo procedure
(`_sample_pairs`), then marginalizes the sampled pairs down to per-arm probabilities
(`_pairs_to_treatment_probs`) and assigns a single arm from that marginal. The duel is never played.

## Configuration

```yaml
# Reference only — a DTS model built from config has no arms and cannot assign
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

- **The comparisons are not real.** See the warning at the top. Through the service, every "duel" is
  a pair of consecutive participants, so the win/loss matrix does not estimate a preference.
- **State grows quadratically.** With $K$ arms, DTS tracks $O(K^2)$ pairwise statistics. For
  experiments with many arms (>10), this increases memory and computation.
- **Outcomes must be pairwise.** DTS expects outcomes that represent relative comparisons. If your
  outcomes are absolute scores (revenue, conversion rate), standard
  [Thompson Sampling](thompson-sampling.md) is more appropriate.
- **Inference.** DTS is outcome-adaptive, so naive difference-in-means is biased. Its logged
  assignment probabilities are the marginalized per-arm probabilities described above, which are the
  factual propensities and can be used for IPW — but see
  [Logged assignments and factual propensities](../analysis/data-and-replay.md) for what replay does
  and does not provide.

## Differences from Wu & Liu (2016)

| Paper | Designate |
|-------|-----------|
| Action is a pair $(a_1, a_2)$ | Action is a single arm, marginalized from sampled pairs |
| Feedback is an observed duel outcome | Feedback is one participant's absolute response |
| Comparisons come from played duels | Comparisons come from adjacent rows in assignment order |
| Regret bounded w.r.t. the Condorcet winner | No guarantee transfers |

## References

- [Wu & Liu (2016)](https://papers.neurips.cc/paper/6157-double-thompson-sampling-for-dueling-bandits) — "Double Thompson Sampling for Dueling Bandits"
