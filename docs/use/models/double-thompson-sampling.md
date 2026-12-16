# Double Thompson Sampling

Dueling bandits algorithm for pairwise comparisons
([Wu & Liu 2016](https://papers.neurips.cc/paper/6157-double-thompson-sampling-for-dueling-bandits)).
Each participant is shown two arms and reports which one they prefer. The model explores through
confidence bounds and exploits through Thompson sampling.

**Registry key:** `double_thompson_sampling`
**Base class:** `IncrementalModel` — state changes when a comparison result arrives, via
`partial_fit()`

## When to Use

- Participants can compare two alternatives side by side (two rankings, two designs, two
  summaries) but cannot score one on an absolute scale.
- You want to find the arm that wins head-to-head comparisons against the others.

If each participant sees one arm and produces an absolute outcome (a conversion, a rating),
use [Thompson Sampling](thompson-sampling.md).

## Assignments and Responses

An assignment is a `PairAssignment(first, second)` of two distinct arms, ordered as in
`treatments.labels`. It is stored and returned as one label joined by a comma:

```bash
curl -X POST http://localhost:8000/assign \
  -H "Content-Type: application/json" \
  -d '{"participant_id": "user-001", "covariates": {"session_count": 3}}'
# → {"participant_id": "user-001", "treatment": "algo_collaborative,algo_hybrid", "model_version": "v..."}
```

Show both arms, then submit the label of the preferred arm, or `"tie"`:

```bash
curl -X POST http://localhost:8000/submit-response \
  -H "Content-Type: application/json" \
  -d '{"participant_id": "user-001", "response": "algo_hybrid"}'
```

The response must be one of the two arms shown or `"tie"`. Anything else is rejected when it is
submitted, and nothing is stored: the runner returns `422`
(`DTS response must be 'algo_collaborative', 'algo_hybrid' or 'tie', got ...`) and
`Experiment.submit_outcome` raises `ValueError`. Arm labels must be non-empty, must not contain a
comma, and must not equal the reserved response `"tie"`. Invalid labels are rejected when the
experiment config loads.

`compute_treatment_probs` and the logged `assignment_probs` are probabilities over pairs, keyed by
pair label, so the logged propensity is that of the pair actually shown.

## How It Works

DTS keeps a matrix of pairwise win counts $w_{ij}$ (arm $i$ beat arm $j$), starting from one win
each way, i.e. a Beta(1, 1) prior on every pairwise preference. A win adds one to the winner's
count against the loser; a tie adds nothing but counts as a comparison, advancing $t$.

Each pair is chosen in two phases:

1. **First arm.** For every pair, compute the upper confidence bound
   $u_{ij} = \hat p_{ij} + \sqrt{\alpha \log t / n_{ij}}$ on the probability that $i$ beats $j$.
   The candidates are the arms that beat the most others under these bounds. Among them, draw one
   Beta sample per pair and pick the candidate that wins the most sampled comparisons. Until two
   comparisons have been recorded, the first arm is uniform.
2. **Second arm.** For every other arm $j$ whose lower confidence bound against the first arm is
   below 1/2, draw $\theta_{j1}$ from its Beta posterior and pick the largest. If no arm qualifies,
   all other arms are candidates.

The pair-selection procedure is random, and its distribution has no closed form.
It is run `n_mc` times, once per model version, when the background update builds the version, from
a generator keyed by the experiment seed and the version's training data. The frequencies of the
pairs are stored with the version; `assign_treatment` samples the pair from them, and a request does
no simulation. Consequently:

- Every participant under a version logs the same pair probabilities, and they are exactly the
  distribution the pair was drawn from.
- Logged propensities are quantized to multiples of $1/n_{\text{mc}}$.
- A pair that was never drawn in the `n_mc` runs has probability zero and is absent from
  `assignment_probs`. That pair cannot be shown to anyone until a later version draws it, so with
  the default `n_mc` of 1000, pairs whose true probability is well below 1/1000 are excluded for a
  whole version. Raise `n_mc` if rare pairs matter, or update more often.

Check the minimum logged propensity before inverting weights — see
[Logged assignments and factual propensities](../../use/analysis/data-and-replay.md#logged-assignments-and-factual-propensities).

DTS ignores covariates.

## Configuration

```yaml
treatments:
  labels: [algo_collaborative, algo_content, algo_hybrid]

model:
  type: double_thompson_sampling
  hyperparameters:
    alpha: 0.5    # Confidence-bound scale — higher = wider bounds, more exploration
    n_mc: 1000    # Monte Carlo runs of the pair selection
  seed: 42
```

Omit `outcome`, or leave it unset: the response is a label, which no `outcome.type` describes, and
the services do not read `outcome`.

### Python API

```python
from designate import DiscreteTreatments, DoubleThompsonSampling, Experiment, Integer

exp = Experiment(
    treatments=DiscreteTreatments(labels=["algo_a", "algo_b", "algo_c"]),
    covariates={"session_count": Integer(min=0)},
    model=DoubleThompsonSampling(alpha=0.5, n_mc=1000),
    seed=42,
)

pair = exp.assign("user-001", {"session_count": 3})   # PairAssignment(first=..., second=...)
exp.submit_outcome("user-001", pair.second)           # the participant preferred the second arm
exp.train()
print(exp.predict({"session_count": 3}))              # {"algo_a,algo_b": ..., ...}
```

## Hyperparameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `alpha` | float | 0.5 | Scale of the confidence bounds, $\sqrt{\alpha \log t / n_{ij}}$. Higher values widen them, increasing exploration |
| `n_mc` | int | 1000 | Monte Carlo runs of the pair selection, once per model version. Higher values give finer propensities at the cost of a slower model update |

The seed is set with `model.seed` in a config, or `seed=` in the Python API.

## Compared to Thompson Sampling

| Aspect | Thompson Sampling | Double Thompson Sampling |
|--------|-------------------|--------------------------|
| Assignment | One arm | A pair of arms |
| Response | Absolute outcome | Preferred arm or `"tie"` |
| Outcome model | Beta posterior per arm | Beta posterior per pair of arms |
| Selection | Sample from each arm's posterior | Confidence bounds, then Thompson samples |
| State size | $O(K)$ | $O(K^2)$ pairwise statistics |

## What to Watch For

- **State grows quadratically.** With $K$ arms, DTS tracks $K^2$ win counts, and each Monte Carlo
  run samples $K(K-1)/2$ pairwise preferences. With many arms (more than about 10), computing a
  version's probabilities slows model updates (not requests); lower `n_mc` or reduce the arm set.
- **Validate responses client-side.** The service stores whatever response it receives; see
  [Assignments and Responses](#assignments-and-responses).
- **Inference.** DTS is outcome-adaptive, so naive win rates are biased. The logged pair
  probabilities are the factual propensities and can be used for inverse probability weighting.
  See [Logged assignments and factual propensities](../../use/analysis/data-and-replay.md#logged-assignments-and-factual-propensities).

## Differences from Wu & Liu (2016)

- The pair shown is sampled from a Monte Carlo estimate of the selection procedure's distribution
  (`n_mc` runs per model version), so that its probability can be logged, rather than produced by a
  single run.
- The two arms are always distinct.

## References

- [Wu & Liu (2016)](https://papers.neurips.cc/paper/6157-double-thompson-sampling-for-dueling-bandits) — "Double Thompson Sampling for Dueling Bandits"
