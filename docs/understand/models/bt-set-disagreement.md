# BT Set-Disagreement

`bt_set_disagreement` shows each participant a batch of distinct comparison pairs and learns a
ranking of the items from the outcomes. It fits a ridge-penalized Bradley--Terry model and
concentrates later comparisons where posterior rankings disagree about which items belong near the
top.

```yaml
treatments:
  labels: [A, B, C, D, E, F]     # the items being ranked

model:
  type: bt_set_disagreement
  seed: 42
  hyperparameters:
    batch_size: 3                 # distinct pairs per participant
    n_mc: 250                     # posterior ranking pairs per update
    ridge_lambda: 0.3
    exploration_floor: 0.30
    initial_uniform_tasks: 300    # pair outcomes collected uniformly first
```

The items are the treatment labels. Pairs are identified as `"pair:i:j"`, with `i < j` the 1-based
positions of the two items in `treatments.labels`.

## Assignment

Each update computes a distribution over all pairs:

1. Until `initial_uniform_tasks` pair outcomes have been collected, the distribution is uniform.
2. Afterwards the model fits the ridge Bradley--Terry model with a Laplace posterior and draws `n_mc`
   pairs of posterior rankings. For each pair of rankings it draws one item from the first
   ranking's top 3 that is not in the second's, and one the other way round (top 5 if the top 3
   agree). If the rankings agree on the top 5 as well, it takes the pair among ranks 2–8 whose
   score difference has the largest posterior variance.
3. Every pair receives at least `exploration_floor / n_pairs` before renormalizing.

A participant's batch is `batch_size` pairs drawn from that distribution without replacement. The
distribution is computed once per model version, from a generator keyed by the seed and the number
of outcomes, so it depends only on the training data.

The stored treatment is one JSON payload holding the pair ids in display order with their aligned
probabilities:

```json
{
  "schema": "designate.bt_set_disagreement.batch.v1",
  "pair_ids": ["pair:1:4", "pair:2:3", "pair:3:6"],
  "nominal_probabilities": [0.081, 0.047, 0.112],
  "conditional_probabilities": [0.081, 0.051, 0.128]
}
```

`nominal_probabilities` are each pair's probability under the distribution (also logged as
`assignment_probs`); `conditional_probabilities` are the probability of drawing that pair in its
slot given the pairs drawn before it.

## Responses

Each pair is an independently keyed observation (the model is an `ObservationStreamModel`). Its
outcome is `1` if the first item of the canonical pair (`i` in `pair:i:j`) won and `0` if the second
did. Outcomes can be submitted as the participant answers, with
[`POST /submit-observations`](../../reference/rest-api.md#post-submit-observations), so a participant
who leaves partway still contributes. A client that collects the whole batch first sends all its
pairs in one request to the same endpoint. Keyed observations are the only outcome format:
`POST /submit-response` answers `422` (`unsupported_for_model`) for this model.

Update thresholds count pair outcomes, not participants. Every update rebuilds the model from the
latest stored outcomes; a revised outcome replaces the old value and does not count as a new unit.

Use `updates.mode: response_barrier` when the outcome that reaches a threshold must close the old
assignment distribution before anyone else is assigned (see
[Configuration](../../reference/config-schema.md#updates)).

## Uniform fallback

A client that cannot reach the service (for example a survey page whose assignment request failed)
can draw its own batch uniformly without replacement over every pair and send it with its outcomes
as a `fallback_assignment` on `POST /submit-observations`. The service accepts it only if the
reported probabilities are exactly the uniform ones; see
[Uniform fallback assignments](../../reference/rest-api.md#uniform-fallback-assignments).
Fallback participants have no model version and are marked with `"assignment_method":
"browser_uniform_fallback"` in their raw data, so no covariate may be named `assignment_method`.

## Configuration

| Hyperparameter | Default | Description |
|---|---|---|
| `batch_size` | `15` | Distinct pairs per participant (at most the number of pairs) |
| `n_mc` | `250` | Posterior ranking pairs drawn per update |
| `ridge_lambda` | `0.3` | Ridge penalty of the Bradley--Terry fit |
| `exploration_floor` | `0.30` | Floor, as a multiple of the uniform probability (must be positive) |
| `initial_uniform_tasks` | `300` | Pair outcomes collected under uniform assignment |

At least three items are required. The model ignores covariates (`covariates: {}` is allowed) and
defines its own response format, so the config must not have an `outcome` block.

## See also

- [Ranking with Paired Comparisons](../../use/examples/pair-batch-ranking.ipynb) — Example notebook: a
  simulated study from the first batch to the held-out estimates
