# Reproducibility

Designate is built so that an experiment can be reconstructed after the fact: which model version
assigned each participant, with what probabilities, from which data. Three records make this
possible, all written by the server as the experiment runs:

- **Logged propensities.** Every assignment stores the probability vector in force when it was
  made (`assignment_probs`). These are the factual propensities that IPW and AIPW estimators need;
  see [Logged assignments and factual propensities](../use/analysis/data-and-replay.md#logged-assignments-and-factual-propensities).
- **Model versions.** Every version's model and feature-graph state is stored, and each response
  records the first version that learned from it (`trained_version`); see
  [Model Versions & Updates](model-versions.md).
- **Keyed randomness.** Each assignment's random draw depends only on the experiment seed, the
  participant and the model version, so it can be repeated exactly.

[What Gets Recorded](index.md#what-gets-recorded) lists the records in full.

## Replay

Replay re-runs the assignment process over the recorded participants, in the order they
arrived. It reuses what production logged: each participant's output features
(`processed_data`), the version that assigned them and the version that first learned from
their response. Two things make this reproducible:

- **Keyed randomness.** Every assignment draws from a generator keyed by
  `(experiment seed, participant_id)`, so it depends only on the model version's state, the
  output features and the participant — not on restarts, reloads or which process served it. The
  experiment seed is stored in every model blob (`experiment_seed(db, storage)`).
- **The logged update schedule.** `Schedule.from_db` reads which responses each version
  learned from (`trained_version`), so the simulation rebuilds every version exactly as the
  update service did.

Replay has two uses:

- **Exact replication** (`replicate`): with the production seed, nothing differs from
  production, so every simulated treatment and probability must equal the logged one. Use
  it to audit an experiment.
- **The randomization distribution under the sharp null** (`replay`): the same simulation
  with other seeds. Responses are held fixed — each participant's logged response is reused
  whatever treatment the simulation assigns, which is exactly the sharp null
  $Y_i(a) = Y_i$ for all $a$. Evaluate a test statistic on each replication for
  randomization inference, or read the marginal assignment probabilities of the design.

!!! danger "Replay probabilities are not IPW propensities"

    The marginal probabilities from `replay` average over counterfactual histories
    generated under the sharp null. Adaptive-inference results (Hadad et al., Zhan et al.)
    condition on the realized history; use the logged `assignment_probs` for weighting.

Double Thompson Sampling logs the winner of the pair actually shown, which means nothing for a
different pair, so it supports exact replication only: `replay` raises `ValueError` as soon as a
simulated pair differs from the logged one for a participant whose response is learned from.
The same holds for `bt_set_disagreement` and `pairwise_rank_then_evaluate`, whose outcomes are
keyed by the pairs of the logged batch.

For those two models, `Schedule.from_db` also reads which version first learned from each
observation, and replication rebuilds every version from the observations in the order they
were first recorded, as the update service does. `pairwise_rank_then_evaluate` participants
get their position within the frozen version, so the evaluation schedule is reproduced. A
participant registered through a [uniform fallback](../reference/rest-api.md#uniform-fallback-assignments)
was not assigned by any version and keeps its logged batch.

## Time Travel

Standard analysis tools reconstruct experiment timelines from participant
timestamps: "these 50 participants were assigned before model version X, these
30 after." Timestamps alone do not show the exact database state at each
model boundary — which responses had arrived, which had been used by a version
(`trained_version`), and what each row held at that moment.

With a `dolt://` database, every new model version is followed by a Dolt commit
that captures the **exact database state** at that point.
When you query `participants AS OF <commit>`, you get precisely the rows that
existed when that commit was created — no interpolation, no guesswork.

## In Practice

- [Data Extraction & Replay](../use/analysis/data-and-replay.md) — load the data, replicate an experiment, compute the sharp-null distribution
- [Time-Travel Snapshots](../use/analysis/time-travel.md) — query the database as of any model version
