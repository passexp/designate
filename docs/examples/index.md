# Examples

Each example is a Jupyter notebook, executed when this site is built, so the
outputs come from the current release. All of them run locally: read them
here, or download the `.ipynb` from GitHub and run it yourself.

## Start Here

- [End-to-End Experiment](end-to-end.ipynb) — The complete lifecycle in one
  notebook: design an experiment, assign participants, collect outcomes,
  retrain the model, and analyze the results. Start with this one.
- [The Experiment API](experiment-api.ipynb) — A slower tour of the high-level
  `Experiment()` API: defining covariates and treatments, assigning, looking up
  probabilities.

## By Experiment Type

- [Covariate-Balanced Assignment](bwd-assignment.ipynb) — For when treatment
  groups need to stay balanced on covariates, even in small samples. Uses the
  Balancing Walk Design to keep groups comparable as participants stream in.
- [Contextual Bandits](linear-ts-assignment.ipynb) — For when participants
  respond differently and assignment should depend on covariates. Uses Linear
  Thompson Sampling to learn per-arm outcome models.
- [Adversarial Bandits](tsallis-inf-assignment.ipynb) — For when outcomes may
  drift over time. Uses Tsallis-INF, which makes no stationarity assumptions.
- [Ranking with Paired Comparisons](pair-batch-ranking.ipynb) — For when
  participants compare pairs of items and the goal is to find the best few.
  Uses Pairwise Rank Then Evaluate: an adaptive Bradley–Terry selection stage
  (BT Set-Disagreement), then a balanced evaluation of the selected items.

## Advanced

- [Services & Backends](power-user.ipynb) — Drops below the `Experiment()`
  API: wire up services, databases, and storage backends directly. For
  embedding designate into your own infrastructure.

## Analysis on a Live Deployment

The analysis package ships a
[getting-started notebook](https://github.com/passexp/designate/blob/main/analysis/notebooks/getting_started.ipynb)
that connects to a running deployment: it loads real participant data, replays
assignments, and queries historical database states. It is not rendered here
because it needs a live database. It is mounted automatically into the
JupyterLab environment described in
[Deploying the Analysis Environment](../guides/deployment.md#deploying-the-analysis-environment).
