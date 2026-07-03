# Examples

Every example on this page is a Jupyter notebook that is **executed when the
site is built** — the outputs you see are real, produced by the current
release. Each notebook is self-contained and runnable locally: click through to
read it, or download the `.ipynb` from GitHub and run it yourself.

## Start Here

- [End-to-End Experiment](end-to-end.ipynb) — The complete lifecycle in one
  notebook: design an experiment, assign participants, collect outcomes,
  retrain the model, and analyze the results. If you read one example, read
  this one.
- [The Experiment API](experiment-api.ipynb) — A gentler tour of the high-level
  `Experiment()` API: defining covariates and treatments, assigning, looking up
  probabilities.

## By Experiment Type

Pick the example that matches the design problem in front of you:

- [Covariate-Balanced Assignment](bwd-assignment.ipynb) — *"I need treatment
  groups balanced on covariates, even with small samples."* Uses the Balancing
  Walk Design (BWD) to keep groups comparable as participants stream in.
- [Contextual Bandits](linear-ts-assignment.ipynb) — *"Different participants
  respond differently — I want assignment personalized to covariates."* Uses
  Linear Thompson Sampling to learn per-arm outcome models.
- [Adversarial Bandits](tsallis-inf-assignment.ipynb) — *"Outcomes may drift or
  be adversarial over time."* Uses Tsallis-INF, which makes no stationarity
  assumptions.

## Advanced

- [Services & Backends](power-user.ipynb) — Drop below the `Experiment()` API:
  wire up services, databases, and storage backends directly. For users
  embedding designate into their own infrastructure.

## Analysis on a Live Deployment

The analysis package ships a
[getting-started notebook](https://github.com/passexp/designate/blob/main/analysis/notebooks/getting_started.ipynb)
that connects to a **running deployment** — it loads real participant data,
replays assignments, and time-travels through database history. It isn't
rendered here because it needs a live database; it's mounted automatically into
the JupyterLab environment described in
[Deploying the Analysis Environment](../guides/deployment.md#deploying-the-analysis-environment).
