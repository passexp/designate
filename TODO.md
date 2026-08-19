# TODO

Granular tasks for this project. Schema:

- Each task is a single `##` heading (the title) followed by a 1–3 sentence description.
- The description names the file(s) and (where useful) line numbers, and states the expected outcome.
- Tasks must be specific enough to act on without further scoping.
- **Delete the entry when the task is complete.** Do not check it off, do not strike it through.

---

## Scale Thompson Sampling's Monte Carlo draw count to the update cadence

`thompson_sampling.py` (~lines 157–173) hardcodes 1000 posterior draws per probability computation
regardless of update configuration — a known hotspot from the tachyon profiling. There is no closed
form for P(argmax) over Beta posteriors, so simulation is right in general, but the draw count should
follow the retraining cadence: with per-unit retraining, a single draw implements exact probability
matching, and the unit count constrains the approximation anyway. Constraint: the MC vector doubles as
the logged `assignment_probs`, so `n` draws quantize propensities to multiples of 1/n and a single
draw logs degenerate 0/1 propensities that violate IPW positivity — choose a rule (e.g., `n` matched
to expected units per model version with a floor for inference resolution) and document the trade-off
on the model page.

## Fix BWD/Linear TS covariate dimension in the `Experiment` API

`_model_to_config` (`experiment.py:399-412`, `440-455`) sets `D = len(numeric_names)`, counting only
`Numeric`/`Integer` covariates, but `AssignmentService` passes the full processed feature vector from
`get_feature_order`, which expands one-hot categoricals into one column per level. Any `Experiment`
using BWD or Linear TS with a categorical covariate raises `ValueError: matmul: Input operand 1 has a
mismatch in its core dimension` on the first `assign()`. Use `len(get_feature_order(config))` instead.

## Derive treatment labels and feature dimensions from experiment config

`ModelUpdateService` builds models with `model_cls(**config.model.hyperparameters)`
(`model_update.py:87`, `124`) and injects nothing else, so YAML configs must repeat
`treatment_labels` and `D` even though they appear under `treatments` and `covariates`. Omitting them
is silent for `fixed_probability`, which falls back to `["Control", "Treatment1", "Treatment2"]`.
`analysis/replay.py:_build_model` already does this injection — lift that logic into the service.
Until then `docs/guides/configuration.md` documents the duplication as required.

## Give batch update and full retrain independent counters

`MonitorService.check_thresholds` compares one count — responses since the latest checkpoint — to
both `batch_size` and `retrain_threshold`, and `ModelUpdateService.batch_update` inserts a checkpoint
(`model_update.py:244`). With the defaults the counter resets at 50 and never reaches 500, so
automatic full retrains cannot occur. Track retrain eligibility against the last *full retrain*
rather than the last checkpoint, then remove the warning in
`docs/reference/environment-variables.md`.

## Decide whether DTS gets a real pairwise API

`DoubleThompsonSamplingModel` takes no `treatment_labels`, so a config-built model has an empty arm
set; `train` pairs adjacent rows of the training data as synthetic duels (`dts.py:72`); and
`partial_fit` wants `"A,B"` / `±1` while `batch_update` passes a single label and a raw outcome, so
every incremental update raises and silently falls back to full retrain. Either add pair-valued
assignment and duel feedback, or remove DTS from `ModelType`. It is currently documented as
experimental and unusable.

## Fix or remove the IPW path in `analysis/replay.py`

`run_replication` (`replay.py:196-217`) assigns a counterfactual treatment and then calls
`partial_fit` with the participant's factual response under that treatment, which is invalid without
a sharp null or an outcome model. The docs no longer recommend replay output as IPW propensities;
decide whether to add an explicit potential-outcome model or to scope replay permanently to
design diagnostics.

## Implement or delete the unused schema surface

`treatments.structure: factorial` and `continuous` validate but are rejected by `_discrete_labels`
(`experiment.py:462`); the `balancer` block is validated and never read by any service; and
`register_model` cannot extend the closed `ModelType` enum, so custom models are not selectable via
`model.type`. All three are currently marked reserved in `docs/reference/config-schema.md`.

## Add a security boundary to the runner

`runner/src/runner/main.py` adds only `RequestLoggingMiddleware` — no authentication, authorization,
or rate limiting on any endpoint, including `POST /train` and `GET /schema`. `/health` (line 340)
checks the database but returns `healthy` with `model_version: null` when no model has loaded.
`docs/guides/deployment.md` now warns about all of this; the runner should offer at least optional
API-key auth and a model-readiness check.

## Fix `DATABASE_URL` precedence in the Compose files

`runner/docker-compose.yml` and `analysis/docker-compose.yml` both set `DATABASE_URL` under
`environment:`, which Compose gives precedence over `env_file: .env`. Users following the managed-
PostgreSQL instructions set it in `.env` and are silently ignored. Also, `DOLT_PASSWORD` is only
interpolated into the runner's URL — the `doltgresql` service never requires a password. Move
`DATABASE_URL` to a default in `.env.example` and configure DoltgreSQL auth when `DOLT_PASSWORD` is
set.

## Restructure the docs site around the experiment lifecycle

Replace the current `nav` in `mkdocs.yml` (Get Started / Examples / Guides / Reference / Development)
with the lifecycle tree: Evaluate → Start → Design an Experiment → Integrate → Deploy and Operate →
Analyze and Audit → Reference and Extend, service path before Python-library path. Split
`docs/getting-started.md` into separate service and library tutorials, and split
`docs/guides/deployment.md` (589 lines) into architecture, security, monitoring, backup/restore, and
upgrade/rollback pages. Add `redirects` entries for every moved page. **Blocked on** the capability
matrix — the "Evaluate" section is built around it, so do that first.

## Add an experiment-design checklist page

New page under the "Design an Experiment" section covering units and exposure, treatment
immutability, eligibility, missing and delayed outcomes, covariate leakage, stopping rules, and
rollback. Nothing in `docs/` currently covers these; the closest is the SUTVA paragraph in
`docs/guides/models/index.md`, which should link to the new page rather than duplicating it.

## Give every model page the same structure

The six pages under `docs/guides/models/` currently vary in structure and depth. Standardize on: what
it does; required action and feedback contract; exact Designate implementation; update behavior in
the service; assumptions; guarantees and non-guarantees; differences from the primary paper;
inference implications; configuration; primary references. `bwd.md`, `tsallis-inf.md`,
`thompson-sampling.md`, and `double-thompson-sampling.md` already carry most of this content from the
correctness pass — the work is reordering and filling gaps in `fixed-probability.md` and
`linear-thompson-sampling.md`. **Partly blocked on** the DTS pairwise-API decision, which determines
that page's "differences from the primary paper" section.

## Write a standalone inference chapter

Create a page defining estimands, factual propensities, sequential randomization, consistency,
interference, positivity, delayed and missing outcomes, and the differences among Horvitz–Thompson,
Hájek, and AIPW estimators. The propensity and estimator material currently lives in
`docs/guides/analysis/data-and-replay.md` under "Logged assignments and factual propensities"; move
it there and leave a link, so model pages can cite one canonical treatment instead of repeating
per-model inference caveats.

## Generate the REST and configuration references from source

`docs/reference/rest-api.md` (187 lines) is hand-maintained against `runner/src/runner/main.py`, and
`docs/reference/config-schema.md` against `designate/src/designate/config/schema.py`; both drift
silently. Generate the REST page from the app's OpenAPI output and the config page from the Pydantic
models. Pairs with the documentation-drift CI task.

## Add Python API reference pages for designate, analysis, and onorm

`mkdocstrings` is already configured in `mkdocs.yml` with the numpy docstring style, but only
`docs/reference/onorm-api.md` (39 lines) uses it. Add generated API pages for the `designate` and
`analysis` packages, expand the onorm page beyond its current stub, and document the database and
model-artifact schemas — `docs/development/internals.md` covers the DoltgreSQL backend but not the
serialized model envelope written by `serialize_model`.

## Expand the package READMEs and de-duplicate examples

`designate/`, `onorm/`, `runner/`, and `analysis/` each have a minimal README; these are what PyPI
shows. Give each one a purpose statement, install line, and a runnable example. Then replace the
YAML and Python snippets duplicated across `getting-started.md`, `guides/configuration.md`, and
`reference/config-schema.md` with a single set of canonical tested snippets included via
`pymdownx.snippets`, which is already enabled.

## Apply the declarative writing standard across docs

State behavior before rationale; replace "reasonable," "robust," "easy," and "the right choice" with
concrete conditions; place limitations beside the feature they constrain; qualify "exact," "always,"
"unbiased," "optimal," and "guaranteed"; use one term per lifecycle event (assignment, response,
update, checkpoint, retrain, replay). Keep tutorials procedural, guides explanatory, references
exhaustive. Do this last — after the restructure, so pages are not edited twice.

## Add documentation-drift CI

Extend the workspace workflow in `.github/workflows/` to build MkDocs strictly and execute notebooks,
extract and validate every published YAML config against `ExperimentConfig`, exercise canonical
examples against a real runner lifecycle, compare endpoint examples with OpenAPI, smoke-test Compose
environment precedence, and check links, anchors, and primary-paper URLs. Add a claim ledger mapping
each algorithm claim to its paper, code path, and conformance test — `TestBWDPaperConformance` and
`TestTsallisInfPaperConformance` are the model for the rest.
