# TODO

Granular tasks for this project. Schema:

- Each task is a single `##` heading (the title) followed by a 1–3 sentence description.
- The description names the file(s) and (where useful) line numbers, and states the expected outcome.
- Tasks must be specific enough to act on without further scoping.
- **Delete the entry when the task is complete.** Do not check it off, do not strike it through.

---

## Load observations as of a Dolt ref

`analysis/src/analysis/snapshots.py` `load_participants_at` reads only the `participants` table
(`DoltBackend.query_participants_as_of`), so the `ParticipantData` it returns has no `observations`
for `bt_set_disagreement` and `pairwise_rank_then_evaluate`. Add `query_observations_as_of(ref, fields)`
to `designate/src/designate/db/dolt.py` and pass its rows to `ParticipantData.from_rows`, so a
snapshot also carries the outcome values a version actually trained on (before later revisions).

## Make response-barrier updates safe across runner replicas

`updates.mode: response_barrier` serializes assignments, submissions and updates with the
process-local `asyncio.Lock` in `runner/src/runner/orchestration.py`, so two replicas sharing a
database can each assign from the old version after a threshold. Take a database-level lock (e.g. a
PostgreSQL advisory lock) around the same sections, or refuse to start a barrier experiment whose
database another runner is using; until then the docs say to run one replica.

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

## Implement or delete the unused schema surface

`treatments.structure: factorial` and `continuous` parse but are rejected when the config is
loaded (`config/schema.py`, `ExperimentConfig._check`), and the `balancer` and `outcome` blocks are
validated and never read by any service. Both are currently marked reserved in `docs/reference/config-schema.md`.

## Add a security boundary to the runner

`runner/src/runner/main.py` adds only `RequestLoggingMiddleware` — no authentication, authorization,
or rate limiting on any endpoint, including `POST /train` and `GET /schema`.
`docs/guides/deployment.md` warns about this; the runner should offer at least optional API-key auth.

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

## Make `Experiment` usable with the pair-batch models

`Experiment` (`designate/src/designate/experiment.py`) has no `updates` argument, so
`pairwise_rank_then_evaluate` fails config validation (`final_update_at` must equal
`transition_after_observations`), and `train()` is a manual rebuild that applies no thresholds and
no `final_update_at` freeze (only `MonitorService`, driven by the runner, does). Add `updates=` and
make submissions run the due update with the same `MonitorService` decision as the runner's
`response_barrier` mode, first checking whether a `train()` after the freeze is refused anywhere;
export `BTSetDisagreement` / `PairwiseRankThenEvaluate` aliases; expose
`register_uniform_fallback`; and decide whether `assign` / `get_treatment` return a typed batch
instead of a `DiscreteAssignment` with a JSON-string label. Then move
`docs/examples/pair-batch-ranking.ipynb` off the service layer.

## Use one link style in the example notebooks

`docs/examples/pair-batch-ranking.ipynb` links to other pages with site URLs
(`../../guides/models/bt-set-disagreement/`), which work in the built site but not on GitHub. The
other notebooks in `docs/examples/` (e.g. `end-to-end.ipynb`, `experiment-api.ipynb`) use `.md` and
`.ipynb` paths, which mkdocs-jupyter does not rewrite, so they are dead links in the built site
(`mkdocs build --strict` does not report them). Pick one style that works in the site, apply it to
every notebook, and add a check of notebook links to the docs build.

## Make assignment concurrency finer than one lock

`AssignmentService.assign` (`designate/src/designate/services/assignment.py`) holds one lock
around the duplicate check, the feature-graph update, the model call and the database write, so
assignments are serialized and `MAX_WORKERS` adds no assignment throughput. Measure the lock's
share of latency under the runner, then split it (e.g. a per-participant guard for duplicates plus
a short critical section for preprocessor and model state) only if it matters.

## Bound the cost of loading an assignment-time model

`AssignmentService._catch_up` re-queries every assigned participant each time a BWD version is
loaded, to absorb assignments made after it; this is O(assigned units) per refresh. Query only
rows beyond the version's `n_training_samples` (e.g. an `OFFSET`, or an assignment sequence
number stored on each row) once experiments are large enough for this to show up.

## Open the docs site to search engines when the early status is lifted

The site is deliberately closed to crawlers and search indexes while Designate is in early access.
To reopen it, delete `docs/robots.txt`, delete the `X-Robots-Tag` rule in `docs/_headers`, and remove
the `<meta name="robots">` tag from `docs/overrides/main.html`; then confirm the deployed
`/robots.txt` and response headers no longer block indexing.

## Test dependency lower bounds weekly

CI only tests the newest locked versions, so lower bounds like `numpy>=1.26` (onorm, designate-core,
designate-analysis), `fastapi>=0.117` and `uvicorn[standard]>=0.24` (runner) are never re-verified.
Add a weekly scheduled workflow (`on: schedule` plus `workflow_dispatch`, not on PRs) in
`.github/workflows/` that runs `uv sync --all-packages --all-extras --resolution lowest-direct` and the
full pytest suite on Python 3.12; when it fails, raise the offending bound deliberately.

## Stop Dependabot raising lower bounds in published packages

The uv entry in `.github/dependabot.yml` uses the default versioning strategy, which raised floors to
the newly locked versions in #115 and #116 (reverted by hand). Confirm Dependabot supports
`versioning-strategy: lockfile-only` for the uv ecosystem and set it, so PRs only bump `uv.lock`. Do
this together with the weekly lowest-direct test above, so the bounds stay verified.

## Decide and document where users go for support

There is no support channel: GitHub Discussions is disabled and the repo has no `SUPPORT.md`, so
questions land in issues or nowhere. Choose a channel (enable Discussions with Q&A and Ideas
categories, or name another venue), add a root `SUPPORT.md` that routes questions to it, bugs and
feature requests to the issue forms, and vulnerabilities to `SECURITY.md`, and add the channel as a
`contact_links` entry in `.github/ISSUE_TEMPLATE/config.yml` and to the docs site's development section.

## Mint a Zenodo DOI for every release and make the project citable

Enable the Zenodo GitHub integration for `passexp/designate` so each GitHub release created by
`.github/workflows/publish.yml` is archived with a version DOI under one concept DOI; add a
`.zenodo.json` (title, creators with ORCIDs, license, keywords) so per-package releases are
described consistently. Add a root `CITATION.cff` (authors, concept DOI, preferred citation) so
GitHub shows "Cite this repository", put the DOI badge and a "Citing Designate" section in
`README.md` and the docs, and add the `CITATION.cff` version and date bump to the Releasing steps
in `CONTRIBUTING.md`.
