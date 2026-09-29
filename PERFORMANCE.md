# Performance Profile of the Notebook-Style API

> Measured before the feature-graph refactor. Function names below (for example
> `normalize_covariates`, `preprocess_covariates`) refer to that version; their work is now done
> by `designate.preprocessing.Preprocessor` and `onorm.Graph`. The driver's workload is unchanged.

## How this was measured

Profiled with [tachyon](https://docs.python.org/3.15/library/profiling.sampling.html)
(`python -m profiling.sampling`, the new statistical sampling profiler in
Python 3.15's stdlib) at **10 kHz**, both `--mode=wall` and `--mode=cpu`,
against three synthetic workloads in `profiling/driver.py`:

| Mode | What it does | Scale |
| --- | --- | --- |
| `assign-loop` | `Experiment.assign(...)` per participant | n=10,000 |
| `assign-train-cycle` | assign → submit_outcome → train (×2) | 3,000 + 3,000 |
| `replay` | `analysis.replay.replay()` over an existing experiment | n=1,000, 50 reps |

The experiment shape mirrors `docs/examples/end-to-end.ipynb`: 3 discrete
treatments, 4 mixed-type covariates (Numeric, Numeric, Categorical, Boolean),
ThompsonSampling, in-memory SQLite + MemoryStorage. Wall vs CPU samples track
within 2% on every mode, so the workload is CPU-bound (no significant lock
contention or I/O blocking on the in-memory backends).

Reproduce (driven by `profiling/Makefile`, which encodes the Python 3.15
install, the source builds of the compiled deps, and the per-mode tachyon
invocations):

```bash
make -C profiling setup
make -C profiling all     # or: assign-loop, assign-train, replay individually

# inspect a binary profile in any tachyon view
profiling/.venv/bin/python -m profiling.sampling replay \
  --pstats --sort tottime -l 25 profiling/artifacts/assign-loop-wall.bin
```

Because Python 3.15 is still pre-release, none of the compiled dependencies
(`pydantic-core`, `numpy`, `scipy`, `pandas`, `fastdigest`) ship cp315 wheels
yet, so `make setup` builds them from sdist. This needs `gfortran` and
`libopenblas-dev` on the system (for numpy/scipy), and the Makefile passes a
couple of PyO3 / pythran build flags to work around pre-release toolchain
gaps — see its header comment. None of this affects the runtime hot paths
flagged below, which are all pure-Python code in `designate-core` and `onorm`.
Once 3.15 ships stable and these projects publish cp315 wheels, `make setup`
collapses to a plain `uv sync`.

## Headline numbers

Throughput:

| Mode | Total wall | Throughput |
| --- | --- | --- |
| `assign-loop` (n=10,000) | 5.59 s | **1,790 assigns/s** |
| `assign-train-cycle` (6,000 assigns + 2 trains) | 3.01 s | 2,100 assigns/s; train ≈ 7–14 ms |
| `replay` (1,000 × 50 reps = 50,000 assignments) | 26.0 s | **1,920 replay-assigns/s** |

Top frames by self-time, wall mode:

**`assign-loop`** (55,893 samples)

| % | self-time | frame |
| --- | --- | --- |
| 57.4% | 3.21 s | `models/thompson_sampling.py:160` (`compute_treatment_probs` — `self._rng.beta(...)`) |
| 8.0%  | 0.45 s | `models/thompson_sampling.py:169` (`counts[labels[idx]] += 1`) |
| 4.3%  | 0.24 s | `models/thompson_sampling.py:168` (`for idx in winners:`) |
| 3.7%  | 0.20 s | `models/base.py:202` (`assign_treatment` — `rng.choice(..., p=weights/...)`) |
| 3.3%  | 0.18 s | `models/base.py:201` (`getattr(self, "_rng", np.random.default_rng())`) |
| 3.0%  | 0.17 s | `numpy/.../fromnumeric.py:54` (`_wrapfunc` for `np.argmax`) |
| 2.4%  | 0.13 s | `db/base.py:171` (`self._conn.execute(sql, all_vals)`) |

**`replay`** (272,735 samples)

| % | self-time | frame |
| --- | --- | --- |
| 50.9% | 13.88 s | `models/thompson_sampling.py:160` (Beta sampling) |
| 18.2% | 4.97 s | `models/thompson_sampling.py:169` (`counts[...] += 1`) |
| 8.8%  | 2.40 s | `models/thompson_sampling.py:168` (Python `for` over winners) |
| 4.0%  | 1.10 s | `numpy fromnumeric.py:54` (`np.argmax` wrapper) |
| 3.2%  | 0.87 s | `models/base.py:202` (`rng.choice` with `p=`) |

In **`assign-train-cycle`** the training itself is ≈45 ms total over both
trains (1.6% of wall) — ThompsonSampling has a closed-form conjugate update,
so train is genuinely cheap at this scale and the picture is identical to
`assign-loop`.

Combined, the three lines `thompson_sampling.py:{160,168,169}` account for
**~70% of every workload**. The hot path is overwhelmingly the per-assign
Monte Carlo simulation inside `compute_treatment_probs`, not preprocessing,
not normalization, not the database, not serialization.

## Findings

**1. `compute_treatment_probs` does fixed-cost 1,000-sample Monte Carlo on every
assign and every replay step.**
`models/thompson_sampling.py:156` hard-codes `n_samples = 1000`, then draws a
size-1000 Beta sample for each arm (`:160`), stacks them, runs `np.argmax`, and
counts winners with a Python `for` loop (`:168-169`). For K=3 arms that is
3,000 random draws per assignment. The MC simulation is only there to
estimate marginal probabilities; the actual treatment assignment then resamples
via `rng.choice(..., p=...)` on top of those probabilities (`models/base.py:202`).

**2. The winner-counting loop is Python-level.**
`thompson_sampling.py:168-169` iterates the `winners` array in Python and
indexes a dict (`counts[labels[idx]] += 1`). With `n_samples=1000` and 3 arms
this is 1,000 dict writes per assign — together 12.3% of total wall time in
`assign-loop` and 27.0% in `replay`.

**3. `replay.run_replication` computes Thompson probabilities twice per
participant.**
`analysis/src/analysis/replay.py:202` calls `model.compute_treatment_probs(...)`
to record marginal probs, and `analysis/src/analysis/replay.py:207` then calls
`model.assign_treatment(...)`, which internally re-runs
`compute_treatment_probs` again (`designate/src/designate/models/base.py:197`).
For Thompson Sampling that's a second 3,000-draw MC per participant per
replication. ~50% of replay's CPU time is paid twice for the same information.

**4. `BaseModel.assign_treatment` re-derives the RNG and recomputes weights on
every call.**
`models/base.py:201-202` does `getattr(self, "_rng", np.random.default_rng())`
on every assign (creates a fresh Generator on the fallback path, an attribute
lookup in the normal path) and then builds `weights = np.array([probs[t] for
t in treatments])` and `rng.choice(..., p=weights/weights.sum())`. With probs
already summing to 1, the division is redundant; with K=3, calling
`rng.choice` with a `p=` array is heavier than a simple `searchsorted` over
a cumulative sum.

**5. `_encode_covariate` does a per-call lazy import of validation classes.**
`designate/src/designate/preprocessing.py:313` (`from designate.config.schema
import NumericValidation`) and `:328` / `:347` (`CategoricalValidation`) are
re-evaluated on every assign. After the first call the module is cached in
`sys.modules` so the cost is bounded, but it still appears as live frames at
~0.5% wall in `assign-loop`. Same module, three other names, are already
top-level imports at `preprocessing.py:11-22`.

**6. `_encode_categorical` allocates a 1-element numpy array per call.**
`preprocessing.py:377` (`encoded = onehot.transform(np.array([float(idx)]))`)
constructs a one-element float array for every categorical encode. With one
categorical covariate and 10,000 assigns, that's 10,000 unnecessary
allocations. ~0.6% wall in `assign-loop`.

**7. `db.upsert_participant` commits SQLite per call.**
`designate/src/designate/db/base.py:172` calls `self._commit()` after every
upsert, including in `:_commit` defined at `:271`. For the in-memory backend
this is cheap but visible (2.4% wall in `assign-loop`, 3.8% in
`assign-train-cycle` because outcomes also upsert). On disk-backed SQLite or
Postgres this would dominate.

**8. Normalization and preprocessing are not currently bottlenecks.**
At the shapes profiled, `normalize_covariates`, `preprocess_covariates`,
`covariates_to_array`, and the onorm `StandardScaler.transform` each take
0.3–0.7% of wall time in `assign-loop` and `replay`. The headline (1.8 k/s
throughput) is set by `compute_treatment_probs`; everything else is a
rounding error until that's fixed.

**9. Train and load_model are not hotspots.**
`ModelUpdateService.train` accounts for 1.6% of wall in `assign-train-cycle`
(45 ms over two trains and 6,000 records). `serialize_model` and
`storage.save_model` are similarly small. The conjugate update for Thompson
Sampling is genuinely O(n) over participants and fast.

## Remediation tasks

Ordered by expected impact on `assign` / `replay` throughput.

- **Replace per-assign Monte Carlo with one Beta sample per arm, picked by
  `argmax`.** `designate/src/designate/models/thompson_sampling.py:145-172`
  (`ThompsonSamplingModel.compute_treatment_probs`). The current 1,000-sample
  MC is only needed to *estimate marginal probabilities* for analytics; for
  the assignment itself, draw one Beta from each arm and return the argmax —
  that is canonical Thompson Sampling and ~1,000× cheaper. Split into two
  methods (`sample_treatment` for assignment, `compute_treatment_probs` kept
  for replay/diagnostics, run lazily). Expected: ~4-5× speedup on
  `assign-loop` throughput.

- **Vectorize the winner-counting loop in `compute_treatment_probs`.**
  `designate/src/designate/models/thompson_sampling.py:166-172`. Replace the
  Python `for idx in winners` / `counts[labels[idx]] += 1` body with
  `counts = np.bincount(winners, minlength=len(labels))` then build the dict
  once. Removes 12% wall in `assign-loop` and 27% in `replay` even before
  task #1. Expected: ~1.15× standalone, additive with #1.

- **Stop double-computing probabilities in `run_replication`.**
  `analysis/src/analysis/replay.py:201-207`. Today line 202 calls
  `compute_treatment_probs`, then line 207 calls `assign_treatment` which
  internally recalls `compute_treatment_probs` (via `models/base.py:197`).
  Add a `BaseModel.assign_from_probs(probs)` (or have
  `compute_treatment_probs` cache the last result on the model and
  `assign_treatment` reuse it), and have replay call the cheap path. Expected:
  ~2× speedup on `replay` after #1, ~1.05× before.

- **Make `n_samples` configurable on `ThompsonSampling` instead of hard-coded
  `1000`.** `designate/src/designate/models/thompson_sampling.py:156`. After
  task #1 `n_samples` only matters for diagnostic probability estimation;
  default lower (e.g. 200) and let users opt into higher precision. Expected:
  proportional reduction on whatever assigns still go through the MC path.

- **Drop redundant work in `BaseModel.assign_treatment`.**
  `designate/src/designate/models/base.py:200-202`. Cache `self._rng` once at
  construction (no `getattr` fallback per call), avoid `weights/weights.sum()`
  when probs are already normalized, and replace `rng.choice(..., p=)` with a
  cumulative-sum + `searchsorted` for K small. Expected: ~6-7% wall in
  `assign-loop`.

- **Lift validation imports in `preprocessing.py` to module top-level.**
  `designate/src/designate/preprocessing.py:313`, `:328`, `:347`, and `:436`
  all do `from designate.config.schema import {Numeric,Categorical}Validation`
  inside hot functions. These classes are already imported neighbors of
  `CovariateConfig` etc. at the top of the same file (`:11-22`); just add
  them to that block and delete the inline imports. Expected: small
  constant-factor on every assign.

- **Reuse a pre-allocated 1-element scratch array in `_encode_categorical`.**
  `designate/src/designate/preprocessing.py:377` and `:382`. Allocate one
  `np.empty(1, dtype=np.float64)` per encoder (or pass through an `int`
  index — `OneHotEncoder.transform` may not need a numpy array at all for
  K=1). Expected: small but cumulative across categorical-heavy schemas.

- **Batch the per-assign SQLite commit into a single transaction.**
  `designate/src/designate/db/base.py:172`, `:247`, `:271-273`. Today every
  upsert commits. Expose a `flush_every: int | None` or a context manager so
  callers running a tight `assign` loop (notebook, replay, batch import) can
  amortize the commit. Replay in particular materializes an experiment by
  driving `assign` 1,000+ times; a single commit at the end would make that
  setup phase nearly free on disk-backed backends. Expected: minor on
  in-memory SQLite, large on `sqlite:///path` and Postgres.

- **Avoid serializing `raw_data` and `processed_data` JSON on every assign
  when the caller is only going to need `treatment` immediately.**
  `designate/src/designate/db/base.py:134-141` (`json.dumps(val)` in the
  upsert loop) shows up at ~0.6% wall in `assign-loop`. Either skip JSON
  columns the caller hasn't supplied (already partly true) or defer
  serialization to the storage layer when the values are simple enough to
  stay structured. Expected: small constant-factor.

## Out of scope / non-issues

These were inspected and are *fine* at the shapes profiled — don't redo this
work without a different workload first:

- **Pydantic config validation.** `_build_config` runs once per Experiment;
  not a hot path.
- **`covariates_to_array` and `get_feature_order`.** Together <1% of wall in
  every mode. The list comprehension + `np.array` builds a 6-element float
  array; not worth optimizing.
- **`onorm.StandardScaler.transform` / `Pipeline.partial_fit_transform`.**
  ~0.3-0.5% of wall in modes that exercise normalization. The Welford update
  is already vectorized.
- **Model serialization (`serialize_model` / `to_dict`) and storage save.**
  Sub-millisecond per train at this scale.
- **Lock contention in `AssignmentService`.** Wall-vs-CPU difference is <2%
  for every mode, so the lock-hold portion is well below the noise floor.
  Re-evaluate under concurrent runner traffic, not from notebook code.
- **Initial model seeding and `AssignmentService.load_model`.** One-time
  costs at Experiment construction; the profiler sees them but they are not
  per-assign.
- **Replay's `n_jobs>1` ProcessPoolExecutor path.** Not exercised here
  (driver runs `n_jobs=1` so tachyon's sampler sees the full call tree).
  Worth a separate profiling pass once the single-process inner loop is
  cleaned up.
