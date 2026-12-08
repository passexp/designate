# Changelog

All notable changes to `designate-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `ContextFreeModel`, and `BaseModel.prepare()` / `version_rng()` for custom models: work that
  depends only on the model version is computed once per version, when it is built or loaded, from
  a generator keyed by the experiment seed and the version's training data.
- `thompson_sampling` takes an `n_mc` hyperparameter (default 10,000): the posterior draws per arm
  used to compute a version's assignment probabilities.
- `designate.services.due_update` and `update_kind` (the update rule `MonitorService` applies and the
  kind of version it leads to) and `build_version` (how `ModelUpdateService` builds each kind of
  version), so the replay engine follows production exactly.

### Changed

- `thompson_sampling`, `double_thompson_sampling`, `tsallis_inf` and `fixed_probability` compute
  their assignment probabilities once per model version, in the background update, and store them
  with the version; assignment requests read them instead of recomputing them (Thompson Sampling
  previously ran 1000 Monte Carlo draws per arm on every request). Every participant assigned under
  a version logs the same `assignment_probs`.
- `linear_thompson_sampling` draws its `n_mc` posterior weight vectors once per model version; a
  request scores the participant's covariates against them. Its logged probabilities depend only on
  the version and the covariates.
- Because these Monte Carlo draws no longer use the participant's random generator, the same seed
  and participant can be assigned a different treatment than in 0.1.0 under Thompson Sampling,
  Double Thompson Sampling and Linear Thompson Sampling, and `replicate` reports mismatches for
  their data logged by 0.1.0.
- The assignment service refuses to serve a Thompson Sampling, Double Thompson Sampling or Linear
  Thompson Sampling version stored by 0.1.0, so an upgraded experiment never assigns under the new
  policy with a version id from the old one. Finish those experiments with 0.1.x. Model blobs record
  a `policy_version` (see the custom-models guide); `deserialize_model` still loads old blobs for
  analysis, and other models are unaffected. Blobs of a model with a later policy have
  `format_version` 3, which 0.1.0 refuses, so a worker still on 0.1.0 (during a rolling upgrade or
  after a rollback) cannot serve a new version under the old policy either.
- `designate-core` declares its direct dependency on `scipy`.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-core-v0.1.0...HEAD
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-core-v0.1.0
