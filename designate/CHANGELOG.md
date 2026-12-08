# Changelog

All notable changes to `designate-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-08

### Added

- `ContextFreeModel`, `BaseModel.prepare()` and `version_rng()` for custom models: work that depends
  only on the model version is computed once per version, from a generator keyed by the experiment
  seed and the version's training data.
- `thompson_sampling` takes `n_mc` (default 10,000), the posterior draws per arm used to compute a
  version's probabilities.
- `designate.services.due_update`, `update_kind` and `build_version`: the update rule and version
  building production uses, shared with replay.

### Changed

- **Breaking:** Thompson Sampling, Double Thompson Sampling and Tsallis-INF compute their assignment
  probabilities once per model version and store them with it; Linear Thompson Sampling draws its
  posterior samples once per version. Requests no longer run Monte Carlo, and every participant
  under a version logs the same probabilities (for Linear TS, the same for the same covariates).
  Assignments differ from 0.1.0 for the same seed, and model blobs use `format_version` 3, so 0.1.0
  blobs are rejected.
- `designate-core` declares its direct dependency on `scipy`.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-core-v0.2.0...HEAD
[0.2.0]: https://github.com/passexp/designate/compare/designate-core-v0.1.0...designate-core-v0.2.0
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-core-v0.1.0
