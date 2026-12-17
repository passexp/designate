# Changelog

All notable changes to `designate-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** the experiment config and Python API use one feature vocabulary. Raw features
  (what the client sends) are declared under `raw_features:` (was `covariates:`), the feature
  graph's nodes under `transforms:` (was `features:`), and `output:` names the output features
  passed to the assignment model. `Experiment(raw_features=..., transforms=...)` replaces
  `covariates=` and `features=`, `Transform` replaces `Feature`, and `Experiment.assign` and
  `predict` take `raw_features`. The schema classes are `NumericFeature`, `IntegerFeature`,
  `BooleanFeature`, `CategoricalFeature`, `OpenCategoricalFeature`, `VectorFeature`,
  `FeatureType` and `RawFeatureConfig` (were `NumericCovariate`, ..., `CovariateType`,
  `CovariateConfig`), and `TransformConfig` replaces `FeatureConfig`. Validation messages say
  "raw feature" and "transform".
- **Breaking:** `categorical` raw features require `values`. A categorical with an open vocabulary
  is the new `open_categorical` type (Python `OpenCategorical`), which accepts any string and can
  only be encoded by a `hash` step.
- **Breaking:** models receive output features: `designate.types.Features` replaces `Covariates`,
  `Observation.features` replaces `Observation.covariates`, model methods take `features`, and
  `FeatureModel` replaces `CovariateModel`.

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
