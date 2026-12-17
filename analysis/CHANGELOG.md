# Changelog

All notable changes to `designate-analysis` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** `ParticipantData.raw_features` replaces `ParticipantData.covariates`, and
  `ParticipantData.from_raw_features` replaces `from_covariates`.

## [0.2.0] - 2026-12-08

### Changed

- `Schedule.from_updates` applies production's update rule after every response, as the runner does
  in `updates.mode: response_barrier`. It now honors `updates.final_update_at`, which it ignored.
- Replay builds each model version with the function production uses
  (`designate.services.build_version`) and assigns with the version as stored and reloaded.
- Requires `designate-core>=0.2`, the first release with the functions replay now shares.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-analysis-v0.2.0...HEAD
[0.2.0]: https://github.com/passexp/designate/compare/designate-analysis-v0.1.0...designate-analysis-v0.2.0
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-analysis-v0.1.0
