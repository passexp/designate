# Changelog

All notable changes to `designate-runner` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** `POST /submit-features` replaces `POST /submit-covariates`; the request body of it
  and `POST /assign` carries the raw features as `features` (was `covariates`), and invalid ones
  are reported with error code `invalid_features` (was `invalid_covariates`). Experiment configs
  use the new `raw_features:` and `transforms:` keys of `designate-core`.

## [0.2.0] - 2026-12-08

### Added

- Optional API-key authentication. Set `RUNNER_API_KEYS_FILE` to a file of
  keys, one per line (each at least 16 characters), and every endpoint except
  `GET /health` requires a matching `X-API-Key` header; a missing or wrong key
  returns `401` with error code `unauthorized`. The file is re-read in the
  background every `SECRETS_RELOAD_INTERVAL` seconds (default 900), so keys
  rotate without a restart. Unset, the API stays unauthenticated and the
  runner logs a warning at startup.
- Request log lines name the API key used by fingerprint (`api_key=…`, a
  SHA-256 prefix, never the key).
- `docker-compose.yml` mounts `runner/secrets/` read-only at
  `/run/secrets/designate`.

### Changed

- Requires `designate-core>=0.2`, so a deployed runner assigns as `designate-analysis` 0.2 replays.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-runner-v0.2.0...HEAD
[0.2.0]: https://github.com/passexp/designate/compare/designate-runner-v0.1.0...designate-runner-v0.2.0
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-runner-v0.1.0
