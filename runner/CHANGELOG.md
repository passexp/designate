# Changelog

All notable changes to `designate-runner` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional API-key authentication. Set `RUNNER_API_KEYS` to a comma-separated
  list of keys (each at least 16 characters) and every endpoint except
  `GET /health` requires a matching `X-API-Key` header; a missing or wrong key
  returns `401` with error code `unauthorized`. Several keys may be listed for
  rotation. Unset, the API stays unauthenticated and the runner logs a warning
  at startup.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-runner-v0.1.0...HEAD
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-runner-v0.1.0
