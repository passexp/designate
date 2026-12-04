# Changelog

All notable changes to `designate-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `thompson_sampling` logs exact assignment probabilities instead of a 1000-draw Monte Carlo
  estimate. They are computed by deterministic quadrature over the Beta posteriors, so logged
  propensities are no longer quantized to multiples of 1/1000, the assigned treatment's propensity
  is never zero, and they are computed once per model version instead of once per assignment.
  Because computing them no longer uses the participant's random generator, the same seed and
  participant can draw a different arm than in 0.1.0, and `replicate` reports mismatches for
  Thompson Sampling data logged by 0.1.0.
- `designate-core` declares its direct dependency on `scipy`.

## [0.1.0] - 2026-12-03

First release on PyPI.

[Unreleased]: https://github.com/passexp/designate/compare/designate-core-v0.1.0...HEAD
[0.1.0]: https://github.com/passexp/designate/releases/tag/designate-core-v0.1.0
