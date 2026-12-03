# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-03

First release from the `passexp/designate` workspace.

### Added
- `OneHotEncoder` and `OrdinalEncoder` for categorical covariates
- `FeatureHasher` for hashing-based encoding
- `Graph` and `Node` for composing transformations as a DAG
- `normalizer_from_dict` as the single entry point for restoring a normalizer from serialized state

## [0.3.0] - 2025-10-06

### Added
- **QuantileTransformer** normalizer for CDF-based transformation
  - Uses TDigest for efficient online marginal CDF estimation
  - Supports two output modes: `uniform` (maps to [0,1]) and `normal` (standard normal)
  - Handles arbitrary distributions (skewed, heavy-tailed, multimodal)
  - Fully serializable with JSON (no pickle)
  - 16 comprehensive tests with 100% coverage
- **Enhanced README badges**
  - Added PyPI status badge (Beta)
  - Added downloads badge (pepy.tech)
  - Fixed PyPI version badge to link to package page
  - Added Python versions, License, Documentation, and Code style badges
- **PyPI classifiers** for better discoverability
  - Development Status: Beta
  - Topic classifiers for scientific computing
  - Keywords: normalization, standardization, online-learning, streaming-data

### Changed
- Updated Pipeline class to support QuantileTransformer in serialization
- Updated feature list to include serialization methods

### Fixed
- Type error in benchmark_performance.py (numpy scalar to Python float conversion)

### Performance
- QuantileTransformer maintains O(k) memory where k = max_centroids (typically 1000)
- Efficient CDF lookup with TDigest data structure

### Documentation
- Added comprehensive docstrings for QuantileTransformer with examples
- Updated README with new normalizer and serialization features

## [0.2.0] - 2025-10-06

### Added
- **Serialization support** for all normalizers with hybrid JSON + base64 format
  - `to_dict()` and `from_dict()` methods for dictionary serialization
  - `to_json()` and `from_json()` methods for JSON string serialization
  - Abstract serialization methods in `Normalizer` base class
  - Full support for nested pipelines
- **Comprehensive test coverage** with 32 new serialization tests
  - 6 tests for `StandardScaler` serialization
  - 6 tests for `MultivariateNormalizer` serialization
  - 7 tests for `Winsorizer` serialization (includes no-pickle verification)
  - 7 tests for `Pipeline` serialization (includes nested pipeline tests)
  - 6 tests for `MinMaxScaler` serialization (from previous version)
- `__version__` attribute in `onorm` package
- `__all__` list for explicit API exports

### Changed
- **Winsorizer serialization** now uses TDigest's native `to_dict()`/`from_dict()` methods
  - **Breaking**: Removed pickle dependency for security and consistency
  - All normalizers now use 100% JSON-serializable format
- Updated documentation with comprehensive serialization examples

### Fixed
- Type safety improvements with abstract serialization interface
- Lint compliance across all test files

### Performance
- Sub-30 μs serialization/deserialization for typical models
- Efficient base64 encoding for numpy arrays
- Zero-copy operations where possible

### Documentation
- Updated all docstrings with NumPy-style formatting
- Added LaTeX math rendering support in docstrings

## [0.1.0] - Initial Release

### Added
- `MinMaxScaler` for min-max normalization
- `StandardScaler` for z-score normalization with Welford's algorithm
- `MultivariateNormalizer` for multivariate Gaussian normalization
- `Winsorizer` for robust outlier clipping using TDigest
- `Pipeline` for chaining normalizers
- Online/incremental learning support for all normalizers
- Comprehensive test suite with 66 tests

[Unreleased]: https://github.com/passexp/designate/compare/onorm-v0.4.0...HEAD
[0.4.0]: https://github.com/passexp/designate/releases/tag/onorm-v0.4.0
[0.3.0]: https://github.com/passexp/onorm/releases/tag/v0.3.0
[0.2.0]: https://github.com/passexp/onorm/releases/tag/v0.2.0
[0.1.0]: https://github.com/passexp/onorm/releases/tag/v0.1.0
