# onorm

Online normalization library for streaming data. All normalizers update incrementally with constant memory.

- **Normalizers:** StandardScaler (Welford's), MinMaxScaler, Winsorizer (TDigest), QuantileTransformer (TDigest + inverse CDF), MultivariateNormalizer (online covariance + Cholesky), FeatureHasher (hashing trick)
- **Pipeline:** Chain normalizers sequentially via `Pipeline`
- **API pattern:** `partial_fit(x)` → `transform(x)` → `partial_fit_transform(x)` with JSON serialization (`to_json`/`from_json`)

## Key Paths

- `src/onorm/` — normalizer implementations
- `tests/` — test suite per normalizer

## Dependencies

numpy, scipy, fastdigest
