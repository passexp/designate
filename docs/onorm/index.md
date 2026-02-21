# onorm

Online normalization for streaming data. All normalizers update incrementally with constant memory.

`pip install onorm`

For full documentation, see the [onorm docs site](https://passexp.github.io/onorm/).

## Normalizers

- **StandardScaler** — Welford's algorithm for online z-score normalization
- **MinMaxScaler** — online min-max scaling to [0, 1]
- **Winsorizer** — online outlier clipping using TDigest quantiles
- **QuantileTransformer** — TDigest + inverse CDF for distribution mapping
- **MultivariateNormalizer** — online covariance + Cholesky for decorrelation
- **Pipeline** — chain normalizers sequentially

## API Pattern

```python
normalizer.partial_fit(x)            # Update statistics
normalizer.transform(x)             # Apply normalization
normalizer.partial_fit_transform(x)  # Both at once
normalizer.to_json() / from_json()   # Serialize/deserialize
```
