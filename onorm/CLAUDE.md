# onorm

Online normalization library for streaming data. Every transform learns one observation at a time with constant memory and serializes to JSON.

- **Normalizers:** StandardScaler (Welford), MinMaxScaler, Winsorizer (TDigest, `clip_q` validated), QuantileTransformer (TDigest + inverse CDF), MultivariateNormalizer (online covariance + Cholesky whitening with shrinkage)
- **Stateless transforms** (`StatelessTransform`: `partial_fit` only validates, `reset` is a no-op): OneHotEncoder(n_categories, categories=None), OrdinalEncoder(n_categories, scale=False), FeatureHasher(n_dim, n_features_out=256, categorical=None, seed=0)
- **Composition:** `Pipeline(normalizers, n_dim=None)` chains transforms and checks that each stage's `n_dim` equals the previous stage's `n_out` (an empty pipeline needs `n_dim`); `Graph(inputs={name: width}, nodes={name: Node(inputs, transform)}, output=name | [names], input_names=None)` is a DAG of transforms over named inputs, validated at construction (unknown names, cycles, width mismatches, duplicate output names), evaluated in dependency order with every node fitting on its parents' transformed values
- **API pattern:** `partial_fit(x)`, `transform(x)`, `partial_fit_transform(x)`, `reset()`; `n_dim` (input width), `n_out` (output width), `output_names(input_names, prefix)` (feature names; elementwise transforms keep them, OneHot `name=cat`, hashing `name#i`, whitening `prefix[i]`)
- **Input validation:** inputs must be finite 1-D float arrays of length `n_dim`; non-finite values raise `ValueError`, non-arrays `TypeError`
- **Whitening:** `MultivariateNormalizer(n_dim, shrinkage=None)` returns `z = L⁻¹(x − μ̂)` with `LLᵀ = (1 − α)Σ̂ + α·(tr Σ̂ / d)·I`; `α = d/(n + d)` by default, a fixed value in `[0, 1]` otherwise (`0` = exact whitening, `ValueError` if singular); zeros before two observations
- **Serialization:** the `Normalizer` base owns `to_dict`/`from_dict`/`to_json`/`from_json` (`{"version": "2", "class", "config", "state"}`; numpy arrays as `{"ndarray": base64, "shape"}`). Subclasses declare `_config_fields` (constructor args) and `_state_fields` (learned arrays), or override `_get_state`/`_set_state`. Every concrete subclass registers itself by class name in the base class (`__init_subclass__`), so `normalizer_from_dict(data)` restores any of them; `Graph.to_dict`/`Graph.from_dict` serialize a whole graph

## Key Paths

- `src/onorm/normalization_base.py` — `Normalizer`, `StatelessTransform`, registry, `normalizer_from_dict`, array encoding
- `src/onorm/graph.py` — `Graph`, `Node`
- `src/onorm/pipeline.py` — `Pipeline`
- `src/onorm/` — one module per transform
- `tests/` — test suite per transform

## Dependencies

numpy, scipy, fastdigest
