# bwd

Balancing Walk Design for covariate-adaptive online treatment assignment. Reference implementation of [Arbour et al. (ICML 2022)](https://proceedings.mlr.press/v162/arbour22a.html).

`pip install bwd`

## Classes

- **BWD** — two-treatment balancing walk design
- **BWDRandom** — randomized variant
- **MultiBWD** — extension to k > 2 treatments
- **Online** — auto-expanding wrapper that doubles horizon as needed

## API Pattern

```python
from bwd import BWD

design = BWD(N=100, d=5)
treatment = design.assign_next(x)  # Returns 0 or 1
```
