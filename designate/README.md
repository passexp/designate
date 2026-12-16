# designate-core

Adaptive experimental design: experiment configuration, online feature
preprocessing, treatment assignment models, and the services and backends that
persist participants and model versions.

```bash
pip install designate-core            # add [yaml], [postgres], [dolt], [joblib] as needed
```

```python
from designate import DiscreteTreatments, Experiment, Numeric, ThompsonSampling, Transform

exp = Experiment(
    treatments=DiscreteTreatments(labels=["control", "treatment"]),
    raw_features={"age": Numeric(min=18, max=80)},
    transforms={"age_s": Transform(inputs=["age"], steps=["standard"])},
    output="age_s",
    model=ThompsonSampling(),
    seed=0,
)
print(exp.assign("user-001", {"age": 32}).to_label())
exp.submit_outcome("user-001", 1)
exp.train()
```

Documentation: <https://design-ate.dev/> — [Getting Started](https://design-ate.dev/use/getting-started/),
[Config schema](https://design-ate.dev/reference/config-schema/),
[Custom models](https://design-ate.dev/development/custom-models/).
