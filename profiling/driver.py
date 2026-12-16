"""Profiling workload for the designate notebook-style API.

Three modes, selectable on the CLI, each driving the public Experiment /
analysis surface at scales chosen so tachyon (`python -m profiling.sampling`)
collects statistically meaningful samples on the per-participant hotpath.

Each mode returns its timings in seconds, keyed by phase; `bench.py` runs the
same modes to compare two revisions. Run via the sibling Makefile:

    make -C profiling assign-loop   # or assign-train, replay, all
    make -C profiling bench
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from analysis.data import load_participants
from analysis.replay import Schedule, replay

from designate import (
    Boolean,
    Categorical,
    ContinuousOutcome,
    DiscreteTreatments,
    Experiment,
    Numeric,
    ThompsonSampling,
    Transform,
)


def _make_experiment(seed: int = 0) -> Experiment:
    """Realistic shape: pricing experiment from docs/use/examples/end-to-end.ipynb.

    3 treatments, 4 mixed-type raw features, ThompsonSampling, in-memory DB +
    storage (the Experiment defaults).
    """
    return Experiment(
        treatments=DiscreteTreatments(labels=("low", "mid", "high")),
        raw_features={
            "account_age_days": Numeric(min=0, max=1000),
            "lifetime_purchases": Numeric(min=0, max=50),
            "region": Categorical(values=("us", "eu", "apac")),
            "is_member": Boolean(),
        },
        # Standardize the numerics, as the Numeric() default did before feature graphs.
        transforms={
            "numeric": Transform(
                inputs=["account_age_days", "lifetime_purchases"], steps=["standard"]
            ),
            "region_oh": Transform(inputs=["region"], steps=["onehot"]),
        },
        output=["numeric", "region_oh", "is_member"],
        outcome=ContinuousOutcome(min=0.0, max=100.0),
        model=ThompsonSampling(),
        seed=seed,
        name="pricing",
    )


def _gen_raw_features(rng: np.random.Generator, n: int) -> list[dict[str, Any]]:
    regions = np.asarray(["us", "eu", "apac"])
    return [
        {
            "account_age_days": float(rng.uniform(0, 1000)),
            "lifetime_purchases": float(rng.uniform(0, 50)),
            "region": str(regions[rng.integers(0, 3)]),
            "is_member": bool(rng.integers(0, 2)),
        }
        for _ in range(n)
    ]


def _gen_outcome(rng: np.random.Generator, treatment: str) -> float:
    base = {"low": 30.0, "mid": 50.0, "high": 40.0}[treatment]
    return float(np.clip(rng.normal(base, 15.0), 0.0, 100.0))


# ── Mode 1: assign loop ──────────────────────────────────────────────────────


def assign_loop(n: int = 10_000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)
    covs = _gen_raw_features(rng, n)

    t0 = time.perf_counter()
    for i, c in enumerate(covs):
        exp.assign(f"p{i}", c)
    elapsed = time.perf_counter() - t0
    print(f"assign-loop n={n} elapsed={elapsed:.3f}s rate={n / elapsed:.0f}/s")
    return {f"{n:,} assigns": elapsed}


# ── Mode 2: assign → outcomes → train → assign → train ──────────────────────


def assign_train_cycle(n_per_phase: int = 3_000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)

    t0 = time.perf_counter()

    covs1 = _gen_raw_features(rng, n_per_phase)
    for i, c in enumerate(covs1):
        result = exp.assign(f"p{i}", c)
        exp.submit_outcome(f"p{i}", _gen_outcome(rng, result.to_label()))
    t_assign1 = time.perf_counter()

    exp.train()
    t_train1 = time.perf_counter()

    covs2 = _gen_raw_features(rng, n_per_phase)
    for i, c in enumerate(covs2):
        result = exp.assign(f"q{i}", c)
        exp.submit_outcome(f"q{i}", _gen_outcome(rng, result.to_label()))
    t_assign2 = time.perf_counter()

    exp.train()
    t_end = time.perf_counter()

    print(
        f"assign-train-cycle "
        f"assign1={t_assign1 - t0:.3f}s train1={t_train1 - t_assign1:.3f}s "
        f"assign2={t_assign2 - t_train1:.3f}s train2={t_end - t_assign2:.3f}s "
        f"total={t_end - t0:.3f}s"
    )
    return {
        f"{2 * n_per_phase:,} assigns + outcomes": (t_assign1 - t0) + (t_assign2 - t_train1),
        "2 trains": (t_train1 - t_assign1) + (t_end - t_assign2),
    }


# ── Mode 3: replay ──────────────────────────────────────────────────────────


def replay_mode(n: int = 1_000, n_replications: int = 50, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)

    for i, c in enumerate(_gen_raw_features(rng, n)):
        result = exp.assign(f"r{i}", c)
        exp.submit_outcome(f"r{i}", _gen_outcome(rng, result.to_label()))

    data = load_participants(exp.db)
    schedule = Schedule.from_db(exp.db, data)
    t0 = time.perf_counter()
    result = replay(exp.config, data, schedule, n_replications=n_replications, seed=seed)
    elapsed = time.perf_counter() - t0
    print(
        f"replay n={n} reps={n_replications} elapsed={elapsed:.3f}s "
        f"rate={n_replications / elapsed:.1f} reps/s "
        f"marginal_probs_shape={result.marginal_probs.shape}"
    )
    return {f"{n_replications} replications of {n:,}": elapsed}


# ── CLI ──────────────────────────────────────────────────────────────────────


MODES: dict[str, Callable[..., dict[str, float]]] = {
    "assign-loop": assign_loop,
    "assign-train-cycle": assign_train_cycle,
    "replay": replay_mode,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=sorted(MODES))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    MODES[args.mode](seed=args.seed)


if __name__ == "__main__":
    main()
