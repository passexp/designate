"""Profiling workload for the designate notebook-style API.

Three modes, selectable on the CLI, each driving the public Experiment /
analysis surface at scales chosen so tachyon (`python -m profiling.sampling`)
collects statistically meaningful samples on the per-participant hotpath.

Run via the sibling Makefile:

    make -C profiling setup
    make -C profiling assign-loop
    make -C profiling assign-train
    make -C profiling replay
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
from analysis.data import ParticipantData
from analysis.replay import replay

from designate import (
    Boolean,
    Categorical,
    ContinuousOutcome,
    DiscreteTreatments,
    Experiment,
    Feature,
    Numeric,
    ThompsonSampling,
)


def _make_experiment(seed: int = 0) -> Experiment:
    """Realistic shape: pricing experiment from docs/examples/end-to-end.ipynb.

    3 treatments, 4 mixed-type covariates, ThompsonSampling, in-memory DB +
    storage (the Experiment defaults).
    """
    return Experiment(
        treatments=DiscreteTreatments(labels=("low", "mid", "high")),
        covariates={
            "account_age_days": Numeric(min=0, max=1000),
            "lifetime_purchases": Numeric(min=0, max=50),
            "region": Categorical(values=("us", "eu", "apac")),
            "is_member": Boolean(),
        },
        # Standardize the numerics, as the Numeric() default did before feature graphs.
        features={
            "numeric": Feature(
                inputs=["account_age_days", "lifetime_purchases"], steps=["standard"]
            ),
            "region_oh": Feature(inputs=["region"], steps=["onehot"]),
        },
        output=["numeric", "region_oh", "is_member"],
        outcome=ContinuousOutcome(min=0.0, max=100.0),
        model=ThompsonSampling(),
        seed=seed,
        name="pricing",
    )


def _gen_covariates(rng: np.random.Generator, n: int) -> list[dict[str, Any]]:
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


def assign_loop(n: int = 10_000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)
    covs = _gen_covariates(rng, n)

    t0 = time.perf_counter()
    for i, c in enumerate(covs):
        exp.assign(f"p{i}", c)
    elapsed = time.perf_counter() - t0
    print(f"assign-loop n={n} elapsed={elapsed:.3f}s rate={n / elapsed:.0f}/s")


# ── Mode 2: assign → outcomes → train → assign → train ──────────────────────


def assign_train_cycle(n_per_phase: int = 3_000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)

    t0 = time.perf_counter()

    covs1 = _gen_covariates(rng, n_per_phase)
    for i, c in enumerate(covs1):
        result = exp.assign(f"p{i}", c)
        exp.submit_outcome(f"p{i}", _gen_outcome(rng, result.label))
    t_assign1 = time.perf_counter()

    exp.train()
    t_train1 = time.perf_counter()

    covs2 = _gen_covariates(rng, n_per_phase)
    for i, c in enumerate(covs2):
        result = exp.assign(f"q{i}", c)
        exp.submit_outcome(f"q{i}", _gen_outcome(rng, result.label))
    t_assign2 = time.perf_counter()

    exp.train()
    t_end = time.perf_counter()

    print(
        f"assign-train-cycle "
        f"assign1={t_assign1 - t0:.3f}s train1={t_train1 - t_assign1:.3f}s "
        f"assign2={t_assign2 - t_train1:.3f}s train2={t_end - t_assign2:.3f}s "
        f"total={t_end - t0:.3f}s"
    )


# ── Mode 3: replay ──────────────────────────────────────────────────────────


def replay_mode(n: int = 1_000, n_replications: int = 50, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    exp = _make_experiment(seed=seed)

    covs = _gen_covariates(rng, n)
    treatments: list[str] = []
    responses: list[float] = []
    for i, c in enumerate(covs):
        result = exp.assign(f"r{i}", c)
        treatments.append(result.label)
        outcome = _gen_outcome(rng, result.label)
        exp.submit_outcome(f"r{i}", outcome)
        responses.append(outcome)

    participants = ParticipantData(
        participant_id=[f"r{i}" for i in range(n)],
        covariates=covs,
        treatments=treatments,
        responses=responses,
        created_at=[None] * n,
        response_time=[None] * n,
        extra={},
    )

    t0 = time.perf_counter()
    result = replay(
        exp.config,
        participants,
        n_replications=n_replications,
        seed=seed,
        shuffle=True,
        n_jobs=1,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"replay n={n} reps={n_replications} elapsed={elapsed:.3f}s "
        f"rate={n_replications / elapsed:.1f} reps/s "
        f"marginal_probs_shape={result.marginal_probs.shape}"
    )


# ── CLI ──────────────────────────────────────────────────────────────────────


_MODES = {
    "assign-loop": assign_loop,
    "assign-train-cycle": assign_train_cycle,
    "replay": replay_mode,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=sorted(_MODES))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    _MODES[args.mode](seed=args.seed)


if __name__ == "__main__":
    main()
