"""Benchmark the working tree against a base revision.

Runs the `driver.py` workloads on both revisions and prints a Markdown table of
the timings, ready to paste into a pull request:

    make -C profiling bench                 # against the merge-base with main
    make -C profiling bench BASE=v0.4.0 ROUNDS=9

The base revision is checked out into a temporary git worktree and put ahead of
the working tree on `PYTHONPATH`, so both sides run the same driver, on the
same interpreter, with the same installed dependencies: only the source of the
workspace packages differs. Two consequences:

* A change to third-party dependencies (`uv.lock`) is not measured.
* The driver must run against the base revision's API. Compare from a base
  recent enough that it does.

Each round runs both revisions, each in a fresh process, and rounds alternate
which goes first, so drift in machine load lands on both sides. Timings are
still noisy: a change is marked `~` when the two revisions' ranges overlap.
Close other work, and raise ROUNDS when a difference you care about is marked.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from driver import MODES

import designate

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PACKAGES = ("designate", "onorm", "analysis")

Timings = dict[str, dict[str, float]]  # mode -> metric -> seconds


def _once(modes: list[str]) -> None:
    """Run each mode once in this process; print timings as the last stdout line."""
    timings = {mode: MODES[mode]() for mode in modes}
    print(json.dumps({"source": designate.__file__, "timings": timings}))


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _run_round(root: Path, modes: list[str]) -> Timings:
    """One round of `modes` in a subprocess that imports the packages under `root`."""
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(str(root / pkg / "src") for pkg in PACKAGES),
        "PYTHONHASHSEED": "0",
    }
    proc = subprocess.run(
        [sys.executable, str(HERE / "bench.py"), "--once", "--modes", *modes],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.exit(f"benchmark run failed against {root}:\n{proc.stderr}")
    result = json.loads(proc.stdout.splitlines()[-1])
    if not Path(result["source"]).resolve().is_relative_to(root.resolve()):
        sys.exit(f"expected to import designate from {root}, got {result['source']}")
    return result["timings"]


def _cell(samples: list[float]) -> str:
    return f"{statistics.median(samples):.3f} [{min(samples):.3f}–{max(samples):.3f}]"


def _report(base: list[Timings], head: list[Timings], base_label: str, head_label: str) -> str:
    rounds = len(head)
    lines = [
        f"**Benchmark:** {head_label} against {base_label}",
        "",
        f"Seconds, median [min–max] of {rounds} rounds; lower is better. "
        f"Python {platform.python_version()}, {platform.system()} {platform.machine()}.",
        "",
        "| Workload | Timed | Base | Head | Change |",
        "| --- | --- | --- | --- | --- |",
    ]
    overlap = False
    for mode, metrics in head[0].items():
        for metric in metrics:
            b = [r[mode][metric] for r in base]
            h = [r[mode][metric] for r in head]
            change = f"{statistics.median(h) / statistics.median(b) - 1:+.1%}"
            if max(b) >= min(h) and max(h) >= min(b):
                overlap = True
                change += " ~"
            lines.append(f"| `{mode}` | {metric} | {_cell(b)} | {_cell(h)} | {change} |")
    if overlap:
        lines += ["", "~ the ranges overlap: treat the change as within noise."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="git ref to compare against (default: merge-base with main)")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=sorted(MODES), default=list(MODES))
    parser.add_argument("--once", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.once:
        _once(args.modes)
        return

    if args.rounds < 3:
        parser.error("--rounds must be at least 3 to tell a change from noise")

    base_sha = _git("rev-parse", "--short", args.base or _git("merge-base", "main", "HEAD"))
    base_label = f"`{args.base}` ({base_sha})" if args.base else f"main ({base_sha})"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = " + uncommitted changes" if _git("status", "--porcelain") else ""
    head_label = f"`{branch}` ({_git('rev-parse', '--short', 'HEAD')}{dirty})"

    base: list[Timings] = []
    head: list[Timings] = []
    with tempfile.TemporaryDirectory(prefix="designate-bench-") as tmp:
        worktree = Path(tmp) / "base"
        _git("worktree", "add", "--detach", str(worktree), base_sha)
        try:
            for i in range(args.rounds):
                print(f"round {i + 1}/{args.rounds}", file=sys.stderr)
                order = [(base, worktree), (head, REPO)]
                for results, root in order if i % 2 == 0 else reversed(order):
                    results.append(_run_round(root, args.modes))
        finally:
            _git("worktree", "remove", "--force", str(worktree))

    print(_report(base, head, base_label, head_label))


if __name__ == "__main__":
    main()
