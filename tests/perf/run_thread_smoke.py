#!/usr/bin/env python3
"""Check a feature of the tree search on several threads: right answers, no crash, no hang.

Solves each model with the feature on (`--on`, three runs) and off (`--off`, one
run) and checks every answer against the known optimum, from `thread_smoke_models.csv`
or a `.solu` file. The deterministic mode
repeats its path, so of the runs with the feature on the first is in that mode, as
is the one with it off, and the others are in the opportunistic mode, whose path
differs from run to run. It fails on

- a wrong answer, a crash or a hang, in either arm;
- a model solved with the feature off and in no run with it on.

A feature that acts in one of the two modes only needs `--mode` with that mode: the
runs in the other have it off, and would hide a model that it loses. In the
deterministic mode one run with the feature on is enough.

With `--one-thread-only`, for a feature that is off on several threads, it solves
each model once in each arm, and fails unless both do the same nodes and LP
iterations. That is in the deterministic mode only: the counts of the opportunistic
mode differ from run to run, so read in the code that the feature is off there too.
Times judge nothing here.

The models must minimise, as those of MIPLIB do.
"""

from __future__ import annotations

import argparse
import csv
import re
import shlex
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from run_instance_gate import REPO, Reference, classify, find_instances, parse_outcome, read_solu

MODELS = Path(__file__).with_name("thread_smoke_models.csv")
FAULTS = ("wrong", "crash", "hang")
HANG_GRACE = 30.0  # Seconds past the time limit at which a run counts as hanging.


class Run(NamedTuple):
    model: str
    arm: str
    mode: str


class Result(NamedTuple):
    verdict: str  # solved, unsolved or one of FAULTS
    detail: str
    counts: tuple[str, ...]  # Status, objective, nodes, LP iterations.


def plan(models: list[str], repeats: int, mode: str) -> list[Run]:
    first = "deterministic" if mode == "both" else mode
    # Only the opportunistic mode gives something new when it is run again.
    again = 0 if mode == "deterministic" else repeats - 1
    runs = []
    for model in models:
        runs += [Run(model, "on", first), Run(model, "off", first)]
        runs += [Run(model, "on", "opportunistic")] * again
    return runs


def judge(code: int, output: str, ref: Reference) -> Result:
    outcome = parse_outcome(output)
    counts = tuple(re.findall(r"^(?:Status|Objective|Nodes|LP iterations):.*$", output, re.M))
    detail = f"{outcome.status}, objective {outcome.objective}"
    if code != 0 or outcome.status == "crash":
        return Result("crash", f"exit code {code}", counts)
    found = classify(outcome, ref)
    # A run stopped by a limit is "dnf" there, whatever its incumbent.
    if outcome.objective is not None:
        if ref.kind == "inf":
            found = "disagree"
        elif ref.value is not None:
            slack = 1e-4 * max(1.0, abs(ref.value))
            if outcome.objective < ref.value - slack:
                found = "disagree"
    if found == "disagree":
        return Result("wrong", f"{detail}, reference {ref.kind} {ref.value}", counts)
    return Result("unsolved" if found == "dnf" else "solved", detail, counts)


def failures(results: list[tuple[Run, Result]], one_thread_only: bool) -> list[str]:
    found = [
        f"{run.model}, {run.arm}, {run.mode}: {result.verdict} ({result.detail})"
        for run, result in results
        if result.verdict in FAULTS
    ]
    for model in dict.fromkeys(run.model for run, _ in results):
        on = [result for run, result in results if run.model == model and run.arm == "on"]
        off = [result for run, result in results if run.model == model and run.arm == "off"]
        if one_thread_only:
            if any(result.verdict != "solved" for result in on + off):
                found.append(f"{model}: not solved in both arms, so it cannot show that they agree")
            elif not all(any(c.startswith(x) for c in on[0].counts) for x in ("Nodes", "LP iter")):
                found.append(f"{model}: the solver printed no nodes or LP iterations to compare")
            elif on[0].counts != off[0].counts:
                found.append(f"{model}: the arms differ: {on[0].counts} and {off[0].counts}")
        elif any(result.verdict == "solved" for result in off) and not any(
            result.verdict == "solved" for result in on
        ):
            found.append(f"{model}: solved with the feature off, in no run with it on")
    return found


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("models", nargs="+", help="Model names, without .mps.gz.")
    p.add_argument("--on", required=True, help="Options with the feature on, as --on=--x.")
    p.add_argument("--off", required=True, help="Options with it off, as --off=--no-x, or empty.")
    p.add_argument("--one-thread-only", action="store_true", help="The feature must be off here.")
    p.add_argument(
        "--mode",
        choices=("both", "deterministic", "opportunistic"),
        default="both",
        help="The parallel mode in which the feature acts.",
    )
    p.add_argument("--binary", type=Path, default=REPO / "build" / "mipx-solve")
    p.add_argument("--data-dir", type=Path, default=REPO / "tests" / "data" / "miplib")
    p.add_argument("--solu-file", type=Path, help="Defaults to miplib.solu in --data-dir.")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3, help="Runs a model with the feature on.")
    p.add_argument("--time-limit", type=float, default=60.0, help="Wall seconds a run.")
    p.add_argument("--jobs", type=int, default=2, help="Runs at a time.")
    args = p.parse_args(argv)
    if args.threads < 2 or args.repeats < 1 or args.jobs < 1 or args.time_limit <= 0:
        p.error("--threads must be at least 2, the other numbers positive")
    if args.one_thread_only:
        if args.mode == "opportunistic":
            p.error("--one-thread-only compares runs of the deterministic mode")
        args.mode = "deterministic"
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    models = list(dict.fromkeys(args.models))
    paths = find_instances(args.data_dir)
    solu = args.solu_file or args.data_dir / "miplib.solu"
    with MODELS.open(encoding="utf-8", newline="") as file:
        references = {
            row["name"]: Reference("opt", float(row["optimum"])) for row in csv.DictReader(file)
        }
    if solu.is_file():
        references = read_solu(solu) | references
    missing = [name for name in models if name not in paths or name not in references]
    if missing:
        print(f"No file in {args.data_dir}, or no optimum in {MODELS.name} or {solu}:", *missing)
        return 2

    def solve(run: Run) -> Result:
        cmd = [str(args.binary), str(paths[run.model]), "--quiet"]
        cmd += ["--threads", str(args.threads), "--parallel-mode", run.mode]
        cmd += ["--time-limit", f"{args.time_limit:g}", "--clock", "wall"]
        cmd += shlex.split(args.on if run.arm == "on" else args.off)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=args.time_limit + HANG_GRACE,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Result("hang", f"killed after {args.time_limit + HANG_GRACE:g} s", ())
        result = judge(proc.returncode, proc.stdout + "\n" + proc.stderr, references[run.model])
        if result.verdict == "crash":
            print(proc.stderr[-2000:], file=sys.stderr)
        return result

    runs = plan(models, args.repeats, args.mode)
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for run, result in zip(runs, pool.map(solve, runs), strict=True):
            results.append((run, result))
            print(f"{run.model:<28} {run.arm:<3} {run.mode:<13} {result.verdict} ({result.detail})")
            sys.stdout.flush()

    found = failures(results, args.one_thread_only)
    for line in found:
        print(f"FAIL {line}")
    solved = Counter(run.arm for run, result in results if result.verdict == "solved")
    total = Counter(run.arm for run in runs)
    check = "off on several threads" if args.one_thread_only else f"mode {args.mode}"
    print(
        f"{'FAIL' if found else 'PASS'}: {args.threads} threads, {check}, "
        f"{len(models)} models, solved "
        f"{solved['on']}/{total['on']} runs with {args.on} and {solved['off']}/{total['off']} "
        f"with {args.off or 'the defaults'}"
    )
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
