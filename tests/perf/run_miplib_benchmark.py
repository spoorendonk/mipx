#!/usr/bin/env python3
"""Run mipx against HiGHS on the MIPLIB 2017 benchmark set and report it (#902).

The set is tests/perf/miplib_benchmark.csv: the 240 instances of MIPLIB 2017's
benchmark set with the SHA-256 of each model file and its known answer. Each is
solved by both solvers on defaults with one thread, one after the other in the
same job slot, the solver that goes first alternating, and the instances in a
seeded random order.

With --mipfeas it is the MIPfeas benchmark (#1101): the 233 feasible instances,
and a gap tolerance of 0 for both solvers. --draw N solves only the first N
instances of the random order, a random sample of the set.

--list takes another set, such as problem_types_models.csv (#1173): a CSV file
with the columns name, status, optimum and sha256, and its models, .mps or
.mps.gz, in --models. Its status may be `unknown`, without an optimum.

Usage:
  run_miplib_benchmark.py --highs BIN --out DIR [--mipx BIN] [--window S] ...
  run_miplib_benchmark.py --report DIR    # write DIR's tables again, solve nothing

The run can be cut into windows: the same command goes on with the pairs DIR
lacks, and solves a half-done pair again. --window starts no pair that could
end later than S seconds from the command's start. The exit code is 3 while
pairs are left.

The models are downloaded into --models on first use. The report
(miplib_benchmark_report.py) goes to stdout and DIR/report.md once all pairs
are done, or with --report at any time. A run with --window leaves it to
--report: checking the solutions takes minutes, which the window lacks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import signal
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from highs_panel_report import ARMS, GAP_RULE
from miplib_benchmark_report import model_path, pair_done, write_report
from run_highs_panel import (
    GRACE,
    PANEL,
    REPO,
    Instance,
    Solve,
    command,
    commit,
    cpu_name,
    digest,
    fetch,
    first_line,
    read_panel,
)

if TYPE_CHECKING:
    from types import FrameType

SET = Path(__file__).resolve().parent / "miplib_benchmark.csv"
PAIRS_LEFT = 3  # the exit code of a window that did not finish the run
Pair = tuple[str, tuple[str, ...]]  # an instance, and its solvers in the order they run


def read_set(path: Path) -> dict[str, dict[str, Any]]:
    """Each instance's status (optimal, best, infeasible or unknown), optimum and hash.

    `mipfeas` is the value MIPfeas scores it against, None if it leaves it out,
    as it does every instance of a list without that column.
    """
    with path.open(newline="") as f:
        return {
            row["name"]: {
                "status": row["status"],
                "optimum": float(row["optimum"]) if row["optimum"] else None,
                "mipfeas": float(row["mipfeas"]) if row.get("mipfeas") else None,
                "sha256": row["sha256"],
            }
            for row in csv.DictReader(f)
        }


def smoke_set() -> dict[str, dict[str, Any]]:
    return {
        i.name: {
            "status": "optimal", "optimum": i.optimum, "mipfeas": i.optimum, "sha256": i.sha256
        }
        for i in read_panel(PANEL, "smoke")
    }


def plan_pairs(names: list[str], seed: int) -> list[Pair]:
    """The pairs in a random order, the solver that goes first alternating."""
    order = sorted(names)
    random.Random(seed).shuffle(order)
    return [(name, ARMS if i % 2 == 0 else ARMS[::-1]) for i, name in enumerate(order)]


class Window:
    """Solves pairs in job slots until none is left, time is up or it is stopped."""

    def __init__(
        self,
        binaries: dict[str, Path],
        models: Path,
        out: Path,
        cap: float,
        gap: float = GAP_RULE,
    ) -> None:
        self.binaries, self.models, self.out, self.cap = binaries, models, out, cap
        self.gap = gap
        self.stopped = False
        self.running: set[Solve] = set()
        self.lock = threading.Lock()

    def stop(self, *_: int | FrameType | None) -> None:
        """Ends the solves under way. They leave no result, so their pairs are solved again."""
        self.stopped = True
        for solve in list(self.running):
            solve.send(signal.SIGTERM)

    def gap_args(self, arm: str, folder: Path) -> list[str]:
        """The options that set the relative gap tolerance, none for the solvers' default.

        HiGHS takes it only from an options file, written here.
        """
        if self.gap == GAP_RULE:
            return []
        if arm == "mipx":
            return ["--gap-tol", f"{self.gap:g}"]
        options = folder / "highs.opt"
        options.write_text(f"mip_rel_gap = {self.gap:g}\n")
        return ["--options_file", str(options)]

    def solve_pair(self, pair: Pair) -> None:
        name, order = pair
        folder = self.out / name
        shutil.rmtree(folder, ignore_errors=True)  # half a pair of an earlier window
        folder.mkdir()
        for arm in order:
            args = command(
                arm, self.binaries[arm], model_path(self.models, name), self.cap,
                folder / f"{arm}.sol",
            )  # fmt: skip
            if arm == "mipx":
                args.append("--log-incumbents")
            args += self.gap_args(arm, folder)
            if self.stopped:
                return
            solve = Solve(args, folder / f"{arm}.log", self.cap)
            self.running.add(solve)
            if self.stopped:  # between the check above and the add
                solve.send(signal.SIGTERM)
            solve.finish()
            self.running.discard(solve)

    def run(self, pairs: list[Pair], jobs: int, end: float) -> None:
        """Solves the pairs that end before `end`, on the monotonic clock."""
        last_start = end - len(ARMS) * (self.cap + GRACE)
        todo = deque(pairs)

        def work() -> None:
            while not self.stopped and time.monotonic() <= last_start:
                with self.lock:
                    if not todo:
                        return
                    pair = todo.popleft()
                    print(f"{pair[0]} ({len(todo)} left)", file=sys.stderr, flush=True)
                self.solve_pair(pair)

        threads = [threading.Thread(target=work) for _ in range(jobs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()


def write_manifest(out: Path, manifest: dict[str, Any]) -> None:
    """Writes OUT's manifest, or refuses a window that differs from the first one."""
    path = out / "manifest.json"
    if path.is_file():
        first = json.loads(path.read_text())
        # A checkout that moved on is no matter: the binaries are the ones that count.
        free = ("commit", "started")
        differ = [k for k in manifest if k not in free and first.get(k) != manifest[k]]
        if differ:
            raise SystemExit(f"{out} was started with another {', '.join(differ)}")
        return
    part = path.with_suffix(".part")
    part.write_text(json.dumps(manifest, indent=2) + "\n")
    part.rename(path)


def run(args: argparse.Namespace, end: float) -> bool:
    """Solves the pairs that fit the window. True once every pair is done."""
    binaries = {"mipx": args.mipx.resolve(strict=True), "highs": args.highs.resolve(strict=True)}
    known = smoke_set() if args.smoke else read_set(args.list or SET)
    if args.mipfeas:
        known = {name: entry for name, entry in known.items() if entry["mipfeas"] is not None}
    pairs = plan_pairs(list(known), args.seed)[: args.draw]
    drawn = {name for name, _ in pairs}
    known = {name: entry for name, entry in known.items() if name in drawn}
    out, models = args.out.resolve(), args.models.resolve()
    models.mkdir(parents=True, exist_ok=True)
    for name, entry in known.items():
        if args.list is None:
            fetch(Instance(name, math.nan, entry["sha256"]), models)
        elif not (path := model_path(models, name)).is_file() or digest(path) != entry["sha256"]:
            raise SystemExit(f"{path} is missing, or not the model listed")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "commit": commit(),
        "started": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "highs_version": first_line([str(binaries["highs"]), "--version"]),
        "binaries": {arm: digest(path) for arm, path in binaries.items()},
        "machine": f"{cpu_name()}, {os.cpu_count()} logical CPUs, {platform.system()}",
        "time_limit": args.time_limit,
        "gap": 0.0 if args.mipfeas else GAP_RULE,
        "jobs": args.jobs,
        "seed": args.seed,
        "models": str(models),
        "instances": known,
    }
    write_manifest(out, manifest)
    window = Window(binaries, models, out, args.time_limit, manifest["gap"])
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, window.stop)
    window.run([p for p in pairs if not pair_done(out / p[0])], args.jobs, end)
    left = sum(not pair_done(out / name) for name, _ in pairs)
    print(f"{len(pairs) - left} of {len(pairs)} pairs done", file=sys.stderr)
    return left == 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mipx", type=Path, default=REPO / "build" / "mipx-solve")
    parser.add_argument("--highs", type=Path, help="the HiGHS command-line solver")
    parser.add_argument("--out", type=Path, help="the run's directory, new or to go on with")
    parser.add_argument("--models", type=Path, default=REPO / "tests/data/miplib_benchmark")
    parser.add_argument("--jobs", type=int, default=6, help="solves at a time (default 6)")
    parser.add_argument("--time-limit", type=float, default=600.0)
    parser.add_argument("--window", type=float, default=math.inf, metavar="S")
    parser.add_argument("--seed", type=int, default=902, help="of the instances' order")
    parser.add_argument("--draw", type=int, metavar="N", help="only N instances, by --seed")
    parser.add_argument("--mipfeas", action="store_true", help="MIPfeas's instances and gap of 0")
    parser.add_argument("--smoke", action="store_true", help="two easy instances, for seconds")
    parser.add_argument(
        "--list", type=Path, metavar="CSV", help="another set, its models in --models already"
    )
    parser.add_argument("--report", type=Path, metavar="DIR", help="only write DIR's report again")
    args = parser.parse_args(argv)
    if args.report is None and (args.highs is None or args.out is None):
        parser.error("--highs and --out are needed for a run")
    if args.window < len(ARMS) * (args.time_limit + GRACE):
        parser.error("--window is too short for one pair")
    if args.list is not None and (args.smoke or args.mipfeas):
        parser.error("--list does not go with --smoke or --mipfeas")
    if args.draw is not None and args.draw < 1:
        parser.error("--draw needs at least one instance")
    return args


def main(argv: list[str]) -> int:
    end = time.monotonic()
    args = parse_args(argv)
    end += args.window
    if args.report is not None:
        print(write_report(args.report))
        return 0
    if not run(args, end):
        return PAIRS_LEFT
    if math.isfinite(args.window):
        print(f"write the report with --report {args.out}", file=sys.stderr)
        return 0
    print(write_report(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
