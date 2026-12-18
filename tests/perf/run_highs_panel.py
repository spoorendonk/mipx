#!/usr/bin/env python3
"""Run mipx against HiGHS on #705's MIPLIB 2017 panel and report the comparison (#869).

The panel is tests/perf/highs_panel.csv: 20 benchmark instances that HiGHS
1.16.0 solves in 10 to 60 s, with the SHA-256 of each model file and its known
optimum. Each is solved as the original and as two permuted copies
(permute_mps.py), by both solvers on defaults with one thread. The two runs of
a cell (an instance's copy) start together, the solver that starts first
alternating, and share the machine with the other cells' runs.

Usage:
  run_highs_panel.py --highs BIN --out DIR [--mipx BIN] [--jobs N] [--smoke] ...
  run_highs_panel.py --cutoff ...    # each cell a second time, with a cutoff (#898)
  run_highs_panel.py --resume ...    # the cells an interrupted run in DIR lacks
  run_highs_panel.py --report DIR    # write DIR's tables again, solve nothing

--cutoff gives both solvers the instance's optimum, plus a margin that keeps it,
as an objective cutoff. It needs a HiGHS whose MIP solver heeds objective_bound:
1.16.1 as released sets it back to infinity (tests/perf/README.md).

The models are downloaded into --models on first use. The report
(highs_panel_report.py) goes to stdout and DIR/report.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import pty
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from highs_panel_report import ARMS, CUTOFF, finished, write_report
from permute_mps import permute, read_lines, write_lines

REPO = Path(__file__).resolve().parents[2]
PANEL = Path(__file__).resolve().parent / "highs_panel.csv"
MODEL_URL = "https://miplib.zib.de/WebData/instances/{}.mps.gz"
GRACE = 30.0  # seconds past the time limit before a run is killed
# Of max(1, |optimum|), from the optimum to the cutoff: well above the 1e-6 below
# it at which mipx prunes, well below both solvers' gap rule of 1e-4.
CUTOFF_MARGIN = 1e-5
EnvOf = Callable[[Path, str], dict[str, str]]  # (cell's folder, solver) to variables


@dataclass(frozen=True)
class Instance:
    name: str
    optimum: float
    sha256: str

    @property
    def cutoff(self) -> float:
        return self.optimum + CUTOFF_MARGIN * max(1.0, abs(self.optimum))


def read_panel(path: Path, which: str) -> list[Instance]:
    with path.open(newline="") as f:
        return [
            Instance(row["name"], float(row["optimum"]), row["sha256"])
            for row in csv.DictReader(f)
            if row["set"] == which
        ]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(instance: Instance, models: Path) -> Path:
    """The instance's model file, downloaded unless it is there, its hash checked."""
    path = models / f"{instance.name}.mps.gz"
    if not path.is_file():
        print(f"downloading {instance.name}", file=sys.stderr)
        part = path.with_suffix(".part")
        with (
            urllib.request.urlopen(MODEL_URL.format(instance.name), timeout=60) as src,
            part.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        part.rename(path)
    if digest(path) != instance.sha256:
        raise SystemExit(f"{path} is not the panel's model: its SHA-256 differs")
    return path


def prepare_models(panel: list[Instance], models: Path, out: Path, copies: int) -> None:
    """Puts each original model and its permuted copies into OUT/models."""
    models.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True)
    for instance in panel:
        source = fetch(instance, models)
        shutil.copyfile(source, out / "models" / f"{instance.name}-orig.mps.gz")
        lines = read_lines(source)
        for seed in range(1, copies + 1):
            path = out / "models" / f"{instance.name}-p{seed}.mps.gz"
            write_lines(path, permute(lines, seed))


def cpu_name() -> str:
    if sys.platform == "darwin":
        args = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def first_line(args: list[str]) -> str:
    done = subprocess.run(args, capture_output=True, text=True, check=True, cwd=REPO)
    return done.stdout.partition("\n")[0].strip()


def commit() -> str:
    """The checkout's commit, marked when tracked files differ from it."""
    return first_line(["git", "describe", "--always", "--abbrev=12", "--exclude=*", "--dirty"])


def command(
    arm: str, binary: Path, model: Path, cap: float, solution: Path, cutoff: float | None = None
) -> list[str]:
    """The solver's command line. HiGHS takes a cutoff only from an options file,
    written here, beside the solution."""
    args = [str(binary), str(model), "--threads", "1"]
    if arm == "mipx":
        args += ["--time-limit", f"{cap:g}", "--verbose", "--write-solution", str(solution)]
        return args if cutoff is None else [*args, "--objective-cutoff", repr(cutoff)]
    args += ["--time_limit", f"{cap:g}", "--solution_file", str(solution)]
    if cutoff is None:
        return args
    options = solution.with_name("highs.opt")
    options.write_text(f"objective_bound = {cutoff!r}\n")
    return [*args, "--options_file", str(options)]


class Solve:
    """One solver process, its output stamped with each line's arrival time.

    It writes to a pseudo-terminal, so that both solvers flush every line and
    the stamps hold.
    """

    def __init__(
        self, args: list[str], log: Path, cap: float, env: dict[str, str] | None = None
    ) -> None:
        self.log = log
        self.load = os.getloadavg()[0]
        self.primary, self.replica = pty.openpty()
        self.start = time.monotonic()
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=self.replica,
            stderr=self.replica,
            cwd=log.parent,
            env={**os.environ, **(env or {})},
        )
        self.ended = threading.Event()
        self.reader = threading.Thread(target=self._read)
        self.reader.start()
        self.killer = threading.Timer(cap + GRACE, self.process.kill)
        self.killer.start()

    def _read(self) -> None:
        pending = b""
        with self.log.open("w") as f:
            while True:
                ended = self.ended.is_set()  # before the select: then nothing more can come
                if not select.select([self.primary], [], [], 0.0 if ended else 0.1)[0]:
                    if ended:
                        break
                    continue
                *lines, pending = (pending + os.read(self.primary, 65536)).split(b"\n")
                now = time.monotonic() - self.start
                f.writelines(f"{now:10.3f} {t.decode(errors='replace').rstrip()}\n" for t in lines)
            if pending:
                f.write(f"{now:10.3f} {pending.decode(errors='replace').rstrip()}\n")

    def finish(self) -> None:
        """Waits for the solver and writes its exit code, wall time and load.

        Nothing is written for a solve that an interrupt of the whole run
        ended (neither solver handles these signals), so the report skips its
        cell. One killed at the limit counts as unsolved.
        """
        code = self.process.wait()
        wall = time.monotonic() - self.start
        self.killer.cancel()
        self.ended.set()
        self.reader.join()
        os.close(self.primary)
        os.close(self.replica)
        if code in (-signal.SIGINT, -signal.SIGTERM):
            return
        meta = {"code": code, "wall": round(wall, 3), "load": round(self.load, 2)}
        self.log.with_suffix(".json").write_text(json.dumps(meta) + "\n")


class Slots:
    """The solves that may run at a time. A cell takes one for each solver at once."""

    def __init__(self, count: int) -> None:
        self.free = count
        self.changed = threading.Condition()

    def take(self, count: int) -> None:
        with self.changed:
            self.changed.wait_for(lambda: self.free >= count)
            self.free -= count

    def give(self) -> None:
        with self.changed:
            self.free += 1
            self.changed.notify_all()


def plan_cells(names: list[str], copies: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    """Each cell with its solvers in starting order, alternating over the
    instances and over an instance's copies.

    Copy by copy over the whole panel: a run cut short still covers it.
    """
    return [
        (f"{name}-{copy}", ARMS if (i + c) % 2 == 0 else ARMS[::-1])
        for c, copy in enumerate(copies)
        for i, name in enumerate(names)
    ]


def with_cutoff_cells(
    cells: list[tuple[str, tuple[str, ...]]], instances: int
) -> list[tuple[str, tuple[str, ...]]]:
    """Each of plan_cells' cells beside the same cell with the cutoff. The one
    that runs first alternates over an instance's copies, and over pairs of
    instances, so that each comes with either solver first."""
    paired = []
    for index, (cell, order) in enumerate(cells):
        c, i = divmod(index, instances)
        pair = [(cell, order), (f"{CUTOFF}/{cell}", order)]
        paired += pair if (i // 2 + c) % 2 == 0 else pair[::-1]
    return paired


def run_cells(
    cells: list[tuple[str, tuple[str, ...]]],
    binaries: dict[str, Path],
    out: Path,
    cap: float,
    jobs: int,
    env: EnvOf | None = None,
    cutoffs: dict[str, float] | None = None,
) -> None:
    """Solves the cells. CUTOFFS holds the cutoff of each cell that has one."""
    slots = Slots(jobs)
    threads = []

    def finish(solve: Solve) -> None:
        try:
            solve.finish()
        finally:
            slots.give()

    for index, (cell, order) in enumerate(cells):
        slots.take(len(ARMS))
        print(f"[{index + 1}/{len(cells)}] {cell}", file=sys.stderr, flush=True)
        folder = out / cell
        if folder.exists():  # an interrupted run left it unfinished
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        model = out / "models" / f"{folder.name}.mps.gz"
        cutoff = (cutoffs or {}).get(cell)
        for arm in order:
            args = command(arm, binaries[arm], model, cap, folder / f"{arm}.sol", cutoff)
            solve = Solve(args, folder / f"{arm}.log", cap, env(folder, arm) if env else None)
            thread = threading.Thread(target=finish, args=(solve,))
            thread.start()
            threads.append(thread)
    for thread in threads:
        thread.join()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mipx", type=Path, default=REPO / "build" / "mipx-solve")
    parser.add_argument("--highs", type=Path, help="the HiGHS command-line solver")
    parser.add_argument("--out", type=Path, help="a new directory for the logs and the report")
    parser.add_argument("--models", type=Path, default=REPO / "tests/data/highs_panel")
    parser.add_argument("--jobs", type=int, default=8, help="solves at a time (default 8)")
    parser.add_argument("--copies", type=int, default=2, help="permuted copies (default 2)")
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--instances", help="only these, separated by commas")
    parser.add_argument("--smoke", action="store_true", help="two easy instances, for seconds")
    parser.add_argument(
        "--cutoff", action="store_true", help="run each cell with an objective cutoff too"
    )
    parser.add_argument("--resume", action="store_true", help="finish the run in --out")
    parser.add_argument("--report", type=Path, metavar="DIR", help="only write DIR's report again")
    args = parser.parse_args(argv)
    if args.report is None and (args.highs is None or args.out is None):
        parser.error("--highs and --out are needed for a run")
    if args.jobs < len(ARMS):
        parser.error("--jobs is at least 2: both solvers of a cell run side by side")
    return args


def select_panel(args: argparse.Namespace) -> list[Instance]:
    panel = read_panel(PANEL, "smoke" if args.smoke else "panel")
    if args.instances is None:
        return panel
    names = args.instances.split(",")
    unknown = set(names) - {i.name for i in panel}
    if unknown:
        raise SystemExit(f"not in the panel: {', '.join(sorted(unknown))}")
    return [i for i in panel if i.name in names]


def start_or_resume(out: Path, manifest: dict[str, Any], resume: bool) -> dict[str, Any]:
    """Checks that OUT is new, or that its run is the one to resume, whose manifest it keeps."""
    path = out / "manifest.json"
    if not resume:
        out.mkdir(parents=True)
        return manifest
    if not path.is_file():
        raise SystemExit(f"{out} has no run to resume")
    first: dict[str, Any] = json.loads(path.read_text())
    free = ("commit", "started", "jobs", "resumed")  # the binaries' hashes tell the code
    for key in sorted((first.keys() | manifest.keys()) - set(free)):
        if first.get(key) != manifest.get(key):
            raise SystemExit(f"the run in {out} had another {key}")
    again = {key: manifest[key] for key in ("started", "jobs")}
    return {**first, "resumed": [*first.get("resumed", []), again]}


def run(args: argparse.Namespace, env: EnvOf | None = None) -> Path:
    """Runs the panel and returns its folder. ENV adds to a solver's environment."""
    binaries = {"mipx": args.mipx.resolve(strict=True), "highs": args.highs.resolve(strict=True)}
    panel = select_panel(args)
    out: Path = args.out.resolve()
    copies = ["orig", *(f"p{seed}" for seed in range(1, args.copies + 1))]
    manifest = {
        "commit": commit(),
        "highs_version": first_line([str(binaries["highs"]), "--version"]),
        "binaries": {arm: digest(path) for arm, path in binaries.items()},
        "machine": f"{cpu_name()}, {os.cpu_count()} logical CPUs, {platform.system()}",
        "time_limit": args.time_limit,
        "jobs": args.jobs,
        "started": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "copies": copies,
        "instances": {
            i.name: {"optimum": i.optimum, "model": f"models/{i.name}-orig.mps.gz"} for i in panel
        },
    }
    if args.cutoff:
        manifest["cutoffs"] = {i.name: i.cutoff for i in panel}
    manifest = start_or_resume(out, manifest, args.resume)
    if not args.resume:
        prepare_models(panel, args.models, out, args.copies)
    cells = plan_cells([i.name for i in panel], copies)
    cutoffs = {}
    if args.cutoff:
        cells = with_cutoff_cells(cells, len(panel))
        cutoffs = {f"{CUTOFF}/{i.name}-{copy}": i.cutoff for i in panel for copy in copies}
    cells = [cell for cell in cells if not finished(out / cell[0])]
    if cells:  # else the resume did nothing, and the manifest should not name it
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    run_cells(cells, binaries, out, args.time_limit, args.jobs, env, cutoffs)
    return out


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    print(write_report(args.report if args.report is not None else run(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
