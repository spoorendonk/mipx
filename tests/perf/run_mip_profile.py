#!/usr/bin/env python3
"""Profile mipx and HiGHS on the MIPLIB panel, by stage and by kernel (#888).

Runs run_highs_panel.py's instances as it does (both solvers on defaults, one
thread), each solver with profile_sampler.c preloaded, and writes where the
CPU time went. macOS on Apple silicon only; tests/perf/README.md says how to
build the two solvers.

Usage:
  run_mip_profile.py --mipx BIN --highs BIN --out DIR [--jobs N] [--instances A,B] ...
  run_mip_profile.py --report DIR    # write DIR's tables again, solve nothing

The report (mip_profile_report.py) goes to stdout and DIR/profile.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import run_highs_panel as panel
from highs_panel_report import ARMS
from mip_profile_report import REPO, SIMPLEX, solver_images, write_report

SAMPLER = Path(__file__).resolve().parent / "profile_sampler.c"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mipx", type=Path, help="mipx-solve with debug information")
    parser.add_argument("--highs", type=Path, help="HiGHS's solver with debug information")
    parser.add_argument("--out", type=Path, help="a new directory for the profiles and the report")
    parser.add_argument("--models", type=Path, default=panel.REPO / "tests/data/highs_panel")
    parser.add_argument("--jobs", type=int, default=4, help="solves at a time (default 4)")
    parser.add_argument("--copies", type=int, default=0, help="permuted copies (default 0)")
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--instances", help="only these, separated by commas")
    parser.add_argument("--smoke", action="store_true", help="two easy instances, for seconds")
    parser.add_argument("--report", type=Path, metavar="DIR", help="only write DIR's report again")
    # run_highs_panel.py's, for panel.run
    parser.set_defaults(cuopt=None, cutoff=False, resume=False, clock="wall")
    args = parser.parse_args(argv)
    if args.report is None and None in (args.mipx, args.highs, args.out):
        parser.error("--mipx, --highs and --out are needed for a run")
    if args.jobs < len(ARMS):
        parser.error("--jobs is at least 2: both solvers of a cell run side by side")
    return args


def record_sources(out: Path, sources: dict[str, str], started: float) -> None:
    """Adds the solvers' files to SOURCES, for the report to check that it reads the same code."""

    def profiled(path: Path) -> str:
        if not path.is_file() or path.stat().st_mtime > started:
            return "changed during the run"  # no file's digest: the report refuses it
        return panel.digest(path)

    images = {path: profiled(Path(path)) for path in sorted(solver_images(out))}
    (out / "sources.json").write_text(json.dumps({**sources, **images}, indent=2) + "\n")


def run(args: argparse.Namespace) -> Path:
    out: Path = args.out.resolve()
    if out.exists():  # its sources.json is of another run
        raise SystemExit(f"{out} exists: --out is a new directory")
    started = time.time()
    sampler = args.out.resolve().with_suffix(".dylib")
    sampler.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", "-dynamiclib", "-o", sampler, SAMPLER], check=True)

    def env(folder: Path, arm: str) -> dict[str, str]:
        return {"DYLD_INSERT_LIBRARIES": str(sampler), "MIPX_PROFILE": str(folder / arm)}

    sources = {name: panel.digest(REPO / name) for name in SIMPLEX}
    try:
        return panel.run(args, env)
    finally:  # an interrupted run has cells to report too
        if out.is_dir():
            record_sources(out, sources, started)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    print(write_report(args.report if args.report is not None else run(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
