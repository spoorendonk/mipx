"""Write the benchmark's numbers into the README and the results page.

They come from tests/perf/miplib_benchmark_results.csv, one row per solve: a
copy of the rows.csv that tests/perf/run_miplib_benchmark.py's report writes.
Run it after changing that file, and then the pages' setup lines by hand:

    python3 docs/update_results.py

With `--check` it writes nothing, and fails when a page's marked blocks are not
what it would write; ctest and python/tests/test_docs.py run that.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROWS = ROOT / "tests" / "perf" / "miplib_benchmark_results.csv"
README = ROOT / "README.md"
PAGE = ROOT / "docs" / "results.md"

SOLVERS = ("mipx", "HiGHS")
LIMIT = 600.0  # seconds, the runs' time limit
SHIFT = 10.0  # seconds, of the shifted geometric mean


@dataclass
class Run:
    instance: str
    status: str
    seconds: float
    found: bool  # a feasible point
    integral: float | None  # None on an infeasible instance
    wrong: str

    @property
    def solved(self) -> bool:
        return self.status == "solved"

    @property
    def charged(self) -> float:
        return min(self.seconds, LIMIT) if self.solved else LIMIT

    @property
    def cut_short(self) -> bool:
        """Unsolved, and not for the time limit."""
        return not self.solved and not self.status.startswith("Time limit")


Pair = dict[str, Run]  # one instance's runs, by solver


def read_pairs(path: Path) -> list[Pair]:
    pairs: dict[str, Pair] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pair = pairs.setdefault(row["instance"], {})
            if row["solver"] not in SOLVERS or row["solver"] in pair:
                raise SystemExit(f"{path}: {row['instance']}: a second or unknown {row['solver']}")
            pair[row["solver"]] = Run(
                instance=row["instance"],
                status=row["status"],
                seconds=float(row["seconds"]),
                found=bool(row["primal"]),
                integral=float(row["primal_integral"]) if row["primal_integral"] else None,
                wrong=row["wrong"],
            )
    if halves := [name for name, pair in pairs.items() if len(pair) != len(SOLVERS)]:
        raise SystemExit(f"{path}: one solver only on {', '.join(halves)}")
    return list(pairs.values())


def shifted_geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v + SHIFT) for v in values) / len(values)) - SHIFT


class Results:
    def __init__(self, pairs: list[Pair]) -> None:
        self.pairs = pairs
        self.either = [p for p in pairs if any(r.solved for r in p.values())]
        self.both = [p for p in pairs if all(r.solved for r in p.values())]
        self.feasible = [p for p in pairs if all(r.integral is not None for r in p.values())]
        self.solved = [sum(p[s].solved for p in pairs) for s in SOLVERS]

    def times(self, pairs: list[Pair]) -> list[float]:
        return [shifted_geomean([p[s].charged for p in pairs]) for s in SOLVERS]

    def integrals(self) -> list[float]:
        return [shifted_geomean([p[s].integral or 0.0 for p in self.feasible]) for s in SOLVERS]

    def table(self) -> str:
        def counts(label: str, values: list[int]) -> list[str]:
            return [label, *map(str, values), ""]

        def seconds(label: str, values: list[float]) -> list[str]:
            return [label, *(f"{v:.1f} s" for v in values), ratio(values)]

        without = [sum(not p[s].found for p in self.feasible) for s in SOLVERS]
        rows = [
            ["", *SOLVERS, "Ratio"],
            ["---", "--:", "--:", "--:"],
            counts(f"Solved, of {len(self.pairs)}", self.solved),
            counts("Solved by it alone", [n - len(self.both) for n in self.solved]),
            seconds(f"Time, all {len(self.pairs)}", self.times(self.pairs)),
            seconds(f"Time, the {len(self.either)} that either solves", self.times(self.either)),
            seconds(f"Time, the {len(self.both)} that both solve", self.times(self.both)),
            seconds(f"Primal integral, the {len(self.feasible)} feasible", self.integrals()),
            counts(f"No feasible point found, of {len(self.feasible)}", without),
        ]
        return "".join(f"| {' | '.join(row)} |\n" for row in rows)

    def claim(self) -> str:
        return (
            f"- **Claim:** mipx solves {self.solved[0]} of the {len(self.pairs)} instances and "
            f"HiGHS {self.solved[1]}. mipx's mean time is {ratio(self.times(self.pairs))} times "
            f"HiGHS's over all of them, and {ratio(self.times(self.both))} times over the "
            f"{len(self.both)} that both solve.\n"
        )

    def runs(self, solver: str) -> list[Run]:
        return [p[solver] for p in self.pairs]

    def endings(self) -> str:
        """The runs to look at one by one: a failed check, or an early end."""
        lines = []
        for solver in SOLVERS:
            wrong = [f"{r.instance} ({r.status}; {r.wrong})" for r in self.runs(solver) if r.wrong]
            lines.append(f"- **Failed checks, {solver}:** {', '.join(wrong) or 'none'}.\n")
        for solver in SOLVERS:
            ends = [
                f"{r.instance} ({how_ended(r)}, {r.seconds:.0f} s)"
                for r in self.runs(solver)
                if r.cut_short
            ]
            lines.append(
                f"- **Unsolved, not ended by the time limit, {solver}:** "
                f"{', '.join(ends) or 'none'}.\n"
            )
        return "".join(lines)


def ratio(values: list[float]) -> str:
    return f"{values[0] / values[1]:.1f}"


def how_ended(run: Run) -> str:
    """The status, or that the benchmark killed the run (SIGKILL is exit -9)."""
    return "killed" if "(exit -9)" in run.status else run.status


def with_block(text: str, name: str, body: str, path: Path) -> str:
    block = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", flags=re.S)
    updated, blocks = block.subn(lambda m: m[1] + body + m[2], text)
    if blocks != 1:
        raise SystemExit(f"{path}: {blocks} {name} blocks, not 1")
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the pages' benchmark numbers.")
    parser.add_argument("--check", action="store_true", help="only compare")
    args = parser.parse_args()
    results = Results(read_pairs(ROWS))
    summary = {"results": results.table(), "claim": results.claim()}
    stale = []
    for path, blocks in ((README, summary), (PAGE, {**summary, "endings": results.endings()})):
        page = path.read_text(encoding="utf-8")
        updated = page
        for name, body in blocks.items():
            updated = with_block(updated, name, body, path)
        if updated != page:
            stale.append(str(path.relative_to(ROOT)))
            if not args.check:
                path.write_text(updated, encoding="utf-8")
    if args.check and stale:
        raise SystemExit(
            f"{', '.join(stale)}: not the numbers of {ROWS.relative_to(ROOT)}: "
            "run python3 docs/update_results.py"
        )


if __name__ == "__main__":
    main()
