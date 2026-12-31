"""Where the CPU time of run_mip_profile.py's solves went, by stage and by kernel (#888).

Two splits of the same samples:

- Stages, which add up to 100 %. A sub-MIP is a MIP of its own: its time goes to
  its own stages, and the share of time inside sub-MIPs is a column apart. A
  stage has the LPs it solves.
- Kernels wherever they run: the dual simplex's phases in all its solves, the
  triangular solves, memory management.

mipx's simplex phases are those of its actual-work clock: the SIMPLEX files mark
the end of a phase with lapWork(phase), so a line belongs to the first mark
after it. A line past its function's last mark belongs to the next function with
one that the caller runs. This reads the checkout's source, which must be the
one profiled.

A share is of a solve's cycles, not of its samples: the samples are not evenly
spaced (profile_sampler.c), and code that makes system calls gets more of them.
A sample's cycles, those since the one before, go to the stack it found.
"""

from __future__ import annotations

import functools
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from highs_panel_report import ARMS
from mip_profile_samples import Frame, Symbols, read_images, read_profile, stacks
from run_highs_panel import digest

REPO = Path(__file__).resolve().parents[2]
SOURCES = ("mipx-solve", "libhighs", "highs")
SIMPLEX = ("src/lp/dual_simplex.cpp", "src/lp/dual_simplex_pass.cpp")

STAGES = (
    "presolve",
    "root LP",
    "separation",
    "cut LPs",
    "FJ",
    "other heuristics",
    "node LP",
    "strong branching",
    "propagation",
    "nodes",
    "other",
)
PHASES = (
    "set-up",
    "refactor",
    "pricing",
    "BTRAN",
    "PRICE",
    "ratio test",
    "FTRAN",
    "x and dual updates",
    "edge weights",
    "LU update",
    "other LP",
)

# The first rule that a frame matches, frames taken outermost first, gives the stage.
Rules = tuple[tuple[str, re.Pattern[str]], ...]
MIPX_STAGES: Rules = (
    ("presolve", re.compile(r"\b(Presolver|PostsolveStack)::|::runRootProbing\(")),
    ("FJ", re.compile(r"FeasibilityJump")),
    (
        "other heuristics",
        re.compile(
            r"\bHeuristicRuntime::(?!runRootPortfolio)|Heuristic::|\bSubMipDive::"
            r"|::runRoot(SubMip|ReducedCostSubMip|CutoffProbing)|\bsolveSubMip\("
        ),
    ),
    ("strong branching", re.compile(r"\bReliabilityBranching::|[rR]ootLpLookahead")),
    (
        "propagation",
        re.compile(
            r"\b(DomainPropagator|ObjectivePropagator|ReducedCostFixer)::"
            r"|::(propagate\w*|learn\w*Conflict\w*|enforceSymmetryBounds)\("
        ),
    ),
    (
        "cuts",
        re.compile(r"::(runCuttingPlanes|separateSlackCuts)\(|\b(SeparatorManager|CutPool)::"),
    ),
    ("LP", re.compile(r"\bDualSimplexSolver::solve\(")),
)
HIGHS_STAGES: Rules = (
    ("presolve", re.compile(r"\bHPresolve::|::runMipPresolve\(")),
    ("FJ", re.compile(r"[fF]easibilityJump")),
    ("other heuristics", re.compile(r"\bHighsPrimalHeuristics::|::trivialHeuristics\(")),
    ("strong branching", re.compile(r"\bHighsSearch::selectBranchingCandidate\(")),
    ("cuts", re.compile(r"\bHighsSeparation::|::rootSeparationRound\(")),
    (
        "propagation",
        re.compile(
            r"\bHighsDomain::(propagate|conflictAnaly|ConflictSet|tightenCoefficients)"
            r"|\bHighsRedcostFixing::|\bHighsSearch::add\w*Conflict\("
        ),
    ),
    ("LP", re.compile(r"\bHighsLpRelaxation::(resolveLp|run)\(")),
)
# A frame of the tree search, and of the function that solves one MIP (not of
# a lambda in it, which would count as one more MIP).
TREE = {
    "mipx": re.compile(r"\bMipSolver::(solveSerial|processNode)\("),
    "highs": re.compile(r"\b(HighsSearch|HighsNodeQueue)::"),
}
MIP = {
    "mipx": re.compile(r"\bMipSolver::solveMinimizationOnce\([^()]*\)$"),
    "highs": re.compile(r"\bHighsMipSolver::run\([^()]*\)$"),
}
STAGE_RULES = {"mipx": MIPX_STAGES, "highs": HIGHS_STAGES}

LAP_PHASE = {
    "Rebuild": "refactor",
    "Pricing": "pricing",
    "RowSolve": "BTRAN",
    "RowPrice": "PRICE",
    "RatioTest": "ratio test",
    "ColumnSolve": "FTRAN",
    "FlipUpdate": "x and dual updates",
    "PrimalUpdate": "x and dual updates",
    "DualUpdate": "x and dual updates",
    "WeightUpdate": "edge weights",
    "WeightInit": "edge weights",
    "LuUpdate": "LU update",
    "Other": "other LP",
}
# mipx's Rebuild has the triangular solves and the PRICE of recomputing x and the
# duals, so HiGHS's, wherever in the stack this is, are its refactor phase too.
HIGHS_REBUILD = re.compile(r"\bHEkk(Dual|Primal)?::(rebuild|compute(Primal|Dual))\(")
# A tableau row for a cut or a fixing has a BTRAN too. In mipx it has no mark.
HIGHS_SOLVE = re.compile(r"\bHEkk::solve\(")
# HiGHS's other phases have functions of their own: the first match, innermost frame first.
HIGHS_PHASES: Rules = (
    ("refactor", re.compile(r"\bHFactor::(build|rebuild)\(|\bHEkk::computeFactor\(")),
    ("LU update", re.compile(r"\bHFactor::update\(|\bHEkk::updateFactor\(")),
    (
        "edge weights",
        re.compile(
            r"\bHEkkDual::updateFtranDSE\(|::update(DualSteepestEdge|DualDevex)Weights\("
            r"|::(devDse|initialiseDevex|computeDualSteepestEdge)\w*\("
        ),
    ),
    (
        "PRICE",
        re.compile(r"\bHEkk::(tableauRowPrice|choosePriceTechnique)\(|Matrix::price\w*\("),
    ),
    ("x and dual updates", re.compile(r"\bHEkkDual::(updateFtranBFRT|updateDual|updatePrimal)\(")),
    ("FTRAN", re.compile(r"\bHEkkDual::updateFtran\(")),
    ("BTRAN", re.compile(r"\bHEkk::(btran|unitBtran)\(|\bHSimplexNla::btran\(")),
    ("ratio test", re.compile(r"\bHEkkDual::chooseColumn\w*\(")),
    ("pricing", re.compile(r"\bHEkkDual::chooseRow\(")),
    ("set-up", re.compile(r"\bHEkk(Dual)?::initialise\w*\(")),
)
# What mipx does for a solve before its first mark.
MIPX_SET_UP = re.compile(r"\bDualSimplexSolver::(makeBasisMatrix|buildBasisMatrixSource)\(")
LP = {
    "mipx": re.compile(r"\b(DualSimplexSolver|SparseLU)::"),
    "highs": re.compile(r"\b(HEkk\w*|HFactor|HSimplexNla)::"),
}
TRIANGULAR = re.compile(r"::(ftran|btran)\w*\(", re.IGNORECASE)
ALLOCATION = re.compile(r"^libsystem_malloc\.dylib$|^libc\+\+abi\.dylib$")
COPY = re.compile(r"^libsystem_platform\.dylib$")
LIBRARY = re.compile(r"^_Z+NK?St|^decltype|^<|\.dylib$")

FEW = 100  # a solve with fewer samples is left out of the means
KERNELS = ("triangular solves", "allocation", "memory copy and fill")


class LapLines:
    """The simplex phase of each line of one source file, from its lapWork marks."""

    _LAP = re.compile(r"\blapWork\(ActualWorkStats::(\w+)\)")
    _LAMBDA = re.compile(r"^( +)(?:const )?auto&? \w+ = \[.*\{$")
    _FUNCTION = re.compile(r"^[A-Za-z].*?(\w+)\(.*")
    _CALL = re.compile(r"\b(\w+)\(\)")

    def __init__(self, source: str) -> None:
        lines = source.splitlines()
        self.laps = [
            (number, match[1])
            for number, line in enumerate(lines, 1)
            if (match := self._LAP.search(line))
        ]
        self.blocks: list[tuple[int, int]] = []
        self.first: dict[str, str] = {}  # a function's first mark
        self.calls = [
            (number, match[1])
            for number, line in enumerate(lines, 1)
            for match in self._CALL.finditer(line)
        ]
        start, name = 0, ""
        open_lambdas: list[tuple[str, int]] = []
        for number, line in enumerate(lines, 1):
            if match := self._FUNCTION.match(line):
                start, name = number, match[1]
            elif line == "}":
                self.blocks.append((start, number))
                if mark := self._mark(start, number):
                    self.first[name] = mark
            elif match := self._LAMBDA.match(line):
                open_lambdas.append((match[1], number))
            elif open_lambdas and line.startswith(open_lambdas[-1][0] + "};"):
                self.blocks.append((open_lambdas.pop()[1], number))

    def _mark(self, start: int, end: int) -> str | None:
        return next((name for at, name in self.laps if start <= at <= end), None)

    def phase(self, line: int) -> str | None:
        """The first mark after LINE in its own function or lambda, if it has one.

        In one without any mark, the first mark of the next function called."""
        inside = [block for block in self.blocks if block[0] <= line <= block[1]]
        if not inside:
            return None
        start, end = min(inside, key=lambda block: block[1] - block[0])
        if self._mark(start, end):
            return self._mark(line, end)
        called = (name for at, name in self.calls if line < at <= end)
        return next((self.first[name] for name in called if name in self.first), None)


def simplex_laps() -> dict[str, LapLines]:
    """The marks of the checkout's simplex files, by file name."""
    return {Path(name).name: LapLines((REPO / name).read_text()) for name in SIMPLEX}


def mip_frames(arm: str, stack: list[Frame]) -> tuple[list[Frame], int]:
    """The frames below the innermost MIP solve, and how many MIP solves enclose them."""
    found = [i for i, frame in enumerate(stack) if MIP[arm].search(frame.name)]
    return (stack[: found[0]] if found else stack), len(found)


def sub_mip(arm: str, stack: list[Frame]) -> bool:
    if arm == "mipx":  # a root restart solves its MIP again inside the first solve
        return any("solveSubMip(" in frame.name for frame in stack)
    return mip_frames(arm, stack)[1] > 1


def stage(arm: str, stack: list[Frame]) -> str:
    frames, _ = mip_frames(arm, stack)
    rules = STAGE_RULES[arm]
    tree = False
    for frame in reversed(frames):
        tree = tree or TREE[arm].search(frame.name) is not None
        for name, pattern in rules:
            if pattern.search(frame.name):
                if name == "LP":
                    return "node LP" if tree else "root LP"
                if name == "cuts":
                    solving = any(dict(rules)["LP"].search(f.name) for f in frames)
                    return "cut LPs" if solving else "separation"
                return name
    return "nodes" if tree else "other"


def highs_phase(stack: list[Frame]) -> str:
    if any(HIGHS_REBUILD.search(frame.name) for frame in stack):
        return "refactor"
    for frame in stack:
        for name, pattern in HIGHS_PHASES:
            if pattern.search(frame.name):
                solving = name != "BTRAN" or any(HIGHS_SOLVE.search(f.name) for f in stack)
                return name if solving else "other LP"
    return "other LP"


def lp_phase(arm: str, stack: list[Frame], laps: dict[str, LapLines]) -> str | None:
    """The simplex phase of a sample, or None outside the simplex solver."""
    if not any(LP[arm].search(frame.name) for frame in stack):
        return None
    if arm == "highs":
        return highs_phase(stack)
    if any("SparseLU::factorize" in frame.name for frame in stack):
        return "refactor"
    if any(MIPX_SET_UP.search(frame.name) for frame in stack):
        return "set-up"
    for frame in stack:
        if (marks := laps.get(frame.file)) and (phase := marks.phase(frame.line)):
            return LAP_PHASE[phase]
    return "other LP"


def qualified_name(name: str) -> str:
    """A function without its return type, arguments and templates; a lambda is its function."""
    if name.startswith("_Z"):  # a generic lambda's, which atos leaves mangled
        at = re.match(r"_Z+NK?", name)
        parts = []
        rest = name[at.end() :] if at else ""
        while match := re.match(r"\d+", rest):
            end = match.end() + int(match[0])
            parts.append(rest[match.end() : end])
            rest = rest[end:]
        name = "::".join(parts) or name
    name = name.replace("(anonymous namespace)::", "")
    name = re.sub(r"\boperator(\(\)|<=>|<<=?|>>=?|->\*?|[<>]=?| (?=\w))", "operator", name)
    while (plain := re.sub(r"<[^<>]*>", "", name)) != name:
        name = plain
    name = re.sub(r"::(\$_\d+|'lambda).*$", "", name.partition("(")[0])
    return re.sub(r"^.* (?=\S+$)", "", name.strip())


@functools.cache
def short_name(frame: Frame) -> str:
    """Class::function."""
    return "::".join(qualified_name(frame.name).split("::")[-2:]).removeprefix("mipx::")


@functools.cache
def in_library(frame: Frame) -> bool:
    """Whether a frame is the standard library's, a system library's or of no known function."""
    name = frame.name
    if not name or LIBRARY.search(name):
        return True
    return qualified_name(name).startswith("std::")


def own_function(stack: list[Frame]) -> str:
    """The innermost function that is not the standard library's."""
    return next((short_name(f) for f in stack if not in_library(f)), "?")


@dataclass
class Split:
    """One solve's cycles, by what its samples found running."""

    samples: int = 0
    all_cycles: int = 0
    in_sub_mips: int = 0
    stages: Counter[str] = field(default_factory=Counter)
    phases: Counter[str] = field(default_factory=Counter)
    kernels: Counter[str] = field(default_factory=Counter)
    by_stage: Counter[str] = field(default_factory=Counter)  # "stage|phase or kernel"
    functions: Counter[str] = field(default_factory=Counter)
    with_callees: Counter[str] = field(default_factory=Counter)
    # By stage, over the samples that follow one of the same stage.
    instructions: Counter[str] = field(default_factory=Counter)
    cycles: Counter[str] = field(default_factory=Counter)


def kernels(stack: list[Frame], in_lp: bool) -> list[str]:
    found = []
    if in_lp and any(TRIANGULAR.search(frame.name) for frame in stack):
        found.append("triangular solves")
    if any(ALLOCATION.search(frame.name) for frame in stack):
        found.append("allocation")
    elif stack and COPY.search(stack[0].name):
        found.append("memory copy and fill")
    return found


def split(arm: str, prefix: Path, symbols: Symbols, laps: dict[str, LapLines]) -> Split:
    profile = read_profile(prefix)
    found = stacks(profile, symbols)
    result = Split(len(found), sum(sample.cycles for sample in profile.samples))
    stages = []
    for stack, sample in zip(found, profile.samples, strict=True):
        cycles = sample.cycles
        name = stage(arm, stack)
        stages.append(name)
        result.stages[name] += cycles
        result.in_sub_mips += cycles * sub_mip(arm, stack)
        result.functions[own_function(stack)] += cycles
        for function in {short_name(f) for f in stack if not in_library(f)}:
            result.with_callees[function] += cycles
        phase = lp_phase(arm, stack, laps)
        if phase:
            result.phases[phase] += cycles
            result.by_stage[f"{name}|{phase}"] += cycles
        for kernel in kernels(stack, phase is not None):
            result.kernels[kernel] += cycles
            result.by_stage[f"{name}|{kernel}"] += cycles
    for (before, after), sample in zip(pairwise(stages), profile.samples[1:], strict=True):
        if before == after:
            result.instructions[after] += sample.instructions
            result.cycles[after] += sample.cycles
    return result


def pair(values: dict[str, float | None]) -> str:
    return " / ".join("-" if values[arm] is None else f"{values[arm]:.1f}" for arm in ARMS)


def percent(cycles: int, solve: Split) -> float | None:
    return 100 * cycles / solve.all_cycles if solve.all_cycles else None


def share(splits: dict[str, Split], of: str, name: str) -> dict[str, float | None]:
    return {arm: percent(getattr(s, of)[name], s) for arm, s in splits.items()}


def mean(cells: list[dict[str, Split]], of: str, name: str) -> dict[str, float | None]:
    """Over the cells, each counting the same; None if there are none."""
    if not cells:
        return dict.fromkeys(ARMS)
    shares = [share(splits, of, name) for splits in cells]
    return {arm: sum(s[arm] or 0.0 for s in shares) / len(shares) for arm in ARMS}


def enough(cells: dict[str, dict[str, Split]]) -> dict[str, dict[str, Split]]:
    return {c: s for c, s in cells.items() if all(arm.samples >= FEW for arm in s.values())}


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    rule = ["---", *["---:"] * (len(head) - 1)]
    return ["| " + " | ".join(row) + " |" for row in (head, rule, *rows)] + [""]


def per_cell(cells: dict[str, dict[str, Split]], of: str, names: tuple[str, ...]) -> list[str]:
    rows = [
        [cell, *(pair(share(splits, of, name)) for name in names)] for cell, splits in cells.items()
    ]
    every = list(enough(cells).values())
    rows.append(["**mean**", *(pair(mean(every, of, name)) for name in names)])
    return table(["Instance", *names], rows)


def ipc(cells: list[dict[str, Split]], name: str) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for arm in ARMS:
        cycles = sum(splits[arm].cycles[name] for splits in cells)
        total = sum(splits[arm].instructions[name] for splits in cells)
        result[arm] = total / cycles if cycles else None
    return result


def function_table(arm: str, cells: dict[str, dict[str, Split]], of: str, count: int) -> list[str]:
    """The COUNT functions with the highest mean share, and the cell with the highest of each."""
    shares: dict[str, dict[str, float]] = {}
    for cell, splits in cells.items():
        for name, cycles in getattr(splits[arm], of).items():
            shares.setdefault(name, {})[cell] = percent(cycles, splits[arm]) or 0.0
    rows = []
    for name in sorted(shares, key=lambda n: (-sum(shares[n].values()), n))[:count]:
        most = max(shares[name], key=lambda cell: shares[name][cell])
        average = sum(shares[name].values()) / len(cells)
        rows.append([f"`{name}`", f"{average:.1f}", f"{shares[name][most]:.1f}", most])
    return table(["Function", "mean", "most", "in"], rows)


def render(
    out: Path, cells: dict[str, dict[str, Split]], walls: dict[str, dict[str, float]]
) -> str:
    manifest = json.loads((out / "manifest.json").read_text())
    every = list(enough(cells).values())
    text = [
        "# Where the CPU time goes, mipx / HiGHS, % of a solve's cycles",
        "",
        f"mipx {manifest['commit']}, {manifest['highs_version'].partition(' Githash')[0]}. "
        f"{manifest['machine']}. Defaults, one thread, {manifest['time_limit']:g} s, "
        f"{manifest['jobs']} solves at a time. Started {manifest['started']}.",
        "",
        "## Stages",
        "",
        "GHz is a solve's cycles over its wall time: the cores differ in speed, and macOS picks.",
        f"The means leave out solves of under {FEW} samples: "
        f"{', '.join(sorted(cells.keys() - enough(cells).keys())) or 'none'}.",
        "",
        *table(
            ["Instance", "wall s", "GHz", "in sub-MIPs", *STAGES],
            [
                [
                    cell,
                    pair({arm: walls[cell][arm] for arm in ARMS}),
                    pair({arm: s.all_cycles / walls[cell][arm] / 1e9 for arm, s in splits.items()}),
                    pair({arm: percent(s.in_sub_mips, s) for arm, s in splits.items()}),
                    *(pair(share(splits, "stages", name)) for name in STAGES),
                ]
                for cell, splits in cells.items()
            ]
            + [["**mean**", "", "", "", *(pair(mean(every, "stages", name)) for name in STAGES)]],
        ),
        "## The simplex solver's phases, in every stage",
        "",
        *per_cell(cells, "phases", PHASES),
        "## Kernels, in every stage",
        "",
        *per_cell(cells, "kernels", KERNELS),
        "## Phases and kernels by stage, mean over the solves",
        "",
        *table(
            ["Stage", *PHASES, *KERNELS],
            [
                [name, *(pair(mean(every, "by_stage", f"{name}|{k}")) for k in PHASES + KERNELS)]
                for name in STAGES
            ],
        ),
        "## Instructions per cycle, by stage",
        "",
        *table(["Stage", "mipx / HiGHS"], [[name, pair(ipc(every, name))] for name in STAGES]),
    ]
    for arm in ARMS:
        text += [f"## Functions, {arm}: % of a solve's cycles in the function itself", ""]
        text += function_table(arm, enough(cells), "functions", 30)
        text += [f"## Functions, {arm}: % of a solve's cycles, what it calls included", ""]
        text += function_table(arm, enough(cells), "with_callees", 60)
    return "\n".join(text)


def solver_images(out: Path) -> set[str]:
    """The files that hold the profiled solvers' code."""
    images = {path for run in out.glob("*/*.images") for _, path in read_images(run)}
    return {path for path in images if Symbols(SOURCES).has_source(path)}


def check_sources(out: Path) -> None:
    """Refuses a profile whose solvers or simplex source have changed since."""
    record = out / "sources.json"
    if not record.is_file():
        raise SystemExit(f"{record} is missing: the run that profiled did not end")
    for name, expected in json.loads(record.read_text()).items():
        path = REPO / name  # an image's is absolute
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"{path} is not what was profiled: the report would name wrong code")


def write_report(out: Path) -> str:
    check_sources(out)
    laps = simplex_laps()
    symbols = Symbols(SOURCES)
    cells: dict[str, dict[str, Split]] = {}
    walls: dict[str, dict[str, float]] = {}
    missing = []
    for folder in sorted(path.parent for path in out.glob("*/mipx.log")):
        runs = {arm: folder / arm for arm in ARMS}
        # No images: the solve was killed. No json: the whole run was.
        if not all(p.with_suffix(e).is_file() for p in runs.values() for e in (".images", ".json")):
            missing.append(folder.name)
            continue
        cells[folder.name] = {arm: split(arm, p, symbols, laps) for arm, p in runs.items()}
        walls[folder.name] = {
            arm: json.loads(p.with_suffix(".json").read_text())["wall"] for arm, p in runs.items()
        }
    if not cells:
        raise SystemExit(f"no profiled cell in {out}")
    text = render(out, cells, walls)
    if missing:
        text += f"\nWithout a profile of both solvers, and left out: {', '.join(missing)}\n"
    (out / "profile.md").write_text(text)
    return text
