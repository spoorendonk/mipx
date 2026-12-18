"""Read, check and tabulate the runs of run_highs_panel.py (#869).

Everything here is read from a run's files, so the tables can be written again
(`run_highs_panel.py --report DIR`) without solving again:

  OUT/manifest.json            binaries, machine, limits, the panel's optima
  OUT/<instance>-<copy>/<arm>.log   the solver's output, each line after its arrival time
  OUT/<instance>-<copy>/<arm>.sol   the solution file it wrote
  OUT/<instance>-<copy>/<arm>.json  exit code, wall time, machine load
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from permute_mps import read_lines

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

ARMS = ("mipx", "highs")
SHIFT = 10.0  # seconds, of the shifted geometric mean
GAP_RULE = 1e-4  # both solvers' default relative gap
STRICT_RULE = 1e-6
CLAIMS = ("Optimal", "Gap limit")  # the statuses that claim the optimum
TOL = 1e-6  # feasibility, objective and bound checks, relative to max(1, |value|)


# --- The original model, and a solution checked against it ---


@dataclass
class Model:
    """A minimization MPS model by row and column name."""

    offset: float = 0.0
    cost: dict[str, float] = field(default_factory=dict)
    entries: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # by column
    integers: set[str] = field(default_factory=set)
    sense: dict[str, str] = field(default_factory=dict)
    rhs: dict[str, float] = field(default_factory=dict)
    ranges: dict[str, float] = field(default_factory=dict)
    lower: dict[str, float] = field(default_factory=dict)
    upper: dict[str, float] = field(default_factory=dict)
    objective: str = ""
    bounded: set[str] = field(default_factory=set)  # the columns BOUNDS names

    def sides(self, row: str) -> tuple[float, float]:
        rhs, sense, span = self.rhs.get(row, 0.0), self.sense[row], self.ranges.get(row)
        if sense == "N":
            return -math.inf, math.inf
        if span is None:
            return (
                -math.inf if sense == "L" else rhs,
                math.inf if sense == "G" else rhs,
            )
        if sense == "G" or (sense == "E" and span >= 0):
            return rhs, rhs + abs(span)
        return rhs - abs(span), rhs


def pairs(tokens: list[str]) -> Iterable[tuple[str, float]]:
    """The name-value pairs of a data line, after its set name if it has one."""
    rest = tokens[len(tokens) % 2 :]
    return ((rest[i], float(rest[i + 1])) for i in range(0, len(rest), 2))


def add_column(model: Model, tokens: list[str], integer: bool) -> None:
    col = tokens[0]
    entries = model.entries.setdefault(col, [])
    if integer:
        model.integers.add(col)
    for row, value in pairs(tokens):
        if row == model.objective:
            model.cost[col] = model.cost.get(col, 0.0) + value
        else:
            entries.append((row, value))


def add_bound(model: Model, tokens: list[str]) -> None:
    kind = tokens[0]
    if kind in ("FR", "MI", "PL", "BV"):  # the value, if there is one, means nothing
        col, value = tokens[2] if len(tokens) > 2 else tokens[1], 0.0
    else:
        col, value = tokens[-2], float(tokens[-1])
    model.bounded.add(col)
    if kind in ("BV", "LI", "UI"):
        model.integers.add(col)
    if kind in ("UP", "UI") and value < 0 and col not in model.lower:
        model.lower[col] = -math.inf
    if kind in ("LO", "LI", "FX"):
        model.lower[col] = value
    if kind in ("UP", "UI", "FX"):
        model.upper[col] = value
    if kind in ("FR", "MI"):
        model.lower[col] = -math.inf
    if kind == "BV":
        model.lower[col], model.upper[col] = 0.0, 1.0


def add_row(model: Model, tokens: list[str]) -> None:
    if tokens[0] == "N" and not model.objective:
        model.objective = tokens[1]
    else:
        model.sense[tokens[1]] = tokens[0]


def add_rhs(model: Model, tokens: list[str]) -> None:
    for row, value in pairs(tokens):
        if row == model.objective:
            model.offset = -value
        else:
            model.rhs[row] = value


def add_ranges(model: Model, tokens: list[str]) -> None:
    model.ranges.update(pairs(tokens))


def refuse_maximization(_: Model, tokens: list[str]) -> None:
    if tokens[-1].upper().startswith("MAX"):
        raise ValueError("a maximization, which these checks do not handle")


SECTIONS = {
    "OBJSENSE": refuse_maximization,
    "OBJSENCE": refuse_maximization,
    "ROWS": add_row,
    "RHS": add_rhs,
    "RANGES": add_ranges,
    "BOUNDS": add_bound,
}


def read_model(path: Path) -> Model:
    model = Model()
    section, integer = "", False
    for line in read_lines(path):
        tokens = line.split()
        if not tokens or line.startswith("*"):
            continue
        header = not line[0].isspace()
        if header:
            section = tokens[0]
        if header and len(tokens) == 1:
            continue
        if section == "COLUMNS" and len(tokens) >= 3 and tokens[1] == "'MARKER'":
            integer = tokens[2] == "'INTORG'"
        elif section == "COLUMNS":
            add_column(model, tokens, integer)
        elif section in SECTIONS:  # NAME is not, nor ENDATA
            SECTIONS[section](model, tokens)
    # An integer column without any bound is [0, 1], as both solvers read it (#877).
    model.upper.update(dict.fromkeys(model.integers - model.bounded, 1.0))
    return model


def outside(value: float, lower: float, upper: float) -> float:
    """How far `value` lies outside [lower, upper], relative to the side it misses."""
    miss = 0.0
    if value < lower:
        miss = (lower - value) / max(1.0, abs(lower))
    if value > upper:
        miss = max(miss, (value - upper) / max(1.0, abs(upper)))
    return miss


def check_point(model: Model, point: dict[str, float]) -> tuple[float, float]:
    """The point's objective in the model, and its largest violation."""
    unknown = point.keys() - model.entries.keys()
    if unknown:
        raise ValueError(f"the solution has a column the model lacks: {min(unknown)}")
    objective, worst = model.offset, 0.0
    activity = dict.fromkeys(model.sense, 0.0)
    for col, entries in model.entries.items():
        x = point.get(col, 0.0)
        objective += model.cost.get(col, 0.0) * x
        worst = max(worst, outside(x, model.lower.get(col, 0.0), model.upper.get(col, math.inf)))
        if col in model.integers:
            worst = max(worst, abs(x - round(x)))
        for row, value in entries:
            activity[row] += value * x
    for row, value in activity.items():
        worst = max(worst, outside(value, *model.sides(row)))
    return objective, worst


def read_point(path: Path) -> dict[str, float] | None:
    """The columns of a mipx or HiGHS solution file; None if it holds no point."""
    point: dict[str, float] | None = None
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if re.match(r"(# )?Columns:? \d+$", line):
            point = {}
        elif point is not None and line.startswith("#"):
            break  # HiGHS's rows
        elif point is not None and line.strip():
            name, value = line.rsplit(maxsplit=1)
            point[name] = float(value)
    return point


# --- The logs ---


@dataclass
class Event:
    """What a log line says about the bounds at its arrival time."""

    time: float
    bound: float | None = None
    incumbent: float | None = None
    found: bool = False  # an incumbent whose value the line does not give


@dataclass
class Log:
    status: str = "no status"
    objective: float | None = None
    bound: float | None = None
    gap: float | None = None  # relative, as the solver states it
    nodes: int | None = None
    events: list[Event] = field(default_factory=list)
    phases: dict[str, float] = field(default_factory=dict)
    last: str = ""  # mipx's phase when it stopped


def number(text: str | None) -> float | None:
    try:
        value = float(text or "")
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def stamped(path: Path) -> list[tuple[float, str]]:
    """The log's lines with the time each arrived (its first 10 characters)."""
    return [(float(row[:10]), row[11:]) for row in path.read_text().splitlines()]


PHASES = ("presolve", "root LP", "root cuts", "root heuristics", "other root", "tree")
REAL_SHARE = 0.01  # of the wall time, for a phase to be the one a run stopped in

# mipx prints a phase's line at its end, so the time up to the line is the
# phase's. A root restart passes through the phases again.
MILESTONES: tuple[tuple[str, str], ...] = (
    (r"(Presolve|Clique table|Probing)\b", "presolve"),
    (r"(Method +Iteration|Dual +\d+ |Root LP )", "root LP"),
    (
        r"( +cut-round |Slack root cuts:|Cutting planes |  (cuts|policy|strengthened)\[)",
        "root cuts",
    ),
    (r"(Pre-root |Root heuristics:|Root reduced-cost sub-MIP:|Sub-MIP RENS:)", "root heuristics"),
    (r"(Root RC fixing:|Cutoff probing:|Exact refinement:|Root restart )", "other root"),
    (r" +Nodes +Active ", "other root"),
)
# The phase a run was in when it stopped after a phase's last line. Presolve's
# lines come at its end, the others' during the phase or at its end.
NEXT_PHASE = {
    "": "presolve",
    "presolve": "root LP",
    "root LP": "root LP",
    "root cuts": "root cuts",
    "root heuristics": "root heuristics",
    "other root": "other root",
}


def phase_times(lines: list[tuple[float, str]], wall: float) -> tuple[dict[str, float], str]:
    """Seconds in each phase of a mipx run, and the phase it stopped in.

    That is the last phase with a real share of the wall time: a run that
    meets its limit in one phase still prints the first lines of the next.
    """
    spent = dict.fromkeys(PHASES, 0.0)
    stretches: list[tuple[str, float]] = []  # consecutive times in one phase merged

    def add(phase: str, seconds: float) -> None:
        spent[phase] += seconds
        if stretches and stretches[-1][0] == phase:
            seconds += stretches.pop()[1]
        stretches.append((phase, seconds))

    since, last = 0.0, ""
    for time, line in lines:
        phase = next((p for pattern, p in MILESTONES if re.match(pattern, line)), None)
        if phase is None:
            continue
        add(phase, time - since)
        since, last = time, NEXT_PHASE[phase]
        # These lines end their phase.
        if line.startswith("Pre-root "):
            last = "root LP"
        elif line.startswith("Root LP "):
            last = "root cuts"
        elif line.startswith("Cutting planes "):
            last = "root heuristics"
        elif line.startswith("Root restart "):
            last = "presolve"
        elif re.match(r" +Nodes +Active ", line):
            last = "tree"
            break
    last = last or "presolve"
    add(last, max(0.0, wall - since))
    real = [phase for phase, seconds in stretches if seconds >= REAL_SHARE * wall]
    return spent, real[-1] if real else last


MIPX_TREE = re.compile(
    r"[ *]{2} *\d+ +\d+ +-?\d+ +(?:\d+|-) +(?P<bound>\S+) +(?P<incumbent>\S+) +\S+ +\S+s$"
)
MIPX_EVENTS = (
    MIPX_TREE,
    re.compile(r"Root LP \(.*obj = (?P<bound>[^,\s]+)"),
    re.compile(r"Cutting planes .* -> (?P<bound>\S+)$"),
    re.compile(r"Cutoff probing: .*bound=\S+->(?P<bound>\S+)"),
    re.compile(r"Pre-root feasibility jump: .*objective=(?P<incumbent>\S+)"),
    re.compile(r"(?:Root reduced-cost sub-MIP|Sub-MIP RENS): .* incumbent=(?P<incumbent>\S+)"),
    re.compile(r"Root heuristics: .* wins=(?P<wins>[1-9]\d*)"),
    re.compile(r"Incumbent: (?P<incumbent>\S+) at "),  # --log-incumbents
)
# Src Proc. InQueue | Leaves Expl. | BestBound BestSol Gap | ...
HIGHS_ROW = re.compile(
    r" ?(?P<source>[A-Za-z]?) +[\d.]+[kMG]? +[\d.]+[kMG]? +[\d.]+[kMG]? +[\d.]+% +"
    r"(?P<bound>\S+) +(?P<incumbent>\S+) +\S+ "
)


def read_events(lines: list[tuple[float, str]], patterns: Iterable[re.Pattern[str]]) -> list[Event]:
    events = []
    for time, line in lines:
        match = next((m for p in patterns if (m := p.match(line))), None)
        if match:
            got = match.groupdict()
            events.append(
                Event(time, number(got.get("bound")), number(got.get("incumbent")), "wins" in got)
            )
    return events


def last_group(lines: list[tuple[float, str]], pattern: str) -> str | None:
    found = [m.group(1) for _, line in lines if (m := re.match(pattern, line))]
    return found[-1].strip() if found else None


def read_mipx_log(lines: list[tuple[float, str]], wall: float) -> Log:
    log = Log(events=read_events(lines, MIPX_EVENTS))
    log.status = last_group(lines, r"Status: (.+)$") or log.status
    log.objective = number(last_group(lines, r"Objective: (\S+)$"))
    log.nodes = int(last_group(lines, r"Nodes: (\d+)$") or 0)
    gap = number(last_group(lines, r"(?:Gap-limited|Best solution): .*\(gap (\S+)%\)"))
    log.gap = None if gap is None else gap / 100
    log.bound = max((e.bound for e in log.events if e.bound is not None), default=None)
    if log.status == "Optimal" and log.objective is not None:
        log.bound, log.gap = log.objective, 0.0
    elif log.bound is not None and log.objective is not None:
        # The tree's last line can be older than the final gap, which is
        # printed to 0.01 %: take the bound it proves at the least.
        if log.gap is not None:
            proven = log.gap + 0.5e-4
            log.bound = max(log.bound, log.objective - proven * max(1.0, abs(log.objective)))
        # Past the incumbent a bound only says that nothing better is left.
        log.bound = min(log.bound, log.objective)
    log.phases, log.last = phase_times(lines, wall)
    return log


def read_highs_log(lines: list[tuple[float, str]], wall: float) -> Log:
    log = Log(events=read_events(lines, (HIGHS_ROW,)))
    start = next(
        (i for i, (_, line) in enumerate(lines) if line.startswith("Solving report")), None
    )
    if start is None:
        return log
    report = lines[start:]
    log.status = last_group(report, r" +Status +(.+)$") or log.status
    log.objective = number(last_group(report, r" +Primal bound +(\S+)"))
    log.bound = number(last_group(report, r" +Dual bound +(\S+)"))
    gap = number(last_group(report, r" +Gap +([^\s%]+)%"))
    log.gap = None if gap is None else gap / 100
    log.nodes = int(last_group(report, r" +Nodes +(\d+)") or 0)
    return log


READERS: dict[str, Callable[[list[tuple[float, str]], float], Log]] = {
    "mipx": read_mipx_log,
    "highs": read_highs_log,
}


# --- One run, checked ---


@dataclass
class Run:
    instance: str
    copy: str
    arm: str
    optimum: float
    wall: float
    code: int
    load: float
    log: Log
    first_time: float | None
    first_value: float | None
    wrong: list[str]
    solved: bool  # claims optimality, within GAP_RULE of the optimum
    strict: bool  # the same within STRICT_RULE

    @property
    def primal_gap(self) -> float | None:
        obj = self.log.objective
        return None if obj is None else max(0.0, obj - self.optimum) / max(1.0, abs(self.optimum))

    @property
    def dual_gap(self) -> float | None:
        bound = self.log.bound
        if bound is None:
            return None
        return max(0.0, self.optimum - bound) / max(1.0, abs(self.optimum))


def first_incumbent(log: Log, wall: float) -> tuple[float | None, float | None]:
    """When the first incumbent was logged, and the first value logged for one."""
    values = [(e.time, e.incumbent) for e in log.events if e.incumbent is not None]
    times = [e.time for e in log.events if e.found or e.incumbent is not None]
    if log.objective is None and not times:
        return None, None
    # A root that ends the solve logs its solution only in the final report.
    return (times[0] if times else wall), (values[0][1] if values else log.objective)


def wrong_bounds(log: Log, optimum: float) -> list[str]:
    """Incumbents better than the optimum, and bounds past it while every
    known incumbent is worse than it, logged or final.

    With an optimal incumbent a bound past the optimum is right: it bounds
    what is better than the incumbent. So it is with one within the gap rule
    once the solver stops there.
    """
    scale = max(1.0, abs(optimum))
    slack = TOL * scale
    near = slack + (GAP_RULE * scale if log.status in CLAIMS else 0.0)
    incumbent: float | None = math.inf  # None: found, its value not logged yet
    for e in [*log.events, Event(math.inf, log.bound, log.objective)]:
        when = f"at {e.time:.1f} s" if math.isfinite(e.time) else "at the end"
        if e.found:
            incumbent = None
        if e.incumbent is not None:
            incumbent = e.incumbent
            if incumbent < optimum - slack:
                return [f"incumbent {incumbent:.10g} better than the optimum {optimum:.10g} {when}"]
        if e.bound is None or e.bound <= optimum + slack:
            continue
        if incumbent is not None and incumbent > optimum + near:
            return [f"bound {e.bound:.10g} past the optimum {optimum:.10g} {when}"]
    return []


def wrong_point(log: Log, model: Model, point: dict[str, float] | None) -> list[str]:
    if log.objective is None:
        return []
    if point is None:
        return ["an objective without a solution"]
    if not all(map(math.isfinite, point.values())):
        return ["the solution has a value that is not finite"]
    objective, violation = check_point(model, point)
    wrong = []
    if violation > TOL:
        wrong.append(f"solution violates the model by {violation:.2g}")
    if abs(objective - log.objective) > TOL * max(1.0, abs(objective)):
        wrong.append(f"solution's objective is {objective:.10g}, reported {log.objective:.10g}")
    return wrong


def wrong_claims(log: Log, optimum: float) -> list[str]:
    """Final claims that the known optimum refutes."""
    wrong = []
    scale = max(1.0, abs(optimum))
    if "infeasible" in log.status.lower() or "unbounded" in log.status.lower():
        wrong.append(f"claims {log.status}")
    if log.status in CLAIMS:
        allowed = max(log.gap or 0.0, GAP_RULE) + TOL
        if log.objective is None or abs(log.objective - optimum) > allowed * scale:
            wrong.append(f"claims {log.status} at {log.objective}, the optimum is {optimum:.10g}")
    return wrong


def read_run(
    cell: Path, instance: str, copy: str, arm: str, optimum: float, cap: float, model: Model
) -> Run:
    meta: dict[str, Any] = json.loads((cell / f"{arm}.json").read_text())
    log = READERS[arm](stamped(cell / f"{arm}.log"), meta["wall"])
    wrong = [
        *wrong_claims(log, optimum),
        *wrong_bounds(log, optimum),
        *wrong_point(log, model, read_point(cell / f"{arm}.sol")),
    ]
    claims = meta["code"] == 0 and log.status in CLAIMS and not wrong
    claims = claims and meta["wall"] <= cap + 1
    miss = math.inf if log.objective is None else abs(log.objective - optimum)
    miss /= max(1.0, abs(optimum))
    first_time, first_value = first_incumbent(log, meta["wall"])
    return Run(
        instance, copy, arm, optimum, meta["wall"], meta["code"], meta["load"], log,
        first_time, first_value, wrong,
        solved=claims and miss <= GAP_RULE + 1e-9, strict=claims and miss <= STRICT_RULE,
    )  # fmt: skip


def read_runs(out: Path, manifest: dict[str, Any]) -> list[Run]:
    runs = []
    for name, entry in manifest["instances"].items():
        model: Model | None = None
        for copy in manifest["copies"]:
            cell = out / f"{name}-{copy}"
            if not all((cell / f"{arm}.json").is_file() for arm in ARMS):
                continue  # a cell the run did not finish
            model = model or read_model(out / entry["model"])
            runs += [
                read_run(cell, name, copy, arm, entry["optimum"], manifest["time_limit"], model)
                for arm in ARMS
            ]
    return runs


# --- The tables ---


def shifted_geomean(times: list[float]) -> float:
    return math.exp(sum(math.log(t + SHIFT) for t in times) / len(times)) - SHIFT


def charged(run: Run, cap: float, *, strict: bool) -> float:
    return run.wall if (run.strict if strict else run.solved) else cap


def fmt(value: float | None, spec: str, scale: float = 1.0) -> str:
    return "-" if value is None else format(value * scale, spec)


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table with the first column left-aligned, the rest right."""
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def by_cell(runs: list[Run]) -> dict[tuple[str, str], dict[str, Run]]:
    cells: dict[tuple[str, str], dict[str, Run]] = {}
    for run in runs:
        cells.setdefault((run.instance, run.copy), {})[run.arm] = run
    return cells


def aggregate_table(runs: list[Run], cap: float) -> str:
    """Solved counts and shifted geomeans, over the original models and all copies."""
    groups = {"original models": [r for r in runs if r.copy == "orig"], "all copies": runs}
    rows = []
    for name, group in groups.items():
        arms = {arm: [r for r in group if r.arm == arm] for arm in ARMS}
        measures: list[tuple[str, Callable[[list[Run]], str]]] = [
            ("solved", lambda rs: f"{sum(r.solved for r in rs)} / {len(rs)}"),
            (
                "solved, objective within 1e-6",
                lambda rs: f"{sum(r.strict for r in rs)} / {len(rs)}",
            ),
            (
                "shifted geomean, s",
                lambda rs: f"{shifted_geomean([charged(r, cap, strict=False) for r in rs]):.1f}",
            ),
            (
                "shifted geomean, s, within 1e-6",
                lambda rs: f"{shifted_geomean([charged(r, cap, strict=True) for r in rs]):.1f}",
            ),
            ("no incumbent", lambda rs: str(sum(r.log.objective is None for r in rs))),
            ("wrong", lambda rs: str(sum(bool(r.wrong) for r in rs))),
        ]
        rows += [[f"{name}: {m}", *(f(arms[arm]) for arm in ARMS)] for m, f in measures if group]
    return table(["", "mipx", "HiGHS"], rows)


def mean_gap(runs: list[Run], which: str) -> str:
    """The mean gap in % over the copies that have one, and how many have none."""
    gaps = [g for r in runs if (g := getattr(r, which)) is not None]
    none = len(runs) - len(gaps)
    text = fmt(sum(gaps) / len(gaps) if gaps else None, ".2f", 100)
    return f"{text} ({none} none)" if none and gaps else text


def instance_table(runs: list[Run], cap: float) -> str:
    """One row per instance over its copies, the largest ratio first."""
    rows = []
    for name in dict.fromkeys(r.instance for r in runs):
        arms = [[r for r in runs if r.instance == name and r.arm == arm] for arm in ARMS]
        times = [shifted_geomean([charged(r, cap, strict=False) for r in rs]) for rs in arms]
        ratio = (times[0] + SHIFT) / (times[1] + SHIFT)
        solved = [f"{sum(r.solved for r in rs)}/{len(rs)}" for rs in arms]
        gaps = [mean_gap(arms[0], which) for which in ("primal_gap", "dual_gap")]
        row = [name, *solved, *(f"{t:.1f}" for t in times), f"{ratio:.2f}", *gaps]
        rows.append((ratio, row))
    rows.sort(key=lambda r: -r[0])
    header = ["Instance", "mipx solved", "HiGHS solved", "mipx s", "HiGHS s", "ratio"]
    header += ["mipx primal gap %", "mipx dual gap %"]
    return table(header, [row for _, row in rows])


def run_columns(run: Run) -> list[str]:
    status = "yes" if run.solved else run.log.status
    if run.code:
        status += f" (exit {run.code})"
    first = "-"
    if run.first_time is not None:
        first = f"{run.first_time:.1f}: {fmt(run.first_value, '.7g')}"
    return [
        status,
        f"{run.wall:.1f}",
        fmt(run.log.gap, ".2f", 100),
        fmt(run.log.objective, ".7g"),
        fmt(run.log.bound, ".7g"),
        fmt(run.log.nodes, ".0f"),
        first,
    ]


def cell_table(runs: list[Run]) -> str:
    columns = ["solved", "s", "gap %", "primal", "dual", "nodes", "first incumbent, s: value"]
    header = ["Instance", "copy", *columns, *(f"HiGHS {c}" for c in columns)]
    return table(
        header,
        [
            [name, copy, *(c for arm in ARMS for c in run_columns(cell[arm]))]
            for (name, copy), cell in by_cell(runs).items()
        ],
    )


def phase_table(runs: list[Run]) -> str:
    return table(
        ["Instance", "copy", *(f"{p}, s" for p in PHASES), "stopped in"],
        [
            [
                r.instance,
                r.copy,
                *(f"{r.log.phases[p]:.1f}" for p in PHASES),
                "-" if r.solved else r.log.last,
            ]
            for r in runs
            if r.arm == "mipx"
        ],
    )


def setup_text(manifest: dict[str, Any], runs: list[Run]) -> str:
    loads = [r.load for r in runs]
    arms = manifest["binaries"]
    return (
        f"mipx (SHA-256 `{arms['mipx']}`) run from a checkout at {manifest['commit']}, "
        f"{manifest['highs_version']} "
        f"(SHA-256 `{arms['highs']}`). {manifest['machine']}. Defaults, one thread, "
        f"{manifest['time_limit']:g} s, {manifest['jobs']} solves at a time, both solvers of a "
        f"cell started together, in alternating order. 1-minute load at the starts "
        f"{min(loads):.1f} to {max(loads):.1f}. Started {manifest['started']}.\n"
    )


def write_report(out: Path) -> str:
    """The report of a run directory as Markdown, also written to OUT/report.md."""
    manifest = json.loads((out / "manifest.json").read_text())
    runs = read_runs(out, manifest)
    if not runs:
        raise SystemExit(f"{out} has no finished cells")
    cap = manifest["time_limit"]
    wrong = [f"- {r.arm} on {r.instance} {r.copy}: {w}" for r in runs for w in r.wrong]
    sections = [
        ("Setup", setup_text(manifest, runs)),
        ("Aggregate", aggregate_table(runs, cap)),
        ("Wrong answers", "\n".join(wrong or ["None."]) + "\n"),
        ("Per instance, over its copies", instance_table(runs, cap)),
        ("Every cell", cell_table(runs)),
        ("Where mipx's time went", phase_table(runs)),
    ]
    text = "\n".join(f"### {title}\n\n{body}" for title, body in sections)
    (out / "report.md").write_text(text)
    return text
