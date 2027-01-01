"""Read, check and tabulate the runs of run_highs_panel.py (#869).

Everything here is read from a run's files, so the tables can be written again
(`run_highs_panel.py --report DIR`) without solving again:

  OUT/manifest.json            binaries, machine, limits, the panel's optima
  OUT/<instance>-<copy>/<arm>.log   the solver's output, each line after its arrival time
  OUT/<instance>-<copy>/<arm>.sol   the solution file it wrote
  OUT/<instance>-<copy>/<arm>.json  exit code, wall and CPU time, instructions, CPU
                                    cycles, machine load
  OUT/cutoff/<instance>-<copy>/     the same of the cells run with an objective cutoff (#898)

With a cutoff, both solvers log it as their best solution until they have a
better one. It is not read as one.

A run can have cuOpt's branch and bound, built for the CPU, as a third solver
(#1059): the manifest's binaries name the solvers. It writes no solution file.
"""

from __future__ import annotations

import json
import math
import re
import signal
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from permute_mps import read_lines

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

ARMS = ("mipx", "highs")
CUOPT = "cuopt"  # the third arm of a run that has one, never of one with a cutoff
NAMES = {"mipx": "mipx", "highs": "HiGHS", CUOPT: "cuOpt B&B"}
CUOPT_NOTE = """\
cuOpt B&B is not cuOpt: it is the branch and bound of cuOpt, built for the CPU.
It lacks cuOpt's GPU heuristics, early and structural heuristics, own presolve
and probing, row scaling, and PDLP and barrier at the root
([list](https://github.com/spoorendonk/cuopt/blob/cpu-only-26.10/cpp/cpu_only/README.md#what-is-missing-against-cuopt)).
Its two threads, the least cuOpt accepts, share one CPU. It writes no solution
file: its points are checked by its own driver, to cuOpt's tolerances.
"""
SHIFT = 10.0  # seconds, of the shifted geometric mean
GAP_RULE = 1e-4  # both solvers' default relative gap
STRICT_RULE = 1e-6
CPU_SHARE = 0.9  # of the wall time; a run at the time limit with less was short of CPU
CLAIMS = ("Optimal", "Gap limit")  # the statuses that claim the optimum
# mipx's Infeasible once its bound is within the gap rule of the cutoff: a proof
# of the optimum to the gap, without a solution.
PROVEN = "Cutoff proven"
CUTOFF = "cutoff"  # the folder of the cells run with one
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
    # Row -> the integer column and its value at which the row applies.
    indicators: dict[str, tuple[str, float]] = field(default_factory=dict)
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


def add_indicator(model: Model, tokens: list[str]) -> None:
    kind, row, col, value = tokens
    if kind != "IF" or row not in model.sense or col not in model.integers:
        raise ValueError(f"an INDICATORS line these checks cannot read: {' '.join(tokens)}")
    model.indicators[row] = (col, float(value))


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
    "INDICATORS": add_indicator,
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
    """The point's objective in the model, and its largest violation.

    A row with an indicator counts only where the point switches it on.
    """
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
        col, active = model.indicators.get(row, ("", 0.0))
        if not col or round(point.get(col, 0.0)) == active:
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
    tree: bool = field(default=False, compare=False)  # logged after the first node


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

    @property
    def root_bound(self) -> float | None:
        """The last bound before the first node was processed."""
        first = next((i for i, e in enumerate(self.events) if e.tree), None)
        if self.nodes == 1 or (first is None and not self.nodes):
            return self.bound  # the run ended in the root
        return max((e.bound for e in self.events[:first] if e.bound is not None), default=None)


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
# The lines that end their phase, and the phase after them. The first match counts.
PHASE_ENDS: tuple[tuple[str, str], ...] = (
    (r"Pre-root feasibility jump \(loaded model\)", "presolve"),
    (r"Pre-root ", "root LP"),
    (r"Root LP ", "root cuts"),
    (r"Cutting planes ", "root heuristics"),
    (r"Root restart ", "presolve"),
    (r" +Nodes +Active ", "tree"),
)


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
        since = time
        last = next((p for end, p in PHASE_ENDS if re.match(end, line)), NEXT_PHASE[phase])
        if last == "tree":
            break
    last = last or "presolve"
    add(last, max(0.0, wall - since))
    real = [phase for phase, seconds in stretches if seconds >= REAL_SHARE * wall]
    return spent, real[-1] if real else last


MIPX_TREE = re.compile(
    r"[ *]{2} *\d+ +\d+ +-?\d+ +(?:\d+|-) +(?P<bound>\S+) +(?P<incumbent>\S+) +\S+ +\S+s$"
)
# The solve holds this point to its end, so a worse one logged later is no incumbent.
MIPX_LOADED_JUMP = re.compile(
    r"Pre-root feasibility jump \(loaded model\): .*objective=(?P<incumbent>\S+)"
)
MIPX_EVENTS = (
    MIPX_TREE,
    MIPX_LOADED_JUMP,
    re.compile(r"Root LP \(.*obj = (?P<bound>[^,\s]+)"),
    re.compile(r"Time limit reached in the root LP\. Bound: (?P<bound>\S+)$"),
    re.compile(r"Cutting planes .* -> (?P<bound>\S+)$"),
    re.compile(r"Cutoff probing: .*bound=\S+->(?P<bound>\S+)"),
    re.compile(r"Pre-root feasibility jump: .*objective=(?P<incumbent>\S+)"),
    re.compile(r"(?:Root reduced-cost sub-MIP|Sub-MIP RENS): .* incumbent=(?P<incumbent>\S+)"),
    re.compile(r"Root heuristics: .* wins=(?P<wins>[1-9]\d*)"),
    re.compile(r"Incumbent: (?P<incumbent>\S+) at "),  # --log-incumbents
)
# Src Proc. InQueue | Leaves Expl. | BestBound BestSol Gap | ...
HIGHS_ROW = re.compile(
    r" ?(?P<source>[A-Za-z]?) +(?P<nodes>[\d.]+[kMG]?) +[\d.]+[kMG]? +[\d.]+[kMG]? +[\d.]+% +"
    r"(?P<bound>\S+) +(?P<incumbent>\S+) +\S+ "
)

CUOPT_EVENTS = (
    # Symbol Explored Unexplored Objective Bound IntInf Depth Iter/Node Gap Time.
    # A heuristic's row has only the objective, the bound, the gap and the time.
    re.compile(
        r"[ A-Z] +(?:(?P<nodes>\d+) +\d+ +)?(?P<incumbent>[+-]\S+) +(?P<bound>[+-]\S+) +"
        r"(?:\d+ +\d+ +\S+ +)?(?:[\d.]+%|-) +[\d.]+$"
    ),
    re.compile(r"New solution from primal heuristics\. Objective (?P<incumbent>\S+?)\.? "),
)


def is_cutoff(value: float | None, cutoff: float | None) -> bool:
    """Whether a logged value, of 7 digits at the least, is the cutoff itself."""
    if value is None or cutoff is None:
        return False
    return abs(value - cutoff) <= 1e-6 * max(1.0, abs(cutoff))


def read_events(
    lines: list[tuple[float, str]],
    patterns: Iterable[re.Pattern[str]],
    cutoff: float | None = None,
) -> list[Event]:
    events = []
    held = math.inf
    for time, line in lines:
        match = next((m for p in patterns if (m := p.match(line))), None)
        if match:
            got = match.groupdict()
            incumbent = number(got.get("incumbent"))
            if incumbent is not None:
                incumbent = min(incumbent, held)
                if match.re is MIPX_LOADED_JUMP:
                    held = incumbent
            if is_cutoff(incumbent, cutoff):
                incumbent = None
            tree = match.re is MIPX_TREE or (got.get("nodes") or "0") != "0"
            events.append(Event(time, number(got.get("bound")), incumbent, "wins" in got, tree))
    return events


def last_group(lines: list[tuple[float, str]], pattern: str) -> str | None:
    found = [m.group(1) for _, line in lines if (m := re.match(pattern, line))]
    return found[-1].strip() if found else None


def read_mipx_log(lines: list[tuple[float, str]], wall: float, cutoff: float | None = None) -> Log:
    log = Log(events=read_events(lines, MIPX_EVENTS, cutoff))
    log.status = last_group(lines, r"Status: (.+)$") or log.status
    log.objective = number(last_group(lines, r"Objective: (\S+)$"))
    log.nodes = int(last_group(lines, r"Nodes: (\d+)$") or 0)
    gap = number(last_group(lines, r"(?:Gap-limited|Best solution): .*\(gap (\S+)%\)"))
    log.gap = None if gap is None else gap / 100
    log.bound = max((e.bound for e in log.events if e.bound is not None), default=None)
    if log.status == "Infeasible" and cutoff is not None and last_group(lines, "(Gap-limited): "):
        log.status = PROVEN
    best = cutoff if log.objective is None else log.objective  # what the gap is to
    if log.status == "Optimal" and log.objective is not None:
        log.bound, log.gap = log.objective, 0.0
    elif best is not None and (log.bound is not None or log.status == PROVEN):
        # The tree's last line can be older than the final gap, which is
        # printed to 0.01 %: take the bound it proves at the least.
        bounds = [] if log.bound is None else [log.bound]
        if log.gap is not None:
            bounds.append(best - (log.gap + 0.5e-4) * max(1.0, abs(best)))
        # Past the incumbent a bound only says that nothing better is left.
        log.bound = min(max(bounds), best)
    if log.objective is None:
        log.gap = None
    log.phases, log.last = phase_times(lines, wall)
    return log


def read_highs_log(lines: list[tuple[float, str]], wall: float, cutoff: float | None = None) -> Log:
    log = Log(events=read_events(lines, (HIGHS_ROW,), cutoff))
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
    if is_cutoff(log.objective, cutoff):
        log.objective = log.gap = None
    return log


def read_cuopt_log(
    lines: list[tuple[float, str]], _wall: float, _cutoff: float | None = None
) -> Log:
    """The log of cuopt_mip_cpu, which ends in `key: value` lines."""
    log = Log(events=read_events(lines, CUOPT_EVENTS))
    status = last_group(lines, r"status: (\S+)$")
    log.status = "Optimal" if status == "optimal" else (status or log.status).replace("_", " ")
    log.objective = number(last_group(lines, r"objective: (\S+)$"))
    log.bound = number(last_group(lines, r"bound: (\S+)$"))
    log.gap = number(last_group(lines, r"gap: (\S+)$"))
    log.nodes = int(last_group(lines, r"nodes: (\d+)$") or 0)
    return log


def wrong_cuopt_point(lines: list[tuple[float, str]], log: Log) -> list[str]:
    """What cuopt_mip_cpu's own check of its point says. The check is of the
    model as read, to cuOpt's tolerances, and the objective is recomputed there."""
    if log.objective is None or last_group(lines, r"feasible: (\S+)$") == "yes":
        return []
    return ["the solution violates the model by cuOpt's own check"]


READERS: dict[str, Callable[..., Log]] = {  # of the lines, the wall time and the cutoff, if any
    "mipx": read_mipx_log,
    "highs": read_highs_log,
    CUOPT: read_cuopt_log,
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
    cpu: float | None = None  # CPU seconds, None in a run from before they were kept
    cpu_limited: bool = False  # the time limit was one in CPU time
    instructions: int | None = None
    cycles: int | None = None
    multiplexed: bool = False  # the two counts are scaled up, not exact

    @property
    def time(self) -> float:
        """By the clock of the limit."""
        return self.cpu if self.cpu_limited and self.cpu is not None else self.wall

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


def wrong_bounds(log: Log, optimum: float, cutoff: float | None = None) -> list[str]:
    """Incumbents better than the optimum, and bounds past it while every
    known incumbent is worse than it, logged or final.

    With an optimal incumbent a bound past the optimum is right: it bounds
    what is better than the incumbent. So it is with one within the gap rule
    once the solver stops there, and with the cutoff itself if the solver
    stopped within the gap rule of that, whatever worse point it logged.
    """
    scale = max(1.0, abs(optimum))
    slack = TOL * scale
    near = slack + (GAP_RULE * scale if log.status in (*CLAIMS, PROVEN) else 0.0)
    known = cutoff if log.status == PROVEN and cutoff is not None else math.inf
    incumbent: float | None = known  # None: found, its value not logged yet
    for e in [*log.events, Event(math.inf, log.bound, log.objective)]:
        when = f"at {e.time:.1f} s" if math.isfinite(e.time) else "at the end"
        if e.found:
            incumbent = None
        if e.incumbent is not None:
            incumbent = min(e.incumbent, known)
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


def ignored_cutoff(lines: list[tuple[float, str]], cutoff: float | None) -> list[str]:
    """The released HiGHS 1.16.1 says that it drops the cutoff and solves without."""
    dropped = any("Resetting the objective_bound" in line for _, line in lines)
    return ["did not use the cutoff"] if cutoff is not None and dropped else []


def read_run(
    cell: Path,
    instance: str,
    copy: str,
    arm: str,
    optimum: float,
    cap: float,
    model: Model,
    cutoff: float | None = None,
    clock: str = "wall",
) -> Run:
    meta: dict[str, Any] = json.loads((cell / f"{arm}.json").read_text())
    lines = stamped(cell / f"{arm}.log")
    log = READERS[arm](lines, meta["wall"], cutoff)
    if meta["code"] == -signal.SIGXCPU:
        log.status = "CPU time limit"
    if meta.get("stalled"):  # it ran up too little CPU time to reach its limit
        log.status = "stalled"
    if arm == CUOPT:
        wrong_solution = wrong_cuopt_point(lines, log)
    else:
        wrong_solution = wrong_point(log, model, read_point(cell / f"{arm}.sol"))
    wrong = [
        *ignored_cutoff(lines, cutoff),
        *wrong_claims(log, optimum),
        *wrong_bounds(log, optimum, cutoff),
        *wrong_solution,
    ]
    claims = meta["code"] == 0 and log.status in (*CLAIMS, PROVEN) and not wrong
    claims = claims and meta[clock] <= cap + 1
    miss = math.inf if log.objective is None else abs(log.objective - optimum)
    miss /= max(1.0, abs(optimum))
    first_time, first_value = first_incumbent(log, meta["wall"])
    return Run(
        instance, copy, arm, optimum, meta["wall"], meta["code"], meta["load"], log,
        first_time, first_value, wrong,
        solved=claims and (log.status == PROVEN or miss <= GAP_RULE + 1e-9),
        strict=claims and miss <= STRICT_RULE, cpu=meta.get("cpu"), cpu_limited=clock == "cpu",
        instructions=meta.get("instructions"), cycles=meta.get("cycles"),
        multiplexed=meta.get("multiplexed", False),
    )  # fmt: skip


def finished(cell: Path, arms: Iterable[str] = ARMS) -> bool:
    return all((cell / f"{arm}.json").is_file() for arm in arms)


def read_runs(out: Path, manifest: dict[str, Any], *, cutoff: bool = False) -> list[Run]:
    """The runs of the finished cells without a cutoff, or of those with one."""
    runs = []
    arms = tuple(manifest["binaries"])
    folder = out / CUTOFF if cutoff else out
    clock = manifest.get("clock", "wall")
    for name, entry in manifest["instances"].items():
        value = manifest["cutoffs"][name] if cutoff else None
        cells = {c: folder / f"{name}-{c}" for c in manifest["copies"]}
        cells = {c: cell for c, cell in cells.items() if finished(cell, arms)}
        if not cells:
            continue
        model = read_model(out / entry["model"])
        optimum, cap = entry["optimum"], manifest["time_limit"]
        runs += [
            read_run(cell, name, copy, arm, optimum, cap, model, value, clock)
            for copy, cell in cells.items()
            for arm in arms
        ]
    return runs


# --- The tables ---


def shifted_geomean(times: list[float]) -> float:
    return math.exp(sum(math.log(t + SHIFT) for t in times) / len(times)) - SHIFT


def charged(run: Run, cap: float, *, strict: bool) -> float:
    return run.time if (run.strict if strict else run.solved) else cap


def short_of_cpu(run: Run, cap: float) -> bool:
    """Whether the run hit the time limit with clearly less CPU time, as on a
    shared machine: then its "not solved" is not a fair one."""
    if run.cpu is None or run.cpu_limited or run.solved or run.wall < 0.99 * cap:
        return False
    return run.cpu < CPU_SHARE * run.wall


def cpu_share(runs: list[Run]) -> str:
    """The CPU time of the runs that have one, in % of their wall time."""
    times = [(r.cpu, r.wall) for r in runs if r.cpu is not None]
    share = sum(c for c, _ in times) / sum(w for _, w in times) if times else None
    return fmt(share, ".1f", 100)


def fmt(value: float | None, spec: str, scale: float = 1.0) -> str:
    return "-" if value is None else format(value * scale, spec)


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table with the first column left-aligned, the rest right."""
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def arms_of(runs: list[Run]) -> list[str]:
    """The solvers of the runs, in the tables' order."""
    return [arm for arm in NAMES if any(r.arm == arm for r in runs)]


def by_cell(runs: list[Run]) -> dict[tuple[str, str], dict[str, Run]]:
    cells: dict[tuple[str, str], dict[str, Run]] = {}
    for run in runs:
        cells.setdefault((run.instance, run.copy), {})[run.arm] = run
    return cells


def aggregate_table(runs: list[Run], cap: float) -> str:
    """Solved counts and shifted geomeans, over the original models and all copies."""
    groups = {"original models": [r for r in runs if r.copy == "orig"], "all copies": runs}
    solvers = arms_of(runs)
    rows = []
    for name, group in groups.items():
        arms = {arm: [r for r in group if r.arm == arm] for arm in solvers}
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
            ("no incumbent", lambda rs: str(sum(r.first_time is None for r in rs))),
            ("wrong", lambda rs: str(sum(bool(r.wrong) for r in rs))),
            ("CPU time, % of wall time", cpu_share),
        ]
        rows += [[f"{name}: {m}", *(f(arms[arm]) for arm in solvers)] for m, f in measures if group]
    return table(["", *(NAMES[arm] for arm in solvers)], rows)


def mean_gap(runs: list[Run], which: str) -> str:
    """The mean gap in % over the copies that have one, and how many have none."""
    gaps = [g for r in runs if (g := getattr(r, which)) is not None]
    none = len(runs) - len(gaps)
    text = fmt(sum(gaps) / len(gaps) if gaps else None, ".2f", 100)
    return f"{text} ({none} none)" if none and gaps else text


def instance_table(runs: list[Run], cap: float) -> str:
    """One row per instance over its copies, the largest ratio to HiGHS first."""
    solvers = arms_of(runs)
    rows = []
    for name in dict.fromkeys(r.instance for r in runs):
        arms = [[r for r in runs if r.instance == name and r.arm == arm] for arm in solvers]
        times = [shifted_geomean([charged(r, cap, strict=False) for r in rs]) for rs in arms]
        ratios = [(times[0] + SHIFT) / (t + SHIFT) for t in times[1:]]
        solved = [f"{sum(r.solved for r in rs)}/{len(rs)}" for rs in arms]
        gaps = [mean_gap(arms[0], which) for which in ("primal_gap", "dual_gap")]
        row = [name, *solved, *(f"{t:.1f}" for t in times), *(f"{r:.2f}" for r in ratios), *gaps]
        rows.append((ratios[0], row))
    rows.sort(key=lambda r: -r[0])
    names = [NAMES[arm] for arm in solvers]
    header = ["Instance", *(f"{n} solved" for n in names), *(f"{n} s" for n in names)]
    header += ["ratio", *(f"ratio to {n}" for n in names[2:])]
    header += ["mipx primal gap %", "mipx dual gap %"]
    return table(header, [row for _, row in rows])


def outcome(run: Run) -> str:
    status = "yes" if run.solved else run.log.status
    if run.solved and run.log.status == PROVEN:
        status = "proven"
    return f"{status} (exit {run.code})" if run.code else status


def run_columns(run: Run) -> list[str]:
    first = "-"
    if run.first_time is not None:
        first = f"{run.first_time:.1f}: {fmt(run.first_value, '.7g')}"
    return [
        outcome(run),
        f"{run.wall:.1f}",
        fmt(run.cpu, ".1f"),
        fmt(run.log.gap, ".2f", 100),
        fmt(run.log.objective, ".7g"),
        fmt(run.log.bound, ".7g"),
        fmt(run.log.nodes, ".0f"),
        first,
    ]


def cell_table(runs: list[Run]) -> str:
    columns = ["solved", "s", "CPU s", "gap %", "primal", "dual", "nodes"]
    columns.append("first incumbent, s: value")
    solvers = arms_of(runs)
    header = ["Instance", "copy", *columns]
    header += [f"{NAMES[arm]} {c}" for arm in solvers[1:] for c in columns]
    return table(
        header,
        [
            [name, copy, *(c for arm in solvers for c in run_columns(cell[arm]))]
            for (name, copy), cell in by_cell(runs).items()
        ],
    )


def counts_table(runs: list[Run]) -> str:
    """What each solve cost, counted from outside the solver."""

    def columns(run: Run) -> list[str]:
        mark = "~" if run.multiplexed else ""
        counts = (run.instructions, run.cycles)
        return ["-" if c is None else mark + fmt(c, ".4f", 1e-9) for c in counts]

    solvers = arms_of(runs)
    names = ["", *(f"{NAMES[arm]} " for arm in solvers[1:])]
    header = [f"{n}1e9 {c}" for n in names for c in ("instructions", "cycles")]
    return table(
        ["Instance", "copy", *header],
        [
            [name, copy, *(c for arm in solvers for c in columns(cell[arm]))]
            for (name, copy), cell in by_cell(runs).items()
        ],
    )


COUNTS_NOTE = """\
Compare mipx with mipx by instructions, with cycles as the check, and mipx with
another solver by CPU time (tests/perf/README.md). "~" marks counters that shared
the processor's with others: scaled up, not exact.
"""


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


# --- The runs with a cutoff against those without ---

GAP_FROM = 1.1  # the least time ratio, mipx's to HiGHS's, that is a gap
GAP_KINDS = ("proof", "incumbent", "none")


def time_ratio(cells: list[dict[str, Run]], cap: float) -> tuple[list[float], float]:
    """Both solvers' shifted geomeans over the cells, and mipx's to HiGHS's."""
    times = [shifted_geomean([charged(c[arm], cap, strict=False) for c in cells]) for arm in ARMS]
    return times, (times[0] + SHIFT) / (times[1] + SHIFT)


def gap_kind(ratio: float, cutoff_ratio: float) -> tuple[float | None, str]:
    """The share of the gap, by its logarithm, that is left with the cutoff, and
    what that makes the gap: a proof gap from one half on."""
    if ratio <= GAP_FROM:
        return None, "none"
    share = math.log(cutoff_ratio) / math.log(ratio)
    return share, "proof" if share >= 0.5 else "incumbent"


def gap_table(plain: list[Run], cut: list[Run], cap: float) -> str:
    """One row per instance, over the copies that were run both ways."""
    cells = by_cell(plain), by_cell(cut)
    shared = [key for key in cells[0] if key in cells[1]]
    rows = []
    kinds = dict.fromkeys(GAP_KINDS, 0)
    for name in dict.fromkeys(instance for instance, _ in shared):
        ways = [[way[key] for key in shared if key[0] == name] for way in cells]
        measured = [time_ratio(way, cap) for way in ways]
        share, kind = gap_kind(measured[0][1], measured[1][1])
        kinds[kind] += 1
        row = [name]
        for way, (times, ratio) in zip(ways, measured, strict=True):
            row += [f"{sum(c[arm].solved for c in way)}/{len(way)}" for arm in ARMS]
            row += [*(f"{t:.1f}" for t in times), f"{ratio:.2f}"]
        row += [fmt(share, ".0f", 100), kind]
        row += [mean_gap([c["mipx"] for c in way], "dual_gap") for way in ways]
        rows.append((measured[0][1], row))
    rows.sort(key=lambda r: -r[0])
    columns = ["mipx solved", "HiGHS solved", "mipx s", "HiGHS s", "ratio"]
    header = ["Instance", *columns, *(f"cutoff: {c}" for c in columns), "gap left %", "gap"]
    header += ["mipx dual gap %", "cutoff: mipx dual gap %"]
    counts = ", ".join(f"{kind} {count}" for kind, count in kinds.items())
    return f"Instances by gap: {counts}.\n\n" + table(header, [row for _, row in rows])


def both_ways_table(plain: list[Run], cut: list[Run]) -> str:
    """Every cell without and with the cutoff, one row each."""
    ways = {"default": by_cell(plain), "cutoff": by_cell(cut)}
    columns = ["solved", "s", "nodes", "root bound", "gap %", "dual gap %"]
    rows = [
        [
            name,
            copy,
            way,
            *(
                value
                for run in (cells[name, copy][arm] for arm in ARMS)
                for value in (
                    outcome(run),
                    f"{run.time:.1f}",
                    fmt(run.log.nodes, ".0f"),
                    fmt(run.log.root_bound, ".7g"),
                    fmt(run.log.gap, ".2f", 100),
                    fmt(run.dual_gap, ".2f", 100),
                )
            ),
        ]
        for name, copy in dict.fromkeys([*ways["default"], *ways["cutoff"]])
        for way, cells in ways.items()
        if (name, copy) in cells
    ]
    header = ["Instance", "copy", "arm", *columns, *(f"HiGHS {c}" for c in columns)]
    return table(header, rows)


CUTOFF_NOTE = """\
Each cell ran a second time with the same objective cutoff for both solvers,
just above the optimum. "gap left" is log(cutoff ratio) / log(ratio), of mipx's
shifted geomean to HiGHS's: a proof gap from 50 % on, an incumbent gap below,
none where the ratio is at most 1.1. "proven" is a mipx run whose bound came
within the gap rule of the cutoff without a solution, and counts as solved.
"gap" is the solver's own, "dual gap" that of its bound to the optimum.
"""


CPU_CLOCK_NOTE = """\
Solve times are CPU time, but for column "s" of "Every cell", the wall-clock time
beside it. On the wall clock too, for every solver, is what comes from the arrival
of its log's lines: the time of the first incumbent, and where mipx's time went.
"stalled" is a solve given up on the wall clock, far from its limit in CPU time.
"""


def setup_text(manifest: dict[str, Any], runs: list[Run]) -> str:
    loads = [r.load for r in runs]
    arms = manifest["binaries"]
    clock = " of CPU time" if manifest.get("clock") == "cpu" else ""
    solvers, cuopt, threads = "both solvers", "", ""
    if CUOPT in arms:
        solvers = "the three solvers"
        cuopt = f", {NAMES[CUOPT]} (SHA-256 `{arms[CUOPT]}`)"
        threads = " (cuOpt B&B two), each solve held to one CPU of its own"
    return (
        f"mipx (SHA-256 `{arms['mipx']}`) run from a checkout at {manifest['commit']}, "
        f"{manifest['highs_version']} "
        f"(SHA-256 `{arms['highs']}`){cuopt}. {manifest['machine']}. "
        f"Defaults, one thread{threads}, "
        f"{manifest['time_limit']:g} s{clock}, {manifest['jobs']} solves at a time, {solvers} of a "
        f"cell started together, in alternating order. 1-minute load at the starts "
        f"{min(loads):.1f} to {max(loads):.1f}. Started {manifest['started']}"
        + "".join(
            f", resumed {again['started']} with {again['jobs']} solves at a time"
            for again in manifest.get("resumed", [])
        )
        + ".\n"
        + (f"\n{CPU_CLOCK_NOTE}" if clock else "")
    )


def write_report(out: Path) -> str:
    """The report of a run directory as Markdown, also written to OUT/report.md."""
    manifest = json.loads((out / "manifest.json").read_text())
    runs = read_runs(out, manifest)
    cut = read_runs(out, manifest, cutoff=True) if "cutoffs" in manifest else []
    if not runs:
        raise SystemExit(f"{out} has no finished cells")
    cap = manifest["time_limit"]
    named = [
        (f"{r.arm} on {r.instance} {r.copy}{way}", r)
        for way, group in (("", runs), (", with the cutoff", cut))
        for r in group
    ]
    wrong = [f"- {name}: {w}" for name, r in named for w in r.wrong]
    short = [
        f"- {name}: {r.cpu:.1f} s of CPU in {r.wall:.1f} s"
        for name, r in named
        if short_of_cpu(r, cap)
    ]
    note = f"\n{CUOPT_NOTE}" if CUOPT in manifest["binaries"] else ""  # beside every table with it
    sections = [
        ("Setup", setup_text(manifest, [*runs, *cut])),
        ("Aggregate", aggregate_table(runs, cap) + note),
        ("Wrong answers", "\n".join(wrong or ["None."]) + "\n"),
        ("Time limits short of CPU time", "\n".join(short or ["None."]) + "\n"),
        ("Per instance, over its copies", instance_table(runs, cap) + note),
        ("Every cell", cell_table(runs) + note),
        ("Instructions and cycles", f"{COUNTS_NOTE}\n{counts_table(runs)}{note}"),
        ("Where mipx's time went", phase_table(runs)),
    ]
    if cut:
        sections += [
            ("Aggregate with the cutoff", aggregate_table(cut, cap)),
            ("The gap with the cutoff", f"{CUTOFF_NOTE}\n{gap_table(runs, cut, cap)}"),
            ("Every cell without and with the cutoff", both_ways_table(runs, cut)),
        ]
    text = "\n".join(f"### {title}\n\n{body}" for title, body in sections)
    (out / "report.md").write_text(text)
    return text
