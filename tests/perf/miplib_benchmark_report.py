"""Read, check and tabulate the runs of run_miplib_benchmark.py (#902).

Everything here is read from a run's files, so the tables can be written again
(`run_miplib_benchmark.py --report DIR`) without solving again:

  OUT/manifest.json            binaries, machine, limit, the set's known answers
  OUT/<instance>/<arm>.log     the solver's output, each line after its arrival time
  OUT/<instance>/<arm>.sol     the solution file it wrote
  OUT/<instance>/<arm>.json    exit code, wall time, machine load

It writes OUT/report.md, OUT/rows.csv, a row per solve, and OUT/incumbents.csv,
every improvement of every solve, and keeps each solution's check against the
model in <arm>.check.json: reading the largest models takes minutes. Delete those
files to check again. docs/update_results.py makes the results page's tables from
a committed rows.csv, miplib_benchmark_results.csv.

The log readers and the checks are the panel's (highs_panel_report.py), the
MIPfeas scores are mipfeas_score.py's.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mipfeas_score
from highs_panel_report import (
    ARMS,
    CLAIMS,
    GAP_RULE,
    HIGHS_ROW,
    READERS,
    SHIFT,
    TOL,
    Log,
    Model,
    fmt,
    number,
    read_model,
    read_point,
    shifted_geomean,
    stamped,
    table,
    wrong_bounds,
    wrong_claims,
    wrong_point,
)

NAMES = {"mipx": "mipx", "highs": "HiGHS"}
MIPX_INCUMBENT = re.compile(r"Incumbent: (?P<incumbent>\S+) at ")
MIPX_WITHDRAWN = "Incumbents withdrawn:"  # none logged before it holds
PRINTED = 1e-9  # relative: below it, two logged values differ by their rounding only


# --- The incumbents over time ---


@dataclass
class Improvement:
    time: float
    value: float
    timed: bool = True  # logged when it was found; if not, `time` is when it first showed


def standing(lines: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """The log without the incumbents that mipx withdrew later in it."""
    last = max((i for i, (_, t) in enumerate(lines) if t.startswith(MIPX_WITHDRAWN)), default=-1)
    return [row for i, row in enumerate(lines) if i > last or not MIPX_INCUMBENT.match(row[1])]


def withdraw_events(lines: list[tuple[float, str]], log: Log) -> None:
    """Voids the values of the incumbents that other lines gave before the withdrawal.

    They stay as incumbents without a known value: the bounds beside them are
    cut off by them, so they prove nothing about the optimum.
    """
    end = max((t for t, text in lines if text.startswith(MIPX_WITHDRAWN)), default=None)
    for event in log.events:
        if end is not None and event.time <= end and event.incumbent is not None:
            event.incumbent, event.found = None, True


def improvements(
    arm: str, lines: list[tuple[float, str]], log: Log, wall: float
) -> list[Improvement]:
    """Each logged value better than all before it, and the final one if the log lacks it.

    HiGHS prints a row with a source letter for each improvement. A value that
    first shows in a row without one was found at some time before it.
    """
    found: list[Improvement] = []
    best = math.inf

    def better(value: float | None, tolerance: float) -> bool:
        if value is None or math.isinf(best):
            return value is not None
        return value < best - tolerance * max(1.0, abs(best))

    for time, line in lines:
        match = (MIPX_INCUMBENT if arm == "mipx" else HIGHS_ROW).match(line)
        value = number(match["incumbent"]) if match else None
        if match and value is not None and better(value, PRINTED):
            found.append(Improvement(time, value, arm == "mipx" or bool(match["source"])))
            best = value
    if log.objective is not None and better(log.objective, TOL):
        found.append(Improvement(wall, log.objective, timed=False))
    return found


def primal_gap(value: float, optimum: float) -> float:
    """|value - optimum| / max(|value|, |optimum|): 1 on opposite signs, 0 at the optimum."""
    if value <= optimum + TOL * max(1.0, abs(optimum)):
        return 0.0
    if value * optimum < 0:
        return 1.0
    return (value - optimum) / max(abs(value), abs(optimum))


def primal_integral(found: list[Improvement], optimum: float, cap: float) -> float:
    """The primal gap summed over the seconds up to `cap`: 1 without an incumbent."""
    total, gap, since = 0.0, 1.0, 0.0
    for step in found:
        time = min(step.time, cap)
        total += gap * (time - since)
        gap, since = primal_gap(step.value, optimum), time
    return total + gap * (cap - since)


# --- One solve, checked ---


@dataclass
class Result:
    instance: str
    arm: str
    wall: float
    code: int
    load: float
    log: Log
    found: list[Improvement]
    wrong: list[str]
    solved: bool
    integral: float | None  # None on an infeasible instance

    def charged(self, cap: float) -> float:
        return min(self.wall, cap) if self.solved else cap


def claims_infeasible(log: Log) -> bool:
    return log.status.lower() == "infeasible"


def wrong_answers(log: Log, status: str, optimum: float | None) -> list[str]:
    """What the known answer refutes: STATUS is optimal, best or infeasible.

    `best` is a known solution that nobody has proven optimal. It refutes what
    an optimum would, until the solve finds a better one.
    """
    nothing = "unbounded" in log.status.lower() and "infeasible" not in log.status.lower()
    if status == "infeasible":
        values = [e.incumbent for e in log.events if e.incumbent is not None]
        wrong = []
        if values or log.objective is not None:
            value = log.objective if log.objective is not None else values[-1]
            wrong.append(f"incumbent {value:.10g} on an infeasible instance")
        if log.status in CLAIMS or nothing:
            wrong.append(f"claims {log.status} on an infeasible instance")
        return wrong
    if status == "unknown":  # neither solver has a point that holds: see settle
        if claims_infeasible(log) or "unbounded" in log.status.lower():
            return [f"claims {log.status}, and no point is known: check it by hand"]
        return []
    if optimum is None:
        raise ValueError(f"an instance known as {status} without its value")
    values = [e.incumbent for e in log.events if e.incumbent is not None]
    values += [log.objective] if log.objective is not None else []
    if status == "best" and values and min(values) < optimum - TOL * max(1.0, abs(optimum)):
        return []
    return [*wrong_claims(log, optimum), *wrong_bounds(log, optimum)]


def is_solved(log: Log, status: str, optimum: float | None) -> bool:
    """Claims the answer, within the panel's gap rule of the known one."""
    if status == "infeasible":
        return claims_infeasible(log)
    if optimum is None or log.status not in CLAIMS or log.objective is None:
        return False
    miss = abs(log.objective - optimum) / max(1.0, abs(optimum))
    return status == "best" or miss <= GAP_RULE + 1e-9


def loose_miss(log: Log, optimum: float | None) -> float | None:
    """How far an accepted objective is off, in relative terms, if more than GAP_RULE.

    The gap rule is absolute below an optimum of 1, where it accepts more than
    HiGHS's own gap (1e-4 relative, or 1e-6 absolute) does.
    """
    if optimum is None or log.objective is None:
        return None
    miss = log.objective - optimum
    if miss <= max(1e-6, (GAP_RULE + 1e-9) * abs(optimum)):
        return None
    return miss / abs(optimum) if optimum else math.inf


class Checker:
    """Checks an instance's solutions against its model, read when first needed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.model: Model | None = None

    def check(self, folder: Path, arm: str, log: Log) -> list[str]:
        kept = folder / f"{arm}.check.json"
        if kept.is_file():
            before: list[str] = json.loads(kept.read_text())
            return before
        if log.objective is None:
            return []
        self.model = self.model or read_model(self.path)
        wrong = wrong_point(log, self.model, read_point(folder / f"{arm}.sol"))
        kept.write_text(json.dumps(wrong) + "\n")
        return wrong


def read_result(
    folder: Path, arm: str, known: dict[str, Any], cap: float, checker: Checker
) -> Result:
    meta = json.loads((folder / f"{arm}.json").read_text())
    lines = stamped(folder / f"{arm}.log")
    log = READERS[arm](lines, meta["wall"])
    withdraw_events(lines, log)
    status, optimum = known["status"], known["optimum"]
    found = improvements(arm, standing(lines), log, meta["wall"])
    wrong = [*wrong_answers(log, status, optimum), *checker.check(folder, arm, log)]
    in_time = meta["code"] == 0 and meta["wall"] <= cap + 1
    return Result(
        folder.name, arm, meta["wall"], meta["code"], meta["load"], log, found, wrong,
        solved=in_time and not wrong and is_solved(log, status, optimum),
        integral=None if optimum is None else primal_integral(found, optimum, cap),
    )  # fmt: skip


def model_path(models: Path, name: str) -> Path:
    """The instance's model file, compressed unless only a plain one is there."""
    plain, packed = models / f"{name}.mps", models / f"{name}.mps.gz"
    return plain if plain.is_file() and not packed.is_file() else packed


def settle(out: Path, manifest: dict[str, Any]) -> None:
    """Holds the solvers to each other where no optimum is known.

    The best of their final points that hold in the model, and of the best known
    value if there is one, becomes the instance's `best` value: it tests both
    solvers' bounds and claims. Without any it stays unknown."""
    for name, known in manifest["instances"].items():
        folder = out / name
        if known["status"] not in ("unknown", "best") or not pair_done(folder):
            continue
        checker = Checker(model_path(Path(manifest["models"]), name))
        values = [] if known["optimum"] is None else [known["optimum"]]
        for arm in ARMS:
            wall = json.loads((folder / f"{arm}.json").read_text())["wall"]
            log = READERS[arm](stamped(folder / f"{arm}.log"), wall)
            if log.objective is not None and not checker.check(folder, arm, log):
                values.append(log.objective)
        if values:
            known.update(status="best", optimum=min(values))


def pair_done(folder: Path) -> bool:
    return all((folder / f"{arm}.json").is_file() for arm in ARMS)


Pairs = dict[str, dict[str, Result]]  # by instance, then by solver


def read_results(out: Path, manifest: dict[str, Any]) -> Pairs:
    """The finished pairs, in the set's order."""
    pairs: Pairs = {}
    for name, known in manifest["instances"].items():
        folder = out / name
        if pair_done(folder):
            checker = Checker(model_path(Path(manifest["models"]), name))
            pairs[name] = {
                arm: read_result(folder, arm, known, manifest["time_limit"], checker)
                for arm in ARMS
            }
    return pairs


def mipfeas_scores(pairs: Pairs, manifest: dict[str, Any]) -> mipfeas_score.Scores:
    """MIPfeas's score of each finished solve of an instance that is in it."""
    cap, gap = manifest["time_limit"], manifest.get("gap", GAP_RULE)

    def score(result: Result, known: dict[str, Any]) -> mipfeas_score.Score:
        z = known["mipfeas"]
        unproven = known["status"] == "best"
        return mipfeas_score.score(
            [(i.time, i.value) for i in result.found], z, cap,
            floor=-math.inf if unproven else min(z, known["optimum"]),
            ended=result.wall if result.code >= 0 else None, gap=gap,  # else a signal's
        )  # fmt: skip

    instances = manifest["instances"]
    return {
        name: (score(pair["mipx"], instances[name]), score(pair["highs"], instances[name]))
        for name, pair in pairs.items()
        if instances[name].get("mipfeas") is not None
    }


# --- The tables ---


def geomean_row(label: str, pairs: Pairs, seconds: dict[str, list[float]]) -> list[str]:
    if not pairs:
        return [label, "-", "-", "-"]
    means = [shifted_geomean(seconds[arm]) for arm in ARMS]
    ratio = f"{means[0] / means[1]:.2f}" if means[1] > 0 else "-"
    return [label, *(f"{m:.2f}" for m in means), ratio]


def aggregate_table(pairs: Pairs, cap: float) -> str:
    both = {n: p for n, p in pairs.items() if all(r.solved for r in p.values())}
    either = {n: p for n, p in pairs.items() if any(r.solved for r in p.values())}
    feasible = {n: p for n, p in pairs.items() if all(r.integral is not None for r in p.values())}

    def count(label: str, of: dict[str, int]) -> list[str]:
        return [label, *(str(of[arm]) for arm in ARMS), ""]

    def times(group: Pairs) -> dict[str, list[float]]:
        return {arm: [p[arm].charged(cap) for p in group.values()] for arm in ARMS}

    solved = {arm: sum(p[arm].solved for p in pairs.values()) for arm in ARMS}
    rows = [
        count(f"solved, of {len(pairs)}", solved),
        count("solved by it alone", {arm: solved[arm] - len(both) for arm in ARMS}),
        geomean_row(f"time, s, all {len(pairs)}", pairs, times(pairs)),
        geomean_row(f"time, s, the {len(either)} that either solves", either, times(either)),
        geomean_row(f"time, s, the {len(both)} that both solve", both, times(both)),
        geomean_row(
            f"primal integral, s, the {len(feasible)} feasible",
            feasible,
            {arm: [p[arm].integral or 0.0 for p in feasible.values()] for arm in ARMS},
        ),
        count(
            "feasible, no incumbent",
            {arm: sum(not p[arm].found for p in feasible.values()) for arm in ARMS},
        ),
        count("wrong", {arm: sum(bool(p[arm].wrong) for p in pairs.values()) for arm in ARMS}),
        count(
            "exit code not 0", {arm: sum(p[arm].code != 0 for p in pairs.values()) for arm in ARMS}
        ),
    ]
    note = (
        f"\nTimes are wall-clock, as shifted geometric means ({SHIFT:g} s), with {cap:g} s for an "
        f"unsolved instance. The primal integral is the primal gap, |value - optimum| / "
        f"max(|value|, |optimum|), summed over the {cap:g} s, 1 before the first incumbent. "
        f"Its mean has the same shift and leaves out the infeasible instances.\n"
    )
    return table(["", "mipx", "HiGHS", "ratio"], rows) + note


def result_columns(result: Result) -> list[str]:
    status = "solved" if result.solved else result.log.status
    if result.wrong:
        status = f"WRONG ({result.log.status})"
    if result.code:
        status += f" (exit {result.code})"
    return [
        status,
        f"{result.wall:.1f}",
        fmt(result.log.nodes, ".0f"),
        fmt(result.log.gap, ".2f", 100),
        fmt(result.log.objective, ".8g"),
        fmt(result.log.bound, ".8g"),
        fmt(result.integral, ".1f"),
    ]


def instance_table(pairs: Pairs) -> str:
    columns = ["status", "s", "nodes", "gap %", "primal", "dual", "integral"]
    header = ["Instance", *columns, *(f"HiGHS {c}" for c in columns)]
    return table(
        header,
        [[name, *(c for arm in ARMS for c in result_columns(p[arm]))] for name, p in pairs.items()],
    )


def untimed_list(pairs: Pairs) -> str:
    """The solves whose log lacks the time of an improvement, or the final value."""
    rows = []
    for name, pair in pairs.items():
        for arm, result in pair.items():
            late = [i for i in result.found if not i.timed]
            if late:
                shown = ", ".join(f"{i.value:.8g} by {i.time:.1f} s" for i in late)
                rows.append(f"- {NAMES[arm]} on {name}: {shown}")
            final, last = result.log.objective, result.found[-1].value if result.found else None
            if last is not None and (final is None or final > last + TOL * max(1.0, abs(last))):
                rows.append(
                    f"- {NAMES[arm]} on {name}: logged {last:.8g}, reports {fmt(final, '.8g')}"
                )
    return "\n".join(rows or ["None."]) + "\n"


def loose_list(pairs: Pairs, manifest: dict[str, Any]) -> str:
    rows = []
    for name, pair in pairs.items():
        optimum = manifest["instances"][name]["optimum"]
        for arm, result in pair.items():
            miss = loose_miss(result.log, optimum) if result.solved else None
            if miss is not None:
                value = fmt(result.log.objective, ".8g")
                rows.append(
                    f"- {NAMES[arm]} on {name}: {value}, {100 * miss:.2g}% off {optimum:.8g}"
                )
    return "\n".join(rows or ["None."]) + "\n"


def setup_text(manifest: dict[str, Any], pairs: Pairs) -> str:
    loads = [r.load for p in pairs.values() for r in p.values()]
    arms = manifest["binaries"]
    total = len(manifest["instances"])
    unproven = [n for n, k in manifest["instances"].items() if k["status"] == "best"]
    gap = f"gap tolerance {manifest['gap']:g}, " if "gap" in manifest else ""
    text = (
        f"{len(pairs)} of {total} instances. mipx (SHA-256 `{arms['mipx']}`) run from a checkout "
        f"at {manifest['commit']}, {manifest['highs_version']} (SHA-256 `{arms['highs']}`). "
        f"{manifest['machine']}. Defaults, one thread, {manifest['time_limit']:g} s, "
        f"{gap}{manifest['jobs']} solves at a time, an instance's two solves one after the other "
        f"in alternating order, the instances in random order (seed {manifest['seed']}). 1-minute "
        f"load at the starts {min(loads):.1f} to {max(loads):.1f}. Started {manifest['started']}.\n"
    )
    if unproven:
        text += (
            f"\nBest known value, not proven optimal: {', '.join(unproven)}. If a solver's final "
            f"point is better, or no value is known, the best such point counts instead. A "
            f"claimed optimum or a dual bound above it counts as wrong.\n"
        )
    return text


ROW_FIELDS = "instance,solver,status,seconds,nodes,primal,dual,primal_integral,wrong"


def write_rows(out: Path, pairs: Pairs) -> None:
    """A row per solve. `primal` is the last incumbent logged if the log has no final one."""

    def cell(value: float | None, spec: str) -> str:
        return "" if value is None else format(value, spec)

    with (out / "rows.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(ROW_FIELDS.split(","))
        for name, pair in pairs.items():
            for arm, result in pair.items():
                log, final = result.log, result.log.objective
                if final is None and result.found:
                    final = result.found[-1].value
                status = "solved" if result.solved else log.status
                status += f" (exit {result.code})" if result.code else ""
                numbers = (
                    f"{result.wall:.3f}", cell(log.nodes, ".0f"), cell(final, ".8g"),
                    cell(log.bound, ".8g"), cell(result.integral, ".3f"),
                )  # fmt: skip
                writer.writerow([name, NAMES[arm], status, *numbers, "; ".join(result.wrong)])


def write_incumbents(out: Path, pairs: Pairs) -> None:
    with (out / "incumbents.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["instance", "solver", "seconds", "value", "timed"])
        for name, pair in pairs.items():
            for arm, result in pair.items():
                for i in result.found:
                    writer.writerow([name, arm, f"{i.time:.3f}", repr(i.value), int(i.timed)])


def write_report(out: Path) -> str:
    """The report of a run directory as Markdown, also written to OUT/report.md."""
    manifest = json.loads((out / "manifest.json").read_text())
    settle(out, manifest)
    pairs = read_results(out, manifest)
    if not pairs:
        raise SystemExit(f"{out} has no finished pairs")
    wrong = [
        f"- {NAMES[arm]} on {name}: {w}"
        for name, pair in pairs.items()
        for arm, result in pair.items()
        for w in result.wrong
    ]
    sections = [
        ("Setup", setup_text(manifest, pairs)),
        ("Aggregate", aggregate_table(pairs, manifest["time_limit"])),
        ("Wrong answers", "\n".join(wrong or ["None."]) + "\n"),
        ("Counted as solved, more than 0.01% off", loose_list(pairs, manifest)),
        ("Improvements without a time in the log", untimed_list(pairs)),
        ("Every instance", instance_table(pairs)),
    ]
    if scores := mipfeas_scores(pairs, manifest):
        sections.append(("MIPfeas", mipfeas_score.section(scores, manifest["time_limit"])))
    text = "\n".join(f"### {title}\n\n{body}" for title, body in sections)
    (out / "report.md").write_text(text)
    write_rows(out, pairs)
    write_incumbents(out, pairs)
    return text
