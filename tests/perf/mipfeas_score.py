"""MIPfeas's score of a solve, and its table of two solvers (#1101).

MIPfeas (Bussieck and Dirkse, GAMS, 2026) scores how soon a solver has good points:
https://gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/
The rules here are those of the script published with its results of 2026-11-23,
create_primalintegral.py. With z the reference value and T the time limit:

  p(t) = 2                                    before the first incumbent
         1                                    incumbent and z of opposite signs
         (value - z) / max(|value|, |z|, 1)   otherwise, rounded to 6 decimals
  score = the integral of p over [0, T], divided by T: from 0 (best) to 2

A solve scores 2 if a point is better than z, or if it ends more than a second
early with a point that is worse. The mean is geometric, with a shift of 0.001.

What differs here:
  - Times are of the process, so they include reading the model file. MIPfeas
    takes the solver's own clock, in a callback.
  - An improvement whose time the log lacks counts from when it first shows, at
    the latest the solve's end. That can only raise a score. mipx logs them all.
  - Its authors clear a point better than z by hand. Here it is right down to
    1e-6 under the optimum we know, and anywhere if that is not proven.
  - A solve run with a gap tolerance may end early within it. MIPfeas sets 0.
    1e-5 is allowed in any case: seven of its solvers end neos-5188808-nattai
    3.5e-6 above the value MIPLIB has. Its authors clear these by hand, and a
    few other early ends, which score 2 here.
  - A trace whose times or values go backwards scores 2 there. Here the log
    reader has dropped such lines (miplib_benchmark_report.improvements).
  - A solve that crashed or was killed keeps its last point up to the limit, as
    a trace without an end record does there.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from highs_panel_report import TOL, table

NO_POINT = 2.0
SHIFT = 0.001
EARLY = 1.0  # seconds before the limit from which an end is no early one
NEAR = 1e-5  # an early end this close to z is right
Steps = list[tuple[float, float]]  # each incumbent's time and value, better and better


def relative(value: float, z: float) -> float:
    return round((value - z) / max(abs(value), abs(z), 1.0), 6)


def penalty(value: float, z: float) -> float:
    """p of an incumbent. One better than z counts as z."""
    return 1.0 if value * z < 0 else max(0.0, relative(value, z))


@dataclass
class Score:
    waiting: float  # the part from before the first incumbent
    points: float  # the part from the points' distance to z
    first: float | None = None  # seconds to the first incumbent
    last: float | None = None  # p at the limit
    refused: str = ""  # why it scores 2 in spite of its points

    @property
    def total(self) -> float:
        return self.waiting + self.points


def score(
    steps: Steps, z: float, cap: float, *, floor: float, ended: float | None = None, gap: float = 0
) -> Score:
    """The score of a solve with these incumbents.

    `floor` is the least value a right point can have, `ended` the time at which
    the solver stopped by itself, whatever it claims, `gap` its tolerance.
    """
    least = steps[-1][1] if steps else math.inf  # also a point past the limit
    steps = [(time, value) for time, value in steps if time < cap]
    if not steps:
        return Score(NO_POINT, 0.0)
    first, best = steps[0][0], steps[-1][1]
    refused = ""
    if relative(least, z) < 0 and least < floor - TOL * max(1.0, abs(floor)):
        refused = f"{least:.10g} is better than the optimum"
    elif ended is not None and ended < cap - EARLY and relative(best, z) > max(gap, NEAR):
        refused = f"ends at {ended:.1f} s with {best:.10g}, the optimum is {z:.10g}"
    waiting = NO_POINT * first / cap
    if refused:
        return Score(waiting, NO_POINT - waiting, first, penalty(best, z), refused)
    ends = [time for time, _ in steps[1:]] + [cap]
    area = sum(
        penalty(value, z) * (end - time) for (time, value), end in zip(steps, ends, strict=True)
    )
    return Score(waiting, area / cap, first, penalty(best, z))


def geomean(values: list[float], shift: float) -> float:
    return math.exp(statistics.fmean(math.log(v + shift) for v in values)) - shift


Scores = dict[str, tuple[Score, Score]]  # by instance: mipx's and HiGHS's


def loss(pair: tuple[Score, Score]) -> float:
    """What the instance adds to the logarithm of the ratio of the means, times their number."""
    return math.log((pair[0].total + SHIFT) / (pair[1].total + SHIFT))


def summary_table(scores: Scores, cap: float) -> str:
    sides = list(zip(*scores.values(), strict=True))

    def row(label: str, values: list[float], spec: str) -> list[str]:
        ratio = f"{values[0] / values[1]:.2f}" if values[1] > 0 else "-"
        return [label, *(format(v, spec) for v in values), ratio]

    totals = [[s.total for s in side] for side in sides]
    firsts = [[cap if s.first is None else s.first for s in side] for side in sides]
    points = [str(sum(s.first is not None and not s.refused for s in side)) for side in sides]
    return table(
        ["", "mipx", "HiGHS", "ratio"],
        [
            row(f"score, geometric mean (shift {SHIFT:g})", [geomean(t, SHIFT) for t in totals],
                ".4f"),
            row("score, mean", [statistics.fmean(t) for t in totals], ".4f"),
            row("score, median", [statistics.median(t) for t in totals], ".4f"),
            row("first point, s, geometric mean (shift 1)", [geomean(f, 1.0) for f in firsts],
                ".2f"),
            [f"with a point that counts, of {len(scores)}", *points, ""],
        ],
    )  # fmt: skip


def instance_table(scores: Scores) -> str:
    """The instances, the ones that cost mipx the most against HiGHS first."""

    def cells(s: Score) -> list[str]:
        first = "-" if s.first is None else f"{s.first:.1f}"
        last = "-" if s.last is None else f"{100 * s.last:.2f}"
        return [f"{s.total:.4f}", f"{s.waiting:.4f}", first, last]

    columns = ["score", "waiting", "first s", "gap %"]
    order = sorted(scores, key=lambda name: -loss(scores[name]))
    return table(
        ["Instance", "loss", *columns, *(f"HiGHS {c}" for c in columns)],
        [
            [name, f"{loss(scores[name]):+.2f}", *(c for s in scores[name] for c in cells(s))]
            for name in order
        ],
    )


def section(scores: Scores, cap: float) -> str:
    """The report's text on MIPfeas."""
    refused = [
        f"- {solver} on {name}: {s.refused}"
        for name, pair in scores.items()
        for solver, s in zip(("mipx", "HiGHS"), pair, strict=True)
        if s.refused
    ]
    text = summary_table(scores, cap)
    text += (
        f"\nA score is the primal integral over {cap:g} s, divided by them: 2 without a point, 0 "
        f"at the reference value. `waiting` is its part from before the first point, `gap %` the "
        f"gap left at the limit, `loss` the logarithm of the two scores' ratio, each plus "
        f"{SHIFT:g}: its mean over the instances is that of the geometric means, so shifted.\n"
    )
    if refused:
        text += "\nScored 2 in spite of a point:\n\n" + "\n".join(refused) + "\n"
    return text + "\n" + instance_table(scores)
