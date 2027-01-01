"""run_highs_panel.py's report reads both solvers' logs and checks their answers (#869)."""

from __future__ import annotations

import gzip
import json
import math
import os
import resource
import signal
import subprocess
import time
from pathlib import Path

import highs_panel_report as report
import pytest
import run_highs_panel as runner
from highs_panel_report import Event, Log
from solve_counts import CountedProcess

# min 2 X1 + Y1 + 10, with a ranged row of each sense, an integer column and
# bounds of several kinds.
MODEL = """\
NAME          CHECKTEST
ROWS
 N  COST
 L  CAP
 G  MIN1
 E  BAL
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    X1        COST      2              CAP       1
    X1        MIN1      1
    MARKER    'MARKER'                 'INTEND'
    Y1        COST      1              CAP       1
    Y1        BAL       1
    Z1        BAL       1
RHS
    RHS       COST      -10            CAP       8
    RHS       MIN1      1              BAL       3
RANGES
    RNG       CAP       6              MIN1      4
    RNG       BAL       -2
BOUNDS
 UP BND       X1        5
 MI BND       Z1
 UP BND       Z1        2
ENDATA
"""


@pytest.fixture
def model(tmp_path: Path) -> report.Model:
    path = tmp_path / "model.mps"
    path.write_text(MODEL)
    return report.read_model(path)


def test_model_reads_ranges_bounds_and_offset(model: report.Model) -> None:
    assert model.sides("CAP") == (2, 8)
    assert model.sides("MIN1") == (1, 5)
    assert model.sides("BAL") == (1, 3)
    assert model.offset == 10
    assert model.integers == {"X1"}
    assert model.upper == {"X1": 5, "Z1": 2}
    assert model.lower == {"Z1": -math.inf}


def test_integer_column_without_bounds_is_binary(tmp_path: Path) -> None:
    path = tmp_path / "model.mps"
    path.write_text(MODEL.replace(" UP BND       X1        5\n", ""))
    assert report.read_model(path).upper == {"X1": 1, "Z1": 2}
    path.write_text(MODEL.replace(" UP BND       X1        5\n", " LO BND       X1        0\n"))
    assert report.read_model(path).upper == {"Z1": 2}


def test_feasible_point_has_its_objective_and_no_violation(model: report.Model) -> None:
    assert report.check_point(model, {"X1": 2, "Y1": 1, "Z1": 1}) == (15, 0)


@pytest.mark.parametrize(
    ("point", "violation"),
    [
        ({"X1": 1.5, "Y1": 1}, 0.5),  # integrality
        ({"X1": 1, "Y1": 0, "Z1": 2}, 0.5),  # CAP's range: 1 < 2
        ({"X1": 5, "Y1": 4, "Z1": -2}, 0.125),  # CAP: 9 > 8
        ({"X1": 0, "Y1": 2}, 1.0),  # MIN1: 0 < 1
        ({"X1": 2, "Y1": 0}, 1.0),  # BAL's range: 0 < 1
        ({"X1": 2, "Y1": 0, "Z1": 3}, 0.5),  # Z1's upper bound
        ({"X1": 3, "Y1": -1, "Z1": 2}, 1.0),  # Y1's default lower bound
    ],
)
def test_violations_are_found(
    model: report.Model, point: dict[str, float], violation: float
) -> None:
    assert report.check_point(model, point)[1] == pytest.approx(violation)


@pytest.mark.parametrize(("value", "violation"), [(0, 0.0), (1, 1.0)])
def test_indicator_row_counts_only_where_it_is_on(
    tmp_path: Path, value: int, violation: float
) -> None:
    path = tmp_path / "model.mps"
    indicators = f"INDICATORS\n IF MIN1      X1        {value}\nENDATA\n"
    path.write_text(MODEL.replace("ENDATA\n", indicators))
    # X1 = 1 and Y1 = 1 miss nothing but MIN1, raised to 2 here.
    model = report.read_model(path)
    model.rhs["MIN1"] = 2
    point = {"X1": 1, "Y1": 1}
    assert report.check_point(model, point)[1] == pytest.approx(violation / 2)


def test_indicator_on_an_unknown_row_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "model.mps"
    path.write_text(MODEL.replace("ENDATA\n", "INDICATORS\n IF NOPE X1 1\nENDATA\n"))
    with pytest.raises(ValueError, match="INDICATORS"):
        report.read_model(path)


def test_column_the_model_lacks_is_refused(model: report.Model) -> None:
    with pytest.raises(ValueError, match="NOPE"):
        report.check_point(model, {"NOPE": 1})


def test_maximization_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "max.mps"
    path.write_text("NAME M\nOBJSENSE\n    MAX\nROWS\n N  COST\nENDATA\n")
    with pytest.raises(ValueError, match="maximization"):
        report.read_model(path)


MIPX_LOG = """\
     1.000 Presolve: 7 vars removed, 6 rows removed, 1 bounds tightened, 5 rounds, 0.9s
     1.000 Pre-root feasibility jump: work=79 stop=feasible objective=-4.0000000000e+00
     2.000 Root LP (dual -> dual): obj = -2.9e+01, 2960 iters
     3.000 Cutting planes (auto): 2 rounds, 400 cuts, obj -2.9e+01 -> -2.8e+01
     4.000 Root heuristics: int_inf=2455/12 calls=16 wins=2 round=1/0
     4.500 Root restart 1: 40 columns fixed
     5.500 Presolve: 1 vars removed, 0 rows removed, 0 bounds tightened, 1 rounds, 0.1s
     6.000 Root LP (dual -> dual): obj = -2.75e+01, 12 iters
     7.000      Nodes    Active  LPit/n  IntInf       BestBound    BestSolution      Gap   Time
     8.000          2         1   16334     448   -2.700000e+01   -2.000000e+01    35.00%  8389.1s
    10.000 Best solution: -2.5000000000e+01 (gap 4.00%)
    10.000 Status: Time limit
    10.000 Objective: -2.5000000000e+01
    10.000 Nodes: 17
"""


def lines(text: str) -> list[tuple[float, str]]:
    return [(float(row[:10]), row[11:]) for row in text.splitlines()]


def test_mipx_log_is_read() -> None:
    log = report.read_mipx_log(lines(MIPX_LOG), 10.0)
    assert (log.status, log.objective, log.nodes, log.gap) == ("Time limit", -25, 17, 0.04)
    # The final gap, printed to 0.01 %, proves more than the tree's last line.
    assert log.bound == pytest.approx(-25 - 0.04005 * 25)
    assert report.first_incumbent(log, 10.0) == (1.0, -4)


def test_bound_of_a_run_stopped_in_the_root_lp_is_read() -> None:
    log = report.read_mipx_log(
        lines(
            "     1.000 Pre-root feasibility jump: work=79 stop=feasible objective=2.0e+02\n"
            "    10.000 Time limit reached in the root LP. Bound: 1.5000000000e+02\n"
            "    10.000 Best solution: 2.0000000000e+02 (gap 25.00%)\n"
            "    10.000 Status: Time limit\n"
            "    10.000 Objective: 2.0000000000e+02\n"
        ),
        10.0,
    )
    assert (log.bound, log.gap) == (150, 0.25)


def test_mipx_phases_add_up_over_a_root_restart() -> None:
    spent, last = report.phase_times(lines(MIPX_LOG), 10.0)
    assert spent == {
        "presolve": 2.0,
        "root LP": 1.5,
        "root cuts": 1.0,
        "root heuristics": 1.0,
        "other root": 1.5,
        "tree": 3.0,
    }
    assert last == "tree"


@pytest.mark.parametrize(
    ("text", "wall", "last"),
    [
        ("", 20.0, "presolve"),
        # ex10: the limit fell in presolve, the lines after it took no time.
        (
            "    20.252 Presolve: 5690 vars removed\n"
            "    20.259 Pre-root feasibility jump: work=0 stop=guard objective=inf\n",
            20.267,
            "presolve",
        ),
        # hypothyroid-k1: the limit fell in RENS, and the tree's header follows.
        (
            "     0.205 Presolve: 7 vars removed\n"
            "     4.198 Root LP (dual -> dual): obj = -2.9e+03, 2960 iters\n"
            "     8.927 Cutting planes (auto): 2 rounds, 400 cuts, obj -2.9e+03 -> -2.8e+03\n"
            "    20.031 Sub-MIP RENS: ran=1 incumbent=-2.8e+03\n"
            "    20.032      Nodes    Active  LPit/n  IntInf\n",
            20.033,
            "root heuristics",
        ),
        # Many short cut rounds are one long phase.
        (
            "    10.000 Root LP (dual -> dual): obj = 1.0e+00, 2960 iters\n"
            + "".join(f"{10 + i / 20:10.3f}   cut-round {i}: selected=1\n" for i in range(1, 100)),
            14.96,
            "root cuts",
        ),
        ("     1.000 Presolve: 7 vars removed\n", 20.0, "root LP"),
        (
            "     1.000 Presolve: 7 vars removed\n"
            "     1.000 Pre-root feasibility jump: work=79 stop=feasible objective=-4.0e+00\n",
            20.0,
            "root LP",
        ),
        (
            "     1.000 Presolve: 7 vars removed\n"
            "     5.000 Root LP (dual -> dual): obj = 1.0e+00, 2960 iters\n",
            20.0,
            "root cuts",
        ),
        ("     5.000 Root restart 1: 40 columns fixed\n", 20.0, "presolve"),
    ],
)
def test_run_stopped_in_the_last_phase_that_took_time(text: str, wall: float, last: str) -> None:
    assert report.phase_times(lines(text), wall)[1] == last


HIGHS_LOG = (
    "     0.010  Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol\n"
    "     0.020          0       0         0   0.00%   1018500         inf"
    "                  inf        0      0      0         0     0.0s\n"
    "     0.030  H       0       0         0   0.00%   1173598.847194  1240500"
    "            5.39%      157     22     66        40     0.0s\n"
    "     0.040 Solving report\n"
    "     0.040   Status            Time limit reached\n"
    "     0.040   Primal bound      1201500\n"
    "     0.040   Dual bound        1190000\n"
    "     0.040   Gap               0.96% (tolerance: 0.01%)\n"
    "     0.040   Nodes             8\n"
)


def test_highs_log_is_read() -> None:
    log = report.read_highs_log(lines(HIGHS_LOG), 0.04)
    assert (log.status, log.objective, log.bound) == ("Time limit reached", 1201500, 1190000)
    assert (log.nodes, log.gap) == (8, pytest.approx(0.0096))
    assert log.events == [Event(0.02, 1018500), Event(0.03, 1173598.847194, 1240500)]
    assert report.first_incumbent(log, 0.04) == (0.03, 1240500)


def test_killed_highs_run_has_no_status() -> None:
    assert report.read_highs_log(lines(HIGHS_LOG)[:3], 0.04).status == "no status"


@pytest.mark.parametrize(
    ("events", "wrong"),
    [
        ([Event(1, bound=101)], True),
        ([Event(1, incumbent=105), Event(2, bound=101)], True),
        ([Event(1, incumbent=100), Event(2, bound=101)], False),  # nothing better is left
        ([Event(1, found=True), Event(2, bound=101)], False),  # it may be the optimum
        ([Event(1, bound=100)], False),
        ([Event(1, incumbent=95), Event(2, incumbent=95, bound=101)], True),  # 95 is impossible
    ],
)
def test_logged_bounds_and_incumbents_are_checked(events: list[Event], wrong: bool) -> None:
    # What a killed run logged is judged without a final objective.
    bound = max((e.bound for e in events if e.bound is not None), default=None)
    assert bool(report.wrong_bounds(Log(bound=bound, events=events), 100.0)) is wrong


def test_worse_point_after_the_loaded_jumps_is_no_incumbent() -> None:
    jump = "     1.000 Pre-root feasibility jump{}: work=79 stop=feasible objective={}\n"
    logged = jump.format(" (loaded model)", "1.0e+02") + jump.format("", "1.2e+02")
    log = report.read_mipx_log(
        lines(logged + "     2.000 Root LP (dual -> dual): obj = 1.1e+02, 9 iters\n"), 10.0
    )
    assert [e.incumbent for e in log.events] == [100.0, 100.0, None]
    assert report.wrong_bounds(log, 100.0) == []


@pytest.mark.parametrize(("status", "wrong"), [("Gap limit", False), ("Time limit", True)])
def test_bound_at_an_incumbent_within_the_gap_is_right_once_claimed(
    status: str, wrong: bool
) -> None:
    last = Event(1, bound=100.005, incumbent=100.005)
    log = Log(status=status, objective=100.005, bound=100.005, events=[last])
    assert bool(report.wrong_bounds(log, 100.0)) is wrong


@pytest.mark.parametrize(
    ("log", "wrong"),
    [
        (Log(status="Optimal", objective=100.0), False),
        (Log(status="Optimal", objective=100.5), True),
        (Log(status="Optimal"), True),
        (Log(status="Time limit", objective=105.0), False),
        (Log(status="Time limit", objective=99.0), True),
        (Log(status="Infeasible"), True),
        # The final bound, which no event holds.
        (Log(status="Time limit", objective=105.0, bound=102.9), True),
        (Log(status="Time limit", objective=105.0, bound=99.0), False),
        (Log(status="Time limit", bound=101.0), True),
        (Log(status="Time limit", objective=100.0, bound=101.0), False),
        (Log(status="Optimal", objective=100.005, bound=100.005), False),
    ],
)
def test_final_answers_are_checked_against_the_optimum(log: Log, wrong: bool) -> None:
    assert bool(report.wrong_claims(log, 100.0) + report.wrong_bounds(log, 100.0)) is wrong


def test_solution_files_of_both_solvers_are_read(tmp_path: Path) -> None:
    highs = tmp_path / "highs.sol"
    highs.write_text("Model status\n\n# Columns 2\nX1 2\nY1 1.5\n# Rows 1\nCAP 3.5\n")
    assert report.read_point(highs) == {"X1": 2, "Y1": 1.5}
    mipx = tmp_path / "mipx.sol"
    mipx.write_text("Status: Gap limit\nObjective: 15\nColumns: 2\nX1 2\nY1 1.5\n")
    assert report.read_point(mipx) == {"X1": 2, "Y1": 1.5}
    assert report.read_point(tmp_path / "missing.sol") is None


@pytest.mark.parametrize(
    ("point", "wrong"),
    [
        ({"X1": 2, "Y1": 1, "Z1": 1}, False),
        ({"X1": 2, "Y1": 1, "Z1": math.nan}, True),
        ({"X1": math.inf, "Y1": 1, "Z1": 1}, True),
        ({"X1": 2, "Y1": 2, "Z1": 1}, True),  # feasible, with another objective
        (None, True),
    ],
)
def test_final_solution_is_checked_against_the_model(
    model: report.Model, point: dict[str, float] | None, wrong: bool
) -> None:
    assert bool(report.wrong_point(Log(objective=15.0), model, point)) is wrong


def test_start_order_alternates_over_instances_and_copies() -> None:
    for names in (["a", "b"], ["a", "b", "c"]):
        first = {cell: order[0] for cell, order in runner.plan_cells(names, ["orig", "p1", "p2"])}
        assert first["a-orig"] != first["b-orig"]
        for name in names:
            assert first[f"{name}-orig"] != first[f"{name}-p1"] != first[f"{name}-p2"]


@pytest.mark.parametrize(("sent", "written"), [("INT", False), ("TERM", False), ("KILL", True)])
def test_only_an_interrupted_solve_leaves_no_result(
    tmp_path: Path, sent: str, written: bool
) -> None:
    log = tmp_path / "mipx.log"
    runner.Solve(["sh", "-c", f"echo started; kill -{sent} $$"], log, 10.0).finish()
    assert log.read_text().endswith(" started\n")
    assert log.with_suffix(".json").exists() is written


def test_cpu_time_of_a_solve_is_kept(tmp_path: Path) -> None:
    def meta(script: str, cap: float = 10.0) -> dict[str, float]:
        log = tmp_path / "mipx.log"
        runner.Solve(["sh", "-c", script], log, cap).finish()
        return json.loads(log.with_suffix(".json").read_text())

    assert meta("sleep 0.3")["cpu"] < 0.2
    burnt = meta("i=0; while [ $i -lt 300000 ]; do i=$((i+1)); done")
    assert 0.02 < burnt["cpu"] <= burnt["wall"] + 0.05
    killed = meta("exec sleep 60", 0.2 - runner.GRACE)
    assert (killed["code"], killed["wall"] < 30) == (-9, True)


def test_panel_has_twenty_instances_and_two_for_the_smoke() -> None:
    panel = runner.read_panel(runner.PANEL, "panel")
    smoke = runner.read_panel(runner.PANEL, "smoke")
    assert (len(panel), len(smoke)) == (20, 2)
    assert all(len(i.sha256) == 64 for i in panel + smoke)


HIGHS_CUTOFF_LOG = (
    "     0.335          0       0         0   0.00%   597             26374.26374"
    "       98.76%        0      0      0         0     0.3s\n"
    "     0.727          0       0         0   0.00%   25877.609268    26374.26374"
    "       46.15%        0      0      2      4562     0.7s\n"
    "    10.020          5       3         2  25.00%   26021.783345    26374"
    "              1.34%      125     26   1596     84880    10.0s\n"
)


def highs_report(primal: str) -> str:
    return (
        "    10.020 Solving report\n"
        "    10.020   Status            Time limit reached\n"
        f"    10.020   Primal bound      {primal}\n"
        "    10.020   Dual bound        26022\n"
        "    10.020   Gap               1.33% (tolerance: 0.01%)\n"
        "    10.020   Nodes             5\n"
    )


def test_cutoff_in_a_highs_log_is_no_incumbent() -> None:
    cutoff = 26374.26374
    log = report.read_highs_log(lines(HIGHS_CUTOFF_LOG + highs_report("26374")), 10.0, cutoff)
    assert [e.incumbent for e in log.events] == [None, None, 26374]
    assert log.objective == 26374
    assert log.gap == pytest.approx(0.0133)
    assert log.root_bound == 25877.609268
    bare = report.read_highs_log(lines(highs_report("26374.26374")), 10.0, cutoff)
    assert (bare.objective, bare.gap, bare.bound) == (None, None, 26022)


MIPX_CUTOFF_LOG = """\
     3.000 Root LP (dual -> dual): obj = 2.58e+04, 2960 iters
     7.000      Nodes    Active  LPit/n  IntInf       BestBound    BestSolution      Gap   Time
     8.000          2         1   16334     448    2.600000e+04    2.637426e+04     1.42%  8389.1s
"""


def mipx_end(status: str, gap_line: str = "") -> str:
    ended = f"    10.000 Status: {status}\n    10.000 Objective: none\n    10.000 Nodes: 68\n"
    return gap_line + ended


def test_gap_limited_mipx_run_proves_the_cutoff() -> None:
    cutoff = 26374.26374
    limited = mipx_end("Infeasible", "     9.900 Gap-limited: 2.6374263740e+04 (gap 0.01%)\n")
    log = report.read_mipx_log(lines(MIPX_CUTOFF_LOG + limited), 10.0, cutoff)
    assert (log.status, log.objective, log.gap) == (report.PROVEN, None, None)
    assert [e.incumbent for e in log.events] == [None, None]
    assert log.bound == pytest.approx(cutoff - 1.5e-4 * cutoff)
    assert log.root_bound == 25800
    assert report.wrong_claims(log, 26374.0) + report.wrong_bounds(log, 26374.0, cutoff) == []
    # The tree's last line may be past the optimum, up to the cutoff.
    late = MIPX_CUTOFF_LOG.replace("2.600000e+04", "2.637420e+04")
    log = report.read_mipx_log(lines(late + limited), 10.0, cutoff)
    assert log.bound == 26374.2
    assert report.wrong_bounds(log, 26374.0, cutoff) == []
    # Nor does a point worse than the cutoff, which mipx cannot use, change that.
    jump = "     1.000 Pre-root feasibility jump: work=79 stop=feasible objective=3.0e+04\n"
    log = report.read_mipx_log(lines(jump + late + limited), 10.0, cutoff)
    assert log.events[0].incumbent == 30000
    assert report.wrong_bounds(log, 26374.0, cutoff) == []
    # Not so in a run that the time limit stopped.
    log = report.read_mipx_log(lines(late + mipx_end("Time limit")), 10.0, cutoff)
    assert report.wrong_bounds(log, 26374.0, cutoff)
    # Without the cutoff, the same log is a wrong answer.
    assert report.read_mipx_log(lines(limited), 10.0).status == "Infeasible"


def test_bare_infeasible_under_a_cutoff_is_wrong() -> None:
    log = report.read_mipx_log(lines(MIPX_CUTOFF_LOG + mipx_end("Infeasible")), 10.0, 26374.26374)
    assert log.status == "Infeasible"
    assert report.wrong_claims(log, 26374.0)


def test_highs_that_drops_the_cutoff_is_reported() -> None:
    dropped = lines("     0.010 Resetting the objective_bound value of 5 to the default of inf\n")
    assert report.ignored_cutoff(dropped, 5.0)
    assert report.ignored_cutoff(dropped, None) == []
    assert report.ignored_cutoff(lines(HIGHS_CUTOFF_LOG), 5.0) == []


@pytest.mark.parametrize(
    ("log", "bound"),
    [
        (Log(nodes=9, events=[Event(1, 3), Event(2, 5), Event(3, 7, tree=True)]), 5),
        (Log(nodes=1, bound=8, events=[Event(1, 3), Event(3, 7, tree=True)]), 8),
        (Log(nodes=0, bound=4, events=[Event(1, 3)]), 4),
        (Log(nodes=9, bound=8, events=[Event(1, 3)]), 3),  # no line from the tree
        (Log(nodes=9, bound=8, events=[Event(3, 7, tree=True)]), None),
    ],
)
def test_root_bound_is_the_last_before_the_tree(log: Log, bound: float | None) -> None:
    assert log.root_bound == bound


@pytest.mark.parametrize(
    ("ratio", "cutoff_ratio", "share", "kind"),
    [
        (4.0, 4.0, 1.0, "proof"),
        (4.0, 2.0, 0.5, "proof"),
        (4.0, 1.9, 0.463, "incumbent"),
        (4.0, 0.5, -0.5, "incumbent"),
        (4.0, 8.0, 1.5, "proof"),
        (1.1, 4.0, None, "none"),
    ],
)
def test_gap_is_one_of_the_proof_if_half_of_it_is_left(
    ratio: float, cutoff_ratio: float, share: float | None, kind: str
) -> None:
    left, got = report.gap_kind(ratio, cutoff_ratio)
    assert got == kind
    assert left == (None if share is None else pytest.approx(share, abs=1e-3))


def test_cutoff_is_past_both_signs_of_optimum() -> None:
    for optimum, cutoff in ((1000.0, 1000.01), (-1000.0, -999.99), (0.0, 1e-5)):
        assert runner.Instance("a", optimum, "").cutoff == pytest.approx(cutoff, rel=1e-9)


def test_each_cell_is_paired_with_its_cutoff_cell() -> None:
    names, copies = ["a", "b", "c", "d"], ["orig", "p1", "p2"]
    cells = runner.plan_cells(names, copies)
    paired = runner.with_cutoff_cells(cells, len(names))
    assert len(paired) == 2 * len(cells)
    first = {}
    seen = set()
    for (cell, order), one, two in zip(cells, paired[::2], paired[1::2], strict=True):
        assert {one, two} == {(cell, order), (f"cutoff/{cell}", order)}
        first[cell] = one[0].startswith("cutoff/")
        seen.add((first[cell], order[0]))
    assert len(seen) == 4  # either arm starts with either solver
    for name in names:
        assert first[f"{name}-orig"] != first[f"{name}-p1"] != first[f"{name}-p2"]


def test_commands_carry_the_cutoff(tmp_path: Path) -> None:
    for arm in report.ARMS:
        solution = tmp_path / f"{arm}.sol"
        plain = runner.command(arm, Path("bin"), Path("m.mps"), 5.0, solution)
        assert str(solution) in plain
        assert not {"--objective-cutoff", "--options_file"} & set(plain)
    assert not (tmp_path / "highs.opt").exists()
    mipx = runner.command("mipx", Path("bin"), Path("m.mps"), 5.0, tmp_path / "a.sol", -2.99997)
    assert mipx[-2:] == ["--objective-cutoff", "-2.99997"]
    highs = runner.command("highs", Path("bin"), Path("m.mps"), 5.0, tmp_path / "a.sol", -2.99997)
    assert highs[-2:] == ["--options_file", str(tmp_path / "highs.opt")]
    assert (tmp_path / "highs.opt").read_text() == "objective_bound = -2.99997\n"


SOLVER = """\
#!/bin/sh
echo "$@" >> "$0.calls"
"""


def test_resume_solves_only_the_unfinished_cells(tmp_path: Path) -> None:
    binaries = []
    for arm in report.ARMS:
        binary = tmp_path / arm
        binary.write_text(SOLVER)
        binary.chmod(0o755)
        binaries += [f"--{arm}", str(binary)]
    models = tmp_path / "models"
    models.mkdir()
    out = tmp_path / "out"
    args = runner.parse_args(
        [*binaries, "--models", str(models), "--out", str(out), "--copies", "0", "--cutoff",
         "--smoke", "--jobs", "2"]
    )  # fmt: skip

    def solve(**changes: object) -> list[str]:
        for arm in report.ARMS:
            (tmp_path / f"{arm}.calls").unlink(missing_ok=True)
        runner.run(type(args)(**{**vars(args), **changes}))
        calls = tmp_path / "mipx.calls"
        return calls.read_text().splitlines() if calls.exists() else []

    with pytest.raises(SystemExit, match="no run to resume"):
        solve(resume=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "prepare_models", lambda *_: None)
        assert len(solve()) == 4
    cells = sorted(p.parent for p in out.rglob("mipx.json"))
    assert len(cells) == 4
    assert solve(resume=True) == []
    assert "resumed" not in json.loads((out / "manifest.json").read_text())

    unfinished = next(c for c in cells if c.parent.name == "cutoff")
    (unfinished / "highs.json").unlink()
    (unfinished / "stale").touch()
    (again,) = solve(resume=True, jobs=4)
    assert f"{unfinished.name}.mps.gz" in again
    assert "--objective-cutoff" in again
    assert report.finished(unfinished)
    assert not (unfinished / "stale").exists()
    (resumed,) = json.loads((out / "manifest.json").read_text())["resumed"]
    assert resumed["jobs"] == 4

    with pytest.raises(SystemExit, match="another time_limit"):
        solve(resume=True, time_limit=7.0)
    with pytest.raises(SystemExit, match="another cutoffs"):
        solve(resume=True, cutoff=False)


CUOPT_LOG = """\
     3.352 Presolved problem: 139 constraints, 2453 variables (2453 integer), 9017 nonzeros
     3.353  |  Explored  | Unexplored |     Objective     |     Bound     | IntInf | Depth | Iter/Node |    Gap    |  Time  |
     3.400              0            0        +inf          +2.547250e+04        16       0   8.2e+02        -          0.44
     3.500 New solution from primal heuristics. Objective +4.500000e+04. Gap -. Time 3.48
     3.600 H                              +4.411100e+04     +2.587761e+04                                  41.3%        3.24
    11.833 D            2            2    +3.104200e+04     +2.587761e+04         0     112   6.9e+02      16.6%       11.81
    20.021              4            6    +2.701100e+04     +2.587861e+04       207       5   3.9e+02       4.2%       20.00
    20.021 Time limit reached. Stopping the solver...
    20.021 Explored 4 nodes (1571 simplex iterations) in 20.00s.
    20.021 status: time_limit
    20.021 objective: 27011
    20.021 bound: 25878.6092679
    20.021 gap: 0.0419603
    20.021 absolute_gap: 1133.39
    20.021 nodes: 4
    20.021 feasible: yes
"""  # noqa: E501

CUOPT_NO_POINT = """\
    20.705 status: time_limit
    20.705 objective: none
    20.705 bound: none
    20.705 gap: inf
    20.705 absolute_gap: inf
    20.705 nodes: 0
"""


def test_cuopt_log_is_read() -> None:
    log = report.read_cuopt_log(lines(CUOPT_LOG), 20.03)
    assert (log.status, log.objective, log.bound) == ("time limit", 27011, 25878.6092679)
    assert (log.nodes, log.gap) == (4, 0.0419603)
    assert log.events == [
        Event(3.4, 25472.5),
        Event(3.5, None, 45000),
        Event(3.6, 25877.61, 44111),
        Event(11.833, 25877.61, 31042, tree=True),
        Event(20.021, 25878.61, 27011, tree=True),
    ]
    assert report.first_incumbent(log, 20.03) == (3.5, 45000)
    assert report.wrong_cuopt_point(lines(CUOPT_LOG), log) == []


def test_cuopt_log_without_an_incumbent_is_read() -> None:
    log = report.read_cuopt_log(lines(CUOPT_NO_POINT), 20.71)
    assert (log.status, log.objective, log.bound, log.gap) == ("time limit", None, None, None)
    assert report.first_incumbent(log, 20.71) == (None, None)
    assert report.wrong_cuopt_point(lines(CUOPT_NO_POINT), log) == []
    assert report.read_cuopt_log([], 1.0).status == Log().status


def test_optimal_cuopt_log_claims_optimality() -> None:
    log = report.read_cuopt_log(lines(CUOPT_LOG.replace("time_limit", "optimal")), 20.03)
    assert log.status in report.CLAIMS


@pytest.mark.parametrize("checked", ["    20.021 feasible: no\n", ""])
def test_cuopt_point_its_driver_does_not_pass_is_wrong(checked: str) -> None:
    logged = lines(CUOPT_LOG.replace("    20.021 feasible: yes\n", checked))
    assert report.wrong_cuopt_point(logged, report.read_cuopt_log(logged, 20.03))


def test_each_of_three_solvers_starts_a_third_of_the_cells() -> None:
    arms = (*report.ARMS, report.CUOPT)
    cells = runner.plan_cells([f"m{i}" for i in range(20)], ["orig", "p1", "p2"], arms)
    assert all(sorted(order) == sorted(arms) for _, order in cells)
    first = [order[0] for _, order in cells]
    assert [first.count(arm) for arm in arms] == [20, 20, 20]


def test_cuopt_command_has_two_threads_and_the_limit() -> None:
    args = runner.command(report.CUOPT, Path("bin"), Path("m.mps"), 120.0, Path("a.sol"))
    assert args == ["bin", "m.mps", "--threads", "2", "--time-limit", "120"]


def test_solves_at_a_time_never_share_a_slot() -> None:
    slots = runner.Slots([0, 2, 4, 6])
    first, second = slots.take(2), slots.take(2)
    assert sorted([*first, *second]) == [0, 2, 4, 6]
    slots.give(second[0])
    slots.give(first[1])
    assert sorted(slots.take(2)) == sorted([second[0], first[1]])


@pytest.mark.parametrize(
    ("cpu", "wall", "solved", "short"),
    [
        (60.0, 120.1, False, True),
        (118.0, 120.1, False, False),
        (60.0, 120.1, True, False),
        (10.0, 20.0, False, False),  # it stopped by itself, before the limit
        (None, 120.1, False, False),  # a run from before CPU times were kept
    ],
)
def test_time_limit_with_little_cpu_time_is_short_of_cpu(
    cpu: float | None, wall: float, solved: bool, short: bool
) -> None:
    run = report.Run(
        "a", "orig", "mipx", 1.0, wall, 0, 1.0, Log(), None, None, [], solved, solved, cpu
    )
    assert report.short_of_cpu(run, 120.0) is short
    assert run.time == wall
    run.cpu_limited = True
    assert not report.short_of_cpu(run, 120.0)
    assert run.time == (wall if cpu is None else cpu)


def test_cpu_share_leaves_out_runs_without_a_cpu_time() -> None:
    def run(cpu: float | None) -> report.Run:
        return report.Run(
            "a", "orig", "mipx", 1.0, 120.0, 0, 1.0, Log(), None, None, [], False, False, cpu
        )

    assert report.cpu_share([run(None), run(120.0), run(60.0)]) == "75.0"
    assert report.cpu_share([run(None)]) == "-"


def test_one_cpu_of_each_core_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for cpu in range(8):  # four cores: 0 and 4, 1 and 5, ...
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{cpu % 4},{cpu % 4 + 4}\n")
    for allowed, used in (
        (range(8), [0, 1, 2, 3]),
        ([1, 5, 6], [1, 6]),  # of core 2 only the second thread
    ):
        cpus = set(allowed)
        monkeypatch.setattr(os, "sched_getaffinity", lambda _, c=cpus: c, raising=False)
        assert runner.one_cpu_per_core(tmp_path) == used


def test_solver_that_cannot_be_executed_is_refused(tmp_path: Path) -> None:
    binary = tmp_path / "solver"
    binary.write_text(SOLVER)
    args = ["--mipx", str(binary), "--highs", str(binary), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="not executable"):
        runner.run(runner.parse_args(args))
    assert not (tmp_path / "out").exists()


def test_signal_to_a_solver_that_has_ended_keeps_its_result(tmp_path: Path) -> None:
    log = tmp_path / "mipx.log"
    solve = runner.Solve(["true"], log, 10.0)
    time.sleep(0.3)  # ended, not reaped yet
    solve.send(signal.SIGTERM)
    solve.finish()
    assert json.loads(log.with_suffix(".json").read_text())["code"] == 0
    solve.send(signal.SIGTERM)  # nothing is left to send it to


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--cutoff"], "does not go with --cutoff"),
        (["--jobs", "2"], "from 3 to the 4 cores"),
        (["--jobs", "5"], "from 3 to the 4 cores"),
    ],
)
def test_arguments_cuopt_cannot_run_with_are_refused(
    extra: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr(runner, "one_cpu_per_core", lambda: [0, 1, 2, 3])
    args = ["--highs", "h", "--cuopt", "c", "--out", "o", "--jobs", "4"]
    assert runner.parse_args(args).jobs == 4
    with pytest.raises(SystemExit):
        runner.parse_args([*args, *extra])
    assert message in capsys.readouterr().err


# Each solver prints a log it could have written, and the CPUs it may run on.
THREE_SOLVERS = {
    "mipx": "Status: Time limit\nObjective: none",
    "highs": "Solving report\n  Status            Time limit reached",
    "cuopt": "status: optimal\nobjective: 15\nbound: 15\ngap: 0\nnodes: 3\nfeasible: yes",
}


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="CPU affinity is Linux's")
def test_three_solvers_run_on_a_cpu_each_and_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpus = runner.one_cpu_per_core()
    if len(cpus) < 3:
        pytest.skip("needs three cores")
    binaries = []
    for arm, text in THREE_SOLVERS.items():
        binary = tmp_path / arm
        binary.write_text(
            f"#!/bin/sh\ngrep Cpus_allowed_list /proc/self/status\nsleep 0.2\necho '{text}'\n"
        )
        binary.chmod(0o755)
        binaries += [f"--{arm}", str(binary)]
    panel = [runner.Instance("a", 15.0, ""), runner.Instance("b", 15.0, "")]
    monkeypatch.setattr(runner, "select_panel", lambda _: panel)

    def prepare(*_: object) -> None:
        for name in ("a", "b"):
            path = tmp_path / "out" / "models" / f"{name}-orig.mps.gz"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(gzip.compress(MODEL.encode()))

    monkeypatch.setattr(runner, "prepare_models", prepare)
    started = time.monotonic()
    out = runner.run(
        runner.parse_args(
            [*binaries, "--out", str(tmp_path / "out"), "--copies", "0", "--jobs", "3"]
        )
    )
    assert time.monotonic() - started < 60
    for name in ("a", "b"):
        logs = [(out / f"{name}-orig" / f"{arm}.log").read_text() for arm in THREE_SOLVERS]
        held = {int(log.split("Cpus_allowed_list:")[1].split()[0]) for log in logs}
        assert len(held) == 3
        assert held <= set(cpus)
    text = report.write_report(out)
    assert "| original models: solved | 0 / 2 | 0 / 2 | 2 / 2 |" in text
    assert "ratio to cuOpt B&B" in text
    assert text.count(report.CUOPT_NOTE) == 4
    assert "None." in text.split("### Wrong answers")[1].split("###")[0]


def ended(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


SPIN = "while :; do :; done"


def test_solve_records_its_cpu_time_and_counts(tmp_path: Path) -> None:
    log = tmp_path / "mipx.log"
    script = "i=0; while [ $i -lt 100000 ]; do i=$((i+1)); done; sleep 0.5"
    runner.Solve(["sh", "-c", script], log, 60.0).finish()
    meta = json.loads(log.with_suffix(".json").read_text())
    assert meta["code"] == 0
    assert 0 < meta["cpu"] < meta["wall"]
    # None where the machine gives no counters, as in most virtual ones.
    assert meta["instructions"] is None or meta["instructions"] > 100_000
    assert meta["cycles"] is None or meta["cycles"] > 100_000


def test_crashed_solve_keeps_its_signal(tmp_path: Path) -> None:
    usage = CountedProcess(["sh", "-c", "kill -SEGV $$"], subprocess.DEVNULL, tmp_path).wait()
    assert usage.code == -signal.SIGSEGV


@pytest.mark.parametrize("clock", ["wall", "cpu"])
def test_solve_past_its_limit_is_ended_and_leaves_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: str
) -> None:
    if clock == "wall":  # else it would be given up as stalled on a loaded machine
        monkeypatch.setattr(runner, "GRACE", 0.0)
    log = tmp_path / "highs.log"
    limit = runner.cpu_limit("highs", 1.0, clock)
    solve = runner.Solve(["sh", "-c", SPIN], log, 1.0, cpu_limit=limit)
    solve.finish()
    meta = json.loads(log.with_suffix(".json").read_text())
    assert meta["code"] == (-signal.SIGKILL if clock == "wall" else -signal.SIGXCPU)
    # The kernel's sum at the signal and the one read at the end differ by a tick.
    assert clock == "wall" or 0.9 < meta["cpu"] < 10.0
    assert ended(solve.process.process.pid)


def test_solve_that_stalls_under_a_cpu_limit_is_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: report.Model
) -> None:
    monkeypatch.setattr(runner, "GRACE", 0.0)
    log = tmp_path / "highs.log"
    runner.Solve(["sleep", "60"], log, 0.05, cpu_limit=1.0).finish()
    meta = json.loads(log.with_suffix(".json").read_text())
    assert (meta["code"], meta["stalled"], meta["wall"] < 30) == (-signal.SIGKILL, True, True)
    run = report.read_run(tmp_path, "a", "orig", "highs", 15.0, 1.0, model, clock="cpu")
    assert (run.log.status, run.solved) == ("stalled", False)


@pytest.mark.parametrize(("clock", "solved"), [("cpu", True), ("wall", False)])
def test_solve_is_in_time_by_the_clock_of_the_limit(
    tmp_path: Path, model: report.Model, clock: str, solved: bool
) -> None:
    meta = {"code": 0, "wall": 300.0, "cpu": 100.0, "load": 1.0}
    (tmp_path / "mipx.json").write_text(json.dumps(meta))
    (tmp_path / "mipx.log").write_text("   300.000 Status: Optimal\n   300.000 Objective: 15\n")
    (tmp_path / "mipx.sol").write_text("Columns: 3\nX1 2\nY1 1\nZ1 1\n")
    run = report.read_run(tmp_path, "a", "orig", "mipx", 15.0, 120.0, model, clock=clock)
    assert (run.wrong, run.solved) == ([], solved)
    assert run.time == (100.0 if clock == "cpu" else 300.0)


@pytest.mark.parametrize("clock", ["wall", "cpu"])
def test_report_names_the_clock_of_its_limit(clock: str) -> None:
    run = report.Run("a", "orig", "mipx", 1.0, 1.0, 0, 1.0, Log(), None, None, [], False, False)
    manifest = {
        "binaries": {"mipx": "x", "highs": "y"}, "commit": "c", "highs_version": "h",
        "machine": "m", "time_limit": 120.0, "jobs": 2, "started": "now", "clock": clock,
    }  # fmt: skip
    text = report.setup_text(manifest, [run])
    assert ("120 s of CPU time" in text) is (clock == "cpu")
    assert (report.CPU_CLOCK_NOTE in text) is (clock == "cpu")


def test_solve_ended_at_its_cpu_limit_leaves_no_core_dump(tmp_path: Path) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    if hard == 0:
        pytest.skip("core dumps are off here for good")
    log = tmp_path / "limits"
    resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))
    try:
        with log.open("wb") as f:
            args = ["sh", "-c", "ulimit -Sc"]
            assert CountedProcess(args, f, tmp_path, cpu_limit=1.0).wait().code == 0
    finally:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
    assert log.read_text() == "0\n"


def test_time_asleep_does_not_run_up_a_cpu_limit(tmp_path: Path) -> None:
    usage = CountedProcess(["sleep", "2"], subprocess.DEVNULL, tmp_path, cpu_limit=1.0).wait()
    assert usage.code == 0


def test_cpu_clock_reaches_the_solvers(tmp_path: Path) -> None:
    def args(arm: str, clock: str) -> str:
        return " ".join(runner.command(arm, Path(arm), Path("m"), 120, tmp_path / "s", clock=clock))

    assert "--time-limit 120" in args("mipx", "wall")
    assert "--clock" not in args("mipx", "wall")
    assert "--time-limit 120" in args("mipx", "cpu")
    assert "--clock cpu" in args("mipx", "cpu")
    assert "--time_limit 120" in args("highs", "wall")
    assert "--time_limit" not in args("highs", "cpu")
    assert "--time-limit" not in args("cuopt", "cpu")
    limits = [runner.cpu_limit(arm, 120, "cpu") for arm in ("mipx", "highs", "cuopt")]
    assert limits == [120 + runner.GRACE, 120, 120]
    assert runner.cpu_limit("highs", 120, "wall") is None
