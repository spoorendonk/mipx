"""run_highs_panel.py's report reads both solvers' logs and checks their answers (#869)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import highs_panel_report as report
import pytest
import run_highs_panel as runner
from highs_panel_report import Event, Log

if TYPE_CHECKING:
    from pathlib import Path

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


def test_panel_has_twenty_instances_and_two_for_the_smoke() -> None:
    panel = runner.read_panel(runner.PANEL, "panel")
    smoke = runner.read_panel(runner.PANEL, "smoke")
    assert (len(panel), len(smoke)) == (20, 2)
    assert all(len(i.sha256) == 64 for i in panel + smoke)
