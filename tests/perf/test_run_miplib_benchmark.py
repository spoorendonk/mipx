"""Tests of the MIPLIB 2017 benchmark runner and its report (#902)."""

from __future__ import annotations

import gzip
import json
import math
import sys
import threading
import time
from collections import Counter
from typing import TYPE_CHECKING

import miplib_benchmark_report as report
import pytest
import run_miplib_benchmark as runner
from highs_panel_report import Event, Log
from miplib_benchmark_report import Improvement

if TYPE_CHECKING:
    from pathlib import Path


def test_set_has_the_240_instances_and_their_answers() -> None:
    known = runner.read_set(runner.SET)
    assert len(known) == 240
    assert Counter(k["status"] for k in known.values()) == {
        "optimal": 232,
        "infeasible": 7,
        "best": 1,
    }
    assert all(len(k["sha256"]) == 64 for k in known.values())
    assert all((k["optimum"] is None) == (k["status"] == "infeasible") for k in known.values())


def test_mipfeas_is_the_feasible_instances_with_its_own_values() -> None:
    known = runner.read_set(runner.SET)
    assert all((k["mipfeas"] is None) == (k["status"] == "infeasible") for k in known.values())
    differ = [
        name
        for name, k in known.items()
        if k["mipfeas"] is not None
        and abs(k["mipfeas"] - k["optimum"]) > 1e-9 * max(1.0, abs(k["optimum"]))
    ]
    assert differ == ["binkar10_1", "neos-3754480-nidda"]


# --- The incumbents ---

HIGHS_ROWS = [
    (1.0, "         0       0         0   0.00%   10     inf     inf   0  0  0   0   0.0s"),
    (2.0, " H       0       0         0   0.00%   10     50     80.00%   0  0  0   0   0.0s"),
    (3.0, "         1       0         0   0.00%   10     50     80.00%   0  0  0   0   0.0s"),
    (4.0, "         2       0         0   0.00%   10     40     75.00%   0  0  0   0   0.0s"),
]


def test_highs_improvement_without_a_source_letter_has_no_time() -> None:
    found = report.improvements("highs", HIGHS_ROWS, Log(objective=40.0), 5.0)
    assert found == [Improvement(2.0, 50.0), Improvement(4.0, 40.0, timed=False)]


def test_final_value_the_log_lacks_is_an_improvement_at_the_end() -> None:
    lines = [(1.0, "Incumbent: 5.0000000000e+01 at 0.900s (rounding)")]
    found = report.improvements("mipx", lines, Log(objective=40.0), 5.0)
    assert found == [Improvement(1.0, 50.0), Improvement(5.0, 40.0, timed=False)]


def test_final_value_that_differs_by_rounding_is_the_logged_one() -> None:
    lines = [(1.0, "Incumbent: 4.0000000001e+01 at 0.900s (rounding)")]
    assert len(report.improvements("mipx", lines, Log(objective=40.0), 5.0)) == 1


def test_withdrawn_incumbents_do_not_count() -> None:
    lines = [
        (10.0, "Incumbent: 1.0000000000e+02 at 10.000s (rounding)"),
        (150.0, "Incumbents withdrawn: their points fail the loaded model"),
        (200.0, "Incumbent: 1.2000000000e+02 at 200.000s (rounding)"),
        (300.0, "Incumbent: 1.0500000000e+02 at 300.000s (diving)"),
    ]
    found = report.improvements("mipx", report.standing(lines), Log(objective=105.0), 600.0)
    assert found == [Improvement(200.0, 120.0), Improvement(300.0, 105.0)]
    assert report.primal_integral(found, 100.0, 600.0) == pytest.approx(
        200 + 100 * 20 / 120 + 300 * 5 / 105
    )


def test_withdrawn_tree_values_are_no_wrong_answers() -> None:
    row = "          2         1     163     448   {}   -2.000000e+01    35.00%  89.1s"
    lines = [
        (8.0, row.format("-2.700000e+01")),
        (9.0, "Incumbents withdrawn: their points fail the loaded model"),
        (10.0, "Status: Infeasible"),
    ]
    log = report.READERS["mipx"](lines, 10.0)
    assert report.wrong_answers(log, "infeasible", None)
    report.withdraw_events(lines, log)
    assert not report.wrong_answers(log, "infeasible", None)
    assert log.events == [Event(8.0, bound=-27.0, found=True)]


@pytest.mark.parametrize(
    ("value", "optimum", "gap"),
    [
        (50.0, 40.0, 0.2),
        (-40.0, -50.0, 0.2),
        (40.0, 40.0, 0.0),
        (1e-9, 0.0, 0.0),
        (3.0, 0.0, 1.0),
        (0.0, -3.0, 1.0),
        (1.0, -3.0, 1.0),
        (39.0, 40.0, 0.0),  # better than a best known value
    ],
)
def test_primal_gap(value: float, optimum: float, gap: float) -> None:
    assert report.primal_gap(value, optimum) == pytest.approx(gap)


def test_primal_integral_is_one_until_the_first_incumbent() -> None:
    found = [Improvement(2.0, 50.0), Improvement(4.0, 40.0), Improvement(12.0, 30.0)]
    assert report.primal_integral(found, 40.0, 10.0) == pytest.approx(2 * 1.0 + 2 * 0.2)
    assert report.primal_integral([], 40.0, 10.0) == 10.0


# --- The answers ---


@pytest.mark.parametrize(
    ("log", "status", "optimum", "wrong", "solved"),
    [
        (Log("Infeasible"), "infeasible", None, False, True),
        (Log("Time limit"), "infeasible", None, False, False),
        (Log("Optimal", 3.0), "infeasible", None, True, False),
        (Log("Time limit", events=[Event(1.0, incumbent=3.0)]), "infeasible", None, True, False),
        (Log("Infeasible"), "best", 110.0, True, False),
        (Log("Infeasible"), "unknown", None, True, False),
        (Log("Unbounded"), "unknown", None, True, False),
        (Log("Primal infeasible or unbounded"), "unknown", None, True, False),
        (Log("Time limit"), "unknown", None, False, False),
        (Log("Optimal", 109.0, 109.0), "best", 110.0, False, True),
        (Log("Optimal", 110.0, 110.0), "best", 110.0, False, True),
        (Log("Optimal", 500.0, 500.0), "best", 110.0, True, False),
        (Log("Time limit", 120.0, 115.0), "best", 110.0, True, False),
        (Log("Primal infeasible or unbounded"), "infeasible", None, False, False),
        (Log("Unbounded"), "infeasible", None, True, False),
        (Log("Time limit", 111.0, 109.5), "best", 110.0, False, False),
        (Log("Optimal", 40.0, 40.0), "optimal", 40.0, False, True),
        (Log("Optimal", 41.0, 41.0), "optimal", 40.0, True, False),
        (Log("Infeasible"), "optimal", 40.0, True, False),
        (Log("Time limit", 40.0, 39.0), "optimal", 40.0, False, False),
    ],
)
def test_answers_are_checked_against_what_is_known(
    log: Log, status: str, optimum: float | None, wrong: bool, solved: bool
) -> None:
    found = report.wrong_answers(log, status, optimum)
    assert bool(found) == wrong
    assert (not found and report.is_solved(log, status, optimum)) == solved


@pytest.mark.parametrize(
    ("value", "optimum", "miss"),
    [
        (0.00393, 0.0038354, 0.0246650),
        (0.0038354, 0.0038354, None),
        (100.005, 100.0, None),
        (5e-5, 0.0, math.inf),
    ],
)
def test_a_small_optimum_met_only_in_absolute_terms_is_named(
    value: float, optimum: float, miss: float | None
) -> None:
    log = Log("Optimal", value, value)
    assert report.is_solved(log, "optimal", optimum)
    found = report.loose_miss(log, optimum)
    assert found is None if miss is None else found == pytest.approx(miss, rel=1e-3)


# --- The runner ---


def test_order_is_random_seeded_and_alternates_the_first_solver() -> None:
    names = [f"i{k}" for k in range(20)]
    pairs = runner.plan_pairs(names, 902)
    assert pairs == runner.plan_pairs(names[::-1], 902)
    assert sorted(name for name, _ in pairs) == sorted(names)
    assert [name for name, _ in pairs] != sorted(names)
    assert [order[0] for _, order in pairs] == ["mipx", "highs"] * 10


def stand_in(path: Path, seconds: float = 0.0) -> Path:
    """A solver that logs its start and end beside the runs, and nothing else."""
    path.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "t = time.monotonic()\n"
        f"time.sleep({seconds})\n"
        "with open('args-' + os.path.basename(sys.argv[0]), 'w') as f:\n"
        "    f.write(' '.join(sys.argv[1:]))\n"
        "with open('../calls', 'a') as f:\n"
        "    f.write(f'{os.getcwd()} {os.path.basename(sys.argv[0])} {t} {time.monotonic()}\\n')\n"
    )
    path.chmod(0o755)
    return path


def window(tmp_path: Path, seconds: float = 0.0, cap: float = 5.0) -> runner.Window:
    binaries = {arm: stand_in(tmp_path / arm, seconds) for arm in runner.ARMS}
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return runner.Window(binaries, tmp_path, out, cap)


def calls(out: Path) -> dict[str, list[tuple[str, float, float]]]:
    """By pair, the solver, start and end of each call in order."""
    found: dict[str, list[tuple[str, float, float]]] = {}
    for line in (out / "calls").read_text().splitlines():
        folder, arm, start, end = line.rsplit(maxsplit=3)
        found.setdefault(folder.rsplit("/", 1)[1], []).append((arm, float(start), float(end)))
    return found


def test_a_pair_runs_one_solver_after_the_other_in_its_order(tmp_path: Path) -> None:
    run = window(tmp_path, 0.05)
    pairs = runner.plan_pairs(["a", "b", "c", "d"], 1)
    run.run(pairs, 2, math.inf)
    done = calls(run.out)
    assert {name: tuple(arm for arm, *_ in solves) for name, solves in done.items()} == dict(pairs)
    assert all(first[2] <= second[1] for first, second in done.values())
    assert all(runner.pair_done(run.out / name) for name, _ in pairs)


def test_a_gap_tolerance_is_given_to_both_solvers(tmp_path: Path) -> None:
    run = window(tmp_path)
    assert run.gap_args("mipx", tmp_path) == run.gap_args("highs", tmp_path) == []
    run.gap = 0.0
    assert run.gap_args("mipx", tmp_path) == ["--gap-tol", "0"]
    assert run.gap_args("highs", tmp_path) == ["--options_file", str(tmp_path / "highs.opt")]
    assert (tmp_path / "highs.opt").read_text() == "mip_rel_gap = 0\n"


@pytest.mark.parametrize("mipfeas", [True, False])
def test_mipfeas_and_draw_reach_the_solvers_and_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mipfeas: bool
) -> None:
    def entry(value: float | None) -> dict[str, object]:
        return {"status": "optimal", "optimum": 1.0, "mipfeas": value, "sha256": ""}

    known = {f"i{k}": entry(1.0) for k in range(9)} | {f"left{k}": entry(None) for k in range(9)}
    monkeypatch.setattr(runner, "read_set", lambda _: known)
    monkeypatch.setattr(runner, "fetch", lambda *_: None)
    monkeypatch.setattr(runner, "first_line", lambda _: "HiGHS")  # not the stand-in, here
    monkeypatch.setattr(runner.signal, "signal", lambda *_: None)
    solvers = {arm: stand_in(tmp_path / arm) for arm in runner.ARMS}
    out = tmp_path / "out"
    args = ["--mipx", str(solvers["mipx"]), "--highs", str(solvers["highs"]), "--out", str(out)]
    args += ["--models", str(tmp_path), "--jobs", "1", "--time-limit", "5"]
    assert runner.run(runner.parse_args([*args, "--draw", "4", *["--mipfeas"] * mipfeas]), math.inf)
    manifest = json.loads((out / "manifest.json").read_text())
    names = [n for n in known if not mipfeas or n.startswith("i")]
    drawn = [name for name, _ in runner.plan_pairs(names, 902)[:4]]
    assert sorted(manifest["instances"]) == sorted(drawn) == sorted(calls(out))
    assert manifest["gap"] == (0.0 if mipfeas else 1e-4)
    for name in drawn:
        assert ("--gap-tol 0" in (out / name / "args-mipx").read_text()) == mipfeas
        assert ("--options_file" in (out / name / "args-highs").read_text()) == mipfeas
    with pytest.raises(SystemExit, match="gap"):  # another window of the other kind
        runner.run(runner.parse_args([*args, "--draw", "4", *["--mipfeas"] * (not mipfeas)]), 0)


def test_another_list_runs_on_the_models_that_are_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "first_line", lambda _: "HiGHS")
    monkeypatch.setattr(runner.signal, "signal", lambda *_: None)
    solvers = {arm: stand_in(tmp_path / arm) for arm in runner.ARMS}
    model = tmp_path / "a.mps"
    model.write_text(MODEL)
    listed = tmp_path / "list.csv"
    listed.write_text(f"name,part,status,optimum,sha256\na,,unknown,,{runner.digest(model)}\n")
    args = ["--mipx", str(solvers["mipx"]), "--highs", str(solvers["highs"]), "--list", str(listed)]
    args += ["--models", str(tmp_path), "--time-limit", "5", "--out", str(tmp_path / "out")]
    assert runner.run(runner.parse_args(args), math.inf)
    for arm in runner.ARMS:
        assert (tmp_path / "out" / "a" / f"args-{arm}").read_text().startswith(f"{model} ")
    model.write_text(MODEL + "\n")
    with pytest.raises(SystemExit, match="not the model listed"):
        runner.run(runner.parse_args(args), math.inf)
    with pytest.raises(SystemExit):
        runner.parse_args([*args, "--mipfeas"])


def test_half_a_pair_is_not_done_and_is_solved_again_whole(tmp_path: Path) -> None:
    run = window(tmp_path)
    (run.out / "a").mkdir()
    (run.out / "a" / "mipx.json").write_text("{}")
    assert not runner.pair_done(run.out / "a")
    run.run([("a", runner.ARMS)], 1, math.inf)
    assert json.loads((run.out / "a" / "mipx.json").read_text())["code"] == 0
    assert len(calls(run.out)["a"]) == 2


def test_no_pair_starts_that_could_outlast_the_window(tmp_path: Path) -> None:
    run = window(tmp_path)
    run.run([("a", runner.ARMS)], 1, time.monotonic() + 2 * (5.0 + runner.GRACE) - 1)
    assert not (run.out / "a").exists()


def test_a_stopped_window_leaves_no_result(tmp_path: Path) -> None:
    run = window(tmp_path, 30.0, cap=60.0)
    thread = threading.Thread(target=run.run, args=([("a", runner.ARMS)], 1, math.inf))
    thread.start()
    while not run.running:
        time.sleep(0.01)
    run.stop()
    thread.join(10)
    assert not thread.is_alive()
    assert not list((run.out / "a").glob("*.json"))


def test_a_later_window_must_be_the_same_run(tmp_path: Path) -> None:
    manifest = {"commit": "a", "started": "now", "time_limit": 600.0, "binaries": {"mipx": "x"}}
    runner.write_manifest(tmp_path, manifest)
    runner.write_manifest(tmp_path, {**manifest, "commit": "b", "started": "later"})
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    with pytest.raises(SystemExit, match="binaries"):
        runner.write_manifest(tmp_path, {**manifest, "binaries": {"mipx": "y"}})


# --- The report of a run directory ---

MODEL = """\
NAME t
ROWS
 N obj
 G r
COLUMNS
    MARKER 'MARKER' 'INTORG'
    x obj 1 r 1
    MARKER 'MARKER' 'INTEND'
RHS
    RHS r 2
BOUNDS
 UP BND x 9
ENDATA
"""
MIPX = """\
     1.000 Incumbent: 4.0000000000e+00 at 0.900s (rounding)
     2.000 Incumbent: 2.0000000000e+00 at 1.900s (diving)
     2.000 Status: Optimal
     2.000 Objective: 2.0000000000e+00
     2.000 Nodes: 3
"""
HIGHS = """\
     1.000 Solving report
     1.000   Status            Optimal
     1.000   Primal bound      3
     1.000   Dual bound        3
     1.000   Gap               0% (tolerance: 0.01%)
     1.000   Nodes             1
"""


def test_report_of_a_run(tmp_path: Path) -> None:
    (tmp_path / "t.mps.gz").write_bytes(gzip.compress(MODEL.encode()))
    known = {"status": "optimal", "optimum": 2.0, "sha256": ""}
    manifest = {
        "commit": "c", "started": "now", "highs_version": "HiGHS", "machine": "m", "jobs": 1,
        "binaries": {"mipx": "x", "highs": "y"}, "time_limit": 10.0, "seed": 1,
        "models": str(tmp_path), "instances": {"t": known, "unsolved": known},
    }  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    folder = tmp_path / "t"
    folder.mkdir()
    for arm, log, x in (("mipx", MIPX, 2), ("highs", HIGHS, 3)):
        (folder / f"{arm}.log").write_text(log)
        (folder / f"{arm}.sol").write_text(f"# Columns 1\nx {x}\n")
        (folder / f"{arm}.json").write_text('{"code": 0, "wall": 2.0, "load": 1.0}')
    text = report.write_report(tmp_path)
    assert "1 of 2 instances" in text
    assert "### MIPfeas" not in text  # as the manifest is from before it
    assert "| solved, of 1 | 1 | 0 |" in text
    assert "- HiGHS on t: claims Optimal at 3.0, the optimum is 2" in text
    assert "- HiGHS on t: 3 by 2.0 s" in text
    # 1 s without an incumbent, 1 s at 4 against 2.
    assert "| t | solved | 2.0 | 3 | 0.00 | 2 | 2 | 1.5 | WRONG (Optimal) |" in text
    wrong = "claims Optimal at 3.0, the optimum is 2"
    header, *rows = (tmp_path / "rows.csv").read_text().splitlines()
    assert header == report.ROW_FIELDS
    assert rows[0] == "t,mipx,solved,2.000,3,2,2,1.500,"
    assert rows[1].startswith("t,HiGHS,Optimal,2.000,1,3,3,") and wrong in rows[1]
    assert (tmp_path / "incumbents.csv").read_text().splitlines()[1:] == [
        "t,mipx,1.000,4.0,1",
        "t,mipx,2.000,2.0,1",
        "t,highs,2.000,3.0,0",
    ]
    assert report.write_report(tmp_path) == text  # from the checks kept
    manifest["instances"] = {"t": {**known, "mipfeas": 2.0}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    text = report.write_report(tmp_path)
    # 1 s at 2 and 1 s at 0.5, over 10 s; HiGHS claims a wrong optimum at 2 s.
    assert "| t | -2.08 | 0.2500 | 0.2000 | 1.0 | 0.00 | 2.0000 | 0.4000 | 2.0 | 33.33 |" in text
    assert "- HiGHS on t: ends at 2.0 s with 3, the optimum is 2" in text
    # So does an early end that claims nothing, but not a crash.
    (folder / "highs.log").write_text(HIGHS.replace("Optimal", "Unknown"))
    (folder / "highs.json").write_text('{"code": 1, "wall": 2.0, "load": 1.0}')
    assert "- HiGHS on t: ends at 2.0 s with 3" in report.write_report(tmp_path)
    (folder / "highs.json").write_text('{"code": -9, "wall": 2.0, "load": 1.0}')
    assert "- HiGHS on t: ends" not in report.write_report(tmp_path)


def test_without_a_known_value_the_solvers_are_held_to_each_other(tmp_path: Path) -> None:
    (tmp_path / "t.mps").write_text(MODEL)
    manifest = {
        "commit": "c", "started": "now", "highs_version": "HiGHS", "machine": "m", "jobs": 1,
        "binaries": {"mipx": "x", "highs": "y"}, "time_limit": 10.0, "seed": 1,
        "models": str(tmp_path),
        "instances": {n: {"status": "unknown", "optimum": None} for n in ("t", "none", "left")},
    }  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    cut = {arm: "     9.000 Killed\n" for arm in runner.ARMS}
    for name, logs in (("t", {"mipx": MIPX, "highs": HIGHS}), ("none", cut)):
        (tmp_path / name).mkdir()
        for arm, x in (("mipx", 2), ("highs", 3)):
            (tmp_path / name / f"{arm}.log").write_text(logs[arm])
            (tmp_path / name / f"{arm}.sol").write_text(f"# Columns 1\nx {x}\n")
            (tmp_path / name / f"{arm}.json").write_text('{"code": 0, "wall": 2.0, "load": 1.0}')
    text = report.write_report(tmp_path)
    assert "- HiGHS on t: claims Optimal at 3.0, the optimum is 2" in text
    assert "- mipx on t:" not in text
    assert "on none:" not in text
    rows = (tmp_path / "rows.csv").read_text()
    assert "t,mipx,solved," in rows
    assert "none,mipx,solved," not in rows
    # A point that does not hold in the model is no reference for the other solver.
    (tmp_path / "t" / "mipx.sol").write_text("# Columns 1\nx 1\n")
    (tmp_path / "t" / "mipx.check.json").unlink()
    text = report.write_report(tmp_path)
    assert "- mipx on t: solution violates the model" in text
    assert "- HiGHS on t: claims" not in text


@pytest.mark.parametrize(("best", "refuted"), [(2.5, "2"), (1.5, "1.5")])
def test_a_better_point_replaces_the_best_known_value(
    tmp_path: Path, best: float, refuted: str
) -> None:
    (tmp_path / "t.mps").write_text(MODEL)
    (tmp_path / "t").mkdir()
    for arm, log, x in (("mipx", MIPX, 2), ("highs", HIGHS, 3)):
        (tmp_path / "t" / f"{arm}.log").write_text(log)
        (tmp_path / "t" / f"{arm}.sol").write_text(f"# Columns 1\nx {x}\n")
        (tmp_path / "t" / f"{arm}.json").write_text('{"code": 0, "wall": 2.0, "load": 1.0}')
    known = {"status": "best", "optimum": best}
    report.settle(tmp_path, {"models": str(tmp_path), "instances": {"t": known}})
    assert known == {"status": "best", "optimum": float(refuted)}


@pytest.mark.parametrize(
    ("value", "known", "gap", "refused"),
    [
        # The optimum is better than MIPfeas's value, as on binkar10_1.
        (100.0, {"status": "optimal", "optimum": 100.0, "mipfeas": 101.0}, 0.0, False),
        (99.0, {"status": "optimal", "optimum": 100.0, "mipfeas": 101.0}, 0.0, True),
        (99.0, {"status": "best", "optimum": 100.0, "mipfeas": 100.0}, 0.0, False),
        (100.005, {"status": "optimal", "optimum": 100.0, "mipfeas": 100.0}, 1e-4, False),
        (100.005, {"status": "optimal", "optimum": 100.0, "mipfeas": 100.0}, 0.0, True),
        (100.005, {"status": "optimal", "optimum": 100.0, "mipfeas": 100.0}, None, False),
    ],
)
def test_mipfeas_takes_what_is_known_of_the_instance_and_the_run(
    value: float, known: dict[str, object], gap: float | None, refused: bool
) -> None:
    result = report.Result(
        "t", "mipx", 2.0, 0, 1.0, Log("Optimal", value), [Improvement(1.0, value)], [],
        solved=True, integral=0.0,
    )  # fmt: skip
    manifest = {"time_limit": 10.0, "instances": {"t": known}}
    manifest |= {} if gap is None else {"gap": gap}
    score, _ = report.mipfeas_scores({"t": {"mipx": result, "highs": result}}, manifest)["t"]
    assert bool(score.refused) == refused
