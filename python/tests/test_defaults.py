"""Python's MipSolver and solve_file have the defaults `mipx-solve --help` gives.

Compared are the options that Python has a setter for.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, cast

import mipx
import pytest
from page_examples import CLI, REPO_ROOT, run

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

DATA = REPO_ROOT / "tests" / "data"
MIP = DATA / "root_cuts_mip.lp"
# Four columns alike: presolve keeps them, and folding makes one of them.
FOLDS = """Minimize
 obj: x1 + x2 + x3 + x4
Subject To
 a: x1 + x2 >= 3
 b: x2 + x3 >= 3
 c: x3 + x4 >= 3
 d: x4 + x1 >= 3
Bounds
 x1 <= 2
 x2 <= 2
 x3 <= 2
 x4 <= 2
End
"""
# An older name of set_parallel_mode.
NAMES_NO_OPTION = {"set_heuristic_mode"}
# Has no effect on the MIP that the setters are tried on.
NOT_ON_A_MIP = {"set_lp_folding"}


def table() -> dict[str, str]:
    """The default of each option in `mipx-solve --help`, by each of its names."""
    assert CLI.exists(), f"{CLI} is not built: cmake --build build"
    entries: list[str] = []
    for line in run([str(CLI), "--help"]):
        if line.startswith("  -"):
            entries.append(line.strip())
        elif line.startswith("   ") and entries:
            entries[-1] += " " + line.strip()
    defaults = {}
    for entry in entries:
        default = re.search(r"\(default ([^()]*)\)$", entry)
        names = re.match(r"--[\[\]a-z0-9-]+(?:, --[\[\]a-z0-9-]+)*", entry)
        if default and names:
            for name in names[0].split(", "):
                defaults[name.replace("[no-]", "")] = default[1]
    return defaults


# Any: the stub has no private method.
def settings(solver: Any) -> dict[str, Any]:
    return dict(solver._settings())


def lp_file(tmp_path: Path) -> Path:
    path = tmp_path / "folds.lp"
    path.write_text(FOLDS)
    return path


def fresh(model: Path, threads: int = 1) -> mipx.MipSolver:
    solver = mipx.MipSolver()
    solver.set_num_threads(threads)
    solver.load(mipx.read_model(str(model)))
    return solver


def profile(of: dict[str, Any]) -> str:
    (name,) = [n for n in ("stable", "default", "aggressive") if of[f"--search-{n}"]]
    return name


def shown(value: Any) -> str:
    """`value` as `--help` prints it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    return value if isinstance(value, str) else f"{value:.10g}"


def test_defaults_are_those_of_the_help_text(tmp_path: Path) -> None:
    help_text = table()
    mip = settings(fresh(MIP))
    lp = settings(fresh(lp_file(tmp_path)))
    # Those whose default is not one value.
    assert mip["--time-limit"] == 3600
    assert lp["--time-limit"] == math.inf
    assert help_text["--time-limit"] == "3600 on a MIP, none on an LP"
    assert lp["--lp-folding"] is True
    assert help_text["--lp-folding"] == "on with the dual simplex, else off"
    assert mip["--verbose"] is True
    assert help_text["--verbose"] == "verbose"
    assert profile(mip) == "default"
    parallel = settings(fresh(MIP, threads=2))
    # A build without oneTBB searches on one thread whatever it is given.
    assert profile(parallel) == ("aggressive" if parallel["--threads"] > 1 else "default")
    for name in ("stable", "default", "aggressive"):
        assert help_text[f"--search-{name}"] == "default on one thread, else aggressive"

    special = {"--time-limit", "--lp-folding", "--verbose"}
    rest = [key for key in mip if key not in special and not key.startswith("--search-")]
    assert len(rest) > 30
    for of in (mip, lp):
        assert {key: shown(of[key]) for key in rest} == {key: help_text[key] for key in rest}


def test_solve_file_has_the_defaults_of_mip_solver() -> None:
    options = {
        "node_limit": "--node-limit",
        "gap_tolerance": "--gap-tol",
        "presolve": "--presolve",
        "cuts": "--cuts",
        "threads": "--threads",
        "heuristic_mode": "--parallel-mode",
        "heuristic_seed": "--seed",
        "sos2_adjacent_intervals": "--sos2-adjacent-intervals",
        "sos2_native_branching": "--sos2-native-branching",
        "sos2_propagation": "--sos2-propagation",
        "sos1_native_branching": "--sos1-native-branching",
    }
    of = settings(fresh(MIP))
    for function in (mipx.solve_file, mipx.solve_mps):
        ((signature, _, values),) = cast("Any", function).__nb_signature__
        names = re.findall(r"(\w+): [^=,]* = \\\d+", signature)
        given = dict(zip(names, values, strict=True))
        # None is the rule of MipSolver; the log is off on purpose.
        assert given.pop("time_limit") is None
        assert given.pop("verbose") is False
        assert given.pop("format") == mipx.ModelFormat.Auto
        given["heuristic_mode"] = given["heuristic_mode"].name.lower()
        assert given == {name: of[option] for name, option in options.items()}


def test_pre_root_stats_can_be_read() -> None:
    solver = fresh(MIP)
    solver.solve()
    assert solver.get_pre_root_stats().calls >= 0


def test_every_setter_names_the_options_it_sets() -> None:
    solver = fresh(MIP)
    defaults = settings(solver)
    for name in dir(mipx.MipSolver):
        if not name.startswith("set_") or name in NAMES_NO_OPTION:
            continue
        setter: Callable[[Any], None] = getattr(solver, name)
        options = re.findall(r"``(--[a-z0-9-]+)``", setter.__doc__ or "")
        assert options, f"{name} names no option of mipx-solve"
        assert set(options) <= defaults.keys(), f"{name}: add its option to _settings"
        default = defaults[options[0]]
        if len(options) == 1 and isinstance(default, bool) and name not in NOT_ON_A_MIP:
            setter(not default)
            changed = {key for key, value in settings(solver).items() if value != defaults[key]}
            assert changed == set(options), name
            setter(default)


def test_what_was_set_stands_for_a_mip_and_an_lp(tmp_path: Path) -> None:
    for model in (MIP, lp_file(tmp_path)):
        solver = fresh(model)
        solver.set_time_limit(7)
        solver.set_search_profile(mipx.SearchProfile.Stable)
        solver.set_lp_folding(False)
        of = settings(solver)
        assert (of["--time-limit"], profile(of), of["--lp-folding"]) == (7, "stable", False)
        solver.set_time_limit(None)
        assert settings(solver)["--time-limit"] == (3600 if model == MIP else math.inf)


def log_lines(text: str, start: str) -> list[str]:
    """The lines from `start` on, without their times."""
    return [re.sub(r"\d+\.\d+s", "", line) for line in text.splitlines() if line.startswith(start)]


def test_an_lp_is_folded_as_by_the_cli(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    path = lp_file(tmp_path)
    cli = "\n".join(run([str(CLI), str(path)]))
    result = mipx.solve_file(str(path), verbose=True)
    python = capfd.readouterr().out
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(6)
    assert result.solution == pytest.approx([1.5] * 4)
    folding = log_lines(python, "Folding:")
    assert folding and folding == log_lines(cli, "Folding:")
    assert folding[0].startswith("Folding: 1 rows, 1 cols")


def test_an_lp_without_folding_has_the_same_optimum(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    solver = fresh(lp_file(tmp_path))
    solver.set_lp_folding(False)
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(6)
    assert "Folding" not in capfd.readouterr().out


def test_an_infeasible_lp_is_infeasible_folded_too(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "infeasible.lp"
    path.write_text(FOLDS.replace("<= 2", "<= 1"))
    solver = fresh(path)
    solver.set_presolve(False)
    assert solver.solve().status == mipx.Status.Infeasible
    assert "has no optimum; solving again without folding" in capfd.readouterr().out
