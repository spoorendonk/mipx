import re
from collections.abc import Callable
from pathlib import Path

# A plain import, not pytest.importorskip: a missing mipx skipped the module,
# pytest then exited 5 (no tests collected), and the gate's test block passes
# exit 5, so a tree whose bindings never got installed passed it (#255).
import mipx
import pytest


def tiny_mps_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "data" / "tiny.mps"


def test_read_mps_has_expected_dimensions() -> None:
    model = mipx.read_mps(str(tiny_mps_path()))
    assert model.num_cols == 3
    assert model.num_rows == 3
    assert model.has_integers()


def test_solver_load_solve_flow() -> None:
    model = mipx.read_mps(str(tiny_mps_path()))
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_node_limit(256)
    solver.set_heuristic_mode(mipx.HeuristicRuntimeMode.Deterministic)
    solver.load(model)

    result = solver.solve()
    assert result.status == mipx.Status.Infeasible
    assert result.nodes >= 0


def test_solve_mps_helper_runs() -> None:
    result = mipx.solve_mps(
        str(tiny_mps_path()),
        node_limit=256,
        verbose=False,
        heuristic_mode=mipx.HeuristicRuntimeMode.Deterministic,
    )
    assert result.status == mipx.Status.Infeasible
    assert result.work_units >= 0.0


def data_path(name: str) -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "data" / name


def test_solve_file_reads_lp_format_by_extension() -> None:
    # Issue #214: this used to be parsed as MPS and reported Optimal 0.0.
    result = mipx.solve_file(str(data_path("lp_format.lp")), verbose=False)
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(3.0)


def test_solve_mps_alias_reads_lp_format_too() -> None:
    result = mipx.solve_mps(str(data_path("lp_format.lp")), verbose=False)
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(3.0)


@pytest.mark.parametrize("general", ["", "General\n x\n"])
@pytest.mark.parametrize(("sense", "objective"), [("Maximize", 13.0), ("Minimize", 11.0)])
def test_solve_file_counts_the_constants_of_an_lp_file(
    tmp_path: Path, sense: str, objective: float, general: str
) -> None:
    # Issue #1081: the constants were dropped, which gave 8 and 0.
    path = tmp_path / "constants.lp"
    path.write_text(
        f"{sense}\n obj: x + 10\nSubject To\n c1: x + 5 <= 8\n c2: x - 2 >= -1\n{general}End\n"
    )
    result = mipx.solve_file(str(path), verbose=False)
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(objective)


def presolved_mip_solve(name: str) -> mipx.MipResult:
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_presolve(True)
    solver.load(mipx.read_lp(str(data_path(name))))
    return solver.solve()


def test_lp_whose_postsolved_point_misses_a_1e10_row_is_solved_again() -> None:
    # Issue #673: presolve's point misses r1 (activity 1e10) by about 1e-5;
    # the binding must not return it, through MipSolver or solve_file.
    name = "presolve_misses_row_lp.lp"
    model = mipx.read_lp(str(data_path(name)))
    for result in (
        presolved_mip_solve(name),
        mipx.solve_file(str(data_path(name)), verbose=False),
    ):
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(-9999.9999993, rel=1e-12)
        x = dict(zip(model.col_names, result.solution, strict=True))
        assert x["x1"] + x["x3"] <= 20000 + 1e-6
        assert abs(x["x2"] - 1e6 * x["x1"] - 1) <= 1e-6
        assert x["x2"] <= 10000000000.3 + 1e-6

    # BasisStore presolves too, and checks by the CLI's rule.
    stored = mipx.BasisStore().solve(model)
    assert stored.result.status == mipx.Status.Optimal
    assert stored.resolved_without_presolve
    assert stored.violation <= 1e-6


def test_infeasible_seed_lp_stays_infeasible_with_presolve() -> None:
    # Issue #673: seed 118972 of #603's generator. Presolve called it infeasible
    # until #668, whose doubleton pivot lets presolve call it feasible with a
    # point that misses the model.
    name = "presolve_infeasible_seed_lp.lp"
    for result in (
        presolved_mip_solve(name),
        mipx.solve_file(str(data_path(name)), verbose=False),
    ):
        assert result.status == mipx.Status.Infeasible
        assert len(result.solution) == 0
    stored = mipx.BasisStore().solve(mipx.read_lp(str(data_path(name))))
    assert stored.result.status == mipx.Status.Infeasible


def test_sos2_adjacent_intervals_can_be_selected_before_load() -> None:
    path = str(data_path("mps_sos.mps"))
    model = mipx.read_mps(path)
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.load(model)
    legacy = solver.solve()
    assert legacy.status == mipx.Status.Optimal
    assert legacy.objective == pytest.approx(4.0)

    solver.set_sos2_adjacent_intervals(True)
    solver.load(model)
    for result in (
        solver.solve(),
        mipx.solve_file(path, sos2_adjacent_intervals=True),
        mipx.solve_mps(path, sos2_adjacent_intervals=True),
    ):
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(4.0)
        assert len(result.solution) == len(legacy.solution) - 1


def test_native_sos2_can_be_selected_before_load() -> None:
    path = str(data_path("mps_sos.mps"))
    model = mipx.read_mps(path)
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_sos2_native_branching(True)
    solver.load(model)
    for result in (
        solver.solve(),
        mipx.solve_file(path, sos2_native_branching=True),
        mipx.solve_mps(path, sos2_native_branching=True),
        mipx.solve_file(path, sos2_native_branching=True, sos2_propagation=True),
    ):
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(4.0)
        assert len(result.solution) == model.num_cols + 3  # SOS1 selectors
    solver.set_sos2_propagation(True)
    assert solver.solve().objective == pytest.approx(4.0)


def test_native_sos1_and_sos2_can_be_selected_together() -> None:
    path = str(data_path("mps_sos.mps"))
    model = mipx.read_mps(path)
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_sos1_native_branching(True)
    solver.set_sos2_native_branching(True)
    solver.load(model)
    for result in (
        solver.solve(),
        mipx.solve_file(path, sos1_native_branching=True, sos2_native_branching=True),
        mipx.solve_mps(path, sos1_native_branching=True, sos2_native_branching=True),
    ):
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(4.0)
        assert len(result.solution) == model.num_cols


def test_read_model_detects_and_forces_format() -> None:
    model = mipx.read_model(str(data_path("lp_format.lp")))
    assert (model.num_cols, model.num_rows) == (2, 1)
    assert model.sense == mipx.Sense.Maximize

    forced = mipx.read_model(str(data_path("lp_format_upper.txt")), format=mipx.ModelFormat.Lp)
    assert (forced.num_cols, forced.num_rows) == (2, 1)


def test_read_mps_unchanged_for_valid_mps() -> None:
    model = mipx.read_model(str(tiny_mps_path()), format=mipx.ModelFormat.Mps)
    assert (model.num_cols, model.num_rows) == (3, 3)
    result = mipx.solve_file(str(tiny_mps_path()), node_limit=256, verbose=False)
    assert result.status == mipx.Status.Infeasible


def test_solve_file_and_solve_mps_honor_explicit_node_limit() -> None:
    path = str(data_path("no_incumbent_mip.lp"))
    for solve in (mipx.solve_file, mipx.solve_mps):
        limited = solve(path, node_limit=1, presolve=False, cuts=False)
        assert limited.status == mipx.Status.NodeLimit
        assert limited.nodes == 1
        assert solve(path, presolve=False, cuts=False).status == mipx.Status.Infeasible


def test_more_threads_than_one_solve_as_one_without_onetbb(
    capfd: pytest.CaptureFixture[str],
) -> None:
    # This package is a build without oneTBB, whose search is serial. Several
    # threads used to turn off conflicts, plunging and dives there.
    model = str(data_path("branching_mip.lp"))

    def solve(threads: int) -> tuple[mipx.MipResult, str, str]:
        result = mipx.solve_file(model, threads=threads, presolve=False, cuts=False, verbose=True)
        out, err = capfd.readouterr()
        return result, re.sub(r"\d+\.\d+s|(time|seconds)=\S+", "TIME", out), err

    one, one_log, one_err = solve(1)
    four, four_log, four_err = solve(4)
    assert one.status == four.status == mipx.Status.Optimal
    assert four.objective == one.objective
    assert four.nodes == one.nodes > 1
    assert four.lp_iterations == one.lp_iterations
    assert "Conflicts: learned=" in one_log
    assert four_log == one_log
    assert one_err == ""
    assert four_err == (
        "Warning: the MIP search runs on one thread, not 4: this build of mipx has no oneTBB\n"
    )


def test_root_feasibility_jump_pass_limit() -> None:
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.load(mipx.read_mps(str(data_path("cli_features.mps"))))
    for passes in (0, 1, 4):
        solver.set_root_feasibility_jump_restarts(passes)
        result = solver.solve()
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(-22.0)
    for passes in (-1, 5):
        with pytest.raises(ValueError, match="Root feasibility-jump passes"):
            solver.set_root_feasibility_jump_restarts(passes)


@pytest.mark.parametrize("iterations", (0, 10000))
def test_root_lp_rounding_limit_keeps_the_optimum(iterations: int) -> None:
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_root_lp_rounding_iter_limit(iterations)
    solver.load(mipx.read_mps(str(data_path("cli_features.mps"))))
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(-22.0)


@pytest.mark.parametrize("enabled", (True, False))
def test_pre_root_feasibility_jump_can_be_toggled(enabled: bool) -> None:
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_pre_root_feasibility_jump_enabled(enabled)
    solver.set_pre_root_feasibility_jump_fresh_retries(2 if enabled else 0)
    solver.set_pre_root_feasibility_jump_fresh_work(512)
    solver.set_pre_root_feasibility_jump_objective_work(256 if enabled else 0)
    solver.load(mipx.read_mps(str(data_path("cli_features.mps"))))
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(-22.0)


@pytest.mark.parametrize(
    "setting", ("set_root_cut_propagation_enabled", "set_root_inactive_cut_propagation_enabled")
)
def test_root_cut_propagation_can_be_enabled(tmp_path: Path, setting: str) -> None:
    path = tmp_path / "root_cut.lp"
    path.write_text(
        "Minimize\n obj: x\nSubject To\n r1: x + y >= 1\n r2: x - y >= 0\n"
        "Binary\n x y\nEnd\n"
    )
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_presolve(False)
    getattr(solver, setting)(True)
    solver.load(mipx.read_lp(str(path)))
    for visits in (0, 1):
        solver.set_root_cut_propagation_row_budget(visits)
        result = solver.solve()
        assert result.status == mipx.Status.Optimal
        assert result.objective == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Root cut propagation row budget"):
        solver.set_root_cut_propagation_row_budget(-1)


def test_tree_cut_propagation_can_be_enabled(tmp_path: Path) -> None:
    path = tmp_path / "tree_cut.lp"
    path.write_text(
        "Minimize\n obj: 100 s + 0.75 b - y + 0.25 z\nSubject To\n"
        " a: 3 s - 4 b >= -1\n bside: s + 4 b >= 1\n"
        " cap: 2 y - 4 b <= 1\n wake: y + z >= 1\nBinary\n b y\nEnd\n"
    )
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_presolve(False)
    solver.set_tree_cuts_enabled(True)
    solver.set_tree_cut_propagation_enabled(True)
    solver.set_propagation_scheduler_enabled(True)
    solver.load(mipx.read_lp(str(path)))
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(99.75)


def test_mip_solver_accepts_root_flow_cover_setting(tmp_path: Path) -> None:
    path = tmp_path / "flow_cover.lp"
    path.write_text(
        "Minimize\n obj: x + n + p\nSubject To\n balance: y - n + p = 16\n"
        " link: y - 753 x <= 0\nBinary\n x\nEnd\n"
    )
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_presolve(False)
    solver.set_root_flow_cover_enabled(True)
    solver.load(mipx.read_lp(str(path)))
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(1.0)


def test_mip_solver_accepts_root_aggregate_cut_setting(tmp_path: Path) -> None:
    path = tmp_path / "aggregate.lp"
    path.write_text(
        "Minimize\n obj: y\nSubject To\n link: x - 4 y <= 1\n"
        " demand: x + z >= 3\nBounds\n x free\n z = 0\nBinary\n y\nEnd\n"
    )
    solver = mipx.MipSolver()
    solver.set_verbose(False)
    solver.set_presolve(False)
    solver.set_root_aggregate_cuts(True)
    solver.load(mipx.read_lp(str(path)))
    result = solver.solve()
    assert result.status == mipx.Status.Optimal
    assert result.objective == pytest.approx(1.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: mipx.read_mps(str(data_path("lp_format.lp"))),
        lambda: mipx.read_model(str(data_path("lp_format.lp")), format=mipx.ModelFormat.Mps),
        lambda: mipx.read_model(str(data_path("malformed.mps"))),
        lambda: mipx.read_lp(str(data_path("tiny.mps"))),
        lambda: mipx.solve_mps(str(data_path("malformed.mps"))),
    ],
)
def test_wrong_format_input_raises_model_format_error(call: Callable[[], object]) -> None:
    with pytest.raises(mipx.ModelFormatError) as excinfo:
        call()
    # The C++ message, which names the file, survives the translation.
    assert "Cannot read '" in str(excinfo.value)
    assert issubclass(mipx.ModelFormatError, ValueError)


def test_malformed_lp_bounds_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad_bounds.lp"
    path.write_text("Minimize\n obj: x\nSubject To\n c1: x >= 0\nBounds\n x =~ 3\nEnd\n")
    with pytest.raises(mipx.ModelFormatError, match="line 6"):
        mipx.read_lp(str(path))


def test_missing_file_stays_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        mipx.read_model(str(data_path("does_not_exist.mps")))
