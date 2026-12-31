"""run_mip_profile.py's report reads the samples and sorts them by stage and phase (#888)."""

from __future__ import annotations

import array
import json
import sys
import time
from collections import Counter
from typing import TYPE_CHECKING

import mip_profile_report as report
import pytest
import run_highs_panel as panel
import run_mip_profile as runner
from highs_panel_report import ARMS
from mip_profile_samples import Frame, Symbols, parse_atos, read_profile, stacks

if TYPE_CHECKING:
    from pathlib import Path

SOLVER = "/build/mipx-solve"
SYSTEM = "/usr/lib/system/libsystem_malloc.dylib"

SIMPLEX = """\
void DualSimplexSolver::refactorize() {
    work();
    lapWork(ActualWorkStats::Rebuild);
}

LpResult DualSimplexSolver::solveFromCurrentBasis(const Deadline& deadline) {
    const auto price = [&](int row) {
        work();
        lapWork(ActualWorkStats::RowPrice);
        more();
    };
    price(0);
    lapWork(ActualWorkStats::Pricing);
    rest();
}

Flow DualSimplexSolver::Pass::solveRow() {
    lapWork(ActualWorkStats::RowSolve);
    return rest();
}

Flow DualSimplexSolver::Pass::iterate() {
    rest();
    solveRow();
    if (const Flow flow = refactorize(); flow != Flow::Go) {
        return flow;
    }
    return Flow::Go;
}
"""

LAPS = {"dual_simplex.cpp": report.LapLines(SIMPLEX)}

MIPX_MIP = "mipx::MipSolver::solveMinimizationOnce(mipx::Deadline const&)"
MIPX_NODE = "mipx::MipSolver::processNode(mipx::Node&)"
MIPX_LP = "mipx::DualSimplexSolver::solve(mipx::Deadline const&)"
MIPX_CUTS = "mipx::MipSolver::runCuttingPlanes(mipx::DualSimplexSolver&)"
MIPX_SUB = "mipx::solveSubMip(mipx::LpProblem const&)"
HIGHS_MIP = "HighsMipSolver::run()"
HIGHS_LP = "HighsLpRelaxation::resolveLp(HighsDomain*)"


def stack(*outermost_first: str) -> list[Frame]:
    return [Frame(name) for name in reversed(outermost_first)]


def test_read_profile_reads_samples_and_sorts_images(tmp_path: Path) -> None:
    words = array.array("Q", [2, 0, 0, 0x50, 0x10, 0x20, 1, 70, 30, 0x60, 0x11])
    (tmp_path / "mipx.samples").write_bytes(words.tobytes())
    (tmp_path / "mipx.images").write_text("0x2000 /b/with space\n0x1000 /a\n")
    profile = read_profile(tmp_path / "mipx")
    assert profile.images == [(0x1000, "/a"), (0x2000, "/b/with space")]
    assert [s.stack for s in profile.samples] == [[0x10, -0x50, 0x20], [0x11, -0x60]]
    assert (profile.samples[1].instructions, profile.samples[1].cycles) == (70, 30)


def test_parse_atos_keeps_inlined_frames_and_unknown_addresses() -> None:
    text = (
        "mipx::f(int) (in mipx-solve) (dual_simplex.cpp:12)\n"
        "mipx::g(std::__1::span<int>) const (in mipx-solve) (lu.cpp:7)\n"
        "\n"
        "main (in mipx-solve) + 40\n"
        "\n"
        "0x0000000100000999\n"
    )
    assert parse_atos(text) == [
        [
            Frame("mipx::f(int)", "dual_simplex.cpp", 12),
            Frame("mipx::g(std::__1::span<int>) const", "lu.cpp", 7),
        ],
        [Frame("main")],
        [Frame("0x0000000100000999")],
    ]


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        (0x200, ["leaf", "caller", "outer"]),  # a leaf with no frame of its own
        (0x300, ["leaf", "outer"]),  # the link register holds the frame's caller
        (0x101, ["leaf", "outer"]),  # or an address of the leaf's own
    ],
)
def test_stacks_take_a_frameless_leafs_caller_from_the_link_register(
    tmp_path: Path, link: int, expected: list[str]
) -> None:
    base = 0x1000
    words = array.array("Q", [2, 0, 0, base + link, base + 0x100, base + 0x300])
    (tmp_path / "p.samples").write_bytes(words.tobytes())
    (tmp_path / "p.images").write_text(f"{base:#x} {SOLVER}\n")
    known = {
        (SOLVER, 0x100): [Frame("leaf")],
        (SOLVER, 0x1FF): [Frame("caller")],
        (SOLVER, 0x2FF): [Frame("outer")],
    }
    found = stacks(read_profile(tmp_path / "p"), Symbols(("mipx-solve",), known))
    assert [frame.name for frame in found[0]] == expected


def test_a_system_library_is_one_frame_by_its_file_name() -> None:
    symbols = Symbols(("mipx-solve",))
    symbols.load([(SYSTEM, 0x10)])
    assert symbols.known[SYSTEM, 0x10] == [Frame("libsystem_malloc.dylib")]


@pytest.mark.parametrize(
    ("line", "phase"),
    [(2, "Rebuild"), (8, "RowPrice"), (10, None), (12, "Pricing"), (14, None), (5, None)],
)
def test_a_line_has_the_phase_of_the_next_mark_in_its_block(line: int, phase: str | None) -> None:
    assert report.LapLines(SIMPLEX).phase(line) == phase


@pytest.mark.parametrize(("line", "phase"), [(23, "RowSolve"), (24, "Rebuild"), (25, None)])
def test_a_line_past_the_last_mark_has_the_phase_of_the_next_call(
    line: int, phase: str | None
) -> None:
    laps = report.LapLines(SIMPLEX)
    assert laps.phase(19) is None  # solveRow's return: its caller decides
    assert laps.phase(line) == phase


def test_every_mark_in_the_solver_has_a_phase() -> None:
    marks = [name for file in report.simplex_laps().values() for _, name in file.laps]
    assert len(marks) > 20
    assert set(marks) <= set(report.LAP_PHASE)
    assert set(report.LAP_PHASE.values()) <= set(report.PHASES)


@pytest.mark.parametrize(
    ("arm", "frames", "expected"),
    [
        ("mipx", (MIPX_MIP, MIPX_LP), "root LP"),
        ("mipx", (MIPX_MIP, MIPX_NODE, MIPX_LP), "node LP"),
        ("mipx", (MIPX_MIP, MIPX_NODE), "nodes"),
        ("mipx", (MIPX_MIP, MIPX_CUTS, MIPX_LP), "cut LPs"),
        ("mipx", (MIPX_MIP, MIPX_CUTS), "separation"),
        ("mipx", (MIPX_MIP, MIPX_NODE, "mipx::ReliabilityBranching::f()", MIPX_LP), None),
        ("mipx", (MIPX_MIP, MIPX_SUB, MIPX_MIP, MIPX_NODE, MIPX_LP), "node LP"),
        ("mipx", (MIPX_MIP, MIPX_SUB), "other heuristics"),
        ("mipx", ("main",), "other"),
        ("highs", (HIGHS_MIP, HIGHS_LP), "root LP"),
        ("highs", (HIGHS_MIP, "HighsSearch::dive()", HIGHS_LP), "node LP"),
        ("highs", (HIGHS_MIP, "HighsSeparation::separate(HighsDomain&)", HIGHS_LP), "cut LPs"),
        ("highs", (HIGHS_MIP, "HighsSearch::dive()"), "nodes"),
    ],
)
def test_stage(arm: str, frames: tuple[str, ...], expected: str | None) -> None:
    assert report.stage(arm, stack(*frames)) == (expected or "strong branching")


def test_sub_mips_are_told_from_restarts_and_lambdas() -> None:
    assert report.sub_mip("mipx", stack(MIPX_MIP, MIPX_SUB, MIPX_MIP, MIPX_NODE))
    assert not report.sub_mip("mipx", stack(MIPX_MIP, MIPX_MIP, MIPX_NODE))
    assert report.sub_mip("highs", stack(HIGHS_MIP, "HighsPrimalHeuristics::RINS()", HIGHS_MIP))
    inner = "HighsMipSolver::run()::$_0::operator()(bool) const"
    assert not report.sub_mip("highs", stack(HIGHS_MIP, inner))


def test_lp_phase_of_each_solver() -> None:
    laps = LAPS

    def mipx(*frames: Frame) -> str | None:
        return report.lp_phase("mipx", list(frames), laps)

    solve = Frame(MIPX_LP, "dual_simplex.cpp", 12)
    lu = Frame("mipx::SparseLU::btran(int)", "sparse_lu.cpp", 3)
    assert mipx(solve) == "pricing"
    assert mipx(lu, Frame(MIPX_LP, "dual_simplex.cpp", 8)) == "PRICE"
    assert mipx(lu) == "other LP"
    assert mipx(Frame("mipx::SparseLU::factorize(int)"), solve) == "refactor"
    assert mipx(Frame("mipx::DualSimplexSolver::makeBasisMatrix()"), solve) == "set-up"
    assert mipx(Frame(MIPX_NODE)) is None


@pytest.mark.parametrize(
    ("frames", "expected"),
    [
        (("HEkkDual::updateFtranDSE(HVectorBase*)", "HFactor::ftranU()"), "edge weights"),
        (("HEkkDual::updateFtran()", "HSimplexNla::ftran()", "HFactor::ftranL()"), "FTRAN"),
        (("HEkkDual::chooseRow()", "HEkk::unitBtran()", "HSimplexNla::btran()"), "BTRAN"),
        (("HEkkDual::chooseRow()",), "pricing"),
        (("HEkk::tableauRowPrice()", "HighsSparseMatrix::priceByRow(bool)"), "PRICE"),
        # What mipx's Rebuild mark covers: the factors, and x and the duals anew.
        (("HEkkDual::rebuild()", "HEkk::computeFactor()", "HFactor::build()"), "refactor"),
        (("HEkk::computeDual()", "HEkk::fullBtran()", "HSimplexNla::btran()"), "refactor"),
        (("HEkk::computeDual()", "HighsSparseMatrix::priceByColumn(bool)"), "refactor"),
        (("HEkk::computePrimal()", "HSimplexNla::ftran()"), "refactor"),
        (("HEkkPrimal::rebuild()", "HEkk::computeDual()", "HSimplexNla::btran()"), "refactor"),
        (
            ("HEkk::computeDualSteepestEdgeWeight(int)", "HSimplexNla::btranInScaledSpace()"),
            "edge weights",
        ),
        (("HEkkDual::iterateTasks()",), "other LP"),
    ],
)
def test_lp_phase_of_highs(frames: tuple[str, ...], expected: str) -> None:
    laps = LAPS
    assert report.lp_phase("highs", stack(HIGHS_LP, "HEkk::solve(bool)", *frames), laps) == expected


def test_a_tableau_row_for_a_cut_is_no_phase_of_either_solver() -> None:
    laps = LAPS
    highs = stack("HighsTableauSeparator::separateLpSolution()", "HSimplexNla::btran(HVector&)")
    assert report.lp_phase("highs", highs, laps) == "other LP"
    mipx = stack("mipx::GomorySeparator::separate()", "mipx::SparseLU::btran(int)")
    assert report.lp_phase("mipx", mipx, laps) == "other LP"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mipx::SparseLU::ftran(std::__1::span<int>, f(*)(int)) const", "SparseLU::ftran"),
        ("void mipx::g<std::__1::vector<int>>(int)", "g"),
        ("mipx::A::b(int)::$_3::operator()(int) const::'lambda'(int)", "A::b"),
        ("mipx::(anonymous namespace)::rowViolation(int)", "rowViolation"),
        ("HighsCDouble::operator<(HighsCDouble const&) const", "HighsCDouble::operator"),
        ("HighsCDouble::operator double() const", "HighsCDouble::operatordouble"),
        ("_ZZN4mipx8SparseLU9factorizeEiRKNS_12SparseMatrixEENK3$_0clEi", "SparseLU::factorize"),
        ("main", "main"),
    ],
)
def test_short_name(name: str, expected: str) -> None:
    assert report.short_name(Frame(name)) == expected


def test_own_function_passes_over_the_library_and_folded_code() -> None:
    frames = stack("mipx::f(int)", "void std::__1::sort<int*>(int*)", "<deduplicated_symbol>")
    assert report.own_function(frames) == "f"


@pytest.mark.parametrize(
    ("name", "library"),
    [
        ("std::__1::optional<int> mipx::f<double>(double)", False),
        ("std::__1::vector<mipx::A, std::__1::allocator<mipx::A>> mipx::g<3>()", False),
        ("mipx::f(std::__1::span<int>)", False),
        ("void std::__1::sort<int*>(int*)", True),
        ("std::__1::vector<int>::push_back[abi:ne200100](int const&)", True),
        ("decltype(std::declval<F>()()) std::__1::__invoke<F>(F&&)", True),
        ("libsystem_malloc.dylib", True),
        ("", True),
    ],
)
def test_a_library_function_is_one_whose_own_name_is(name: str, library: bool) -> None:
    assert report.in_library(Frame(name)) == library


def test_function_table_has_the_mean_over_all_cells_and_the_highest() -> None:
    def cell(samples: int, f: int) -> dict[str, report.Split]:
        counts = Counter({"f": f}) if f else Counter()
        return {"mipx": report.Split(all_cycles=samples, functions=counts)}

    cells = {"a": cell(100, 10), "b": cell(200, 100), "c": cell(50, 0)}
    assert report.function_table("mipx", cells, "functions", 5)[2] == "| `f` | 20.0 | 50.0 | b |"


def test_a_solve_with_few_samples_stays_out_of_the_means() -> None:
    long = {"mipx": report.Split(samples=100), "highs": report.Split(samples=500)}
    short = {"mipx": report.Split(samples=99), "highs": report.Split(samples=500)}
    assert report.enough({"long": long, "short": short}) == {"long": long}


def write_run(prefix: Path, image: str, cycles: list[int], wall: float) -> None:
    """A solve's files, as profile_sampler.c and run_highs_panel.py write them."""
    words = [word for c in cycles for word in (1, 2 * c, c, 0x1010, 0x1010)]
    prefix.with_suffix(".samples").write_bytes(array.array("Q", words).tobytes())
    prefix.with_suffix(".images").write_text(f"0x1000 {image}\n")
    prefix.with_suffix(".json").write_text(json.dumps({"code": 0, "wall": wall}))
    prefix.with_suffix(".log").write_text("")


def write_results(out: Path, cells: dict[str, list[int]]) -> None:
    manifest = {
        "commit": "abc",
        "highs_version": "HiGHS version 1.16.1 Githash n/a",
        "machine": "a Mac",
        "time_limit": 1.0,
        "jobs": 2,
        "started": "now",
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    for cell, cycles in cells.items():
        (out / cell).mkdir()
        for arm in ARMS:
            write_run(out / cell / arm, SYSTEM, cycles, 0.5)
    sources = {name: panel.digest(report.REPO / name) for name in report.SIMPLEX}
    runner.record_sources(out, sources, time.time())


def test_split_weights_a_sample_by_its_cycles(tmp_path: Path) -> None:
    words = []
    for cycles, pc in ((0, 0x110), (900, 0x110), (100, 0x210), (200, 0x210)):
        words += [1, 3 * cycles, cycles, 0x1000 + pc, 0x1000 + pc]
    (tmp_path / "mipx.samples").write_bytes(array.array("Q", words).tobytes())
    (tmp_path / "mipx.images").write_text(f"0x1000 {SOLVER}\n")
    node = [Frame(MIPX_NODE), Frame(MIPX_MIP)]
    known = {
        (SOLVER, 0x110): [Frame("mipx::SparseLU::btran()"), Frame(MIPX_LP), *node],
        (SOLVER, 0x10F): [Frame("mipx::SparseLU::btran()"), Frame(MIPX_LP), *node],
        (SOLVER, 0x210): node,
        (SOLVER, 0x20F): node,
    }
    symbols = Symbols(("mipx-solve",), known)
    solve = report.split("mipx", tmp_path / "mipx", symbols, LAPS)
    assert (solve.samples, solve.all_cycles) == (4, 1200)
    assert solve.stages == {"node LP": 900, "nodes": 300}
    assert solve.kernels == {"triangular solves": 900}
    assert solve.functions == {"SparseLU::btran": 900, "MipSolver::processNode": 300}
    assert solve.with_callees["MipSolver::processNode"] == 1200
    assert report.share({"mipx": solve}, "stages", "nodes") == {"mipx": 25.0}
    # The first of the two "nodes" samples follows another stage.
    assert solve.cycles == {"node LP": 900, "nodes": 200}


def test_report_of_a_results_folder(tmp_path: Path) -> None:
    write_results(tmp_path, {"long-orig": [0, *[10] * 120], "killed-orig": [0, 10]})
    (tmp_path / "killed-orig/highs.images").unlink()
    text = report.write_report(tmp_path)
    assert (tmp_path / "profile.md").read_text() == text
    assert "left out: killed-orig" in text
    row = next(line for line in text.splitlines() if line.startswith("| **mean**"))
    assert row.split(" | ")[-1] == "100.0 / 100.0 |"


@pytest.mark.parametrize("cycles", [[0, 10], [0], []])
def test_report_of_solves_too_short_for_a_mean(tmp_path: Path, cycles: list[int]) -> None:
    write_results(tmp_path, {"short-orig": cycles})
    text = report.write_report(tmp_path)
    row = next(line for line in text.splitlines() if line.startswith("| **mean**"))
    assert row.split(" | ")[-1] == "- / - |"


def test_report_refuses_code_that_changed_since(tmp_path: Path) -> None:
    write_results(tmp_path, {"a-orig": [0, 10]})
    solver = tmp_path / "mipx-solve"
    solver.write_text("profiled")
    (tmp_path / "a-orig/mipx.images").write_text(f"0x1000 {solver}\n0x9000 {SYSTEM}\n")
    assert report.solver_images(tmp_path) == {str(solver)}
    runner.record_sources(tmp_path, {}, solver.stat().st_mtime - 1)  # built while it ran
    with pytest.raises(SystemExit, match="not what was profiled"):
        report.check_sources(tmp_path)
    runner.record_sources(tmp_path, {}, time.time())
    report.check_sources(tmp_path)
    solver.write_text("built again")
    with pytest.raises(SystemExit, match="not what was profiled"):
        report.write_report(tmp_path)
    (tmp_path / "sources.json").unlink()
    with pytest.raises(SystemExit, match="missing"):
        report.write_report(tmp_path)


def test_each_solver_gets_its_own_variables_and_the_inherited_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INHERITED", "kept")
    solver = tmp_path / "solver.py"
    code = "import os; print(os.environ['INHERITED'], os.environ['MIPX_PROFILE'])"
    solver.write_text(f"#!{sys.executable}\n{code}\n")
    solver.chmod(0o755)

    def env(folder: Path, arm: str) -> dict[str, str]:
        return {"MIPX_PROFILE": f"{folder.name}/{arm}"}

    binaries = dict.fromkeys(ARMS, solver)
    panel.run_cells([("a-orig", ARMS)], binaries, tmp_path, 20.0, 2, env)
    for arm in ARMS:
        log = (tmp_path / "a-orig" / f"{arm}.log").read_text()
        assert log.split()[1:] == ["kept", f"a-orig/{arm}"]


def test_a_run_into_an_old_results_folder_leaves_its_record(tmp_path: Path) -> None:
    (tmp_path / "sources.json").write_text("{}")
    args = ["--mipx", "a", "--highs", "b", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="exists"):
        runner.run(runner.parse_args(args))
    assert (tmp_path / "sources.json").read_text() == "{}"
