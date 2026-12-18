"""run_mip_profile.py's report reads the samples and sorts them by stage and phase (#888)."""

from __future__ import annotations

import array
from collections import Counter
from typing import TYPE_CHECKING

import mip_profile_report as report
import pytest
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
"""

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


def test_every_mark_in_the_solver_has_a_phase() -> None:
    laps = report.LapLines((report.REPO / "src/lp/dual_simplex.cpp").read_text())
    assert len(laps.laps) > 20
    assert {name for _, name in laps.laps} <= set(report.LAP_PHASE)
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
    laps = report.LapLines(SIMPLEX)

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
    dse = stack(
        "HEkkDual::iterate()", "HEkkDual::updateFtranDSE(HVectorBase*)", "HFactor::ftranU()"
    )
    assert report.lp_phase("highs", dse, laps) == "edge weights"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mipx::SparseLU::ftran(std::__1::span<int>, f(*)(int)) const", "SparseLU::ftran"),
        ("void mipx::g<std::__1::vector<int>>(int)", "g"),
        ("mipx::A::b(int)::$_3::operator()(int) const::'lambda'(int)", "A::b"),
        ("mipx::(anonymous namespace)::rowViolation(int)", "rowViolation"),
        ("HighsCDouble::operator<(HighsCDouble const&) const", "HighsCDouble::operator"),
        ("HighsCDouble::operator double() const", "HighsCDouble::operatordouble"),
        ("_ZZN4mipx8SparseLU9detectBTFEiRKNS_12SparseMatrixEENK3$_0clEi", "SparseLU::detectBTF"),
        ("main", "main"),
    ],
)
def test_short_name(name: str, expected: str) -> None:
    assert report.short_name(Frame(name)) == expected


def test_own_function_passes_over_the_library_and_folded_code() -> None:
    frames = stack("mipx::f(int)", "void std::__1::sort<int*>(int*)", "<deduplicated_symbol>")
    assert report.own_function(frames) == "f"


def test_function_table_has_the_mean_over_all_cells_and_the_highest() -> None:
    def cell(samples: int, f: int) -> dict[str, report.Split]:
        counts = Counter({"f": f}) if f else Counter()
        return {"mipx": report.Split(samples=samples, functions=counts)}

    cells = {"a": cell(100, 10), "b": cell(200, 100), "c": cell(50, 0)}
    assert report.function_table("mipx", cells, "functions", 5)[2] == "| `f` | 20.0 | 50.0 | b |"


def test_a_solve_with_few_samples_stays_out_of_the_means() -> None:
    long = {"mipx": report.Split(samples=100), "highs": report.Split(samples=500)}
    short = {"mipx": report.Split(samples=99), "highs": report.Split(samples=500)}
    assert report.enough({"long": long, "short": short}) == {"long": long}
