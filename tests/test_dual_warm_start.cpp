// Warm starts of the dual simplex from given bases (#634). Each case loads a
// Netlib LP, presolves it with PresolveOptions' defaults, as
// mipx-dual-start-bench does, and starts the solve from a basis the bench
// wrote with --write-starts (tests/data/dual_start/, its header gives the
// format). A start only changes the path, so the warm solve must reach the
// cold optimum. The last two cases build a small LP whose start the
// model's units refute though it is optimal within the tolerances (#645).

#include "mipx/dual_simplex.h"
#include "mipx/io.h"
#include "mipx/presolve.h"
#include "test_paths.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

using namespace mipx;
namespace fs = std::filesystem;
using mipx::test::testDataDir;

namespace {

/// Reads a basis written by mipx-dual-start-bench --write-starts, or an empty
/// one when the file does not match an LP of `n` columns and `m` rows.
std::vector<BasisStatus> readStart(const std::string& path, Index n, Index m) {
    std::ifstream in(path);
    Index cols = -1;
    Index rows = -1;
    in >> cols >> rows;
    if (!in || cols != n || rows != m) {
        return {};
    }
    std::vector<BasisStatus> basis;
    basis.reserve(static_cast<std::size_t>(n + m));
    char letter = 0;
    while (in >> letter) {
        switch (letter) {
            case 'B':
                basis.push_back(BasisStatus::Basic);
                break;
            case 'L':
                basis.push_back(BasisStatus::AtLower);
                break;
            case 'U':
                basis.push_back(BasisStatus::AtUpper);
                break;
            case 'X':
                basis.push_back(BasisStatus::Fixed);
                break;
            case 'F':
                basis.push_back(BasisStatus::Free);
                break;
            default:
                return {};
        }
    }
    if (static_cast<Index>(basis.size()) != n + m) {
        return {};
    }
    return basis;
}

struct WarmCase {
    const char* instance;
    const char* start;
    Real optimum;  // netlib.solu
};

void checkWarmStart(const WarmCase& tc) {
    const std::string path = testDataDir() + "/netlib/" + tc.instance + ".mps.gz";
    if (!fs::exists(path)) {
        SKIP(std::string("Netlib instance missing: ") + tc.instance);
    }
    Presolver presolver;
    const LpProblem lp = presolver.presolve(readMps(path));
    REQUIRE_FALSE(presolver.isInfeasible());

    const auto start =
        readStart(testDataDir() + "/dual_start/" + tc.start, lp.num_cols, lp.num_rows);
    // An empty start means presolve no longer gives the LP the start was
    // written for: write it again from the bench.
    REQUIRE(static_cast<Index>(start.size()) == lp.num_cols + lp.num_rows);
    REQUIRE(std::count(start.begin(), start.end(), BasisStatus::Basic) == lp.num_rows);

    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions opts = solver.getOptions();
    opts.max_solve_seconds = 30.0;
    solver.setOptions(opts);
    solver.load(lp);
    solver.setBasis(start);
    const LpResult result = solver.solve();

    INFO("instance=" << tc.instance << " start=" << tc.start
                     << " iterations=" << result.iterations);
    REQUIRE(result.status == Status::Optimal);
    // The solver adds the presolved LP's offset, so this is the model's.
    CHECK(std::abs(result.objective - tc.optimum) / std::max<Real>(1.0, std::abs(tc.optimum)) <
          1e-6);
}

}  // namespace

TEST_CASE("DualSimplex: warm start from a perturbed-dual basis reaches maros-r7's optimum",
          "[dual_simplex][warm_start][netlib][regression]") {
    // Reported Unbounded after 68 iterations (#634).
    checkWarmStart({"maros-r7", "maros-r7_sigma0.0001_seed2.bas", 1.4971851665e+06});
}

TEST_CASE("DualSimplex: warm start from a perturbed-dual basis reaches scsd8's optimum",
          "[dual_simplex][warm_start][netlib][regression]") {
    // Ran to the time limit after 24 iterations (#634).
    checkWarmStart({"scsd8", "scsd8_sigma0.01_seed2.bas", 9.0499999993e+02});
}

namespace {

// min -1e-8 x0 + x1  s.t.  4 x1 >= 4,  x0 / 4 <= 5e5,  x0 in [0, 1e6], x1 in [0, 10],
// and the start with x1 basic, x0 at its lower bound and the second row's
// logical basic. Its reduced cost on x0 is -1e-8, inside the dual tolerance,
// so the start is optimal to the solver, but the duality gap it leaves in the
// model's units, 1e-8 times x0's range, is 0.01 (pilot87's own optimal basis
// fails the check the same way, #645). The optimum is 0.99, at x0 = 1e6.
// The coefficients are not 1, so the solver scales the LP, as it did pilot87,
// and the refuted optimum goes through solve()'s unscaled clean-up.
LpProblem nearlyOptimalStartLp() {
    LpProblem lp;
    lp.name = "nearly_optimal_start";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1e-8, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1e6, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {4.0, -kInf};
    lp.row_upper = {kInf, 5e5};
    lp.matrix = SparseMatrix(2, 2, {4.0, 0.25}, {1, 0}, {0, 1, 2});
    return lp;
}

struct StartRun {
    LpResult result;
    bool scaled = false;
};

// The final dual tolerance (on by default, #685) would price x0 in during the
// warm pass itself, so the verdict tests turn it off: they are about what is
// done with a start optimal to 1e-7.
StartRun solveFromNearlyOptimalStart(bool warm_verdict_as_cold,
                                     std::optional<Real> final_dual_tolerance = 0.0) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions opts = solver.getOptions();
    opts.warm_verdict_as_cold = warm_verdict_as_cold;
    if (final_dual_tolerance) {
        opts.final_dual_tolerance = *final_dual_tolerance;
    }
    solver.setOptions(opts);
    solver.load(nearlyOptimalStartLp());
    const std::vector<BasisStatus> start{BasisStatus::AtLower, BasisStatus::Basic,
                                         BasisStatus::AtLower, BasisStatus::Basic};
    solver.setBasis(start);
    StartRun run;
    run.result = solver.solve();
    run.scaled = solver.isScaled();
    return run;
}

}  // namespace

TEST_CASE("DualSimplex: a warm optimum the model's units refute is solved again cold",
          "[dual_simplex][warm_start]") {
    // The default (#249): the gap fails the check, so the solve starts again
    // from the slack basis, which puts x0 at the bound its cost asks for.
    const auto [result, scaled] = solveFromNearlyOptimalStart(false);
    CHECK(scaled);
    REQUIRE(result.status == Status::Optimal);
    CHECK(std::abs(result.objective - 0.99) < 1e-9);
}

TEST_CASE("DualSimplex: warm_verdict_as_cold keeps a warm optimum as a cold one is kept",
          "[dual_simplex][warm_start]") {
    // The start is returned as it stands, optimal within the dual tolerance,
    // as a cold solve ending on it would be (#645).
    const auto [result, scaled] = solveFromNearlyOptimalStart(true);
    CHECK(scaled);
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.iterations == 0);
    CHECK(std::abs(result.objective - 1.0) < 1e-9);
}

TEST_CASE("DualSimplex: warm_repair_refuted repairs a refuted warm optimum from its basis (#1129)",
          "[dual_simplex][warm_start]") {
    // The gap fails the check. With the final dual tolerance off, as in the
    // tree, the repair turns it on for its own pass, prices x0 in and passes
    // the check, so no cold start runs. Without the option one does.
    for (const bool repair : {false, true}) {
        INFO(repair);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.final_dual_tolerance = 0.0;
        opts.warm_repair_refuted = repair;
        solver.setOptions(opts);
        solver.load(nearlyOptimalStartLp());
        REQUIRE(solver.isScaled());
        const std::vector<BasisStatus> start{BasisStatus::AtLower, BasisStatus::Basic,
                                             BasisStatus::AtLower, BasisStatus::Basic};
        solver.setBasis(start);
        const LpResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(std::abs(result.objective - 0.99) < 1e-9);
        CHECK(solver.checkedOptimalObjective().has_value());
        CHECK(solver.basisStartStats().reach_only_cleanup == repair);
        CHECK(solver.basisStartStats().cold_fallback == !repair);
        CHECK(solver.getOptions().final_dual_tolerance == 0.0);
    }
}

TEST_CASE("DualSimplex: warm_repair_refuted repairs a point that misses a row (#1129)",
          "[dual_simplex][warm_start]") {
    // min x0 + x1  s.t.  1e4 x0 >= 5e-6,  x1 >= 1. At x0 = 0 the first row is
    // missed by 5e-6, which its scale factor of about 0.01 puts under the
    // scaled tolerance, so the start is optimal to the solver and fails the
    // check. The repair enters x0 from there; without it a cold start runs.
    LpProblem lp;
    lp.name = "missed_row_start";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {5e-6, 1.0};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 2, {1e4, 1.0}, {0, 1}, {0, 1, 2});
    for (const bool repair : {false, true}) {
        INFO(repair);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.final_dual_tolerance = 0.0;
        opts.final_primal_tolerance = 0.0;
        opts.warm_repair_refuted = repair;
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.isScaled());
        const std::vector<BasisStatus> start{BasisStatus::AtLower, BasisStatus::Basic,
                                             BasisStatus::Basic, BasisStatus::AtLower};
        solver.setBasis(start);
        const LpResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(1e4 * solver.getPrimalValues()[0] >= 5e-6 - 1.1e-7);
        CHECK(solver.basisStartStats().reach_only_cleanup == repair);
        CHECK(solver.basisStartStats().cold_fallback == !repair);
    }
}

TEST_CASE("DualSimplex: the default final dual tolerance prices in a start's 1e-8 column",
          "[dual_simplex][warm_start][final_dual_tol]") {
    // With the defaults' final dual tolerance (#685), x0's -1e-8 enters in the
    // warm pass, and the optimum is reached also under warm_verdict_as_cold.
    for (const bool as_cold : {false, true}) {
        INFO(as_cold);
        const auto [result, scaled] = solveFromNearlyOptimalStart(as_cold, std::nullopt);
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.iterations >= 1);
        CHECK(std::abs(result.objective - 0.99) < 1e-9);
    }
}
