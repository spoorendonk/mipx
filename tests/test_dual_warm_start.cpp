// Warm starts of the dual simplex from given bases (#634). Each case loads a
// Netlib LP, presolves it with PresolveOptions' defaults, as
// mipx-dual-start-bench does, and starts the solve from a basis the bench
// wrote with --write-starts (tests/data/dual_start/, its header gives the
// format). A start only changes the path, so the warm solve must reach the
// cold optimum.

#include "mipx/dual_simplex.h"
#include "mipx/io.h"
#include "mipx/presolve.h"
#include "test_paths.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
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
