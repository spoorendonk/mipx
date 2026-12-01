// The triangular crash basis (#614): its row sets, the dual feasibility of the
// basis it makes, and that a solve from it ends as one from the slack basis.

#include "lp/triangular_crash.h"
#include "mipx/dual_simplex.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using mipx::test::validityInt;

namespace {

std::size_t setSize(const SparseMatrix& a, TriangularCrash mode) {
    std::uint64_t visited = 0;
    return detail::triangularCrashRows(a, mode, visited).size();
}

// Rows of small integers, so ties and degenerate vertices are common.
struct Shape {
    bool dual_feasible_slack = false;  // every cost has the bound its sign asks for
    bool feasible = true;              // the row sides hold at a point in the box
};

LpProblem randomLp(std::mt19937& rng, Shape shape) {
    LpProblem lp;
    lp.num_rows = validityInt(rng, 1, 14);
    lp.num_cols = validityInt(rng, 2, 24);
    std::vector<Real> point;
    for (Index j = 0; j < lp.num_cols; ++j) {
        const int kind = validityInt(rng, 0, 9);
        Real lo = validityInt(rng, -2, 1);
        Real up = kInf;
        if (kind <= 3) {
            up = lo + validityInt(rng, 0, 4);
        } else if (kind == 4) {
            up = lo + 3.0;
            lo = -kInf;
        } else if (kind == 5) {
            lo = -kInf;
        }
        Real cost = validityInt(rng, -3, 4);
        if (shape.dual_feasible_slack &&
            ((cost > 0.0 && lo == -kInf) || (cost < 0.0 && up == kInf))) {
            cost = lo == -kInf && up == kInf ? 0.0 : -cost;
        }
        lp.obj.push_back(cost);
        lp.col_lower.push_back(lo);
        lp.col_upper.push_back(up);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.push_back("c" + std::to_string(j));
        point.push_back(lo != -kInf ? lo + (up == kInf ? 2.0 : 0.5 * (up - lo))
                                    : (up != kInf ? up - 1.0 : 0.5));
    }
    std::vector<Triplet> triplets;
    for (Index i = 0; i < lp.num_rows; ++i) {
        Real activity = 0.0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (validityInt(rng, 0, 4) != 0) {
                continue;
            }
            const Real v = (validityInt(rng, 0, 1) == 0 ? 1.0 : -1.0) * validityInt(rng, 1, 3);
            triplets.push_back({i, j, v});
            activity += v * point[static_cast<std::size_t>(j)];
        }
        const Real center = shape.feasible ? activity : validityInt(rng, -6, 6);
        const int kind = validityInt(rng, 0, 3);
        lp.row_lower.push_back(kind == 1 ? -kInf : center);
        lp.row_upper.push_back(kind == 2 ? kInf : (kind == 3 ? center + 2.0 : center));
        lp.row_names.push_back("r" + std::to_string(i));
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(triplets));
    return lp;
}

// The structurals' values as the dual simplex's slack basis has them.
std::vector<Real> slackPoint(const LpProblem& lp) {
    std::vector<Real> x;
    for (Index j = 0; j < lp.num_cols; ++j) {
        const Real lo = lp.col_lower[j];
        const Real up = lp.col_upper[j];
        if (lo == -kInf && up == kInf) {
            x.push_back(0.0);
        } else if (lo == -kInf || (lp.obj[j] < 0.0 && up != kInf)) {
            x.push_back(up);
        } else {
            x.push_back(lo);
        }
    }
    return x;
}

Real dualInfeasibility(Real d, Real lo, Real up, bool at_upper) {
    if (lo == up) {
        return 0.0;
    }
    if (lo == -kInf && up == kInf) {
        return std::abs(d);
    }
    return std::max(0.0, at_upper ? d : -d);
}

}  // namespace

TEST_CASE("Triangular crash: rows of the GUB and network sets", "[triangular_crash]") {
    // A transportation LP with a row scaled by 3 and one by -2: a network only
    // after scaling and reflection.
    const SparseMatrix transport(4, 4,
                                 {{0, 0, -2.0},
                                  {0, 1, -2.0},
                                  {1, 2, 1.0},
                                  {1, 3, 1.0},
                                  {2, 0, 1.0},
                                  {2, 2, 1.0},
                                  {3, 1, 3.0},
                                  {3, 3, 3.0}});
    CHECK(setSize(transport, TriangularCrash::Network) == 4);
    CHECK(setSize(transport, TriangularCrash::Gub) == 2);
    CHECK(setSize(transport, TriangularCrash::Off) == 0);

    // An odd cycle of ones needs a reflection no row scale gives.
    const SparseMatrix odd(
        3, 3, {{0, 0, 1.0}, {0, 2, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 1, 1.0}, {2, 2, 1.0}});
    CHECK(setSize(odd, TriangularCrash::Network) == 2);

    // Its directed twin is a network as it stands.
    const SparseMatrix directed(
        3, 3, {{0, 0, 1.0}, {0, 2, -1.0}, {1, 0, -1.0}, {1, 1, 1.0}, {2, 1, -1.0}, {2, 2, 1.0}});
    CHECK(setSize(directed, TriangularCrash::Network) == 3);

    // Two columns that ask for different scales of one row.
    const SparseMatrix generalized(2, 2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, -1.0}, {1, 1, -2.0}});
    CHECK(setSize(generalized, TriangularCrash::Network) == 1);

    // A column in three rows.
    const SparseMatrix three(3, 1, {{0, 0, 1.0}, {1, 0, 1.0}, {2, 0, 1.0}});
    CHECK(setSize(three, TriangularCrash::Network) == 2);
    CHECK(setSize(three, TriangularCrash::Gub) == 1);
}

TEST_CASE("Triangular crash: one row's ratio test flips past a boxed column",
          "[triangular_crash]") {
    // Row: x0 + x1 + x2 >= 5; d = (1, 2, 3); x0 boxed in [0, 2], so the dual
    // step passes it (flipped) and x1 enters at ratio 2.
    LpProblem lp;
    lp.num_rows = 1;
    lp.num_cols = 3;
    lp.obj = {1.0, 2.0, 3.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {2.0, kInf, kInf};
    lp.row_lower = {5.0};
    lp.row_upper = {kInf};
    lp.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});
    const auto crash = detail::triangularCrash(
        {lp.matrix, lp.obj, lp.col_lower, lp.col_upper, lp.row_lower, lp.row_upper},
        std::vector<Real>{0.0, 0.0, 0.0}, TriangularCrash::Gub, {});
    REQUIRE(crash.pivots.size() == 1);
    CHECK(crash.pivots[0].row == 0);
    CHECK(crash.pivots[0].col == 1);
    CHECK_FALSE(crash.pivots[0].at_upper);
    CHECK(crash.col_at_upper[0] == 1);
    CHECK(crash.reduced_cost == std::vector<Real>{-1.0, 0.0, 1.0});
}

TEST_CASE("Triangular crash: the basis is triangular and no less dual feasible",
          "[triangular_crash]") {
    std::mt19937 rng(614);
    int pivots = 0;
    int several = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const LpProblem lp = randomLp(rng, {trial % 2 == 0, trial % 3 != 0});
        const auto x = slackPoint(lp);
        for (const auto mode : {TriangularCrash::Gub, TriangularCrash::Network}) {
            const auto crash = detail::triangularCrash(
                {lp.matrix, lp.obj, lp.col_lower, lp.col_upper, lp.row_lower, lp.row_upper}, x,
                mode, {});
            INFO("trial " << trial << " mode " << static_cast<int>(mode));
            pivots += static_cast<int>(crash.pivots.size());
            several += crash.pivots.size() > 1 ? 1 : 0;
            REQUIRE(static_cast<Index>(crash.pivots.size()) <= crash.infeasible_rows);

            std::vector<char> basic(static_cast<std::size_t>(lp.num_cols), 0);
            std::vector<Real> y(static_cast<std::size_t>(lp.num_rows), 0.0);
            // d_j(y) = c_j - a_j'y; a later pivot's row holds no earlier
            // pivot's column, so y follows from the first pivot to the last.
            const auto reducedCost = [&](Index j) {
                Real d = lp.obj[j];
                const auto col = lp.matrix.col(j);
                for (Index k = 0; k < col.size(); ++k) {
                    d -= col.values[k] * y[col.indices[k]];
                }
                return d;
            };
            for (const auto& pivot : crash.pivots) {
                for (const Index j : lp.matrix.row(pivot.row).indices) {
                    REQUIRE(basic[j] == 0);
                }
                REQUIRE(y[pivot.row] == 0.0);
                const auto col = lp.matrix.col(pivot.col);
                Real a = 0.0;
                for (Index k = 0; k < col.size(); ++k) {
                    a = col.indices[k] == pivot.row ? col.values[k] : a;
                }
                REQUIRE(a != 0.0);
                y[pivot.row] = reducedCost(pivot.col) / a;
                basic[pivot.col] = 1;
                // The logical's reduced cost is y_r.
                const Real infeasible = pivot.at_upper ? y[pivot.row] : -y[pivot.row];
                CHECK(infeasible <= 1e-7);
                CHECK((pivot.at_upper ? lp.row_upper : lp.row_lower)[pivot.row] !=
                      (pivot.at_upper ? kInf : -kInf));
            }
            for (Index j = 0; j < lp.num_cols; ++j) {
                const Real d = reducedCost(j);
                CHECK_THAT(crash.reduced_cost[j], WithinAbs(d, 1e-9));
                if (basic[j] != 0) {
                    CHECK_THAT(d, WithinAbs(0.0, 1e-9));
                    continue;
                }
                const bool at_upper = crash.col_at_upper[j] != 0;
                const Real before = dualInfeasibility(lp.obj[j], lp.col_lower[j], lp.col_upper[j],
                                                      x[j] == lp.col_upper[j]);
                if (before == 0.0) {
                    CHECK(dualInfeasibility(d, lp.col_lower[j], lp.col_upper[j], at_upper) <= 1e-9);
                }
            }
        }
    }
    CHECK(pivots > 300);
    CHECK(several > 50);
}

TEST_CASE("Triangular crash: a solve ends as from the slack basis", "[triangular_crash]") {
    std::mt19937 rng(1614);
    int crash_pivots = 0;
    int optimal = 0;
    int other = 0;
    int box_passes = 0;
    int restarts = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const LpProblem lp = randomLp(rng, {trial % 2 == 0, trial % 3 != 0});
        const auto solve = [&](TriangularCrash mode, bool box, bool stall_restart,
                               DualSimplexSolver& solver) {
            DualSimplexOptions options;
            solver.setVerbose(false);
            options.triangular_crash = mode;
            options.box_phase1 = box;
            if (stall_restart) {
                options.enable_stall_restart = true;
                options.stall_restart_pivots = 1;
            }
            solver.setOptions(options);
            solver.load(lp);
            return solver.solve();
        };
        DualSimplexSolver base_solver;
        const auto base = solve(TriangularCrash::Off, true, false, base_solver);
        CHECK(base_solver.basisStartStats().crash_set_rows == 0);
        (base.status == Status::Optimal ? optimal : other) += 1;
        for (const auto mode : {TriangularCrash::Gub, TriangularCrash::Network}) {
            for (const bool box : {true, false}) {
                Int first_set_rows = 0;
                for (const bool stall_restart : {false, true}) {
                    INFO("trial " << trial << " mode " << static_cast<int>(mode) << " box " << box
                                  << " stall restart " << stall_restart);
                    DualSimplexSolver solver;
                    const auto res = solve(mode, box, stall_restart, solver);
                    CHECK(res.status == base.status);
                    if (base.status == Status::Optimal && res.status == Status::Optimal) {
                        CHECK_THAT(res.objective, WithinAbs(base.objective,
                                                            1e-6 * (1 + std::abs(base.objective))));
                    }
                    const auto stats = solver.basisStartStats();
                    crash_pivots += static_cast<int>(stats.crash_pivots);
                    const Int box_iterations = solver.getDegeneracyStats().box_phase1_iterations;
                    box_passes += box_iterations > 0 && stats.crash_pivots > 0 ? 1 : 0;
                    // Summed over its runs: a restart that runs the crash adds
                    // to what the same solve without restarts counts.
                    restarts += stall_restart && stats.crash_set_rows > first_set_rows ? 1 : 0;
                    first_set_rows = stats.crash_set_rows;
                    if (box || trial % 2 == 0) {
                        CHECK(stats.crash_dual_infeasible <= stats.crash_slack_dual_infeasible);
                    }
                    if (trial % 2 == 0) {
                        // Dual feasible at the slack basis: the crash keeps it
                        // so, and does not force the box pass.
                        CHECK(stats.crash_dual_infeasible == 0);
                        CHECK(box_iterations == 0);
                    }
                }
            }
        }
    }
    CHECK(crash_pivots > 1000);
    CHECK(optimal > 100);
    CHECK(other > 20);
    CHECK(box_passes > 20);
    CHECK(restarts > 5);
}

TEST_CASE("Triangular crash: a Devex framework begins at its basis", "[triangular_crash]") {
    std::mt19937 rng(2614);
    Int frameworks_more = 0;
    for (int trial = 0; trial < 150; ++trial) {
        const LpProblem lp = randomLp(rng, {trial % 2 == 0, trial % 3 != 0});
        const auto solve = [&](TriangularCrash mode, DualSimplexSolver& solver) {
            DualSimplexOptions options;
            solver.setVerbose(false);
            options.triangular_crash = mode;
            options.box_phase1 = false;
            options.pricing = PricingStrategy::Devex;
            options.devex_highs_framework = true;
            solver.setOptions(options);
            solver.load(lp);
            return solver.solve();
        };
        INFO("trial " << trial);
        DualSimplexSolver off;
        DualSimplexSolver on;
        const auto base = solve(TriangularCrash::Off, off);
        const auto res = solve(TriangularCrash::Network, on);
        CHECK(res.status == base.status);
        if (res.iterations == 0 && on.basisStartStats().crash_pivots > 0) {
            // No pivot: a framework at the slack basis, one at the crash's.
            CHECK(on.getDseFallbackStats().devex_frameworks == 2);
            ++frameworks_more;
        }
    }
    CHECK(frameworks_more > 5);
}

TEST_CASE("Triangular crash: off beside the structural or idiot crash", "[triangular_crash]") {
    std::mt19937 rng(614);
    const LpProblem lp = randomLp(rng, {true, true});
    for (const bool structural : {true, false}) {
        DualSimplexOptions options;
        options.triangular_crash = TriangularCrash::Network;
        (structural ? options.enable_structural_crash : options.enable_idiot_crash) = true;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(options);
        solver.load(lp);
        CHECK(solver.solve().status == Status::Optimal);
        CHECK(solver.basisStartStats().crash_set_rows == 0);
    }
}

TEST_CASE("Triangular crash: a small pivot bounds the dual step too", "[triangular_crash]") {
    // c = -5e-8 is dual feasible to tolerance, but a pivot of 1e-3 on it would
    // step the dual by -5e-5: the row is left to the simplex.
    LpProblem lp;
    lp.num_rows = 1;
    lp.num_cols = 1;
    lp.obj = {-5e-8};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.row_lower = {1.0};
    lp.row_upper = {kInf};
    for (const Real a : {1e-3, 1.0}) {
        lp.matrix = SparseMatrix(1, 1, {{0, 0, a}});
        const auto crash = detail::triangularCrash(
            {lp.matrix, lp.obj, lp.col_lower, lp.col_upper, lp.row_lower, lp.row_upper},
            std::vector<Real>{0.0}, TriangularCrash::Gub, {});
        CHECK(crash.pivots.size() == (a == 1.0 ? 1U : 0U));
    }
}
