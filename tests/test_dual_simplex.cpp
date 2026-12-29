#include "mipx/branching.h"
#include "mipx/dual_simplex.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "portable_random.h"
#include "test_paths.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using Catch::Matchers::WithinULP;
namespace fs = std::filesystem;

using mipx::test::testDataDir;

namespace mipx::test {
struct DualSimplexPricingAccess {
    static std::span<const Real> dseWeights(const DualSimplexSolver& solver) {
        if (!solver.dse_weights_valid_) {
            return {};
        }
        return solver.devex_weights_;
    }

    // As they are, DSE or Devex, whether or not the next solve would take them.
    static std::span<const Real> rowWeights(const DualSimplexSolver& solver) {
        return solver.devex_weights_;
    }

    static Index pendingUpdates(const DualSimplexSolver& solver) { return solver.lu_.numUpdates(); }

    // The refactor window the last solve gave the LU: cap and work ratio.
    static std::pair<Index, Real> refactorWindow(const DualSimplexSolver& solver) {
        return {solver.lu_.maxUpdates(), solver.lu_.workRefactorRatio()};
    }

    // Auto's pricing state between calls: on DSE, or fallen back to Devex.
    static bool dseActive(const DualSimplexSolver& solver) { return solver.dse_active_; }
    static bool dseFellBack(const DualSimplexSolver& solver) { return solver.dse_fell_back_; }

    // DseFallbackRule::HiGHS's running density of the pivot row's structurals.
    static Real rowApDensity(const DualSimplexSolver& solver) {
        return solver.highs_dse_switch_.row_ap_density;
    }

    // ||B^{-T} e_i||^2 per row of the current basis, from its factors.
    static std::vector<Real> exactDseWeights(const DualSimplexSolver& solver) {
        const auto m = static_cast<std::size_t>(solver.num_rows_);
        std::vector<Real> weights(m);
        std::vector<Real> e(m);
        for (std::size_t i = 0; i < m; ++i) {
            std::fill(e.begin(), e.end(), 0.0);
            e[i] = 1.0;
            solver.lu_.btran(e);
            Real norm_sq = 0.0;
            for (const Real v : e) {
                norm_sq += v * v;
            }
            weights[i] = norm_sq;
        }
        return weights;
    }

    static std::span<const Real> pricingWeights(const DualSimplexSolver& solver) {
        return solver.devex_weights_;
    }

    // Whether `ray` passes the getDualRay() contract check on the loaded LP.
    static bool rayMeetsContract(DualSimplexSolver& solver, std::vector<Real> ray) {
        solver.dual_ray_ = std::move(ray);
        return solver.dualRayMeetsContract();
    }
};
}  // namespace mipx::test

// ---------------------------------------------------------------------------
// Helper: build a small LP manually
// ---------------------------------------------------------------------------
static LpProblem buildTrivialLP() {
    // min x + y  s.t.  x + y >= 1,  x,y >= 0
    LpProblem lp;
    lp.name = "trivial";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    // One constraint: x + y >= 1  =>  1 <= x + y <= inf
    lp.num_rows = 1;
    lp.row_lower = {1.0};
    lp.row_upper = {kInf};
    lp.row_names = {"c1"};

    // Build constraint matrix (CSR): row 0 has entries (col 0, 1.0) and (col 1, 1.0)
    std::vector<Real> values = {1.0, 1.0};
    std::vector<Index> col_indices = {0, 1};
    std::vector<Index> row_starts = {0, 2};
    lp.matrix = SparseMatrix(1, 2, values, col_indices, row_starts);

    return lp;
}

static LpProblem buildDseRetentionLP() {
    auto lp = buildTrivialLP();
    lp.row_lower = lp.row_upper = {2.0};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 2.0}, {0, 1, 1.0}});
    return lp;
}

static DualSimplexOptions dseRetentionOptions() {
    DualSimplexOptions options;
    options.retain_dse_weights = true;
    // The weights these tests check are the updated ones, not the exact pivot
    // weight the default stores since #666.
    options.dse_exact_pivot_weight = false;
    options.pricing = PricingStrategy::SteepestEdge;
    options.enable_scaling = false;
    options.enable_cost_perturbation = false;
    // The warm re-solves these tests check keep the weights and take the
    // primal pivots of the warm path before #774.
    options.warm_box_phase1 = false;
    options.warm_exact_dse_init = false;
    return options;
}

TEST_CASE("DualSimplex: exact DSE weights are the triangular crash basis's",
          "[dual_simplex][dse][triangular_crash]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    // 60 rows 2 x_i >= 1, all pivoted on by the crash: B = 2 I, so the weights
    // are 0.25 (1 at the slack basis). Exact initialization needs 50 rows.
    constexpr Index kRows = 60;
    LpProblem lp;
    lp.num_rows = kRows;
    lp.num_cols = kRows;
    lp.obj.assign(kRows, 1.0);
    lp.col_lower.assign(kRows, 0.0);
    lp.col_upper.assign(kRows, kInf);
    lp.col_type.assign(kRows, VarType::Continuous);
    lp.row_lower.assign(kRows, 1.0);
    lp.row_upper.assign(kRows, kInf);
    std::vector<Triplet> triplets;
    for (Index i = 0; i < kRows; ++i) {
        lp.col_names.push_back("x" + std::to_string(i));
        lp.row_names.push_back("r" + std::to_string(i));
        triplets.push_back({i, i, 2.0});
    }
    lp.matrix = SparseMatrix(kRows, kRows, std::move(triplets));
    auto options = dseRetentionOptions();
    options.dse_exact_init = true;
    options.triangular_crash = TriangularCrash::Gub;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(lp);
    const auto res = solver.solve();
    REQUIRE(res.status == Status::Optimal);
    REQUIRE(res.iterations == 0);
    REQUIRE(solver.basisStartStats().crash_pivots == kRows);
    const auto weights = Access::dseWeights(solver);
    REQUIRE(weights.size() == static_cast<std::size_t>(kRows));
    for (const Real w : weights) {
        CHECK(w == 0.25);
    }
}

TEST_CASE("DualSimplex: retained DSE weights survive reinversion and bound changes",
          "[dual_simplex][dse]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    auto options = dseRetentionOptions();
    options.lu_update_limit = 1;
    solver.setOptions(options);
    solver.load(buildDseRetentionLP());
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 1.0);
    REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);
    REQUIRE(Access::pendingUpdates(solver) == 0);
    REQUIRE(Access::dseWeights(solver).size() == 1);
    // The all-slack weight was 1. The dual pivot (size 2) left 1 / 2^2.
    REQUIRE(Access::dseWeights(solver)[0] == 0.25);

    solver.setRowBounds(0, 3.0, 3.0);
    result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 1.5);
    CHECK(result.iterations == 0);
    REQUIRE(Access::dseWeights(solver).size() == 1);
    CHECK(Access::dseWeights(solver)[0] == 0.25);

    solver.addRows(std::array{Index{0}}, std::array{Index{0}}, std::array{3.0}, std::array{-kInf},
                   std::array{10.0});
    result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 1.5);
    CHECK(result.iterations == 0);
    REQUIRE(Access::dseWeights(solver).size() == 2);
    CHECK(Access::dseWeights(solver)[0] == 0.25);
    CHECK(Access::dseWeights(solver)[1] == 1.0);
}

TEST_CASE("DualSimplex: a primal pivot invalidates retained DSE weights",
          "[dual_simplex][dse][column_changes]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(dseRetentionOptions());
    solver.load(buildDseRetentionLP());
    REQUIRE(solver.solve().status == Status::Optimal);
    REQUIRE(Access::dseWeights(solver).size() == 1);
    CHECK(Access::dseWeights(solver)[0] == 0.25);

    // A cheaper column, z, enters from a primal-feasible warm basis.
    solver.addCols(std::array{Index{0}}, std::array{Index{0}}, std::array{4.0}, std::array{1.0},
                   std::array{0.0}, std::array{kInf});
    REQUIRE(Access::dseWeights(solver).size() == 1);
    CHECK(Access::dseWeights(solver)[0] == 0.25);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 0.5);
    REQUIRE(solver.getDegeneracyStats().primal_pivots == 1);
    CHECK(Access::dseWeights(solver).empty());

    // Tighten the new basic column's upper bound. The next dual pivot must
    // start from unit weight and divide it by (2 / 4)^2.
    solver.setColBounds(2, 0.0, 0.25);
    result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 0.75);
    REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);
    REQUIRE(Access::dseWeights(solver).size() == 1);
    CHECK(Access::dseWeights(solver)[0] == 4.0);

    solver.removeCols(std::array{Index{1}});  // no change to the basis matrix
    REQUIRE(Access::dseWeights(solver).size() == 1);
    CHECK(Access::dseWeights(solver)[0] == 4.0);
    solver.removeCols(std::array{Index{0}});  // the remaining basic structural column
    CHECK(Access::dseWeights(solver).empty());
}

// min sum_k x_k + 2 y_k s.t. x_k + a y_k >= 1, 0 <= x_k <= 2, 0 <= y_k <= y_upper:
// x_k = 1 is basic at the first optimum. Each x_k's upper bound then drops to
// 1 - kMiss, which the warm basis misses by less than the primal tolerance
// 1e-7. The final clean-up's tighter tolerance (#695) pivots on it.
TEST_CASE("DualSimplex: final primal tolerance repairs a bound missed within 1e-7",
          "[dual_simplex][final_primal_tol]") {
    constexpr Real kMiss = 5e-8;
    struct Run {
        LpResult result;
        DualSimplexSolver::DegeneracyStats stats;
        std::vector<Real> x;
    };
    const auto run = [&](std::optional<Real> final_tol, bool legacy, Index copies, Real a,
                         Real y_upper, std::optional<Int> budget) {
        LpProblem lp;
        std::vector<Triplet> entries;
        for (Index k = 0; k < copies; ++k) {
            for (const Real coef : {1.0, a}) {
                entries.push_back({k, lp.num_cols, coef});
                lp.obj.push_back(coef == 1.0 && lp.num_cols % 2 == 0 ? 1.0 : 2.0);
                lp.col_lower.push_back(0.0);
                lp.col_upper.push_back(lp.num_cols % 2 == 0 ? 2.0 : y_upper);
                lp.col_type.push_back(VarType::Continuous);
                ++lp.num_cols;
            }
            lp.row_lower.push_back(1.0);
            lp.row_upper.push_back(kInf);
        }
        lp.num_rows = copies;
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions options = legacy ? DualSimplexOptions::legacy() : DualSimplexOptions{};
        options.enable_scaling = false;
        options.enable_cost_perturbation = false;
        if (final_tol) {
            options.final_primal_tolerance = *final_tol;
        }
        if (budget) {
            options.final_primal_tolerance_iter_limit = *budget;
        }
        solver.setOptions(options);
        solver.load(lp);
        const auto first = solver.solve();
        REQUIRE(first.status == Status::Optimal);
        REQUIRE(first.objective == static_cast<Real>(copies));
        for (Index k = 0; k < copies; ++k) {
            solver.setColBounds(2 * k, 0.0, 1.0 - kMiss);
        }
        const auto result = solver.solve();
        return Run{result, solver.getDegeneracyStats(), solver.getPrimalValues()};
    };

    SECTION("off: Optimal at the warm basis") {
        for (const Real tol : {0.0, 1e-7, 1e-6}) {
            const Run r = run(tol, false, 1, 1.0, 1.0, std::nullopt);
            REQUIRE(r.result.status == Status::Optimal);
            CHECK(r.result.objective == 1.0);
            CHECK(r.stats.final_primal_pricings == 0);
        }
    }
    SECTION("legacy(): off") {
        CHECK(DualSimplexOptions::legacy().final_primal_tolerance == 0.0);
        const Run r = run(std::nullopt, true, 1, 1.0, 1.0, std::nullopt);
        REQUIRE(r.result.status == Status::Optimal);
        CHECK(r.result.objective == 1.0);
        CHECK(r.stats.final_primal_pricings == 0);
    }
    SECTION("on: y enters, at 1e-9 and by default") {
        CHECK(DualSimplexOptions{}.final_primal_tolerance == 1e-9);
        const auto tol = GENERATE(std::optional<Real>{1e-9}, std::optional<Real>{});
        const Run r = run(tol, false, 1, 1.0, 1.0, std::nullopt);
        REQUIRE(r.result.status == Status::Optimal);
        CHECK_THAT(r.result.objective, WithinAbs(1.0 + kMiss, 1e-14));
        CHECK(r.x[0] == 1.0 - kMiss);
        CHECK(r.stats.dual_pivots == 1);
        CHECK(r.stats.final_primal_pricings == 1);
        CHECK(r.stats.final_primal_given_up == 0);
    }
    SECTION("a miss within the final tolerance is left") {
        const Run r = run(6e-8, false, 1, 1.0, 1.0, std::nullopt);
        REQUIRE(r.result.status == Status::Optimal);
        CHECK(r.result.objective == 1.0);
        CHECK(r.stats.final_primal_pricings == 0);
    }
    SECTION("an LP infeasible by less than 1e-7 is Infeasible, with a proof") {
        const Run off = run(0.0, false, 1, 1.0, 0.0, std::nullopt);
        CHECK(off.result.status == Status::Optimal);
        const Run r = run(std::nullopt, false, 1, 1.0, 0.0, std::nullopt);
        CHECK(r.result.status == Status::Infeasible);
        CHECK(r.stats.final_primal_pricings == 1);
        CHECK(r.stats.final_primal_given_up == 0);
    }
    SECTION("no proof: an entry too small to pivot on can repair the row") {
        // 1e-10 y reaches 1e-4 over y's box, so the LP is feasible.
        const Run r = run(std::nullopt, false, 1, 1e-10, 1e6, std::nullopt);
        REQUIRE(r.result.status == Status::Optimal);
        CHECK(r.result.objective == 1.0);
        CHECK(r.stats.final_primal_pricings == 1);
        CHECK(r.stats.final_primal_given_up == 1);
    }
    SECTION("the budget: one row is repaired, the other stays within 1e-7") {
        const Run both = run(std::nullopt, false, 2, 1.0, 1.0, std::nullopt);
        REQUIRE(both.result.status == Status::Optimal);
        CHECK_THAT(both.result.objective, WithinAbs(2.0 + 2.0 * kMiss, 1e-14));
        CHECK(both.stats.final_primal_budget_exhausted == 0);
        const Run r = run(std::nullopt, false, 2, 1.0, 1.0, 1);
        REQUIRE(r.result.status == Status::Optimal);
        CHECK_THAT(r.result.objective, WithinAbs(2.0 + kMiss, 1e-14));
        CHECK(r.stats.dual_pivots == 1);
        CHECK(r.stats.final_primal_budget_exhausted == 1);
    }
}

// min x + 2 y + z s.t. x + a y >= 1, z - b y >= side, 0 <= x <= 2, 0 <= y <= 1,
// 0 <= z <= 2 side. x = 1 and z = side are basic at the first optimum; both
// upper bounds then drop, x's by less than the primal tolerance 1e-7.
TEST_CASE("DualSimplex: final primal tolerance beside a row of large values",
          "[dual_simplex][final_primal_tol]") {
    const auto run = [](Real final_tol, Real a, Real b, Real side, Real z_upper) {
        LpProblem lp;
        lp.num_cols = 3;
        lp.num_rows = 2;
        lp.obj = {1.0, 2.0, 1.0};
        lp.col_lower = {0.0, 0.0, 0.0};
        lp.col_upper = {2.0, 1.0, 2.0 * side};
        lp.col_type.assign(3, VarType::Continuous);
        lp.row_lower = {1.0, side};
        lp.row_upper = {kInf, kInf};
        std::vector<Triplet> entries = {{0, 0, 1.0}, {0, 1, a}, {1, 2, 1.0}};
        if (b != 0.0) {
            entries.push_back({1, 1, -b});
        }
        lp.matrix = SparseMatrix(2, 3, entries);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions options;
        options.enable_scaling = false;
        options.enable_cost_perturbation = false;
        options.final_primal_tolerance = final_tol;
        solver.setOptions(options);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        solver.setColBounds(0, 0.0, 1.0 - 5e-8);
        solver.setColBounds(2, 0.0, z_upper);
        const auto result = solver.solve();
        return std::tuple{result.status, solver.getPrimalValues(), solver.getDegeneracyStats()};
    };

    SECTION("a miss that is round-off on its value does not end the phase") {
        // z misses by four ulp of 1e8, 6e-8, more than x does, and nothing
        // can repair it: it is left, and x's row is repaired.
        const auto [status, x, stats] = run(1e-9, 1.0, 0.0, 1e8, 1e8 - 6e-8);
        REQUIRE(status == Status::Optimal);
        CHECK(x[0] == 1.0 - 5e-8);
        CHECK_THAT(x[1], WithinAbs(5e-8, 1e-14));
        CHECK(stats.final_primal_pricings == 1);
        CHECK(stats.final_primal_given_up == 0);
    }
    SECTION("given up past 1e-7, without a proof: back to the optimum") {
        // Repairing x's row takes y to 5e-7, which puts z that far over its
        // bound: past 1e-7, and under the round-off of a ray whose terms are
        // 1e9, so it proves nothing.
        const auto off = run(0.0, 0.1, 1.0, 1e9, 1e9);
        REQUIRE(std::get<0>(off) == Status::Optimal);
        const auto [status, x, stats] = run(1e-9, 0.1, 1.0, 1e9, 1e9);
        REQUIRE(status == Status::Optimal);
        CHECK(x == std::get<1>(off));
        CHECK(stats.final_primal_pricings == 1);
        CHECK(stats.final_primal_given_up == 1);
        CHECK(stats.final_primal_restored == 1);
    }
}

// min x s.t. x >= 1, then a column z on the same row whose cost is 5e-8 less:
// from the warm basis (x basic, y = 1) z prices at -5e-8, within the dual
// tolerance 1e-7. The final clean-up's tighter tolerance (#608) enters it; it
// is on by default (#685) and off in legacy().
TEST_CASE("DualSimplex: final dual tolerance enters a column within 1e-7",
          "[dual_simplex][final_dual_tol]") {
    constexpr Real kGap = 5e-8;
    const auto run = [&](std::optional<Real> final_tol, bool legacy = false,
                         std::optional<Int> budget = std::nullopt) {
        LpProblem lp;
        lp.num_cols = 1;
        lp.obj = {1.0};
        lp.col_lower = {0.0};
        lp.col_upper = {kInf};
        lp.col_type = {VarType::Continuous};
        lp.num_rows = 1;
        lp.row_lower = {1.0};
        lp.row_upper = {kInf};
        lp.matrix = SparseMatrix(1, 1, std::vector<Triplet>{{0, 0, 1.0}});
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions options = legacy ? DualSimplexOptions::legacy() : DualSimplexOptions{};
        options.enable_scaling = false;
        options.enable_cost_perturbation = false;
        if (final_tol) {
            options.final_dual_tolerance = *final_tol;
        }
        if (budget) {
            options.final_dual_tolerance_iter_limit = *budget;
        }
        solver.setOptions(options);
        solver.load(lp);
        auto first = solver.solve();
        REQUIRE(first.status == Status::Optimal);
        REQUIRE(first.objective == 1.0);
        solver.addCols(std::array{Index{0}}, std::array{Index{0}}, std::array{1.0},
                       std::array{1.0 - kGap}, std::array{0.0}, std::array{kInf});
        auto result = solver.solve();
        return std::tuple{result, solver.getDegeneracyStats(), solver.getPrimalValues()};
    };

    SECTION("off: Optimal at the warm basis") {
        for (Real tol : {0.0, 1e-7, 1e-6}) {
            const auto [result, stats, x] = run(tol);
            REQUIRE(result.status == Status::Optimal);
            CHECK(result.objective == 1.0);
            CHECK(stats.primal_pivots == 0);
            CHECK(stats.final_dual_pricings == 0);
            CHECK(stats.first_final_dual_pricing == -1);
        }
    }
    SECTION("legacy(): off") {
        CHECK(DualSimplexOptions::legacy().final_dual_tolerance == 0.0);
        const auto [result, stats, x] = run(std::nullopt, true);
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.objective == 1.0);
        CHECK(stats.final_dual_pricings == 0);
    }
    SECTION("on: z enters, at 1e-9 and by default") {
        CHECK(DualSimplexOptions{}.final_dual_tolerance == 1e-9);
        const auto tol = GENERATE(std::optional<Real>{1e-9}, std::optional<Real>{});
        const auto [result, stats, x] = run(tol);
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(1.0 - kGap, 1e-14));
        CHECK(stats.primal_pivots == 1);
        CHECK(stats.final_dual_pricings == 1);
        CHECK(stats.first_final_dual_pricing == 0);
        CHECK(stats.final_dual_budget_exhausted == 0);
        REQUIRE(x.size() == 2);
        CHECK(x[0] == 0.0);
        CHECK(x[1] == 1.0);
    }
    SECTION("a spent budget stops as 1e-7 would (#685)") {
        const auto [result, stats, x] = run(std::nullopt, false, Int{0});
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.objective == 1.0);
        CHECK(stats.primal_pivots == 0);
        CHECK(stats.final_dual_pricings == 1);
        CHECK(stats.final_dual_budget_exhausted == 1);
    }
}

TEST_CASE("DualSimplex: refactorizations are counted by trigger", "[dual_simplex][refactor]") {
    const auto total = [](const DualSimplexSolver::RefactorStats& r) {
        return r.start + r.update_limit + r.update_cost + r.update_work + r.growth + r.ft_unstable +
               r.pivot_rejected + r.pivot_mismatch + r.empty_ratio_test + r.no_bfrt_group +
               r.ray_guard + r.singular_recovery + r.singular_backtrack + r.degenerate_stall +
               r.bfrt_high_flip + r.stall_restart + r.cold_restore + r.unscaled_cleanup + r.edits;
    };
    DualSimplexSolver solver;
    solver.setVerbose(false);
    auto options = dseRetentionOptions();
    options.lu_update_limit = 1;
    solver.setOptions(options);
    solver.load(buildDseRetentionLP());
    REQUIRE(solver.solve().status == Status::Optimal);
    REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);
    // The crash basis's factorization, then the one pivot reaches the limit.
    {
        const auto& r = solver.getRefactorStats();
        CHECK(r.start == 1);
        CHECK(r.update_limit == 1);
        CHECK(total(r) == 2);
    }

    // A warm solve with no pivot factorizes its start basis only, and the
    // counters restart with it.
    solver.setRowBounds(0, 3.0, 3.0);
    REQUIRE(solver.solve().iterations == 0);
    CHECK(solver.getRefactorStats().start == 1);
    CHECK(total(solver.getRefactorStats()) == 1);

    // Swapping a basic column out is an edit's factorization, counted by
    // the next solve.
    solver.addCols(std::array{Index{0}}, std::array{Index{0}}, std::array{1.0}, std::array{5.0},
                   std::array{0.0}, std::array{kInf});
    solver.removeCols(std::array{Index{0}});
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getRefactorStats().edits >= 1);
    CHECK(solver.getRefactorStats().start == 1);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getRefactorStats().edits == 0);
}

// Defined with the Forrest-Tomlin tests below.
static LpProblem buildBoxedRangedLP(Index num_rows, Index num_cols);
static LpProblem buildBlockDiagonalLP(Index num_blocks, Index cols_per_block);

TEST_CASE("DualSimplex: the work refactor ratio reaches the LU", "[dual_simplex][refactor]") {
    // A ratio near 0 fires the work trigger at its update floor, so a solve
    // of more pivots than that counts update_work refactors, and reaches the
    // optimum the trigger-off solve does (#556).
    const auto lp = buildBoxedRangedLP(120, 360);
    DualSimplexOptions opts;
    opts.lu_forrest_tomlin = true;
    opts.lu_update_limit = 400;
    opts.lu_work_refactor_ratio = 0.0;
    DualSimplexSolver reference;
    reference.setVerbose(false);
    reference.setOptions(opts);
    reference.load(lp);
    const auto expected = reference.solve();
    REQUIRE(expected.status == Status::Optimal);
    CHECK(reference.getRefactorStats().update_work == 0);

    opts.lu_work_refactor_ratio = 1e-9;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    REQUIRE(solver.getDegeneracyStats().dual_pivots > mipx::SparseLU::kMinUpdatesForWorkRefactor);
    CHECK(solver.getRefactorStats().update_work > 0);
    CHECK_THAT(result.objective, Catch::Matchers::WithinRel(expected.objective, 1e-9));
}

TEST_CASE("DualSimplex: the auto refactor window is the work trigger's under FT",
          "[dual_simplex][refactor]") {
    // What a solve gives the LU (#839): a 5000-update cap ended by the work
    // trigger at 4 under the Forrest-Tomlin update, 300 updates when that
    // trigger is turned off, and the product form's 75 without it.
    using Access = mipx::test::DualSimplexPricingAccess;
    using Window = std::pair<Index, Real>;
    const auto lp = buildBoxedRangedLP(120, 360);
    const auto window = [&lp](const DualSimplexOptions& opts) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        return Access::refactorWindow(solver);
    };
    CHECK(window(DualSimplexOptions{}) == Window{5000, 4.0});
    CHECK(window(DualSimplexOptions::legacy()) == Window{75, 0.0});

    // The legacy options turn the trigger off themselves, so the update alone
    // does not bring it back.
    DualSimplexOptions opts = DualSimplexOptions::legacy();
    opts.lu_forrest_tomlin = true;
    CHECK(window(opts) == Window{300, 0.0});

    opts = DualSimplexOptions{};
    opts.lu_work_refactor_ratio = 0.0;
    CHECK(window(opts) == Window{300, 0.0});

    opts = DualSimplexOptions{};
    opts.lu_forrest_tomlin = false;
    CHECK(window(opts) == Window{75, 0.0});

    opts = DualSimplexOptions{};
    opts.lu_update_limit = 120;
    opts.lu_work_refactor_ratio = 8.0;
    CHECK(window(opts) == Window{120, 8.0});
}

TEST_CASE("DualSimplex: warm DSE pricing survives weight overflow", "[dual_simplex][dse]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    LpProblem lp;
    lp.num_rows = 2;
    lp.num_cols = 4;
    lp.obj = {0.0, 0.0, 0.0, 0.0};
    lp.col_lower = {-kInf, -kInf, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, 0.0, 0.0};
    lp.row_lower = lp.row_upper = {0.0, 0.0};
    lp.matrix = SparseMatrix(
        2, 4,
        std::vector<Triplet>{
            {0, 0, 2.0}, {1, 1, 2.0}, {0, 2, 2.0}, {1, 2, 32.0}, {0, 3, 32.0}, {1, 3, 2.0}});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(dseRetentionOptions());
    solver.load(lp);
    solver.setBasis(std::array{BasisStatus::Basic, BasisStatus::Basic, BasisStatus::Fixed,
                               BasisStatus::Fixed, BasisStatus::Fixed, BasisStatus::Fixed});
    REQUIRE(solver.solve().status == Status::Optimal);
    solver.setIterationLimit(2);  // one warm pivot fits; re-crashing can take two

    // Each solve takes one dual pivot to exchange a free basic variable and
    // a fixed nonbasic one. Repeating the four bases amplifies the error of
    // the unit initialization, even though the same small matrix is reused.
    constexpr std::array<Index, 4> outgoing{0, 1, 2, 3};
    constexpr std::array<Index, 4> incoming{2, 3, 0, 1};
    bool discarded_weights = false;
    for (int cycle = 0; cycle < 80; ++cycle) {
        for (std::size_t step = 0; step < outgoing.size(); ++step) {
            solver.setColBounds(outgoing[step], 1.0, 1.0);
            solver.setColBounds(incoming[step], -kInf, kInf);
            REQUIRE(solver.solve().status == Status::Optimal);
            REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);
            discarded_weights |= Access::dseWeights(solver).empty();
            REQUIRE(std::ranges::all_of(Access::pricingWeights(solver),
                                        [](Real weight) { return std::isfinite(weight); }));
        }
    }
    CHECK(discarded_weights);
}

// ---------------------------------------------------------------------------
// Test 1: Trivial LP
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: trivial LP (min x+y s.t. x+y>=1)", "[dual_simplex]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));

    auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == 2);
    // x + y should equal 1.0 at optimum
    CHECK_THAT(primals[0] + primals[1], WithinAbs(1.0, 1e-6));
}

// ---------------------------------------------------------------------------
// Test 2: Simple bounded LP
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: simple bounded (min -x s.t. x<=5)", "[dual_simplex]") {
    LpProblem lp;
    lp.name = "bounded";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x"};

    // x <= 5  =>  -inf <= x <= 5
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {5.0};
    lp.row_names = {"c1"};

    std::vector<Real> values = {1.0};
    std::vector<Index> col_indices = {0};
    std::vector<Index> row_starts = {0, 1};
    lp.matrix = SparseMatrix(1, 1, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-5.0, 1e-6));

    auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == 1);
    CHECK_THAT(primals[0], WithinAbs(5.0, 1e-6));
}

// ---------------------------------------------------------------------------
// Test 3: Equality constraint
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: equality constraint (min x+y s.t. x+y=4, bounded)", "[dual_simplex]") {
    LpProblem lp;
    lp.name = "equality";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {3.0, 3.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    // x + y = 4  =>  4 <= x + y <= 4
    lp.num_rows = 1;
    lp.row_lower = {4.0};
    lp.row_upper = {4.0};
    lp.row_names = {"eq"};

    std::vector<Real> values = {1.0, 1.0};
    std::vector<Index> col_indices = {0, 1};
    std::vector<Index> row_starts = {0, 2};
    lp.matrix = SparseMatrix(1, 2, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(4.0, 1e-6));

    auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == 2);
    CHECK_THAT(primals[0] + primals[1], WithinAbs(4.0, 1e-6));
    CHECK(primals[0] >= -1e-6);
    CHECK(primals[0] <= 3.0 + 1e-6);
    CHECK(primals[1] >= -1e-6);
    CHECK(primals[1] <= 3.0 + 1e-6);
}

// ---------------------------------------------------------------------------
// Test: Infeasible LP
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: infeasible LP", "[dual_simplex]") {
    // x >= 5 and x <= 3 with a single variable — contradictory via constraints.
    // min x s.t. x >= 5, x <= 3, x >= 0
    LpProblem lp;
    lp.name = "infeasible";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x"};

    // Row 0: x >= 5  =>  5 <= x <= inf
    // Row 1: x <= 3  =>  -inf <= x <= 3
    lp.num_rows = 2;
    lp.row_lower = {5.0, -kInf};
    lp.row_upper = {kInf, 3.0};
    lp.row_names = {"ge5", "le3"};

    std::vector<Real> values = {1.0, 1.0};
    std::vector<Index> col_indices = {0, 0};
    std::vector<Index> row_starts = {0, 1, 2};
    lp.matrix = SparseMatrix(2, 1, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    CHECK(result.status == Status::Infeasible);
}

// ---------------------------------------------------------------------------
// Test: Unbounded LP
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: unbounded LP", "[dual_simplex]") {
    // min -x, x >= 0, no upper bound on x, no constraints limiting x.
    LpProblem lp;
    lp.name = "unbounded";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x"};

    // No real constraints — just a dummy row that does not bound x:
    // y >= 0 where y is a different slack, but we need at least one row.
    // Actually: row 0: 0*x >= -1  (trivially satisfied, does not bound x)
    lp.num_rows = 1;
    lp.row_lower = {-1.0};
    lp.row_upper = {kInf};
    lp.row_names = {"dummy"};

    std::vector<Real> values = {0.0};
    std::vector<Index> col_indices = {0};
    std::vector<Index> row_starts = {0, 1};
    lp.matrix = SparseMatrix(1, 1, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    CHECK(result.status == Status::Unbounded);
}

// ---------------------------------------------------------------------------
// Netlib helpers
// ---------------------------------------------------------------------------
static void testNetlib(const std::string& name, Real expected_obj, Real rel_tol = 1e-6,
                       const DualSimplexOptions& options = {}) {
    std::string path = testDataDir() + "/netlib/" + name + ".mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance " + name + " not downloaded");
    }

    auto lp = readMps(path);
    DualSimplexSolver solver;
    solver.setOptions(options);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);

    Real denom = std::max(1.0, std::abs(expected_obj));
    Real rel_err = std::abs(result.objective - expected_obj) / denom;
    CHECK(rel_err < rel_tol);
}

// ---------------------------------------------------------------------------
// Tests 4-7: Netlib instances
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: netlib afiro", "[dual_simplex][netlib]") {
    testNetlib("afiro", -4.6475314286e+02);
}

TEST_CASE("DualSimplex: netlib sc50a", "[dual_simplex][netlib]") {
    testNetlib("sc50a", -6.4575077059e+01);
}

TEST_CASE("DualSimplex: netlib blend", "[dual_simplex][netlib]") {
    testNetlib("blend", -3.0812149846e+01);
}

TEST_CASE("DualSimplex: netlib adlittle", "[dual_simplex][netlib]") {
    testNetlib("adlittle", 2.2549496316e+05);
}

TEST_CASE("DualSimplex: primal Devex reaches the netlib optima", "[dual_simplex][netlib]") {
    DualSimplexOptions options;
    options.enable_primal_devex = true;
    testNetlib("afiro", -4.6475314286e+02, 1e-6, options);
    testNetlib("sc50a", -6.4575077059e+01, 1e-6, options);
    testNetlib("blend", -3.0812149846e+01, 1e-6, options);
    testNetlib("adlittle", 2.2549496316e+05, 1e-6, options);
}

TEST_CASE("DualSimplex: Forrest-Tomlin update reaches the netlib optima",
          "[dual_simplex][netlib][forrest_tomlin]") {
    // The LU's Forrest-Tomlin update (#543) over real basis sequences, at
    // the default update window and at a long one.
    DualSimplexOptions options;
    options.lu_forrest_tomlin = true;
    options.lu_update_limit = GENERATE(0, 400);
    CAPTURE(options.lu_update_limit);
    testNetlib("afiro", -4.6475314286e+02, 1e-6, options);
    testNetlib("sc50a", -6.4575077059e+01, 1e-6, options);
    testNetlib("blend", -3.0812149846e+01, 1e-6, options);
    testNetlib("adlittle", 2.2549496316e+05, 1e-6, options);
    testNetlib("sc205", -5.2202061212e+01, 1e-6, options);
}

TEST_CASE("DualSimplex: updated factors keep B^-1 B = I along netlib paths",
          "[dual_simplex][netlib][forrest_tomlin]") {
    // #544: before each refactorization of updated factors, B^-1 B e_k must
    // still be e_k through the product-form etas or the Forrest-Tomlin
    // update, at the default window and at a long one. A smoke test of the
    // probe: the FT drop bug it found showed on greenbea at 300+ updates,
    // not on these; the LU test of the spike drop is its regression test.
    DualSimplexOptions options;
    options.lu_forrest_tomlin = GENERATE(false, true);
    options.lu_update_limit = GENERATE(0, 400);
    CAPTURE(options.lu_forrest_tomlin, options.lu_update_limit);
    Int total_checks = 0;
    for (const char* name : {"afiro", "sc50a", "blend", "adlittle", "sc205"}) {
        CAPTURE(name);
        const std::string path = testDataDir() + "/netlib/" + name + ".mps.gz";
        if (!fs::exists(path)) {
            SKIP(std::string("Netlib instance ") + name + " not downloaded");
        }
        const auto lp = readMps(path);
        DualSimplexSolver solver;
        solver.setOptions(options);
        solver.load(lp);
        solver.setBasisCheckForTesting(16);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        const auto& check = solver.basisCheckForTesting();
        INFO("checks " << check.checks << " max residual " << check.max_residual);
        // Measured at most ~1e-11 (blend, adlittle, sc205).
        CHECK(check.max_residual < 1e-9);
        total_checks += check.checks;
    }
    // afiro and sc50a solve within one factorization; the others must probe.
    CHECK(total_checks > 0);
}

TEST_CASE("DualSimplex: netlib larger known-optimal LPs", "[dual_simplex][netlib][large]") {
    testNetlib("ship12l", 1.4701879193e+06, 1e-6);
    testNetlib("sierra", 1.5394362184e+07, 1e-6);
}

// ---------------------------------------------------------------------------
// Test 8: Solution feasibility check
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: solution feasibility", "[dual_simplex]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == static_cast<std::size_t>(lp.num_cols));

    // Check variable bounds.
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(primals[j] >= lp.col_lower[j] - 1e-6);
        CHECK(primals[j] <= lp.col_upper[j] + 1e-6);
    }

    // Check constraints: row_lower <= A*x <= row_upper.
    // Compute A*x row by row using the sparse matrix.
    const auto& mat = lp.matrix;
    for (Index i = 0; i < lp.num_rows; ++i) {
        Real row_val = 0.0;
        auto rv = mat.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            row_val += rv.values[k] * primals[rv.indices[k]];
        }
        CHECK(row_val >= lp.row_lower[i] - 1e-6);
        CHECK(row_val <= lp.row_upper[i] + 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Test: Basis recovery — verify getBasis() returns correct size
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: basis recovery", "[dual_simplex]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    auto basis = solver.getBasis();
    // Basis should have one entry per variable (structural + slacks = num_cols + num_rows).
    Index total_vars = lp.num_cols + lp.num_rows;
    REQUIRE(basis.size() == static_cast<std::size_t>(total_vars));

    // Count basic variables — should equal num_rows.
    Index num_basic = 0;
    for (auto s : basis) {
        if (s == BasisStatus::Basic) {
            ++num_basic;
        }
    }
    CHECK(num_basic == lp.num_rows);
}

// ---------------------------------------------------------------------------
TEST_CASE("Dual simplex measures bounded nonbasic structural dual degeneracy", "[dual_simplex]") {
    LpProblem lp;
    lp.num_cols = 5;
    lp.num_rows = 1;
    lp.col_lower = {0.0, 0.0, 0.0, 0.0, -kInf};
    lp.col_upper = {1.0, kInf, 1.0, 0.0, kInf};
    lp.col_type = {VarType::Binary, VarType::Continuous, VarType::Continuous, VarType::Continuous,
                   VarType::Continuous};
    lp.row_lower = lp.row_upper = {0.5};
    lp.matrix = SparseMatrix(1, 5, std::vector<Triplet>{{0, 0, 1.0}});
    constexpr std::array basis = {BasisStatus::Basic, BasisStatus::AtLower, BasisStatus::AtUpper,
                                  BasisStatus::Fixed, BasisStatus::Free,    BasisStatus::Fixed};

    DualSimplexOptions options;
    options.enable_scaling = false;
    DualSimplexSolver solver;
    solver.setOptions(options);

    BranchDualDegeneracyStats stats;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    BranchingTelemetry telemetry;
    const auto select = [&](std::span<const Real> point) {
        return branching
            .selectWithHistories(solver, lp, point, lp.col_lower, lp.col_upper, 0.0, false,
                                 telemetry, {}, {.dual_degeneracy = &stats})
            .variable;
    };

    for (Int zeros = 0; zeros <= 2; ++zeros) {
        lp.obj = {0.0, zeros >= 1 ? 1e-7 : 2e-7, zeros == 2 ? 0.0 : -1.0, 0.0, 0.0};
        solver.load(lp);
        CHECK_FALSE(solver.measureDualDegeneracy());
        solver.setBasis(basis);
        CHECK_FALSE(solver.measureDualDegeneracy());
        REQUIRE(solver.solve().status == Status::Optimal);
        const auto measurement = solver.measureDualDegeneracy();
        REQUIRE(measurement);
        CHECK(measurement->eligible == 2);
        CHECK(measurement->zero_reduced_cost == zeros);
        CHECK(select(solver.getPrimalValues()) == 0);
    }
    CHECK(stats.eligible == 6);
    CHECK(stats.zero_reduced_cost == 3);
    CHECK(stats.histogram == std::array<std::uint64_t, 11>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    CHECK(stats.unavailable == 0);

    auto integer_point = solver.getPrimalValues();
    integer_point[0] = 0.0;
    CHECK(select(integer_point) == -1);
    CHECK(stats.eligible == 6);
    CHECK(stats.unavailable == 0);

    const auto fractional_point = solver.getPrimalValues();
    solver.setColBounds(1, 0.0, 0.0);
    CHECK(solver.getStatus() == Status::Optimal);
    CHECK_FALSE(solver.measureDualDegeneracy());
    CHECK(select(fractional_point) == 0);
    CHECK(stats.unavailable == 1);
    solver.setColBounds(2, 1.0, 1.0);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(solver.measureDualDegeneracy());  // Empty denominator.

    solver.setRowBounds(0, 2.0, 2.0);
    REQUIRE(solver.solve().status == Status::Infeasible);
    CHECK_FALSE(solver.measureDualDegeneracy());

    solver.setRowBounds(0, 0.5, 0.5);
    options.max_solve_seconds = 0.0;
    solver.setOptions(options);
    REQUIRE(solver.solve().status == Status::TimeLimit);
    CHECK_FALSE(solver.measureDualDegeneracy());
}

// ---------------------------------------------------------------------------
// Test: Work units are positive after solving
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: work units are positive", "[dual_simplex][work_units]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK(result.work_units > 0.0);

    // Total work should also be accessible from the solver.
    CHECK(solver.workUnits().ticks() > 0);
}

TEST_CASE("DualSimplex: work units are deterministic", "[dual_simplex][work_units]") {
    auto lp = buildTrivialLP();

    // Solve twice, work should be identical.
    DualSimplexSolver solver1;
    solver1.load(lp);
    auto r1 = solver1.solve();

    DualSimplexSolver solver2;
    solver2.load(lp);
    auto r2 = solver2.solve();

    REQUIRE(r1.status == Status::Optimal);
    REQUIRE(r2.status == Status::Optimal);
    CHECK(r1.work_units == r2.work_units);
}

TEST_CASE("DualSimplex: work units scale with problem size", "[dual_simplex][work_units][netlib]") {
    // afiro is tiny, blend is larger — work should reflect that.
    std::string afiro_path = testDataDir() + "/netlib/afiro.mps.gz";
    std::string blend_path = testDataDir() + "/netlib/blend.mps.gz";
    if (!fs::exists(afiro_path) || !fs::exists(blend_path)) {
        SKIP("Netlib instances not downloaded");
    }

    DualSimplexSolver solver_a;
    solver_a.load(readMps(afiro_path));
    auto ra = solver_a.solve();

    DualSimplexSolver solver_b;
    solver_b.load(readMps(blend_path));
    auto rb = solver_b.solve();

    REQUIRE(ra.status == Status::Optimal);
    REQUIRE(rb.status == Status::Optimal);

    // blend has more rows/cols/nnz — should do more work.
    CHECK(rb.work_units > ra.work_units);
}

TEST_CASE("DualSimplex: runtime options can toggle pricing/refactorization paths",
          "[dual_simplex][options]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    DualSimplexOptions opts;
    opts.enable_bfrt = true;
    opts.enable_adaptive_bfrt = false;
    opts.adaptive_bfrt_max_pinf = 33;
    opts.adaptive_bfrt_progress_window = 77;
    opts.enable_auto_bfrt_wide = false;
    opts.auto_bfrt_min_cols = 1234;
    opts.auto_bfrt_min_col_row_ratio = 5.5;
    opts.enable_adaptive_refactorization = false;
    opts.lu_update_limit = 321;
    opts.lu_ft_drop_tolerance = 1e-9;
    opts.adaptive_refactor_min_updates = 8;
    opts.adaptive_refactor_stall_pivots = 8;
    opts.primal_feasible_adaptive_refactor_stall_pivots = 222;
    opts.primal_feasible_adaptive_refactor_min_updates = 111;
    opts.primal_feasible_dual_progress_window = 333;
    opts.primal_feasible_refactor_cooldown = 444;
    opts.primal_feasible_dual_progress_improve_rel_tol = 2e-3;
    opts.max_solve_seconds = 12.5;
    opts.enable_dual_perturbation = false;
    opts.dual_perturbation_stall_pivots = 16;
    opts.dual_perturbation_magnitude = 5e-8;
    opts.enable_bound_perturbation = true;
    opts.bound_perturbation_stall_pivots = 64;
    opts.bound_perturbation_magnitude = 1e-6;
    opts.bound_perturbation_max_activations = 3;
    opts.bound_perturbation_initial_scale = 0.05;
    opts.bound_perturbation_expand_factor = 5.0;
    opts.bound_perturbation_max_level = 4;
    opts.bound_perturbation_cleanup_iter_limit = 200;
    opts.enable_stall_restart = false;
    opts.stall_restart_pivots = 1234;
    opts.stall_restart_max_restarts = 4;
    opts.enable_idiot_crash = true;
    opts.enable_primal_devex = true;
    opts.idiot_crash_passes = 3;
    opts.idiot_crash_max_flips = 128;
    opts.idiot_crash_min_gain = 1e-7;
    opts.enable_structural_crash = false;
    opts.structural_crash_max_swaps = 7;
    opts.structural_crash_min_pivot = 1e-5;
    opts.triangular_crash = TriangularCrash::Network;
    opts.triangular_crash_min_pivot = 1e-2;
    opts.enable_simd_kernels = false;
    opts.simd_min_length = 16;
    opts.enable_sip_parallel_candidates = true;
    opts.enable_sip_parallel_dual_scan = true;
    opts.sip_parallel_min_nonbasic = 1;
    opts.sip_parallel_grain = 32;
    opts.sip_parallel_min_threads = 2;
    opts.sip_parallel_disable_on_stall = true;
    opts.sip_parallel_stall_pivots = 4;
    opts.enable_sip_parallel_candidate_sort = true;
    opts.sip_parallel_sort_min_candidates = 32;
    opts.enable_sip_parallel_chuzr = true;
    opts.sip_parallel_min_rows = 1;
    opts.sip_parallel_row_grain = 16;
    solver.setOptions(opts);

    const auto& applied = solver.getOptions();
    CHECK(applied.enable_bfrt == true);
    CHECK(applied.enable_adaptive_bfrt == false);
    CHECK(applied.adaptive_bfrt_max_pinf == 33);
    CHECK(applied.adaptive_bfrt_progress_window == 77);
    CHECK_FALSE(applied.enable_auto_bfrt_wide);
    CHECK(applied.auto_bfrt_min_cols == 1234);
    CHECK(applied.auto_bfrt_min_col_row_ratio == 5.5);
    CHECK_FALSE(applied.enable_adaptive_refactorization);
    CHECK(applied.lu_update_limit == 321);
    CHECK(applied.lu_ft_drop_tolerance == 1e-9);
    CHECK(applied.primal_feasible_adaptive_refactor_stall_pivots == 222);
    CHECK(applied.primal_feasible_adaptive_refactor_min_updates == 111);
    CHECK(applied.primal_feasible_dual_progress_window == 333);
    CHECK(applied.primal_feasible_refactor_cooldown == 444);
    CHECK(applied.primal_feasible_dual_progress_improve_rel_tol == 2e-3);
    CHECK(applied.max_solve_seconds == 12.5);
    CHECK_FALSE(applied.enable_dual_perturbation);
    CHECK(applied.dual_perturbation_stall_pivots == 16);
    CHECK(applied.dual_perturbation_magnitude == 5e-8);
    CHECK(applied.enable_bound_perturbation);
    CHECK(applied.bound_perturbation_stall_pivots == 64);
    CHECK(applied.bound_perturbation_magnitude == 1e-6);
    CHECK(applied.bound_perturbation_max_activations == 3);
    CHECK(applied.bound_perturbation_initial_scale == 0.05);
    CHECK(applied.bound_perturbation_expand_factor == 5.0);
    CHECK(applied.bound_perturbation_max_level == 4);
    CHECK(applied.bound_perturbation_cleanup_iter_limit == 200);
    CHECK_FALSE(applied.enable_stall_restart);
    CHECK(applied.stall_restart_pivots == 1234);
    CHECK(applied.stall_restart_max_restarts == 4);
    CHECK(applied.enable_idiot_crash);
    CHECK(applied.enable_primal_devex);
    CHECK(applied.idiot_crash_passes == 3);
    CHECK(applied.idiot_crash_max_flips == 128);
    CHECK(applied.idiot_crash_min_gain == 1e-7);
    CHECK_FALSE(applied.enable_structural_crash);
    CHECK(applied.structural_crash_max_swaps == 7);
    CHECK(applied.structural_crash_min_pivot == 1e-5);
    CHECK(applied.triangular_crash == TriangularCrash::Network);
    CHECK(applied.triangular_crash_min_pivot == 1e-2);
    CHECK_FALSE(applied.enable_simd_kernels);
    CHECK(applied.enable_sip_parallel_candidates);
    CHECK(applied.enable_sip_parallel_dual_scan);
    CHECK(applied.enable_sip_parallel_chuzr);
    CHECK(applied.simd_min_length == 16);
    CHECK(applied.sip_parallel_min_nonbasic == 1);
    CHECK(applied.sip_parallel_grain == 32);
    CHECK(applied.sip_parallel_min_threads == 2);
    CHECK(applied.sip_parallel_disable_on_stall);
    CHECK(applied.sip_parallel_stall_pivots == 4);
    CHECK(applied.enable_sip_parallel_candidate_sort);
    CHECK(applied.sip_parallel_sort_min_candidates == 32);
    CHECK(applied.sip_parallel_min_rows == 1);
    CHECK(applied.sip_parallel_row_grain == 16);

    solver.load(lp);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));
}

TEST_CASE("DualSimplex: max_solve_seconds enforces time limit", "[dual_simplex][time_limit]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    DualSimplexOptions opts = solver.getOptions();
    opts.max_solve_seconds = 0.0;
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK(result.status == Status::TimeLimit);
}

// #351: the deadline is the solve's limit when it is the nearer one, and the
// caller's max_solve_seconds survives the solve unchanged.
TEST_CASE("DualSimplex: a passed deadline stops the solve, its own limit kept",
          "[dual_simplex][time_limit]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    DualSimplexOptions opts = solver.getOptions();
    opts.max_solve_seconds = 12.5;
    opts.deadline = Deadline::after(0.0);
    solver.setOptions(opts);
    solver.load(lp);

    CHECK(solver.solve().status == Status::TimeLimit);
    CHECK(solver.getOptions().max_solve_seconds == 12.5);
    CHECK_FALSE(solver.basisStartStats().singular_recovery);

    // Retrying on the same solver must build a basis after the stopped attempt.
    opts.max_solve_seconds = -1.0;
    opts.deadline = Deadline::after(3600.0);
    solver.setOptions(opts);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));
    CHECK(solver.getOptions().max_solve_seconds == -1.0);
}

TEST_CASE("DualSimplex: a stopped basis build can be retried", "[dual_simplex][time_limit]") {
    const auto lp = buildTrivialLP();
    std::atomic<bool> stop{false};
    DualSimplexSolver solver;
    auto opts = solver.getOptions();
    opts.stop_flag = &stop;
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto saved_basis = solver.getBasis();
    std::vector<Real> valid_tableau;
    solver.getTableauRow(0, valid_tableau);
    REQUIRE(std::ranges::any_of(valid_tableau, [](Real value) { return value != 0.0; }));

    stop.store(true);
    CHECK(solver.solve().status == Status::IterLimit);
    CHECK_FALSE(solver.basisStartStats().singular_recovery);
    std::vector<Real> tableau;
    solver.getTableauRow(0, tableau);
    REQUIRE(tableau.size() == static_cast<std::size_t>(lp.num_cols + lp.num_rows));
    CHECK(std::ranges::all_of(tableau, [](Real value) { return value == 0.0; }));

    solver.setBasis(saved_basis);
    solver.getTableauRow(0, tableau);
    CHECK(std::ranges::all_of(tableau, [](Real value) { return value == 0.0; }));

    stop.store(false);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));
    solver.getTableauRow(0, tableau);
    CHECK(tableau == valid_tableau);
}

TEST_CASE("DualSimplex: primal-feasible guardrails tolerate non-positive options",
          "[dual_simplex][options][guardrail]") {
    auto lp = buildTrivialLP();

    DualSimplexSolver solver;
    DualSimplexOptions opts = solver.getOptions();
    opts.primal_feasible_adaptive_refactor_stall_pivots = -7;
    opts.primal_feasible_adaptive_refactor_min_updates = -1;
    opts.primal_feasible_dual_progress_window = 0;
    opts.primal_feasible_refactor_cooldown = -9;
    opts.primal_feasible_dual_progress_improve_rel_tol = -1e-3;
    opts.lu_ft_drop_tolerance = -1.0;
    opts.auto_bfrt_min_cols = -123;
    opts.auto_bfrt_min_col_row_ratio = -5.0;
    solver.setOptions(opts);
    solver.load(lp);

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));
}

TEST_CASE("DualSimplex: enabled primal progress gate impacts degen3 run without errors",
          "[dual_simplex][netlib][time_limit][regression]") {
    std::string path = testDataDir() + "/netlib/degen3.mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance degen3 not downloaded");
    }

    auto lp = readMps(path);

    DualSimplexSolver disabled_solver;
    DualSimplexOptions disabled_opts = DualSimplexOptions::legacy();
    disabled_opts.max_solve_seconds = 1.0;
    disabled_opts.primal_feasible_dual_progress_window = 0;
    disabled_opts.primal_feasible_refactor_cooldown = 0;
    disabled_solver.setOptions(disabled_opts);
    disabled_solver.load(lp);
    const auto disabled_result = disabled_solver.solve();
    REQUIRE(disabled_result.status != Status::Error);

    DualSimplexSolver enabled_solver;
    DualSimplexOptions enabled_opts = DualSimplexOptions::legacy();
    enabled_opts.max_solve_seconds = 1.0;
    enabled_opts.primal_feasible_dual_progress_window = 1;
    enabled_opts.primal_feasible_refactor_cooldown = 0;
    enabled_opts.primal_feasible_adaptive_refactor_stall_pivots = 1;
    enabled_opts.primal_feasible_adaptive_refactor_min_updates = 0;
    enabled_solver.setOptions(enabled_opts);
    enabled_solver.load(lp);
    const auto enabled_result = enabled_solver.solve();

    REQUIRE(enabled_result.status != Status::Error);
    CHECK((enabled_result.status == Status::TimeLimit || enabled_result.status == Status::Optimal));
    CHECK(enabled_result.iterations > 100);
    CHECK(disabled_result.work_units > 0.0);
    CHECK(enabled_result.work_units > 0.0);
    const bool gate_has_effect =
        std::abs(enabled_result.work_units - disabled_result.work_units) > 1e-9;
    CHECK(gate_has_effect);
    if (enabled_result.status == Status::Optimal) {
        constexpr Real expected_obj = -9.8729400000e+02;
        Real denom = std::max(1.0, std::abs(expected_obj));
        Real rel_err = std::abs(enabled_result.objective - expected_obj) / denom;
        CHECK(rel_err < 1e-6);
    }
}

TEST_CASE("DualSimplex: enabled primal progress gate keeps degen2 solvable",
          "[dual_simplex][netlib][guardrail][regression]") {
    std::string path = testDataDir() + "/netlib/degen2.mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance degen2 not downloaded");
    }

    DualSimplexSolver solver;
    DualSimplexOptions opts = solver.getOptions();
    opts.max_solve_seconds = 15.0;
    opts.primal_feasible_dual_progress_window = 8;
    opts.primal_feasible_refactor_cooldown = 32;
    opts.primal_feasible_adaptive_refactor_stall_pivots = 32;
    opts.primal_feasible_adaptive_refactor_min_updates = 24;
    solver.setOptions(opts);
    solver.load(readMps(path));

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    constexpr Real expected_obj = -1.4351780000e+03;
    Real denom = std::max(1.0, std::abs(expected_obj));
    Real rel_err = std::abs(result.objective - expected_obj) / denom;
    CHECK(rel_err < 1e-6);
    CHECK(result.iterations > 0);
}

TEST_CASE("DualSimplex: default no-presolve handles degen2 and degen3 within time limit",
          "[dual_simplex][netlib][regression][no_presolve]") {
    struct NetlibCase {
        const char* name;
        Real expected_obj;
    };
    constexpr NetlibCase kCases[] = {
        {"degen2", -1.4351780000e+03},
        {"degen3", -9.8729400000e+02},
    };

    for (const auto& tc : kCases) {
        std::string path = testDataDir() + "/netlib/" + tc.name + ".mps.gz";
        if (!fs::exists(path)) {
            SKIP(std::string("Netlib instance missing: ") + tc.name);
        }

        DualSimplexSolver solver;
        DualSimplexOptions opts = solver.getOptions();
        opts.max_solve_seconds = 30.0;
        solver.setOptions(opts);
        solver.load(readMps(path));

        const auto result = solver.solve();
        INFO("instance=" << tc.name);
        REQUIRE(result.status == Status::Optimal);
        Real denom = std::max(1.0, std::abs(tc.expected_obj));
        Real rel_err = std::abs(result.objective - tc.expected_obj) / denom;
        CHECK(rel_err < 1e-6);
        CHECK(result.work_units > 0.0);
    }
}

TEST_CASE("DualSimplex: no-presolve #278 Netlib LPs solve within time limit",
          "[dual_simplex][netlib][regression][no_presolve]") {
    // All three used to stall past 120 s in degenerate pivots. pilot and
    // pilot87 needed the cost perturbation and the dual-feasibility repair
    // before each dual pivot (about 6 s and 9 s on one thread); cycle, whose
    // cold basis is primal feasible, needed bound perturbation to reach the
    // degenerate primal phase (#298, about 2 s).
    struct NetlibCase {
        const char* name;
        Real expected_obj;
    };
    constexpr NetlibCase kCases[] = {
        {"pilot", -5.5748972927e+02},
        {"pilot87", 3.0171034733e+02},
        {"cycle", -5.2263930249e+00},
    };

    for (const auto& tc : kCases) {
        std::string path = testDataDir() + "/netlib/" + tc.name + ".mps.gz";
        if (!fs::exists(path)) {
            SKIP(std::string("Netlib instance missing: ") + tc.name);
        }

        DualSimplexSolver solver;
        DualSimplexOptions opts = solver.getOptions();
        opts.max_solve_seconds = 60.0;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(readMps(path));

        const auto result = solver.solve();
        INFO("instance=" << tc.name);
        REQUIRE(result.status == Status::Optimal);
        Real denom = std::max(1.0, std::abs(tc.expected_obj));
        Real rel_err = std::abs(result.objective - tc.expected_obj) / denom;
        CHECK(rel_err < 1e-6);
    }
}

namespace {
// min -(1..6)·x  s.t.  x_{j+1} - x_j <= 0 (j < 5),  sum x <= 3,  x >= 0.
// The cold slack basis is primal feasible, its reduced costs cannot be
// fixed by bound flips (no upper bounds), and the chain rows sit at their
// zero sides, so the primal phase starts degenerate. The optimum, x_j = 0.5
// for all j at -10.5, has every row tight.
constexpr Index kChainCols = 6;
LpProblem chainLp() {
    constexpr Index n = kChainCols;
    LpProblem lp;
    lp.name = "chain";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj = {-1.0, -2.0, -3.0, -4.0, -5.0, -6.0};
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, kInf);
    lp.col_type.assign(n, VarType::Continuous);
    lp.num_rows = n;
    lp.row_lower.assign(n, -kInf);
    lp.row_upper.assign(n, 0.0);
    lp.row_upper[n - 1] = 3.0;
    std::vector<Real> values;
    std::vector<Index> col_indices;
    std::vector<Index> row_starts = {0};
    for (Index j = 0; j + 1 < n; ++j) {
        values.insert(values.end(), {-1.0, 1.0});
        col_indices.insert(col_indices.end(), {j, j + 1});
        row_starts.push_back(static_cast<Index>(values.size()));
    }
    for (Index j = 0; j < n; ++j) {
        values.push_back(1.0);
        col_indices.push_back(j);
    }
    row_starts.push_back(static_cast<Index>(values.size()));
    lp.matrix = SparseMatrix(n, n, values, col_indices, row_starts);
    return lp;
}
}  // namespace

TEST_CASE("Regression #298: an optimum reached under bound perturbation is a vertex",
          "[dual_simplex][regression]") {
    // With the stall threshold at one pivot the perturbation comes on at
    // once on chainLp()'s degenerate start, and pivots park leaving slacks on
    // the shrunken bounds. At the optimum every row is tight: each nonbasic
    // slack must be back on its true bound, so the rows hold with equality.
    // It used to keep a slack at ub - eps, a feasible point that is no vertex.
    constexpr Index n = kChainCols;
    const LpProblem lp = chainLp();
    DualSimplexSolver solver;
    DualSimplexOptions opts = DualSimplexOptions::legacy();
    opts.enable_bound_perturbation = true;
    opts.bound_perturbation_stall_pivots = 1;
    opts.bound_perturbation_magnitude = 1e-3;
    solver.setOptions(opts);
    solver.setVerbose(false);
    solver.load(lp);

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-10.5, 1e-12));
    const auto x = solver.getPrimalValues();
    REQUIRE(x.size() == static_cast<std::size_t>(n));
    for (Index j = 0; j < n; ++j) {
        INFO("column " << j);
        CHECK_THAT(x[j], WithinAbs(0.5, 1e-12));
    }

    // The degeneracy counters see the same solve (#422): it starts with a
    // degenerate primal pivot, the perturbation comes on, and dual pivots
    // repair the primal infeasibility its removal leaves.
    const auto& stats = solver.getDegeneracyStats();
    CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations == result.iterations);
    CHECK(stats.dual_pivots >= 1);
    CHECK(stats.primal_degenerate_pivots >= 1);
    CHECK(stats.max_degenerate_streak >= 1);
    CHECK(stats.bound_perturbation_activations >= 1);
}

// The inward perturbation throws a primal phase out (#843). chainLp()'s slack
// basis is primal feasible, so without it the solve is primal pivots only; at
// a stall threshold of one the first degenerate pivot shrinks the box, the
// basics on their bounds become infeasible and dual pivots must repair them.
// It is off by default and on in legacy().
TEST_CASE("DualSimplex: the inward stall perturbation sends a primal phase back to the dual",
          "[dual_simplex][degeneracy]") {
    CHECK_FALSE(DualSimplexOptions{}.enable_bound_perturbation);
    CHECK(DualSimplexOptions::legacy().enable_bound_perturbation);

    const LpProblem lp = chainLp();
    auto solveWith = [&](bool inward) {
        DualSimplexSolver solver;
        // legacy() has no box phase 1, which would take the primal phase's place.
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_cost_perturbation = false;
        opts.enable_bound_perturbation = inward;
        opts.bound_perturbation_stall_pivots = 1;
        opts.bound_perturbation_magnitude = 1e-3;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-10.5, 1e-9));
        return solver.getDegeneracyStats();
    };
    const auto off = solveWith(false);
    CHECK(off.bound_perturbation_activations == 0);
    CHECK(off.primal_degenerate_pivots >= 1);
    CHECK(off.dual_pivots == 0);
    const auto on = solveWith(true);
    CHECK(on.bound_perturbation_activations >= 1);
    CHECK(on.dual_pivots >= 1);
}

// The a priori outward bound perturbation (#425) on Beale's cycling example:
// the slack basis is primal feasible and degenerate, so the solve goes
// straight to the primal phase, where the perturbation comes on before the
// first pivot and off at the optimum. The stall trigger and the cost
// perturbation are off, so only the outward perturbation acts.
TEST_CASE("DualSimplex: outward bound perturbation solves Beale's cycling LP",
          "[dual_simplex][degeneracy]") {
    // min -3/4 x1 + 20 x2 - 1/2 x3 + 6 x4
    //   1/4 x1 -  8 x2 -     x3 + 9 x4 <= 0
    //   1/2 x1 - 12 x2 - 1/2 x3 + 3 x4 <= 0
    //                        x3        <= 1,  x >= 0;  optimum -5/4 at x1 = x3 = 1.
    LpProblem lp;
    lp.name = "beale";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-0.75, 20.0, -0.5, 6.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, kInf);
    lp.col_type.assign(4, VarType::Continuous);
    lp.num_rows = 3;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {0.0, 0.0, 1.0};
    lp.matrix = SparseMatrix(3, 4, {0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 1.0},
                             {0, 1, 2, 3, 0, 1, 2, 3, 2}, {0, 4, 8, 9});

    auto solveWith = [&](bool outward) {
        DualSimplexSolver solver;
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_bound_perturbation = false;
        opts.enable_cost_perturbation = false;
        opts.enable_primal_bound_perturbation = outward;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-1.25, 1e-9));
        // Feasible for the unperturbed LP.
        const auto x = solver.getPrimalValues();
        REQUIRE(x.size() == 4);
        for (Index j = 0; j < 4; ++j) {
            INFO("column " << j);
            CHECK(x[j] >= -1e-9);
        }
        CHECK(0.25 * x[0] - 8.0 * x[1] - x[2] + 9.0 * x[3] <= 1e-9);
        CHECK(0.5 * x[0] - 12.0 * x[1] - 0.5 * x[2] + 3.0 * x[3] <= 1e-9);
        CHECK(x[2] <= 1.0 + 1e-9);
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations ==
              result.iterations);
        CHECK(stats.bound_perturbation_activations == 0);
        return stats.primal_bound_perturbation_activations;
    };
    // Off by default: the option alone switches it on.
    CHECK_FALSE(DualSimplexOptions{}.enable_primal_bound_perturbation);
    CHECK(solveWith(false) == 0);
    CHECK(solveWith(true) == 1);
}

// The stall-triggered perturbation's outward mode (#426) on Beale's cycling
// example, with the stall threshold at one degenerate pivot: the first
// degenerate primal pivot switches it on, it widens the box and stays on
// until the optimum, where it comes off and the solution is a vertex of the
// unperturbed LP. The a priori perturbation (#425) and the cost
// perturbation are off, so only the stall path acts.
TEST_CASE("DualSimplex: outward stall perturbation solves Beale's cycling LP",
          "[dual_simplex][degeneracy]") {
    LpProblem lp;
    lp.name = "beale";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-0.75, 20.0, -0.5, 6.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, kInf);
    lp.col_type.assign(4, VarType::Continuous);
    lp.num_rows = 3;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {0.0, 0.0, 1.0};
    lp.matrix = SparseMatrix(3, 4, {0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 1.0},
                             {0, 1, 2, 3, 0, 1, 2, 3, 2}, {0, 4, 8, 9});

    auto solveWith = [&](bool outward) {
        DualSimplexSolver solver;
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_cost_perturbation = false;
        opts.enable_bound_perturbation = true;
        opts.bound_perturbation_outward = outward;
        opts.bound_perturbation_stall_pivots = 1;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-1.25, 1e-9));
        // The optimal vertex of the unperturbed LP, x1 = x3 = 1.
        const auto x = solver.getPrimalValues();
        REQUIRE(x.size() == 4);
        CHECK_THAT(x[0], WithinAbs(1.0, 1e-9));
        CHECK_THAT(x[1], WithinAbs(0.0, 1e-9));
        CHECK_THAT(x[2], WithinAbs(1.0, 1e-9));
        CHECK_THAT(x[3], WithinAbs(0.0, 1e-9));
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.primal_bound_perturbation_activations == 0);
        CHECK(stats.cleanup_budget_rejected == 0);
        return stats;
    };
    // Off by default: the option alone switches the mode.
    CHECK_FALSE(DualSimplexOptions{}.bound_perturbation_outward);
    CHECK(solveWith(false).bound_perturbation_activations >= 1);
    CHECK(solveWith(true).bound_perturbation_activations >= 1);
}

// The primal-phase stall trigger (#546) on Beale's cycling example, with the
// threshold at one degenerate primal pivot and every other perturbation off:
// the stall puts the outward perturbation on once, it comes off at the
// optimum, and the solution is the unperturbed LP's optimal vertex. At 0 the
// trigger is off, and with #426's outward stall mode on at one pivot too, the
// outward perturbation that mode puts on is not replaced.
TEST_CASE("DualSimplex: a stalled primal phase puts the outward perturbation on",
          "[dual_simplex][degeneracy]") {
    LpProblem lp;
    lp.name = "beale";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-0.75, 20.0, -0.5, 6.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, kInf);
    lp.col_type.assign(4, VarType::Continuous);
    lp.num_rows = 3;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {0.0, 0.0, 1.0};
    lp.matrix = SparseMatrix(3, 4, {0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 1.0},
                             {0, 1, 2, 3, 0, 1, 2, 3, 2}, {0, 4, 8, 9});

    auto solveWith = [&](Int stall_pivots, bool outward_stall_mode) {
        DualSimplexSolver solver;
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_cost_perturbation = false;
        opts.enable_bound_perturbation = outward_stall_mode;
        opts.bound_perturbation_outward = outward_stall_mode;
        if (outward_stall_mode) {
            opts.bound_perturbation_stall_pivots = 1;
        }
        opts.enable_primal_bound_perturbation = false;
        opts.primal_stall_perturbation_pivots = stall_pivots;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-1.25, 1e-9));
        const auto x = solver.getPrimalValues();
        REQUIRE(x.size() == 4);
        CHECK_THAT(x[0], WithinAbs(1.0, 1e-9));
        CHECK_THAT(x[1], WithinAbs(0.0, 1e-9));
        CHECK_THAT(x[2], WithinAbs(1.0, 1e-9));
        CHECK_THAT(x[3], WithinAbs(0.0, 1e-9));
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.primal_bound_perturbation_activations == 0);
        CHECK(stats.cleanup_budget_rejected == 0);
        if (outward_stall_mode) {
            CHECK(stats.bound_perturbation_activations >= 1);
        } else {
            CHECK(stats.bound_perturbation_activations == 0);
        }
        return stats.primal_stall_perturbation_activations;
    };
    // On by default, at a threshold no LP that does not stall reaches.
    CHECK(DualSimplexOptions{}.primal_stall_perturbation_pivots == 4096);
    CHECK(solveWith(0, false) == 0);
    CHECK(solveWith(1, false) == 1);
    // #426's outward stall mode is on first: the trigger leaves it as it is.
    CHECK(solveWith(1, true) == 0);
}

// Both stall modes on chainLp() (#426), threshold one degenerate pivot. The
// inward perturbation comes off at the first non-degenerate pivot and on
// again at the next degenerate one; the outward one stays on until the
// optimum, so it is switched on once.
TEST_CASE("DualSimplex: the outward stall perturbation stays on until the optimum",
          "[dual_simplex][degeneracy]") {
    const LpProblem lp = chainLp();
    auto solveWith = [&](bool outward) {
        DualSimplexSolver solver;
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_bound_perturbation = true;
        opts.bound_perturbation_outward = outward;
        opts.bound_perturbation_stall_pivots = 1;
        opts.bound_perturbation_magnitude = 1e-3;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-10.5, 1e-9));
        const auto x = solver.getPrimalValues();
        REQUIRE(x.size() == static_cast<std::size_t>(kChainCols));
        for (Index j = 0; j < kChainCols; ++j) {
            INFO("column " << j);
            CHECK_THAT(x[j], WithinAbs(0.5, 1e-9));
        }
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.primal_bound_perturbation_activations == 0);
        return stats.bound_perturbation_activations;
    };
    CHECK(solveWith(false) >= 2);
    CHECK(solveWith(true) == 1);
}

// A cleanup whose budget runs out on a basis infeasible for the unperturbed
// LP is not an optimum (#426). min -2x - y over x, y >= 0 and the rows
// x <= 1/2 - d, x + y <= 1, y <= 1/2 (d = 1e-3; the middle row is
// redundant, the optimum is x = 1/2 - d, y = 1/2). The outward perturbation
// (#425), at base 1e-2, widens the rows' bounds by 5.9e-3, 1.1e-3 and
// 4.3e-3 (its fixed hash, logicals 2 to 4), enough to make the middle row
// bind: the perturbed optimum has the first two rows' logicals nonbasic at
// their widened uppers. Put back on their true bounds they give
// y = 1 - x = 1/2 + d, over the last row's bound, so the solve enters a
// cleanup. With a one-iteration budget the cleanup runs out before its
// first pivot, which used to return that basis as Optimal.
TEST_CASE("DualSimplex: an exhausted cleanup on an infeasible basis is not optimal",
          "[dual_simplex][degeneracy]") {
    constexpr Real d = 1e-3;
    LpProblem lp;
    lp.name = "redundant_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-2.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type.assign(2, VarType::Continuous);
    lp.num_rows = 3;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {0.5 - d, 1.0, 0.5};
    lp.matrix = SparseMatrix(3, 2, {1.0, 1.0, 1.0, 1.0}, {0, 0, 1, 1}, {0, 1, 3, 4});

    auto solveWith = [&](Int cleanup_limit) {
        DualSimplexSolver solver;
        DualSimplexOptions opts = DualSimplexOptions::legacy();
        opts.enable_cost_perturbation = false;
        opts.enable_bound_perturbation = false;
        opts.enable_primal_bound_perturbation = true;
        opts.primal_bound_perturbation_base = 1e-2;
        opts.bound_perturbation_cleanup_iter_limit = cleanup_limit;
        solver.setOptions(opts);
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-2.0 * (0.5 - d) - 0.5, 1e-9));
        const auto x = solver.getPrimalValues();
        REQUIRE(x.size() == 2);
        CHECK_THAT(x[0], WithinAbs(0.5 - d, 1e-9));
        CHECK_THAT(x[1], WithinAbs(0.5, 1e-9));
        const auto stats = solver.getDegeneracyStats();
        CHECK(stats.primal_bound_perturbation_activations == 1);
        CHECK(stats.cleanup_phases >= 1);
        CHECK(stats.cleanup_budget_exhausted == 0);
        return stats.cleanup_budget_rejected;
    };
    CHECK(solveWith(500) == 0);
    CHECK(solveWith(1) >= 1);
}

// Regression #676: in the unscaled clean-up the only BFRT candidate has a
// dual slack near 1.4e9, which absorbs Td, so the Harris bound times its
// alpha fell an ulp short of the slack and no group formed. Each refactor
// found the same row: a million retries, then the scaled point, 7e-6 off r0,
// stood as Optimal. The exact optimum is from an exact rational simplex.
TEST_CASE("DualSimplex: a Harris bound that loses Td to round-off still forms a group",
          "[dual_simplex][harris][bfrt]") {
    LpProblem lp;
    lp.name = "issue676";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {7.0, -1000000.0, -7.0};
    lp.col_lower = {-kInf, 1.0, 0.5};
    lp.col_upper = {-48.0, kInf, 100.501};
    lp.col_type.assign(3, VarType::Continuous);
    lp.num_rows = 3;
    lp.row_lower = {-kInf, -5007.004997, -kInf};
    lp.row_upper = {-5048.99, kInf, 49000000.0005};
    lp.matrix = SparseMatrix(3, 3, {1.0, 0.01, -10000.0, -7.0, -10000.0, -1000000.0, 0.001},
                             {0, 1, 2, 1, 2, 0, 2}, {0, 3, 5, 7});

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    constexpr Real kOptimum = -1001059.3388017486;
    CHECK_THAT(result.objective, WithinRel(kOptimum, 1e-9));
    CHECK(result.iterations <= 10);
    CHECK(solver.getDegeneracyStats().retry_iterations == 0);
    const auto x = solver.getPrimalValues();
    REQUIRE(x.size() == 3);
    CHECK_THAT(x[0], WithinAbs(-49.0, 1e-9));
    CHECK_THAT(x[1], WithinAbs(1.00071283880175, 1e-9));
    CHECK_THAT(x[2], WithinAbs(0.50000000071284, 1e-9));
    // r0 holds absolutely, not only relatively.
    CHECK(x[0] + 0.01 * x[1] - 10000.0 * x[2] <= -5048.99 + 1e-9);
}

// The degeneracy counters (#422) add up on a cold dual-phase solve and start
// again with the next solve().
TEST_CASE("DualSimplex: degeneracy stats count a cold solve's pivots",
          "[dual_simplex][degeneracy]") {
    // min x + 2y, x + y >= 1, x + 2y >= 1.5, x, y >= 0: the slack basis is dual
    // feasible and primal infeasible, so the solve starts in the dual phase.
    LpProblem lp;
    lp.name = "two_covers";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {1.0, 1.5};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 2, {1.0, 1.0, 1.0, 2.0}, {0, 1, 0, 1}, {0, 2, 4});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto first = solver.solve();
    REQUIRE(first.status == Status::Optimal);
    CHECK_THAT(first.objective, WithinAbs(1.5, 1e-9));
    const auto stats = solver.getDegeneracyStats();
    CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations == first.iterations);
    CHECK(stats.dual_pivots > 0);
    CHECK(stats.cost_perturbed);
    CHECK(stats.cost_perturbation_removals >= 1);
    CHECK(stats.bound_perturbation_activations == 0);
    CHECK(stats.cost_shifted_columns == 0);  // the slack basis is dual feasible

    // A warm re-solve from the optimal basis takes no pivots and no cold-start
    // perturbation, so the counters read zero again.
    const auto second = solver.solve();
    REQUIRE(second.status == Status::Optimal);
    const auto& again = solver.getDegeneracyStats();
    CHECK(second.iterations == 0);
    CHECK(again.dual_pivots == 0);
    CHECK(again.primal_pivots == 0);
    CHECK_FALSE(again.cost_perturbed);
}

TEST_CASE("DualSimplex: degeneracy stats count the phase-1 cost shifts",
          "[dual_simplex][degeneracy]") {
    // min -x - 2y, x + y <= 1, x, y >= 0: both columns have only a lower bound
    // and a wrong-sign reduced cost on the slack basis, so the cold start
    // shifts their costs (#535).
    LpProblem lp;
    lp.name = "one_pack";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 2, {1.0, 1.0}, {0, 1}, {0, 2});
    DualSimplexSolver solver;
    solver.setOptions(DualSimplexOptions::legacy());
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-2.0, 1e-9));
    const auto& stats = solver.getDegeneracyStats();
    CHECK(stats.cost_shifted_columns == 2);
    CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations == result.iterations);
}

TEST_CASE("DualSimplex: the box phase 1 reaches the optimum without cost shifts",
          "[dual_simplex][degeneracy]") {
    // The LP above: on the slack basis both lower-only columns are dual
    // infeasible. The box pass (x, y in [0, 1], the row in [-1, 0]) ends on a
    // basis whose reduced costs ask only for bounds the true LP has, so the
    // main pass shifts nothing and takes no primal pivot (#539).
    LpProblem lp;
    lp.name = "one_pack_box";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 2, {1.0, 1.0}, {0, 1}, {0, 2});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    auto opts = solver.getOptions();
    opts.box_phase1 = true;
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-2.0, 1e-9));
    const auto primal = solver.getPrimalValues();
    CHECK_THAT(primal[0], WithinAbs(0.0, 1e-9));
    CHECK_THAT(primal[1], WithinAbs(1.0, 1e-9));
    const auto& stats = solver.getDegeneracyStats();
    CHECK(stats.cost_shifted_columns == 0);
    CHECK(stats.primal_pivots == 0);
    CHECK(stats.box_phase1_iterations > 0);
    CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations == result.iterations);
    // The box pass stops at its perturbed optimum without taking it off; the
    // main pass perturbs afresh, so a perturbation comes off once, at the
    // main pass's optimum.
    CHECK(stats.cost_perturbed);
    CHECK(stats.cost_perturbation_removals == 1);
}

TEST_CASE("DualSimplex: the box phase 1 maps free, upper-only, boxed and equality bounds",
          "[dual_simplex][degeneracy]") {
    // min x - y + 2z, x + y + z = 4, x - y >= -2, y + z <= 6, x free, y <= 5,
    // 0 <= z <= 3. The free x with c = 1 makes the slack basis dual
    // infeasible, so the box pass runs. Optimum -2 at (1, 3, 0).
    LpProblem lp;
    lp.name = "box_mix";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, -1.0, 2.0};
    lp.col_lower = {-kInf, -kInf, 0.0};
    lp.col_upper = {kInf, 5.0, 3.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.num_rows = 3;
    lp.row_lower = {4.0, -2.0, -kInf};
    lp.row_upper = {4.0, kInf, 6.0};
    // CSR rows: [1 1 1], [1 -1 0], [0 1 1].
    lp.matrix = SparseMatrix(3, 3, {1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0}, {0, 1, 2, 0, 1, 1, 2},
                             {0, 3, 5, 7});
    for (const bool box : {false, true}) {
        CAPTURE(box);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = solver.getOptions();
        opts.box_phase1 = box;
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-2.0, 1e-9));
        const auto primal = solver.getPrimalValues();
        CHECK_THAT(primal[0], WithinAbs(1.0, 1e-9));
        CHECK_THAT(primal[1], WithinAbs(3.0, 1e-9));
        CHECK_THAT(primal[2], WithinAbs(0.0, 1e-9));
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations ==
              result.iterations);
        // The free x makes the slack basis dual infeasible: the box pass runs.
        CHECK((stats.box_phase1_iterations > 0) == box);
    }
}

TEST_CASE("DualSimplex: the box phase 1 is skipped on a dual feasible slack basis",
          "[dual_simplex][degeneracy]") {
    // min x + 2y over x + y >= 1, x + 2y >= 1.5, x, y >= 0: the slack basis is
    // dual feasible, so the option changes nothing.
    LpProblem lp;
    lp.name = "cover_box";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {1.0, 1.5};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 2, {1.0, 1.0, 1.0, 2.0}, {0, 1, 0, 1}, {0, 2, 4});
    Int iterations[2] = {0, 0};
    for (const bool box : {false, true}) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = solver.getOptions();
        opts.box_phase1 = box;
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(1.5, 1e-9));
        CHECK(solver.getDegeneracyStats().box_phase1_iterations == 0);
        iterations[box ? 1 : 0] = result.iterations;
    }
    CHECK(iterations[0] == iterations[1]);
}

namespace {

// A set cover over four elements, min 1'x over x_i >= 0 covering each
// element once, solved by singletons: optimum 4 with y = 1 on every row.
LpProblem singletonCover() {
    LpProblem lp;
    lp.name = "singleton_cover";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {1.0, 1.0, 1.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, kInf, kInf};
    lp.col_type.assign(4, VarType::Continuous);
    lp.num_rows = 4;
    lp.row_lower = {1.0, 1.0, 1.0, 1.0};
    lp.row_upper = {kInf, kInf, kInf, kInf};
    lp.matrix = SparseMatrix(4, 4, {1.0, 1.0, 1.0, 1.0}, {0, 1, 2, 3}, {0, 1, 2, 3, 4});
    return lp;
}

}  // namespace

TEST_CASE("DualSimplex: the warm box phase 1 keeps a re-solve after addCols off the primal phase",
          "[dual_simplex][degeneracy][warm]") {
    // Column generation's re-solve (#664): the optimal singleton basis stays
    // primal feasible after addCols, but the new pairs {0,1}, {2,3} (cost
    // 1.2, d = -0.8) and the quad {0,1,2,3} (cost 2.5, d = -1.5) are dual
    // infeasible and have no upper bound. Warm, the default takes primal
    // pivots for them; with warm_box_phase1 the box pass and the main pass
    // reach the same optimum, 2.4 on the two pairs, with dual pivots alone.
    // Through setBasis on a fresh solver too, which leaves no factors, so the
    // check factorizes the basis itself.
    const std::vector<Index> starts = {0, 2, 4};
    const std::vector<Index> indices = {0, 1, 2, 3, 0, 1, 2, 3};
    const std::vector<Real> values(8, 1.0);
    const std::vector<Real> obj = {1.2, 1.2, 2.5};
    const std::vector<Real> lower(3, 0.0);
    const std::vector<Real> upper(3, kInf);
    for (const bool via_set_basis : {false, true}) {
        for (const bool warm_box : {false, true}) {
            CAPTURE(via_set_basis, warm_box);
            DualSimplexSolver solver;
            solver.setVerbose(false);
            auto opts = solver.getOptions();
            opts.warm_box_phase1 = warm_box;
            solver.setOptions(opts);
            solver.load(singletonCover());
            if (via_set_basis) {
                DualSimplexSolver first;
                first.setVerbose(false);
                first.load(singletonCover());
                REQUIRE(first.solve().status == Status::Optimal);
                solver.setBasis(first.getBasis());
            } else {
                REQUIRE(solver.solve().status == Status::Optimal);
            }
            solver.addCols(starts, indices, values, obj, lower, upper);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(2.4, 1e-9));
            const auto& stats = solver.getDegeneracyStats();
            CHECK_FALSE(solver.basisStartStats().cold_start);
            CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations ==
                  result.iterations);
            if (warm_box) {
                CHECK(stats.box_phase1_iterations > 0);
                CHECK(stats.primal_pivots == 0);
            } else {
                CHECK(stats.box_phase1_iterations == 0);
                CHECK(stats.primal_pivots > 0);
            }
        }
    }
}

TEST_CASE("DualSimplex: the warm box phase 1 runs when only a logical is dual infeasible",
          "[dual_simplex][degeneracy][warm]") {
    // Row 0 of the singleton cover loses its lower bound: its logical, at
    // that bound with d = y_0 = 1, now lacks the bound it asks for, and no
    // structural is dual infeasible. x_0 drops to 0: optimum 3.
    for (const bool warm_box : {false, true}) {
        CAPTURE(warm_box);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = solver.getOptions();
        opts.warm_box_phase1 = warm_box;
        solver.setOptions(opts);
        solver.load(singletonCover());
        REQUIRE(solver.solve().status == Status::Optimal);
        solver.setRowBounds(0, -kInf, kInf);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(3.0, 1e-9));
        const auto& stats = solver.getDegeneracyStats();
        CHECK(stats.dual_pivots + stats.primal_pivots + stats.retry_iterations ==
              result.iterations);
        if (warm_box) {
            CHECK(stats.box_phase1_iterations > 0);
            CHECK(stats.primal_pivots == 0);
        } else {
            CHECK(stats.box_phase1_iterations == 0);
        }
    }
}

TEST_CASE("DualSimplex: the warm box phase 1 is skipped when flips settle the warm start",
          "[dual_simplex][degeneracy][warm]") {
    // The same re-solve with columns that no lacking bound makes dual infeasible:
    // a boxed pair (0 <= x <= 1, d = -0.8), which a bound flip settles, and an
    // unattractive lower-only pair (cost 3, d = 1). The option changes
    // nothing.
    const std::vector<Index> starts = {0, 2};
    const std::vector<Index> indices = {0, 1, 2, 3};
    const std::vector<Real> values(4, 1.0);
    const std::vector<Real> obj = {1.2, 3.0};
    const std::vector<Real> lower(2, 0.0);
    const std::vector<Real> upper = {1.0, kInf};
    Int iterations[2] = {0, 0};
    Real objective[2] = {0.0, 0.0};
    for (const bool warm_box : {false, true}) {
        CAPTURE(warm_box);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = solver.getOptions();
        opts.warm_box_phase1 = warm_box;
        solver.setOptions(opts);
        solver.load(singletonCover());
        REQUIRE(solver.solve().status == Status::Optimal);
        solver.addCols(starts, indices, values, obj, lower, upper);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(3.2, 1e-9));
        CHECK(solver.getDegeneracyStats().box_phase1_iterations == 0);
        iterations[warm_box ? 1 : 0] = result.iterations;
        objective[warm_box ? 1 : 0] = result.objective;
    }
    CHECK(iterations[0] == iterations[1]);
    CHECK(objective[0] == objective[1]);
}

TEST_CASE("DualSimplex: warm_box_phase1 is on by default and off in legacy()", "[dual_simplex]") {
    CHECK(DualSimplexOptions{}.warm_box_phase1);
    CHECK_FALSE(DualSimplexOptions::legacy().warm_box_phase1);
}

// The stall-triggered cost perturbation (#427) on a warm start. A covering
// LP, min c'x over sum_{j in S_i} x_j >= 1, 0 <= x <= 1, with a zero cost on
// every fourth column: solved first with the rows slack (row lower 0), then
// warm with the rows raised to 1. The zero-cost columns enter on zero dual
// steps, a run of 11 with the option off.
TEST_CASE("DualSimplex: a warm start that stalls recovers under the stall cost perturbation",
          "[dual_simplex][degeneracy]") {
    constexpr Index m = 30;
    constexpr Index n = 40;
    LpProblem lp;
    lp.name = "warm_cover";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.resize(n);
    for (Index j = 0; j < n; ++j) {
        lp.obj[j] = j % 4 == 0 ? 0.0 : 1.0;
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Continuous);
    lp.row_lower.assign(m, 0.0);
    lp.row_upper.assign(m, kInf);
    std::vector<Triplet> trips;
    unsigned s = 11;
    for (Index i = 0; i < m; ++i) {
        for (Index j = 0; j < n; ++j) {
            s = s * 1103515245u + 12345u;
            if (((s >> 16) & 7u) < 2u) {
                trips.push_back({i, j, 1.0});
            }
        }
    }
    lp.matrix = SparseMatrix(m, n, std::move(trips));

    // The optimum of the raised LP, from a cold solve.
    LpProblem raised = lp;
    raised.row_lower.assign(m, 1.0);
    DualSimplexSolver cold;
    cold.setVerbose(false);
    cold.load(raised);
    const auto cold_result = cold.solve();
    REQUIRE(cold_result.status == Status::Optimal);

    struct Warm {
        LpResult result;
        DualSimplexSolver::DegeneracyStats stats;
        std::vector<Real> x;
    };
    auto solveWarm = [&](bool stall, bool at_start = false, Real raised_to = 1.0) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.enable_stall_cost_perturbation = stall;
        opts.cost_perturbation_stall_pivots = 4;
        opts.warm_cost_perturbation = at_start;
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        for (Index i = 0; i < m; ++i) {
            solver.setRowBounds(i, raised_to, kInf);
        }
        Warm w{solver.solve(), solver.getDegeneracyStats(), solver.getPrimalValues()};
        return w;
    };
    // Off by default: the option alone switches it on.
    CHECK_FALSE(DualSimplexOptions{}.enable_stall_cost_perturbation);
    const Warm off = solveWarm(false);
    const Warm on = solveWarm(true);
    REQUIRE(off.result.status == Status::Optimal);
    REQUIRE(on.result.status == Status::Optimal);
    CHECK_FALSE(off.stats.cost_perturbed);
    CHECK_FALSE(on.stats.cost_perturbed);
    CHECK(off.stats.stall_cost_perturbations == 0);
    CHECK(off.stats.max_dual_zero_step_streak >= 8);
    // The stall fires, ends the run of zero steps, and comes off at the
    // optimum, which is the cold one's and feasible for the unperturbed LP.
    CHECK(on.stats.stall_cost_perturbations >= 1);
    CHECK(on.stats.cost_perturbation_removals >= 1);
    CHECK(on.stats.max_dual_zero_step_streak < off.stats.max_dual_zero_step_streak);
    CHECK_THAT(on.result.objective, WithinAbs(cold_result.objective, 1e-9));
    CHECK_THAT(off.result.objective, WithinAbs(cold_result.objective, 1e-9));
    REQUIRE(on.x.size() == static_cast<std::size_t>(n));
    Real cx = 0.0;
    for (Index j = 0; j < n; ++j) {
        INFO("column " << j);
        CHECK(on.x[j] >= -1e-9);
        CHECK(on.x[j] <= 1.0 + 1e-9);
        cx += lp.obj[j] * on.x[j];
    }
    CHECK_THAT(cx, WithinAbs(on.result.objective, 1e-9));
    for (Index i = 0; i < m; ++i) {
        INFO("row " << i);
        Real ax = 0.0;
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            ax += row.values[p] * on.x[row.indices[p]];
        }
        CHECK(ax >= 1.0 - 1e-9);
    }

    // Perturbed at the warm start instead (#988): fewer zero steps, the same
    // optimum, and nothing left of the perturbation in it.
    CHECK_FALSE(DualSimplexOptions{}.warm_cost_perturbation);
    const Warm start = solveWarm(false, true);
    REQUIRE(start.result.status == Status::Optimal);
    CHECK(start.stats.cost_perturbed);
    CHECK(start.stats.cost_perturbation_removals >= 1);
    CHECK(start.stats.dual_zero_steps < off.stats.dual_zero_steps);
    CHECK_THAT(start.result.objective, WithinAbs(cold_result.objective, 1e-9));
    // A start this near the optimum is left alone, as in HiGHS.
    const Warm near = solveWarm(false, true, 5e-4);
    REQUIRE(near.result.status == Status::Optimal);
    CHECK(near.stats.dual_pivots > 0);
    CHECK_FALSE(near.stats.cost_perturbed);
}

TEST_CASE("DualSimplex: a warm start without a nonbasic column has no cost to perturb",
          "[dual_simplex][degeneracy]") {
    // min x + y, x >= 1, y >= 1 and x + y >= 0, all of them rows: at the optimum
    // both columns are basic. Then x + y >= 3 cuts it off.
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.num_rows = 3;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type.assign(2, VarType::Continuous);
    lp.row_lower = {1.0, 1.0, 0.0};
    lp.row_upper.assign(3, kInf);
    lp.matrix = SparseMatrix(3, 2, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 0, 1.0}, {2, 1, 1.0}});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions options = solver.getOptions();
    options.warm_cost_perturbation = true;
    solver.setOptions(options);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto basis = solver.getBasis();
    REQUIRE(basis[0] == BasisStatus::Basic);
    REQUIRE(basis[1] == BasisStatus::Basic);
    solver.setRowBounds(2, 3.0, kInf);
    const LpResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(3.0, 1e-9));
    CHECK(solver.getDegeneracyStats().dual_pivots > 0);
    // Not marked as perturbed, which would switch the hard-stall guard off.
    CHECK_FALSE(solver.getDegeneracyStats().cost_perturbed);
}

// The hard-stall guard (#640): a restart from the solver's own intermediate
// basis, on an LP with 2 nonzero costs over 600 columns. The cold solve is
// perturbed; the restart, loaded with setBasis into a fresh solver, is not,
// and almost every reduced cost is 0. Seed 48, restarted at half the cold
// count, was picked because without the guard it took zero dual steps until
// the limit (24209 of 24210 pivots at 30 times the cold count, in a Release
// build). The guard-off arm asserts only the run the guard needs, as another
// build may pivot differently; at the defaults the restart ends at the cold
// optimum within 3 times the cold count (591 pivots against 807 when picked).
TEST_CASE("DualSimplex: a restart from an intermediate basis escapes a zero dual step stall",
          "[dual_simplex][degeneracy]") {
    constexpr Index m = 400;
    constexpr Index n = 600;
    uint32_t s = 48;
    auto next = [&s]() {
        s = s * 1103515245u + 12345u;
        return (s >> 16) & 0x7fffu;
    };
    LpProblem lp;
    lp.name = "warm_stall";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.assign(n, 0.0);
    for (int k = 0; k < 2; ++k) {
        const Real cost = 0.1 + static_cast<Real>(next() % 8u) * 0.1;
        lp.obj[next() % static_cast<uint32_t>(n)] = cost;
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Continuous);
    // Equality rows (two in three) and >= rows, all satisfied by a random
    // point in the box, three +-1 entries per column.
    std::vector<Real> x0(n);
    for (Index j = 0; j < n; ++j) {
        x0[j] = static_cast<Real>(next() % 1000u) / 1000.0;
    }
    std::vector<Triplet> trips;
    std::vector<Real> activity(m, 0.0);
    for (Index j = 0; j < n; ++j) {
        for (int k = 0; k < 3; ++k) {
            const auto i = static_cast<Index>(next() % static_cast<uint32_t>(m));
            const Real v = (next() % 2u) != 0u ? 1.0 : -1.0;
            trips.push_back({i, j, v});
            activity[i] += v * x0[j];
        }
    }
    lp.matrix = SparseMatrix(m, n, std::move(trips));
    lp.row_lower.resize(m);
    lp.row_upper.resize(m);
    for (Index i = 0; i < m; ++i) {
        if (next() % 3u == 0u) {
            lp.row_lower[i] = activity[i] - 0.1;
            lp.row_upper[i] = kInf;
        } else {
            lp.row_lower[i] = activity[i];
            lp.row_upper[i] = activity[i];
        }
    }

    DualSimplexSolver cold;
    cold.setVerbose(false);
    cold.load(lp);
    const LpResult cold_result = cold.solve();
    REQUIRE(cold_result.status == Status::Optimal);
    REQUIRE(cold.getDegeneracyStats().cost_perturbed);
    const Int cold_iters = cold_result.iterations;
    REQUIRE(cold_iters > 100);

    DualSimplexSolver partial;
    partial.setVerbose(false);
    partial.setIterationLimit((cold_iters + 1) / 2);
    partial.load(lp);
    REQUIRE(partial.solve().status == Status::IterLimit);
    const std::vector<BasisStatus> basis = partial.getBasis();

    auto restart = [&](Int hard_stall_pivots) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.cost_perturbation_hard_stall_pivots = hard_stall_pivots;
        solver.setOptions(opts);
        solver.setIterationLimit(10 * cold_iters);
        solver.load(lp);
        solver.setBasis(basis);
        const LpResult result = solver.solve();
        return std::pair{result, solver.getDegeneracyStats()};
    };
    CHECK(DualSimplexOptions{}.cost_perturbation_hard_stall_pivots == 128);
    CHECK(DualSimplexOptions::legacy().cost_perturbation_hard_stall_pivots == 128);

    const auto [off, off_stats] = restart(0);
    CHECK(off_stats.max_dual_zero_step_streak >= 128);
    CHECK(off_stats.stall_cost_perturbations == 0);

    const auto [on, on_stats] = restart(DualSimplexOptions{}.cost_perturbation_hard_stall_pivots);
    REQUIRE(on.status == Status::Optimal);
    CHECK_FALSE(on_stats.cost_perturbed);
    CHECK(on_stats.stall_cost_perturbations >= 1);
    CHECK(on_stats.cost_perturbation_removals >= 1);
    CHECK(on.iterations <= 3 * cold_iters);
    CHECK_THAT(on.objective, WithinRel(cold_result.objective, 1e-6));
}

// The hard-stall guard with every cost zero (#805): the perturbation's base
// was 0 there, so neither the entry's nor the guard's moved a cost, and every
// dual step was zero, on fhnw-sq2 up to the 1M cap. The LP is the relaxation
// of an order-5 magic square, of that instance's shape: 625 assignment columns
// and the 25 cells' values. On the MIP's LP options it took zero steps to any
// limit tried without the guard, and 1155 pivots with it, 737 of them before
// it fired (a Release build). The guard-off arm asserts only the run the guard
// needs, as another build may pivot differently.
TEST_CASE("DualSimplex: the stall guard perturbs an LP with every cost zero",
          "[dual_simplex][degeneracy]") {
    constexpr Index k = 5;
    const Index cells = k * k;
    const Index n = cells * cells + cells;
    const Index m = 3 * cells + 2 * k + 2;
    std::vector<Triplet> trips;
    for (Index c = 0; c < cells; ++c) {
        for (Index v = 0; v < cells; ++v) {
            const Index j = c * cells + v;
            trips.push_back({c, j, 1.0});
            trips.push_back({cells + v, j, 1.0});
            trips.push_back({2 * cells + c, j, static_cast<Real>(v + 1)});
        }
        const Index value = cells * cells + c;
        trips.push_back({2 * cells + c, value, -1.0});
        trips.push_back({3 * cells + c / k, value, 1.0});
        trips.push_back({3 * cells + k + c % k, value, 1.0});
        if (c / k == c % k) {
            trips.push_back({3 * cells + 2 * k, value, 1.0});
        }
        if (c / k + c % k == k - 1) {
            trips.push_back({3 * cells + 2 * k + 1, value, 1.0});
        }
    }
    LpProblem lp;
    lp.name = "magic_square";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.assign(n, 0.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    std::fill(lp.col_lower.begin() + cells * cells, lp.col_lower.end(), 1.0);
    std::fill(lp.col_upper.begin() + cells * cells, lp.col_upper.end(), static_cast<Real>(cells));
    lp.col_type.assign(n, VarType::Continuous);
    lp.matrix = SparseMatrix(m, n, std::move(trips));
    lp.row_lower.assign(m, 1.0);
    std::fill(lp.row_lower.begin() + 2 * cells, lp.row_lower.begin() + 3 * cells, 0.0);
    std::fill(lp.row_lower.begin() + 3 * cells, lp.row_lower.end(),
              static_cast<Real>(k * (cells + 1)) / 2.0);
    lp.row_upper = lp.row_lower;
    auto run = [&](Int hard_stall_pivots) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = DualSimplexOptions::legacy();
        opts.cost_perturbation_hard_stall_pivots = hard_stall_pivots;
        solver.setOptions(opts);
        solver.setIterationLimit(10 * (n + m));
        solver.load(lp);
        const LpResult result = solver.solve();
        return std::pair{result, solver.getDegeneracyStats()};
    };
    const auto [off, off_stats] = run(0);
    CHECK(off_stats.max_dual_zero_step_streak > n + m);
    CHECK(off_stats.stall_cost_perturbations == 0);

    const auto [on, on_stats] = run(DualSimplexOptions{}.cost_perturbation_hard_stall_pivots);
    REQUIRE(on.status == Status::Optimal);
    CHECK_THAT(on.objective, WithinAbs(0.0, 1e-9));
    // Not perturbed at entry; the guard waits for rows + columns zero steps.
    CHECK_FALSE(on_stats.cost_perturbed);
    CHECK(on_stats.max_dual_zero_step_streak == n + m);
    CHECK(on_stats.stall_cost_perturbations >= 1);
    CHECK(on_stats.cost_perturbation_removals >= 1);

    // A warm start waits for the guard's own number of them (#1096), here one
    // from the basis that a cold solve cut short at 100 pivots leaves.
    DualSimplexSolver warm;
    warm.setVerbose(false);
    warm.setOptions(DualSimplexOptions::legacy());
    warm.setIterationLimit(100);
    warm.load(lp);
    REQUIRE(warm.solve().status == Status::IterLimit);
    warm.setIterationLimit(10 * (n + m));
    const LpResult warm_result = warm.solve();
    REQUIRE(warm_result.status == Status::Optimal);
    CHECK_THAT(warm_result.objective, WithinAbs(0.0, 1e-9));
    const auto& warm_stats = warm.getDegeneracyStats();
    CHECK(warm_stats.max_dual_zero_step_streak ==
          DualSimplexOptions{}.cost_perturbation_hard_stall_pivots);
    CHECK(warm_stats.stall_cost_perturbations >= 1);
    CHECK(warm_stats.cost_perturbation_removals >= 1);
}

// A stall on the logicals (#1078). The columns are free, so once basic they
// stay so and only logicals are left nonbasic: the guard's moves of the
// structurals change nothing, and every dual step is zero. The one cost is on a
// bounded column. The rows are ranged, 0.5 wide, with four +-1 entries, and
// hold at an integer point. With the MIP's LP options and no perturbation at
// entry, 9 of the seeds 1 to 10 took zero steps to a limit of 20 (rows +
// columns), the guard spent (a Release build); seed 9 is one of them whose
// optimum is not 0. With the option the guard fires once more, on the logicals,
// after rows + columns further zero steps. The arm without it asserts only a
// run well past that, as another build may pivot differently.
TEST_CASE("DualSimplex: the spent stall guard ends a stall on the logicals",
          "[dual_simplex][degeneracy]") {
    constexpr Index n = 300;
    constexpr Index m = 600;
    uint32_t s = 9;
    auto next = [&s]() {
        s = s * 1103515245u + 12345u;
        return s >> 16;
    };
    LpProblem lp;
    lp.name = "logical_stall";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.assign(n, 0.0);
    lp.obj[0] = 1.0;
    lp.col_lower.assign(n, -kInf);
    lp.col_lower[0] = 0.0;
    lp.col_upper.assign(n, kInf);
    lp.col_type.assign(n, VarType::Continuous);
    std::vector<Real> x0(n);
    for (Index j = 0; j < n; ++j) {
        x0[j] = static_cast<Real>(next() % 21u) - 10.0;
    }
    x0[0] = 1.0;
    std::vector<Triplet> trips;
    lp.row_lower.resize(m);
    lp.row_upper.resize(m);
    for (Index i = 0; i < m; ++i) {
        Real activity = 0.0;
        for (int k = 0; k < 4; ++k) {
            const auto j = static_cast<Index>(next() % static_cast<uint32_t>(n));
            const Real v = (next() % 2u) != 0u ? 1.0 : -1.0;
            trips.push_back({i, j, v});
            activity += v * x0[j];
        }
        lp.row_lower[i] = activity - 0.5 * static_cast<Real>(next() % 101u) / 100.0;
        lp.row_upper[i] = lp.row_lower[i] + 0.5;
    }
    lp.matrix = SparseMatrix(m, n, std::move(trips));

    DualSimplexSolver reference;
    reference.setVerbose(false);
    reference.load(lp);
    const LpResult expected = reference.solve();
    REQUIRE(expected.status == Status::Optimal);

    auto run = [&](bool logicals) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        auto opts = DualSimplexOptions::mip();
        opts.enable_cost_perturbation = false;
        opts.stall_cost_perturbation_logicals = logicals;
        solver.setOptions(opts);
        solver.setIterationLimit(20 * (n + m));
        solver.load(lp);
        const LpResult result = solver.solve();
        return std::pair{result, solver.getDegeneracyStats()};
    };
    CHECK(DualSimplexOptions{}.stall_cost_perturbation_logicals);
    CHECK(DualSimplexOptions::mip().stall_cost_perturbation_logicals);
    const auto [off, off_stats] = run(false);
    CHECK(off_stats.max_dual_zero_step_streak >= 3000);
    const int max_activations = DualSimplexOptions{}.cost_perturbation_stall_max_activations;
    CHECK(off_stats.stall_cost_perturbations >= max_activations);

    const auto [on, on_stats] = run(true);
    REQUIRE(on.status == Status::Optimal);
    CHECK_THAT(on.objective, WithinAbs(expected.objective, 1e-6));
    CHECK_FALSE(on_stats.cost_perturbed);
    CHECK(on_stats.stall_cost_perturbations > max_activations);
    CHECK(on_stats.cost_perturbation_removals >= 1);
    CHECK(on_stats.max_dual_zero_step_streak < 3000);
}

// The cost perturbation's shape variants (#428), each opt-in, on a cold
// covering LP with zero costs on every third column and the rest spread over
// 1..1000 (so the HiGHS shape damps C and ByTheBook does not): every variant,
// alone and together, is applied, comes off, and ends at the unperturbed
// optimum with a feasible x. Two seeds take different paths, and on the same
// LP with every cost zero only ByTheBook perturbs.
TEST_CASE("DualSimplex: cost perturbation shape variants reach the unperturbed optimum",
          "[dual_simplex][degeneracy]") {
    constexpr Index m = 30;
    constexpr Index n = 45;
    LpProblem lp;
    lp.name = "cover_shapes";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.resize(n);
    for (Index j = 0; j < n; ++j) {
        lp.obj[j] = j % 3 == 0 ? 0.0 : static_cast<Real>(1 + (j * 37) % 1000);
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Continuous);
    lp.row_lower.assign(m, 1.0);
    lp.row_upper.assign(m, kInf);
    std::vector<Triplet> trips;
    unsigned s = 7;
    for (Index i = 0; i < m; ++i) {
        for (Index j = 0; j < n; ++j) {
            s = s * 1103515245u + 12345u;
            if (((s >> 16) & 7u) < 2u) {
                trips.push_back({i, j, 1.0 + static_cast<Real>((s >> 8) & 3u)});
            }
        }
    }
    lp.matrix = SparseMatrix(m, n, std::move(trips));

    using Shape = DualSimplexOptions::CostPerturbationShape;
    const DualSimplexOptions defaults;
    CHECK(defaults.enable_cost_perturbation);
    CHECK(defaults.cost_perturbation_shape == Shape::HiGHS);
    CHECK_FALSE(defaults.cost_perturbation_seeded_random);
    CHECK_FALSE(defaults.cost_perturbation_logical_jitter.has_value());
    CHECK_FALSE(defaults.logicalJitterEnabled());  // Auto: off (#642)

    struct Run {
        LpResult result;
        DualSimplexSolver::DegeneracyStats stats;
        std::vector<Real> x;
    };
    auto solveWith = [&](Shape shape, bool seeded, uint64_t seed, bool jitter) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.cost_perturbation_shape = shape;
        opts.cost_perturbation_seeded_random = seeded;
        opts.cost_perturbation_seed = seed;
        opts.cost_perturbation_logical_jitter = jitter;
        solver.setOptions(opts);
        solver.load(lp);
        const LpResult result = solver.solve();
        const auto stats = solver.getDegeneracyStats();
        INFO("shape " << static_cast<int>(shape) << " seeded " << seeded << " seed " << seed
                      << " jitter " << jitter);
        REQUIRE(result.status == Status::Optimal);
        const std::vector<Real> x = solver.getPrimalValues();
        REQUIRE(x.size() == static_cast<std::size_t>(n));
        Real cx = 0.0;
        for (Index j = 0; j < n; ++j) {
            CHECK(x[j] >= -1e-9);
            CHECK(x[j] <= 1.0 + 1e-9);
            cx += lp.obj[j] * x[j];
        }
        CHECK_THAT(cx, WithinAbs(result.objective, 1e-6));
        for (Index i = 0; i < m; ++i) {
            Real ax = 0.0;
            const auto row = lp.matrix.row(i);
            for (Index p = 0; p < row.size(); ++p) {
                ax += row.values[p] * x[row.indices[p]];
            }
            CHECK(ax >= 1.0 - 1e-9);
        }
        return Run{result, stats, x};
    };
    const Run base = solveWith(Shape::HiGHS, false, 0, false);
    const Run book = solveWith(Shape::ByTheBook, false, 0, false);
    const Run seed0 = solveWith(Shape::HiGHS, true, 0, false);
    const Run seed1 = solveWith(Shape::HiGHS, true, 12345, false);
    const Run jitter = solveWith(Shape::HiGHS, false, 0, true);
    const Run all = solveWith(Shape::ByTheBook, true, 99, true);
    for (const Run* r : {&base, &book, &seed0, &seed1, &jitter, &all}) {
        CHECK(r->stats.cost_perturbed);
        CHECK(r->stats.cost_perturbation_removals >= 1);
        CHECK_THAT(r->result.objective, WithinAbs(base.result.objective, 1e-6));
    }
    // The stream changes the path (deterministically), so a seed that did
    // nothing would show here. The jitter's 1e-12 moves on a slack basis need
    // not change it.
    auto samePath = [](const Run& a, const Run& b) {
        return a.result.iterations == b.result.iterations &&
               a.stats.dual_pivots == b.stats.dual_pivots &&
               a.stats.dual_zero_steps == b.stats.dual_zero_steps && a.x == b.x;
    };
    CHECK_FALSE(samePath(seed0, seed1));
    CHECK(samePath(solveWith(Shape::HiGHS, false, 0, false), base));

    // With every cost zero the HiGHS shape's base is zero, so it does not
    // perturb at entry; ByTheBook's absolute term (10 Td) does, and the zero
    // optimum stays.
    lp.obj.assign(n, 0.0);
    const Run zero_highs = solveWith(Shape::HiGHS, false, 0, false);
    const Run zero_book = solveWith(Shape::ByTheBook, false, 0, false);
    CHECK_FALSE(zero_highs.stats.cost_perturbed);
    // Too few pivots for the zero-cost stall guard (#805).
    CHECK(zero_highs.stats.stall_cost_perturbations == 0);
    CHECK(zero_book.stats.cost_perturbed);
    CHECK_THAT(zero_highs.result.objective, WithinAbs(0.0, 1e-9));
    CHECK_THAT(zero_book.result.objective, WithinAbs(0.0, 1e-9));
}

// cuOpt's two changes (#859), both off by default: a base scaled by
// cost_perturbation_degenerate_factor when more than 1 in 20 of all variables
// are nonbasic, boxed and at a zero reduced cost, and a leaving column's
// perturbation taken off at each dual pivot. A covering LP over [0, 1] boxes
// with every third cost zero is degenerate at the slack basis (15 of its 75
// variables); with every cost nonzero it is not.
TEST_CASE("DualSimplex: the degenerate start and the removal on leaving keep the optimum",
          "[dual_simplex][degeneracy]") {
    constexpr Index m = 30;
    constexpr Index n = 45;
    auto coverLp = [&](bool zero_costs) {
        LpProblem lp;
        lp.name = "cover_859";
        lp.sense = Sense::Minimize;
        lp.num_cols = n;
        lp.num_rows = m;
        lp.obj.resize(n);
        for (Index j = 0; j < n; ++j) {
            lp.obj[j] = zero_costs && j % 3 == 0 ? 0.0 : static_cast<Real>(1 + (j * 37) % 1000);
        }
        lp.col_lower.assign(n, 0.0);
        lp.col_upper.assign(n, 1.0);
        lp.col_type.assign(n, VarType::Continuous);
        lp.row_lower.assign(m, 1.0);
        lp.row_upper.assign(m, kInf);
        std::vector<Triplet> trips;
        unsigned s = 7;
        for (Index i = 0; i < m; ++i) {
            for (Index j = 0; j < n; ++j) {
                s = s * 1103515245u + 12345u;
                if (((s >> 16) & 7u) < 2u) {
                    trips.push_back({i, j, 1.0 + static_cast<Real>((s >> 8) & 3u)});
                }
            }
        }
        lp.matrix = SparseMatrix(m, n, std::move(trips));
        return lp;
    };

    const DualSimplexOptions defaults;
    CHECK(defaults.cost_perturbation_degenerate_factor == 1.0);
    CHECK_FALSE(defaults.cost_perturbation_remove_on_leave);

    struct Run {
        LpResult result;
        DualSimplexSolver::DegeneracyStats stats;
    };
    auto solveWith = [&](const LpProblem& lp, Real factor, bool remove) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.cost_perturbation_degenerate_factor = factor;
        opts.cost_perturbation_remove_on_leave = remove;
        solver.setOptions(opts);
        solver.load(lp);
        const LpResult result = solver.solve();
        INFO("factor " << factor << " remove " << remove);
        REQUIRE(result.status == Status::Optimal);
        const std::vector<Real> x = solver.getPrimalValues();
        REQUIRE(x.size() == static_cast<std::size_t>(n));
        Real cx = 0.0;
        for (Index j = 0; j < n; ++j) {
            CHECK(x[j] >= -1e-9);
            CHECK(x[j] <= 1.0 + 1e-9);
            cx += lp.obj[j] * x[j];
        }
        CHECK_THAT(cx, WithinAbs(result.objective, 1e-6));
        for (Index i = 0; i < m; ++i) {
            Real ax = 0.0;
            const auto row = lp.matrix.row(i);
            for (Index p = 0; p < row.size(); ++p) {
                ax += row.values[p] * x[row.indices[p]];
            }
            CHECK(ax >= 1.0 - 1e-9);
        }
        return Run{result, solver.getDegeneracyStats()};
    };

    for (const bool zero_costs : {true, false}) {
        INFO("zero costs " << zero_costs);
        const LpProblem lp = coverLp(zero_costs);
        const Run neither = solveWith(lp, 1.0, false);
        const Run degenerate = solveWith(lp, 20.0, false);
        const Run remove = solveWith(lp, 1.0, true);
        const Run both = solveWith(lp, 20.0, true);
        for (const Run* r : {&neither, &degenerate, &remove, &both}) {
            CHECK(r->stats.cost_perturbed);
            CHECK_THAT(r->result.objective, WithinAbs(neither.result.objective, 1e-6));
        }
        // The factor scales the base only on the degenerate start.
        CHECK(neither.stats.cost_perturbation_degenerate_starts == 0);
        CHECK(remove.stats.cost_perturbation_degenerate_starts == 0);
        const Real scale = zero_costs ? 20.0 : 1.0;
        CHECK(degenerate.stats.cost_perturbation_degenerate_starts == (zero_costs ? 1 : 0));
        CHECK(both.stats.cost_perturbation_degenerate_starts == (zero_costs ? 1 : 0));
        CHECK_THAT(degenerate.stats.cost_perturbation_base,
                   WithinRel(scale * neither.stats.cost_perturbation_base, 1e-12));
        // Columns leave the basis with their perturbation only when asked.
        CHECK(neither.stats.cost_perturbation_leave_removals == 0);
        CHECK(neither.stats.cost_perturbation_leave_kept == 0);
        CHECK(degenerate.stats.cost_perturbation_leave_removals == 0);
        CHECK(remove.stats.cost_perturbation_leave_removals +
                  remove.stats.cost_perturbation_leave_kept >=
              1);
        CHECK(both.stats.cost_perturbation_leave_removals +
                  both.stats.cost_perturbation_leave_kept >=
              1);
    }
}

// The logical jitter's default follows the pricing (#642, decided in #644):
// on under pure DSE, which has no Devex fallback and cycled forever among
// zero-cost logicals at y = 0 on supportcase42's LP relaxation, and off under
// Auto and Devex, whose paths stay as they were. An explicit value wins
// either way, and legacy() resolves the same. The LP has free zero-cost
// columns and costs >= 0 elsewhere, so the slack basis is dual feasible at
// y = 0 and the logicals tie at d = 0; on it the jitter changes the path
// under both pricings, so a default that did not resolve would show.
TEST_CASE("DualSimplex: logical jitter defaults on under pure DSE only",
          "[dual_simplex][degeneracy]") {
    {
        DualSimplexOptions o;
        for (const PricingStrategy p :
             {PricingStrategy::Auto, PricingStrategy::Devex, PricingStrategy::SteepestEdge}) {
            INFO("pricing " << static_cast<int>(p));
            o.pricing = p;
            o.cost_perturbation_logical_jitter.reset();
            CHECK(o.logicalJitterEnabled() == (p == PricingStrategy::SteepestEdge));
            o.cost_perturbation_logical_jitter = true;
            CHECK(o.logicalJitterEnabled());
            o.cost_perturbation_logical_jitter = false;
            CHECK_FALSE(o.logicalJitterEnabled());
            DualSimplexOptions legacy = DualSimplexOptions::legacy();
            legacy.pricing = p;
            CHECK_FALSE(legacy.cost_perturbation_logical_jitter.has_value());
            CHECK(legacy.logicalJitterEnabled() == (p == PricingStrategy::SteepestEdge));
        }
    }

    constexpr Index m = 20;
    constexpr Index nfree = m / 4 + 1;
    constexpr Index n = nfree + m;
    LpProblem lp;
    lp.name = "free_zero_cost";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.num_rows = m;
    lp.obj.assign(n, 0.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, kInf);
    lp.col_type.assign(n, VarType::Continuous);
    unsigned s = 3;
    auto next = [&]() {
        s = s * 1103515245u + 12345u;
        return (s >> 8) & 0xffffu;
    };
    for (Index j = 0; j < nfree; ++j) {
        lp.col_lower[j] = -kInf;
    }
    for (Index j = nfree; j < n; ++j) {
        lp.obj[j] = 1.0 + static_cast<Real>(next() % 4);
    }
    std::vector<Triplet> trips;
    for (Index i = 0; i < m; ++i) {
        for (Index j = 0; j < n; ++j) {
            if (next() % (j < nfree ? 8u : 16u) < 2u) {
                const Real sign = next() % 2 != 0 ? 1.0 : -1.0;
                trips.push_back({i, j, sign * (1.0 + static_cast<Real>(next() % 3))});
            }
        }
        trips.push_back({i, nfree + i, 1.0});
    }
    lp.matrix = SparseMatrix(m, n, std::move(trips));
    lp.row_lower.assign(m, -kInf);
    lp.row_upper.assign(m, kInf);
    for (Index i = 0; i < m; ++i) {
        const unsigned kind = next() % 10;
        if (kind < 4) {
            lp.row_upper[i] = 0.0;
        } else if (kind < 7) {
            lp.row_lower[i] = 1.0 + static_cast<Real>(next() % 5);
        } else {
            lp.row_lower[i] = 0.0;
        }
    }

    struct Run {
        LpResult result;
        DualSimplexSolver::DegeneracyStats stats;
        std::vector<Real> x;
    };
    auto solveWith = [&](PricingStrategy pricing, std::optional<bool> jitter) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts = solver.getOptions();
        opts.pricing = pricing;
        opts.cost_perturbation_logical_jitter = jitter;
        solver.setOptions(opts);
        solver.load(lp);
        const LpResult result = solver.solve();
        INFO("pricing " << static_cast<int>(pricing) << " jitter "
                        << (jitter ? (*jitter ? "on" : "off") : "unset"));
        REQUIRE(result.status == Status::Optimal);
        return Run{result, solver.getDegeneracyStats(), solver.getPrimalValues()};
    };
    auto samePath = [](const Run& a, const Run& b) {
        return a.result.iterations == b.result.iterations &&
               a.stats.dual_pivots == b.stats.dual_pivots &&
               a.stats.dual_zero_steps == b.stats.dual_zero_steps && a.x == b.x;
    };
    const Run dse = solveWith(PricingStrategy::SteepestEdge, std::nullopt);
    const Run dse_on = solveWith(PricingStrategy::SteepestEdge, true);
    const Run dse_off = solveWith(PricingStrategy::SteepestEdge, false);
    const Run autop = solveWith(PricingStrategy::Auto, std::nullopt);
    const Run auto_on = solveWith(PricingStrategy::Auto, true);
    const Run auto_off = solveWith(PricingStrategy::Auto, false);
    CHECK(samePath(dse, dse_on));
    CHECK_FALSE(samePath(dse, dse_off));
    CHECK(samePath(autop, auto_off));
    CHECK_FALSE(samePath(autop, auto_on));
    for (const Run* r : {&dse, &dse_on, &dse_off, &autop, &auto_on, &auto_off}) {
        CHECK(r->stats.cost_perturbed);
        CHECK_THAT(r->result.objective, WithinRel(dse_off.result.objective, 1e-9) ||
                                            WithinAbs(dse_off.result.objective, 1e-9));
    }
}

TEST_CASE("DualSimplex: singular warm-start basis recovers to valid solve",
          "[dual_simplex][basis]") {
    // Two structural columns are identical, so choosing both as basic creates a
    // singular basis. The solver should recover by rebuilding a valid basis.
    LpProblem lp;
    lp.name = "singular_basis_recovery";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {1.0, -kInf};
    lp.row_upper = {kInf, 2.0};
    lp.row_names = {"r_ge", "r_le"};

    // Row 0: x + y >= 1
    // Row 1: x + y <= 2
    std::vector<Real> values = {1.0, 1.0, 1.0, 1.0};
    std::vector<Index> col_indices = {0, 1, 0, 1};
    std::vector<Index> row_starts = {0, 2, 4};
    lp.matrix = SparseMatrix(2, 2, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.load(lp);

    // Force a singular basis: both structural columns basic.
    std::vector<BasisStatus> singular_basis = {
        BasisStatus::Basic,
        BasisStatus::Basic,
        BasisStatus::AtLower,
        BasisStatus::AtLower,
    };
    solver.setBasis(singular_basis);

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-6));
    CHECK(solver.basisStartStats().singular_recovery);
    CHECK_FALSE(solver.basisStartStats().cold_start);

    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(solver.basisStartStats().singular_recovery);
    CHECK_FALSE(solver.basisStartStats().cold_start);
}

namespace {
// Counts a solve's factorizations, and from the `first`th on throws `count`
// times what the LU throws on a singular basis, before it factors.
class SingularFactorizations final : public mipx::LuObserver {
public:
    SingularFactorizations(int first, int count) : first_(first), count_(count) {}
    void onFactorize(const SparseMatrix& /*matrix*/,
                     std::span<const Index> /*basis_cols*/) override {
        ++seen_;
        if (seen_ >= first_ && seen_ < first_ + count_) {
            if (seen_ == first_) {
                updates_at_throw_ = updates_;
            }
            throw std::runtime_error("SparseLU::factorize: singular basis matrix");
        }
        updates_ = 0;
    }
    void onFtran(std::span<const Real> /*rhs*/, std::span<const Index> /*pattern*/,
                 bool /*keep_spike*/) override {}
    void onBtran(std::span<const Real> /*rhs*/, std::span<const Index> /*pattern*/) override {}
    void onBtranResult(std::span<const Real> /*result*/,
                       std::span<const Index> /*pattern*/) override {}
    void onUpdate(Index /*pivot_pos*/) override { ++updates_; }
    [[nodiscard]] int seen() const { return seen_; }
    // The updates past the last factorization when the first throw came.
    [[nodiscard]] int updatesAtThrow() const { return updates_at_throw_; }

private:
    int first_;
    int count_;
    int seen_ = 0;
    int updates_ = 0;
    int updates_at_throw_ = -1;
};
}  // namespace

TEST_CASE("DualSimplex: a singular basis mid-solve backtracks under singular_backtrack",
          "[dual_simplex][basis]") {
    // #860: the third factorization, a scheduled one past updates, is made
    // to fail as a singular basis does. singular_backtrack goes back to the
    // basis of the second and reaches the optimum from there; without it, or
    // when the backtracked basis fails too, the crash basis does.
    const auto lp = buildBoxedRangedLP(120, 360);
    struct Run {
        LpResult result;
        DualSimplexSolver::RefactorStats refactors;
        bool start_singular = false;
        int factorizations = 0;
        int updates_at_throw = -1;
        Index update_cap = 0;  // the LU's, after the solve
    };
    const auto run = [&lp](bool backtrack, int first, int count) {
        DualSimplexOptions opts;
        opts.lu_update_limit = 10;
        opts.singular_backtrack = backtrack;
        SingularFactorizations observer(first, count);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        solver.setLuObserverForBench(&observer);
        Run r;
        r.result = solver.solve();
        solver.setLuObserverForBench(nullptr);
        r.refactors = solver.getRefactorStats();
        r.start_singular = solver.basisStartStats().singular_recovery;
        r.factorizations = observer.seen();
        r.updates_at_throw = observer.updatesAtThrow();
        r.update_cap = mipx::test::DualSimplexPricingAccess::refactorWindow(solver).first;
        return r;
    };
    const Run reference = run(true, 0, 0);
    REQUIRE(reference.result.status == Status::Optimal);
    REQUIRE(reference.factorizations >= 5);
    const auto optimal = [&](const Run& r) {
        REQUIRE(r.result.status == Status::Optimal);
        CHECK_THAT(r.result.objective, WithinRel(reference.result.objective, 1e-9));
        // The halved limit does not outlive the pass.
        CHECK(r.update_cap == 10);
    };

    SECTION("backtrack") {
        const Run r = run(true, 3, 1);
        // A basis the updates made, more than one past the saved one.
        REQUIRE(r.updates_at_throw > 1);
        optimal(r);
        CHECK(r.refactors.singular_backtrack == 1);
        CHECK(r.refactors.singular_recovery == 0);
        CHECK_FALSE(r.start_singular);
    }
    SECTION("off: a crash basis") {
        const Run r = run(false, 3, 1);
        optimal(r);
        CHECK(r.refactors.singular_backtrack == 0);
        CHECK(r.refactors.singular_recovery == 1);
        CHECK(r.start_singular);
    }
    SECTION("a backtracked basis that fails too: a crash basis") {
        const Run r = run(true, 3, 2);
        optimal(r);
        CHECK(r.refactors.singular_backtrack == 1);
        CHECK(r.refactors.singular_recovery == 1);
    }
}

// ---------------------------------------------------------------------------
// Test: BTRAN sparse support -> buildPivotRowAlphaFromWork round-trip (#138)
// ---------------------------------------------------------------------------
TEST_CASE("DualSimplex: tableau row from BTRAN support matches dense computation",
          "[dual_simplex][regression][support]") {
    // After solving a small LP to optimality, retrieve tableau rows via
    // getTableauRow (which internally does BTRAN + row-wise alpha assembly)
    // and verify consistency across all basis positions.
    //
    // For each basis position bp, getTableauRow computes rho = B^{-T} e_bp
    // then alpha_j = rho^T a_j for all variables j. We verify the round-trip:
    //   - Compute the same tableau row via column-wise FTRAN of each nonbasic
    //     column and check that entries match.
    //   - The sparse support path in BTRAN feeds row-wise alpha computation;
    //     any support corruption (duplicates, missing entries) will cause
    //     a mismatch.

    // Build a 3-constraint, 4-variable LP with a non-trivial optimal basis.
    // min x1 + 2*x2 + 3*x3 + 4*x4
    // s.t. x1 + x2         >= 2
    //           x2 + x3    >= 3
    //                x3 + x4 >= 4
    //      all >= 0
    LpProblem lp;
    lp.name = "tableau_roundtrip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {1.0, 2.0, 3.0, 4.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous,
                   VarType::Continuous};
    lp.col_names = {"x1", "x2", "x3", "x4"};

    lp.num_rows = 3;
    lp.row_lower = {2.0, 3.0, 4.0};
    lp.row_upper = {kInf, kInf, kInf};
    lp.row_names = {"r1", "r2", "r3"};

    // Row 0: x1 + x2 >= 2
    // Row 1: x2 + x3 >= 3
    // Row 2: x3 + x4 >= 4
    std::vector<Real> values = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::vector<Index> col_indices = {0, 1, 1, 2, 2, 3};
    std::vector<Index> row_starts = {0, 2, 4, 6};
    lp.matrix = SparseMatrix(3, 4, values, col_indices, row_starts);

    DualSimplexSolver solver;
    solver.setVerbose(false);
    // Disable scaling so tableau row is in original coordinates, simplifying
    // the column-wise cross-check.
    DualSimplexOptions opts;
    opts.enable_scaling = false;
    solver.setOptions(opts);
    solver.load(lp);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    Index num_rows = solver.numRows();
    Index num_cols = solver.numCols();
    Index nv = num_cols + num_rows;

    // Retrieve two independent tableau row computations for the same basis
    // position and verify they match. getTableauRow uses the BTRAN sparse
    // support path internally; calling it twice exercises the support
    // tracking across repeated calls.
    for (Index bp = 0; bp < num_rows; ++bp) {
        std::vector<Real> row1, row2;
        solver.getTableauRow(bp, row1);
        solver.getTableauRow(bp, row2);
        REQUIRE(static_cast<Index>(row1.size()) == nv);
        REQUIRE(static_cast<Index>(row2.size()) == nv);

        for (Index k = 0; k < nv; ++k) {
            INFO("basis_pos=" << bp << " var=" << k);
            CHECK_THAT(row1[k], WithinAbs(row2[k], 1e-10));
        }

        // Verify at least one nonbasic entry is nonzero.
        bool has_nonzero = false;
        auto basis_status = solver.getBasis();
        for (Index k = 0; k < nv; ++k) {
            if (basis_status[k] != BasisStatus::Basic && std::abs(row1[k]) > 1e-10) {
                has_nonzero = true;
                break;
            }
        }
        CHECK(has_nonzero);
    }

    // Cross-check: verify tableau rows are consistent across different
    // basis positions by checking that the matrix [tableau_row_0; ...; tableau_row_{m-1}]
    // has the expected structure: nonbasic columns should produce the same
    // values regardless of which approach (row-wise via BTRAN support or
    // column-wise via FTRAN) is used.
    // The key identity: for nonbasic variable j and basis position bp,
    //   tableau_row_bp[j] = e_bp^T * B^{-1} * a_j
    // So the full column of tableau values for nonbasic j is B^{-1} * a_j.
    // We can verify this by FTRAN.
    auto basis_status = solver.getBasis();
    for (Index j = 0; j < nv; ++j) {
        if (basis_status[j] == BasisStatus::Basic) {
            continue;
        }
        // For this nonbasic variable, collect all tableau row entries.
        std::vector<Real> tab_col(num_rows);
        for (Index bp = 0; bp < num_rows; ++bp) {
            std::vector<Real> row;
            solver.getTableauRow(bp, row);
            tab_col[bp] = row[j];
        }
        // At least some nonbasic should have nontrivial tableau columns.
        Real col_norm = 0.0;
        for (Real v : tab_col) {
            col_norm += std::abs(v);
        }
        if (col_norm < 1e-10) {
            continue;  // skip near-zero columns
        }

        // Verify the column norm is reasonable (not corrupted by support bugs).
        CHECK(col_norm < 1e6);
        CHECK(col_norm > 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Adaptive Harris ratio test (#159)
// ---------------------------------------------------------------------------

// Round-trip the adaptive Harris / BFRT-hygiene options through setOptions.
TEST_CASE("DualSimplex: adaptive Harris options round-trip", "[dual_simplex][options][harris]") {
    DualSimplexSolver solver;
    DualSimplexOptions opts;
    opts.enable_adaptive_harris = true;
    opts.harris_tight_tol = 1e-11;
    opts.harris_expand_factor = 8.0;
    opts.harris_max_tol = 1e-4;
    opts.harris_min_relative_pivot = 5e-9;
    opts.bfrt_max_accumulated_change = 7e5;
    opts.bfrt_max_flips = 321;
    opts.bfrt_high_flip_refactor_threshold = 17;
    solver.setOptions(opts);

    const auto& applied = solver.getOptions();
    CHECK(applied.enable_adaptive_harris);
    CHECK(applied.harris_tight_tol == 1e-11);
    CHECK(applied.harris_expand_factor == 8.0);
    CHECK(applied.harris_max_tol == 1e-4);
    CHECK(applied.harris_min_relative_pivot == 5e-9);
    CHECK(applied.bfrt_max_accumulated_change == 7e5);
    CHECK(applied.bfrt_max_flips == 321);
    CHECK(applied.bfrt_high_flip_refactor_threshold == 17);
}

// Enabling/disabling the adaptive Harris ratio test must not change the optimum.
TEST_CASE("DualSimplex: adaptive Harris does not change the optimum", "[dual_simplex][harris]") {
    auto solveWith = [](const LpProblem& lp, bool adaptive) {
        DualSimplexSolver solver;
        DualSimplexOptions opts;
        opts.enable_adaptive_harris = adaptive;
        solver.setOptions(opts);
        solver.load(lp);
        return solver.solve();
    };

    SECTION("trivial LP") {
        auto lp = buildTrivialLP();
        auto on = solveWith(lp, true);
        auto off = solveWith(lp, false);
        REQUIRE(on.status == Status::Optimal);
        REQUIRE(off.status == Status::Optimal);
        CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-9));
    }

    SECTION("netlib instances") {
        struct Inst {
            const char* name;
            Real obj;
        };
        for (const auto& inst :
             {Inst{"afiro", -4.6475314286e+02}, Inst{"blend", -3.0812149846e+01},
              Inst{"sc50a", -6.4575077059e+01}, Inst{"adlittle", 2.2549496316e+05}}) {
            std::string path = testDataDir() + "/netlib/" + inst.name + ".mps.gz";
            if (!fs::exists(path)) {
                continue;
            }
            auto lp = readMps(path);
            auto on = solveWith(lp, true);
            auto off = solveWith(lp, false);
            REQUIRE(on.status == Status::Optimal);
            REQUIRE(off.status == Status::Optimal);
            // Both paths must reach the known optimum.
            Real denom = std::max(1.0, std::abs(inst.obj));
            CHECK(std::abs(on.objective - inst.obj) / denom < 1e-6);
            CHECK(std::abs(off.objective - inst.obj) / denom < 1e-6);
            CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-6 * denom));
        }
    }
}

// The numerical-incident metrics are wired: zero when the feature is off, and
// non-negative / accessible when on.
TEST_CASE("DualSimplex: adaptive Harris stats tracking", "[dual_simplex][harris]") {
    std::string path = testDataDir() + "/netlib/blend.mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance blend not downloaded");
    }
    auto lp = readMps(path);

    // Feature disabled: no expansion/rejection/refactor incidents recorded.
    {
        DualSimplexSolver solver;
        DualSimplexOptions opts;
        opts.enable_adaptive_harris = false;
        solver.setOptions(opts);
        solver.load(lp);
        auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        const auto& stats = solver.getAdaptiveHarrisStats();
        CHECK(stats.primal_expansion_pivots == 0);
        CHECK(stats.rejected_pivots == 0);
        CHECK(stats.bfrt_high_flip_refactors == 0);
    }

    // Feature enabled: solver still optimal and stats are sane (non-negative).
    {
        DualSimplexSolver solver;
        DualSimplexOptions opts;
        opts.enable_adaptive_harris = true;
        solver.setOptions(opts);
        solver.load(lp);
        auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        const auto& stats = solver.getAdaptiveHarrisStats();
        CHECK(stats.primal_expansion_pivots >= 0);
        CHECK(stats.rejected_pivots >= 0);
        CHECK(stats.bfrt_high_flip_refactors >= 0);
    }
}

TEST_CASE("DualSimplex: a primal repair row tiny against its column is overshot",
          "[dual_simplex][harris]") {
    // min -x0 + x1 s.t. 1e-6 x0 - x1 <= 0, 1e6 x0 <= 1e6, x >= 0; optimum
    // x0 = 1, x1 = 1e-6. Unscaled, x0 enters in the primal phase with column
    // (1e-6, 1e6): row 1 blocks at step 1, and row 0, whose entry is 1e-12 of
    // the column, would be carried past its bound by 1e-6. Pivoting on it
    // was the repair (#237); that small a pivot left greenbea's basis
    // unusable, so the row is overshot and the dual phase brings x1 in
    // (#539).
    LpProblem lp;
    lp.name = "tiny_repair";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {0.0, 1e6};
    lp.matrix = SparseMatrix(2, 2, {1e-6, -1.0, 1e6}, {0, 1, 0}, {0, 2, 3});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    auto opts = DualSimplexOptions::legacy();
    opts.enable_scaling = false;
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-1.0 + 1e-6, 1e-9));
    const auto primal = solver.getPrimalValues();
    CHECK_THAT(primal[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(primal[1], WithinAbs(1e-6, 1e-9));
    CHECK(solver.getAdaptiveHarrisStats().overshot_repairs > 0);
}

TEST_CASE("DualSimplex: a primal repair row that is its whole row is pivoted on",
          "[dual_simplex][harris]") {
    // min -x0 s.t. 1e-6 x0 <= 0, 1e6 x0 <= 1e6, x0 >= 0; optimum x0 = 0.
    // Unscaled, x0 enters with column (1e-6, 1e6), and row 0's entry is 1e-12
    // of the column but all of its row. Overshot to x0 = 1, the dual phase
    // read row 0's only entry as 1e-12 and reported the LP Infeasible (#539).
    LpProblem lp;
    lp.name = "whole_row_repair";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {0.0, 1e6};
    lp.matrix = SparseMatrix(2, 1, {1e-6, 1e6}, {0, 0}, {0, 1, 2});
    // Defaults and legacy: the box dual phase 1 reached the same end (#609).
    for (auto opts : {DualSimplexOptions{}, DualSimplexOptions::legacy()}) {
        opts.enable_scaling = false;
        INFO("box_phase1 " << opts.box_phase1);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(0.0, 1e-6));
        CHECK_THAT(solver.getPrimalValues()[0], WithinAbs(0.0, 1e-6));
        CHECK(solver.getAdaptiveHarrisStats().overshot_repairs == 0);
    }
}

namespace {

// min -x0 + 1e-3 x1 s.t. 1e-6 x0 - 2e-6 x1 <= 0, row 1, row 2 (if any),
// x0 >= 0, x1 in [0, 1]; optimum x0 = 2, x1 = 1. Unscaled, x0 enters with
// row 0's entry 1e-12 of its column, and row 0's x1 entry passes the row
// check before the pivot (#539).
void requireOvershootRetryOptimal(Index rows, std::vector<Real> row_upper, std::vector<Real> values,
                                  std::vector<Index> col_idx, std::vector<Index> row_ptr) {
    LpProblem lp;
    lp.name = "overshoot_retry";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, 1e-3};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = rows;
    lp.row_lower.assign(static_cast<std::size_t>(rows), -kInf);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(rows, 2, std::move(values), std::move(col_idx), std::move(row_ptr));
    // Defaults and legacy: the box dual phase 1 reached the same end (#609).
    for (auto opts : {DualSimplexOptions{}, DualSimplexOptions::legacy()}) {
        opts.enable_scaling = false;
        INFO("box_phase1 " << opts.box_phase1);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-2.0 + 1e-3, 1e-6));
    }
}

}  // namespace

TEST_CASE("DualSimplex: an overshot repair row whose entry flips with the pivot is re-solved",
          "[dual_simplex][harris]") {
    // Row 1: 1e6 x0 - 1e7 x1 <= 1e7. After x0 replaces row 1's logical, row
    // 0's x1 entry is 2e-6 - 1e-5, of the other sign, and the dual phase found
    // nothing to repair the overshot row with: Infeasible.
    requireOvershootRetryOptimal(2, {0.0, 1e7}, {1e-6, -2e-6, 1e6, -1e7}, {0, 1, 0, 1}, {0, 2, 4});
}

TEST_CASE("DualSimplex: an overshot repair row whose entry the dual phase rejects is re-solved",
          "[dual_simplex][harris]") {
    // Rows 1, 2: 1e6 x0 <= 1e7, 1e3 x1 <= 1e4. Row 0's x1 entry is 2e-9 of
    // its column and, over x1's range, short of the overshoot, so the dual
    // ratio test rejects it: Infeasible.
    requireOvershootRetryOptimal(3, {0.0, 1e7, 1e4}, {1e-6, -2e-6, 1e6, 1e3}, {0, 1, 0, 1},
                                 {0, 2, 3, 4});
}

// BFRT numerical-hygiene caps (tiny flip limits) must not break correctness.
TEST_CASE("DualSimplex: BFRT hygiene caps preserve correctness", "[dual_simplex][harris][bfrt]") {
    std::string path = testDataDir() + "/netlib/adlittle.mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance adlittle not downloaded");
    }
    auto lp = readMps(path);

    DualSimplexSolver solver;
    DualSimplexOptions opts;
    opts.enable_adaptive_harris = true;
    opts.enable_bfrt = true;
    opts.enable_adaptive_bfrt = false;  // force the BFRT path
    opts.bfrt_max_flips = 1;            // aggressively cap flips per step
    opts.bfrt_max_accumulated_change = 1e-3;
    opts.bfrt_high_flip_refactor_threshold = 1;
    solver.setOptions(opts);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    Real expected = 2.2549496316e+05;
    CHECK(std::abs(result.objective - expected) / std::abs(expected) < 1e-6);
}

// Boxed columns and ranged rows around a point inside the box, so the LP is
// feasible and both structurals and logicals have two finite bounds to flip
// between. Coefficients and costs come from a fixed LCG, so the instance is
// the same on every run.
static LpProblem buildBoxedRangedLP(Index num_rows, Index num_cols) {
    LpProblem lp;
    lp.name = "boxed_ranged";
    lp.sense = Sense::Minimize;
    lp.num_rows = num_rows;
    lp.num_cols = num_cols;
    std::uint64_t state = 12345;
    const auto next = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<Real>((state >> 33) % 1000) / 1000.0;  // [0, 1)
    };
    std::vector<Real> x0(static_cast<std::size_t>(num_cols));
    for (Index j = 0; j < num_cols; ++j) {
        const Real upper = (j % 3 == 0) ? 4.0 : 1.0;
        lp.obj.push_back(4.0 * next() - 2.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(upper);
        lp.col_type.push_back(VarType::Continuous);
        x0[static_cast<std::size_t>(j)] = upper * next();
    }
    std::vector<Real> values;
    std::vector<Index> col_indices;
    std::vector<Index> row_starts = {0};
    for (Index i = 0; i < num_rows; ++i) {
        Real activity = 0.0;
        for (Index j = 0; j < num_cols; ++j) {
            if (next() < 0.3) {
                const Real a = 6.0 * next() - 3.0;
                values.push_back(a);
                col_indices.push_back(j);
                activity += a * x0[static_cast<std::size_t>(j)];
            }
        }
        row_starts.push_back(static_cast<Index>(col_indices.size()));
        lp.row_lower.push_back(activity - 0.5 * next());
        lp.row_upper.push_back(activity + 0.5 * next());
    }
    lp.matrix = SparseMatrix(num_rows, num_cols, values, col_indices, row_starts);
    return lp;
}

TEST_CASE("DualSimplex: BFRT's unset flags follow the pricing strategy", "[dual_simplex][bfrt]") {
    // #609: Auto has flips on and no gate, forced DSE and Devex the old
    // setting; a flag given wins under every strategy.
    DualSimplexOptions opts;
    CHECK(opts.pricing == PricingStrategy::Auto);
    CHECK_FALSE(opts.enable_bfrt.has_value());
    CHECK_FALSE(opts.enable_adaptive_bfrt.has_value());
    CHECK(opts.bfrtEnabled());
    CHECK_FALSE(opts.adaptiveBfrtEnabled());
    for (const auto pricing : {PricingStrategy::SteepestEdge, PricingStrategy::Devex}) {
        opts.pricing = pricing;
        CHECK_FALSE(opts.bfrtEnabled());
        CHECK(opts.adaptiveBfrtEnabled());
        opts.enable_bfrt = true;
        opts.enable_adaptive_bfrt = false;
        CHECK(opts.bfrtEnabled());
        CHECK_FALSE(opts.adaptiveBfrtEnabled());
        opts.enable_bfrt.reset();
        opts.enable_adaptive_bfrt.reset();
    }
}

TEST_CASE("DualSimplex: legacy() is every default before #609", "[dual_simplex]") {
    const auto o = DualSimplexOptions::legacy();
    CHECK(o.scaling_strategy == ScalingStrategy::Auto);
    CHECK_FALSE(o.enable_primal_devex);
    CHECK_FALSE(o.box_phase1);
    CHECK(o.enable_bfrt == false);
    CHECK(o.enable_adaptive_bfrt == true);
    CHECK_FALSE(o.bfrt_sparse_flip_update);
    CHECK_FALSE(o.lu_forrest_tomlin);
    CHECK(o.lu_dense_switch_density == 0.0);
    CHECK_FALSE(o.lu_singleton_prepass);
    CHECK_FALSE(o.lu_row_singletons_first);
    CHECK(DualSimplexOptions{}.lu_row_singletons_first);
    CHECK_FALSE(o.singular_backtrack);
    CHECK(DualSimplexOptions{}.singular_backtrack);
    CHECK_FALSE(o.lu_batched_bucket_moves);
    CHECK_FALSE(o.lu_fast_setup);
    CHECK_FALSE(o.lu_skip_empty_buckets);
    CHECK_FALSE(o.lu_threshold_pivot_search);
    CHECK_FALSE(o.lu_logical_first);
    CHECK_FALSE(o.lu_ltranspose_by_row);
    CHECK(DualSimplexOptions{}.lu_ltranspose_by_row);
    CHECK(DualSimplexOptions{}.lu_solve_drop_tolerance == 1e-14);
    CHECK(o.lu_solve_drop_tolerance == 0.0);
    CHECK_FALSE(o.row_price_nonbasic_only);
    CHECK_FALSE(o.fused_update_passes);
    CHECK_FALSE(o.fused_chuzc);
    CHECK_FALSE(o.row_price_simd);
    CHECK_FALSE(o.row_price_untracked);
    // Ruiz with power-of-two factors by default since #786; legacy() keeps
    // Auto (above), unrounded.
    CHECK(DualSimplexOptions{}.scaling_strategy == ScalingStrategy::Ruiz);
    CHECK(DualSimplexOptions{}.scaling_round_pow2);
    CHECK_FALSE(o.scaling_round_pow2);
}

TEST_CASE("DualSimplex: power-of-two scale factors read bounds back exactly",
          "[dual_simplex][scaling]") {
    // #780: Ruiz's factors read a bound set to 1.0 back as 1 - 1ulp; rounded
    // to powers of two, every factor scales and unscales exactly, at load and
    // for a column addCols adds.
    LpProblem lp;
    lp.num_cols = 3;
    lp.num_rows = 2;
    lp.obj = {1.0, 2.0, -0.7};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 3.0, 10.0};
    lp.col_type.assign(3, VarType::Continuous);
    lp.row_lower = {1.0, -kInf};
    lp.row_upper = {kInf, 7.0};
    lp.matrix = SparseMatrix(
        2, 3,
        std::vector<Triplet>{
            {0, 0, 3.0}, {0, 1, 0.3}, {0, 2, 1e3}, {1, 0, 7.0}, {1, 1, 0.11}, {1, 2, 13.0}});
    const auto loaded = [&](bool round_pow2) {
        DualSimplexOptions opts;
        opts.scaling_strategy = ScalingStrategy::Ruiz;
        opts.scaling_round_pow2 = round_pow2;
        auto simplex = std::make_unique<DualSimplexSolver>();
        simplex->setOptions(opts);
        simplex->setVerbose(false);
        simplex->load(lp);
        const std::vector<Index> starts = {0};
        const std::vector<Index> indices = {0, 1};
        const std::vector<Real> values = {0.3, 5.0};
        const std::vector<Real> obj = {1.0};
        const std::vector<Real> lower = {0.0};
        const std::vector<Real> upper = {1.0 / 3.0};
        simplex->addCols(starts, indices, values, obj, lower, upper);
        return simplex;
    };
    // Without the rounding, some of these miss by an ulp (35 of 256 here).
    const auto exactReadBacks = [](DualSimplexSolver& simplex) {
        Index exact = 0;
        for (Index col = 0; col < 4; ++col) {
            for (Index k = 1; k <= 64; ++k) {
                const Real lower_k = 0.01 * static_cast<Real>(k) / 7.0;
                const Real upper_k = 1.0 + static_cast<Real>(k) / 3.0;
                simplex.setColBounds(col, lower_k, upper_k);
                Real got_lower = 0.0;
                Real got_upper = 0.0;
                simplex.getColBounds(col, got_lower, got_upper);
                exact += (got_lower == lower_k && got_upper == upper_k) ? 1 : 0;
            }
            simplex.setColBounds(col, 0.0, 1.0);
        }
        return exact;
    };
    auto rounded = loaded(true);
    auto plain = loaded(false);
    CHECK(exactReadBacks(*rounded) == 4 * 64);
    exactReadBacks(*plain);
    const LpResult rounded_result = rounded->solve();
    const LpResult plain_result = plain->solve();
    REQUIRE(rounded_result.status == Status::Optimal);
    REQUIRE(plain_result.status == Status::Optimal);
    CHECK_THAT(rounded_result.objective, WithinAbs(plain_result.objective, 1e-9));

    // A row far from 1 against the column scales rescales the whole model
    // (#241), through the same rounding.
    const std::vector<Index> row_starts = {0};
    const std::vector<Index> row_indices = {0, 3};
    const std::vector<Real> row_values = {1e5, 0.01};
    const std::vector<Real> row_lower = {-kInf};
    const std::vector<Real> row_upper = {5e4};
    const auto col_scales = rounded->colScaleFactors();
    const std::vector<Real> cols_before(col_scales.begin(), col_scales.end());
    rounded->addRows(row_starts, row_indices, row_values, row_lower, row_upper);
    plain->addRows(row_starts, row_indices, row_values, row_lower, row_upper);
    // The rescale ran: the column factors moved, and all are powers of two.
    const auto cols_after = rounded->colScaleFactors();
    CHECK_FALSE(std::ranges::equal(cols_before, cols_after));
    const auto isPowerOfTwo = [](Real s) {
        int e = 0;
        return std::frexp(s, &e) == 0.5;
    };
    CHECK(std::ranges::all_of(cols_after, isPowerOfTwo));
    CHECK(std::ranges::all_of(rounded->rowScaleFactors(), isPowerOfTwo));
    CHECK(exactReadBacks(*rounded) == 4 * 64);
    exactReadBacks(*plain);
    const LpResult rounded_cut = rounded->solve();
    const LpResult plain_cut = plain->solve();
    REQUIRE(rounded_cut.status == Status::Optimal);
    REQUIRE(plain_cut.status == Status::Optimal);
    CHECK_THAT(rounded_cut.objective, WithinAbs(plain_cut.objective, 1e-9));
}

TEST_CASE("MipSolver: only a pure LP takes the new dual defaults", "[mip][lp]") {
    // #609, #887: the tree keeps the old defaults, a plain LP solved through
    // MipSolver does not, and setLpOptions wins over both.
    CHECK_FALSE(MipSolver().getLpOptions().lu_forrest_tomlin);
    // It does take the passes that leave the path as it is (#894).
    CHECK(MipSolver().getLpOptions().row_price_simd);
    CHECK(MipSolver().getLpOptions().row_price_untracked);
    CHECK(MipSolver().getLpOptions().fused_update_passes);
    CHECK(MipSolver().getLpOptions().fused_chuzc);
    const auto lp = buildBoxedRangedLP(40, 120);
    const auto dualIterations = [&](const DualSimplexOptions& opts) {
        DualSimplexSolver solver;
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return result.iterations;
    };
    const auto mipIterations = [&](bool legacy) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        if (legacy) {
            solver.setLpOptions(DualSimplexOptions::legacy());
        }
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return result.lp_iterations;
    };
    const auto fresh = dualIterations({});
    const auto legacy = dualIterations(DualSimplexOptions::legacy());
    REQUIRE(fresh != legacy);
    CHECK(mipIterations(false) == fresh);
    CHECK(mipIterations(true) == legacy);

    // With an integer column the model is a MIP, and stays on legacy()'s path.
    auto mip = lp;
    mip.col_type[0] = VarType::Integer;
    const auto treeIterations = [&](const DualSimplexOptions* opts) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(1);
        solver.setNodeLimit(1);
        if (opts != nullptr) {
            solver.setLpOptions(*opts);
        }
        solver.load(mip);
        return solver.solve().lp_iterations;
    };
    const auto old_options = DualSimplexOptions::legacy();
    const DualSimplexOptions new_options;
    REQUIRE(treeIterations(&old_options) != treeIterations(&new_options));
    CHECK(treeIterations(nullptr) == treeIterations(&old_options));
}

TEST_CASE("DualSimplex: the sparse flip update reaches the recomputed optimum",
          "[dual_simplex][bfrt]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    DualSimplexOptions opts;
    opts.enable_bfrt = true;
    opts.enable_adaptive_bfrt = false;  // flip on every ratio test that can
    opts.enable_auto_bfrt_wide = false;
    opts.bfrt_sparse_flip_update = false;  // the recomputed arm (#609)

    DualSimplexSolver reference;
    reference.setOptions(opts);
    reference.load(lp);
    const auto expected = reference.solve();
    REQUIRE(expected.status == Status::Optimal);

    opts.bfrt_sparse_flip_update = true;
    DualSimplexSolver solver;
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    // Without flips the update has nothing to do and the test proves nothing.
    REQUIRE(solver.getAdaptiveHarrisStats().bfrt_flip_iterations > 0);
    CHECK(std::abs(result.objective - expected.objective) <=
          1e-7 * (1.0 + std::abs(expected.objective)));

    const auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == static_cast<std::size_t>(lp.num_cols));
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(primals[j] >= lp.col_lower[j] - 1e-6);
        CHECK(primals[j] <= lp.col_upper[j] + 1e-6);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        Real row_val = 0.0;
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            row_val += rv.values[k] * primals[rv.indices[k]];
        }
        CHECK(row_val >= lp.row_lower[i] - 1e-6);
        CHECK(row_val <= lp.row_upper[i] + 1e-6);
    }
}

TEST_CASE("DualSimplex: the flip counters agree with the adaptive Harris count",
          "[dual_simplex][bfrt]") {
    // #589: flip_pivots counts the pivots that kept their flips, as the
    // adaptive Harris counter does; each flipped at least one column. The
    // equality holds for a one-pass solve only: the Harris stats reset per
    // pass, the degeneracy stats per solve().
    const auto lp = buildBoxedRangedLP(40, 120);
    DualSimplexOptions opts;
    opts.enable_bfrt = true;
    opts.enable_adaptive_bfrt = false;
    opts.enable_auto_bfrt_wide = false;
    DualSimplexSolver solver;
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto& ds = solver.getDegeneracyStats();
    REQUIRE(ds.flip_pivots > 0);
    CHECK(ds.flip_pivots == solver.getAdaptiveHarrisStats().bfrt_flip_iterations);
    CHECK(ds.bound_flips >= ds.flip_pivots);
    CHECK(ds.flip_pivots <= ds.dual_pivots);
}

TEST_CASE("DualSimplex: the nonbasic-only row price reaches the full scan's optimum",
          "[dual_simplex][row_price]") {
    const auto lp = buildBoxedRangedLP(40, 120);
    for (const bool dse : {false, true}) {
        for (const bool ft : {false, true}) {
            DualSimplexOptions opts;
            opts.pricing = dse ? PricingStrategy::SteepestEdge : PricingStrategy::Auto;
            opts.lu_forrest_tomlin = ft;
            // A short window refactorizes, which the row copy, moved by the
            // pivots, outlives (#816).
            opts.lu_update_limit = 7;
            opts.row_price_nonbasic_only = false;  // the full scan (#609)

            DualSimplexSolver reference;
            reference.setOptions(opts);
            reference.load(lp);
            const auto expected = reference.solve();
            REQUIRE(expected.status == Status::Optimal);

            opts.row_price_nonbasic_only = true;
            DualSimplexSolver solver;
            solver.setOptions(opts);
            solver.load(lp);
            const auto result = solver.solve();
            INFO("dse " << dse << " ft " << ft);
            REQUIRE(result.status == Status::Optimal);
            REQUIRE(result.iterations > 7);
            CHECK(std::abs(result.objective - expected.objective) <=
                  1e-7 * (1.0 + std::abs(expected.objective)));
            // The nonbasic alpha_j and their order are the full scan's.
            CHECK(result.iterations == expected.iterations);
            CHECK(reference.getRowPriceStats().nonbasic_row_builds == 0);
            REQUIRE(solver.getRefactorStats().update_limit > 0);
            CHECK(solver.getRowPriceStats().nonbasic_row_builds == 1);
        }
    }
}

TEST_CASE("DualSimplex: the SIMD row price keeps the scalar loop's path",
          "[dual_simplex][row_price]") {
    const auto lp = buildBoxedRangedLP(40, 120);
    for (const bool nonbasic_only : {false, true}) {
        INFO("nonbasic_only " << nonbasic_only);
        const auto solve = [&](bool simd, bool untracked = false) {
            DualSimplexOptions opts;
            opts.row_price_nonbasic_only = nonbasic_only;
            opts.row_price_simd = simd;
            opts.row_price_untracked = untracked;
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.setOptions(opts);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            REQUIRE(result.iterations > 0);
            CHECK((solver.getRowPriceStats().untracked_assemblies > 0) == untracked);
            return std::tuple(result.iterations, result.objective, solver.getPrimalValues());
        };
        CHECK(solve(true) == solve(false));
        // The same values listed in another order (#894): this LP has no tie
        // that the order decides.
        CHECK(solve(true, true) == solve(false));
    }
}

TEST_CASE("DualSimplex: the row price counts the structurals the HiGHS fallback rule averages",
          "[dual_simplex][row_price][dse]") {
    // #840: the nonbasic-only assembly counts them as it goes; the full scan's
    // row has basic columns too, so the rule walks it and leaves them out.
    using Access = mipx::test::DualSimplexPricingAccess;
    const auto lp = buildBoxedRangedLP(40, 120);
    for (const bool force_dense : {false, true}) {
        INFO("force_dense " << force_dense);
        DualSimplexOptions opts;
        opts.pricing = PricingStrategy::Auto;
        opts.dse_fallback_rule = DseFallbackRule::HiGHS;
        opts.force_dense_pivot_row = force_dense;
        auto solve = [&](DualSimplexSolver& solver, bool nonbasic_only) {
            opts.row_price_nonbasic_only = nonbasic_only;
            solver.setVerbose(false);
            solver.setOptions(opts);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            REQUIRE(Access::dseActive(solver));
            return result.iterations;
        };
        DualSimplexSolver walked;
        DualSimplexSolver counted;
        const Int expected = solve(walked, false);
        CHECK(solve(counted, true) == expected);
        REQUIRE(Access::rowApDensity(walked) > 0.0);
        CHECK(Access::rowApDensity(counted) == Access::rowApDensity(walked));
    }
}

TEST_CASE("DualSimplex: the nonbasic row copy is rebuilt for a basis no pivot made",
          "[dual_simplex][row_price]") {
    // #816: the copy outlives a factorization, but not a restart, which puts
    // the crash basis in mid-solve. Every pivot counts as degenerate here, so
    // the restart comes after a set number of them.
    const auto lp = buildBoxedRangedLP(40, 120);
    DualSimplexOptions opts;
    opts.enable_stall_restart = true;
    opts.stall_restart_pivots = 15;
    opts.stall_restart_max_restarts = 1;
    opts.adaptive_refactor_degenerate_pivot_tol = 1e30;
    opts.enable_adaptive_refactorization = false;
    opts.row_price_nonbasic_only = false;
    DualSimplexSolver reference;
    reference.setVerbose(false);
    reference.setOptions(opts);
    reference.load(lp);
    const auto expected = reference.solve();
    REQUIRE(expected.status == Status::Optimal);

    opts.row_price_nonbasic_only = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    REQUIRE(solver.getRefactorStats().stall_restart == 1);
    CHECK(solver.getRowPriceStats().nonbasic_row_builds == 2);
    CHECK(result.iterations == expected.iterations);
    CHECK_THAT(result.objective, Catch::Matchers::WithinRel(expected.objective, 1e-9));
}

TEST_CASE("DualSimplex: the exact pivot weight keeps retained DSE weights exact",
          "[dual_simplex][dse]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    const auto lp = buildBoxedRangedLP(40, 120);

    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::SteepestEdge;
    opts.retain_dse_weights = true;
    opts.dse_exact_pivot_weight = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    REQUIRE(solver.getDegeneracyStats().dual_pivots > 0);

    // The all-slack start's weights of 1 are exact, and from there each
    // update reads an exact pivot weight, so the retained weights stay
    // ||B^{-T} e_i||^2 up to round-off. Updated from a stale pivot weight
    // they fall to the clamp instead.
    const auto weights = Access::dseWeights(solver);
    REQUIRE(weights.size() == static_cast<std::size_t>(lp.num_rows));
    const auto exact = Access::exactDseWeights(solver);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        CHECK_THAT(weights[i], WithinRel(exact[i], 1e-6));
    }
}

TEST_CASE("DualSimplex: row edits leave the basis matrix a fresh load would build",
          "[dual_simplex][warm]") {
    const auto lp = buildBoxedRangedLP(40, 120);
    DualSimplexOptions opts;
    opts.enable_scaling = false;  // so that the two solvers hold the same entries
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);

    // Unsorted, and with a duplicate that the matrix sums.
    const std::vector<Index> starts = {0, 3, 5};
    const std::vector<Index> indices = {7, 2, 7, 30, 4};
    const std::vector<Real> values = {1.0, 2.0, 0.5, 1.0, -1.0};
    const std::vector<Real> lower = {-1e4, -1e4};
    const std::vector<Real> upper = {1e4, 1e4};
    solver.addRows(starts, indices, values, lower, upper);
    const std::vector<Index> removed = {3, lp.num_rows + 1, 17};
    solver.removeRows(removed);

    LpProblem edited = lp;
    std::vector<Triplet> triplets;
    edited.row_lower.clear();
    edited.row_upper.clear();
    edited.row_names.clear();
    Index rows = 0;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (i == 3 || i == 17) {
            continue;
        }
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            triplets.push_back({rows, row.indices[k], row.values[k]});
        }
        edited.row_lower.push_back(lp.row_lower[i]);
        edited.row_upper.push_back(lp.row_upper[i]);
        ++rows;
    }
    triplets.push_back({rows, 2, 2.0});
    triplets.push_back({rows, 7, 1.5});
    edited.row_lower.push_back(-1e4);
    edited.row_upper.push_back(1e4);
    edited.num_rows = ++rows;
    edited.matrix = SparseMatrix(rows, lp.num_cols, std::move(triplets));
    DualSimplexSolver fresh;
    fresh.setVerbose(false);
    fresh.setOptions(opts);
    fresh.load(edited);
    const auto expected = fresh.solve();
    REQUIRE(expected.status == Status::Optimal);

    // Before the next solve(), which would build the matrix if it were stale.
    const SparseMatrix& a = solver.basisMatrixForBench();
    const SparseMatrix& b = fresh.basisMatrixForBench();
    REQUIRE(a.numRows() == b.numRows());
    REQUIRE(a.numCols() == b.numCols());
    CHECK(std::ranges::equal(a.csr_row_starts(), b.csr_row_starts()));
    CHECK(std::ranges::equal(a.csr_col_indices(), b.csr_col_indices()));
    CHECK(std::ranges::equal(a.csr_values(), b.csr_values()));
    for (Index j = 0; j < a.numCols(); ++j) {
        CAPTURE(j);
        CHECK(std::ranges::equal(a.col(j).indices, b.col(j).indices));
        CHECK(std::ranges::equal(a.col(j).values, b.col(j).values));
    }
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinRel(expected.objective, 1e-9));
}

TEST_CASE("DualSimplex: warm_exact_dse_init starts a re-solve after addRows on exact weights",
          "[dual_simplex][dse][warm]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    const auto lp = buildBoxedRangedLP(40, 120);
    // Without the option the added rows start on unit weights, which
    // underestimate ||B^{-T} e_i||^2, and the first pivot's update carries
    // the error on (a full re-solve's exact pivot weights repair it by the
    // optimum); with it the re-solve starts on exact weights (#774), which
    // the exact pivot weight keeps exact. Either way the same optimum.
    Real objective[2] = {0.0, 0.0};
    Real max_rel_error[2] = {0.0, 0.0};
    for (const bool exact_init : {false, true}) {
        CAPTURE(exact_init);
        DualSimplexOptions opts;
        opts.pricing = PricingStrategy::SteepestEdge;
        opts.retain_dse_weights = true;
        opts.dse_exact_pivot_weight = true;
        opts.warm_exact_dse_init = exact_init;
        // The one pivot checked below is the main pass's, not a box pass's.
        opts.warm_box_phase1 = false;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        const auto x = solver.getPrimalValues();

        // Five cuts, each 10% below the optimum's activity on a stride of
        // its positive columns.
        std::vector<Index> starts = {0};
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (Index r = 0; r < 5; ++r) {
            Real activity = 0.0;
            for (Index j = r; j < lp.num_cols; j += 5) {
                if (x[static_cast<std::size_t>(j)] > 1e-6) {
                    indices.push_back(j);
                    values.push_back(1.0);
                    activity += x[static_cast<std::size_t>(j)];
                }
            }
            starts.push_back(static_cast<Index>(indices.size()));
            lower.push_back(-kInf);
            upper.push_back(0.9 * activity);
        }
        solver.addRows(starts, indices, values, lower, upper);
        solver.setIterationLimit(1);
        REQUIRE(solver.solve().status == Status::IterLimit);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);

        const auto weights = Access::dseWeights(solver);
        REQUIRE(weights.size() == static_cast<std::size_t>(lp.num_rows + 5));
        const auto exact = Access::exactDseWeights(solver);
        Real& err = max_rel_error[exact_init ? 1 : 0];
        for (std::size_t i = 0; i < weights.size(); ++i) {
            err = std::max(err, std::abs(weights[i] - exact[i]) / exact[i]);
        }

        solver.setIterationLimit(1000000);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        objective[exact_init ? 1 : 0] = result.objective;
    }
    CHECK_THAT(objective[1], WithinRel(objective[0], 1e-9));
    CHECK(max_rel_error[1] < 1e-6);
    CHECK(max_rel_error[0] > 1e-3);
}

TEST_CASE("DualSimplex: warm_exact_dse_init keeps an edit past a solve not on DSE",
          "[dual_simplex][dse][warm]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    const auto lp = buildBoxedRangedLP(40, 120);
    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Devex;
    opts.retain_dse_weights = true;
    opts.dse_exact_pivot_weight = true;
    opts.warm_box_phase1 = false;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto x = solver.getPrimalValues();

    std::vector<Index> starts = {0};
    std::vector<Index> indices;
    std::vector<Real> values;
    Real activity = 0.0;
    for (Index j = 0; j < lp.num_cols; j += 3) {
        if (x[static_cast<std::size_t>(j)] > 1e-6) {
            indices.push_back(j);
            values.push_back(1.0);
            activity += x[static_cast<std::size_t>(j)];
        }
    }
    starts.push_back(static_cast<Index>(indices.size()));
    const std::vector<Real> lower = {-kInf};
    const std::vector<Real> upper = {0.9 * activity};
    solver.addRows(starts, indices, values, lower, upper);
    // A solve that initializes no DSE weights, here on Devex, leaves the edit
    // to the next one (solve()'s exit drops a pending exact initialization,
    // #775): the steepest-edge solve after it starts on exact weights.
    solver.setIterationLimit(0);
    REQUIRE(solver.solve().status == Status::IterLimit);
    opts.pricing = PricingStrategy::SteepestEdge;
    solver.setOptions(opts);
    solver.setIterationLimit(1);
    REQUIRE(solver.solve().status == Status::IterLimit);
    // Cold, the slack basis's unit weights would be exact without the edit.
    CHECK_FALSE(solver.basisStartStats().cold_start);
    REQUIRE(solver.getDegeneracyStats().dual_pivots == 1);

    const auto weights = Access::dseWeights(solver);
    const auto exact = Access::exactDseWeights(solver);
    REQUIRE(weights.size() == exact.size());
    Real max_rel_error = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        max_rel_error = std::max(max_rel_error, std::abs(weights[i] - exact[i]) / exact[i]);
    }
    CHECK(max_rel_error < 1e-6);
}

TEST_CASE("DualSimplex: warm_exact_dse_init is on by default and off in legacy()",
          "[dual_simplex]") {
    CHECK(DualSimplexOptions{}.warm_exact_dse_init);
    CHECK_FALSE(DualSimplexOptions::legacy().warm_exact_dse_init);
}

TEST_CASE("DualSimplex: warm_exact_dse_reuse keeps only weights that are still exact",
          "[dual_simplex][dse][warm]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    // Dense rows, where a basis swap changes every row of B^{-1}, and
    // diagonal blocks, where it changes those of one block (#829).
    const bool blocks = GENERATE(false, true);
    CAPTURE(blocks);
    const auto lp = blocks ? buildBlockDiagonalLP(30, 12) : buildBoxedRangedLP(40, 120);

    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::SteepestEdge;
    DualSimplexSolver reference;  // every row recomputed, the default
    reference.setVerbose(false);
    reference.setOptions(opts);
    reference.load(lp);
    opts.warm_exact_dse_reuse = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);

    const auto solveBoth = [&]() {
        const auto result = solver.solve();
        const auto expected = reference.solve();
        REQUIRE(result.status == Status::Optimal);
        REQUIRE(expected.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinRel(expected.objective, 1e-9));
    };
    // The weights a solve after an edit starts on are exact, kept or not.
    const auto startAfterEdit = [&]() {
        solver.setIterationLimit(0);
        REQUIRE(solver.solve().status == Status::IterLimit);
        solver.setIterationLimit(1000000);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        const auto weights = Access::dseWeights(solver);
        const auto exact = Access::exactDseWeights(solver);
        REQUIRE(weights.size() == exact.size());
        Real max_rel_error = 0.0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            max_rel_error = std::max(max_rel_error, std::abs(weights[i] - exact[i]) / exact[i]);
        }
        CHECK(max_rel_error < 1e-6);
        const auto stats = solver.getDseInitStats();
        CHECK(stats.exact_inits == 1);
        CHECK(stats.computed_rows + stats.kept_rows == static_cast<std::int64_t>(weights.size()));
        return stats;
    };
    const auto firstOfStatus = [&](BasisStatus status, Index begin, Index end) {
        const auto basis = solver.getBasis();
        for (Index k = begin; k < end; ++k) {
            if (basis[static_cast<std::size_t>(k)] == status) {
                return k;
            }
        }
        return Index{-1};
    };
    solveBoth();
    Index num_rows = lp.num_rows;
    Index num_cols = lp.num_cols;

    SECTION("addRows computes the new rows only") {
        const auto x = solver.getPrimalValues();
        std::vector<Index> starts = {0};
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> upper;
        for (Index r = 0; r < 3; ++r) {
            Real activity = 0.0;
            for (Index j = r; j < num_cols; j += 7) {
                indices.push_back(j);
                values.push_back(1.0);
                activity += x[static_cast<std::size_t>(j)];
            }
            starts.push_back(static_cast<Index>(indices.size()));
            upper.push_back(activity - 0.05);
        }
        const std::vector<Real> lower(3, -kInf);
        solver.addRows(starts, indices, values, lower, upper);
        reference.addRows(starts, indices, values, lower, upper);
        CHECK(startAfterEdit().computed_rows == 3);
        solveBoth();

        // Out again, at their bound: a swap per row, then the rest is kept.
        const std::vector<Index> rows = {num_rows, num_rows + 2};
        solver.removeRows(rows);
        reference.removeRows(rows);
        startAfterEdit();
        solveBoth();
    }

    SECTION("addCols computes none, and a primal pivot only marks what it changes") {
        // Attractive columns with no upper bound, which no flip settles, and
        // no box dual phase 1: the re-solve takes primal pivots. The blocks'
        // costs stay nonnegative and the ranged rows bound the dense LP's
        // columns, so both LPs stay bounded.
        opts.warm_box_phase1 = false;
        solver.setOptions(opts);
        opts.warm_exact_dse_reuse = false;
        reference.setOptions(opts);
        const std::vector<Index> starts = {0, 2, 4};
        const std::vector<Index> indices = {0, 1, num_rows - 2, num_rows - 1};
        const std::vector<Real> values = {1.0, 2.0, 1.0, 2.0};
        const std::vector<Real> obj(2, blocks ? 0.1 : -5.0);
        const std::vector<Real> lower = {0.0, 0.0};
        const std::vector<Real> upper = {kInf, kInf};
        solver.addCols(starts, indices, values, obj, lower, upper);
        reference.addCols(starts, indices, values, obj, lower, upper);
        CHECK(startAfterEdit().computed_rows == 0);
        solveBoth();
        REQUIRE(solver.getDegeneracyStats().primal_pivots > 0);

        // A column in no row, so this start shows the weights the pivots left.
        const std::vector<Index> empty_starts = {0, 0};
        const std::vector<Real> one = {1.0};
        const std::vector<Real> zero = {0.0};
        solver.addCols(empty_starts, {}, {}, one, zero, one);
        reference.addCols(empty_starts, {}, {}, one, zero, one);
        const auto stats = startAfterEdit();
        // At least the last primal pivot's own row is known from its BTRAN.
        CHECK(stats.kept_rows > 0);
        if (blocks) {
            CHECK(stats.kept_rows > num_rows / 2);
        }
        solveBoth();
    }

    SECTION("removeCols computes what its basis swaps change") {
        const Index nonbasic = firstOfStatus(BasisStatus::AtLower, 0, num_cols);
        REQUIRE(nonbasic >= 0);
        const std::vector<Index> out = {nonbasic};
        solver.removeCols(out);
        reference.removeCols(out);
        --num_cols;
        CHECK(startAfterEdit().computed_rows == 0);
        solveBoth();

        const Index basic = firstOfStatus(BasisStatus::Basic, 0, num_cols);
        REQUIRE(basic >= 0);
        const std::vector<Index> swapped = {basic};
        solver.removeCols(swapped);
        reference.removeCols(swapped);
        const auto stats = startAfterEdit();
        CHECK(stats.computed_rows > 0);
        if (blocks) {
            CHECK(stats.kept_rows > 0);
        }
        solveBoth();
    }

    SECTION("removeRows computes what its basis swaps change") {
        // A removed row whose logical is nonbasic takes a swap.
        const Index tight = firstOfStatus(BasisStatus::AtLower, num_cols, num_cols + num_rows);
        REQUIRE(tight >= 0);
        const std::vector<Index> rows = {tight - num_cols};
        solver.removeRows(rows);
        reference.removeRows(rows);
        --num_rows;
        const auto stats = startAfterEdit();
        if (blocks) {
            CHECK(stats.kept_rows > 0);
        }
        solveBoth();
    }
}

TEST_CASE("DualSimplex: warm_exact_dse_reuse is opt-in", "[dual_simplex]") {
    CHECK_FALSE(DualSimplexOptions{}.warm_exact_dse_reuse);
    CHECK_FALSE(DualSimplexOptions::legacy().warm_exact_dse_reuse);
}

TEST_CASE("DualSimplex: the fused update passes give the same pivots and weights",
          "[dual_simplex][dse]") {
    using Access = mipx::test::DualSimplexPricingAccess;
    // 30%-dense rows give dense pivot columns (the dense weight loop and the
    // pattern scan); block-diagonal bases keep them within a block of 4 rows
    // (the indexed loop and the sorted pattern).
    const int shape = GENERATE(0, 1, 2);
    const auto lp = shape == 0   ? buildBoxedRangedLP(40, 120)
                    : shape == 1 ? buildBoxedRangedLP(120, 360)
                                 : buildBlockDiagonalLP(30, 8);
    const auto pricing =
        GENERATE(PricingStrategy::SteepestEdge, PricingStrategy::Auto, PricingStrategy::Devex);
    // The HiGHS rule reads the DSE FTRAN's pattern size, from the in-place
    // result under the fused passes.
    const auto rule = GENERATE(DseFallbackRule::Cost, DseFallbackRule::HiGHS);
    CAPTURE(shape, static_cast<int>(pricing), static_cast<int>(rule));

    auto solveWith = [&](bool fused, std::vector<Real>& weights) {
        DualSimplexOptions opts;
        opts.pricing = pricing;
        opts.dse_fallback_rule = rule;
        opts.retain_dse_weights = pricing != PricingStrategy::Devex;
        opts.dse_exact_pivot_weight = pricing != PricingStrategy::Devex;
        opts.fused_update_passes = fused;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        const auto w = Access::pricingWeights(solver);
        weights.assign(w.begin(), w.end());
        return result;
    };
    std::vector<Real> expected_weights;
    std::vector<Real> weights;
    const auto expected = solveWith(false, expected_weights);
    REQUIRE(expected.status == Status::Optimal);
    REQUIRE(expected.iterations > 7);
    const auto result = solveWith(true, weights);
    REQUIRE(result.status == Status::Optimal);
    // Bit for bit: the same pivots, objective and retained weights.
    CHECK(result.iterations == expected.iterations);
    CHECK(result.objective == expected.objective);
    CHECK(result.work_units == expected.work_units);
    CHECK(weights == expected_weights);
}

TEST_CASE("DualSimplex: the HiGHS fallback rule keeps accurate DSE on", "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    DualSimplexOptions opts = DualSimplexOptions::legacy();
    opts.pricing = PricingStrategy::SteepestEdge;
    opts.retain_dse_weights = true;
    opts.dse_exact_pivot_weight = true;
    DualSimplexSolver forced;
    forced.setVerbose(false);
    forced.setOptions(opts);
    forced.load(lp);
    const auto expected = forced.solve();
    REQUIRE(expected.status == Status::Optimal);

    // With exact pivot weights the updated weights carry no error, and a
    // 40-row LP is too small for a costly DSE FTRAN, so the HiGHS rule never
    // leaves DSE and the solve pivots exactly as forced DSE does.
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::HiGHS;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    const auto& fallbacks = solver.getDseFallbackStats();
    CHECK(fallbacks.cost == 0);
    CHECK(fallbacks.degenerate == 0);
    CHECK(fallbacks.density == 0);
    CHECK(fallbacks.weight_error == 0);
    CHECK(result.iterations == expected.iterations);
    CHECK(std::abs(result.objective - expected.objective) <=
          1e-9 * (1.0 + std::abs(expected.objective)));
}

TEST_CASE("DualSimplex: the HiGHS fallback rule replaces the cost rule", "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // A cost ratio of 0 makes the cost rule leave DSE at its first check.
    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Auto;
    opts.retain_dse_weights = true;
    opts.dse_exact_pivot_weight = true;
    opts.dse_fallback_cost_ratio = 0.0;
    auto fallbacksUnder = [&](DseFallbackRule rule) {
        opts.dse_fallback_rule = rule;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        return solver.getDseFallbackStats();
    };
    CHECK(fallbacksUnder(DseFallbackRule::Cost).cost > 0);
    const auto highs = fallbacksUnder(DseFallbackRule::HiGHS);
    CHECK(highs.cost == 0);
    CHECK(highs.degenerate == 0);
}

TEST_CASE("DualSimplex: Auto goes back to DSE after a Devex stall", "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Devex;
    DualSimplexSolver devex;
    devex.setVerbose(false);
    devex.setOptions(opts);
    devex.load(lp);
    const auto expected = devex.solve();
    REQUIRE(expected.status == Status::Optimal);

    // With a cost ratio of 0 and one-pivot windows, the cost rule (or the
    // degenerate-streak rule) leaves DSE at the first DSE pivot it sees, so
    // any DSE pivot after the switch would fall back again without the
    // switch's guard. 3 Devex pivots after the fallback count as a stall.
    using Access = mipx::test::DualSimplexPricingAccess;
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::Cost;
    opts.dse_fallback_cost_ratio = 0.0;
    opts.dse_warmup_window = 1;
    opts.dse_fallback_window = 1;
    constexpr Int kSwitchPivots = 3;
    auto solveWith = [&](Int switch_pivots) {
        opts.devex_stall_dse_switch_pivots = switch_pivots;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(std::abs(result.objective - expected.objective) <=
              1e-9 * (1.0 + std::abs(expected.objective)));
        // The switch lasts the call: Auto ends fallen back to Devex.
        CHECK(Access::dseFellBack(solver));
        CHECK_FALSE(Access::dseActive(solver));
        const auto stats = solver.getDseFallbackStats();
        return std::pair{result.iterations, stats};
    };
    const auto [off_pivots, off] = solveWith(0);
    REQUIRE(off.cost + off.degenerate == 1);
    CHECK(off.devex_stall_switches == 0);
    const auto [pivots, switched] = solveWith(kSwitchPivots);
    CHECK(switched.devex_stall_switches == 1);
    // DSE pivots followed the switch, and none of them fell back.
    CHECK(pivots > kSwitchPivots + 2);
    CHECK(switched.cost + switched.degenerate == 1);
}

TEST_CASE("DualSimplex: auto_dse_each_solve starts a warm solve on DSE after a fallback",
          "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);
    using Access = mipx::test::DualSimplexPricingAccess;

    // As in the stall switch test, the cost rule leaves DSE at its first
    // DSE pivot, so a solve that starts on DSE falls back once.
    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::Cost;
    opts.dse_fallback_cost_ratio = 0.0;
    opts.dse_warmup_window = 1;
    opts.dse_fallback_window = 1;
    opts.devex_stall_dse_switch_pivots = 0;

    // Cuts a tenth off the room above the first three basic structurals
    // strictly inside their bounds, so the warm solve has dual pivots to take.
    auto tighten = [&](LpSolver& solver, const std::vector<Real>& x,
                       const std::vector<BasisStatus>& basis) {
        Index tightened = 0;
        for (Index j = 0; j < lp.num_cols && tightened < 3; ++j) {
            if (basis[j] == BasisStatus::Basic && x[j] > lp.col_lower[j] + 1e-3) {
                solver.setColBounds(j, lp.col_lower[j],
                                    lp.col_lower[j] + 0.9 * (x[j] - lp.col_lower[j]));
                ++tightened;
            }
        }
        return tightened;
    };

    auto warmSolveWith = [&](bool each_solve) {
        opts.auto_dse_each_solve = each_solve;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        const auto first = solver.getDseFallbackStats();
        REQUIRE(first.cost + first.degenerate == 1);
        CHECK(first.dse_solve_restarts == 0);
        REQUIRE(Access::dseFellBack(solver));
        const auto x = solver.getPrimalValues();
        const auto basis = solver.getBasis();
        REQUIRE(tighten(solver, x, basis) > 0);

        DualSimplexSolver fresh;
        fresh.setVerbose(false);
        fresh.load(lp);
        tighten(fresh, x, basis);
        const auto expected = fresh.solve();
        REQUIRE(expected.status == Status::Optimal);

        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        CHECK(std::abs(result.objective - expected.objective) <=
              1e-9 * (1.0 + std::abs(expected.objective)));
        CHECK(solver.getDegeneracyStats().dual_pivots > 0);
        // A fallback within the call is kept for its rest, either way.
        CHECK(Access::dseFellBack(solver));
        return solver.getDseFallbackStats();
    };

    // Sticky: the warm solve starts on Devex, so it has no DSE to leave.
    const auto sticky = warmSolveWith(false);
    CHECK(sticky.dse_solve_restarts == 0);
    CHECK(sticky.cost + sticky.degenerate == 0);
    // Each solve: it starts on DSE and falls back again within the call.
    const auto each = warmSolveWith(true);
    CHECK(each.dse_solve_restarts == 1);
    CHECK(each.cost + each.degenerate == 1);
}

TEST_CASE("DualSimplex: auto_dse_each_solve computes exact weights at the restart",
          "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);
    using Access = mipx::test::DualSimplexPricingAccess;

    // The first solve falls back (cost rule, ratio 0); the second may not
    // (the ratio back at 1), so its weights survive the call and must be the
    // exact ones of its basis, updated through its pivots.
    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::Cost;
    opts.dse_fallback_cost_ratio = 0.0;
    opts.dse_warmup_window = 1;
    opts.dse_fallback_window = 1;
    opts.devex_stall_dse_switch_pivots = 0;
    opts.auto_dse_each_solve = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    REQUIRE(Access::dseFellBack(solver));
    REQUIRE(Access::dseWeights(solver).empty());

    opts.dse_fallback_cost_ratio = 1.0;
    opts.dse_fallback_window = 1000000;
    opts.dse_warmup_window = 1000000;
    solver.setOptions(opts);
    // Unchanged LP: the restart's exact weights are those of the optimal
    // basis, and no pivot moves them.
    const auto again = solver.solve();
    REQUIRE(again.status == Status::Optimal);
    CHECK(solver.getDseFallbackStats().dse_solve_restarts == 1);
    CHECK_FALSE(Access::dseFellBack(solver));
    CHECK(Access::dseActive(solver));
    const auto weights = Access::dseWeights(solver);
    const auto exact = Access::exactDseWeights(solver);
    REQUIRE(weights.size() == exact.size());
    for (std::size_t i = 0; i < exact.size(); ++i) {
        CHECK_THAT(weights[i], WithinRel(exact[i], 1e-9));
    }
}

TEST_CASE("DualSimplex: the Devex stall switch holds under the HiGHS fallback rule",
          "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // A weight error threshold of 0 leaves DSE at the first check; back on
    // DSE after the stall, the rule is not checked again (#712).
    DualSimplexOptions opts = DualSimplexOptions::legacy();
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::HiGHS;
    opts.dse_weight_log_error_threshold = 0.0;
    auto fallbacksWith = [&](Int switch_pivots) {
        opts.devex_stall_dse_switch_pivots = switch_pivots;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        return solver.getDseFallbackStats();
    };
    const auto off = fallbacksWith(0);
    REQUIRE(off.weight_error + off.density == 1);
    const auto switched = fallbacksWith(3);
    CHECK(switched.devex_stall_switches == 1);
    CHECK(switched.weight_error + switched.density == 1);
}

TEST_CASE("DualSimplex: the HiGHS fallback rule leaves DSE on weight error",
          "[dual_simplex][dse]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // Updated from the stale pivot weight, the DSE weights drift from the
    // exact ones, and a low threshold turns that drift into a fallback.
    // With the exact pivot weight stored, the same threshold is not reached.
    DualSimplexOptions opts = DualSimplexOptions::legacy();
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::HiGHS;
    opts.retain_dse_weights = true;
    opts.dse_weight_log_error_threshold = 0.5;
    auto fallbacksUnder = [&](bool exact_pivot_weight) {
        opts.dse_exact_pivot_weight = exact_pivot_weight;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        return solver.getDseFallbackStats();
    };
    const auto stale = fallbacksUnder(false);
    CHECK(stale.weight_error > 0);
    CHECK(stale.density == 0);
    CHECK(stale.cost == 0);
    CHECK(stale.degenerate == 0);
    CHECK(fallbacksUnder(true).weight_error == 0);
}

TEST_CASE("DualSimplex: HiGHS's Devex parts reach the same optimum", "[dual_simplex][devex]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // Each part, and both, change the pivots but not the optimum (#568).
    // Either one begins a framework at the solve's start on Devex.
    auto solveWith = [&](bool update, bool framework) {
        DualSimplexOptions opts;
        opts.pricing = PricingStrategy::Devex;
        opts.devex_highs_update = update;
        opts.devex_highs_framework = framework;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(opts);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return std::tuple{result.objective, result.iterations,
                          solver.getDseFallbackStats().devex_frameworks};
    };
    const auto [objective, iterations, frameworks] = solveWith(false, false);
    CHECK(frameworks == 0);
    for (const auto& [update, framework] :
         {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
        const auto [highs_objective, highs_iterations, highs_frameworks] =
            solveWith(update, framework);
        CHECK_THAT(highs_objective, Catch::Matchers::WithinRel(objective, 1e-9));
        // Each part moves the pivots (this LP is deterministic).
        CHECK(highs_iterations != iterations);
        CHECK(highs_frameworks >= 1);
        if (framework) {
            // The 9x rule resets within the solve, not only at its start.
            CHECK(highs_frameworks > 1);
        }
    }
}

TEST_CASE("DualSimplex: HiGHS's Devex framework begins at the switch from DSE",
          "[dual_simplex][devex]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // A cost ratio of 0 sends Auto to Devex at its first check; the solve
    // starts on DSE, so the switch begins the first framework.
    DualSimplexOptions opts;
    opts.pricing = PricingStrategy::Auto;
    opts.dse_fallback_rule = DseFallbackRule::Cost;
    opts.dse_fallback_cost_ratio = 0.0;
    opts.devex_highs_framework = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto& stats = solver.getDseFallbackStats();
    REQUIRE(stats.cost > 0);
    CHECK(stats.devex_frameworks >= 1);
}

TEST_CASE("DualSimplex: the division-free CHUZR compare reaches the same optimum",
          "[dual_simplex][chuzr]") {
    const auto lp = buildBoxedRangedLP(40, 120);

    // m > best * w may pick another row on a near-tie than m / w > best, so
    // the path can differ; the optimum cannot (#562).
    for (const auto pricing : {PricingStrategy::Devex, PricingStrategy::SteepestEdge}) {
        auto solveWith = [&](bool division_free) {
            DualSimplexOptions opts;
            opts.pricing = pricing;
            opts.retain_dse_weights = pricing == PricingStrategy::SteepestEdge;
            opts.chuzr_division_free = division_free;
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.setOptions(opts);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            return result.objective;
        };
        CHECK_THAT(solveWith(true), Catch::Matchers::WithinRel(solveWith(false), 1e-9));
    }
}

static LpProblem buildBlockDiagonalLP(Index num_blocks, Index cols_per_block);

TEST_CASE("DualSimplex: fused CHUZC follows the default's path exactly", "[dual_simplex][chuzc]") {
    // The boxed LP's pivot rows start sparse from the slack basis and fill in
    // as rho does, so CHUZC takes both scans; the block-diagonal LP's touch
    // one block, so it stays on the sparse scan and the packed reduced-cost
    // update. Neither is asserted here. Each fused value is the one the separate
    // passes compute, so the iterations and the optimum match bit for bit
    // (#586).
    const LpProblem lps[] = {buildBoxedRangedLP(40, 120), buildBlockDiagonalLP(60, 4)};
    for (const auto& lp : lps) {
        for (const auto pricing : {PricingStrategy::Devex, PricingStrategy::SteepestEdge}) {
            auto solveWith = [&](bool fused) {
                DualSimplexOptions opts;
                opts.pricing = pricing;
                opts.retain_dse_weights = pricing == PricingStrategy::SteepestEdge;
                opts.fused_chuzc = fused;
                DualSimplexSolver solver;
                solver.setVerbose(false);
                solver.setOptions(opts);
                solver.load(lp);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                return std::pair{result.iterations, result.objective};
            };
            const auto off = solveWith(false);
            const auto on = solveWith(true);
            CHECK(on.first == off.first);
            CHECK(on.second == off.second);
        }
    }
}

TEST_CASE("DualSimplex: fused CHUZC's short candidate list keeps the path",
          "[dual_simplex][chuzc]") {
    // Wide enough for blocks of consecutive columns, with boxes so narrow that
    // a row's infeasibility outlasts the prefilter's first pass, so the scan
    // runs again for the candidates it left out (#838). Some columns are free,
    // at no cost so the LP stays bounded.
    auto lp = buildBoxedRangedLP(40, 2000);
    for (Index j = 0; j < lp.num_cols; ++j) {
        const auto uj = static_cast<std::size_t>(j);
        if (j % 97 == 0) {
            lp.col_lower[uj] = -kInf;
            lp.col_upper[uj] = kInf;
            lp.obj[uj] = 0.0;
        }
    }
    for (const bool nonbasic_only : {true, false}) {
        auto solveWith = [&](bool fused) {
            DualSimplexOptions opts;
            opts.enable_bfrt = true;
            opts.enable_adaptive_bfrt = false;
            opts.row_price_nonbasic_only = nonbasic_only;
            opts.fused_chuzc = fused;
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.setOptions(opts);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK(solver.getDegeneracyStats().dual_pivots > 0);
            const auto& stats = solver.getAdaptiveHarrisStats();
            CHECK((stats.candidate_rescans > 0) == fused);
            return std::tuple{result.iterations, result.objective, solver.getPrimalValues(),
                              solver.getReducedCosts(), stats.rejected_pivots};
        };
        CHECK(solveWith(true) == solveWith(false));
    }
}

TEST_CASE("DualSimplex: CHUZR's short candidate list takes the full scan's path",
          "[dual_simplex][chuzr]") {
    // 1600 rows, all violated at the slack basis, and pivot columns confined
    // to a block of 4, so the list is built (#841). As built the rows have
    // four right-hand sides, so scores tie by the hundred, at the cutoff too;
    // spread out, they do not.
    const auto tied = buildBlockDiagonalLP(400, 6);
    auto spread = tied;
    for (Index i = 0; i < spread.num_rows; ++i) {
        spread.row_lower[static_cast<std::size_t>(i)] += 0.001 * static_cast<Real>((i * 37) % 997);
    }
    // Each column also enters one row of another block, so a flipped column
    // moves rows the entering one leaves alone, and those must be scored
    // again too.
    auto linked = spread;
    {
        std::vector<Real> values;
        std::vector<Index> cols;
        std::vector<Index> starts = {0};
        std::vector<std::vector<Index>> links(static_cast<std::size_t>(linked.num_rows));
        for (Index j = 0; j < linked.num_cols; ++j) {
            const Index row = (4 * (j / 6) + 4 + (j * 211) % 1200) % linked.num_rows;
            links[static_cast<std::size_t>(row)].push_back(j);
        }
        for (Index i = 0; i < linked.num_rows; ++i) {
            const auto row = spread.matrix.row(i);
            for (Index p = 0; p < row.size(); ++p) {
                values.push_back(row.values[p]);
                cols.push_back(row.indices[p]);
            }
            for (const Index j : links[static_cast<std::size_t>(i)]) {
                values.push_back(0.25);
                cols.push_back(j);
            }
            starts.push_back(static_cast<Index>(cols.size()));
        }
        linked.matrix = SparseMatrix(linked.num_rows, linked.num_cols, values, cols, starts);
    }
    std::fill(linked.col_upper.begin(), linked.col_upper.end(), 0.6);
    const LpProblem* const lps[] = {&tied, &spread, &linked};
    for (const LpProblem* lp : lps) {
        for (const auto pricing : {PricingStrategy::Devex, PricingStrategy::SteepestEdge}) {
            auto solveWith = [&](bool short_list) {
                DualSimplexOptions opts;
                opts.pricing = pricing;
                opts.retain_dse_weights = pricing == PricingStrategy::SteepestEdge;
                opts.enable_bfrt = true;
                opts.enable_adaptive_bfrt = false;
                opts.chuzr_short_list = short_list;
                DualSimplexSolver solver;
                solver.setVerbose(false);
                solver.setOptions(opts);
                solver.load(*lp);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                const auto& stats = solver.getChuzrStats();
                CHECK((stats.list_builds > 0) == short_list);
                INFO("short scans " << stats.short_scans << " of " << result.iterations);
                CHECK((stats.short_scans > 100) == short_list);
                INFO("bound flips " << solver.getDegeneracyStats().bound_flips);
                CHECK((solver.getDegeneracyStats().bound_flips > 100) == (lp == &linked));
                return std::tuple{result.iterations, result.objective, result.work_units,
                                  solver.getPrimalValues(), solver.getReducedCosts()};
            };
            CHECK(solveWith(true) == solveWith(false));
        }
    }
}

// ---------------------------------------------------------------------------
// Hyper-sparse row-price kernel with adaptive dense fallback (#131)
// ---------------------------------------------------------------------------

// Block-diagonal LP: `num_blocks` independent blocks of 4 rows over
// `cols_per_block` columns each, every row dense within its own block. The
// basis matrix is block diagonal for any basis, so B^{-T} e_p has support
// confined to a single block — at most 4 of the 4*num_blocks rows. The BTRAN
// output density therefore stays far below the row-price threshold, while
// `cols_per_block` controls how dense the assembled alpha row becomes.
static LpProblem buildBlockDiagonalLP(Index num_blocks, Index cols_per_block) {
    LpProblem lp;
    lp.name = "block_diagonal";
    lp.sense = Sense::Minimize;
    lp.num_cols = cols_per_block * num_blocks;
    lp.num_rows = 4 * num_blocks;

    std::vector<Real> values;
    std::vector<Index> col_indices;
    std::vector<Index> row_starts = {0};

    for (Index b = 0; b < num_blocks; ++b) {
        const Index first_col = cols_per_block * b;
        for (Index j = 0; j < cols_per_block; ++j) {
            lp.obj.push_back(1.0 + static_cast<Real>(j % 4));
            lp.col_lower.push_back(0.0);
            lp.col_upper.push_back(kInf);
            lp.col_type.push_back(VarType::Continuous);
        }
        for (Index r = 0; r < 4; ++r) {
            for (Index j = 0; j < cols_per_block; ++j) {
                values.push_back(1.0 + static_cast<Real>((r + j) % 3));
                col_indices.push_back(first_col + j);
            }
            row_starts.push_back(static_cast<Index>(col_indices.size()));
            lp.row_lower.push_back(1.0 + static_cast<Real>(r));
            lp.row_upper.push_back(kInf);
        }
    }

    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, values, col_indices, row_starts);
    return lp;
}

// Fully dense LP. The first BTRAN on the all-slack basis has support {p}, so
// the sparse kernel is selected; the assembled alpha row is immediately dense,
// which drives the density history above the threshold and switches subsequent
// assemblies to the dense kernel. The instance therefore crosses the threshold
// mid-solve and exercises the adaptive fallback.
static LpProblem buildDenseLP(Index num_rows, Index num_cols) {
    LpProblem lp;
    lp.name = "dense_rows";
    lp.sense = Sense::Minimize;
    lp.num_cols = num_cols;
    lp.num_rows = num_rows;
    lp.obj.assign(static_cast<std::size_t>(num_cols), 0.0);
    for (Index j = 0; j < num_cols; ++j) {
        lp.obj[static_cast<std::size_t>(j)] = 1.0 + static_cast<Real>(j % 4);
    }
    lp.col_lower.assign(static_cast<std::size_t>(num_cols), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(num_cols), 20.0);
    lp.col_type.assign(static_cast<std::size_t>(num_cols), VarType::Continuous);

    std::vector<Real> values;
    std::vector<Index> col_indices;
    std::vector<Index> row_starts = {0};
    for (Index i = 0; i < num_rows; ++i) {
        for (Index j = 0; j < num_cols; ++j) {
            values.push_back(1.0 + static_cast<Real>((i * 7 + j * 3) % 5));
            col_indices.push_back(j);
        }
        row_starts.push_back(static_cast<Index>(col_indices.size()));
        lp.row_lower.push_back(10.0 + static_cast<Real>(i % 7));
        lp.row_upper.push_back(kInf);
    }
    lp.matrix = SparseMatrix(num_rows, num_cols, values, col_indices, row_starts);
    return lp;
}

TEST_CASE("DualSimplex: the Forrest-Tomlin update reaches the product-form optimum",
          "[dual_simplex][forrest_tomlin]") {
    // The solver's side of #543 with no instance files: the spike kept at the
    // pivot column's FTRAN, the ep kept at the leaving row's BTRAN, and the
    // updates both pivot paths make (the primal one on a warm re-solve), over
    // a window long enough to stack them.
    const Index rows = GENERATE(40, 120);
    const auto lp = buildBoxedRangedLP(rows, 3 * rows);
    CAPTURE(rows);

    DualSimplexOptions opts;
    opts.lu_update_limit = 400;
    opts.lu_forrest_tomlin = false;  // the product form (#609)
    // The warm re-solve's primal pivots, which the warm box pass (on since
    // #774) would turn into dual ones.
    opts.warm_box_phase1 = false;
    DualSimplexSolver reference;
    reference.setOptions(opts);
    reference.load(lp);
    const auto expected = reference.solve();
    REQUIRE(expected.status == Status::Optimal);

    opts.lu_forrest_tomlin = true;
    DualSimplexSolver solver;
    solver.setOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    // Enough pivots that updates stack on updates, none of them unstable.
    // A mismatch on the product-form run would be round-off of the LP's own,
    // not the update's.
    CHECK(solver.getDegeneracyStats().dual_pivots > 20);
    CHECK(reference.getRefactorStats().pivot_mismatch == 0);
    CHECK(solver.getRefactorStats().ft_unstable == 0);
    CHECK(solver.getRefactorStats().pivot_mismatch == 0);
    CHECK(std::abs(result.objective - expected.objective) <=
          1e-7 * (1.0 + std::abs(expected.objective)));

    const auto primals = solver.getPrimalValues();
    REQUIRE(primals.size() == static_cast<std::size_t>(lp.num_cols));
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(primals[j] >= lp.col_lower[j] - 1e-6);
        CHECK(primals[j] <= lp.col_upper[j] + 1e-6);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        Real row_val = 0.0;
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            row_val += rv.values[k] * primals[rv.indices[k]];
        }
        CHECK(row_val >= lp.row_lower[i] - 1e-6);
        CHECK(row_val <= lp.row_upper[i] + 1e-6);
    }

    // Cheaper copies of some columns leave the optimal basis primal feasible
    // and dual infeasible, so the warm re-solve takes the primal pivot path.
    std::vector<Index> starts{0};
    std::vector<Index> indices;
    std::vector<Real> values;
    std::vector<Real> obj;
    std::vector<Real> lower;
    std::vector<Real> upper;
    for (Index j = 0; j < lp.num_cols; j += 3) {
        const auto cv = lp.matrix.col(j);
        for (Index p = 0; p < cv.size(); ++p) {
            indices.push_back(cv.indices[p]);
            values.push_back(cv.values[p]);
        }
        starts.push_back(static_cast<Index>(indices.size()));
        // No finite upper bound to flip to: the warm start keeps them at
        // lower, dual infeasible, and the ranged rows keep them bounded.
        obj.push_back(lp.obj[j] - 3.0);
        lower.push_back(lp.col_lower[j]);
        upper.push_back(kInf);
    }
    reference.addCols(starts, indices, values, obj, lower, upper);
    solver.addCols(starts, indices, values, obj, lower, upper);
    const auto expected_warm = reference.solve();
    REQUIRE(expected_warm.status == Status::Optimal);
    const auto warm = solver.solve();
    REQUIRE(warm.status == Status::Optimal);
    REQUIRE(solver.getDegeneracyStats().primal_pivots > 0);
    CHECK(solver.getRefactorStats().ft_unstable == 0);
    CHECK(std::abs(warm.objective - expected_warm.objective) <=
          1e-7 * (1.0 + std::abs(expected_warm.objective)));
}

// Criterion 1: the sparse kernel is actually selected when the BTRAN output
// density is below the threshold, and the toggle really forces the dense one.
TEST_CASE("DualSimplex: sparse row-price kernel runs on a block-diagonal LP",
          "[dual_simplex][row_price]") {
    auto lp = buildBlockDiagonalLP(60, 4);  // 240 rows, 240 columns

    DualSimplexSolver sparse_solver;
    sparse_solver.load(lp);
    auto sparse_result = sparse_solver.solve();
    REQUIRE(sparse_result.status == Status::Optimal);

    const auto& sparse_stats = sparse_solver.getRowPriceStats();
    // BTRAN support is at most 4 of 240 rows (1.7%), well under the threshold.
    CHECK(sparse_stats.sparse_assemblies > 0);
    CHECK(sparse_stats.dense_assemblies == 0);
    CHECK(sparse_stats.fill_in_fallbacks == 0);
    CHECK(sparse_stats.ema_alpha_density < 0.12);

    DualSimplexSolver dense_solver;
    DualSimplexOptions opts;
    opts.force_dense_pivot_row = true;
    dense_solver.setOptions(opts);
    dense_solver.load(lp);
    auto dense_result = dense_solver.solve();
    REQUIRE(dense_result.status == Status::Optimal);

    const auto& dense_stats = dense_solver.getRowPriceStats();
    CHECK(dense_stats.sparse_assemblies == 0);
    CHECK(dense_stats.dense_assemblies > 0);
    CHECK(dense_stats.dense_assemblies == sparse_stats.sparse_assemblies);
}

// #816: y is updated over the BTRAN result's pattern. Stopped between
// refactorizations, y is what the updates made of it, and the reduced costs,
// updated from the pivot row instead, must still be c - A^T y.
TEST_CASE("DualSimplex: the sparse row-dual update keeps y and the reduced costs in step",
          "[dual_simplex][row_price]") {
    const auto lp = buildBlockDiagonalLP(60, 4);
    constexpr Int kPivots = 30;
    DualSimplexOptions opts;
    opts.actual_work_counter = true;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(opts);
    solver.load(lp);
    solver.setIterationLimit(kPivots);
    REQUIRE(solver.solve().status == Status::IterLimit);
    const auto& refactors = solver.getRefactorStats();
    REQUIRE(refactors.update_limit + refactors.update_cost + refactors.update_work == 0);

    const auto y = solver.getDualValues();
    const auto rc = solver.getReducedCosts();
    CHECK(std::ranges::count_if(y, [](Real v) { return v != 0.0; }) > 1);
    std::vector<Real> expected(lp.obj);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            expected[static_cast<std::size_t>(row.indices[p])] -=
                y[static_cast<std::size_t>(i)] * row.values[p];
        }
    }
    for (std::size_t j = 0; j < expected.size(); ++j) {
        INFO("column " << j);
        CHECK_THAT(rc[j], Catch::Matchers::WithinAbs(expected[j], 1e-9));
    }

    // The sparse path ran: a dense y update alone is every row, every pivot.
    using Stats = DualSimplexSolver::ActualWorkStats;
    CHECK(solver.getActualWorkStats().phase[Stats::DualUpdate].loops <
          static_cast<std::uint64_t>(kPivots) * static_cast<std::uint64_t>(lp.num_rows));
}

// Criterion 3a: the sparse-assembled alpha row equals the dense-assembled row
// entry for entry.
//
// alpha is solver-internal, but it is observable through the dual update: after
// a single dual iteration reduced_cost[k] = rc0[k] - theta_d * alpha[k], with
// rc0 and theta_d identical between the two runs. Bit-exact agreement of the
// reduced costs is therefore bit-exact agreement of the alpha row. Running both
// solves to optimality repeats the check for every iteration of the solve.
TEST_CASE("DualSimplex: sparse row-price alpha matches the dense assembly exactly",
          "[dual_simplex][row_price]") {
    auto lp = buildBlockDiagonalLP(60, 4);

    auto run = [&](bool force_dense, Int iter_limit) {
        DualSimplexSolver solver;
        DualSimplexOptions opts;
        opts.force_dense_pivot_row = force_dense;
        solver.setOptions(opts);
        solver.load(lp);
        if (iter_limit > 0) {
            solver.setIterationLimit(iter_limit);
        }
        auto result = solver.solve();
        // Keep the comparison self-contained: assert here, not in a sibling
        // test case, that this run really took the path it is named for.
        const auto& stats = solver.getRowPriceStats();
        if (force_dense) {
            CHECK(stats.sparse_assemblies == 0);
        } else {
            CHECK(stats.sparse_assemblies > 0);
        }
        return std::tuple{result, solver.getReducedCosts(), solver.getDualValues(),
                          solver.getPrimalValues(), solver.getBasis()};
    };

    // One iteration: a direct entry-for-entry comparison of a single alpha row.
    {
        auto [sparse_res, sparse_rc, sparse_dual, sparse_primal, sparse_basis] = run(false, 1);
        auto [dense_res, dense_rc, dense_dual, dense_primal, dense_basis] = run(true, 1);
        REQUIRE(sparse_rc.size() == dense_rc.size());
        REQUIRE(!sparse_rc.empty());
        for (std::size_t k = 0; k < sparse_rc.size(); ++k) {
            INFO("var=" << k);
            CHECK_THAT(sparse_rc[k], WithinULP(dense_rc[k], 0));
        }
    }

    // Full solve: the same comparison repeated over every iteration.
    auto [sparse_res, sparse_rc, sparse_dual, sparse_primal, sparse_basis] = run(false, 0);
    auto [dense_res, dense_rc, dense_dual, dense_primal, dense_basis] = run(true, 0);
    REQUIRE(sparse_res.status == Status::Optimal);
    REQUIRE(dense_res.status == Status::Optimal);
    CHECK_THAT(sparse_res.objective, WithinULP(dense_res.objective, 0));
    REQUIRE(sparse_rc.size() == dense_rc.size());
    for (std::size_t k = 0; k < sparse_rc.size(); ++k) {
        INFO("var=" << k);
        CHECK_THAT(sparse_rc[k], WithinULP(dense_rc[k], 0));
        CHECK_THAT(sparse_primal[k], WithinULP(dense_primal[k], 0));
    }
    REQUIRE(sparse_dual.size() == dense_dual.size());
    for (std::size_t i = 0; i < sparse_dual.size(); ++i) {
        INFO("row=" << i);
        CHECK_THAT(sparse_dual[i], WithinULP(dense_dual[i], 0));
    }
    CHECK(sparse_basis == dense_basis);
}

// Criteria 2 and 3b (density history): sc205 starts hyper-sparse from the
// all-slack basis and fills in as the basis develops, so the adaptive kernel
// begins on the sparse path and the density history moves it to the dense one.
// Because both kernels accumulate in the same row order they agree bit for bit,
// so forcing dense must reproduce the same optimum, objective and basis.
TEST_CASE("DualSimplex: density history switches row-price to the dense kernel",
          "[dual_simplex][row_price][netlib]") {
    std::string path = testDataDir() + "/netlib/sc205.mps.gz";
    if (!fs::exists(path)) {
        SKIP("Netlib instance sc205 not downloaded");
    }
    auto lp = readMps(path);

    DualSimplexSolver adaptive;
    adaptive.setVerbose(false);
    adaptive.load(lp);
    auto adaptive_result = adaptive.solve();
    REQUIRE(adaptive_result.status == Status::Optimal);

    const auto& stats = adaptive.getRowPriceStats();
    CHECK(stats.sparse_assemblies > 0);
    CHECK(stats.dense_assemblies > 0);
    CHECK(stats.fill_in_fallbacks == 0);  // the history gate fires, not the bail-out
    CHECK(stats.ema_alpha_density > 0.12);

    DualSimplexSolver forced_dense;
    DualSimplexOptions opts;
    opts.force_dense_pivot_row = true;
    forced_dense.setVerbose(false);
    forced_dense.setOptions(opts);
    forced_dense.load(lp);
    auto forced_result = forced_dense.solve();
    REQUIRE(forced_result.status == Status::Optimal);

    const auto& forced_stats = forced_dense.getRowPriceStats();
    CHECK(forced_stats.sparse_assemblies == 0);
    CHECK(forced_stats.fill_in_fallbacks == 0);
    CHECK(forced_stats.dense_assemblies == stats.sparse_assemblies + stats.dense_assemblies);

    CHECK_THAT(adaptive_result.objective, WithinULP(forced_result.objective, 0));
    CHECK(adaptive.getBasis() == forced_dense.getBasis());
    auto adaptive_primal = adaptive.getPrimalValues();
    auto forced_primal = forced_dense.getPrimalValues();
    REQUIRE(adaptive_primal.size() == forced_primal.size());
    for (std::size_t j = 0; j < adaptive_primal.size(); ++j) {
        INFO("col=" << j);
        CHECK_THAT(adaptive_primal[j], WithinULP(forced_primal[j], 0));
    }
}

// Criterion 2 (mid-assembly fill-in): a fully dense LP passes the BTRAN density
// gate on the all-slack basis (support {p}) but fills alpha past the budget
// while the sparse walk is running, so the walk is abandoned and the dense scan
// finishes the row. Forced-dense must reach the same optimum.
TEST_CASE("DualSimplex: row-price bails out to dense on mid-assembly fill-in",
          "[dual_simplex][row_price]") {
    auto lp = buildDenseLP(40, 30);

    DualSimplexSolver adaptive;
    adaptive.load(lp);
    auto adaptive_result = adaptive.solve();
    REQUIRE(adaptive_result.status == Status::Optimal);

    const auto& stats = adaptive.getRowPriceStats();
    CHECK(stats.fill_in_fallbacks > 0);
    CHECK(stats.dense_assemblies > 0);
    CHECK(stats.sparse_assemblies == 0);

    DualSimplexSolver forced_dense;
    DualSimplexOptions opts;
    opts.force_dense_pivot_row = true;
    forced_dense.setOptions(opts);
    forced_dense.load(lp);
    auto forced_result = forced_dense.solve();
    REQUIRE(forced_result.status == Status::Optimal);
    CHECK(forced_dense.getRowPriceStats().fill_in_fallbacks == 0);

    CHECK_THAT(adaptive_result.objective, WithinAbs(forced_result.objective, 1e-9));
    CHECK(adaptive.getBasis() == forced_dense.getBasis());
    auto adaptive_primal = adaptive.getPrimalValues();
    auto forced_primal = forced_dense.getPrimalValues();
    REQUIRE(adaptive_primal.size() == forced_primal.size());
    for (std::size_t j = 0; j < adaptive_primal.size(); ++j) {
        INFO("col=" << j);
        CHECK_THAT(adaptive_primal[j], WithinAbs(forced_primal[j], 1e-9));
    }
}

// The force-dense toggle round-trips through setOptions and defaults to off.
TEST_CASE("DualSimplex: force_dense_pivot_row option round-trips",
          "[dual_simplex][options][row_price]") {
    DualSimplexSolver solver;
    CHECK(solver.getOptions().force_dense_pivot_row == false);

    DualSimplexOptions opts;
    opts.force_dense_pivot_row = true;
    solver.setOptions(opts);
    CHECK(solver.getOptions().force_dense_pivot_row == true);

    // Stats start empty and stay empty until a solve runs.
    const auto& stats = solver.getRowPriceStats();
    CHECK(stats.sparse_assemblies == 0);
    CHECK(stats.dense_assemblies == 0);
    CHECK(stats.fill_in_fallbacks == 0);
    CHECK(stats.ema_alpha_density == 0.0);
}

// #379: row_price_actual_work charges each assembly the rows it visits and
// the nonzeros it multiplies, in place of the whole matrix. It changes the
// accounting only: the pivots, and so the optimum and basis, stay the same.
// The default flat charge cannot see which kernel ran; the actual one can.
TEST_CASE("DualSimplex: row_price_actual_work charges the kernel's own work",
          "[dual_simplex][row_price]") {
    // A column-generation master that stays hyper-sparse from the slack
    // basis, so the adaptive kernel takes the sparse path on its pivots.
    const auto lp = readMps(testDataDir() + "/grid2_master_0001.mps");

    struct Run {
        LpResult result;
        std::vector<BasisStatus> basis;
        DualSimplexSolver::RowPriceStats stats;
        DualSimplexSolver::DseFallbackStats dse;
    };
    auto solve = [&](bool actual_work, bool force_dense) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts;
        opts.dse_fallback_rule = DseFallbackRule::Cost;  // the rule that reads work units
        opts.row_price_actual_work = actual_work;
        opts.force_dense_pivot_row = force_dense;
        solver.setOptions(opts);
        solver.load(lp);
        Run run{solver.solve(), {}, solver.getRowPriceStats(), solver.getDseFallbackStats()};
        run.basis = solver.getBasis();
        return run;
    };
    const Run flat = solve(false, false);
    const Run flat_dense = solve(false, true);
    const Run actual = solve(true, false);
    const Run actual_dense = solve(true, true);

    for (const Run* run : {&flat, &flat_dense, &actual, &actual_dense}) {
        REQUIRE(run->result.status == Status::Optimal);
        CHECK(run->result.iterations == flat.result.iterations);
        CHECK_THAT(run->result.objective, WithinULP(flat.result.objective, 0));
        CHECK(run->basis == flat.basis);
        // The cost check reads work units, but on this model it fires the
        // same way under either charge.
        CHECK(run->dse.cost == flat.dse.cost);
        CHECK(run->dse.degenerate == flat.dse.degenerate);
    }
    CHECK(flat.dse.cost >= 1);
    REQUIRE(actual.stats.sparse_assemblies > 0);
    REQUIRE(actual_dense.stats.sparse_assemblies == 0);

    // The flat charge is kernel-blind; the actual one is below it, and lower
    // still on the sparse kernel, which never visits the rows BTRAN missed.
    CHECK(flat.result.work_units == flat_dense.result.work_units);
    CHECK(actual_dense.result.work_units < flat.result.work_units);
    CHECK(actual.result.work_units < actual_dense.result.work_units);
}

// #379: an abandoned sparse walk is charged the rows it reached and the dense
// scan that resumes after it. On the same pivots a fallback assembly is then
// charged less than the dense scan's by only the rows below its break row that
// BTRAN left at zero, at most m - 1. Every row of this LP has n >= m - 1
// nonzeros, so a lost walk share (at least n + 2 a fallback: the break row and
// its slack) exceeds the bound, and so does a lost resume share on any
// fallback that breaks before the last row.
TEST_CASE("DualSimplex: row_price_actual_work charges a fill-in fallback's walk and resume",
          "[dual_simplex][row_price]") {
    const Index m = 40;
    const auto lp = buildDenseLP(m, m);

    struct Run {
        LpResult result;
        std::vector<BasisStatus> basis;
        DualSimplexSolver::RowPriceStats stats;
        DualSimplexSolver::DseFallbackStats dse;
        uint64_t ticks = 0;
    };
    auto solve = [&](bool force_dense) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts;
        opts.row_price_actual_work = true;
        opts.force_dense_pivot_row = force_dense;
        solver.setOptions(opts);
        solver.load(lp);
        Run run{solver.solve(),
                {},
                solver.getRowPriceStats(),
                solver.getDseFallbackStats(),
                solver.workUnits().ticks()};
        run.basis = solver.getBasis();
        return run;
    };
    const Run adaptive = solve(false);
    const Run dense = solve(true);

    REQUIRE(adaptive.result.status == Status::Optimal);
    REQUIRE(dense.result.status == Status::Optimal);
    REQUIRE(adaptive.stats.fill_in_fallbacks > 0);
    REQUIRE(adaptive.stats.sparse_assemblies == 0);
    // The bound compares charges on the same pivot path. The charges differ
    // and feed the DSE cost check, so check what the path shows, not only its
    // length.
    REQUIRE(adaptive.result.iterations == dense.result.iterations);
    REQUIRE(adaptive.basis == dense.basis);
    REQUIRE(adaptive.dse.cost == dense.dse.cost);
    REQUIRE(adaptive.dse.degenerate == dense.dse.degenerate);
    CHECK_THAT(adaptive.result.objective, WithinAbs(dense.result.objective, 1e-9));

    REQUIRE(adaptive.ticks <= dense.ticks);
    CHECK(dense.ticks - adaptive.ticks <=
          static_cast<uint64_t>(adaptive.stats.fill_in_fallbacks) * static_cast<uint64_t>(m - 1));
}

// #622: the second work counter is a report. Under the defaults and the
// pricing arms it is calibrated on, a solve with it on has the same path and
// the same work units as one with it off.
TEST_CASE("DualSimplex: actual_work_counter leaves the path and work units alone",
          "[dual_simplex][work]") {
    using Stats = DualSimplexSolver::ActualWorkStats;
    enum class Arm { Default, Legacy, HighsDse, HighsDevex };
    const auto arm = GENERATE(Arm::Default, Arm::Legacy, Arm::HighsDse, Arm::HighsDevex);
    const auto model = GENERATE(0, 1, 2);
    const LpProblem lp = model == 0   ? readMps(testDataDir() + "/grid2_master_0001.mps")
                         : model == 1 ? buildDenseLP(40, 40)
                                      : buildDenseLP(20, 1200);
    CAPTURE(static_cast<int>(arm), model);

    struct Run {
        LpResult result;
        std::vector<BasisStatus> basis;
        DualSimplexSolver::RowPriceStats row_price;
        DualSimplexSolver::DseFallbackStats dse;
        Stats stats;
        std::uint64_t ticks = 0;
    };
    auto solve = [&](bool counter, bool times) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        DualSimplexOptions opts =
            arm == Arm::Legacy ? DualSimplexOptions::legacy() : DualSimplexOptions{};
        switch (arm) {
            case Arm::HighsDse:
                opts.pricing = PricingStrategy::SteepestEdge;
                opts.retain_dse_weights = true;
                opts.dse_exact_pivot_weight = true;
                break;
            case Arm::HighsDevex:
                opts.pricing = PricingStrategy::Devex;
                opts.devex_highs_update = true;
                opts.devex_highs_framework = true;
                break;
            default:
                break;
        }
        opts.actual_work_counter = counter;
        opts.actual_work_times = times;
        solver.setOptions(opts);
        solver.load(lp);
        Run run{solver.solve(),
                {},
                solver.getRowPriceStats(),
                solver.getDseFallbackStats(),
                solver.getActualWorkStats(),
                solver.workUnits().ticks()};
        run.basis = solver.getBasis();
        return run;
    };
    const Run off = solve(false, true);
    const Run on = solve(true, false);
    const Run timed = solve(true, true);

    REQUIRE(off.result.status == Status::Optimal);
    CHECK(off.stats.ticks() == 0);
    for (const Run* run : {&on, &timed}) {
        CHECK(run->result.status == off.result.status);
        CHECK(run->result.iterations == off.result.iterations);
        CHECK_THAT(run->result.objective, WithinULP(off.result.objective, 0));
        CHECK(run->basis == off.basis);
        CHECK(run->ticks == off.ticks);
        CHECK_THAT(run->result.work_units, WithinULP(off.result.work_units, 0));
        CHECK(run->dse.cost == off.dse.cost);
        CHECK(run->dse.degenerate == off.dse.degenerate);
        CHECK(run->row_price.sparse_assemblies == off.row_price.sparse_assemblies);
        CHECK(run->row_price.dense_assemblies == off.row_price.dense_assemblies);
        CHECK(run->stats.ticks() > 0);
    }
    // The clock is read only when asked for, and the charges do not read it.
    double seconds = 0.0;
    CHECK(timed.stats.ticks() == on.stats.ticks());
    for (std::size_t p = 0; p < on.stats.phase.size(); ++p) {
        CAPTURE(Stats::name(p));
        CHECK(std::string(Stats::name(p)) != "");
        CHECK(on.stats.phase[p].seconds == 0.0);
        CHECK(timed.stats.phase[p].seconds >= 0.0);
        CHECK(timed.stats.phase[p].loops == on.stats.phase[p].loops);
        CHECK(timed.stats.phase[p].lu == on.stats.phase[p].lu);
        seconds += timed.stats.phase[p].seconds;
    }
    CHECK(seconds > 0.0);
}

// The counter's LU ticks are the LU's, handed out whole: none lost between
// phases. Its counts are of one solve, so a re-solve from the optimum starts
// from zero.
TEST_CASE("DualSimplex: actual_work_counter hands out every LU tick, per solve",
          "[dual_simplex][work]") {
    using Stats = DualSimplexSolver::ActualWorkStats;
    const auto lp = readMps(testDataDir() + "/grid2_master_0001.mps");
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions opts;
    // The warm box check (#664, on since #774) prices with the factors the
    // previous solve left: after the cold solve they differ from those a warm
    // one leaves, and so would the second and third solves' ticks.
    opts.warm_box_phase1 = false;
    opts.actual_work_counter = true;
    solver.setOptions(opts);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const Stats first = solver.getActualWorkStats();
    std::uint64_t lu = 0;
    for (const auto& e : first.phase) {
        lu += e.lu;
    }
    // Beside the LU's, workUnits() holds the flat row price charge (the whole
    // matrix an assembly) and the infeasible-row scans, which Pricing's loops
    // include. A tick the phases lost would be left over.
    const auto& price = solver.getRowPriceStats();
    const std::uint64_t flat =
        static_cast<std::uint64_t>(price.sparse_assemblies + price.dense_assemblies) *
        static_cast<std::uint64_t>(lp.matrix.numNonzeros());
    const std::uint64_t ticks = solver.workUnits().ticks();
    CHECK(lu > 0);
    REQUIRE(ticks >= lu + flat);
    CHECK(ticks - lu - flat <= first.phase[Stats::Pricing].loops);
    for (const Stats::Phase p :
         {Stats::Rebuild, Stats::Pricing, Stats::RowSolve, Stats::RowPrice, Stats::RatioTest,
          Stats::ColumnSolve, Stats::PrimalUpdate, Stats::DualUpdate, Stats::WeightUpdate}) {
        CAPTURE(Stats::name(p));
        CHECK(first.phase[p].loops + first.phase[p].lu > 0);
    }

    REQUIRE(solver.solve().status == Status::Optimal);
    const Stats second = solver.getActualWorkStats();
    CHECK(second.ticks() < first.ticks());
    // Work the counter did not see is not the next solve's.
    solver.resetWorkUnits();
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getActualWorkStats().ticks() == second.ticks());
    Stats sum = first;
    sum.add(second);
    CHECK(sum.ticks() == first.ticks() + second.ticks());

    opts.actual_work_counter = false;
    solver.setOptions(opts);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getActualWorkStats().ticks() == 0);
}

TEST_CASE("DualSimplex: row_price_actual_work defaults to off", "[dual_simplex][options]") {
    DualSimplexSolver solver;
    CHECK(solver.getOptions().row_price_actual_work == false);
    const auto& dse = solver.getDseFallbackStats();
    CHECK(dse.cost == 0);
    CHECK(dse.degenerate == 0);
}

// ---------------------------------------------------------------------------
// A warm-started basis can outlive the bounds it was taken under: a
// branch-and-bound node installs the basis saved at its parent, whose bounds
// were tighter. A stale status is not cosmetic -- a variable marked Fixed is
// ineligible to enter the basis, so a variable that is no longer fixed stays
// pinned at a bound and the solve stops early and reports the result optimal.
// ---------------------------------------------------------------------------

TEST_CASE("DualSimplex: warm basis with stale Fixed statuses still reaches the optimum",
          "[dual_simplex][warm_start]") {
    LpProblem lp;
    lp.name = "warm_start_stale_fixed";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.num_rows = 4;
    lp.obj = {-3.0, -3.0, 1.0, 2.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 4.0, 4.0, 1.0};
    lp.col_type = {VarType::Integer, VarType::Integer, VarType::Integer, VarType::Integer};
    lp.col_names = {"x0", "x1", "x2", "x3"};
    lp.row_lower = {-4.0, -7.0, -5.0, -kInf};
    lp.row_upper = {kInf, 11.0, kInf, 6.0};
    lp.row_names = {"R0", "R1", "R2", "R3"};
    std::vector<Triplet> trips = {
        {0, 0, 5.0}, {1, 1, -5.0}, {1, 2, 5.0},  {1, 3, -5.0}, {2, 0, -5.0},
        {2, 2, 2.0}, {2, 3, -1.0}, {3, 0, -3.0}, {3, 1, 3.0},  {3, 3, -5.0},
    };
    lp.matrix = SparseMatrix(4, 4, std::move(trips));

    // Bounds of a node deeper in a tree, and a basis saved where x0, x2 and x3
    // were each fixed by branching. Under these bounds none of them is fixed.
    const std::vector<Real> node_lower = {0.0, 0.0, 0.0, 0.0};
    const std::vector<Real> node_upper = {1.0, 2.0, 1.0, 1.0};
    const std::vector<BasisStatus> stale_basis = {
        BasisStatus::Fixed, BasisStatus::Basic,   BasisStatus::Fixed, BasisStatus::Fixed,
        BasisStatus::Basic, BasisStatus::AtLower, BasisStatus::Basic, BasisStatus::Basic};

    DualSimplexSolver warm;
    warm.load(lp);
    warm.solve();
    for (Index j = 0; j < lp.num_cols; ++j) {
        warm.setColBounds(j, node_lower[j], node_upper[j]);
    }
    warm.setBasis(stale_basis);
    auto warm_result = warm.solve();

    DualSimplexSolver fresh;
    fresh.load(lp);
    for (Index j = 0; j < lp.num_cols; ++j) {
        fresh.setColBounds(j, node_lower[j], node_upper[j]);
    }
    auto fresh_result = fresh.solve();

    REQUIRE(fresh_result.status == Status::Optimal);
    REQUIRE(warm_result.status == fresh_result.status);
    CHECK_THAT(warm_result.objective, WithinAbs(fresh_result.objective, 1e-9));
}

TEST_CASE("DualSimplex: a warm start flips a column that was fixed at its upper bound (#927)",
          "[dual_simplex][warm_start]") {
    // min -4x - y + 3z, x + y - z <= 1.5, all in [0, 1]. The basis is saved
    // with x fixed at 1, where y = 0.5 is basic and x's reduced cost is -3.
    LpProblem lp;
    lp.name = "fixed_at_upper";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-4.0, -1.0, 3.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type.assign(3, VarType::Continuous);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.5};
    Real x_fixed = 1.0;
    Real x_upper = 1.0;
    Real y_upper = 1.0;
    std::vector<Real> expected = {1.0, 0.5, 0.0};
    Int iterations = 0;
    Int shifted = 0;
    std::vector<Real> row = {1.0, 1.0, -1.0};

    SECTION("the flipped start is optimal, with y recomputed") {}
    SECTION("one pivot after a branch on y") {
        y_upper = 0.0;
        expected = {1.0, 0.0, 0.0};
        iterations = 1;
    }
    SECTION("fixed at its lower bound, x stays there") {
        // The model in 1 - x.
        lp.obj[0] = 4.0;
        row[0] = -1.0;
        lp.row_upper = {0.5};
        x_fixed = 0.0;
        y_upper = 0.0;
        expected = {0.0, 0.0, 0.0};
        iterations = 1;
    }
    SECTION("without an upper bound the cost still shifts") {
        x_upper = kInf;
        y_upper = 0.0;
        expected = {2.5, 0.0, 1.0};
        iterations = -1;  // not checked
        shifted = 1;
    }
    lp.matrix = SparseMatrix(1, 3, std::move(row), {0, 1, 2}, {0, 3});

    DualSimplexSolver solver;
    solver.setOptions(DualSimplexOptions::legacy());
    solver.setVerbose(false);
    solver.load(lp);
    solver.setColBounds(0, x_fixed, x_fixed);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto basis = solver.getBasis();
    REQUIRE(basis[0] == BasisStatus::Fixed);
    REQUIRE(basis[1] == BasisStatus::Basic);

    solver.setColBounds(0, 0.0, x_upper);
    solver.setColBounds(1, 0.0, y_upper);
    solver.setBasis(basis);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(solver.getDegeneracyStats().cost_shifted_columns == shifted);
    if (iterations >= 0) {
        CHECK(result.iterations == iterations);
    }
    const auto x = solver.getPrimalValues();
    Real objective = 0.0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        CAPTURE(j);
        CHECK_THAT(x[j], WithinAbs(expected[j], 1e-9));
        objective += lp.obj[j] * expected[j];
    }
    CHECK_THAT(result.objective, WithinAbs(objective, 1e-9));
}

// ---------------------------------------------------------------------------
// Farkas certificate (getDualRay, issue #202)
// ---------------------------------------------------------------------------
namespace {

struct FarkasCheck {
    bool signs_ok = true;      // y_i's sign is allowed by row i's finite bounds
    bool finite = true;        // alpha and beta are finite
    long double alpha = 0.0L;  // min of (A^T y)^T x over the column bounds
    long double beta = 0.0L;   // max of y^T s over the row bounds
};

/// Check the LpSolver::getDualRay() contract on `lp` in long double. The row
/// signs are checked exactly, as promised; entries of d = A^T y below `tol`
/// (relative to the ray's largest entry) count as zero.
FarkasCheck checkFarkas(const LpProblem& lp, const std::vector<Real>& y, Real tol = 1e-9) {
    FarkasCheck out;
    long double ymax = 0.0L;
    for (Real v : y) {
        ymax = std::max(ymax, std::abs(static_cast<long double>(v)));
    }
    const long double eps = static_cast<long double>(tol) * ymax;

    for (Index i = 0; i < lp.num_rows; ++i) {
        const long double yi = y[static_cast<std::size_t>(i)];
        const Real rl = lp.row_lower[i];
        const Real ru = lp.row_upper[i];
        if (yi > 0.0L) {
            out.signs_ok = out.signs_ok && ru != kInf;
            out.beta += yi * ru;
        } else if (yi < 0.0L) {
            out.signs_ok = out.signs_ok && rl != -kInf;
            out.beta += yi * rl;
        }
    }

    std::vector<long double> d(static_cast<std::size_t>(lp.num_cols), 0.0L);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            d[static_cast<std::size_t>(row.indices[p])] +=
                static_cast<long double>(row.values[p]) * y[static_cast<std::size_t>(i)];
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        const long double dj = d[static_cast<std::size_t>(j)];
        if (dj > eps) {
            out.alpha += dj * lp.col_lower[j];
        } else if (dj < -eps) {
            out.alpha += dj * lp.col_upper[j];
        }
    }
    out.finite = std::isfinite(out.alpha) && std::isfinite(out.beta);
    return out;
}

LpProblem buildLp(Sense sense, std::vector<Real> obj, std::vector<Real> col_lower,
                  std::vector<Real> col_upper, std::vector<Real> row_lower,
                  std::vector<Real> row_upper, std::vector<Triplet> entries) {
    LpProblem lp;
    lp.sense = sense;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.num_rows = static_cast<Index>(row_lower.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(col_lower);
    lp.col_upper = std::move(col_upper);
    lp.col_type.assign(static_cast<std::size_t>(lp.num_cols), VarType::Continuous);
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

/// Solve `lp`, require Infeasible, and check the ray it returns.
void requireValidRay(const LpProblem& lp) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Infeasible);

    const auto y = solver.getDualRay();
    REQUIRE(static_cast<Index>(y.size()) == lp.num_rows);
    const auto check = checkFarkas(lp, y);
    CAPTURE(y, static_cast<double>(check.alpha), static_cast<double>(check.beta));
    CHECK(check.signs_ok);
    REQUIRE(check.finite);
    // Scale-free margin: the ray's length is arbitrary.
    long double ynorm = 0.0L;
    for (Real v : y) {
        ynorm += std::abs(static_cast<long double>(v));
    }
    CHECK(check.alpha - check.beta > 1e-9L * ynorm);
}

}  // namespace

TEST_CASE("DualSimplex: dual ray certifies x >= 1, x <= 0", "[dual_simplex][farkas]") {
    // x is free, so the rows alone must carry the proof.
    requireValidRay(buildLp(Sense::Minimize, {1.0}, {-kInf}, {kInf}, {1.0, -kInf}, {kInf, 0.0},
                            {{0, 0, 1.0}, {1, 0, 1.0}}));
    // The same with x >= 0, as in the existing infeasible test.
    requireValidRay(buildLp(Sense::Minimize, {1.0}, {0.0}, {kInf}, {5.0, -kInf}, {kInf, 3.0},
                            {{0, 0, 1.0}, {1, 0, 1.0}}));
}

TEST_CASE("DualSimplex: dual ray certifies infeasible equality rows", "[dual_simplex][farkas]") {
    // x + y = 5 and 2x + 2y = 4, x and y free: only equalities, so the ray's
    // signs are unrestricted and only beta < alpha = 0 can fail.
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {-kInf, -kInf}, {kInf, kInf}, {5.0, 4.0},
                            {5.0, 4.0}, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 2.0}}));
    // x + y = 5 with x, y in [0, 2]: the column bounds carry half the proof.
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                            {{0, 0, 1.0}, {0, 1, 1.0}}));
    // Violated from the other side: x + y = -1 with x, y >= 0.
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {-1.0}, {-1.0},
                            {{0, 0, 1.0}, {0, 1, 1.0}}));
}

TEST_CASE("DualSimplex: dual ray certifies infeasible ranged rows", "[dual_simplex][farkas]") {
    // 3 <= x + 2y <= 4 against x + y <= 1, x, y >= 0: the range's lower side
    // is the one that cannot be met.
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {3.0, -kInf},
                            {4.0, 1.0}, {{0, 0, 1.0}, {0, 1, 2.0}, {1, 0, 1.0}, {1, 1, 1.0}}));
    // -4 <= -x - 2y <= -3, the same row negated: now its upper side binds.
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {-4.0, -kInf},
                            {-3.0, 1.0}, {{0, 0, -1.0}, {0, 1, -2.0}, {1, 0, 1.0}, {1, 1, 1.0}}));
}

TEST_CASE("DualSimplex: dual ray is independent of sense and survives scaling",
          "[dual_simplex][farkas]") {
    // Badly scaled on purpose so the solver's scaling is exercised, and
    // maximized, which flips the internal objective but must not flip the ray:
    // 1000 x + 0.001 y >= 5000 with x <= 2, y <= 1000.
    requireValidRay(buildLp(Sense::Maximize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 1000.0}, {5000.0},
                            {kInf}, {{0, 0, 1000.0}, {0, 1, 0.001}}));
}

TEST_CASE("DualSimplex: dual ray carries the row scaling back", "[dual_simplex][farkas]") {
    // Several rows with scales far apart, so equilibration gives each row its
    // own factor: a ray left in scaled space would mix them up.
    //   r0: 1000 x + 1000 y >= 3000   (needs x + y >= 3)
    //   r1: 0.001 x          <= 0.001 (x <= 1)
    //   r2:          0.01 y  <= 0.01  (y <= 1)
    //   r3: 50 x - 0.02 y    in [-100, 100] (slack, never binding)
    requireValidRay(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf},
                            {3000.0, -kInf, -kInf, -100.0}, {kInf, 0.001, 0.01, 100.0},
                            {{0, 0, 1000.0},
                             {0, 1, 1000.0},
                             {1, 0, 0.001},
                             {2, 1, 0.01},
                             {3, 0, 50.0},
                             {3, 1, -0.02}}));
}

TEST_CASE("DualSimplex: no dual ray without a proof in the last solve", "[dual_simplex][farkas]") {
    // x + y = 5 with x, y in [0, 2] is infeasible; with x <= 10 it is not.
    // Re-solved with no iterations allowed, nothing is proven: the verdict is
    // the iteration limit, not the first solve's Infeasible (#222), and there
    // is no ray.
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Infeasible);
    REQUIRE_FALSE(solver.getDualRay().empty());
    solver.setColBounds(0, 0.0, 10.0);
    solver.setIterationLimit(0);
    CHECK(solver.solve().status == Status::IterLimit);
    CHECK(solver.getDualRay().empty());
}

TEST_CASE("DualSimplex: a column bound change drops the dual ray", "[dual_simplex][farkas]") {
    // The ray of x + y = 5 over [0, 2]^2 proves infeasibility against the
    // column bounds; once x may reach 10 it proves nothing, and the solver
    // must not hand it out before the next solve (#249).
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Infeasible);
    REQUIRE_FALSE(solver.getDualRay().empty());
    solver.setColBounds(0, 0.0, 10.0);
    CHECK(solver.getDualRay().empty());
}

TEST_CASE("DualSimplex: an iteration-limited re-solve does not keep the last verdict",
          "[dual_simplex]") {
    // min x + 2y s.t. x + y >= 1 over [0, 2]^2 solves to Optimal 1 at x = 1.
    // Capping x at 0.5 needs a pivot to y; with none allowed the re-solve
    // must report the limit, not the first solve's Optimal (#222).
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(buildLp(Sense::Minimize, {1.0, 2.0}, {0.0, 0.0}, {2.0, 2.0}, {1.0}, {kInf},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Optimal);
    solver.setColBounds(0, 0.0, 0.5);
    solver.setIterationLimit(0);
    CHECK(solver.solve().status == Status::IterLimit);
}

TEST_CASE("DualSimplex: a ray with a zero Farkas gap fails the contract",
          "[dual_simplex][farkas]") {
    // x + y = 0 over x, y >= 0 is feasible at the origin. The ray y = 1 has
    // d = (1, 1) against lower bounds 0 and a row side of 0: every term is
    // zero, so its gap is exactly zero and it proves nothing (#545). The ray
    // y = -1 of x + y = 5 over [0, 2]^2 has alpha = -4 against beta = -5, a
    // gap of 1, and passes.
    using Access = mipx::test::DualSimplexPricingAccess;
    DualSimplexOptions options;
    options.enable_scaling = false;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {0.0}, {0.0},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(Access::rayMeetsContract(solver, {1.0}));

    solver.load(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Infeasible);
    CHECK(Access::rayMeetsContract(solver, {-1.0}));
}

TEST_CASE("DualSimplex: an empty ratio test is rechecked on fresh factors",
          "[dual_simplex][farkas]") {
    // An empty ratio test reads the leaving row's violation from updated
    // primals, which can be drift. Before declaring Infeasible, even from a
    // dual-feasible iterate, the solver refactorizes and recomputes once and
    // declares only if the row from the fresh factors is empty too (#545).
    // x + y = 5 over [0, 2]^2 with zero costs is dual feasible throughout.
    DualSimplexOptions options;
    options.enable_scaling = false;
    options.enable_cost_perturbation = false;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(buildLp(Sense::Minimize, {0.0, 0.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                        {{0, 0, 1.0}, {0, 1, 1.0}}));
    REQUIRE(solver.solve().status == Status::Infeasible);
    CHECK(solver.getRefactorStats().empty_ratio_test == 1);
    CHECK_FALSE(solver.getDualRay().empty());
}

TEST_CASE("DualSimplex: dual ray is empty unless the solve was infeasible",
          "[dual_simplex][farkas]") {
    DualSimplexSolver solver;
    solver.setVerbose(false);

    SECTION("optimal") {
        solver.load(buildTrivialLP());
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(solver.getDualRay().empty());
    }

    SECTION("unbounded") {
        solver.load(buildLp(Sense::Minimize, {-1.0}, {0.0}, {kInf}, {-1.0}, {kInf}, {{0, 0, 1.0}}));
        REQUIRE(solver.solve().status == Status::Unbounded);
        CHECK(solver.getDualRay().empty());
    }

    SECTION("optimal after an infeasible solve") {
        // x + y = 5 with x, y in [0, 2], then x's upper bound relaxed.
        solver.load(buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {2.0, 2.0}, {5.0}, {5.0},
                            {{0, 0, 1.0}, {0, 1, 1.0}}));
        REQUIRE(solver.solve().status == Status::Infeasible);
        REQUIRE_FALSE(solver.getDualRay().empty());
        solver.setColBounds(0, 0.0, 10.0);
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(solver.getDualRay().empty());
    }

    SECTION("before any solve") {
        solver.load(buildTrivialLP());
        CHECK(solver.getDualRay().empty());
    }
}

namespace {

// Loaded with HiGHS's power-of-two equilibration (#540).
void loadPow2(DualSimplexSolver& solver, const LpProblem& lp, Int max_pow2 = 20) {
    solver.setVerbose(false);
    auto opts = solver.getOptions();
    opts.scaling_strategy = ScalingStrategy::Pow2Equilibration;
    opts.scaling_max_pow2 = max_pow2;
    solver.setOptions(opts);
    solver.load(lp);
}

// Every factor an exact power of two within [2^-max_pow2, 2^max_pow2].
void requirePow2Factors(std::span<const Real> factors, Int max_pow2) {
    for (const Real f : factors) {
        int exp = 0;
        CHECK(std::frexp(f, &exp) == 0.5);
        CHECK(std::abs(exp - 1) <= max_pow2);
    }
}

// The matrix the basis is factorized from is [A | -I] of lp, as scaled now.
void requireBasisMatrixOf(const DualSimplexSolver& solver, const LpProblem& lp) {
    const SparseMatrix& matrix = solver.basisMatrixForBench();
    const auto row_scale = solver.rowScaleFactors();
    const auto col_scale = solver.colScaleFactors();
    REQUIRE(matrix.numRows() == lp.num_rows);
    REQUIRE(matrix.numCols() == lp.num_cols + lp.num_rows);
    CHECK(matrix.numNonzeros() == lp.matrix.numNonzeros() + lp.num_rows);
    for (Index i = 0; i < lp.num_rows; ++i) {
        CHECK(matrix.coeff(i, lp.num_cols + i) == -1.0);
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            CAPTURE(i, j);
            CHECK_THAT(matrix.coeff(i, j),
                       WithinRel(row.values[k] * row_scale[i] * col_scale[j], 1e-12));
        }
    }
}

// min x + 0.01 y + 50 z, entries spread over seven orders of magnitude.
LpProblem badlyScaledLp() {
    return buildLp(Sense::Minimize, {1.0, 0.01, 50.0}, {0.0, 0.0, 0.0}, {kInf, kInf, kInf},
                   {1.0e4, 0.002, -kInf}, {kInf, kInf, 1.0e3},
                   {{0, 0, 1.0e4},
                    {0, 1, 2.0},
                    {1, 1, 0.001},
                    {1, 2, 3.0},
                    {2, 0, 1.0},
                    {2, 1, 1.0},
                    {2, 2, 1.0}});
}

}  // namespace

TEST_CASE("DualSimplex: pow2 scaling gives power-of-two factors and the same optimum",
          "[dual_simplex][scaling]") {
    const auto lp = badlyScaledLp();
    DualSimplexSolver solver;
    loadPow2(solver, lp);
    REQUIRE(solver.isScaled());
    requirePow2Factors(solver.rowScaleFactors(), 20);
    requirePow2Factors(solver.colScaleFactors(), 20);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    DualSimplexSolver plain;
    plain.setVerbose(false);
    auto opts = plain.getOptions();
    opts.enable_scaling = false;
    plain.setOptions(opts);
    plain.load(lp);
    const auto expected = plain.solve();
    REQUIRE(expected.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinRel(expected.objective, 1e-9));
}

TEST_CASE("DualSimplex: pow2 scaling caps its factors", "[dual_simplex][scaling]") {
    // A 1e6 against a 1e-6 wants factors near 1e±3, far past 2^±2.
    const auto lp = buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {1.0, 1.0},
                            {kInf, kInf}, {{0, 0, 1.0e6}, {0, 1, 1.0}, {1, 1, 1.0e-6}});
    DualSimplexSolver solver;
    loadPow2(solver, lp, 2);
    REQUIRE(solver.isScaled());
    requirePow2Factors(solver.rowScaleFactors(), 2);
    requirePow2Factors(solver.colScaleFactors(), 2);
    // By hand: every pass clamps x and r0 to 2^-2, y and r1 to 2^2.
    CHECK(std::ranges::equal(solver.colScaleFactors(), std::array{0.25, 4.0}));
    CHECK(std::ranges::equal(solver.rowScaleFactors(), std::array{0.25, 4.0}));
    CHECK(solver.solve().status == Status::Optimal);
}

TEST_CASE("DualSimplex: pow2 scaling leaves a matrix within [0.2, 5] alone",
          "[dual_simplex][scaling]") {
    // Rows of 0.25s and 4s, which the passes would scale to all 1s with an
    // improvement of about 136: only the band turns it down.
    DualSimplexSolver solver;
    loadPow2(solver, buildLp(Sense::Minimize, {1.0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {1.0, 1.0},
                             {kInf, kInf}, {{0, 0, 0.25}, {0, 1, 0.25}, {1, 0, 4.0}, {1, 1, 4.0}}));
    CHECK_FALSE(solver.isScaled());
    CHECK(std::ranges::all_of(solver.colScaleFactors(), [](Real f) { return f == 1.0; }));
    CHECK(std::ranges::all_of(solver.rowScaleFactors(), [](Real f) { return f == 1.0; }));
    CHECK(solver.solve().status == Status::Optimal);
}

TEST_CASE("DualSimplex: pow2 scaling takes costs in when one is under 0.1",
          "[dual_simplex][scaling]") {
    // The same matrix; only the smallest cost moves across 0.1.
    const auto build = [](Real c0) {
        return buildLp(Sense::Minimize, {c0, 1.0}, {0.0, 0.0}, {kInf, kInf}, {1.0, 1.0},
                       {kInf, kInf}, {{0, 0, 1.0}, {0, 1, 100.0}, {1, 1, 1.0}});
    };
    // Over 0.1 the costs play no part, so 0.5 and 0.2 scale alike.
    DualSimplexSolver high;
    DualSimplexSolver lower;
    DualSimplexSolver with;
    loadPow2(high, build(0.5));
    loadPow2(lower, build(0.2));
    loadPow2(with, build(0.01));
    REQUIRE(high.isScaled());
    REQUIRE(lower.isScaled());
    REQUIRE(with.isScaled());
    CHECK(std::ranges::equal(high.colScaleFactors(), lower.colScaleFactors()));
    CHECK(std::ranges::equal(high.rowScaleFactors(), lower.rowScaleFactors()));
    CHECK_FALSE(std::ranges::equal(high.colScaleFactors(), with.colScaleFactors()));
}

TEST_CASE("DualSimplex: pow2 scaling drops factors that do not improve the matrix",
          "[dual_simplex][scaling]") {
    // Outside the band, and the 0.001 cost joins the passes. The factors they
    // reach leave [[1, 0.625], [10, 0.0625]], an improvement of about 0.018.
    DualSimplexSolver solver;
    loadPow2(solver, buildLp(Sense::Minimize, {0.001, 1.0}, {0.0, 0.0}, {kInf, kInf}, {1.0, 1.0},
                             {kInf, kInf}, {{0, 0, 1.0}, {0, 1, 10.0}, {1, 0, 10.0}, {1, 1, 1.0}}));
    CHECK_FALSE(solver.isScaled());
    CHECK(std::ranges::all_of(solver.colScaleFactors(), [](Real f) { return f == 1.0; }));
    CHECK(std::ranges::all_of(solver.rowScaleFactors(), [](Real f) { return f == 1.0; }));
    CHECK(solver.solve().status == Status::Optimal);
}

TEST_CASE("DualSimplex: the unscaled clean-up enters a column by its reach (#693)",
          "[dual_simplex][final_dual_tol]") {
    // #599's seed 157364, presolved. The scaled pass stops with x0 at its
    // upper bound 3000.2 and d0 = 1e-9 (2e-10 scaled), under every dual
    // tolerance; x0 is free below, and moving it to about 0 takes the
    // objective from -2.9999999998 to the optimum -3.00000299999. The
    // unscaled check refutes the gap, and the clean-up enters x0 by its reach.
    const LpProblem lp =
        buildLp(Sense::Minimize, {0.0, 1.0}, {-kInf, -3.0000029999900102},
                {3000.2233261710671, -2.9999999997666738}, {-3000002.99999, -kInf}, {kInf, -0.003},
                {{0, 0, -0.001}, {0, 1, 1000000.0}, {1, 0, -100.0}, {1, 1, 0.001}});
    SECTION("defaults: the optimum") {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK_THAT(res.objective, WithinAbs(-3.00000299999, 1e-9));
        CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 1);
        const auto x = solver.getPrimalValues();
        CHECK_THAT(x[0], WithinAbs(0.0, 1e-9));
        CHECK(solver.getBasis()[0] == BasisStatus::Basic);
    }
    SECTION("final dual tolerance off: no reach entries, as before") {
        DualSimplexOptions options;
        options.final_dual_tolerance = 0.0;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(options);
        solver.load(lp);
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK_THAT(res.objective, WithinAbs(-2.9999999997666738, 1e-12));
        CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 0);
    }
}

TEST_CASE("DualSimplex: a small structural price with no far bound triggers cleanup (#697)",
          "[dual_simplex][final_dual_tol]") {
    // The slack basis holds at x = 0. The cost is below even the final dual
    // tolerance, but moving to the row's upper side gains 0.03.
    const auto lp =
        buildLp(Sense::Minimize, {-3e-10}, {0.0}, {kInf}, {-kInf}, {1e8}, {{0, 0, 1.0}});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const LpResult res = solver.solve();
    REQUIRE(res.status == Status::Optimal);
    CHECK_THAT(res.objective, WithinAbs(-0.03, 1e-12));
    CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 1);
}

TEST_CASE("DualSimplex: a warm reach-only failure tries unscaled cleanup (#711)",
          "[dual_simplex][final_dual_tol]") {
    const auto lp = buildLp(Sense::Minimize, {-3e-10, -3e-10}, {0.0, 0.0}, {kInf, kInf},
                            {-kInf, -kInf}, {1e8, 2e8}, {{0, 0, 1.0}, {1, 1, 1.0}});
    const std::vector warm_basis{BasisStatus::AtLower, BasisStatus::AtLower, BasisStatus::Basic,
                                 BasisStatus::Basic};
    DualSimplexOptions options;
    DualSimplexSolver solver;
    solver.setVerbose(false);
    SECTION("verified cleanup avoids a cold retry") {
        solver.setOptions(options);
        solver.load(lp);
        REQUIRE(solver.isScaled());
        solver.setBasis(warm_basis);
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK_THAT(res.objective, WithinAbs(-0.09, 1e-12));
        CHECK(solver.checkedOptimalObjective().has_value());
        CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 2);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        // #804's counters: the clean-up ran and verified, no cold retry.
        CHECK(solver.basisStartStats().reach_only_cleanup);
        CHECK_FALSE(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 0);
        // A re-solve from the verified optimum takes no clean-up and reports
        // none (the cold retry's test clears all three).
        const LpResult again = solver.solve();
        REQUIRE(again.status == Status::Optimal);
        CHECK_THAT(again.objective, WithinAbs(-0.09, 1e-12));
        CHECK_FALSE(solver.basisStartStats().reach_only_cleanup);
    }
    SECTION("cleanup that spends the solve budget restores the warm point") {
        solver.setOptions(options);
        solver.load(lp);
        REQUIRE(solver.isScaled());
        solver.setBasis(warm_basis);
        solver.setIterationLimit(1);
        const LpResult res = solver.solve();
        CHECK(res.status == Status::IterLimit);
        CHECK(res.iterations == 1);
        CHECK(res.objective == 0.0);
        CHECK(solver.getBasis() == warm_basis);
        CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 1);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        // The clean-up ran; its withdrawn verdict never reached the retry.
        CHECK(solver.basisStartStats().reach_only_cleanup);
        CHECK_FALSE(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 0);
    }
    SECTION("scaling off leaves the ordinary warm verdict in place") {
        options.enable_scaling = false;
        solver.setOptions(options);
        solver.load(lp);
        REQUIRE_FALSE(solver.isScaled());
        solver.setBasis(warm_basis);
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK(res.objective == 0.0);
        CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 0);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        CHECK_FALSE(solver.basisStartStats().reach_only_cleanup);
        CHECK_FALSE(solver.basisStartStats().cold_fallback);
    }
}

TEST_CASE("DualSimplex: an unverified warm reach cleanup retries cold (#711)",
          "[dual_simplex][final_dual_tol]") {
    // Both x columns improve the warm basis of the y columns. Cleanup can
    // price only one in, while the cold feasibility pass can select both.
    const auto lp = buildLp(Sense::Minimize, {-3e-10, -3e-10, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                            {kInf, kInf, kInf, kInf}, {1e8, 2e8}, {1e8, 2e8},
                            {{0, 0, 2.0}, {1, 1, 2.0}, {0, 2, 1.0}, {1, 3, 1.0}});
    DualSimplexOptions options;
    options.final_dual_tolerance_iter_limit = 1;
    options.actual_work_counter = true;
    DualSimplexSolver cold;
    cold.setVerbose(false);
    cold.setOptions(options);
    cold.load(lp);
    const LpResult direct = cold.solve();
    REQUIRE(direct.status == Status::Optimal);

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(lp);
    REQUIRE(solver.isScaled());
    const std::vector warm_basis{BasisStatus::AtLower, BasisStatus::AtLower, BasisStatus::Basic,
                                 BasisStatus::Basic,   BasisStatus::Fixed,   BasisStatus::Fixed};
    solver.setBasis(warm_basis);
    SECTION("the cold retry completes") {
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK_THAT(res.objective, WithinAbs(-0.045, 1e-12));
        CHECK(solver.checkedOptimalObjective().has_value());
        CHECK(res.iterations == direct.iterations + 1);
        CHECK(res.work_units > direct.work_units);
        CHECK(solver.basisStartStats().cold_start);
        // #804's counters: the iterations before the retry are the solve's
        // less the cold retry's, here the clean-up's one.
        CHECK(solver.basisStartStats().reach_only_cleanup);
        CHECK(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations ==
              res.iterations - direct.iterations);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 1);
        CHECK(solver.getRefactorStats().unscaled_cleanup == 1);
        requireBasisMatrixOf(solver, lp);
        // The counters are the last solve's: a re-solve from the cold
        // retry's verified optimum clears all three.
        const LpResult again = solver.solve();
        REQUIRE(again.status == Status::Optimal);
        CHECK_THAT(again.objective, WithinAbs(-0.045, 1e-12));
        CHECK_FALSE(solver.basisStartStats().reach_only_cleanup);
        CHECK_FALSE(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 0);
    }
    SECTION("the cold retry gets only the remaining iterations") {
        solver.setIterationLimit(2);
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::IterLimit);
        CHECK(res.iterations == 2);
        CHECK(res.objective == 0.0);
        CHECK(solver.getBasis() == warm_basis);
        CHECK(solver.getRefactorStats().cold_restore == 1);
        CHECK(solver.basisStartStats().cold_start);
        // A retry stopped on its limit still counts as one.
        CHECK(solver.basisStartStats().reach_only_cleanup);
        CHECK(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 1);
        CHECK(solver.getRefactorStats().unscaled_cleanup == 1);
    }
    SECTION("the work budget also covers the warm pass and cleanup") {
        REQUIRE(cold.solveWork() > 0);
        solver.setWorkLimit(cold.solveWork());
        const LpResult res = solver.solve();
        REQUIRE(res.status == Status::IterLimit);
        CHECK(res.objective == 0.0);
        CHECK(solver.getBasis() == warm_basis);
        CHECK(solver.solveWork() >= cold.solveWork());
        // The warm pass and clean-up spend the work budget, so the verdict
        // is withdrawn before any cold retry.
        CHECK(solver.basisStartStats().reach_only_cleanup);
        CHECK_FALSE(solver.basisStartStats().cold_fallback);
        CHECK(solver.basisStartStats().fallback_warm_iterations == 0);
        CHECK_FALSE(solver.basisStartStats().cold_start);
        CHECK(solver.getRefactorStats().unscaled_cleanup == 1);
    }
}

TEST_CASE("DualSimplex: a warm reach cleanup keeps a validated primal ray (#711)",
          "[dual_simplex][final_dual_tol]") {
    // The tiny cost is resolvable, and x can increase without a bound or row
    // blocking it. The warm slack basis at x = 0 provides a feasible point.
    const auto lp = buildLp(Sense::Minimize, {-3e-10}, {0.0}, {kInf}, {0.0}, {kInf}, {{0, 0, 1.0}});
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.isScaled());
    solver.setBasis(std::array{BasisStatus::AtLower, BasisStatus::Basic});
    REQUIRE(solver.solve().status == Status::Unbounded);
    const auto ray = solver.getPrimalRay();
    REQUIRE(ray.size() == 1);
    CHECK(ray[0] > 0.0);
    CHECK(solver.getDegeneracyStats().final_dual_reach_entries == 1);
    CHECK_FALSE(solver.basisStartStats().cold_start);
}

namespace {

// A packing LP over boxed columns whose optimum has many basic structurals.
LpProblem keptBasisPacking() {
    constexpr Index kCols = 80;
    constexpr Index kRows = 40;
    LpProblem lp;
    lp.num_cols = kCols;
    lp.num_rows = kRows;
    std::mt19937 rng(890U);
    const auto value = [&] { return 1.0 + 8.0 * mipx::test::drawUnit(rng); };
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        lp.obj.push_back(-value());
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(1.0);
        lp.col_type.push_back(VarType::Continuous);
        std::set<Index> rows;
        while (rows.size() < 6) {
            rows.insert(mipx::test::drawInt(rng, 0, kRows - 1));
        }
        for (const Index i : rows) {
            entries.push_back({i, j, value()});
        }
    }
    lp.row_lower.assign(kRows, -kInf);
    lp.row_upper.assign(kRows, 20.0);
    lp.matrix = SparseMatrix(kRows, kCols, entries);
    return lp;
}

std::vector<Index> basicColumns(const DualSimplexSolver& solver, Index num_cols) {
    const auto basis = solver.getBasis();
    std::vector<Index> out;
    for (Index j = 0; j < num_cols; ++j) {
        if (basis[static_cast<std::size_t>(j)] == BasisStatus::Basic) {
            out.push_back(j);
        }
    }
    return out;
}

}  // namespace

TEST_CASE("DualSimplex: a solve from a kept basis ends as one from the basis alone",
          "[dual_simplex][kept_basis]") {
    auto options = DualSimplexOptions::legacy();
    options.lu_forrest_tomlin = GENERATE(false, true);
    // At 2 updates nearly every solve refactorizes, so the LU cannot go back.
    options.lu_update_limit = GENERATE(0, 2);
    options.retain_dse_weights = GENERATE(false, true);
    options.pricing = GENERATE(PricingStrategy::Auto, PricingStrategy::Devex);
    const bool keep_weights = GENERATE(false, true);
    CAPTURE(options.lu_forrest_tomlin, options.lu_update_limit, options.retain_dse_weights,
            static_cast<int>(options.pricing), keep_weights);
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto basis = solver.getBasis();
    const auto columns = basicColumns(solver, lp.num_cols);
    REQUIRE(columns.size() > 10);
    DualSimplexSolver fresh = solver;

    auto kept = solver.keepBasis();
    REQUIRE(kept);
    Int kept_refactors = 0;
    Int fresh_refactors = 0;
    bool solve_refactorized = false;
    for (const Index j : columns) {
        for (const Real fixed : {0.0, 1.0}) {
            CAPTURE(j, fixed);
            fresh.setBasis(basis);
            fresh.setColBounds(j, fixed, fixed);
            const auto want = fresh.solve();
            fresh_refactors += fresh.getRefactorStats().total();
            CHECK_FALSE(fresh.basisStartStats().kept_factors);
            fresh.setColBounds(j, 0.0, 1.0);

            REQUIRE(solver.returnToBasis(*kept, keep_weights));
            CHECK(solver.getBasis() == basis);
            solver.setColBounds(j, fixed, fixed);
            const auto got = solver.solve();
            const auto& refactors = solver.getRefactorStats();
            CHECK(solver.basisStartStats().kept_factors);
            CHECK(refactors.start == 0);
            // The return factorizes only if the LU could not go back: after a
            // solve that factorized, or updated a Forrest-Tomlin LU.
            CHECK(refactors.edits <= 1);
            if (!options.lu_forrest_tomlin) {
                CHECK(refactors.edits == (solve_refactorized ? 1 : 0));
            }
            solve_refactorized = refactors.total() > refactors.edits;
            kept_refactors += refactors.total();
            solver.setColBounds(j, 0.0, 1.0);

            REQUIRE(got.status == want.status);
            CHECK_THAT(got.objective, WithinAbs(want.objective, 1e-6));
        }
    }
    if (!options.lu_forrest_tomlin && options.lu_update_limit == 0) {
        CHECK(kept_refactors < fresh_refactors);
    }

    // Back at the node's own bounds, its optimum stands.
    REQUIRE(solver.returnToBasis(*kept, keep_weights));
    const auto again = solver.solve();
    CHECK(again.status == Status::Optimal);
    CHECK(again.iterations == 0);
}

TEST_CASE("DualSimplex: a solve from a kept basis starts from its pricing weights if asked",
          "[dual_simplex][kept_basis]") {
    auto options = DualSimplexOptions::legacy();
    options.pricing = GENERATE(PricingStrategy::SteepestEdge, PricingStrategy::Devex);
    options.retain_dse_weights = GENERATE(false, true);
    CAPTURE(static_cast<int>(options.pricing), options.retain_dse_weights);
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto rowWeights = [&] {
        const auto weights = mipx::test::DualSimplexPricingAccess::rowWeights(solver);
        return std::vector<Real>(weights.begin(), weights.end());
    };
    const auto node_weights = rowWeights();
    const std::vector<Real> unit(node_weights.size(), 1.0);
    // Devex resets to unit weights every 200 pivots, so a model whose solve
    // ends on such a pivot keeps none (#916).
    REQUIRE(node_weights != unit);
    const Index fixed = basicColumns(solver, lp.num_cols).front();
    auto kept = solver.keepBasis();
    REQUIRE(kept);

    for (const bool keep_weights : {true, false, true}) {
        CAPTURE(keep_weights);
        solver.setColBounds(fixed, 0.0, 0.0);
        REQUIRE(solver.solve().iterations > 0);
        CHECK(rowWeights() != node_weights);
        solver.setColBounds(fixed, 0.0, 1.0);
        REQUIRE(solver.returnToBasis(*kept, keep_weights));
        // No pivot, so the weights it ends with are those it started from.
        REQUIRE(solver.solve().iterations == 0);
        CHECK(rowWeights() == (keep_weights ? node_weights : unit));
    }
}

TEST_CASE("DualSimplex: a kept basis outlives another basis but no edit of the model",
          "[dual_simplex][kept_basis]") {
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(DualSimplexOptions::legacy());
    solver.load(lp);
    CHECK_FALSE(solver.keepBasis());  // no basis yet
    const auto root = solver.solve();
    REQUIRE(root.status == Status::Optimal);
    const auto basis = solver.getBasis();
    auto kept = solver.keepBasis();
    REQUIRE(kept);

    // setBasis drops the factors, so the return factorizes the kept basis.
    std::vector<BasisStatus> slack(basis.size(), BasisStatus::AtLower);
    std::fill(slack.begin() + lp.num_cols, slack.end(), BasisStatus::Basic);
    solver.setBasis(slack);
    REQUIRE(solver.returnToBasis(*kept, true));
    CHECK(solver.getBasis() == basis);
    const auto back = solver.solve();
    CHECK(back.status == Status::Optimal);
    CHECK(back.iterations == 0);
    CHECK(solver.basisStartStats().kept_factors);
    CHECK(solver.getRefactorStats().total() == 1);
    CHECK_THAT(back.objective, WithinAbs(root.objective, 1e-9));

    // A setBasis after the return starts as it always did, the same basis too.
    REQUIRE(solver.returnToBasis(*kept, true));
    solver.setBasis(basis);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(solver.basisStartStats().kept_factors);

    // Removing the added row gives back the dimensions, not the kept basis.
    const std::vector<Index> starts = {0};
    const std::vector<Index> indices = {0, 1};
    const std::vector<Real> values = {1.0, 1.0};
    const std::vector<Real> lower = {-kInf};
    const std::vector<Real> upper = {1.5};
    REQUIRE(solver.returnToBasis(*kept, true));
    solver.addRows(starts, indices, values, lower, upper);
    CHECK_FALSE(solver.returnToBasis(*kept, true));
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(solver.basisStartStats().kept_factors);
    const std::vector<Index> added = {lp.num_rows};
    solver.removeRows(added);
    CHECK_FALSE(solver.returnToBasis(*kept, true));
    const auto last = solver.solve();
    REQUIRE(last.status == Status::Optimal);
    CHECK_THAT(last.objective, WithinAbs(root.objective, 1e-6));
}

TEST_CASE("DualSimplex: keep_start_factors starts a solve from the factors in memory",
          "[dual_simplex][kept_basis]") {
    auto options = DualSimplexOptions::legacy();
    options.lu_forrest_tomlin = GENERATE(false, true);
    // A pivot that reaches the limit factorizes at once, so no solve ends on it.
    options.lu_update_limit = GENERATE(0, 2);
    options.pricing = GENERATE(PricingStrategy::Auto, PricingStrategy::Devex);
    CAPTURE(options.lu_forrest_tomlin, options.lu_update_limit, static_cast<int>(options.pricing));
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver plain;
    plain.setVerbose(false);
    plain.setOptions(options);
    plain.load(lp);
    DualSimplexSolver solver = plain;
    options.keep_start_factors = true;
    solver.setOptions(options);
    REQUIRE(plain.solve().status == Status::Optimal);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getRefactorStats().start == 1);  // the first has none to keep
    CHECK_FALSE(solver.basisStartStats().factors_in_memory);

    const auto columns = basicColumns(solver, lp.num_cols);
    REQUIRE(columns.size() > 10);
    Int plain_refactors = 0;
    Int refactors = 0;
    for (const Index j : columns) {
        for (const auto& [lower, upper] :
             {std::pair{0.0, 0.0}, std::pair{1.0, 1.0}, std::pair{0.0, 1.0}}) {
            CAPTURE(j, lower, upper);
            plain.setColBounds(j, lower, upper);
            const auto want = plain.solve();
            CHECK(plain.getRefactorStats().start >= 1);
            CHECK_FALSE(plain.basisStartStats().factors_in_memory);
            plain_refactors += plain.getRefactorStats().total();

            solver.setColBounds(j, lower, upper);
            const auto got = solver.solve();
            CHECK(solver.basisStartStats().factors_in_memory);
            CHECK_FALSE(solver.basisStartStats().kept_factors);  // returnToBasis()'s alone
            CHECK(solver.getRefactorStats().start == 0);
            refactors += solver.getRefactorStats().total();

            REQUIRE(got.status == want.status);
            CHECK_THAT(got.objective, WithinAbs(want.objective, 1e-6));
        }
    }
    CHECK(refactors < plain_refactors);
}

TEST_CASE("DualSimplex: keep_start_factors factorizes another basis or an edited matrix",
          "[dual_simplex][kept_basis]") {
    auto options = DualSimplexOptions::legacy();
    options.keep_start_factors = true;
    options.lu_forrest_tomlin = GENERATE(false, true);
    CAPTURE(options.lu_forrest_tomlin);
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(options);
    solver.load(lp);
    const auto root = solver.solve();
    REQUIRE(root.status == Status::Optimal);
    const auto solveAgain = [&](bool in_memory) {
        CAPTURE(in_memory);
        const auto res = solver.solve();
        REQUIRE(res.status == Status::Optimal);
        CHECK_THAT(res.objective, WithinAbs(root.objective, 1e-6));
        CHECK(solver.basisStartStats().factors_in_memory == in_memory);
        CHECK((solver.getRefactorStats().start == 0) == in_memory);
    };
    // Fresh factors, so that no trigger of the LU is near.
    const auto basis = solver.getBasis();
    std::vector<BasisStatus> slack(basis.size(), BasisStatus::AtLower);
    std::fill(slack.begin() + lp.num_cols, slack.end(), BasisStatus::Basic);
    const auto refresh = [&] {
        solver.setBasis(slack);
        solver.setBasis(basis);
        solveAgain(false);
    };
    refresh();
    solveAgain(true);
    solver.setBasis(basis);
    solveAgain(true);

    // The same basic variables, a nonbasic column at its other bound.
    auto flipped = basis;
    const auto at_upper = std::find(flipped.begin(), flipped.end(), BasisStatus::AtUpper);
    REQUIRE(at_upper != flipped.end());
    REQUIRE(at_upper - flipped.begin() < lp.num_cols);
    *at_upper = BasisStatus::AtLower;
    solver.setBasis(flipped);
    CHECK(solver.getBasis() == flipped);
    solveAgain(true);

    // A solve on the basis of other factors.
    refresh();
    solver.setBasis(slack);
    solveAgain(false);

    // The rows change and change back.
    refresh();
    const std::vector<Index> starts = {0};
    const std::vector<Index> indices = {0, 1};
    const std::vector<Real> values = {1.0, 1.0};
    const std::vector<Real> lower = {-kInf};
    const std::vector<Real> upper = {100.0};
    solver.addRows(starts, indices, values, lower, upper);
    solveAgain(false);
    const std::vector<Index> added = {lp.num_rows};
    solver.removeRows(added);
    solveAgain(false);
    refresh();
    solver.addRows(starts, indices, values, lower, upper);
    solver.removeRows(added);
    solveAgain(false);

    // So do the columns, by one that stays nonbasic: the dimension and the
    // basic variables are then those of the factors throughout.
    const auto addColumn = [&] {
        solver.addCols(starts, indices, values, std::vector<Real>{1.0}, std::vector<Real>{0.0},
                       std::vector<Real>{1.0});
    };
    const std::vector<Index> added_col = {lp.num_cols};
    refresh();
    addColumn();
    solveAgain(false);
    solver.removeCols(added_col);
    solveAgain(false);
    refresh();
    addColumn();
    solver.removeCols(added_col);
    solveAgain(false);

    // The option off again.
    refresh();
    options.keep_start_factors = false;
    solver.setOptions(options);
    solveAgain(false);
}

TEST_CASE("DualSimplex: solves share the basis matrix until the model's matrix changes",
          "[dual_simplex][kept_basis]") {
    const LpProblem lp = keptBasisPacking();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(DualSimplexOptions::legacy());
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto entries = [&] { return solver.basisMatrixForBench().row(0).values.data(); };
    const Real* const first = entries();

    // New bounds, sides and costs leave the matrix as it is.
    solver.setColBounds(0, 1.0, 1.0);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(entries() == first);
    solver.setColBounds(0, lp.col_lower[0], lp.col_upper[0]);
    solver.setRowBounds(0, lp.row_lower[0], lp.row_upper[0] - 1.0);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(entries() == first);
    solver.setRowBounds(0, lp.row_lower[0], lp.row_upper[0]);
    std::vector<Real> obj = lp.obj;
    obj[0] -= 1.0;
    solver.setObjective(obj);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(entries() == first);
    solver.setObjective(lp.obj);

    // Each edit of the matrix reaches the next solve, whose optimum is a fresh
    // solver's.
    const auto check = [&](const LpProblem& model) {
        const auto got = solver.solve();
        DualSimplexSolver fresh;
        fresh.setVerbose(false);
        fresh.setOptions(DualSimplexOptions::legacy());
        fresh.load(model);
        const auto want = fresh.solve();
        REQUIRE(want.status == Status::Optimal);
        REQUIRE(got.status == Status::Optimal);
        CHECK_THAT(got.objective, WithinAbs(want.objective, 1e-6));
        requireBasisMatrixOf(solver, model);
    };
    const std::vector<Index> starts = {0};
    const std::vector<Index> indices = {0, 1};
    const std::vector<Real> values = {1.0, 1.0};
    const std::vector<Real> lower = {-kInf};
    const std::vector<Real> upper = {0.5};
    LpProblem cut = lp;
    cut.matrix.addRow(indices, values);
    cut.row_lower.push_back(lower[0]);
    cut.row_upper.push_back(upper[0]);
    if (!cut.row_names.empty()) {
        cut.row_names.emplace_back("cut");
    }
    ++cut.num_rows;
    solver.addRows(starts, indices, values, lower, upper);
    check(cut);
    const std::vector<Index> added = {lp.num_rows};
    solver.removeRows(added);
    check(lp);

    LpProblem wide = lp;
    wide.obj.push_back(-20.0);
    wide.col_lower.push_back(0.0);
    wide.col_upper.push_back(1.0);
    wide.col_type.push_back(VarType::Continuous);
    std::vector<Triplet> entries_wide{{0, lp.num_cols, 2.0}, {1, lp.num_cols, 3.0}};
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            entries_wide.push_back({i, row.indices[k], row.values[k]});
        }
    }
    ++wide.num_cols;
    wide.matrix = SparseMatrix(wide.num_rows, wide.num_cols, entries_wide);
    solver.addCols(starts, indices, std::vector<Real>{2.0, 3.0}, std::vector<Real>{-20.0},
                   std::vector<Real>{0.0}, std::vector<Real>{1.0});
    check(wide);
    solver.removeCols(std::vector<Index>{lp.num_cols});
    check(lp);

    // Another model of the same shape.
    LpProblem other = lp;
    std::vector<Real> scaled(lp.matrix.csr_values().begin(), lp.matrix.csr_values().end());
    for (std::size_t k = 0; k < scaled.size(); k += 2) {
        scaled[k] *= 2.0;
    }
    other.matrix = SparseMatrix(
        lp.num_rows, lp.num_cols, std::move(scaled),
        std::vector<Index>(lp.matrix.csr_col_indices().begin(), lp.matrix.csr_col_indices().end()),
        std::vector<Index>(lp.matrix.csr_row_starts().begin(), lp.matrix.csr_row_starts().end()));
    solver.load(other);
    check(other);
}
