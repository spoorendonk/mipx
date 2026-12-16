// Sifting (#615, #628): the verdict, objective, duals and basis of the full
// LP, whatever columns start the rounds and whether the give-up guard ends
// them.

#include "mipx/sifting.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

/// An LP from columns: each a cost, bounds and (row, value) entries.
struct Col {
    Real cost = 0.0;
    Real lower = 0.0;
    Real upper = kInf;
    std::vector<std::pair<Index, Real>> terms;
};

LpProblem makeLp(const std::vector<Col>& cols, const std::vector<Real>& row_lower,
                 const std::vector<Real>& row_upper) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(cols.size());
    lp.num_rows = static_cast<Index>(row_lower.size());
    std::vector<Triplet> triplets;
    for (Index j = 0; j < lp.num_cols; ++j) {
        lp.obj.push_back(cols[j].cost);
        lp.col_lower.push_back(cols[j].lower);
        lp.col_upper.push_back(cols[j].upper);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.push_back("c" + std::to_string(j));
        for (const auto& [i, v] : cols[j].terms) {
            triplets.push_back({i, j, v});
        }
    }
    lp.row_lower = row_lower;
    lp.row_upper = row_upper;
    for (Index i = 0; i < lp.num_rows; ++i) {
        lp.row_names.push_back("r" + std::to_string(i));
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(triplets));
    return lp;
}

/// A covering LP, 20 columns a row: each column covers 1 to 3 rows, which
/// ask for a cover of 1 to 3. Boxed columns ([0, 1]) or not.
LpProblem covering(std::uint64_t seed, int num_rows, bool boxed) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    const auto pick = [&](int lo, int hi) { return mipx::test::validityInt(rng, lo, hi); };
    std::vector<Col> cols;
    for (int j = 0; j < 20 * num_rows; ++j) {
        Col col;
        col.cost = pick(1, 30);
        col.upper = boxed ? 1.0 : kInf;
        const int covers = pick(1, 3);
        for (int t = 0; t < covers; ++t) {
            const Index i = pick(0, num_rows - 1);
            if (std::ranges::none_of(col.terms, [&](const auto& e) { return e.first == i; })) {
                col.terms.emplace_back(i, static_cast<Real>(pick(1, 3)));
            }
        }
        cols.push_back(std::move(col));
    }
    std::vector<Real> lower;
    for (int i = 0; i < num_rows; ++i) {
        lower.push_back(pick(1, 3));
    }
    return makeLp(cols, lower, std::vector<Real>(num_rows, kInf));
}

/// A wide LP of either sense with every kind of column (boxed, lower or
/// upper bound only, free, fixed, nonzero bounds) and row (equality, range,
/// each side) around a known point, so feasible.
LpProblem mixed(std::uint64_t seed) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    const auto pick = [&](int lo, int hi) { return mipx::test::validityInt(rng, lo, hi); };
    constexpr int kRows = 12;
    constexpr int kCols = 240;
    std::vector<Col> cols;
    std::vector<Real> point;
    for (int j = 0; j < kCols; ++j) {
        Col col;
        const Real p = pick(-3, 3);
        point.push_back(p);
        switch (j % 6) {
            case 0:
                col.lower = p - pick(0, 4);
                col.upper = p + pick(1, 4);
                break;
            case 1:
                col.lower = p - pick(0, 4);
                col.upper = kInf;
                break;
            case 2:
                col.lower = -kInf;
                col.upper = p + pick(0, 4);
                break;
            case 3:
                col.lower = j % 4 == 3 ? -kInf : p;
                col.upper = j % 4 == 3 ? kInf : p;  // free or fixed
                break;
            default:
                col.lower = p - pick(0, 4);
                col.upper = p + pick(0, 4);
                break;
        }
        for (int i = 0; i < kRows; ++i) {
            if (pick(0, 4) == 0) {
                col.terms.emplace_back(i, static_cast<Real>(pick(-5, 5)));
            }
        }
        cols.push_back(std::move(col));
    }
    // Costs that keep the LP bounded: c = A^T w + r, r of the sign its
    // column's bounds allow, w of the sign its row's sides allow.
    std::vector<Real> row_lower(kRows, -kInf);
    std::vector<Real> row_upper(kRows, kInf);
    std::vector<Real> activity(kRows, 0.0);
    for (int j = 0; j < kCols; ++j) {
        for (const auto& [i, v] : cols[j].terms) {
            activity[i] += v * point[j];
        }
    }
    std::vector<Real> w(kRows, 0.0);
    for (int i = 0; i < kRows; ++i) {
        switch (i % 4) {
            case 0:
                row_lower[i] = row_upper[i] = activity[i];
                w[i] = pick(-3, 3);
                break;
            case 1:
                row_lower[i] = activity[i] - pick(0, 10);
                row_upper[i] = activity[i] + pick(0, 10);
                w[i] = pick(-3, 3);
                break;
            case 2:
                row_lower[i] = activity[i] - pick(0, 10);
                w[i] = pick(0, 3);
                break;
            default:
                row_upper[i] = activity[i] + pick(0, 10);
                w[i] = -pick(0, 3);
                break;
        }
    }
    for (int j = 0; j < kCols; ++j) {
        Real c = 0.0;
        for (const auto& [i, v] : cols[j].terms) {
            c += v * w[i];
        }
        const bool has_lower = cols[j].lower > -kInf;
        const bool has_upper = cols[j].upper < kInf;
        const Real r = pick(0, 6);
        c += has_lower && has_upper ? (pick(0, 1) == 0 ? r : -r)
             : has_lower            ? r
             : has_upper            ? -r
                                    : 0.0;
        cols[j].cost = c;
    }
    LpProblem lp = makeLp(cols, row_lower, row_upper);
    lp.obj_offset = pick(-3, 3);
    if (pick(0, 1) == 1) {
        lp.sense = Sense::Maximize;
        for (Real& c : lp.obj) {
            c = -c;
        }
    }
    return lp;
}

DualSimplexOptions simplexOptions() {
    DualSimplexOptions options;
    options.retain_dse_weights = true;
    options.dse_exact_pivot_weight = true;
    options.dse_fallback_rule = DseFallbackRule::HiGHS;
    return options;
}

LpResult solveFull(const LpProblem& lp) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(simplexOptions());
    solver.load(lp);
    return solver.solve();
}

SiftingResult sift(const LpProblem& lp, const SiftingOptions& options = {}) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(simplexOptions());
    return solveSifting(lp, solver, options);
}

/// The guard off, so the rounds run to the end.
SiftingOptions unguarded() {
    SiftingOptions options;
    options.give_up_column_share = 0.0;
    options.give_up_iterations_per_row = 0.0;
    return options;
}

Real tolerance(Real objective) {
    return 1e-6 * std::max(1.0, std::abs(objective));
}

/// Optimality of the primals, duals, reduced costs and basis of the full LP.
void checkAnswer(const LpProblem& lp, const SiftingResult& run, Real objective) {
    REQUIRE(run.result.status == Status::Optimal);
    CHECK_THAT(run.result.objective, WithinAbs(objective, tolerance(objective)));
    REQUIRE(run.primals.size() == lp.obj.size());
    REQUIRE(run.duals.size() == static_cast<std::size_t>(lp.num_rows));
    REQUIRE(run.reduced_costs.size() == lp.obj.size());
    REQUIRE(run.basis.size() == static_cast<std::size_t>(lp.num_cols + lp.num_rows));
    Real at = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(run.primals[j] >= lp.col_lower[j] - 1e-6);
        CHECK(run.primals[j] <= lp.col_upper[j] + 1e-6);
        at += lp.obj[j] * run.primals[j];
    }
    CHECK_THAT(at, WithinAbs(objective, tolerance(objective)));
    // The reduced costs are c - A^T y, and with the duals they bound the
    // objective (weak duality, signs turned for a maximization).
    const Real sign = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    std::vector<Real> reduced = lp.obj;
    Real bound = lp.obj_offset;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Real y = run.duals[i];
        if (std::abs(y) > 1e-9) {
            const Real side = sign * y > 0.0 ? lp.row_lower[i] : lp.row_upper[i];
            REQUIRE(std::isfinite(side));
            bound += side * y;
        }
        const auto row = lp.matrix.row(i);
        for (Index t = 0; t < row.size(); ++t) {
            reduced[row.indices[t]] -= y * row.values[t];
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK_THAT(run.reduced_costs[j], WithinAbs(reduced[j], 1e-6));
        if (std::abs(reduced[j]) > 1e-6) {
            const Real side = sign * reduced[j] > 0.0 ? lp.col_lower[j] : lp.col_upper[j];
            REQUIRE(std::isfinite(side));
            bound += side * reduced[j];
        }
    }
    CHECK_THAT(bound, WithinAbs(objective, 1e3 * tolerance(objective)));
    // The basis is one of the full LP and optimal.
    CHECK(std::count(run.basis.begin(), run.basis.end(), BasisStatus::Basic) == lp.num_rows);
    DualSimplexSolver warm;
    warm.setVerbose(false);
    warm.load(lp);
    warm.setBasis(run.basis);
    const LpResult again = warm.solve();
    CHECK(again.status == Status::Optimal);
    CHECK(again.iterations <= 5);
    CHECK_THAT(again.objective, WithinAbs(objective, tolerance(objective)));
}

}  // namespace

TEST_CASE("Sifting: the objective, duals and basis are the full LP's", "[sifting]") {
    Index left_out = 0;
    for (std::uint64_t seed = 1; seed <= 12; ++seed) {
        for (const bool boxed : {false, true}) {
            const LpProblem lp = covering(seed, 30, boxed);
            const LpResult full = solveFull(lp);
            REQUIRE(full.status == Status::Optimal);
            for (int arm = 0; arm < 4; ++arm) {
                INFO("seed " << seed << (boxed ? ", boxed" : "") << ", arm " << arm);
                SiftingOptions options = unguarded();
                options.lazy_upper_bounds = arm != 1;
                options.fill = arm != 2;
                if (arm == 3) {
                    options = SiftingOptions{};  // the guard on
                }
                const SiftingResult run = sift(lp, options);
                checkAnswer(lp, run, full.objective);
                if (arm < 3) {
                    CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
                }
                left_out += lp.num_cols - run.stats.final_columns;
            }
        }
    }
    CHECK(left_out > 0);
}

TEST_CASE("Sifting: every kind of column and row, both senses", "[sifting]") {
    Int phase1 = 0;
    for (std::uint64_t seed = 1; seed <= 30; ++seed) {
        const LpProblem lp = mixed(seed);
        const LpResult full = solveFull(lp);
        INFO("seed " << seed);
        REQUIRE(full.status == Status::Optimal);
        for (const bool lazy : {false, true}) {
            SiftingOptions options = unguarded();
            options.start_per_row = 1;
            options.lazy_upper_bounds = lazy;
            const SiftingResult run = sift(lp, options);
            checkAnswer(lp, run, full.objective);
            phase1 += run.stats.phase1_rounds;
        }
    }
    CHECK(phase1 > 0);
}

TEST_CASE("Sifting: an infeasible start set goes through phase 1", "[sifting]") {
    // Each row needs 5 of its columns at 1; the start set holds 3 a row.
    std::vector<Col> cols;
    constexpr int kRows = 8;
    for (int j = 0; j < 30 * kRows; ++j) {
        cols.push_back(Col{.cost = static_cast<Real>(1 + j % 7),
                           .lower = 0.0,
                           .upper = 1.0,
                           .terms = {{static_cast<Index>(j % kRows), 1.0}}});
    }
    const LpProblem lp = makeLp(cols, std::vector<Real>(kRows, 5.0), std::vector<Real>(kRows, 5.0));
    const LpResult full = solveFull(lp);
    REQUIRE(full.status == Status::Optimal);
    for (const bool lazy : {false, true}) {
        INFO((lazy ? "lazy upper bounds" : "every bound"));
        SiftingOptions options = unguarded();
        options.lazy_upper_bounds = lazy;
        options.k_per_row = 0.25;
        const SiftingResult run = sift(lp, options);
        checkAnswer(lp, run, full.objective);
        CHECK(run.stats.phase1_rounds > 0);
        CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
        if (lazy) {
            CHECK(run.stats.upper_bounds_restored > 0);
        }
    }
}

TEST_CASE("Sifting: phase 1 proves infeasibility or leaves it to the full LP", "[sifting]") {
    // x0..x9 in [0, 1] cannot reach 20 alone; z, of tiny entries and no
    // upper bound, makes the LP feasible though its phase 1 gain is -1e-8
    // (#628 review).
    std::vector<Col> cols;
    for (int j = 0; j < 10; ++j) {
        cols.push_back(Col{.cost = 1.0, .lower = 0.0, .upper = 1.0, .terms = {{0, 1.0}}});
    }
    cols.push_back(Col{.cost = 100.0, .lower = 0.0, .upper = kInf, .terms = {{0, 1e-8}}});
    const LpProblem lp = makeLp(cols, {20.0}, {kInf});
    const LpResult full = solveFull(lp);
    REQUIRE(full.status == Status::Optimal);
    // z prices out on its scaled reduced cost.
    checkAnswer(lp, sift(lp, unguarded()), full.objective);
    // With a tolerance that would keep z out, phase 1 still takes it in, as
    // a column of infinite range whose gain is negative beyond noise.
    SiftingOptions loose = unguarded();
    loose.dual_tolerance = 2.0;
    const SiftingResult run = sift(lp, loose);
    checkAnswer(lp, run, full.objective);
    CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
}

TEST_CASE("Sifting: an infeasible LP of unbounded columns is proven so", "[sifting]") {
    // Row 0 needs sum x >= 10, row 1 allows sum x + sum w <= 5; every column
    // is x >= 0 with no upper bound (#628 review).
    std::vector<Col> cols;
    for (int j = 0; j < 40; ++j) {
        cols.push_back(Col{.cost = static_cast<Real>(1 + j % 5),
                           .lower = 0.0,
                           .upper = kInf,
                           .terms = {{0, 1.0}, {1, 1.0}}});
    }
    for (int j = 0; j < 200; ++j) {
        cols.push_back(Col{
            .cost = static_cast<Real>(j % 3), .lower = 0.0, .upper = kInf, .terms = {{1, 1.0}}});
    }
    const LpProblem lp = makeLp(cols, {10.0, -kInf}, {kInf, 5.0});
    REQUIRE(solveFull(lp).status == Status::Infeasible);
    const SiftingResult run = sift(lp, unguarded());
    CHECK(run.result.status == Status::Infeasible);
    CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
    CHECK(run.stats.final_columns < lp.num_cols);
}

TEST_CASE("Sifting: phase 1 charges its own columns' reduced costs", "[sifting]") {
    // Feasible with z = 2e7: z's phase 1 gain, -5e-8, is inside the
    // solver's dual tolerance, so z joins (an infinite range) but, unscaled
    // and with no final dual tolerance, stays at 0 with that reduced cost;
    // the proof must not then call the LP infeasible (#628 review).
    std::vector<Col> cols;
    for (int j = 0; j < 10; ++j) {
        cols.push_back(Col{.cost = 1.0, .lower = 0.0, .upper = 1.0, .terms = {{0, 1.0}}});
    }
    cols.push_back(Col{.cost = 2.0, .lower = 0.0, .upper = kInf, .terms = {{0, 5e-8}, {1, 1.0}}});
    for (int j = 0; j < 3; ++j) {
        cols.push_back(Col{.cost = 0.0, .lower = 0.0, .upper = kInf, .terms = {{1, 1.0}}});
    }
    const LpProblem lp = makeLp(cols, {11.0, -kInf}, {kInf, 1e10});
    DualSimplexOptions loose = simplexOptions();
    loose.enable_scaling = false;
    loose.final_dual_tolerance = 0.0;
    DualSimplexSolver whole;
    whole.setVerbose(false);
    whole.setOptions(loose);
    whole.load(lp);
    const LpResult full = whole.solve();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(loose);
    const SiftingResult run = solveSifting(lp, solver, unguarded());
    CHECK(run.result.status == full.status);
    // No proof of infeasibility exists for a feasible LP.
    CHECK_FALSE((run.result.status == Status::Infeasible &&
                 run.stats.outcome == SiftingStats::Outcome::Rounds));
    if (full.status == Status::Optimal) {
        checkAnswer(lp, run, full.objective);
    }
}

TEST_CASE("Sifting: infeasible and unbounded LPs keep the dual simplex's verdict", "[sifting]") {
    std::vector<Col> cols;
    for (int j = 0; j < 60; ++j) {
        cols.push_back(Col{.cost = static_cast<Real>(1 + j % 5),
                           .lower = 0.0,
                           .upper = 1.0,
                           .terms = {{static_cast<Index>(j % 3), 1.0}}});
    }
    SECTION("a covering row beyond its columns' bounds") {
        // Row 0 has 20 columns of at most 1 each and asks for 25.
        const LpProblem lp = makeLp(cols, {25.0, 1.0, 1.0}, {kInf, kInf, kInf});
        REQUIRE(solveFull(lp).status == Status::Infeasible);
        for (const bool lazy : {false, true}) {
            SiftingOptions options = unguarded();
            options.lazy_upper_bounds = lazy;
            const SiftingResult run = sift(lp, options);
            CHECK(run.result.status == Status::Infeasible);
            CHECK(run.primals.empty());
        }
    }
    SECTION("contradictory rows") {
        cols[0].terms.emplace_back(1, 1.0);
        const LpProblem lp = makeLp(cols, {3.0, -kInf, 1.0}, {kInf, -1.0, kInf});
        REQUIRE(solveFull(lp).status == Status::Infeasible);
        const SiftingResult run = sift(lp, unguarded());
        CHECK(run.result.status == Status::Infeasible);
    }
    SECTION("unbounded, and unbounded but for the boxes") {
        for (const bool boxed : {false, true}) {
            INFO((boxed ? "boxed" : "not boxed"));
            std::vector<Col> loose = cols;
            for (Col& col : loose) {
                col.cost = -col.cost;
                col.upper = boxed ? 1.0 : kInf;
            }
            const LpProblem lp = makeLp(loose, {1.0, 1.0, 1.0}, {kInf, kInf, kInf});
            const LpResult full = solveFull(lp);
            REQUIRE(full.status == (boxed ? Status::Optimal : Status::Unbounded));
            const SiftingResult run = sift(lp, unguarded());
            CHECK(run.result.status == full.status);
            if (boxed) {
                checkAnswer(lp, run, full.objective);
            }
        }
    }
}

TEST_CASE("Sifting: the guard gives up to the full LP", "[sifting]") {
    const LpProblem lp = covering(3, 30, true);
    const LpResult full = solveFull(lp);
    REQUIRE(full.status == Status::Optimal);
    SECTION("too many columns") {
        SiftingOptions options;
        options.give_up_iterations_per_row = 0.0;
        options.give_up_column_share = 0.01;  // below the start set
        const SiftingResult run = sift(lp, options);
        CHECK(run.stats.outcome == SiftingStats::Outcome::GaveUp);
        CHECK(run.stats.rounds == 0);
        checkAnswer(lp, run, full.objective);

        // Above the start set, below where the rounds go.
        options.give_up_column_share = 1.0;
        const SiftingResult whole = sift(lp, unguarded());
        REQUIRE(whole.stats.rounds > 1);
        options.give_up_column_share =
            (static_cast<Real>(whole.stats.initial_columns) + 1.0) / lp.num_cols;
        const SiftingResult later = sift(lp, options);
        CHECK(later.stats.outcome == SiftingStats::Outcome::GaveUp);
        CHECK(later.stats.rounds >= 1);
        checkAnswer(lp, later, full.objective);
    }
    SECTION("too many iterations") {
        const SiftingResult whole = sift(lp, unguarded());
        REQUIRE(whole.result.iterations > 2);
        SiftingOptions options;
        options.give_up_column_share = 0.0;
        options.give_up_iterations_per_row = 1.0 / lp.num_rows;  // one iteration
        const SiftingResult run = sift(lp, options);
        CHECK(run.stats.outcome == SiftingStats::Outcome::GaveUp);
        checkAnswer(lp, run, full.objective);
        // The sifting iterations are counted with the full solve's.
        CHECK(run.result.iterations >= 1 + full.iterations);
    }
}

TEST_CASE("Sifting: columns are dropped and come back when they price out", "[sifting]") {
    Index dropped = 0;
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
        INFO("seed " << seed);
        const LpProblem lp = covering(seed, 30, true);
        const LpResult full = solveFull(lp);
        REQUIRE(full.status == Status::Optimal);
        SiftingOptions options = unguarded();
        options.drop_above_per_row = 0.5;
        options.drop_after_rounds = 1;
        options.k_per_row = 0.5;
        const SiftingResult run = sift(lp, options);
        checkAnswer(lp, run, full.objective);
        CHECK(run.stats.final_columns <= run.stats.max_columns);
        dropped += run.stats.columns_dropped;
    }
    CHECK(dropped > 0);
}

TEST_CASE("Sifting: rounds are reported", "[sifting]") {
    const LpProblem lp = covering(5, 30, false);
    std::vector<SiftingRound> rounds;
    Int solves = 0;
    SiftingOptions options = unguarded();
    options.after_round = [&](const SiftingRound& round) { rounds.push_back(round); };
    options.after_solve = [&](const DualSimplexSolver&) { ++solves; };
    const SiftingResult run = sift(lp, options);
    REQUIRE(run.result.status == Status::Optimal);
    REQUIRE(run.stats.rounds > 1);
    CHECK(solves == run.stats.rounds);
    REQUIRE(static_cast<Int>(rounds.size()) == run.stats.rounds);
    for (std::size_t r = 0; r < rounds.size(); ++r) {
        CHECK(rounds[r].round == static_cast<Int>(r) + 1);
        CHECK(rounds[r].iterations <= run.result.iterations);
    }
    CHECK(rounds.back().priced_out == 0);
    CHECK(rounds.back().set_columns == run.stats.final_columns);
}

TEST_CASE("Sifting: re-solves after columns join stay warm and primal", "[sifting]") {
    // #802: columns join lower-only (unboxed here, lazy upper bounds on
    // tbfp-network) with d_j < 0 on a primal feasible basis. The warm box
    // pass took such re-solves into dual pivots, and reach pricing on their
    // infinite side sent them cold; #615 measured the primal ones.
    Int warm_solves = 0;
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
        INFO("seed " << seed);
        const LpProblem lp = covering(seed, 30, false);
        const LpResult full = solveFull(lp);
        REQUIRE(full.status == Status::Optimal);
        Int solves = 0;
        Int warm_dual_pivots = 0;
        Int warm_primal_pivots = 0;
        bool warm_went_cold = false;
        SiftingOptions options = unguarded();
        options.after_solve = [&](const DualSimplexSolver& solver) {
            if (solves++ == 0) {
                return;  // the first is cold
            }
            warm_dual_pivots += solver.getDegeneracyStats().dual_pivots;
            warm_primal_pivots += solver.getDegeneracyStats().primal_pivots;
            warm_went_cold |= solver.basisStartStats().cold_start;
        };
        const SiftingResult run = sift(lp, options);
        checkAnswer(lp, run, full.objective);
        CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
        CHECK(run.stats.phase1_rounds == 0);
        CHECK_FALSE(warm_went_cold);
        CHECK(warm_dual_pivots == 0);
        if (solves > 1) {
            CHECK(warm_primal_pivots > 0);
        }
        warm_solves += solves - 1;
    }
    CHECK(warm_solves > 0);
}

TEST_CASE("Sifting: re-solves with lazy upper bounds put back never go cold", "[sifting]") {
    // #802 on boxed columns: they join lazy, without their upper bound, as on
    // tbfp-network, and get it back when the point goes over it. A re-solve
    // after that starts primal infeasible, so it may pivot dual, but none is
    // solved again from the slack basis.
    Int restored = 0;
    Int warm_primal_pivots = 0;
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
        INFO("seed " << seed);
        const LpProblem lp = covering(seed, 30, true);
        const LpResult full = solveFull(lp);
        REQUIRE(full.status == Status::Optimal);
        Int solves = 0;
        bool warm_went_cold = false;
        SiftingOptions options = unguarded();
        options.lazy_upper_bounds = true;
        options.after_solve = [&](const DualSimplexSolver& solver) {
            if (solves++ == 0) {
                return;  // the first is cold
            }
            warm_primal_pivots += solver.getDegeneracyStats().primal_pivots;
            warm_went_cold |= solver.basisStartStats().cold_start;
        };
        const SiftingResult run = sift(lp, options);
        checkAnswer(lp, run, full.objective);
        CHECK(run.stats.outcome == SiftingStats::Outcome::Rounds);
        CHECK_FALSE(warm_went_cold);
        restored += run.stats.upper_bounds_restored;
    }
    CHECK(restored > 0);
    CHECK(warm_primal_pivots > 0);
}

TEST_CASE("Sifting: the solver's limits are the caller's again", "[sifting]") {
    const LpProblem lp = covering(6, 30, true);
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions options = simplexOptions();
    options.max_solve_seconds = 100.0;
    solver.setOptions(options);
    solver.setIterationLimit(12345);
    const SiftingResult run = solveSifting(lp, solver, unguarded());
    CHECK(run.result.status == Status::Optimal);
    CHECK(solver.getIterationLimit() == 12345);
    CHECK(solver.getOptions().max_solve_seconds == 100.0);
    CHECK_FALSE(solver.getOptions().deadline.isSet());
}

TEST_CASE("Sifting: the iteration limit and the count cover every solve", "[sifting]") {
    const LpProblem lp = covering(8, 20, true);
    const SiftingResult whole = sift(lp, unguarded());
    REQUIRE(whole.result.status == Status::Optimal);
    REQUIRE(whole.stats.rounds > 1);
    for (Int limit = 0; limit < whole.result.iterations; ++limit) {
        INFO("limit " << limit);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(simplexOptions());
        solver.setIterationLimit(limit);
        const SiftingResult cut = solveSifting(lp, solver, unguarded());
        CHECK(cut.result.status == Status::IterLimit);
        CHECK(cut.result.iterations <= limit);
        CHECK(cut.primals.empty());
        CHECK(solver.getIterationLimit() == limit);
    }
}

TEST_CASE("Sifting: a stop, no time, or a throw end without an answer", "[sifting]") {
    const LpProblem lp = covering(4, 30, true);
    std::atomic<bool> raised{false};
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions base = simplexOptions();
    base.stop_flag = &raised;
    solver.setOptions(base);
    solver.setIterationLimit(12345);
    SiftingOptions options = unguarded();
    options.after_solve = [&](const DualSimplexSolver&) { raised = true; };
    const SiftingResult run = solveSifting(lp, solver, options);
    CHECK(run.result.status == Status::IterLimit);
    CHECK(run.primals.empty());
    CHECK(solver.getIterationLimit() == 12345);
    CHECK(solver.getOptions().stop_flag == &raised);

    raised = false;
    options.after_solve = [](const DualSimplexSolver&) { throw std::runtime_error("stop"); };
    CHECK_THROWS_AS(solveSifting(lp, solver, options), std::runtime_error);
    CHECK(solver.getIterationLimit() == 12345);

    DualSimplexSolver timed;
    timed.setVerbose(false);
    DualSimplexOptions none = simplexOptions();
    none.max_solve_seconds = 0.0;
    timed.setOptions(none);
    const SiftingResult late = solveSifting(lp, timed, unguarded());
    CHECK(late.result.status == Status::TimeLimit);
    CHECK(late.primals.empty());
    CHECK(timed.getOptions().max_solve_seconds == 0.0);
}
