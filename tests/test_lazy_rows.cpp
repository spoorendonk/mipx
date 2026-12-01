// Lazy rows (#617, #631): the verdict, objective, duals and basis of the full
// LP, whatever rows start the rounds.

#include "mipx/lazy_rows.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

struct Row {
    Real lower = -kInf;
    std::vector<std::pair<Index, Real>> terms;
    Real upper = kInf;
};

LpProblem makeLp(const std::vector<Real>& cost, Real col_lower, Real col_upper,
                 const std::vector<Row>& rows) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(cost.size());
    lp.num_rows = static_cast<Index>(rows.size());
    lp.obj = cost;
    lp.col_lower.assign(cost.size(), col_lower);
    lp.col_upper.assign(cost.size(), col_upper);
    lp.col_type.assign(cost.size(), VarType::Continuous);
    for (std::size_t j = 0; j < cost.size(); ++j) {
        lp.col_names.push_back("c" + std::to_string(j));
    }
    std::vector<Triplet> triplets;
    for (Index i = 0; i < lp.num_rows; ++i) {
        lp.row_lower.push_back(rows[i].lower);
        lp.row_upper.push_back(rows[i].upper);
        lp.row_names.push_back("r" + std::to_string(i));
        for (const auto& [j, v] : rows[i].terms) {
            triplets.push_back({i, j, v});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(triplets));
    return lp;
}

/// A packing LP, most of whose rows are slack at the optimum: random rows
/// with nonnegative coefficients over boxed columns, and a few columns'
/// worth of tight ones. Row i is scaled by 10^scales[i % size].
LpProblem packing(std::uint64_t seed, int num_cols, int num_rows,
                  const std::vector<Real>& scales = {1.0}) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::vector<Real> cost;
    for (int j = 0; j < num_cols; ++j) {
        cost.push_back(-static_cast<Real>(mipx::test::validityInt(rng, 1, 20)));
    }
    std::vector<Row> rows;
    for (int i = 0; i < num_rows; ++i) {
        Row row;
        Real total = 0.0;
        for (int j = 0; j < num_cols; ++j) {
            if (mipx::test::validityInt(rng, 0, 2) == 0) {
                const Real v = mipx::test::validityInt(rng, 1, 9);
                row.terms.emplace_back(j, v);
                total += 10.0 * v;
            }
        }
        const Real share = mipx::test::validityInt(rng, 0, 3) == 0 ? 0.25 : 0.9;
        row.upper = std::floor(total * share);
        const Real scale = scales[static_cast<std::size_t>(i) % scales.size()];
        for (auto& term : row.terms) {
            term.second *= scale;
        }
        row.upper *= scale;
        rows.push_back(std::move(row));
    }
    return makeLp(cost, 0.0, 10.0, rows);
}

/// A feasible LP of either sense with every kind of row (equality, range,
/// each side, free) around a known point, over boxed columns.
LpProblem mixedRows(std::uint64_t seed, Real row_scale) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    const auto pick = [&](int lo, int hi) { return mipx::test::validityInt(rng, lo, hi); };
    constexpr int kCols = 15;
    constexpr int kRows = 40;
    LpProblem lp = makeLp(std::vector<Real>(kCols, 0.0), 0.0, 10.0, {});
    lp.sense = pick(0, 1) == 1 ? Sense::Maximize : Sense::Minimize;
    lp.obj_offset = pick(-3, 3);
    std::vector<Real> point(kCols);
    for (int j = 0; j < kCols; ++j) {
        lp.obj[j] = pick(-9, 9);
        point[j] = pick(-4, 4);
        lp.col_lower[j] = point[j] - pick(0, 6);
        lp.col_upper[j] = point[j] + pick(0, 6);
        if (j % 5 == 4) {
            lp.col_lower[j] = point[j] - 8.0;
            lp.col_upper[j] = point[j];
        }
    }
    std::vector<Row> rows;
    for (int i = 0; i < kRows; ++i) {
        Row row;
        Real at = 0.0;
        for (int j = 0; j < kCols; ++j) {
            if (pick(0, 2) == 0) {
                const Real v = pick(-9, 9);
                row.terms.emplace_back(j, v);
                at += v * point[j];
            }
        }
        switch (i % 5) {
            case 0:
                row.lower = row.upper = (i == 0 ? at : at - pick(0, 20));
                break;
            case 1:
                row.lower = at - pick(0, 20);
                row.upper = at + pick(0, 20);
                break;
            case 2:
                row.lower = at - pick(0, 20);
                break;
            case 3:
                row.upper = at + pick(0, 20);
                break;
            default:
                break;
        }
        if (i % 5 == 0 && i > 0) {
            row.upper = row.lower + 40.0;  // a range
        }
        const Real scale = i % 2 == 0 ? row_scale : 1.0;
        for (auto& term : row.terms) {
            term.second *= scale;
        }
        row.lower *= scale;
        row.upper *= scale;
        rows.push_back(std::move(row));
    }
    LpProblem out = makeLp(lp.obj, 0.0, 10.0, rows);
    out.sense = lp.sense;
    out.obj_offset = lp.obj_offset;
    out.col_lower = lp.col_lower;
    out.col_upper = lp.col_upper;
    return out;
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

LazyRowsResult solveLazy(const LpProblem& lp, const LazyRowsOptions& options = {}) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.setOptions(simplexOptions());
    return solveLazyRows(lp, solver, options);
}

/// Every inequality row left out at first.
LazyRowsOptions equalitiesOnly() {
    LazyRowsOptions options;
    options.slack_threshold = -kInf;
    options.min_omitted_share = 0.0;
    return options;
}

/// Optimality of the primals, duals and basis of the full LP.
void checkAnswer(const LpProblem& lp, const LazyRowsResult& run, Real objective) {
    REQUIRE(run.result.status == Status::Optimal);
    CHECK_THAT(run.result.objective,
               WithinAbs(objective, 1e-6 * std::max(1.0, std::abs(objective))));
    REQUIRE(run.primals.size() == lp.obj.size());
    REQUIRE(run.duals.size() == static_cast<std::size_t>(lp.num_rows));
    REQUIRE(run.basis.size() == static_cast<std::size_t>(lp.num_cols + lp.num_rows));
    Real at = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(run.primals[j] >= lp.col_lower[j] - 1e-6);
        CHECK(run.primals[j] <= lp.col_upper[j] + 1e-6);
        at += lp.obj[j] * run.primals[j];
    }
    CHECK_THAT(at, WithinAbs(objective, 1e-6 * std::max(1.0, std::abs(objective))));
    // Weak duality from the returned duals: min over the box of the reduced
    // cost, plus b'y, is the objective (max: with the signs turned).
    const Real sign = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    std::vector<Real> reduced = lp.obj;
    Real bound = lp.obj_offset;
    const Real tol = 1e-6 * std::max(1.0, std::abs(objective));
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
        if (std::abs(reduced[j]) > 1e-6) {
            const Real side = sign * reduced[j] > 0.0 ? lp.col_lower[j] : lp.col_upper[j];
            REQUIRE(std::isfinite(side));
            bound += side * reduced[j];
        }
    }
    CHECK_THAT(bound, WithinAbs(objective, 1e3 * tol));
    // The basis is one of the full LP and optimal.
    CHECK(std::count(run.basis.begin(), run.basis.end(), BasisStatus::Basic) == lp.num_rows);
    DualSimplexSolver warm;
    warm.setVerbose(false);
    warm.load(lp);
    warm.setBasis(run.basis);
    const LpResult again = warm.solve();
    CHECK(again.status == Status::Optimal);
    CHECK(again.iterations <= 5);
    CHECK_THAT(again.objective, WithinAbs(objective, 1e-6 * std::max(1.0, std::abs(objective))));
}

}  // namespace

TEST_CASE("Lazy rows: the objective, duals and basis are the full LP's", "[lazy-rows]") {
    Index omitted = 0;
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        const LpProblem lp = packing(seed, 25, 80);
        const LpResult full = solveFull(lp);
        REQUIRE(full.status == Status::Optimal);
        for (const bool all : {false, true}) {
            INFO("seed " << seed << (all ? ", equalities only" : ""));
            LazyRowsOptions options;
            options.min_omitted_share = 0.0;
            const LazyRowsResult run = solveLazy(lp, all ? equalitiesOnly() : options);
            checkAnswer(lp, run, full.objective);
            CHECK(run.stats.initial_rows <= lp.num_rows);
            CHECK(run.stats.final_rows <= lp.num_rows);
            omitted += lp.num_rows - run.stats.initial_rows;
        }
    }
    CHECK(omitted > 0);
}

TEST_CASE("Lazy rows: every kind of row, both senses", "[lazy-rows]") {
    int optimal = 0;
    int maximize = 0;
    for (std::uint64_t seed = 1; seed <= 40; ++seed) {
        for (const Real scale : {1.0, 1e-4, 1e4}) {
            const LpProblem lp = mixedRows(seed, scale);
            const LpResult full = solveFull(lp);
            REQUIRE(full.status == Status::Optimal);
            for (const bool all : {false, true}) {
                INFO("seed " << seed << ", scale " << scale << (all ? ", equalities only" : ""));
                LazyRowsOptions options;
                options.min_omitted_share = 0.0;
                checkAnswer(lp, solveLazy(lp, all ? equalitiesOnly() : options), full.objective);
                ++optimal;
                maximize += lp.sense == Sense::Maximize ? 1 : 0;
            }
        }
    }
    CHECK(optimal > 100);
    CHECK(maximize > 20);
}

TEST_CASE("Lazy rows: a tiny row is not taken as held", "[lazy-rows]") {
    // x = 20 misses the row by 1e-7 in its own units, and by 10 in x's.
    const LpProblem lp = makeLp({-1.0}, 0.0, 20.0, {{-kInf, {{0, 1e-8}}, 1e-7}});
    const LazyRowsResult run = solveLazy(lp, equalitiesOnly());
    REQUIRE(run.result.status == Status::Optimal);
    CHECK_THAT(run.result.objective, WithinAbs(-10.0, 1e-5));
}

TEST_CASE("Lazy rows: more violated rows than the round's cap", "[lazy-rows]") {
    // 600 rows, all violated at the first relaxation's corner; the cap is 200.
    constexpr int kCols = 30;
    std::mt19937 rng(7);
    std::vector<Row> rows;
    for (int i = 0; i < 600; ++i) {
        Row row;
        for (int j = 0; j < kCols; ++j) {
            if (mipx::test::validityInt(rng, 0, 2) == 0) {
                row.terms.emplace_back(j, mipx::test::validityInt(rng, 1, 9));
            }
        }
        row.upper = 30.0;
        rows.push_back(std::move(row));
    }
    const LpProblem lp = makeLp(std::vector<Real>(kCols, -1.0), 0.0, 10.0, rows);
    LazyRowsOptions options = equalitiesOnly();
    options.min_resolve_iterations = 1'000'000;
    const LazyRowsResult run = solveLazy(lp, options);
    CHECK(run.stats.outcome == LazyRowsStats::Outcome::Rounds);
    CHECK(run.stats.rows_added == 200);
    CHECK(run.stats.final_rows == 200);
    checkAnswer(lp, run, solveFull(lp).objective);
}

TEST_CASE("Lazy rows: an infeasible relaxation is the verdict", "[lazy-rows]") {
    // Equality rows that contradict each other, and a row that is never
    // looked at.
    const LpProblem lp = makeLp({1.0, 1.0}, 0.0, kInf,
                                {{4.0, {{0, 1.0}, {1, 1.0}}, 4.0},
                                 {5.0, {{0, 1.0}, {1, 1.0}}, 5.0},
                                 {-kInf, {{0, 1.0}}, 100.0}});
    const LazyRowsResult run = solveLazy(lp, equalitiesOnly());
    CHECK(run.result.status == Status::Infeasible);
    CHECK(run.stats.rounds == 1);

    // Crossed column bounds.
    LpProblem crossed = makeLp({1.0, 1.0}, 0.0, 10.0, {{-kInf, {{0, 1.0}, {1, 1.0}}, 5.0}});
    crossed.col_lower[0] = 20.0;
    CHECK(solveLazy(crossed, equalitiesOnly()).result.status == Status::Infeasible);
}

TEST_CASE("Lazy rows: an unbounded relaxation is not the verdict", "[lazy-rows]") {
    // Without its rows the LP has no optimum, in either variable.
    const LpProblem lp =
        makeLp({-1.0, -2.0}, 0.0, kInf,
               {{-kInf, {{0, 1.0}, {1, 1.0}}, 5.0}, {-kInf, {{0, 1.0}, {1, -1.0}}, 2.0}});
    const LazyRowsResult run = solveLazy(lp, equalitiesOnly());
    REQUIRE(run.result.status == Status::Optimal);
    CHECK_THAT(run.result.objective, WithinAbs(-10.0, 1e-6));
    CHECK(run.stats.unbounded_rounds >= 1);
    CHECK(run.stats.rows_added >= 1);

    // The same LP unbounded: rows that do not cut the ray.
    const LpProblem unbounded =
        makeLp({-1.0, -2.0}, 0.0, kInf, {{-kInf, {{0, -1.0}, {1, -1.0}}, 5.0}});
    CHECK(solveLazy(unbounded, equalitiesOnly()).result.status == Status::Unbounded);
}

TEST_CASE("Lazy rows: too few rows left out is a full solve", "[lazy-rows]") {
    const LpProblem lp = packing(3, 25, 80);
    LazyRowsOptions options;
    options.min_omitted_share = 2.0;
    const LazyRowsResult run = solveLazy(lp, options);
    CHECK(run.stats.outcome == LazyRowsStats::Outcome::TooFewOmitted);
    checkAnswer(lp, run, solveFull(lp).objective);
}

TEST_CASE("Lazy rows: a re-solve past the cap gives up to the full solve", "[lazy-rows]") {
    const LpProblem lp = packing(4, 25, 80);
    LazyRowsOptions options = equalitiesOnly();
    options.min_resolve_iterations = 0;
    const LazyRowsResult run = solveLazy(lp, options);
    CHECK(run.stats.outcome == LazyRowsStats::Outcome::FullSolve);
    checkAnswer(lp, run, solveFull(lp).objective);
}

TEST_CASE("Lazy rows: the rest of the rows go in after the last round", "[lazy-rows]") {
    const LpProblem lp = packing(5, 25, 80);
    LazyRowsOptions options = equalitiesOnly();
    options.max_rounds = 1;
    options.max_unbounded_rounds = 1;
    options.min_resolve_iterations = std::numeric_limits<Int>::max();
    const LazyRowsResult run = solveLazy(lp, options);
    CHECK(run.stats.outcome == LazyRowsStats::Outcome::Rounds);
    CHECK(run.stats.final_rows == lp.num_rows);
    checkAnswer(lp, run, solveFull(lp).objective);
}

TEST_CASE("Lazy rows: badly scaled rows", "[lazy-rows]") {
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        const LpProblem lp = packing(seed, 20, 60, {1e-4, 1.0, 1e4, 1e2, 1e-2});
        const LpResult full = solveFull(lp);
        REQUIRE(full.status == Status::Optimal);
        for (const bool all : {false, true}) {
            INFO("seed " << seed << (all ? ", equalities only" : ""));
            LazyRowsOptions options;
            options.min_omitted_share = 0.0;
            checkAnswer(lp, solveLazy(lp, all ? equalitiesOnly() : options), full.objective);
        }
    }
}

TEST_CASE("Lazy rows: the solver's limits are the caller's again", "[lazy-rows]") {
    const LpProblem lp = packing(6, 25, 80);
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions options = simplexOptions();
    options.max_solve_seconds = 100.0;
    solver.setOptions(options);
    solver.setIterationLimit(12345);
    const LazyRowsResult run = solveLazyRows(lp, solver, equalitiesOnly());
    CHECK(run.result.status == Status::Optimal);
    CHECK(solver.getIterationLimit() == 12345);
    CHECK(solver.getOptions().max_solve_seconds == 100.0);

    // An iteration limit the solves cannot meet is the verdict.
    DualSimplexSolver small;
    small.setVerbose(false);
    small.setOptions(simplexOptions());
    small.setIterationLimit(1);
    LazyRowsOptions full;
    full.min_omitted_share = 2.0;
    CHECK(solveLazyRows(lp, small, full).result.status == Status::IterLimit);
}

TEST_CASE("Lazy rows: the iteration limit and the count cover every solve", "[lazy-rows]") {
    const LpProblem lp = packing(8, 25, 80);
    Int solves = 0;
    Int summed = 0;
    LazyRowsOptions options = equalitiesOnly();
    options.after_solve = [&](const DualSimplexSolver& solver) {
        ++solves;
        summed += solver.getDegeneracyStats().dual_pivots;
    };
    const LazyRowsResult run = solveLazy(lp, options);
    REQUIRE(run.result.status == Status::Optimal);
    REQUIRE(run.stats.rounds > 1);
    CHECK(solves == run.stats.rounds);
    CHECK(summed > 0);
    CHECK(summed <= run.result.iterations);
    for (Int limit = 0; limit < run.result.iterations; ++limit) {
        INFO("limit " << limit);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.setOptions(simplexOptions());
        solver.setIterationLimit(limit);
        const LazyRowsResult cut = solveLazyRows(lp, solver, equalitiesOnly());
        CHECK(cut.result.status == Status::IterLimit);
        CHECK(cut.result.iterations <= limit);
        CHECK(cut.primals.empty());
        CHECK(solver.getIterationLimit() == limit);
    }
}

TEST_CASE("Lazy rows: a stop between rounds, and a throw, put the limits back", "[lazy-rows]") {
    const LpProblem lp = packing(4, 25, 80);
    std::atomic<bool> raised{false};
    DualSimplexSolver solver;
    solver.setVerbose(false);
    DualSimplexOptions base = simplexOptions();
    base.stop_flag = &raised;
    solver.setOptions(base);
    solver.setIterationLimit(12345);
    LazyRowsOptions options = equalitiesOnly();
    options.after_solve = [&](const DualSimplexSolver&) { raised = true; };
    const LazyRowsResult run = solveLazyRows(lp, solver, options);
    CHECK(run.result.status == Status::IterLimit);
    CHECK(run.primals.empty());
    CHECK(solver.getIterationLimit() == 12345);
    CHECK(solver.getOptions().stop_flag == &raised);

    raised = false;
    options.after_solve = [](const DualSimplexSolver&) { throw std::runtime_error("stop"); };
    CHECK_THROWS_AS(solveLazyRows(lp, solver, options), std::runtime_error);
    CHECK(solver.getIterationLimit() == 12345);
    CHECK(solver.getOptions().max_solve_seconds == base.max_solve_seconds);
}

TEST_CASE("Lazy rows: no time, or a raised stop flag, ends without an answer", "[lazy-rows]") {
    const LpProblem lp = packing(9, 25, 80);
    const std::atomic<bool> raised{true};
    for (const bool flag : {false, true}) {
        for (const bool guard : {false, true}) {
            INFO((flag ? "stop flag" : "time") << (guard ? ", full solve" : ""));
            DualSimplexSolver solver;
            solver.setVerbose(false);
            DualSimplexOptions options = simplexOptions();
            if (flag) {
                options.stop_flag = &raised;
            } else {
                options.max_solve_seconds = 0.0;
            }
            solver.setOptions(options);
            LazyRowsOptions lazy = equalitiesOnly();
            lazy.min_omitted_share = guard ? 2.0 : 0.0;
            const LazyRowsResult run = solveLazyRows(lp, solver, lazy);
            CHECK(run.result.status == (flag ? Status::IterLimit : Status::TimeLimit));
            CHECK(run.primals.empty());
            CHECK(solver.getOptions().max_solve_seconds == options.max_solve_seconds);
            CHECK_FALSE(solver.getOptions().deadline.isSet());
        }
    }
}
