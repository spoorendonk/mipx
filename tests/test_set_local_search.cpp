#include "heuristics/set_local_search.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using heuristic_detail::runSetLocalSearch;
using heuristic_detail::setLocalSearchApplies;

namespace {

/// 0/1 columns, `equations` partitioning and `covers` covering rows, and with `general` as
/// many rows with coefficients of both signs. One point that meets them all is planted.
LpProblem randomModel(std::uint32_t seed, Index cols, Index equations, Index covers,
                      Index general) {
    std::mt19937 rng(seed);
    const auto draw = [&](int low, int high) {
        // Not std::uniform_int_distribution, whose numbers differ between libraries.
        return low + static_cast<int>(rng() % static_cast<std::uint32_t>(high - low + 1));
    };
    LpProblem lp;
    lp.num_cols = cols;
    lp.num_rows = equations + covers + general;
    std::vector<int> planted(cols);
    for (Index j = 0; j < cols; ++j) {
        planted[j] = draw(0, 3) == 0 ? 1 : 0;
        lp.obj.push_back(draw(1, 20));
    }
    planted[0] = 1;
    lp.obj_offset = 3.0;
    lp.col_lower.assign(cols, 0.0);
    lp.col_upper.assign(cols, 1.0);
    lp.col_type.assign(cols, VarType::Binary);
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const bool equation = i < equations;
        const bool set_row = i < equations + covers;
        std::vector<Real> row(cols, 0.0);
        Index one = 0;
        while (planted[one] == 0 || draw(0, 2) != 0) {
            one = (one + 1) % cols;
        }
        Real sum = 0.0;
        for (Index j = 0; j < cols; ++j) {
            if (j == one || (draw(0, 2) == 0 && !(equation && planted[j] != 0))) {
                row[j] = set_row ? 1.0 : draw(0, 1) == 0 ? draw(1, 4) : -draw(1, 4);
                sum += row[j] * planted[j];
                entries.push_back({i, j, row[j]});
            }
        }
        lp.row_lower.push_back(set_row ? 1.0 : -kInf);
        lp.row_upper.push_back(equation ? 1.0 : set_row ? kInf : sum);
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

bool holds(const LpProblem& lp, const std::vector<Real>& x) {
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        Real sum = 0.0;
        for (Index p = 0; p < row.size(); ++p) {
            sum += row.values[p] * x[row.indices[p]];
        }
        if (sum < lp.row_lower[i] - 1e-6 || sum > lp.row_upper[i] + 1e-6) {
            return false;
        }
    }
    return std::ranges::all_of(x, [](Real v) { return v == 0.0 || v == 1.0; });
}

Real cost(const LpProblem& lp, const std::vector<Real>& x) {
    Real total = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        total += lp.obj[j] * x[j];
    }
    return total;
}

Real optimum(const LpProblem& lp) {
    Real best = kInf;
    std::vector<Real> x(lp.num_cols);
    for (std::uint32_t bits = 0; bits < (1U << lp.num_cols); ++bits) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            x[j] = (bits >> j) & 1U;
        }
        if (cost(lp, x) < best && holds(lp, x)) {
            best = cost(lp, x);
        }
    }
    return best;
}

}  // namespace

TEST_CASE("Set local search: points hold the rows and reach the optimum",
          "[heuristics][set-search]") {
    struct Shape {
        Index equations, covers, general;
        Real less = 0.0;  // Taken off each cost, from 1 to 20.
    };
    for (const auto& shape : {Shape{0, 12, 0}, Shape{5, 0, 0}, Shape{3, 5, 0}, Shape{2, 6, 4},
                              Shape{5, 0, 0, 40.0}, Shape{3, 5, 0, 10.0}, Shape{2, 6, 4, 40.0}}) {
        int optimal = 0;
        for (std::uint32_t seed = 0; seed < 25; ++seed) {
            CAPTURE(shape.equations, shape.covers, shape.general, shape.less, seed);
            LpProblem lp = randomModel(seed, 12, shape.equations, shape.covers, shape.general);
            for (Real& cost_of : lp.obj) {
                cost_of -= shape.less;
            }
            const Real best = optimum(lp);
            const auto found = runSetLocalSearch(lp, {}, 2'000'000);
            CHECK(found.descents > 1);
            if (!found.solution) {
                continue;
            }
            CHECK(holds(lp, found.solution->values));
            CHECK(found.solution->objective == Catch::Approx(cost(lp, found.solution->values)));
            CHECK(found.solution->objective >= best - 1e-9);
            optimal += found.solution->objective <= best + 1e-9 ? 1 : 0;

            const auto again = runSetLocalSearch(lp, {}, 2'000'000);
            CHECK(again.work == found.work);
            CHECK(again.solution->values == found.solution->values);
            // Nothing is below the optimum.
            CHECK_FALSE(runSetLocalSearch(lp, {}, 200'000, best).solution);
        }
        CHECK(optimal >= 23);
    }
}

TEST_CASE("Set local search: the models it takes", "[heuristics][set-search]") {
    CHECK(setLocalSearchApplies(randomModel(1, 12, 2, 4, 6)));
    CHECK_FALSE(setLocalSearchApplies(randomModel(1, 12, 2, 3, 6)));
    CHECK(setLocalSearchApplies(randomModel(1, 12, 2, 3, 6), 1));
    LpProblem lp = randomModel(1, 12, 2, 4, 0);
    lp.col_type[3] = VarType::Continuous;
    CHECK_FALSE(setLocalSearchApplies(lp));

    // Rows of two columns: x + y >= 1, the same negated, x + y <= 1 and x <= y.
    const auto pairs = [](Real a, Real b, Real lower, Real upper) {
        LpProblem model = randomModel(1, 4, 0, 3, 0);
        model.matrix =
            SparseMatrix(3, 4, {{0, 0, a}, {0, 1, b}, {1, 1, a}, {1, 2, b}, {2, 2, a}, {2, 3, b}});
        model.row_lower.assign(3, lower);
        model.row_upper.assign(3, upper);
        return model;
    };
    CHECK(setLocalSearchApplies(pairs(1.0, 1.0, 1.0, kInf)));
    CHECK(setLocalSearchApplies(pairs(-2.0, -2.0, -kInf, -2.0)));
    CHECK_FALSE(setLocalSearchApplies(pairs(1.0, 1.0, -kInf, 1.0)));
    CHECK_FALSE(setLocalSearchApplies(pairs(1.0, -1.0, -kInf, 0.0)));
}

TEST_CASE("Set local search: a passed deadline ends it", "[heuristics][set-search]") {
    const auto found =
        runSetLocalSearch(randomModel(1, 12, 0, 12, 0), Deadline::after(0.0), 2'000'000);
    CHECK(found.timed_out);
    CHECK_FALSE(found.solution);
}

TEST_CASE("MipSolver: the set search before the root LP", "[mip][heuristics][set-search]") {
    CHECK_FALSE(MipSolver{}.getPreRootSetSearchEnabled());
    const LpProblem lp = randomModel(7, 14, 3, 8, 0);
    const Real best = optimum(lp);
    for (const Int threads : {1, 4}) {
        for (const bool on : {false, true}) {
            CAPTURE(threads, on);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setNumThreads(threads);
            solver.setPreRootFeasibilityJumpEnabled(false);
            solver.setPreRootLocalMipEnabled(false);
            solver.setPreRootSetSearchEnabled(on);
            solver.setPreRootSetSearchWork(1);
            bool from_search = false;
            solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
                CHECK(holds(lp, x));
                from_search = from_search || source == "pre_root_set_search";
            });
            solver.load(lp);
            const auto result = solver.solve();
            CHECK(result.status == Status::Optimal);
            CHECK(result.objective == Catch::Approx(best));
            CHECK(from_search == on);
        }
    }
}

TEST_CASE("MipSolver: the set search's work follows the model's size",
          "[mip][heuristics][set-search]") {
    const LpProblem lp = randomModel(7, 14, 3, 8, 0);
    const auto work = [&](bool on, Int millions) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setPreRootSetSearchEnabled(on);
        solver.setPreRootSetSearchWork(millions);
        solver.load(lp);
        return solver.solve().work_units;
    };
    const double most = 30000e-6 * static_cast<double>(lp.matrix.numNonzeros());
    REQUIRE(most < 5.0);
    const double without = work(false, 50);
    CHECK(work(true, 50) > without + 0.9 * most);
    CHECK(work(true, 50) < without + 1.5 * most);
    CHECK(work(true, 1) < without + 1.5);  // The limit asked for, where it is the smaller.
}
