// The GPU feasibility jump (#1104). Its kernel runs here on CPU lanes, so the gate
// tests it without a GPU. A build with MIPX_USE_METAL also runs it on the GPU and asks
// for the same bits.

#include "../src/heuristics/common.h"
#include "../src/heuristics/gpu_improve.h"
#include "../src/heuristics/gpu_improve_worker.h"
#include "../src/heuristics/gpu_jump.h"
#include "../src/heuristics/gpu_jump_host.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/presolve.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using heuristic_detail::addCostRow;
using heuristic_detail::ContinuousLps;
using heuristic_detail::cutoffStep;
using heuristic_detail::GpuImproveOptions;
using heuristic_detail::GpuImproveResult;
using heuristic_detail::GpuImproveWorker;
using heuristic_detail::GpuJumpOptions;
using heuristic_detail::GpuJumpResult;
using heuristic_detail::JumpDevice;
using heuristic_detail::PointSource;
using heuristic_detail::runGpuFeasibilityJump;
using heuristic_detail::runGpuImprovementSearch;

namespace {

GpuJumpOptions smallRun(JumpDevice device = JumpDevice::CpuLanes) {
    GpuJumpOptions options;
    options.device = device;
    options.searches = 8;
    options.steps_per_call = 50;
    options.max_calls = 40;
    return options;
}

/// Assignment rows over binaries, integer columns with loose bounds, and continuous
/// columns tied to them by an equality with coefficients a float cannot hold.
LpProblem mixedModel(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    constexpr Index kGroups = 6;
    constexpr Index kChoices = 5;
    LpProblem model;
    std::vector<Triplet> entries;
    const auto addColumn = [&](VarType type, Real lower, Real upper, Real cost) {
        model.col_type.push_back(type);
        model.col_lower.push_back(lower);
        model.col_upper.push_back(upper);
        model.obj.push_back(cost);
        return model.num_cols++;
    };
    const auto addRow = [&](Real lower, Real upper) {
        model.row_lower.push_back(lower);
        model.row_upper.push_back(upper);
        return model.num_rows++;
    };
    const Index capacity = addRow(-kInf, 0.6 * kGroups * 10.0);
    for (Index g = 0; g < kGroups; ++g) {
        const Index one = addRow(1.0, 1.0);
        const Index link = addRow(0.1, 0.1);
        for (Index c = 0; c < kChoices; ++c) {
            const Index x =
                addColumn(VarType::Binary, 0.0, 1.0, static_cast<Real>(rng() % 9) - 2.0);
            entries.push_back({one, x, 1.0});
            entries.push_back({link, x, 0.1 * static_cast<Real>(1 + rng() % 7)});
            entries.push_back({capacity, x, static_cast<Real>(1 + rng() % 10)});
        }
        const Index n = addColumn(VarType::Integer, -3.0, 40.0, 1.0);
        const Index y = addColumn(VarType::Continuous, -kInf, kInf, 0.0);
        entries.push_back({link, n, 0.3});
        entries.push_back({link, y, -1.0 / 3.0});
        entries.push_back({capacity, n, 1.0});
    }
    // A column with one value takes part in the rows as a constant.
    const Index fixed = addColumn(VarType::Continuous, 0.7, 0.7, 5.0);
    entries.push_back({capacity, fixed, 2.0});
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, entries);
    return model;
}

void checkSame(const GpuJumpResult& a, const GpuJumpResult& b) {
    CHECK(a.calls == b.calls);
    CHECK(a.steps == b.steps);
    CHECK(a.minima == b.minima);
    CHECK(a.accepted == b.accepted);
    CHECK(a.refused == b.refused);
    REQUIRE(a.solution.has_value() == b.solution.has_value());
    if (a.solution) {
        CHECK(a.solution->values == b.solution->values);
        CHECK(a.solution->objective == b.solution->objective);
    }
}

}  // namespace

TEST_CASE("GPU jump finds a point on CPU lanes", "[heuristics][gpu]") {
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        CAPTURE(seed);
        const LpProblem model = mixedModel(seed);
        const auto result = runGpuFeasibilityJump(model, smallRun(), {});
        REQUIRE(result.solution);
        CHECK(pointHoldsModel(model, result.solution->values));
        CHECK(result.accepted > 0);
        CHECK(result.first_objective);
        CHECK(result.solution->values.back() == 0.7);
    }
}

TEST_CASE("GPU jump repeats with a fixed seed", "[heuristics][gpu]") {
    const LpProblem model = mixedModel(3);
    auto options = smallRun();
    options.keep_going = true;
    const auto first = runGpuFeasibilityJump(model, options, {});
    const auto repeat = runGpuFeasibilityJump(model, options, {});
    CHECK(first.calls == options.max_calls);
    CHECK(first.accepted > 1);
    checkSame(first, repeat);
}

TEST_CASE("GPU jump ends without a point on an infeasible model", "[heuristics][gpu]") {
    LpProblem model;
    model.num_cols = 1;
    model.num_rows = 2;
    model.obj = {0.0};
    model.col_type = {VarType::Binary};
    model.col_lower = {0.0};
    model.col_upper = {1.0};
    model.row_lower = {1.0, -kInf};
    model.row_upper = {kInf, 0.0};
    model.matrix = SparseMatrix(2, 1, {{0, 0, 1.0}, {1, 0, 1.0}});
    const auto options = smallRun();
    const auto result = runGpuFeasibilityJump(model, options, {});
    CHECK_FALSE(result.solution);
    CHECK(result.accepted == 0);
    CHECK(result.refused == 0);
    CHECK(result.calls == options.max_calls);
    CHECK(result.minima > 0);

    const auto expired = runGpuFeasibilityJump(model, options, Deadline::after(0.0));
    CHECK(expired.calls == 0);
}

TEST_CASE("GPU jump keeps activities in more than single precision", "[heuristics][gpu]") {
    // The one point is x = 1 with z = 16777217, which a float rounds to 16777216.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 2;
    model.obj = {0.0, 0.0};
    model.col_type = {VarType::Binary, VarType::Integer};
    model.col_lower = {0.0, 0.0};
    model.col_upper = {1.0, 1e9};
    model.row_lower = {16777216.0, 1.0};
    model.row_upper = {16777216.0, kInf};
    model.matrix = SparseMatrix(2, 2, {{0, 0, -1.0}, {0, 1, 1.0}, {1, 0, 1.0}});
    const auto result = runGpuFeasibilityJump(model, smallRun(), {});
    REQUIRE(result.solution);
    CHECK(result.solution->values == std::vector<Real>{1.0, 16777217.0});
    CHECK(result.refused == 0);
}

TEST_CASE("GPU jump leaves a local minimum of a continuous column", "[heuristics][gpu]") {
    // y meets the first row at once, near 428, and must leave it for y >= 440. As the
    // row's two terms are large and cancel, y meets it only up to a rounding error, which
    // is no reason to move y again.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 2;
    model.obj = {0.0, 0.0};
    model.col_type = {VarType::Continuous, VarType::Integer};
    model.col_lower = {-kInf, 1e6};
    model.col_upper = {kInf, 2e6};
    model.row_lower = {-0.1, 440.0};
    model.row_upper = {-0.1, kInf};
    auto options = smallRun();
    options.searches = 1;
    options.max_calls = 2;
    for (Index k = 0; k < 10; ++k) {
        const Real coeff = 700.1 + 0.06 * k;
        CAPTURE(coeff);
        model.matrix = SparseMatrix(2, 2, {{0, 0, coeff}, {0, 1, -0.3}, {1, 0, 1.0}});
        const auto result = runGpuFeasibilityJump(model, options, {});
        CHECK(result.solution);
        // y to the first row, out to y = 440, n to the first row, y onto its side.
        CHECK(result.steps <= 4);
    }
}

TEST_CASE("GPU jump starts elsewhere after a point", "[heuristics][gpu]") {
    // A packing row, which the start at 0 meets without a move.
    constexpr Index kCols = 30;
    LpProblem model;
    model.num_cols = kCols;
    model.num_rows = 1;
    model.obj.assign(kCols, -1.0);
    model.col_type.assign(kCols, VarType::Binary);
    model.col_lower.assign(kCols, 0.0);
    model.col_upper.assign(kCols, 1.0);
    model.row_lower = {-kInf};
    model.row_upper = {10.0};
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        entries.push_back({0, j, 1.0});
    }
    model.matrix = SparseMatrix(1, kCols, entries);
    auto options = smallRun();
    options.searches = 1;
    options.keep_going = true;
    const auto result = runGpuFeasibilityJump(model, options, {});
    REQUIRE(result.solution);
    CHECK(result.first_objective == 0.0);
    CHECK(result.solution->objective < 0.0);
}

TEST_CASE("GPU jump starts from the same values with other draws", "[heuristics][gpu]") {
    // A covering row: from 0 each search sets one column. A start with a tenth of the
    // columns drawn anew has about 15 of them at 1, which no move takes back.
    constexpr Index kCols = 300;
    LpProblem model;
    model.num_cols = kCols;
    model.num_rows = 1;
    model.col_type.assign(kCols, VarType::Binary);
    model.col_lower.assign(kCols, 0.0);
    model.col_upper.assign(kCols, 1.0);
    model.row_lower = {1.0};
    model.row_upper = {kInf};
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        model.obj.push_back(1.0 + j);
        entries.push_back({0, j, 1.0});
    }
    model.matrix = SparseMatrix(1, kCols, entries);
    auto options = smallRun();
    options.searches = 1;
    options.keep_going = true;
    const auto result = runGpuFeasibilityJump(model, options, {});
    REQUIRE(result.solution);
    CHECK(result.solution->objective < *result.first_objective);
    CHECK(result.solution->objective < 50.0);
}

TEST_CASE("GPU jump runs on nothing it cannot hold", "[heuristics][gpu]") {
    LpProblem model = mixedModel(1);
    SECTION("a semicontinuous column") {
        model.col_type[model.num_cols - 2] = VarType::SemiContinuous;
    }
    SECTION("a SOS constraint") {
        model.sos_constraints.push_back({.type = LpProblem::SosConstraint::Type::Sos1,
                                         .vars = {0, 1},
                                         .weights = {1.0, 2.0},
                                         .name = "pair"});
    }
    SECTION("crossed bounds") {
        model.col_lower[0] = 1.0;
        model.col_upper[0] = 0.0;
    }
    const auto result = runGpuFeasibilityJump(model, smallRun(), {});
    CHECK(result.calls == 0);
    CHECK_FALSE(result.solution);
}

TEST_CASE("GPU jump gives the bits of the CPU lanes on Metal", "[heuristics][gpu]") {
    auto options = smallRun(JumpDevice::Metal);
    options.keep_going = true;
    if (runGpuFeasibilityJump(mixedModel(1), options, Deadline::after(0.0)).device.empty()) {
        SKIP("no Metal device, or a build without MIPX_USE_METAL");
    }
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        CAPTURE(seed);
        const LpProblem model = mixedModel(seed);
        options.device = JumpDevice::Metal;
        const auto metal = runGpuFeasibilityJump(model, options, {});
        const auto repeat = runGpuFeasibilityJump(model, options, {});
        checkSame(metal, repeat);
        options.device = JumpDevice::CpuLanes;
        checkSame(metal, runGpuFeasibilityJump(model, options, {}));
    }
}

namespace {

GpuImproveOptions smallImprovement(JumpDevice device = JumpDevice::CpuLanes) {
    GpuImproveOptions options;
    options.device = device;
    options.searches = 64;
    options.steps_per_call = 50;
    options.max_calls = 20;
    options.lp_share = 0.0;
    return options;
}

/// A knapsack of `cols` binaries whose gains are the whole numbers from 3.
LpProblem knapsack(Index cols, Real capacity) {
    LpProblem model;
    model.num_cols = cols;
    model.num_rows = 1;
    model.col_type.assign(cols, VarType::Binary);
    model.col_lower.assign(cols, 0.0);
    model.col_upper.assign(cols, 1.0);
    model.row_lower = {-kInf};
    model.row_upper = {capacity};
    std::vector<Triplet> entries;
    for (Index j = 0; j < cols; ++j) {
        model.obj.push_back(-3.0 - j);
        entries.push_back({0, j, 1.0 + (j * 7) % 5});
    }
    model.matrix = SparseMatrix(1, cols, entries);
    return model;
}

void checkSame(const GpuImproveResult& a, const GpuImproveResult& b) {
    CHECK(a.calls == b.calls);
    CHECK(a.steps == b.steps);
    CHECK(a.points == b.points);
    CHECK(a.refused == b.refused);
    REQUIRE(a.improvements.size() == b.improvements.size());
    for (std::size_t k = 0; k < a.improvements.size(); ++k) {
        CHECK(a.improvements[k].objective == b.improvements[k].objective);
    }
    REQUIRE(a.solution.has_value() == b.solution.has_value());
    if (a.solution) {
        CHECK(a.solution->values == b.solution->values);
    }
}

}  // namespace

TEST_CASE("GPU improvement finds better points on CPU lanes", "[heuristics][gpu]") {
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        CAPTURE(seed);
        LpProblem model = mixedModel(seed);
        model.obj_offset = 1000.0;
        const auto start = runGpuFeasibilityJump(model, smallRun(), {}).solution;
        REQUIRE(start);
        auto options = smallImprovement();
        options.searches = 256;  // With each objective weight.
        const auto result = runGpuImprovementSearch(model, start->values, options, {});
        CHECK(result.calls == options.max_calls);
        REQUIRE(result.solution);
        CHECK(pointHoldsModel(model, result.solution->values));
        CHECK(result.solution->values.back() == 0.7);
        Real before = start->objective;
        for (const auto& improvement : result.improvements) {
            CHECK(improvement.objective < before);
            CHECK(improvement.source == PointSource::Search);
            before = improvement.objective;
        }
        CHECK(result.solution->objective == before);
        checkSame(result, runGpuImprovementSearch(model, start->values, options, {}));
    }
}

TEST_CASE("GPU improvement reaches the optimum of a knapsack", "[heuristics][gpu]") {
    // The optimum is by enumeration.
    const LpProblem model = knapsack(12, 13.0);
    Real optimum = 0.0;
    for (unsigned set = 0; set < 1U << 12U; ++set) {
        Real weight = 0.0;
        Real cost = 0.0;
        for (Index j = 0; j < 12; ++j) {
            if ((set >> static_cast<unsigned>(j) & 1U) != 0) {
                weight += model.matrix.coeff(0, j);
                cost += model.obj[j];
            }
        }
        optimum = weight <= 13.0 ? std::min(optimum, cost) : optimum;
    }
    const auto result =
        runGpuImprovementSearch(model, std::vector<Real>(12, 0.0), smallImprovement(), {});
    REQUIRE(result.solution);
    CHECK(result.solution->objective == optimum);

    // From the optimum no search may return a point.
    const auto none =
        runGpuImprovementSearch(model, result.solution->values, smallImprovement(), {});
    CHECK_FALSE(none.solution);
    CHECK(none.improvements.empty());
    CHECK(none.points == 0);
}

TEST_CASE("GPU improvement lifts a point to the sides of its rows", "[heuristics][gpu]") {
    // One search, no column drawn anew. The jump ends at the cutoff, 0.01 % better than the
    // start, and only the lift moves go on, to x = 2.5 and n = 7.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 2;
    model.obj = {-1.0, -2.0};
    model.col_type = {VarType::Continuous, VarType::Integer};
    model.col_lower = {0.0, 0.0};
    model.col_upper = {kInf, 100.0};
    model.row_lower = {-kInf, -kInf};
    model.row_upper = {5.0, 22.0};
    model.matrix = SparseMatrix(2, 2, {{0, 0, 2.0}, {1, 1, 3.0}});
    auto options = smallImprovement();
    options.searches = 1;
    options.max_calls = 1;
    const auto result = runGpuImprovementSearch(model, std::vector<Real>{1.0, 1.0}, options, {});
    REQUIRE(result.solution);
    CHECK_THAT(result.solution->values[0], WithinAbs(2.5, 1e-9));
    CHECK(result.solution->values[1] == 7.0);
}

TEST_CASE("GPU improvement solves the LP over continuous columns", "[heuristics][gpu]") {
    const LpProblem model = mixedModel(2);
    const auto start = runGpuFeasibilityJump(model, smallRun(), {}).solution;
    REQUIRE(start);
    auto options = smallImprovement();
    options.lp_share = 0.5;
    const auto result = runGpuImprovementSearch(model, start->values, options, {});
    CHECK(result.lp_solves > 0);
    REQUIRE(result.solution);
    CHECK(pointHoldsModel(model, result.solution->values));
    CHECK(result.solution->objective < start->objective);
}

TEST_CASE("The objective weight leads a GPU search to the cheaper column", "[heuristics][gpu]") {
    // From zero, each of 20 binary columns repairs the one row, at another cost. The cutoff
    // is far away, so only the weight tells them apart.
    constexpr Index kCols = 20;
    LpProblem model = knapsack(kCols, 0.0);
    model.row_lower = {1.0};
    model.row_upper = {kInf};
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        model.obj[j] = 1.0 + (j + 7) % kCols;
        entries.push_back({0, j, 1.0});
    }
    model.matrix = SparseMatrix(1, kCols, entries);
    const auto costs = addCostRow(model);
    const float cheapest = static_cast<float>(costs.scale);

    const auto cheapest_found = [&](float weight) {
        const auto runner = heuristic_detail::makeJumpRunner(JumpDevice::CpuLanes);
        heuristic_detail::JumpHost host(costs.model, *runner);
        REQUIRE(host.setUp(64, std::size_t{1} << 26));
        for (Index s = 0; s < host.searches(); ++s) {
            for (std::size_t c = 0; c < host.columns().size(); ++c) {
                host.setValue(s, c, 0.0);
            }
            host.begin(s, static_cast<gpu::uint>(s), {.hi = 100.0F, .lo = 0.0F}, weight);
        }
        host.run({.num_rows = 2,
                  .num_cols = kCols,
                  .max_steps = 50,
                  .max_work = 40000,
                  .seed = 1,
                  .feas_tol = 1e-6F,
                  .cutoff_row = 1,
                  .lift_tries = 1});
        Index found = 0;
        for (Index s = 0; s < host.searches(); ++s) {
            REQUIRE(host.status(s).num_violated == 0);
            found += host.status(s).cost == cheapest ? 1 : 0;
        }
        return found;
    };
    // The 32 lanes' draws hold a given one of the 20 columns in 81 % of the cases.
    CHECK(cheapest_found(1.0F) > 40);
    CHECK(cheapest_found(0.0F) < 16);
}

TEST_CASE("GPU improvement tells what gave a point", "[heuristics][gpu]") {
    // x + y = n and x - y = 0.3 n with n at most 1. A move of one column makes one of the
    // rows hold, so x and y stay multiples of 0.1, and only the LP finds x = 0.65 for n = 1.
    LpProblem model;
    model.num_cols = 3;
    model.num_rows = 2;
    model.obj = {0.0, 0.0, -1.0};
    model.col_type = {VarType::Continuous, VarType::Continuous, VarType::Integer};
    model.col_lower = {0.0, 0.0, 0.0};
    model.col_upper = {10.0, 10.0, 1.0};
    model.row_lower = {0.0, 0.0};
    model.row_upper = {0.0, 0.0};
    model.matrix = SparseMatrix(
        2, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, -1.0}, {1, 0, 1.0}, {1, 1, -1.0}, {1, 2, -0.3}});
    auto options = smallImprovement();
    options.lp_share = 1e6;  // No LP ends by the clock.
    const auto result = runGpuImprovementSearch(model, std::vector<Real>(3, 0.0), options, {});
    REQUIRE(result.solution);
    CHECK_THAT(result.solution->values[0], WithinAbs(0.65, 1e-9));
    REQUIRE(result.improvements.size() == 1);
    CHECK(result.improvements[0].source == PointSource::LpOnViolated);
}

TEST_CASE("LPs over continuous columns are solved once, unless the clock ends them",
          "[heuristics][gpu]") {
    // min -x with x <= n, for an integer n.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 1;
    model.obj = {-1.0, 0.0};
    model.col_type = {VarType::Continuous, VarType::Integer};
    model.col_lower = {0.0, 0.0};
    model.col_upper = {10.0, 5.0};
    model.row_lower = {-kInf};
    model.row_upper = {0.0};
    model.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, -1.0}});
    const auto an_hour_ago = Deadline::Clock::now() - std::chrono::hours(1);
    const std::vector<Real> x{0.0, 3.0};

    ContinuousLps lps(model, 0.5, 1000, an_hour_ago);
    REQUIRE(lps.mayRun());
    CHECK_FALSE(lps.solve(x, 0.0, Deadline::after(0.0)));
    CHECK_FALSE(lps.tried(x));
    const auto better = lps.solve(x, 0.0, {});
    REQUIRE(better);
    CHECK(better->objective == -3.0);
    CHECK(lps.tried(x));
    CHECK(lps.tried({1.0, 3.0}));
    CHECK_FALSE(lps.tried({0.0, 4.0}));
    CHECK(lps.solves() == 2);

    CHECK_FALSE(ContinuousLps(model, 0.0, 1000, an_hour_ago).mayRun());

    // With work for each call the clock has no say: neither the share nor the hour counts.
    ContinuousLps by_work(model, 0.0, 1000, an_hour_ago, 5e-5);
    CHECK_FALSE(by_work.mayRun());
    by_work.countCall();
    CHECK(by_work.mayRun());
    CHECK(by_work.solve(x, 0.0, {}));
    CHECK(by_work.tried(x));
    CHECK_FALSE(by_work.mayRun());  // The presolve alone is charged 8e-5.
    for (Int call = 0; call < 1000; ++call) {
        by_work.countCall();
    }
    CHECK(by_work.mayRun());
    model.col_type[0] = VarType::Integer;
    CHECK_FALSE(ContinuousLps(model, 0.5, 1000, an_hour_ago).mayRun());
}

TEST_CASE("GPU improvement runs on nothing it cannot improve", "[heuristics][gpu]") {
    LpProblem model = knapsack(6, 5.0);
    const std::vector<Real> zero(6, 0.0);
    SECTION("no costs") {
        model.obj.assign(6, 0.0);
    }
    SECTION("costs on columns with one value only") {
        std::fill(model.obj.begin() + 1, model.obj.end(), 0.0);
        model.col_upper[0] = 0.0;
    }
    const auto result = runGpuImprovementSearch(model, zero, smallImprovement(), {});
    CHECK(result.calls == 0);
    CHECK_FALSE(result.solution);

    CHECK_THROWS_AS(
        runGpuImprovementSearch(model, std::vector<Real>(6, 1.0), smallImprovement(), {}),
        std::invalid_argument);
}

TEST_CASE("The cutoff's step follows the costs", "[heuristics][gpu]") {
    LpProblem model = knapsack(4, 5.0);
    model.obj = {-4.0, 6.0, 0.0, 10.0};
    const auto whole = addCostRow(model);
    CHECK(whole.granularity == 2.0);
    CHECK(whole.scale == 0.1);
    CHECK(whole.model.num_rows == 2);
    CHECK(whole.model.matrix.coeff(1, 3) == 1.0);
    CHECK_THAT(cutoffStep(whole, -100.0, 1e-4), WithinAbs(1.8, 1e-12));
    // The relative step holds against the better objective, the larger one here.
    const double step = cutoffStep(whole, -1e6, 1e-4);
    CHECK(step / (1e6 + step) >= 1e-4);
    CHECK_THAT(step, WithinAbs(100.01, 1e-3));
    model.col_type[1] = VarType::Continuous;
    CHECK(addCostRow(model).granularity == 0.0);
}

TEST_CASE("GPU improvement gives the bits of the CPU lanes on Metal", "[heuristics][gpu]") {
    auto options = smallImprovement(JumpDevice::Metal);
    options.searches = 256;  // With each objective weight.
    const LpProblem small = knapsack(6, 5.0);
    if (runGpuImprovementSearch(small, std::vector<Real>(6, 0.0), options, Deadline::after(0.0))
            .device.empty()) {
        SKIP("no Metal device, or a build without MIPX_USE_METAL");
    }
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        CAPTURE(seed);
        const LpProblem model = mixedModel(seed);
        const auto start = runGpuFeasibilityJump(model, smallRun(), {}).solution;
        REQUIRE(start);
        options.device = JumpDevice::Metal;
        const auto metal = runGpuImprovementSearch(model, start->values, options, {});
        options.device = JumpDevice::CpuLanes;
        checkSame(metal, runGpuImprovementSearch(model, start->values, options, {}));
    }
}

TEST_CASE("GPU improvement goes on from a better point of the solve", "[heuristics][gpu]") {
    // Hands over the point with the last three columns after the first call.
    struct Exchange : heuristic_detail::PointExchange {
        std::optional<HeuristicSolution> fromSolve(Real objective) override {
            ++calls;
            if (calls > 1 || point.objective >= objective) {
                return std::nullopt;
            }
            taken = true;
            return point;
        }
        void fromSearch(const HeuristicSolution& found) override {
            (taken ? after : before).push_back(found.objective);
        }
        HeuristicSolution point;
        Int calls = 0;
        bool taken = false;
        std::vector<Real> before;
        std::vector<Real> after;
    };
    const LpProblem model = knapsack(12, 14.0);
    const std::vector<Real> zero(12, 0.0);
    auto options = smallImprovement();
    options.steps_per_call = 1;  // So that the first call leaves room for the solve's point.
    options.max_calls = 200;
    const auto alone = runGpuImprovementSearch(model, zero, options, {});
    REQUIRE(alone.solution);

    Exchange exchange;
    exchange.point = *alone.solution;
    const auto beside = runGpuImprovementSearch(model, zero, options, {}, &exchange);
    CHECK(exchange.calls == beside.calls);
    REQUIRE(exchange.taken);
    for (const Real objective : exchange.after) {
        CHECK(objective < exchange.point.objective);
    }
    CHECK(exchange.before.size() + exchange.after.size() == beside.improvements.size());

    // A point that breaks the row is not one to beat.
    Exchange broken;
    broken.point = {std::vector<Real>(12, 1.0), -1000.0};
    checkSame(alone, runGpuImprovementSearch(model, zero, options, {}, &broken));
    CHECK(broken.taken);
}

TEST_CASE("GPU improvement starts from LP points", "[heuristics][gpu]") {
    // The columns are equal in pairs, so that no single move leaves the start at 0 without
    // breaking a row, and the LP point has the best ones at 1.
    const Index pairs = 20;
    LpProblem model = knapsack(2 * pairs, 0.0);
    model.num_rows = pairs + 1;
    model.row_lower.assign(pairs + 1, 0.0);
    model.row_upper.assign(pairs + 1, 0.0);
    std::vector<Triplet> entries;
    for (Index p = 0; p < pairs; ++p) {
        entries.push_back({p, 2 * p, 1.0});
        entries.push_back({p, 2 * p + 1, -1.0});
        entries.push_back({pairs, 2 * p, 1.0});
        model.obj[2 * p] = model.obj[2 * p + 1] = p < 10 ? -10.0 : -1.0;
    }
    model.row_lower[pairs] = -kInf;
    model.row_upper[pairs] = 10.0;
    model.matrix = SparseMatrix(pairs + 1, 2 * pairs, entries);
    const std::vector<Real> zero(2 * pairs, 0.0);

    struct Exchange : heuristic_detail::PointExchange {
        std::optional<HeuristicSolution> fromSolve(Real) override { return std::nullopt; }
        void fromSearch(const HeuristicSolution&) override {}
        std::optional<std::vector<Real>> lpPoint() override {
            return std::exchange(point, std::nullopt);
        }
        std::optional<std::vector<Real>> point;
    };
    auto options = smallImprovement();
    options.steps_per_call = 1;
    options.calls_per_start = 1;
    options.max_calls = 3;
    const auto alone = runGpuImprovementSearch(model, zero, options, {});
    CHECK(alone.lp_starts == 0);
    CHECK((!alone.solution || alone.solution->objective > -200.0));

    Exchange exchange;
    exchange.point.emplace(2 * pairs, 0.0);
    std::fill_n(exchange.point->begin(), 20, 1.0);
    const auto beside = runGpuImprovementSearch(model, zero, options, {}, &exchange);
    CHECK(beside.lp_starts > 0);
    REQUIRE(beside.solution);
    CHECK_THAT(beside.solution->objective, WithinAbs(-200.0, 1e-9));
    CHECK(beside.improvements.back().from_lp_point);

    // Points of another model, or outside the bounds, do no harm.
    exchange.point.emplace(3, 1.0);
    checkSame(alone, runGpuImprovementSearch(model, zero, options, {}, &exchange));
    // Taken as they are, these would hold the rows at a better objective than any point has.
    exchange.point.emplace(2 * pairs, -1.0);
    std::fill_n(exchange.point->begin(), 10, 2.0);
    const auto outside = runGpuImprovementSearch(model, zero, options, {}, &exchange);
    CHECK(outside.lp_starts > 0);
    CHECK(outside.refused == 0);
}

TEST_CASE("A GPU worker hands an LP point to its search", "[heuristics][gpu]") {
    const LpProblem model = knapsack(12, 14.0);
    auto options = smallImprovement();
    options.max_calls = 0;
    GpuImproveWorker worker(model, options, {});
    // Before the start, the last one with `replace` stays.
    worker.offerLpPoint(std::vector<Real>(3, 1.0), true);
    worker.offerLpPoint(std::vector<Real>(12, 0.5), true);
    worker.offerLpPoint(std::vector<Real>(3, 1.0), false);
    worker.offer({std::vector<Real>(12, 0.0), 0.0});
    for (Int call = 0; call < 20; ++call) {
        worker.waitForCall();
    }
    worker.stop();
    CHECK(worker.error().empty());
    CHECK(worker.result().lp_starts > 0);
}

TEST_CASE("A GPU worker gives each point once and ends when told", "[heuristics][gpu]") {
    const LpProblem model = knapsack(12, 14.0);
    auto options = smallImprovement();
    options.max_calls = 0;  // Until stop().
    const HeuristicSolution zero{std::vector<Real>(12, 0.0), 0.0};
    {
        GpuImproveWorker idle(model, options, {});
        idle.offer({std::vector<Real>(12, 1.0), -1000.0});  // Breaks the row.
        CHECK_FALSE(idle.started());
        idle.stop();
        idle.offer(zero);
        CHECK_FALSE(idle.started());
    }
    {
        GpuImproveWorker dropped(model, options, {});
        dropped.offer(zero);
        CHECK(dropped.started());
    }
    GpuImproveWorker worker(model, options, {});
    worker.offer(zero);
    std::optional<HeuristicSolution> point;
    while (!point && !worker.finished()) {
        worker.waitForCall();
        point = worker.take(0.0);
    }
    REQUIRE(point);
    CHECK(point->objective < 0.0);
    CHECK_FALSE(worker.take(-1e9));
    worker.stop();
    CHECK(worker.error().empty());
    REQUIRE(worker.result().solution);
    const Real best = worker.result().solution->objective;
    if (const auto last = worker.take(point->objective)) {
        CHECK(last->objective == best);
    } else {
        CHECK(point->objective == best);
    }
    CHECK_FALSE(worker.take(kInf));
}

TEST_CASE("A GPU worker that takes turns repeats whatever the clock does", "[heuristics][gpu]") {
    const LpProblem model = mixedModel(1);
    const auto start = runGpuFeasibilityJump(model, smallRun(), {}).solution;
    REQUIRE(start);
    auto options = smallImprovement();
    options.steps_per_call = 5;
    options.max_calls = 0;
    options.lp_work_per_call = 1.0;
    // The objectives by turn, with the solve ahead of the search or behind it.
    const auto run = [&](std::chrono::milliseconds pause) {
        GpuImproveWorker worker(model, options, {}, 3);
        CHECK_FALSE(worker.nextTurn(kInf));  // Not started: no wait.
        worker.offer(*start);
        std::vector<Real> objectives;
        Real incumbent = start->objective;
        for (Int turn = 0; turn < 10; ++turn) {
            std::this_thread::sleep_for(pause);
            worker.offerLpPoint(std::vector<Real>(model.num_cols, 0.1 * turn), true);
            if (const auto point = worker.nextTurn(incumbent)) {
                CHECK(point->objective < incumbent);
                incumbent = point->objective;
                worker.offer(*point);
            }
            objectives.push_back(incumbent);
        }
        worker.stop();  // While the search calls or waits.
        CHECK(worker.error().empty());
        CHECK(worker.result().calls >= 30);
        CHECK(worker.result().calls <= 33);
        CHECK(worker.result().lp_starts > 0);
        return objectives;
    };
    const auto ahead = run(std::chrono::milliseconds(0));
    CHECK(ahead.back() < start->objective);
    CHECK(run(std::chrono::milliseconds(5)) == ahead);
}

/// A knapsack in several rows, which takes a tree.
LpProblem manyRowKnapsack(std::uint64_t seed, Index cols, Index rows) {
    std::mt19937_64 rng(seed);
    LpProblem model = knapsack(cols, 0.0);
    model.num_rows = rows;
    model.row_lower.assign(rows, -kInf);
    model.row_upper.assign(rows, 0.0);
    std::vector<Triplet> entries;
    for (Index j = 0; j < cols; ++j) {
        Real sum = 0.0;
        for (Index i = 0; i < rows; ++i) {
            const Real weight = 10.0 + static_cast<Real>(rng() % 90);
            entries.push_back({i, j, weight});
            model.row_upper[i] += std::floor(weight / 3.0);
            sum += weight;
        }
        model.obj[j] = -std::floor(sum / rows) - static_cast<Real>(rng() % 20);
    }
    model.matrix = SparseMatrix(rows, cols, entries);
    return model;
}

TEST_CASE("A solve takes the points of the GPU search beside it", "[heuristics][gpu][mip]") {
    struct Setting {
        Int threads;
        ParallelMode mode;
        bool tree_only;  // The search's points are taken at tree nodes alone.
        bool lp_points = false;
    };
    const auto setting = GENERATE(Setting{1, ParallelMode::Deterministic, false},
                                  Setting{1, ParallelMode::Deterministic, true},
                                  Setting{2, ParallelMode::Deterministic, true},
                                  Setting{2, ParallelMode::Opportunistic, true},
                                  Setting{1, ParallelMode::Deterministic, false, true},
                                  Setting{2, ParallelMode::Deterministic, true, true},
                                  Setting{2, ParallelMode::Opportunistic, true, true});
    CAPTURE(setting.threads, setting.mode == ParallelMode::Deterministic, setting.tree_only,
            setting.lp_points);
    std::int64_t lp_starts = 0;
    const auto solve = [&](const LpProblem& model, bool search, bool presolve) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(presolve);
        solver.setCutsEnabled(false);
        // Leaves the pre-root jump's point to improve.
        solver.setRootHeuristicThresholds(0, 0);
        solver.setRootSubMipsEnabled(false);
        solver.setSubMipRinsEnabled(false);
        solver.setNumThreads(setting.threads);
        solver.setParallelMode(setting.mode);
        solver.setGpuImproveEnabled(search);
        solver.setGpuImproveLpPointsEnabled(setting.lp_points);
        solver.setGpuImproveTestMode(setting.tree_only);
        Int points = 0;
        solver.setIncumbentObserver([&](const std::vector<Real>&, const std::string& source) {
            points += source == "gpu_search" ? 1 : 0;
        });
        solver.load(model);
        auto result = solver.solve();
        lp_starts += solver.getGpuImproveLpStarts();
        return std::pair{std::move(result), points};
    };

    std::vector<LpProblem> models;
    for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        models.push_back(mixedModel(seed));
        models.push_back(manyRowKnapsack(seed, 25, 4));
    }
    Int taken = 0;
    for (std::size_t k = 0; k < models.size(); ++k) {
        for (const bool presolve : {false, true}) {
            CAPTURE(k, presolve);
            const auto [alone, alone_points] = solve(models[k], false, presolve);
            REQUIRE(alone.status == Status::Optimal);
            CHECK(alone_points == 0);
            const auto [beside, beside_points] = solve(models[k], true, presolve);
            CHECK(beside.status == Status::Optimal);
            CHECK_THAT(beside.objective, WithinAbs(alone.objective, 1e-6));
            CHECK(heuristic_detail::isFeasiblePoint(models[k], beside.solution));
            taken += beside_points;
            UNSCOPED_INFO("model " << k << " presolve " << presolve << " nodes " << alone.nodes
                                   << " taken " << beside_points);
        }
    }
    CHECK(taken > 0);
    CHECK((lp_starts > 0) == setting.lp_points);
}

TEST_CASE("A solve with a repeatable GPU search repeats", "[heuristics][gpu][mip]") {
    const Int threads = GENERATE(1, 2);
    CAPTURE(threads);
    Int taken = 0;
    std::int64_t lp_starts = 0;
    for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        CAPTURE(seed);
        // On smaller knapsacks the tree ends after a turn or two, and whether another
        // heuristic is there first depends on the path its LPs take.
        const LpProblem model = seed == 1 ? mixedModel(seed) : manyRowKnapsack(seed, 35, 5);
        const auto solve = [&] {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setCutsEnabled(false);
            solver.setRootHeuristicThresholds(0, 0);
            solver.setRootSubMipsEnabled(false);
            solver.setSubMipRinsEnabled(false);
            solver.setNumThreads(threads);
            solver.setGpuImproveEnabled(true);
            solver.setGpuImproveRepeatable(true);
            solver.setGpuImproveTestMode(false);
            std::vector<std::string> sources;
            solver.setIncumbentObserver([&](const std::vector<Real>&, const std::string& source) {
                sources.push_back(source);
            });
            solver.load(model);
            auto result = solver.solve();
            lp_starts += solver.getGpuImproveLpStarts();
            return std::pair{std::move(result), sources};
        };
        const auto [first, first_sources] = solve();
        CHECK(first.status == Status::Optimal);
        taken += static_cast<Int>(std::ranges::count(first_sources, "gpu_search"));
        for (Int repeat = 0; repeat < 3; ++repeat) {
            const auto [again, sources] = solve();
            CHECK(again.nodes == first.nodes);
            CHECK(again.lp_iterations == first.lp_iterations);
            CHECK(again.work_units == first.work_units);
            CHECK(again.objective == first.objective);
            CHECK(again.solution == first.solution);
            CHECK(sources == first_sources);
        }
    }
    CHECK(taken > 0);
    CHECK(lp_starts > 0);
}
