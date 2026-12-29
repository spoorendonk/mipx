// The GPU feasibility jump (#1104). Its kernel runs here on CPU lanes, so the gate
// tests it without a GPU. A build with MIPX_USE_METAL also runs it on the GPU and asks
// for the same bits.

#include "../src/heuristics/gpu_jump.h"
#include "mipx/lp_problem.h"
#include "mipx/presolve.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstdint>
#include <random>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using heuristic_detail::GpuJumpOptions;
using heuristic_detail::GpuJumpResult;
using heuristic_detail::JumpDevice;
using heuristic_detail::runGpuFeasibilityJump;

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
