#include "logged_output.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/objective_integrality.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

/// min obj^T x over a box, with no rows.
LpProblem boxProblem(std::vector<Real> obj, std::vector<VarType> col_type,
                     std::vector<Real> col_lower, std::vector<Real> col_upper) {
    LpProblem prob;
    prob.num_cols = static_cast<Index>(obj.size());
    prob.num_rows = 0;
    prob.sense = Sense::Minimize;
    prob.obj = std::move(obj);
    prob.col_type = std::move(col_type);
    prob.col_lower = std::move(col_lower);
    prob.col_upper = std::move(col_upper);
    prob.matrix = SparseMatrix(0, prob.num_cols, {});
    return prob;
}

LpProblem integerBox(std::vector<Real> obj) {
    const auto n = obj.size();
    return boxProblem(std::move(obj), std::vector<VarType>(n, VarType::Integer),
                      std::vector<Real>(n, 0.0), std::vector<Real>(n, 5.0));
}

/// The bounded general-integer knapsack of the objective propagation tests,
/// its objective times `scale`. With cuts off it branches a few dozen times.
LpProblem integerKnapsack(Real scale) {
    constexpr Index n = 10;
    LpProblem lp;
    lp.name = "objint_knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj = {-15.0, -14.0, -17.0, -17.0, -2.0, -17.0, -14.0, -8.0, -14.0, -13.0};
    for (Real& c : lp.obj) {
        c *= scale;
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 5.0);
    lp.col_type.assign(n, VarType::Integer);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {82.0};
    const Real w[n] = {5.0, 5.0, 4.0, 9.0, 7.0, 5.0, 3.0, 5.0, 3.0, 1.0};
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, w[j]});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

MipResult solveKnapsack(Real scale, bool integrality, bool propagation, MipSolver& solver) {
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0.0);
    solver.setCutsEnabled(false);
    solver.setObjectiveIntegralityEnabled(integrality);
    solver.setObjectivePropagationEnabled(propagation);
    solver.load(integerKnapsack(scale));
    return solver.solve();
}

/// Vertex cover of an odd cycle of length `n`: min sum x, x_i + x_{i+1} >= 1.
/// The LP sets every x to 1/2, (n+1)/2 - 1/2 below the integer optimum, so
/// every node bound within 1 of it is pruned by the lattice and not without.
LpProblem oddCycleCover(Index n) {
    LpProblem lp;
    lp.name = "objint_odd_cycle";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, 1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Integer);
    lp.num_rows = n;
    lp.row_lower.assign(n, 1.0);
    lp.row_upper.assign(n, kInf);
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 1.0});
        trips.push_back({i, (i + 1) % n, 1.0});
    }
    lp.matrix = SparseMatrix(n, n, std::move(trips));
    return lp;
}

MipResult solveOddCycle(bool integrality, MipSolver& solver, int threads = 1) {
    solver.setVerbose(false);
    solver.setNumThreads(threads);
    solver.setGapTolerance(0.0);
    solver.setCutsEnabled(false);
    solver.setObjectiveIntegralityEnabled(integrality);
    solver.load(oddCycleCover(7));
    return solver.solve();
}

/// The odd-cycle cover as max -sum x - 0.5: optimum -4.5.
LpProblem oddCycleCoverMax(Index n) {
    LpProblem lp = oddCycleCover(n);
    lp.sense = Sense::Maximize;
    for (Real& c : lp.obj) {
        c = -c;
    }
    lp.obj_offset = -0.5;
    return lp;
}

/// min y over integer x1, x2 in [0, 5] and a continuous y in [0, 20], in one
/// row: row_lower <= a y + c1 x1 + c2 x2 <= row_upper.
struct ImpliedRow {
    Real a = -1.0;
    Real c1 = 2.0;
    Real c2 = 3.0;
    Real row_lower = 0.0;
    Real row_upper = 0.0;
};

LpProblem impliedProblem(const ImpliedRow& row) {
    LpProblem lp =
        boxProblem({0.0, 0.0, 1.0}, {VarType::Integer, VarType::Integer, VarType::Continuous},
                   {0.0, 0.0, 0.0}, {5.0, 5.0, 20.0});
    lp.num_rows = 1;
    lp.row_lower = {row.row_lower};
    lp.row_upper = {row.row_upper};
    std::vector<Triplet> trips = {{0, 0, row.c1}, {0, 1, row.c2}, {0, 2, row.a}};
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

/// A makespan: min y with y >= each machine's load, whose sides are whole. So y
/// is integral in a best solution only.
LpProblem makespan(const std::vector<Real>& jobs, Index machines) {
    const auto n = static_cast<Index>(jobs.size());
    LpProblem lp;
    lp.name = "objint_makespan";
    lp.sense = Sense::Minimize;
    lp.num_cols = (n * machines) + 1;
    const Index y = n * machines;
    lp.obj.assign(lp.num_cols, 0.0);
    lp.obj[y] = 1.0;
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.col_upper[y] = kInf;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_type[y] = VarType::Continuous;
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        for (Index m = 0; m < machines; ++m) {
            trips.push_back({lp.num_rows, (j * machines) + m, 1.0});
        }
        lp.row_lower.push_back(1.0);
        lp.row_upper.push_back(1.0);
        ++lp.num_rows;
    }
    for (Index m = 0; m < machines; ++m) {
        for (Index j = 0; j < n; ++j) {
            trips.push_back({lp.num_rows, (j * machines) + m, -jobs[j]});
        }
        trips.push_back({lp.num_rows, y, 1.0});
        lp.row_lower.push_back(0.0);
        lp.row_upper.push_back(kInf);
        ++lp.num_rows;
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// Vertex covers of three separate 5-cycles at a cost of scale each: the LP
/// takes 2.5 columns of each and the optimum 3. So the LP's 7.5 is half a step
/// off the lattice and over a step below the optimum, 9, which leaves the tree
/// open. A maximization is of -scale sum x - offset.
struct FiveCycles {
    Real scale = 1.0;
    Real offset = 0.0;
    bool maximize = false;

    [[nodiscard]] Real sign() const { return maximize ? -1.0 : 1.0; }
    [[nodiscard]] Real value(Real covered) const { return sign() * ((scale * covered) + offset); }
    [[nodiscard]] LpProblem problem() const {
        LpProblem lp;
        lp.name = "objint_five_cycles";
        lp.sense = maximize ? Sense::Maximize : Sense::Minimize;
        lp.num_cols = lp.num_rows = 15;
        lp.obj.assign(lp.num_cols, sign() * scale);
        lp.obj_offset = sign() * offset;
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 1.0);
        lp.col_type.assign(lp.num_cols, VarType::Integer);
        lp.row_lower.assign(lp.num_rows, 1.0);
        lp.row_upper.assign(lp.num_rows, kInf);
        std::vector<Triplet> trips;
        for (Index i = 0; i < lp.num_rows; ++i) {
            const Index first = i - (i % 5);
            trips.push_back({i, i, 1.0});
            trips.push_back({i, first + ((i + 1) % 5), 1.0});
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
        return lp;
    }
};

/// The tree alone, so that the root LP's bound is the one a first node leaves.
void searchOnly(MipSolver& solver, bool integrality) {
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0.0);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setCliqueTableEnabled(false);
    solver.setObjectiveIntegralityEnabled(integrality);
}

}  // namespace

TEST_CASE("ObjectiveLattice: integer coefficients give their gcd", "[objint]") {
    LpProblem lp = integerBox({2.0, -4.0, 6.0});
    lp.obj_offset = 0.5;
    const ObjectiveLattice lattice = detectObjectiveLattice(lp);
    REQUIRE(lattice.detected());
    CHECK_THAT(lattice.scale, WithinAbs(2.0, 1e-12));
    CHECK_THAT(lattice.offset, WithinAbs(0.5, 1e-12));
}

TEST_CASE("ObjectiveLattice: fractional coefficients scale to a common lattice", "[objint]") {
    const ObjectiveLattice halves = detectObjectiveLattice(integerBox({0.5, 1.5, 3.0}));
    REQUIRE(halves.detected());
    CHECK_THAT(halves.scale, WithinAbs(0.5, 1e-12));

    const ObjectiveLattice thirds = detectObjectiveLattice(integerBox({1.0 / 3.0, 2.0 / 3.0}));
    REQUIRE(thirds.detected());
    CHECK_THAT(thirds.scale, WithinRel(1.0 / 3.0, 1e-12));

    // 0.3 and 0.25: denominators 10 and 4, lcm 20, gcd(6, 5) = 1.
    const ObjectiveLattice mixed = detectObjectiveLattice(integerBox({0.3, 0.25}));
    REQUIRE(mixed.detected());
    CHECK_THAT(mixed.scale, WithinRel(0.05, 1e-12));
}

TEST_CASE("ObjectiveLattice: no lattice without a rational common scale", "[objint]") {
    CHECK_FALSE(detectObjectiveLattice(integerBox({1.0, std::sqrt(2.0)})).detected());
    CHECK_FALSE(detectObjectiveLattice(integerBox({0.0, 0.0})).detected());
    // Denominators 997, 991 and 983 are each allowed; their lcm is past 1e6.
    CHECK_FALSE(
        detectObjectiveLattice(integerBox({1.0 / 997.0, 1.0 / 991.0, 1.0 / 983.0})).detected());
    // A denominator past 1000.
    CHECK_FALSE(detectObjectiveLattice(integerBox({1.0 / 1009.0})).detected());
    // Large coefficients are not snapped by a relative tolerance: with x1 + x2
    // = 1 and an offset of -1e9 these would put solutions 0.2 and 0.3 on one
    // lattice point.
    CHECK_FALSE(detectObjectiveLattice(integerBox({1e9 + 0.2, 1e9 + 0.3, 1.0})).detected());
    CHECK_FALSE(detectObjectiveLattice(integerBox({1000.0000005, 1.0})).detected());
}

TEST_CASE("ObjectiveLattice: coefficient rounding is bounded over the column ranges", "[objint]") {
    // 1 + 1e-10 is within the rational tolerance of 1.
    const Real nearly_one = 1.0 + 1e-10;
    // Over [0, 5] it strays 5e-10 from the lattice: well inside the margin.
    CHECK(detectObjectiveLattice(integerBox({nearly_one, 2.0})).detected());
    // Over [0, 1e7] it strays up to 1e-3, the whole margin.
    CHECK_FALSE(
        detectObjectiveLattice(boxProblem({nearly_one, 2.0}, {VarType::Integer, VarType::Integer},
                                          {0.0, 0.0}, {1e7, 5.0}))
            .detected());
    // Unbounded, any rounding at all rules it out; none at all does not.
    CHECK_FALSE(
        detectObjectiveLattice(boxProblem({nearly_one, 2.0}, {VarType::Integer, VarType::Integer},
                                          {0.0, 0.0}, {kInf, 5.0}))
            .detected());
    CHECK(detectObjectiveLattice(
              boxProblem({1.0, 2.0}, {VarType::Integer, VarType::Integer}, {0.0, 0.0}, {kInf, 5.0}))
              .detected());
}

TEST_CASE("ObjectiveLattice: continuous columns", "[objint]") {
    // An unfixed continuous column with a cost rules the lattice out.
    CHECK_FALSE(
        detectObjectiveLattice(
            boxProblem({1.0, 1.0}, {VarType::Integer, VarType::Continuous}, {0.0, 0.0}, {5.0, 5.0}))
            .detected());
    // One fixed by its bounds is a constant, folded into the offset.
    const ObjectiveLattice fixed = detectObjectiveLattice(
        boxProblem({1.0, 0.7}, {VarType::Integer, VarType::Continuous}, {0.0, 0.3}, {5.0, 0.3}));
    REQUIRE(fixed.detected());
    CHECK_THAT(fixed.scale, WithinAbs(1.0, 1e-12));
    CHECK_THAT(fixed.offset, WithinAbs(0.21, 1e-12));
    // A continuous column without a cost does not matter.
    CHECK(detectObjectiveLattice(boxProblem({1.0, 0.0}, {VarType::Integer, VarType::Continuous},
                                            {0.0, 0.0}, {5.0, 5.0}))
              .detected());
    // A semi-continuous one is 0 or its fixed value, so not a constant.
    CHECK_FALSE(
        detectObjectiveLattice(boxProblem({1.0, 0.7}, {VarType::Integer, VarType::SemiContinuous},
                                          {0.0, 0.3}, {5.0, 0.3}))
            .detected());
}

TEST_CASE("ObjectiveLattice: pruneBound", "[objint]") {
    const ObjectiveLattice none;
    CHECK(none.pruneBound(10.0) == 10.0 - 1e-6);

    ObjectiveLattice unit;
    unit.scale = 1.0;
    unit.offset = 0.0;
    // On the lattice: one step down, plus the margin.
    CHECK_THAT(unit.pruneBound(10.0), WithinAbs(9.001, 1e-9));
    CHECK_THAT(unit.pruneBound(-10.0), WithinAbs(-10.999, 1e-9));
    // Off it, the last lattice point below the incumbent still counts as an
    // improvement and stays below the bound.
    CHECK_THAT(unit.pruneBound(10.4), WithinAbs(10.001, 1e-9));
    // An incumbent a hair above a lattice point keeps that point too.
    CHECK(unit.pruneBound(10.0 + 1e-5) > 10.0);
    // Where the relative margin swallows the step, the standard bound.
    CHECK(unit.pruneBound(1e9) == 1e9 - 1e-6);
    CHECK(unit.pruneBound(kInf) == kInf);

    ObjectiveLattice shifted;
    shifted.scale = 0.5;
    shifted.offset = 0.21;
    CHECK_THAT(shifted.pruneBound(3.21), WithinAbs(2.7105, 1e-9));
}

TEST_CASE("ObjectiveLattice: roundUpBound", "[objint][issue1008]") {
    const ObjectiveLattice none;
    CHECK(none.roundUpBound(14.5) == 14.5);

    ObjectiveLattice unit;
    unit.scale = 1.0;
    CHECK_THAT(unit.roundUpBound(14.5), WithinAbs(15.0, 1e-9));
    CHECK_THAT(unit.roundUpBound(-14.5), WithinAbs(-14.0, 1e-9));
    CHECK_THAT(unit.roundUpBound(14.002), WithinAbs(15.0, 1e-9));
    CHECK(unit.roundUpBound(14.0) == 14.0);
    // Rounding may have put it above 14, so it stays; just below, it is 14.
    CHECK(unit.roundUpBound(14.0 + 1e-7) == 14.0 + 1e-7);
    CHECK(unit.roundUpBound(14.0 + 9e-4) == 14.0 + 9e-4);
    CHECK_THAT(unit.roundUpBound(14.0 - 1e-7), WithinAbs(14.0, 1e-12));
    // On a large objective the margin is relative, and can swallow the step.
    CHECK(unit.roundUpBound(1e6 + 0.05) == 1e6 + 0.05);
    CHECK_THAT(unit.roundUpBound(1e6 + 0.5), WithinAbs(1e6 + 1.0, 1e-6));
    CHECK(unit.roundUpBound(1e9 + 0.5) == 1e9 + 0.5);
    CHECK(unit.roundUpBound(kInf) == kInf);
    CHECK(unit.roundUpBound(-kInf) == -kInf);

    ObjectiveLattice shifted;
    shifted.scale = 0.25;
    shifted.offset = 0.21;
    CHECK_THAT(shifted.roundUpBound(3.0), WithinAbs(3.21, 1e-9));
    CHECK_THAT(shifted.roundUpBound(3.22), WithinAbs(3.46, 1e-9));
    CHECK(shifted.roundUpBound(3.21 + 1e-6) == 3.21 + 1e-6);

    // A bound that pruneBound leaves open does not reach the incumbent.
    for (const Real incumbent : {10.0, 10.4, -7.0, 123456.0}) {
        const Real open = std::nextafter(unit.pruneBound(incumbent), -kInf);
        CHECK(unit.roundUpBound(open - 1e-9) < incumbent);
    }
}

TEST_CASE("MipSolver: the final bound is rounded up to the objective's step",
          "[mip][objint][issue1008]") {
    const FiveCycles model = GENERATE(
        FiveCycles{}, FiveCycles{.maximize = true}, FiveCycles{.offset = 0.3},
        FiveCycles{.scale = 0.25, .offset = -0.3, .maximize = true}, FiveCycles{.scale = 3.0});
    const bool presolve = GENERATE(false, true);
    const bool integrality = GENERATE(true, false);
    CAPTURE(model.scale, model.offset, model.maximize, presolve, integrality);
    MipSolver solver;
    searchOnly(solver, integrality);
    solver.setPresolve(presolve);
    solver.setNodeLimit(1);
    solver.load(model.problem());
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::NodeLimit);
    REQUIRE(solver.getObjectiveLattice().detected() == integrality);
    CHECK_THAT(result.best_bound, WithinAbs(model.value(integrality ? 8.0 : 7.5), 1e-6));
    if (!result.solution.empty()) {
        const Real apart = std::abs(result.objective - result.best_bound);
        CHECK_THAT(result.gap, WithinAbs(apart / std::max(1.0, std::abs(result.objective)), 1e-9));
    }
}

TEST_CASE("MipSolver: the bound is rounded without an incumbent too", "[mip][objint][issue1008]") {
    // A cutoff at the optimum leaves no point to find, one above it a point that
    // one node does not give: either way a bound without an incumbent.
    const FiveCycles model{.offset = 0.3, .maximize = GENERATE(false, true)};
    for (const Real covered : {9.0, 8.2}) {
        CAPTURE(model.maximize, covered);
        MipSolver solver;
        searchOnly(solver, true);
        solver.setNodeLimit(1);
        solver.setObjectiveCutoff(model.value(covered));
        solver.load(model.problem());
        const MipResult result = solver.solve();
        CHECK(result.solution.empty());
        REQUIRE(result.status == Status::NodeLimit);
        // The next step, as the cutoff is past it.
        CHECK_THAT(result.best_bound, WithinAbs(model.value(8.0), 1e-6));
    }
}

TEST_CASE("MipSolver: the gap limit stops on the rounded bound", "[mip][objint][issue1008]") {
    // At the root the bound is 7.5 of 9, 17 %, and rounded 8 of 9, 11 %.
    const int threads = GENERATE(1, 2);
    const ParallelMode mode = GENERATE(ParallelMode::Deterministic, ParallelMode::Opportunistic);
    CAPTURE(threads, static_cast<int>(mode));
    const auto solve = [&](bool integrality, MipSolver& solver) {
        searchOnly(solver, integrality);
        solver.setNumThreads(threads);
        solver.setParallelMode(mode);
        solver.setGapTolerance(0.14);
        solver.load(FiveCycles{}.problem());
        return solver.solve();
    };
    MipSolver on;
    const MipResult rounded = solve(true, on);
    REQUIRE(rounded.status == Status::Optimal);
    REQUIRE_THAT(rounded.objective, WithinAbs(9.0, 1e-6));
    CHECK(rounded.gap_limit_reached);
    CHECK_THAT(rounded.best_bound, WithinAbs(8.0, 1e-6));
    CHECK_THAT(rounded.gap, WithinAbs(1.0 / 9.0, 1e-6));

    MipSolver off;
    const MipResult plain = solve(false, off);
    REQUIRE(plain.status == Status::Optimal);
    CHECK(rounded.nodes < plain.nodes);
}

TEST_CASE("MipSolver: the log's bounds are rounded as the result's is",
          "[mip][objint][issue1008]") {
    MipSolver solver;
    searchOnly(solver, true);
    solver.setVerbose(true);
    solver.setParallelMode(ParallelMode::Opportunistic);  // It logs the tree's first node.
    solver.load(FiveCycles{}.problem());
    MipResult result;
    const std::string log = test::loggedBy([&] { result = solver.solve(); });
    INFO(log);
    REQUIRE(result.status == Status::Optimal);
    // The rows after the tree's header: nodes, open, LP/n, IntInf, bound, ...
    std::size_t at = log.find("BestBound");
    REQUIRE(at != std::string::npos);
    Int rows = 0;
    while ((at = log.find('\n', at)) != std::string::npos) {
        ++at;
        int nodes = 0;
        int open = 0;
        int per_node = 0;
        char fractional[16];
        double bound = 0.0;
        if (std::sscanf(log.c_str() + at, " %*[*]%d %d %d %15s %lf", &nodes, &open, &per_node,
                        fractional, &bound) != 5 &&
            std::sscanf(log.c_str() + at, " %d %d %d %15s %lf", &nodes, &open, &per_node,
                        fractional, &bound) != 5) {
            continue;
        }
        ++rows;
        CHECK_THAT(bound, WithinAbs(std::round(bound), 1e-9));
        CHECK(bound <= result.objective + 1e-9);
    }
    CHECK(rows > 0);
}

TEST_CASE("MipSolver: objective integrality prunes at incumbent - 1 and keeps the optimum",
          "[mip][objint]") {
    MipSolver off;
    const MipResult off_result = solveOddCycle(false, off);
    REQUIRE(off_result.status == Status::Optimal);
    CHECK_FALSE(off.getObjectiveLattice().detected());

    MipSolver on;
    const MipResult on_result = solveOddCycle(true, on);
    REQUIRE(on_result.status == Status::Optimal);
    REQUIRE(on.getObjectiveLattice().detected());
    CHECK_THAT(on.getObjectiveLattice().scale, WithinAbs(1.0, 1e-12));
    CHECK_THAT(on_result.objective, WithinAbs(4.0, 1e-6));
    CHECK_THAT(off_result.objective, WithinAbs(4.0, 1e-6));
    // The tighter cutoff in use: nodes within 1 of the incumbent are pruned.
    CHECK(on_result.nodes < off_result.nodes);
}

TEST_CASE("MipSolver: objective integrality is on by default", "[mip][objint]") {
    MipSolver solver;
    CHECK(solver.getObjectiveIntegralityEnabled());
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0.0);
    solver.setCutsEnabled(false);
    solver.load(oddCycleCover(7));
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(solver.getObjectiveLattice().detected());
    CHECK_THAT(result.objective, WithinAbs(4.0, 1e-6));
}

TEST_CASE("MipSolver: objective integrality on a scaled objective and with propagation",
          "[mip][objint]") {
    MipSolver off;
    const MipResult off_result = solveKnapsack(0.5, false, true, off);
    REQUIRE(off_result.status == Status::Optimal);

    MipSolver on;
    const MipResult on_result = solveKnapsack(0.5, true, true, on);
    REQUIRE(on_result.status == Status::Optimal);
    REQUIRE(on.getObjectiveLattice().detected());
    CHECK_THAT(on.getObjectiveLattice().scale, WithinAbs(0.5, 1e-12));
    CHECK_THAT(on_result.objective, WithinAbs(off_result.objective, 1e-6));
    CHECK(on_result.nodes <= off_result.nodes);
}

TEST_CASE("MipSolver: objective integrality on a maximization with an offset", "[mip][objint]") {
    for (const bool integrality : {false, true}) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setGapTolerance(0.0);
        solver.setCutsEnabled(false);
        solver.setObjectiveIntegralityEnabled(integrality);
        solver.load(oddCycleCoverMax(7));
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(solver.getObjectiveLattice().detected() == integrality);
        CHECK_THAT(result.objective, WithinAbs(-4.5, 1e-6));
    }
}

TEST_CASE("MipSolver: objective integrality with two threads", "[mip][objint]") {
    MipSolver solver;
    const MipResult result = solveOddCycle(true, solver, 2);
    REQUIRE(result.status == Status::Optimal);
    CHECK(solver.getObjectiveLattice().detected());
    CHECK_THAT(result.objective, WithinAbs(4.0, 1e-6));
}

TEST_CASE("MipSolver: a lattice does not outlive its solve", "[mip][objint]") {
    MipSolver solver;
    REQUIRE(solveOddCycle(true, solver).status == Status::Optimal);
    REQUIRE(solver.getObjectiveLattice().detected());
    const MipResult again = solveOddCycle(false, solver);
    REQUIRE(again.status == Status::Optimal);
    CHECK_FALSE(solver.getObjectiveLattice().detected());
    CHECK_THAT(again.objective, WithinAbs(4.0, 1e-6));
}

TEST_CASE("ObjectiveLattice: a cost that is not finite means no lattice", "[objint]") {
    for (const Real bad : {std::numeric_limits<Real>::quiet_NaN(), kInf, -kInf}) {
        CHECK_FALSE(detectObjectiveLattice(integerBox({1.0, bad})).detected());
        CHECK_FALSE(
            detectObjectiveLattice(boxProblem({1.0, bad}, {VarType::Integer, VarType::Integer},
                                              {0.0, 0.0}, {5.0, 0.0}))
                .detected());
    }
}

TEST_CASE("ObjectiveLattice: a coefficient's residual is exact", "[objint]") {
    // 1e6 + 0.1 is the double nearest to its p / 10, yet about 2e-11 off it. In
    // doubles the difference reads 0; over [0, 1e7] it is more than the margin.
    const Real cost = 1e6 + 0.1;
    const auto over = [&](Real reach) {
        return detectObjectiveLattice(boxProblem({cost, 1.0}, {VarType::Integer, VarType::Integer},
                                                 {0.0, 0.0}, {reach, 5.0}))
            .detected();
    };
    REQUIRE(cost == 10000001.0 / 10.0);
    REQUIRE(std::fma(10.0, cost, -10000001.0) != 0.0);
    CHECK(over(5.0));
    CHECK_FALSE(over(1e7));
    // 8e8 + 0.1 is over 1e-9 off, so it is no p / 10 over any range.
    CHECK_FALSE(detectObjectiveLattice(boxProblem({8e8 + 0.1}, {VarType::Integer}, {0.0}, {1.0}))
                    .detected());
    // A small cost as written, over any range.
    for (const Real reach : {5.0, kInf}) {
        CHECK(detectObjectiveLattice(boxProblem({0.1, 0.3}, {VarType::Integer, VarType::Integer},
                                                {0.0, 0.0}, {reach, 5.0}))
                  .detected());
    }
}

TEST_CASE("ObjectiveLattice: a column an equation makes integral", "[objint]") {
    const LpProblem lp = impliedProblem({});
    CHECK_FALSE(detectObjectiveLattice(lp).detected());
    const ObjectiveLattice lattice = detectObjectiveLattice(lp, true);
    REQUIRE(lattice.detected());
    CHECK_THAT(lattice.scale, WithinAbs(1.0, 1e-12));
    CHECK(lattice.implied_by_equation == 1);
    CHECK(lattice.implied_at_best == 0);
    // Multiples of a coefficient other than one, and the column's own bounds
    // do not matter to an equation.
    LpProblem twos =
        impliedProblem({.a = -2.0, .c1 = 4.0, .c2 = 6.0, .row_lower = 8.0, .row_upper = 8.0});
    twos.col_upper[2] = 17.5;
    CHECK(detectObjectiveLattice(twos, true).implied_by_equation == 1);
}

TEST_CASE("ObjectiveLattice: a column integral in a best solution", "[objint]") {
    const LpProblem lp = impliedProblem({.row_lower = -kInf, .row_upper = 3.0});
    CHECK_FALSE(detectObjectiveLattice(lp).detected());
    const ObjectiveLattice lattice = detectObjectiveLattice(lp, true);
    REQUIRE(lattice.detected());
    CHECK_THAT(lattice.scale, WithinAbs(1.0, 1e-12));
    CHECK(lattice.implied_by_equation == 0);
    CHECK(lattice.implied_at_best == 1);

    // Its own bounds end its range too, so a fractional one rules it out.
    LpProblem fractional = lp;
    fractional.col_lower[2] = 0.5;
    CHECK_FALSE(detectObjectiveLattice(fractional, true).detected());
    // A best value can break a set the column is in.
    LpProblem set = lp;
    set.native_sos1 = {{0, 2}};
    CHECK_FALSE(detectObjectiveLattice(set, true).detected());
}

TEST_CASE("ObjectiveLattice: columns that only look integral", "[objint]") {
    const auto detected = [](const LpProblem& lp) {
        return detectObjectiveLattice(lp, true).detected();
    };
    for (const bool equation : {true, false}) {
        CAPTURE(equation);
        const auto problem = [&](ImpliedRow row) {
            if (!equation) {
                row.row_lower = -kInf;
            }
            return impliedProblem(row);
        };
        REQUIRE(detected(problem({})));
        // A ratio a hair from a whole number.
        CHECK_FALSE(detected(problem({.c1 = 1.0 + 1e-10})));
        CHECK_FALSE(detected(problem({.c1 = 1.5})));
        // A side between two multiples, or a hair from one.
        CHECK_FALSE(detected(problem({.row_lower = 0.5, .row_upper = 0.5})));
        CHECK_FALSE(detected(problem({.row_lower = 1e-9, .row_upper = 1e-9})));
        CHECK_FALSE(detected(
            problem({.a = -2.0, .c1 = 2.0, .c2 = 4.0, .row_lower = 3.0, .row_upper = 3.0})));
        // A small coefficient, whose row's tolerance is a wide one for y.
        CHECK_FALSE(detected(problem({.a = -0.001, .c1 = 0.001, .c2 = 0.002})));
        // Another continuous column in the row, unless it is fixed at a whole
        // number. No chain through a column that is itself only implied.
        LpProblem other = problem({});
        other.col_type[0] = VarType::Continuous;
        CHECK_FALSE(detected(other));
        other.col_lower[0] = other.col_upper[0] = 0.5;
        CHECK_FALSE(detected(other));
        other.col_lower[0] = other.col_upper[0] = 2.0;
        CHECK(detected(other));
        other.col_type[0] = VarType::SemiContinuous;
        CHECK_FALSE(detected(other));
    }
    // Two in one row: each could be moved only with the other held.
    LpProblem two = impliedProblem({.row_lower = -kInf});
    two.col_type[1] = VarType::Continuous;
    two.obj[1] = 1.0;
    CHECK_FALSE(detected(two));
}

TEST_CASE("ObjectiveLattice: an incumbent off the lattice keeps the point just below it",
          "[objint]") {
    // x1 = 2, x2 = 2 makes y = 10 the best; y = 10.4 is feasible there and off
    // the lattice. Its cutoff must leave 10, though that is less than a step
    // better.
    LpProblem lp = impliedProblem({.row_lower = -kInf});
    lp.col_lower = {2.0, 2.0, 0.0};
    const ObjectiveLattice lattice = detectObjectiveLattice(lp, true);
    REQUIRE(lattice.implied_at_best == 1);
    CHECK(lattice.pruneBound(10.4) > 10.0);
    CHECK(lattice.pruneBound(10.4) < 10.4);
    // The offset counts.
    lp.obj_offset = 0.7;
    const ObjectiveLattice shifted = detectObjectiveLattice(lp, true);
    CHECK(shifted.pruneBound(11.1) > 10.7);
    CHECK(shifted.pruneBound(10.7) < 10.0);
}

TEST_CASE("MipSolver: a cutoff off the lattice keeps an optimum under one step better",
          "[mip][objint]") {
    // Total work 21 on two machines, so y = 11 is the best.
    const LpProblem lp = makespan({5.0, 4.0, 4.0, 3.0, 3.0, 2.0}, 2);
    for (const bool presolve : {true, false}) {
        CAPTURE(presolve);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setGapTolerance(0.0);
        solver.setPresolve(presolve);
        solver.setObjectiveIntegralityEnabled(true);
        solver.setObjectiveCutoff(11.4);
        solver.load(lp);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(11.0, 1e-6));
        // The root bound of 10.5 leaves nothing below 11.
        solver.setObjectiveCutoff(11.0);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

namespace {

/// The solver without what would close these small models before their tree.
MipResult solvePlain(const LpProblem& lp, bool integrality, MipSolver& solver) {
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0.0);
    solver.setCutsEnabled(false);
    solver.setCliqueTableEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPresolve(false);
    solver.setCutoffProbing(false);
    solver.setObjectivePropagationEnabled(false);
    solver.setObjectiveIntegralityEnabled(integrality);
    solver.load(lp);
    return solver.solve();
}

}  // namespace

TEST_CASE("MipSolver: the root stops within one step of the incumbent", "[mip][objint]") {
    // LP bound 10.5, optimum 11, which the root's heuristics find.
    MipSolver off;
    const MipResult without = solvePlain(oddCycleCover(21), false, off);
    MipSolver on;
    const MipResult with = solvePlain(oddCycleCover(21), true, on);
    REQUIRE(without.status == Status::Optimal);
    REQUIRE(with.status == Status::Optimal);
    CHECK_THAT(without.objective, WithinAbs(11.0, 1e-6));
    CHECK_THAT(with.objective, WithinAbs(11.0, 1e-6));
    CHECK(without.nodes > 1);
    CHECK(with.nodes == 1);
    CHECK(on.getBranchingStats().strong_branch_probes == 0);
    CHECK(with.lp_iterations < without.lp_iterations);
}

TEST_CASE("MipSolver: reduced-cost fixing uses the objective's step", "[mip][objint]") {
    // min c x, 10 sum x >= 25 over binaries: LP bound 10 + 11 + 12 / 2 = 27,
    // optimum 33, and a reduced cost of 18 - 12 = 6 on the last three columns.
    // The gap of 6 to the optimum does not fix those; 5, to 32, does.
    LpProblem lp =
        boxProblem({10.0, 11.0, 12.0, 18.0, 18.0, 18.0}, std::vector<VarType>(6, VarType::Binary),
                   std::vector<Real>(6, 0.0), std::vector<Real>(6, 1.0));
    lp.num_rows = 1;
    lp.row_lower = {25.0};
    lp.row_upper = {kInf};
    std::vector<Triplet> trips;
    for (Index j = 0; j < 6; ++j) {
        trips.push_back({0, j, 10.0});
    }
    lp.matrix = SparseMatrix(1, 6, std::move(trips));
    const auto fixings = [&](bool integrality) {
        MipSolver solver;
        const MipResult result = solvePlain(lp, integrality, solver);
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(33.0, 1e-6));
        return solver.getRcFixingStats().root_global_fixings;
    };
    CHECK(fixings(false) == 0);
    CHECK(fixings(true) == 3);
}

TEST_CASE("MipSolver: strong-branching probes stop at the objective's step", "[mip][objint]") {
    // Random covers of 3 columns a row at unit cost, with the optimum as the
    // cutoff. The step can also end the root or fix columns there, so only the
    // trials count where both runs probe and neither fixes a column: they probe
    // the same root, and only the step stops the probe of a child within 1 of
    // the optimum.
    std::mt19937 rng(889);
    Int closed[2] = {0, 0};
    Int counted = 0;
    for (int trial = 0; trial < 40; ++trial) {
        CAPTURE(trial);
        constexpr Index n = 24;
        LpProblem lp =
            boxProblem(std::vector<Real>(n, 1.0), std::vector<VarType>(n, VarType::Binary),
                       std::vector<Real>(n, 0.0), std::vector<Real>(n, 1.0));
        lp.num_rows = 40;
        lp.row_lower.assign(lp.num_rows, 1.0);
        lp.row_upper.assign(lp.num_rows, kInf);
        std::vector<Triplet> trips;
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto first = static_cast<Index>(rng() % n);
            const auto step = static_cast<Index>(1 + (rng() % 7));
            for (Index k = 0; k < 3; ++k) {
                trips.push_back({i, (first + (k * step)) % n, 1.0});
            }
        }
        lp.matrix = SparseMatrix(lp.num_rows, n, std::move(trips));
        MipSolver reference;
        const MipResult best = solvePlain(lp, false, reference);
        REQUIRE(best.status == Status::Optimal);
        Int cutoffs[2] = {0, 0};
        bool same_root = true;
        for (const bool integrality : {false, true}) {
            MipSolver solver;
            solver.setObjectiveCutoff(best.objective);
            solver.setNodeLimit(1);
            solvePlain(lp, integrality, solver);
            const auto& fixings = solver.getRcFixingStats();
            same_root = same_root && solver.getBranchingStats().strong_branch_probes > 0 &&
                        fixings.root_global_fixings == 0 && fixings.root_global_tightenings == 0;
            cutoffs[integrality ? 1 : 0] = solver.getBranchingStats().strong_branch_cutoffs;
        }
        if (same_root) {
            ++counted;
            closed[0] += cutoffs[0];
            closed[1] += cutoffs[1];
        }
    }
    CAPTURE(counted, closed[0], closed[1]);
    CHECK(counted > 0);
    CHECK(closed[1] > closed[0]);
}

TEST_CASE("MipSolver: the step keeps the optimum of random models with implied columns",
          "[mip][objint]") {
    // Four integer columns in [0, 3] and two continuous cost columns, y1 by an
    // equation or at best and y2 at best, or neither: some rows get a half that
    // breaks the rule. The optimum is by enumeration: with the integer columns
    // held, each y is at an end of its range.
    std::mt19937 rng(999);
    const auto draw = [&](int low, int high) {
        return static_cast<Real>(std::uniform_int_distribution<int>(low, high)(rng));
    };
    constexpr Index n = 4;
    Int detected = 0;
    Int stopped = 0;
    for (int trial = 0; trial < 150; ++trial) {
        CAPTURE(trial);
        LpProblem lp;
        lp.sense = Sense::Minimize;
        lp.num_cols = n + 2;
        lp.col_type.assign(lp.num_cols, VarType::Integer);
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(lp.num_cols, 3.0);
        std::vector<Triplet> trips;
        for (Index j = 0; j < n; ++j) {
            lp.obj.push_back(draw(-6, 2));
        }
        // sum w x <= b keeps the integer columns apart from their bounds.
        lp.num_rows = 1;
        lp.row_lower = {-kInf};
        lp.row_upper = {draw(6, 14)};
        for (Index j = 0; j < n; ++j) {
            trips.push_back({0, j, draw(1, 5)});
        }
        std::vector<std::vector<std::vector<Real>>> rows(2);  // Per y: coefficients and side.
        const bool equation = trial % 3 == 0;
        for (Index y = 0; y < 2; ++y) {
            const Index col = n + y;
            lp.col_type[col] = VarType::Continuous;
            lp.col_upper[col] = kInf;
            lp.obj.push_back(draw(1, 4));
            const int count = equation && y == 0 ? 1 : 2;
            for (int r = 0; r < count; ++r) {
                // y >= g x + h, or an equality; sometimes with a half.
                std::vector<Real> row;
                for (Index j = 0; j < n; ++j) {
                    row.push_back(equation && y == 0 ? draw(0, 4) : draw(-3, 4));
                }
                row.push_back(draw(0, 2) + (draw(0, 9) == 0.0 ? 0.5 : 0.0));
                const Index i = lp.num_rows++;
                for (Index j = 0; j < n; ++j) {
                    if (row[j] != 0.0) {
                        trips.push_back({i, j, -row[j]});
                    }
                }
                trips.push_back({i, col, 1.0});
                lp.row_lower.push_back(row[n]);
                lp.row_upper.push_back(equation && y == 0 ? row[n] : kInf);
                rows[y].push_back(std::move(row));
            }
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, trips);

        Real best = kInf;
        for (int code = 0; code < 256; ++code) {
            Real x[n];
            Real weight = 0.0;
            Real value = 0.0;
            for (Index j = 0; j < n; ++j) {
                x[j] = static_cast<Real>((code >> (2 * j)) & 3);
                weight += trips[j].val * x[j];
                value += lp.obj[j] * x[j];
            }
            if (weight > lp.row_upper[0]) {
                continue;
            }
            for (Index y = 0; y < 2; ++y) {
                Real least = 0.0;
                for (const auto& row : rows[y]) {
                    Real side = row[n];
                    for (Index j = 0; j < n; ++j) {
                        side += row[j] * x[j];
                    }
                    least = std::max(least, side);
                }
                value += lp.obj[n + y] * least;
            }
            best = std::min(best, value);
        }
        REQUIRE(best < kInf);
        detected += detectObjectiveLattice(lp, true).detected() ? 1 : 0;

        for (const bool presolve : {true, false}) {
            for (const Real over : {kInf, 0.3}) {
                CAPTURE(presolve, over);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setNumThreads(1);
                solver.setGapTolerance(0.0);
                solver.setPresolve(presolve);
                solver.setObjectiveIntegralityEnabled(true);
                if (over < kInf) {
                    solver.setObjectiveCutoff(best + over);
                }
                solver.load(lp);
                const MipResult result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(best, 1e-6));
            }
            // Stopped early, the rounded bound is still one on the optimum, also
            // where a cutoff leaves nothing to find (#1008).
            for (const Int nodes : {1, 2, 4, 8}) {
                for (const Real over : {kInf, 0.3, 0.0, -0.4}) {
                    CAPTURE(presolve, nodes, over);
                    MipSolver solver;
                    searchOnly(solver, true);
                    solver.setPresolve(presolve);
                    solver.setNodeLimit(nodes);
                    solver.setObjectiveCutoff(over < kInf ? std::optional<Real>(best + over)
                                                          : std::nullopt);
                    solver.load(lp);
                    const MipResult result = solver.solve();
                    if (result.status == Status::NodeLimit) {
                        ++stopped;
                        CHECK(result.best_bound <= best + 1e-6);
                    }
                    if (!result.solution.empty()) {
                        CHECK(result.best_bound <= result.objective + 1e-6);
                        CHECK(result.objective >= best - 1e-6);
                    }
                }
            }
            // A limit can stop the search with only nodes queued that the
            // incumbent prunes, whose bounds are past it. That is a proof, so
            // the result is Optimal at no gap, also at a gap tolerance of 0.
            for (const Int nodes : {1, 2, 3, 4, 6, 8}) {
                for (const bool integrality : {true, false}) {
                    CAPTURE(presolve, nodes, integrality);
                    MipSolver solver;
                    searchOnly(solver, integrality);
                    solver.setPresolve(presolve);
                    solver.setNodeLimit(nodes);
                    solver.setNumThreads(2);
                    solver.setParallelMode(ParallelMode::Deterministic);
                    solver.load(lp);
                    const MipResult result = solver.solve();
                    if (result.solution.empty()) {
                        continue;
                    }
                    CHECK(result.best_bound <= result.objective + 1e-9);
                    CHECK((result.status == Status::Optimal) == (result.gap <= 1e-9));
                    CHECK_FALSE(result.gap_limit_reached);
                }
            }
        }
    }
    CHECK(stopped > 0);
    // Both sides of the rule came up.
    CHECK(detected > 50);
    CHECK(detected < 140);
}
