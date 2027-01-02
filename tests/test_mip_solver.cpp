#include "../src/heuristics/pre_root_feasibility_jump.h"
#include "../src/heuristics/pre_root_local_mip.h"
#include "../src/mip/conflict_ray.h"
#include "../src/mip/conflict_watches.h"
#include "../src/mip/dropped_nodes_line.h"
#include "../src/mip/subtree_history.h"
#include "cpu_clock.hpp"
#include "logged_output.h"
#include "mip_solver_conflict_access.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/presolve.h"
#include "perf/slow_root_set_cover.hpp"
#include "portable_random.h"
#include "root_cut_timeout.h"
#include "test_paths.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using mipx::test::buildSlowRootSetCover;

namespace mipx::test {
struct MipSolverRestartAccess {
    static const auto& conflictScores(const MipSolver& solver) { return solver.conflict_scores_; }
    static auto overheadBudget() { return MipSolver::OverheadBudget{}; }
    static auto repairPostsolvedPoint(const MipSolver& solver, std::span<const Real> x, Real obj,
                                      Deadline deadline, double& work_units, Int& lp_iterations,
                                      Status& status) {
        return solver.repairPostsolvedPoint(x, obj, deadline, work_units, lp_iterations, status);
    }
};
struct MipSolverRootBarrierAccess {
    static void setMaxBytes(MipSolver& solver, std::size_t bytes) {
        solver.root_barrier_max_bytes_ = bytes;
    }
};
}  // namespace mipx::test

// ---------------------------------------------------------------------------
// Helper: build a small MIP for testing
// min -x - 2y  s.t. x + y <= 4, x <= 3, y <= 3, x,y >= 0, x,y integer
// LP relaxation optimal: x=1, y=3, obj=-7
// MIP optimal: x=1, y=3, obj=-7 (same, LP solution is integral)
// ---------------------------------------------------------------------------

static LpProblem buildSimpleMip() {
    LpProblem lp;
    lp.name = "simple_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {4.0, 3.0, 3.0};
    lp.row_names = {"sum", "ub_x", "ub_y"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {2, 1, 1.0},
    };
    lp.matrix = SparseMatrix(3, 2, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: build a MIP that needs branching
// min -x - 2y  s.t. x + y <= 4.5, x,y >= 0, x,y integer
// LP optimal: x=0, y=4.5, obj=-9
// MIP optimal: x=0, y=4, obj=-8
// (With branching: need to round y down)
// ---------------------------------------------------------------------------

static LpProblem buildBranchingMip() {
    LpProblem lp;
    lp.name = "branching_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {4.5};
    lp.row_names = {"sum"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

TEST_CASE("Serial branch trace maps presolved columns and enforces the cap", "[mip][branching]") {
    LpProblem problem;
    problem.num_cols = 7;
    problem.num_rows = 6;
    problem.obj.assign(7, -1.0);
    problem.col_type.assign(7, VarType::Binary);
    problem.col_lower.assign(7, 0.0);
    problem.col_upper.assign(7, 1.0);
    problem.col_upper[0] = 0.0;
    problem.row_lower.assign(6, -kInf);
    problem.row_upper.assign(6, 1.0);
    // Two disconnected triangles with a fixed column before both.
    problem.matrix = SparseMatrix(6, 7,
                                  {{0, 1, 1.0},
                                   {0, 2, 1.0},
                                   {1, 2, 1.0},
                                   {1, 3, 1.0},
                                   {2, 3, 1.0},
                                   {2, 1, 1.0},
                                   {3, 4, 1.0},
                                   {3, 5, 1.0},
                                   {4, 5, 1.0},
                                   {4, 6, 1.0},
                                   {5, 6, 1.0},
                                   {5, 4, 1.0}});
    const bool strong = GENERATE(true, false);
    CAPTURE(strong);
    MipSolver solver;
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(strong);
    solver.setSymmetryEnabled(false);
    solver.setGapTolerance(0.0);
    // Clique merging (#741) turns each triangle into one clique row, and the
    // root LP is then integral: keep the triangles so the tree branches.
    PresolveOptions presolve = PresolveOptions::mip();
    presolve.enumeration_clique_merging = false;
    solver.setRootPresolveOptions(presolve);
    // So would the clique table's root clique cuts (#182).
    solver.setCliqueTableEnabled(false);
    solver.load(problem);
    const auto control = solver.solve();
    REQUIRE(control.status == Status::Optimal);
    CHECK_THAT(control.objective, Catch::Matchers::WithinAbs(-2.0, 1e-7));

    std::vector<SerialBranchEvent> events;
    const auto observe = [&](const SerialBranchEvent& event) { events.push_back(event); };
    solver.setSerialBranchObserver(observe, 100);
    const auto traced = solver.solve();
    CHECK(traced.status == control.status);
    CHECK(traced.solution == control.solution);
    CHECK(traced.objective == control.objective);
    CHECK(traced.best_bound == control.best_bound);
    CHECK(traced.nodes == control.nodes);
    CHECK(traced.lp_iterations == control.lp_iterations);
    CHECK(traced.work_units == control.work_units);
    REQUIRE(events.size() > 1);
    CHECK(solver.getSerialBranchEventsOmitted() == 0);
    const auto first = events.front();
    CHECK(first.depth == 0);
    REQUIRE(first.original_column);
    CHECK(*first.original_column == solver.getBranchingStats().root_branch_variable + 1);
    CHECK(first.reason ==
          (strong ? BranchDecisionReason::StrongProbe : BranchDecisionReason::Fallback));
    CHECK_FALSE(first.pre_arbitration_column);
    REQUIRE(first.winning_score);
    REQUIRE(first.competing_score);
    CHECK(*first.winning_score >= *first.competing_score);
    const auto full_count = events.size();

    events.clear();
    solver.setSerialBranchObserver(observe, 1);
    CHECK(solver.solve().nodes == control.nodes);
    REQUIRE(events.size() == 1);
    CHECK(events.front().original_column == first.original_column);
    CHECK(solver.getSerialBranchEventsOmitted() == full_count - 1);

    events.clear();
    solver.setSerialBranchObserver(observe, 0);
    CHECK(solver.solve().nodes == control.nodes);
    CHECK(events.empty());
    CHECK(solver.getSerialBranchEventsOmitted() == full_count);

    solver.setSerialBranchObserver([](const auto&) { throw std::runtime_error("branch trace"); },
                                   1);
    REQUIRE_THROWS_AS(solver.solve(), std::runtime_error);
    solver.setSerialBranchObserver({}, 0);
    const auto recovered = solver.solve();
    CHECK(recovered.status == control.status);
    CHECK(recovered.solution == control.solution);

    solver.setNumThreads(2);
    solver.setSerialBranchObserver(observe, 100);
    CHECK(solver.solve().status == Status::Optimal);
    CHECK(events.empty() == (MipSolver::searchThreads(2) > 1));
    CHECK(solver.getSerialBranchEventsOmitted() == 0);
}

TEST_CASE("Serial branch trace reports a general disjunction without a column",
          "[mip][branching]") {
    LpProblem problem;
    problem.num_cols = 2;
    problem.obj = {-1.0, -2.0};
    problem.col_type.assign(2, VarType::Continuous);
    problem.col_lower.assign(2, 0.0);
    problem.col_upper.assign(2, 1.0);
    problem.matrix = SparseMatrix(0, 2);
    problem.sos_constraints = {{LpProblem::SosConstraint::Type::Sos1, {0, 1}, {}, "set"}};
    MipSolver solver;
    solver.setVerbose(false);
    solver.setSos1NativeBranching(true);
    std::vector<SerialBranchEvent> events;
    solver.setSerialBranchObserver([&](const auto& event) { events.push_back(event); }, 1);
    solver.load(problem);
    REQUIRE(solver.solve().status == Status::Optimal);
    REQUIRE(events.size() == 1);
    CHECK(events.front().depth == 0);
    CHECK(events.front().reason == BranchDecisionReason::GeneralDisjunction);
    CHECK_FALSE(events.front().original_column);
    CHECK_FALSE(events.front().pre_arbitration_column);
    CHECK_FALSE(events.front().winning_score);
    CHECK_FALSE(events.front().competing_score);
}

TEST_CASE("Serial branch trace reports the column a conflict override replaced",
          "[mip][branching]") {
    LpProblem problem;
    problem.num_cols = 8;
    problem.num_rows = 5;
    problem.col_lower.assign(8, 0.0);
    problem.col_upper.assign(8, 1.0);
    problem.col_type.assign(8, VarType::Binary);
    problem.obj = {-11.0, -4.0, -15.0, -2.0, -7.0, -4.0, -14.0, -15.0};
    problem.row_lower = {-kInf, -9.0, -kInf, 8.0, 1.0};
    problem.row_upper = {0.0, kInf, 8.0, kInf, kInf};
    constexpr std::array rows = {
        std::array{1, 0, 4, -3, 2, 1, -5, 5}, std::array{-3, 5, -3, -2, -5, -4, -5, 5},
        std::array{-4, -1, 3, -2, 2, 4, 3, -3}, std::array{-4, 5, 1, 4, 2, 1, -1, -5},
        std::array{-5, -2, 4, -4, 3, 1, 4, -1}};
    std::vector<Triplet> triplets;
    for (Index i = 0; i < problem.num_rows; ++i) {
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (rows[i][j] != 0) {
                triplets.push_back({i, j, static_cast<Real>(rows[i][j])});
            }
        }
    }
    problem.matrix = SparseMatrix(problem.num_rows, problem.num_cols, std::move(triplets));

    MipSolver solver;
    // The tree below is this score's, not the default's (#915).
    solver.setBranchScoreMode(BranchScoreMode::LargerGain);
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setNodePropagationLoopEnabled(false);  // Its tree has no override.
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setIncumbentDive(0);  // The override needs the queue's node order.
    solver.setConflictsEnabled(true);
    solver.setGapTolerance(0.0);
    solver.setNodeLimit(256);
    std::vector<SerialBranchEvent> overrides;
    solver.setSerialBranchObserver(
        [&](const auto& event) {
            if (event.reason == BranchDecisionReason::ConflictOverride) {
                overrides.push_back(event);
            }
        },
        256);
    solver.load(problem);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-39.0, 1e-7));
    CHECK(solver.getSerialBranchEventsOmitted() == 0);
    REQUIRE_FALSE(overrides.empty());
    CHECK(overrides.size() ==
          static_cast<std::size_t>(solver.getConflictStats().branch_score_overrides));
    for (const auto& event : overrides) {
        CHECK(event.depth > 0);
        REQUIRE(event.original_column);
        REQUIRE(event.pre_arbitration_column);
        CHECK(event.original_column != event.pre_arbitration_column);
        REQUIRE(event.winning_score);
        REQUIRE(event.competing_score);
        CHECK(*event.winning_score >= *event.competing_score);
    }

    // Without the override the rule's choice stands and conflicts are still learned.
    overrides.clear();
    solver.setConflictBranchOverrideEnabled(false);
    solver.load(problem);
    const auto kept = solver.solve();
    REQUIRE(kept.status == Status::Optimal);
    CHECK_THAT(kept.objective, WithinAbs(-39.0, 1e-7));
    CHECK(overrides.empty());
    CHECK(solver.getConflictStats().branch_score_overrides == 0);
    CHECK(solver.getConflictStats().learned > 0);

    // The hybrid score has a conflict term of its own, so nothing overrides it.
    solver.setConflictBranchOverrideEnabled(true);
    solver.setBranchScoreMode(BranchScoreMode::Hybrid);
    for (const bool propagate : {false, true}) {
        solver.setPreLpPropagationEnabled(propagate);
        solver.setTreePresolveEnabled(propagate);
        solver.load(problem);
        const auto hybrid = solver.solve();
        REQUIRE(hybrid.status == Status::Optimal);
        CHECK_THAT(hybrid.objective, WithinAbs(-39.0, 1e-7));
        CHECK(overrides.empty());
        CHECK(solver.getConflictStats().branch_score_overrides == 0);
        CHECK(solver.getConflictStats().learned > 0);
    }
}

TEST_CASE("Hybrid branching learns from the tree on the side that was branched",
          "[mip][branching]") {
    // max x + z/2 with 2y = x: the LP takes x = 1, y = 1/2. Branching y up is
    // infeasible, by propagation alone, and branching it down fixes x at 0.
    LpProblem problem;
    problem.num_cols = 3;
    problem.num_rows = 1;
    problem.col_lower.assign(3, 0.0);
    problem.col_upper.assign(3, 1.0);
    problem.col_type.assign(3, VarType::Binary);
    problem.obj = {-1.0, 0.0, -0.5};
    problem.row_lower = {0.0};
    problem.row_upper = {0.0};
    problem.matrix = SparseMatrix(1, 3, std::vector<Triplet>{{0, 0, -1.0}, {0, 1, 2.0}});

    const bool propagate = GENERATE(false, true);
#ifdef MIPX_HAS_TBB
    const Int threads = GENERATE(1, 2);
#else
    const Int threads = 1;  // Two threads learn no conflicts without the parallel tree.
#endif
    CAPTURE(propagate, threads);
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);  // Else a probe closes the side first.
    solver.setCutoffProbing(false);           // It could fix y before the tree.
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setObjectivePropagationEnabled(false);
    solver.setLpObjectiveCutoffEnabled(false);
    solver.setConflictsEnabled(true);
    solver.setParallelConflicts(true);
    solver.setNumThreads(threads);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.setPreLpPropagationEnabled(propagate);
    solver.setBoundConflictLearningEnabled(false);  // It propagates before the LP as well.
    solver.setBranchScoreMode(BranchScoreMode::Hybrid);
    solver.load(problem);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-0.5, 1e-7));

    const auto& rule = solver.getBranchingRule();
    // Closed once, before its LP or by it, and never counted twice.
    CHECK(rule.cutoffs(1, true) == 1);
    CHECK(rule.cutoffs(1, false) == 0);
    CHECK(rule.downReliability(1) == 1);
    CHECK(rule.upReliability(1) == 0);
    CHECK(solver.getBranchingStats().pseudocost_tree_skipped == (propagate ? 0 : 1));
    // y = 0 fixes x.
    CHECK(rule.meanInferences(1, false).has_value() == propagate);
    CHECK(rule.meanInferences(1, false).value_or(1.0) == 1.0);
    // The conflict is y >= 1.
    CHECK(rule.conflictScore(1, true) == 1.0);
    CHECK(rule.conflictScore(1, false) == 0.0);
}

#ifdef MIPX_HAS_TBB
TEST_CASE("Hybrid branching counts a tree probe's closed side from a deterministic batch",
          "[mip][branching]") {
    // max 4a + 3.5b + x with 2a + 3b + x <= 3 and 2y = x. The root LP has only
    // b fractional. With b = 1 all else is 0. With b = 0 the LP takes x = 1 and
    // y = 1/2, so y is probed in that node alone, and y = 1 is infeasible.
    constexpr Index y = 3;
    LpProblem problem;
    problem.num_cols = 4;
    problem.num_rows = 2;
    problem.col_lower.assign(4, 0.0);
    problem.col_upper.assign(4, 1.0);
    problem.col_type.assign(4, VarType::Binary);
    problem.obj = {-4.0, -3.5, -1.0, 0.0};
    problem.row_lower = {-kInf, 0.0};
    problem.row_upper = {3.0, 0.0};
    problem.matrix = SparseMatrix(
        2, 4,
        std::vector<Triplet>{{0, 0, 2.0}, {0, 1, 3.0}, {0, 2, 1.0}, {1, 2, -1.0}, {1, y, 2.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setPreLpPropagationEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setCutoffProbing(false);
    solver.setObjectivePropagationEnabled(false);
    solver.setLpObjectiveCutoffEnabled(false);
    solver.setConflictsEnabled(false);
    solver.setNumThreads(2);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.setDeterministicBatchBranching(true);
    solver.setBranchScoreMode(BranchScoreMode::Hybrid);
    solver.load(problem);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-4.0, 1e-7));

    const auto& rule = solver.getBranchingRule();
    const auto& stats = solver.getBranchingStats();
    CHECK(stats.root_branch_variable == 1);
    // Each side of y has two samples, its probe's and its child's.
    CHECK(rule.cutoffs(y, true) == 2);
    CHECK(rule.upReliability(y) == 0);
    CHECK(rule.cutoffs(y, false) == 0);
    CHECK(rule.downReliability(y) == 2);
}
#endif

// ---------------------------------------------------------------------------
// Helper: root LP fractional but rounding can provide an incumbent.
// min -x  s.t. x <= 0.49, x >= 0, x integer
// ---------------------------------------------------------------------------

static LpProblem buildRootRoundingMip() {
    LpProblem lp;
    lp.name = "root_rounding_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Integer};
    lp.col_names = {"x"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {0.49};
    lp.row_names = {"ub"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
    };
    lp.matrix = SparseMatrix(1, 1, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: root LP fractional where plain rounding fails; FP/RENS can still
// provide a feasible incumbent.
// min -x  s.t. x <= 4.6, x >= 0, x integer
// ---------------------------------------------------------------------------

static LpProblem buildRootFractionalHeuristicMip() {
    LpProblem lp;
    lp.name = "root_fractional_heur_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {10.0};
    lp.col_type = {VarType::Integer};
    lp.col_names = {"x"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {4.6};
    lp.row_names = {"ub_x"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
    };
    lp.matrix = SparseMatrix(1, 1, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: build infeasible MIP
// x >= 5, x <= 3, x integer
// ---------------------------------------------------------------------------

static LpProblem buildInfeasibleMip() {
    LpProblem lp;
    lp.name = "infeasible_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {kInf};
    lp.col_type = {VarType::Integer};
    lp.col_names = {"x"};

    // x >= 5 AND x <= 3 via constraints.
    lp.num_rows = 2;
    lp.row_lower = {5.0, -kInf};
    lp.row_upper = {kInf, 3.0};
    lp.row_names = {"lb", "ub"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {1, 0, 1.0},
    };
    lp.matrix = SparseMatrix(2, 1, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: Knapsack MIP
// max 5x1 + 4x2 + 3x3  s.t. 2x1 + 3x2 + 2x3 <= 5, x binary
// = min -5x1 -4x2 -3x3
// Optimal: x1=1, x2=1, x3=0, obj=-9
// (LP relaxation: x1=1, x2=1, x3=0 is already integral for this problem)
// Try another: max 6x1 + 5x2 + 4x3 s.t. 3x1 + 2x2 + 2x3 <= 5, x binary
// LP optimal: x1=1, x2=1, x3=0 gives 3+2=5<=5, obj=11
//             x1=1, x2=0, x3=1 gives 3+2=5<=5, obj=10
// Opt: x1=1, x2=1, x3=0, obj=-11
// ---------------------------------------------------------------------------

static LpProblem buildKnapsackMip() {
    LpProblem lp;
    lp.name = "knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-6.0, -5.0, -4.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x1", "x2", "x3"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {5.0};
    lp.row_names = {"capacity"};

    std::vector<Triplet> trips = {
        {0, 0, 3.0},
        {0, 1, 2.0},
        {0, 2, 2.0},
    };
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: fractional nodes beyond root to exercise in-tree cut management.
// min -5x1 -4x2 -3x3  s.t. x1 + x2 + x3 <= 2.5, x integer >= 0
// ---------------------------------------------------------------------------

static LpProblem buildTreeCutMip() {
    LpProblem lp;
    lp.name = "tree_cut_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-5.0, -4.0, -3.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer, VarType::Integer};
    lp.col_names = {"x1", "x2", "x3"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {2.5};
    lp.row_names = {"cap"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {0, 2, 1.0},
    };
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: regression for presolve objective offset handling.
// min 100*x + y
// s.t. 2 <= y + z <= 100
//      x fixed at 1 (binary), 0 <= y <= 10 (integer), 0 <= z <= 10 (continuous)
// Optimal objective is 100 (x=1, y=0, z=2).
// ---------------------------------------------------------------------------

static LpProblem buildPresolveOffsetRegressionMip() {
    LpProblem lp;
    lp.name = "presolve_offset_regression";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {100.0, 1.0, 0.0};
    lp.col_lower = {1.0, 0.0, 0.0};
    lp.col_upper = {1.0, 10.0, 10.0};
    lp.col_type = {VarType::Binary, VarType::Integer, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 1;
    lp.row_lower = {2.0};
    lp.row_upper = {100.0};
    lp.row_names = {"balance"};

    std::vector<Triplet> trips = {
        {0, 1, 1.0},
        {0, 2, 1.0},
    };
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: infeasible binary model with fractional root to exercise conflict
// learning and no-good reuse in the tree.
// x + y = 1.5, x,y binary
// ---------------------------------------------------------------------------

static LpProblem buildConflictLearningMip() {
    LpProblem lp;
    lp.name = "conflict_learning_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {1.5};
    lp.row_upper = {1.5};
    lp.row_names = {"eq"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: infeasible parity-like binary model to trigger search stagnation.
// sum x_i = 2.5, x_i binary.
// ---------------------------------------------------------------------------

static LpProblem buildSearchStagnationMip() {
    constexpr Index n = 10;
    LpProblem lp;
    lp.name = "search_stagnation_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, 0.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.col_names = {"x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10"};

    lp.num_rows = 1;
    lp.row_lower = {4.5};
    lp.row_upper = {4.5};
    lp.row_names = {"eq"};

    std::vector<Triplet> trips;
    trips.reserve(n);
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, 1.0});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

static LpProblem buildSearchStagnationMipWithEscape() {
    // The parity subproblem is infeasible when escape = 0. At escape = 1,
    // four chosen binaries suffice, with objective one.
    auto lp = buildSearchStagnationMip();
    const Index escape = lp.num_cols++;
    lp.obj.push_back(1.0);
    lp.col_lower.push_back(0.0);
    lp.col_upper.push_back(1.0);
    lp.col_type.push_back(VarType::Binary);
    lp.col_names.emplace_back("escape");
    std::vector<Triplet> row;
    for (Index col = 0; col < escape; ++col) {
        row.push_back({0, col, 1.0});
    }
    row.push_back({0, escape, 0.5});
    lp.matrix = SparseMatrix(1, lp.num_cols, std::move(row));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: bounded general-integer knapsack whose reduced costs are exploitable
// once an incumbent exists, so that both root global and node-local
// reduced-cost fixing fire. Single constraint, so the true optimum is
// available from a small dynamic program (see rcKnapsackOptimum below).
// ---------------------------------------------------------------------------

static constexpr Index kRcKnapsackCols = 10;
static constexpr Real kRcKnapsackCapacity = 82.0;
static constexpr Real kRcKnapsackVarUpper = 5.0;
static constexpr Real kRcKnapsackObj[kRcKnapsackCols] = {-15.0, -14.0, -17.0, -17.0, -2.0,
                                                         -17.0, -14.0, -8.0,  -14.0, -13.0};
static constexpr Real kRcKnapsackWeight[kRcKnapsackCols] = {5.0, 5.0, 4.0, 9.0, 7.0,
                                                            5.0, 3.0, 5.0, 3.0, 1.0};

static LpProblem buildRcFixingKnapsackMip() {
    LpProblem lp;
    lp.name = "rc_fixing_knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = kRcKnapsackCols;
    lp.obj.assign(kRcKnapsackObj, kRcKnapsackObj + kRcKnapsackCols);
    lp.col_lower.assign(kRcKnapsackCols, 0.0);
    lp.col_upper.assign(kRcKnapsackCols, kRcKnapsackVarUpper);
    lp.col_type.assign(kRcKnapsackCols, VarType::Integer);

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {kRcKnapsackCapacity};
    lp.row_names = {"capacity"};

    std::vector<Triplet> trips;
    trips.reserve(kRcKnapsackCols);
    for (Index j = 0; j < kRcKnapsackCols; ++j) {
        trips.push_back({0, j, kRcKnapsackWeight[j]});
    }
    lp.matrix = SparseMatrix(1, kRcKnapsackCols, std::move(trips));
    return lp;
}

// Independent ground truth for buildRcFixingKnapsackMip: bounded knapsack DP.
static Real rcKnapsackOptimum() {
    const int cap = static_cast<int>(kRcKnapsackCapacity);
    const int mult = static_cast<int>(kRcKnapsackVarUpper);
    std::vector<Real> dp(static_cast<std::size_t>(cap) + 1, 0.0);
    for (Index j = 0; j < kRcKnapsackCols; ++j) {
        const int w = static_cast<int>(kRcKnapsackWeight[j]);
        const Real value = -kRcKnapsackObj[j];
        std::vector<Real> next = dp;
        for (int c = 0; c <= cap; ++c) {
            for (int k = 1; k <= mult; ++k) {
                const int used = k * w;
                if (used > c) {
                    break;
                }
                next[static_cast<std::size_t>(c)] =
                    std::max(next[static_cast<std::size_t>(c)],
                             dp[static_cast<std::size_t>(c - used)] + static_cast<Real>(k) * value);
            }
        }
        dp = std::move(next);
    }
    return -dp[static_cast<std::size_t>(cap)];
}

// ---------------------------------------------------------------------------
// Helper: two-constraint bounded integer program that keeps enough fractional
// variables at shallow depths for the in-tree presolve gates to open, so the
// reduced-cost pass inside the tree-presolve block is exercised too.
// ---------------------------------------------------------------------------

static LpProblem buildRcFixingTreePresolveMip() {
    constexpr Index n = 8;
    LpProblem lp;
    lp.name = "rc_fixing_tree_presolve";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj = {-17.0, -14.0, -13.0, -11.0, -9.0, -7.0, -5.0, -3.0};
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 8.0);
    lp.col_type.assign(n, VarType::Integer);

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {37.0, 29.0};
    lp.row_names = {"c1", "c2"};

    const Real a[n] = {7.0, 6.0, 6.0, 5.0, 4.0, 3.0, 3.0, 2.0};
    const Real d[n] = {3.0, 5.0, 4.0, 6.0, 2.0, 5.0, 4.0, 3.0};
    std::vector<Triplet> trips;
    trips.reserve(2 * n);
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, a[j]});
        trips.push_back({1, j, d[j]});
    }
    lp.matrix = SparseMatrix(2, n, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: symmetric binary pair so symmetry cuts should be generated/applied.
// ---------------------------------------------------------------------------

static LpProblem buildSymmetryProbeMip() {
    LpProblem lp;
    lp.name = "symmetry_probe_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x0", "x1"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.row_names = {"sum"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helpers: the two asymmetric models from issue #185. Both were reported as
// "symmetry removes the optimum", but neither has any orbit: toggling symmetry
// only shifted the work-unit budget, which changed how many root heuristics
// ran and therefore whether root reduced-cost fixing had an incumbent to work
// with. That fixing then read the LP's cached duals, which the heuristic
// portfolio had left pointing at one of its own subproblems.
// ---------------------------------------------------------------------------

// min 4x0 + 0x1 + 3x2 - 4x3 - 4x4 + 2x5 - 4
// R0: -3x0 + 5x1 - 4x2 + 2x3 + 5x4 - 2x5 <= 20
// R1: -4x0 - 5x1               + 5x3 - x5 <=  9
// Optimum by enumeration: -23 at x = (0, 1, 1, 3, 3, 1).
static LpProblem buildIssue185ModelA() {
    LpProblem lp;
    lp.name = "issue185_a";
    lp.sense = Sense::Minimize;
    lp.num_cols = 6;
    lp.obj = {4.0, 0.0, 3.0, -4.0, -4.0, 2.0};
    lp.obj_offset = -4.0;
    lp.col_lower = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 3.0, 3.0, 3.0, 1.0};
    lp.col_type = {VarType::Integer, VarType::Binary,  VarType::Integer,
                   VarType::Integer, VarType::Integer, VarType::Binary};
    lp.col_names = {"x0", "x1", "x2", "x3", "x4", "x5"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {20.0, 9.0};
    lp.row_names = {"R0", "R1"};

    std::vector<Triplet> trips = {
        {0, 0, -3.0}, {0, 1, 5.0},  {0, 2, -4.0}, {0, 3, 2.0}, {0, 4, 5.0},
        {0, 5, -2.0}, {1, 0, -4.0}, {1, 1, -5.0}, {1, 3, 5.0}, {1, 5, -1.0},
    };
    lp.matrix = SparseMatrix(2, 6, std::move(trips));
    return lp;
}

// min -16x0 + 21x1 + 14x2 + 18x3 - x4 - 8x5
// R0: 2x0 + 6x1 + x2 + 3x4 in [27, 28]
// R1: 2x0 - 3x1 + 3x4 + 2x5 <= 8
// R2: -5x0 + 8x1 + 9x2 + 5x3 + 9x4 - 5x5 <= 57
// Optimum by enumeration: -11 at x = (4, 3, 1, 0, 0, 3).
static LpProblem buildIssue185ModelB() {
    LpProblem lp;
    lp.name = "issue185_b";
    lp.sense = Sense::Minimize;
    lp.num_cols = 6;
    lp.obj = {-16.0, 21.0, 14.0, 18.0, -1.0, -8.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {4.0, 4.0, 2.0, 3.0, 2.0, 3.0};
    lp.col_type = std::vector<VarType>(6, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2", "x3", "x4", "x5"};

    lp.num_rows = 3;
    lp.row_lower = {27.0, -kInf, -kInf};
    lp.row_upper = {28.0, 8.0, 57.0};
    lp.row_names = {"R0", "R1", "R2"};

    std::vector<Triplet> trips = {
        {0, 0, 2.0},  {0, 1, 6.0}, {0, 2, 1.0}, {0, 4, 3.0},  {1, 0, 2.0},
        {1, 1, -3.0}, {1, 4, 3.0}, {1, 5, 2.0}, {2, 0, -5.0}, {2, 1, 8.0},
        {2, 2, 9.0},  {2, 3, 5.0}, {2, 4, 9.0}, {2, 5, -5.0},
    };
    lp.matrix = SparseMatrix(3, 6, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST_CASE("MipSolver: LP with no integers", "[mip]") {
    auto lp = buildSimpleMip();
    // Make it a pure LP.
    lp.col_type = {VarType::Continuous, VarType::Continuous};

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-7.0, 1e-6));
    CHECK(result.nodes == 0);
}

// #737: the root presolve of a MIP starts from PresolveOptions::mip() and
// that of a plain LP from PresolveOptions::dualSimplex(); options a caller
// sets are used as given on either. The getter returns the ones the solve uses.
TEST_CASE("MipSolver: root presolve options default by problem type", "[mip]") {
    auto lp = buildSimpleMip();
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    const auto flipped = [](PresolveOptions options) {
        options.enable_coefficient_tightening = !options.enable_coefficient_tightening;
        return options;
    };

    MipSolver mip_solver;
    CHECK(mip_solver.getRootPresolveOptions() == PresolveOptions::mip());
    mip_solver.load(buildSimpleMip());
    CHECK(mip_solver.getRootPresolveOptions() == PresolveOptions::mip());
    // Get, change one rule, set: the MIP defaults stay.
    mip_solver.setRootPresolveOptions(flipped(mip_solver.getRootPresolveOptions()));
    CHECK(mip_solver.getRootPresolveOptions() == flipped(PresolveOptions::mip()));

    MipSolver lp_solver;
    lp_solver.load(lp);
    CHECK(lp_solver.getRootPresolveOptions() == PresolveOptions::dualSimplex());
    // #846, #865: an LP gets the aggregator where the dual simplex or the
    // barrier solves the root, but not where the GPU loop may run.
    lp_solver.setRootLpPolicy(RootLpPolicy::BarrierRoot);
    CHECK(lp_solver.getRootPresolveOptions() ==
          (barrierMayUseGpu({}) ? PresolveOptions{} : PresolveOptions::barrier()));
    lp_solver.setBarrierUseGpu(false);
    CHECK(lp_solver.getRootPresolveOptions() == PresolveOptions::barrier());
    for (const auto policy : {RootLpPolicy::PdlpRoot, RootLpPolicy::ConcurrentRootExperimental}) {
        lp_solver.setRootLpPolicy(policy);
        CHECK(lp_solver.getRootPresolveOptions() == PresolveOptions{});
    }
    lp_solver.setRootLpPolicy(RootLpPolicy::DualDefault);
    // Get, change one rule, set, on an LP: the LP defaults stay.
    lp_solver.setRootPresolveOptions(flipped(lp_solver.getRootPresolveOptions()));
    CHECK(lp_solver.getRootPresolveOptions() == flipped(PresolveOptions::dualSimplex()));

    // Options set before load() are used as given on an LP too.
    MipSolver set_first;
    set_first.setRootPresolveOptions(flipped(PresolveOptions::mip()));
    set_first.load(lp);
    CHECK(set_first.getRootPresolveOptions() == flipped(PresolveOptions::mip()));
    set_first.setVerbose(false);
    CHECK(set_first.solve().status == Status::Optimal);
}

TEST_CASE("MipSolver: integral LP relaxation", "[mip]") {
    auto lp = buildSimpleMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-7.0, 1e-6));
    CHECK(result.nodes == 1);  // Root is already integral.
}

TEST_CASE("MipSolver: needs branching", "[mip]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-8.0, 1e-6));
    // With cutting planes enabled, the problem may be solved at the root
    // (cuts can close the integrality gap), so nodes >= 1.
    CHECK(result.nodes >= 1);
    REQUIRE(result.solution.size() == 2);
    // x=0, y=4 or x=4, y=0 or other combos with obj=-8.
    // Valid: any (x,y) with x+y<=4, x,y>=0, integer, -x-2y=-8
    // y=4, x=0 gives -8. y=3, x=2 gives -8.
    Real obj = -result.solution[0] - 2.0 * result.solution[1];
    CHECK_THAT(obj, WithinAbs(-8.0, 1e-6));
}

TEST_CASE("MipSolver: reliability branching collects strong-branch telemetry", "[mip][branching]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& stats = solver.getBranchingStats();
    CHECK(stats.selections >= 1);
    CHECK(stats.strong_branch_calls >= 1);
    CHECK(stats.strong_branch_probes >= 2);
    CHECK(stats.strong_branch_probe_iters >= 0);
    CHECK(stats.strong_branch_probe_work_units >= 0.0);
}

TEST_CASE("MipSolver: the tree feeds pseudocosts from solved children", "[mip][branching]") {
    // Issue #199: before, only strong-branch probes updated pseudocosts.
    auto lp = buildRcFixingKnapsackMip();

    MipSolver solver;
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(rcKnapsackOptimum(), 1e-6));
    REQUIRE(result.nodes > 5);
    const auto& stats = solver.getBranchingStats();
    CHECK(stats.pseudocost_updates_tree > 0);
    CHECK(stats.pseudocost_updates_strong > 0);
}

TEST_CASE("MipSolver: without strong branching, pseudocosts come from the tree alone",
          "[mip][branching]") {
    // Issue #199, criterion 2: no strong-branch probe runs, so every
    // pseudocost sample the search collects is a tree update.
    auto lp = buildRcFixingKnapsackMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setStrongBranchingEnabled(false);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(rcKnapsackOptimum(), 1e-6));
    const auto& stats = solver.getBranchingStats();
    CHECK(stats.strong_branch_probes == 0);
    CHECK(stats.pseudocost_updates_strong == 0);
    CHECK(stats.pseudocost_updates_tree > 0);

    // Turning it back on takes effect on the next solve.
    solver.setStrongBranchingEnabled(true);
    solver.load(lp);
    const auto again = solver.solve();
    REQUIRE(again.status == Status::Optimal);
    CHECK(solver.getBranchingStats().strong_branch_probes > 0);
}

TEST_CASE("MipSolver: tree pseudocost updates can be switched off", "[mip][branching]") {
    // Issue #199 landed on by default; the switch restores the search where
    // only strong-branch probes feed pseudocosts, for A/B benchmarking.
    auto lp = buildRcFixingKnapsackMip();
    for (const Int threads : {1, 2}) {
        INFO("threads " << threads);
        MipSolver solver;
        solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
        solver.setVerbose(false);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNumThreads(threads);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setTreePseudocostsEnabled(false);
        solver.load(lp);
        const auto result = solver.solve();

        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(rcKnapsackOptimum(), 1e-6));
        REQUIRE(result.nodes > 5);
        const auto& stats = solver.getBranchingStats();
        CHECK(stats.pseudocost_updates_tree == 0);
        CHECK(stats.pseudocost_tree_skipped == 0);
        CHECK(stats.pseudocost_updates_strong > 0);
    }
}

TEST_CASE("MipSolver: infeasible", "[mip]") {
    auto lp = buildInfeasibleMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    auto result = solver.solve();

    CHECK(result.status == Status::Infeasible);
}

TEST_CASE("MipSolver: knapsack", "[mip]") {
    auto lp = buildKnapsackMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNodeLimit(1000);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE((result.status == Status::Optimal || result.status == Status::NodeLimit));
    if (result.status == Status::Optimal) {
        CHECK_THAT(result.objective, WithinAbs(-11.0, 1e-6));
    }
}

TEST_CASE("MipSolver: node limit", "[mip]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNodeLimit(1);  // Only solve root.
    solver.load(lp);
    auto result = solver.solve();

    // With node limit 1, we process root but can't explore children.
    CHECK((result.status == Status::NodeLimit || result.status == Status::Optimal));
}

// An incumbent, when one was found, covers every row of the set cover.
static void checkSetCoverIncumbent(const LpProblem& lp, const std::vector<Real>& solution) {
    if (solution.empty()) {
        return;
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        Real activity = 0.0;
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            activity += row.values[p] * solution[row.indices[p]];
        }
        CHECK(activity >= 1.0 - 1e-6);
    }
}

// #336: the time limit holds through the root stage. The root LP of this
// model does not finish in 0.2 s, so a 0.2 s limit stops it there,
// and the solve returns TimeLimit within the stated overrun. Both are CPU
// time, so other work on the machine does not count as overrun (#1167), but how
// far the root LP gets in it depends on the machine, so [benchmark] keeps it
// out of the default suite (solver-regression label).
TEST_CASE("MipSolver: time limit stops a root LP that does not finish in time",
          "[mip][benchmark][time_limit]") {
    constexpr double kLimit = 0.2;
    constexpr double kAllowedOverrun = 0.5;

    // The barrier, alone or as a race arm, stops inside its factorization on
    // its own max_solve_seconds (#275), but the steps before its first IPM
    // iteration have no check: on the large model (~40400 standard-form rows)
    // the dense Cholesky fills an m x m matrix of ~13 GB and the sparse one's
    // ordering takes ~7 s. Those two policies get a 10x narrower model, where
    // the time goes into the factorization (#345, #346).
    const auto policy =
        GENERATE(RootLpPolicy::DualDefault, RootLpPolicy::PdlpRoot, RootLpPolicy::BarrierRoot,
                 RootLpPolicy::ConcurrentRootExperimental);
    CAPTURE(static_cast<int>(policy));
    const test::CpuClock cpu_clock;
    const bool runs_barrier =
        policy == RootLpPolicy::BarrierRoot || policy == RootLpPolicy::ConcurrentRootExperimental;
    const auto lp = buildSlowRootSetCover(400, runs_barrier ? 4000 : 40000, 8);
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setRootLpPolicy(policy);
    solver.setTimeLimit(kLimit);
    solver.load(lp);
    const auto t0 = SolveClock::now();
    const auto result = solver.solve();
    const double seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();

    CHECK(result.status == Status::TimeLimit);
    CHECK(result.nodes <= 1);
    // A bound all the same (#1022), never below zero, as every cost is positive.
    CHECK(result.best_bound >= 0.0);
    CHECK(result.best_bound <= result.objective);
    CHECK(seconds <= kLimit + kAllowedOverrun);
    CHECK(result.time_seconds <= kLimit + kAllowedOverrun);
    checkSetCoverIncumbent(lp, result.solution);
}

// #351: the time limit holds through the tree: the solver of its node and
// strong-branching LPs gets the time left, where they ran past the limit by
// their own length. A stopped node LP shows that it did. A probe the limit
// stops is not counted, and past the limit it can run for less than the overrun
// allowed here: that it stops at its solver's deadline is
// "ReliabilityBranching stops strong branching at a passed deadline".
// A root without cuts and sub-MIPs is done after about 1 s and the tree has a
// gap of 30 % left after 40 s, so the limit falls in the tree on a machine
// several times slower or faster (#1167). CPU time, but still a limit in
// seconds, so [benchmark] keeps it out of the default suite.
TEST_CASE("MipSolver: time limit stops the tree's LPs", "[mip][benchmark][time_limit]") {
    constexpr double kAllowedOverrun = 0.2;
    const auto lp = buildSlowRootSetCover(400, 40000, 8);
    const test::CpuClock cpu_clock;
    // How many node LPs the limit stopped: 1, or 0 where it fell elsewhere.
    const auto stopped = [&](double limit, bool strong_branching) {
        CAPTURE(limit, strong_branching);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setCutsEnabled(false);
        solver.setRootSubMipsEnabled(false);
        solver.setStrongBranchingEnabled(strong_branching);
        solver.setTimeLimit(limit);
        solver.load(lp);
        const auto t0 = SolveClock::now();
        const auto result = solver.solve();
        const double seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();

        CHECK(result.status == Status::TimeLimit);
        CHECK(result.nodes > 1);  // the limit fell in the tree, not the root
        CHECK(std::isfinite(result.best_bound));
        CHECK(seconds <= limit + kAllowedOverrun);
        CHECK(result.time_seconds <= limit + kAllowedOverrun);
        checkSetCoverIncumbent(lp, result.solution);
        return solver.getLpStats().nodes_dropped_time_limit;
    };
    stopped(8.0, true);
    // Without probes nine tenths of the tree's time are node LPs, so one of
    // these limits falls in one, and the LP must have stopped there.
    Int node_lps = 0;
    for (double limit = 8.0; node_lps == 0 && limit < 10.0; limit += 0.4) {
        node_lps = stopped(limit, false);
    }
    CHECK(node_lps == 1);
}

// #336, deterministic: with no time at all, every root policy, the race
// included, returns TimeLimit with no node beyond the root, and for a bound
// each column at its cheapest (#1022): zero, as every cost is positive.
TEST_CASE("MipSolver: a zero time limit stops in the root with the columns' bound",
          "[mip][time_limit]") {
    const auto policy =
        GENERATE(RootLpPolicy::DualDefault, RootLpPolicy::PdlpRoot, RootLpPolicy::BarrierRoot,
                 RootLpPolicy::ConcurrentRootExperimental);
    CAPTURE(static_cast<int>(policy));
    const auto lp = buildSlowRootSetCover(100, 1000, 4);
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setRootLpPolicy(policy);
    solver.setTimeLimit(0.0);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK(result.status == Status::TimeLimit);
    CHECK(result.nodes <= 1);
    CHECK(result.best_bound == 0.0);
    checkSetCoverIncumbent(lp, result.solution);
}

// Ten rows over 40 binaries, half of each row's weight allowed, and the gains
// close to the weights: cuts raise the root's bound slowly and never close it.
static LpProblem buildCorrelatedKnapsacks(bool maximize) {
    constexpr Index kRows = 10;
    constexpr Index kCols = 40;
    std::mt19937 rng(1212);
    const Real sign = maximize ? 1.0 : -1.0;
    LpProblem lp;
    lp.sense = maximize ? Sense::Maximize : Sense::Minimize;
    lp.num_cols = kCols;
    lp.num_rows = kRows;
    lp.obj.assign(kCols, 0.0);
    lp.col_lower.assign(kCols, 0.0);
    lp.col_upper.assign(kCols, 1.0);
    lp.col_type.assign(kCols, VarType::Binary);
    lp.col_names.resize(kCols);
    lp.row_names.resize(kRows);
    lp.row_lower.assign(kRows, -kInf);
    std::vector<Triplet> entries;
    for (Index i = 0; i < kRows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < kCols; ++j) {
            const Real weight = mipx::test::drawInt(rng, 100, 999);
            entries.push_back({i, j, weight});
            lp.obj[j] += sign * weight / kRows;
            sum += weight;
        }
        lp.row_upper.push_back(std::floor(sum / 2.0));
    }
    for (Real& gain : lp.obj) {
        gain += sign * mipx::test::drawInt(rng, 0, 99);
    }
    lp.matrix = SparseMatrix(kRows, kCols, std::move(entries));
    return lp;
}

// #1212: the time runs out in a root cut round's LP re-solve, so that the round's
// back-out has none left either. The root keeps the optimum of the round before.
TEST_CASE("MipSolver: a time limit in a root cut round keeps the bound before it",
          "[mip][cuts][time_limit]") {
    const bool maximize = GENERATE(false, true);
    CAPTURE(maximize);
    const auto lp = buildCorrelatedKnapsacks(maximize);
    const Real sign = maximize ? -1.0 : 1.0;
    const auto solve = [&](MipSolver& solver, Int rounds) {
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setObjectiveIntegralityEnabled(false);  // it rounds the bound
        solver.setConflictBenchStats(true);
        if (rounds > 0) {
            solver.setRootCutLimits({.rounds = rounds});
        } else {
            solver.setMaxCutRounds(0);
        }
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(solver.getConflictStats().root_bound_before_tree.has_value());
        return result;
    };
    Real previous = -kInf;
    for (const Int round : {0, 1, 2}) {
        CAPTURE(round);
        MipSolver full;
        full.setNodeLimit(1);
        solve(full, round);
        REQUIRE(full.getCutStats().root_rounds == round);
        const Real bound = *full.getConflictStats().root_bound_before_tree;
        // Each round gains, so the bound says which one it is from.
        REQUIRE(sign * bound > previous + 1e-3);
        previous = sign * bound;

        MipSolver stopped;
        mipx::test::MipSolverRootCutTimeoutAccess::atRound(stopped, round);
        const auto result = solve(stopped, 10);
        CHECK(result.status == Status::TimeLimit);
        CHECK(stopped.getCutStats().root_rounds == round);
        CHECK(stopped.getCutStats().root_rounds_backed_out == 1);
        // Solved without a limit, the LP before the round would be Optimal.
        CHECK(stopped.getCutStats().root_back_outs_timed_out == 1);
        CHECK_THAT(*stopped.getConflictStats().root_bound_before_tree, WithinAbs(bound, 1e-6));
        CHECK_THAT(result.best_bound, WithinAbs(bound, 1e-6));
    }
}

// #1184: no factor of the barrier fits in one byte, so the root barrier fails
// with time left. The dual simplex then solves the root, its work cap included.
TEST_CASE("MipSolver: a root barrier that fails hands the root LP to the dual simplex", "[mip]") {
    const auto lp = buildSlowRootSetCover(40, 300, 4);
    auto solve = [&](RootLpPolicy policy, std::size_t max_bytes, MipLpStats& stats) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setRootLpPolicy(policy);
        solver.setBarrierUseGpu(false);
        test::MipSolverRootBarrierAccess::setMaxBytes(solver, max_bytes);
        solver.load(lp);
        auto result = solver.solve();
        stats = solver.getLpStats();
        return result;
    };
    MipLpStats stats;
    const auto dual = solve(RootLpPolicy::DualDefault, 0, stats);
    REQUIRE(dual.status == Status::Optimal);
    solve(RootLpPolicy::BarrierRoot, 0, stats);
    CHECK(stats.root_lp_capped_work == 0);  // the barrier solved it

    const auto failed = solve(RootLpPolicy::BarrierRoot, 1, stats);
    CHECK(failed.status == Status::Optimal);
    CHECK_THAT(failed.objective, WithinAbs(dual.objective, 1e-6));
    CHECK(stats.root_lp_capped_work > 0);
    checkSetCoverIncumbent(lp, failed.solution);
}

// #1184: a raised stop flag ends the root LP with time left and without an
// optimum, which is a failed root. The jump before it has found a point.
TEST_CASE("MipSolver: a failed root LP keeps the point found before it", "[mip]") {
    const bool maximize = GENERATE(false, true);
    CAPTURE(maximize);
    const Real sign = maximize ? -1.0 : 1.0;
    auto lp = buildSlowRootSetCover(40, 300, 4);
    lp.obj_offset = sign * 3.0;
    if (maximize) {
        lp.sense = Sense::Maximize;
        for (auto& c : lp.obj) {
            c = -c;
        }
    }
    const std::atomic<bool> stop{true};
    auto options = DualSimplexOptions::mip();
    options.stop_flag = &stop;
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setLpOptions(options);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK(result.status == Status::Error);
    REQUIRE(result.solution.size() == static_cast<std::size_t>(lp.num_cols));
    checkSetCoverIncumbent(lp, result.solution);
    Real objective = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        objective += lp.obj[j] * result.solution[j];
    }
    CHECK_THAT(result.objective, WithinAbs(objective, 1e-6));
    CHECK(sign * result.best_bound <= sign * result.objective);
}

// #1022: a root LP at its work cap is solved again on an LP's defaults, and
// one that ends below the cap keeps its path to the last count.
TEST_CASE("MipSolver: a root LP work cap keeps the optimum, and the path below it", "[mip]") {
    const auto lp = buildSlowRootSetCover(40, 300, 4);
    auto solve = [&](std::uint64_t cap, MipLpStats& stats) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setRootLpWorkCap(cap);
        solver.load(lp);
        auto result = solver.solve();
        stats = solver.getLpStats();
        return result;
    };
    MipLpStats stats;
    const auto base = solve(0, stats);
    REQUIRE(base.status == Status::Optimal);
    CHECK(stats.root_lp_capped_work == 0);
    CHECK_FALSE(stats.root_lp_resolved);

    MipSolver defaults;
    CHECK(defaults.getRootLpWorkCap() == 10'000'000'000);
    defaults.setLpOptions(DualSimplexOptions::mip());
    CHECK(defaults.getRootLpWorkCap() == 0);
    defaults.setRootLpWorkCap(7);
    CHECK(defaults.getRootLpWorkCap() == 7);

    const auto below = solve(std::uint64_t{1} << 60, stats);
    CHECK(stats.root_lp_capped_work > 0);
    CHECK_FALSE(stats.root_lp_resolved);
    CHECK(below.status == base.status);
    CHECK(below.objective == base.objective);
    CHECK(below.nodes == base.nodes);
    CHECK(below.lp_iterations == base.lp_iterations);
    CHECK(below.work_units == base.work_units);
    CHECK(below.solution == base.solution);

    const auto at = solve(1, stats);
    CHECK(stats.root_lp_capped_work >= 1);
    CHECK(stats.root_lp_resolved);
    CHECK(at.status == Status::Optimal);
    CHECK_THAT(at.objective, WithinAbs(base.objective, 1e-6));
    checkSetCoverIncumbent(lp, at.solution);
}

// Vertex cover of a cycle of 9: every row and column folds into one, the root
// LP's optimum is 4.5 and the MIP's 5.
static LpProblem buildCycleCover() {
    constexpr Index n = 9;
    LpProblem lp;
    lp.num_cols = n;
    lp.num_rows = n;
    lp.obj.assign(n, 1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.row_lower.assign(n, 1.0);
    lp.row_upper.assign(n, kInf);
    std::vector<Triplet> entries;
    for (Index i = 0; i < n; ++i) {
        entries.push_back({i, i, 1.0});
        entries.push_back({i, (i + 1) % n, 1.0});
    }
    lp.matrix = SparseMatrix(n, n, std::move(entries));
    return lp;
}

/// Two models side by side, with nothing in common.
static LpProblem besideEachOther(const LpProblem& a, const LpProblem& b) {
    LpProblem lp;
    std::vector<Triplet> entries;
    for (const LpProblem* part : {&a, &b}) {
        for (Index i = 0; i < part->num_rows; ++i) {
            const auto row = part->matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                entries.push_back({lp.num_rows + i, lp.num_cols + row.indices[k], row.values[k]});
            }
        }
        lp.obj.insert(lp.obj.end(), part->obj.begin(), part->obj.end());
        lp.col_lower.insert(lp.col_lower.end(), part->col_lower.begin(), part->col_lower.end());
        lp.col_upper.insert(lp.col_upper.end(), part->col_upper.begin(), part->col_upper.end());
        lp.col_type.insert(lp.col_type.end(), part->col_type.begin(), part->col_type.end());
        lp.row_lower.insert(lp.row_lower.end(), part->row_lower.begin(), part->row_lower.end());
        lp.row_upper.insert(lp.row_upper.end(), part->row_upper.begin(), part->row_upper.end());
        lp.num_rows += part->num_rows;
        lp.num_cols += part->num_cols;
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

// #1112, #1116: at its work cap the root is solved folded, and the second
// solve starts from that optimum with no pivot to do.
TEST_CASE("MipSolver: a root LP folded at its work cap keeps the optimum and leaves no pivots",
          "[mip]") {
    const auto lp = buildCycleCover();
    auto solve = [&](bool folding, std::uint64_t cap, MipLpStats& stats) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setPresolve(false);
        solver.setRootLpFolding(folding);
        solver.setRootLpWorkCap(cap);
        solver.load(lp);
        const auto result = solver.solve();
        stats = solver.getLpStats();
        CHECK(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(5.0, 1e-6));
        return result;
    };
    MipLpStats stats;
    (void)solve(false, 1, stats);
    CHECK(stats.root_lp_resolved);
    CHECK_FALSE(stats.root_lp_folded_basis);
    CHECK(stats.root_lp_folded_iterations == 0);
    CHECK(stats.root_lp_second_iterations > 0);
    (void)solve(true, 1, stats);
    CHECK(stats.root_lp_resolved);
    CHECK(stats.root_lp_folded_basis);
    CHECK(stats.root_lp_folded_iterations > 0);
    CHECK(stats.root_lp_second_iterations == 0);
    CHECK(stats.root_lp_confirm_iterations == 0);
}

// #1116: a folded root LP without an optimum gives no basis, and the second
// solve still finds the verdict.
TEST_CASE("MipSolver: an infeasible root LP folded at its work cap stays infeasible", "[mip]") {
    // The cycle's cover takes 4.5 in the LP, and one more row allows 4.
    auto lp = buildCycleCover();
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            entries.push_back({i, row.indices[k], row.values[k]});
        }
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        entries.push_back({lp.num_rows, j, 1.0});
    }
    lp.row_lower.push_back(-kInf);
    lp.row_upper.push_back(4.0);
    ++lp.num_rows;
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setPresolve(false);
    solver.setRootLpFolding(true);
    solver.setRootLpWorkCap(1);
    solver.load(lp);
    CHECK(solver.solve().status == Status::Infeasible);
    const auto stats = solver.getLpStats();
    CHECK(stats.root_lp_resolved);
    CHECK(stats.root_lp_folded_iterations > 0);
    CHECK_FALSE(stats.root_lp_folded_basis);
    CHECK(stats.root_lp_second_status == Status::Infeasible);
}

// #1116: below its cap a root never folds, and keeps its path to the last count.
TEST_CASE("MipSolver: folding leaves a root LP below its work cap alone", "[mip]") {
    const auto one = buildSlowRootSetCover(40, 300, 4);
    const auto lp = besideEachOther(one, one);
    const std::uint64_t cap = GENERATE(std::uint64_t{0}, std::uint64_t{1} << 60);
    CAPTURE(cap);
    auto solve = [&](bool folding) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setPresolve(false);
        solver.setNodeLimit(20);
        solver.setRootLpFolding(folding);
        solver.setRootLpWorkCap(cap);
        solver.load(lp);
        const auto result = solver.solve();
        CHECK_FALSE(solver.getLpStats().root_lp_folded_basis);
        CHECK(solver.getLpStats().root_lp_folded_iterations == 0);
        return result;
    };
    const auto off = solve(false);
    const auto on = solve(true);
    CHECK(on.status == off.status);
    CHECK(on.objective == off.objective);
    CHECK(on.nodes == off.nodes);
    CHECK(on.lp_iterations == off.lp_iterations);
    CHECK(on.work_units == off.work_units);
    CHECK(on.solution == off.solution);
}

// #1116: folding is for a root that loses a tenth of its nonzeros, whoever
// chose the search's LP options, as the second solve drops those anyway.
TEST_CASE("MipSolver: a root LP folds only where enough merges", "[mip]") {
    const auto one = buildSlowRootSetCover(40, 300, 4);
    const auto folds = [&](const LpProblem& lp, bool options) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setRootLpFolding(true);
        if (options) {
            solver.setLpOptions(DualSimplexOptions::mip());
        }
        solver.setRootLpWorkCap(1);
        solver.load(lp);
        (void)solver.solve();
        CHECK(solver.getLpStats().root_lp_resolved);
        return solver.getLpStats().root_lp_folded_basis;
    };
    const auto twice = besideEachOther(one, one);
    CHECK(folds(twice, false));
    CHECK(folds(twice, true));
    // Only the cycle's 18 nonzeros merge, beside the set cover's.
    const auto little = besideEachOther(one, buildCycleCover());
    REQUIRE(18 < little.matrix.numNonzeros() / 10);
    CHECK_FALSE(folds(little, false));
}

// The second solve is the one an LP's defaults give, and the search's simplex
// starts from its basis: from its own, at a cap of 1, it has every pivot to do.
TEST_CASE("MipSolver: a root LP at its work cap takes the basis of an LP's defaults", "[mip]") {
    const auto lp = buildSlowRootSetCover(40, 300, 4);
    auto alone = [&](DualSimplexOptions options) {
        options.final_primal_tolerance = 0.0;
        DualSimplexSolver solver;
        solver.setOptions(options);
        solver.load(lp);
        solver.setVerbose(false);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return result.iterations;
    };
    const Int by_defaults = alone(DualSimplexOptions{});
    REQUIRE(by_defaults != alone(DualSimplexOptions::mip()));

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setPresolve(false);
    solver.setNodeLimit(1);
    solver.setRootLpWorkCap(1);
    solver.load(lp);
    solver.solve();
    const auto& stats = solver.getLpStats();
    CHECK(stats.root_lp_second_status == Status::Optimal);
    CHECK(stats.root_lp_second_iterations == by_defaults);
    CHECK(stats.root_lp_confirm_iterations <= by_defaults / 10);
}

// The limit falls in the second solve, and its bound is the one reported: the
// first, at a cap of 1, proved no more than the columns' bound, zero. On this
// model the second solve runs from 0.2 to 4 s of CPU time, so the limit falls in
// it on a machine three times slower or faster (#1167). Still a limit in seconds,
// so [benchmark] keeps it out of the default suite.
TEST_CASE("MipSolver: a root LP stopped after its work cap keeps the better bound",
          "[mip][benchmark][time_limit]") {
    const bool maximize = GENERATE(false, true);
    CAPTURE(maximize);
    auto lp = buildSlowRootSetCover(3200, 40000, 8);
    const Real sign = maximize ? -1.0 : 1.0;
    if (maximize) {
        lp.sense = Sense::Maximize;
        for (auto& c : lp.obj) {
            c = -c;
        }
    }
    const test::CpuClock cpu_clock;
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    // Little work before the root LP.
    solver.setPreRootFeasibilityJumpObjectiveWork(0);
    solver.setTimeLimit(1.0);
    solver.setRootLpWorkCap(1);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK(result.status == Status::TimeLimit);
    CHECK(solver.getLpStats().root_lp_resolved);
    CHECK(solver.getLpStats().root_lp_second_status == Status::TimeLimit);
    CHECK(sign * result.best_bound > 0.0);
    REQUIRE_FALSE(result.solution.empty());
    CHECK(sign * result.best_bound <= sign * result.objective);
    checkSetCoverIncumbent(lp, result.solution);
}

TEST_CASE("MipSolver: a root LP at its work cap can prove infeasibility", "[mip]") {
    // Two of three binaries in each >= row, at most one of them in all: the LP
    // needs their sum at 1.5, which no single row shows.
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.num_rows = 4;
    lp.obj = {1.0, 2.0, 3.0};
    lp.col_lower.assign(3, 0.0);
    lp.col_upper.assign(3, 1.0);
    lp.col_type.assign(3, VarType::Binary);
    lp.row_lower = {1.0, 1.0, 1.0, -kInf};
    lp.row_upper = {kInf, kInf, kInf, 1.0};
    const std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0},
                                        {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
                                        {3, 0, 1.0}, {3, 1, 1.0}, {3, 2, 1.0}};
    lp.matrix = SparseMatrix(4, 3, trips);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setPresolve(false);
    solver.setRootLpWorkCap(1);
    solver.load(lp);
    CHECK(solver.solve().status == Status::Infeasible);
    CHECK(solver.getLpStats().root_lp_resolved);
    CHECK(solver.getLpStats().root_lp_second_status == Status::Infeasible);
}

namespace {

// min obj x over one row row_lower <= a x <= row_upper, the postsolve
// repair's model in the tests below.
LpProblem buildOneRowModel(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                           std::vector<VarType> types, std::vector<Real> row, Real row_lower,
                           Real row_upper) {
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lower);
    lp.col_upper = std::move(upper);
    lp.col_type = std::move(types);
    lp.num_rows = 1;
    lp.row_lower = {row_lower};
    lp.row_upper = {row_upper};
    std::vector<Triplet> trips;
    for (Index j = 0; j < lp.num_cols; ++j) {
        trips.push_back({0, j, row[j]});
    }
    lp.matrix = SparseMatrix(1, lp.num_cols, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("MipSolver: an LP's postsolve repair stops at the deadline, a MIP's does not",
          "[mip][time_limit]") {
    // #675: an LP's repair is a cold solve of the whole model and gets the
    // time left. A MIP's finishes an incumbent already found, when the tree
    // has used the time, so it keeps no deadline (#351).
    constexpr auto C = VarType::Continuous;
    const auto passed = Deadline::after(0.0);
    REQUIRE(passed.passed());
    {
        const LpProblem lp = buildOneRowModel({1, 1}, {0, 0}, {10, 10}, {C, C}, {1, 2}, 3, kInf);
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        const std::vector<Real> x = {1.0, 0.0};  // misses the row by 2
        double work = 0.0;
        Int iterations = 0;
        auto status = Status::Optimal;
        CHECK_FALSE(test::MipSolverRestartAccess::repairPostsolvedPoint(solver, x, 1.0, passed,
                                                                        work, iterations, status)
                        .has_value());
        CHECK(status == Status::TimeLimit);
        CHECK(iterations == 0);

        const auto repaired = test::MipSolverRestartAccess::repairPostsolvedPoint(
            solver, x, 1.0, Deadline{}, work, iterations, status);
        REQUIRE(repaired.has_value());
        CHECK(status == Status::Optimal);
        CHECK(iterations > 0);
        CHECK_THAT(repaired->objective, WithinAbs(1.5, 1e-9));
    }
    {
        const LpProblem mip =
            buildOneRowModel({0, 1}, {0, 0}, {5, 10}, {VarType::Integer, C}, {1, 1}, 2.5, 2.5);
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(mip);
        const std::vector<Real> x = {1.0, 1.4};  // misses the row by 0.1
        double work = 0.0;
        Int iterations = 0;
        auto status = Status::Optimal;
        const auto repaired = test::MipSolverRestartAccess::repairPostsolvedPoint(
            solver, x, 1.4, passed, work, iterations, status);
        REQUIRE(repaired.has_value());
        CHECK(status == Status::Optimal);
        CHECK(repaired->values[0] == 1.0);
        CHECK_THAT(repaired->values[1], WithinAbs(1.5, 1e-9));
    }
    {
        // Native SOS joins the MIP rule: its repair once had a deadline too.
        LpProblem sos = buildOneRowModel({1, 2}, {0, 0}, {10, 10}, {C, C}, {1, 1}, 3, kInf);
        sos.native_sos1 = {{0, 1}};
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(sos);
        const std::vector<Real> x = {2.0, 0.0};  // misses the row by 1
        double work = 0.0;
        Int iterations = 0;
        auto status = Status::Optimal;
        const auto repaired = test::MipSolverRestartAccess::repairPostsolvedPoint(
            solver, x, 2.0, passed, work, iterations, status);
        REQUIRE(repaired.has_value());
        CHECK(status == Status::Optimal);
        CHECK_THAT(repaired->values[0], WithinAbs(3.0, 1e-9));
        CHECK(repaired->values[1] == 0.0);
    }
}

TEST_CASE("MipSolver: an LP's postsolve repair counts its iterations and stops at the time limit",
          "[mip][time_limit]") {
    // tests/data/presolve_misses_row_lp.lp (#673): presolve removes every
    // row and column, so the reduced run takes no iteration, and the
    // postsolved point misses r1. Its repair's iterations are the run's (#675).
    LpProblem lp = buildOneRowModel({-1, 0, 0}, {-kInf, 0, 0}, {kInf, 10000000000.3, 1},
                                    {VarType::Continuous, VarType::Continuous, VarType::Continuous},
                                    {1, 0, 1}, -kInf, 20000);
    lp.num_rows = 2;
    lp.row_lower = {-kInf, 1};
    lp.row_upper = {20000, 1};
    lp.matrix = SparseMatrix(2, 3, {{0, 0, 1}, {0, 2, 1}, {1, 0, -1e6}, {1, 1, 1}});
    Presolver presolver;
    REQUIRE(presolver.presolve(lp).num_cols == 0);
    const auto postsolved = presolver.postsolve({});

    MipSolver repairer;
    repairer.setVerbose(false);
    repairer.load(lp);
    double work = 0.0;
    Int repair_iterations = 0;
    auto status = Status::Optimal;
    const auto repaired = test::MipSolverRestartAccess::repairPostsolvedPoint(
        repairer, postsolved, 0.0, Deadline{}, work, repair_iterations, status);
    REQUIRE(repaired.has_value());
    REQUIRE(repair_iterations > 0);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.lp_iterations == repair_iterations);

    // With no time left the reduced run still ends Optimal (presolve has no
    // deadline here and takes no iteration), but its repair is a cold solve
    // of the LP: it stops at once, and the run reports the time limit with
    // no point and no bound. Presolve's own limits are then 0 too, and it
    // must still empty the model, or the run would stop before the repair.
    PresolveOptions no_time;
    no_time.probing_time_limit = 0.0;
    no_time.dependent_equations_time_limit = 0.0;
    Presolver timed_presolver;
    timed_presolver.setOptions(no_time);
    REQUIRE(timed_presolver.presolve(lp).num_cols == 0);
    MipSolver timed;
    timed.setVerbose(false);
    timed.setNumThreads(1);
    timed.setTimeLimit(0.0);
    timed.load(lp);
    const auto stopped = timed.solve();
    CHECK(stopped.status == Status::TimeLimit);
    CHECK(stopped.solution.empty());
    CHECK(stopped.best_bound == -kInf);
}

TEST_CASE("Subtree history aggregates completed directions through the serial queue",
          "[mip][branching]") {
    constexpr std::array<Index, 3> original_columns{2, 0, 1};
    std::array<MipBranchSubtreeStats, 3> stats{};
    SubtreeHistory history(stats, original_columns);
    NodeQueue queue;
    const auto open = [&](Int parent, Index column, bool down, Real bound) {
        BnbNode node;
        node.parent_id = parent;
        node.lp_bound = bound;
        node.branch = {.variable = column, .bound = down ? 0.0 : 1.0, .is_upper = down};
        const Int id = queue.push(node);
        history.open(id, parent, node.branch);
        return id;
    };
    const Int left = open(-1, 0, true, 0.0);
    const Int right = open(-1, 0, false, 0.0);
    REQUIRE(queue.pop().id == left);
    const Int grandchild = open(left, 1, true, 0.0);
    const Int queued_cutoff = open(left, 1, false, 9.0);
    history.processed(left, 3, true);
    CHECK(stats[2].down.closed == 0);

    const auto pruned = queue.pruneWithIds(8.0);
    REQUIRE(pruned == std::vector<Int>{queued_cutoff});
    history.pruned(queued_cutoff);
    CHECK(stats[0].up.closed == 1);
    CHECK(stats[0].up.processed_nodes == 0);
    CHECK(stats[0].up.lp_iterations == 0);
    CHECK(stats[0].up.queued_prunes == 1);
    CHECK(stats[2].down.closed == 0);

    history.recordNodeLimit();
    CHECK(stats[2].down.unfinished_at_node_limit == 1);
    CHECK(stats[2].up.unfinished_at_node_limit == 1);
    CHECK(stats[0].down.unfinished_at_node_limit == 1);
    CHECK(stats[0].up.unfinished_at_node_limit == 0);

    REQUIRE(queue.popById(grandchild));
    history.processed(grandchild, 7, true);
    CHECK(stats[0].down.closed == 1);
    CHECK(stats[0].down.processed_nodes == 1);
    CHECK(stats[0].down.lp_iterations == 7);
    CHECK(stats[2].down.closed == 1);
    CHECK(stats[2].down.processed_nodes == 2);
    CHECK(stats[2].down.lp_iterations == 10);
    CHECK(stats[2].down.queued_prunes == 1);

    REQUIRE(queue.pop().id == right);
    const Int unresolved = open(right, 2, true, 0.0);
    const Int proven = open(right, 2, false, 0.0);
    history.processed(right, 11, true);
    REQUIRE(queue.popById(unresolved));
    history.processed(unresolved, 6, false);
    CHECK(stats[1].down.unqualified == 1);
    CHECK(stats[2].up.unqualified == 0);
    REQUIRE(queue.popById(proven));
    history.processed(proven, 5, true);
    CHECK(stats[1].up.closed == 1);
    CHECK(stats[1].up.lp_iterations == 5);
    CHECK(stats[2].up.closed == 0);
    CHECK(stats[2].up.unqualified == 1);
    CHECK(stats[2].up.processed_nodes == 0);
}

TEST_CASE("MipSolver: subtree history distinguishes proof, node cap and dropped node LPs",
          "[mip][branching]") {
    const auto problem = buildBranchingMip();
    const auto configure = [&](MipSolver& solver) {
        solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(1);
        // It prunes the children before their LPs, so none is dropped (#233).
        solver.setObjectivePropagationEnabled(false);
        solver.load(problem);
    };
    MipSolver baseline;
    configure(baseline);
    const auto control = baseline.solve();
    REQUIRE(control.status == Status::Optimal);
    CHECK(baseline.getBranchSubtreeHistory().empty());

    MipSolver solver;
    configure(solver);
    solver.setBranchSubtreeHistoryEnabled(true);
    const auto result = solver.solve();
    REQUIRE(result.status == control.status);
    CHECK(result.nodes == control.nodes);
    CHECK(result.objective == control.objective);
    CHECK(result.best_bound == control.best_bound);
    CHECK(result.lp_iterations == control.lp_iterations);
    CHECK(result.work_units == control.work_units);
    CHECK(result.solution == control.solution);
    const Index root_column = solver.getBranchingStats().root_branch_variable;
    REQUIRE(root_column >= 0);
    REQUIRE(solver.getBranchSubtreeHistory().size() == static_cast<std::size_t>(problem.num_cols));
    CHECK(solver.getBranchSubtreeHistory()[root_column].down.closed == 1);
    CHECK(solver.getBranchSubtreeHistory()[root_column].up.closed == 1);

    solver.setNodeLimit(1);
    baseline.setNodeLimit(1);
    const auto capped_control = baseline.solve();
    const auto capped = solver.solve();
    REQUIRE(capped.status == Status::NodeLimit);
    CHECK(capped.status == capped_control.status);
    CHECK(capped.nodes == capped_control.nodes);
    CHECK(capped.best_bound == capped_control.best_bound);
    CHECK(capped.lp_iterations == capped_control.lp_iterations);
    CHECK(capped.work_units == capped_control.work_units);
    REQUIRE(solver.getBranchingStats().root_branch_variable == root_column);
    const auto pending = solver.getBranchSubtreeHistory()[root_column];
    CHECK(pending.down.unfinished_at_node_limit == 1);
    CHECK(pending.up.unfinished_at_node_limit == 1);
    CHECK(pending.down.closed == 0);
    CHECK(pending.up.closed == 0);

    solver.setNodeLimit(100);
    solver.setNodeLpIterationLimit(0);
    CHECK(solver.solve().status != Status::Optimal);
    REQUIRE(solver.getLpStats().nodes_dropped_no_verdict > 0);
    const auto dropped = solver.getBranchSubtreeHistory()[root_column];
    CHECK(dropped.down.unqualified == 1);
    CHECK(dropped.up.unqualified == 1);
    CHECK(dropped.down.closed == 0);
    CHECK(dropped.up.closed == 0);

    solver.setRestartsEnabled(true);
    solver.solve();
    CHECK(solver.getBranchSubtreeHistory().empty());
    solver.setRestartsEnabled(false);
    solver.setSearchProfile(SearchProfile::Aggressive);
    solver.solve();
    CHECK(solver.getBranchSubtreeHistory().empty());
    solver.setSearchProfile(SearchProfile::Default);
    solver.setConflictRestartThreshold(1);
    solver.solve();
    CHECK(solver.getBranchSubtreeHistory().empty());
}

TEST_CASE("MipSolver: a node dropped without an LP verdict leaves the search unproven",
          "[mip][issue283]") {
    // Presolve and cuts would round x + y <= 4.5 to the integral optimum at
    // the root; without them the root LP (-9) must branch to reach -8.
    // Each thread mode reaches nodes through its own caller of processNode.
    const Int threads = GENERATE(1, 2);
    const ParallelMode mode = GENERATE(ParallelMode::Deterministic, ParallelMode::Opportunistic);
    CAPTURE(threads, static_cast<int>(mode));
    auto lp = buildBranchingMip();
    auto configure = [&](MipSolver& solver) {
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(threads);
        solver.setParallelMode(mode);
        // It prunes the children before their LPs, so none is dropped (#233).
        solver.setObjectivePropagationEnabled(false);
    };

    SECTION("node LPs stopped on their iteration limit are not pruned as proven") {
        MipSolver solver;
        configure(solver);
        // No pivot allowed: every child LP, warm and then cold, ends on
        // IterLimit, so no node below the root gets a verdict.
        solver.setNodeLpIterationLimit(0);
        solver.load(lp);
        const auto result = solver.solve();

        const auto& stats = solver.getLpStats();
        REQUIRE(stats.nodes_dropped_no_verdict > 0);
        CHECK(stats.node_lp_no_verdict >= stats.nodes_dropped_no_verdict);
        CHECK(stats.node_lp_no_verdict_recovered == 0);
        // The dropped subtrees hold the optimum -8 the root bound -9 allows:
        // the result may not claim a proof, and its bound must admit them.
        CHECK(result.status != Status::Optimal);
        CHECK(result.status != Status::Infeasible);
        CHECK(result.best_bound <= -9.0 + 1e-6);
        if (!result.solution.empty()) {
            CHECK(result.objective >= -8.0 - 1e-6);
            CHECK(result.gap > 0.0);
        }
    }

    SECTION("without the limit the same search proves the optimum") {
        MipSolver solver;
        configure(solver);
        solver.load(lp);
        const auto result = solver.solve();

        CHECK(solver.getLpStats().nodes_dropped_no_verdict == 0);
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-8.0, 1e-6));
    }
}

TEST_CASE("MipSolver: the log line on dropped nodes ends on the search's bound",
          "[mip][issue998]") {
    SECTION("an open node holds the search below the dropped ones") {
        // On momentum1 the line gave only the dropped node's bound, which read
        // as a proven bound past the optimum.
        CHECK(droppedNodesLine(0, 1, 140143.0, 96253.09, 1.0) ==
              "Search incomplete: 0 node(s) dropped without an LP verdict, 1 at the time limit, "
              "the lowest at 140143; search bound 96253.09\n");
    }
    SECTION("a maximization's bounds are in its own sense") {
        CHECK(droppedNodesLine(2, 0, -90.5, -100.25, -1.0) ==
              "Search incomplete: 2 node(s) dropped without an LP verdict, 0 at the time limit, "
              "the lowest at 90.5; search bound 100.25\n");
    }
    SECTION("a solve logs its result's bound") {
        MipSolver solver;
        solver.setVerbose(true);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        // It prunes the children before their LPs, so none is dropped (#233).
        solver.setObjectivePropagationEnabled(false);
        solver.setNodeLpIterationLimit(0);
        solver.load(buildBranchingMip());
        MipResult result;
        const std::string log = mipx::test::loggedBy([&] { result = solver.solve(); });

        INFO(log);
        REQUIRE(solver.getLpStats().nodes_dropped_no_verdict > 0);
        const std::size_t line = log.find("Search incomplete: ");
        REQUIRE(line != std::string::npos);
        const std::string label = "; search bound ";
        const std::size_t at = log.find(label, line);
        REQUIRE(at != std::string::npos);
        CHECK_THAT(std::stod(log.substr(at + label.size())), WithinAbs(result.best_bound, 1e-6));
    }
}

TEST_CASE("MipSolver: the log says which solve dropped the nodes", "[mip][issue1207]") {
    SECTION("each place and status has its count") {
        const std::vector<NodeDropCount> drops{
            {NodeDropPlace::NodeLp, Status::Error, 3},
            {NodeDropPlace::NodeLp, Status::TimeLimit, 1},
            {NodeDropPlace::TreePresolveLp, Status::IterLimit, 2},
            {NodeDropPlace::CutBackOutLp, Status::Unbounded, 1},
            {NodeDropPlace::CutBackOutLp, Status::Infeasible, 1},
            {NodeDropPlace::IntegralPoint, Status::Optimal, 1},
            {NodeDropPlace::PointAboveBound, Status::Optimal, 4},
        };
        CHECK(nodeDropReasonsLine(drops) ==
              "Dropped nodes: 3 at the node LP (error), 1 at the node LP (time limit), "
              "2 at the LP after tree presolve (iteration limit), "
              "1 at the LP after backing out tree cuts (unbounded), "
              "1 at the LP after backing out tree cuts (infeasible), "
              "1 at the completion of an integral point (no acceptable solution), "
              "4 at a solution worse than the node's bound\n");
    }
    SECTION("a solve logs them, and they add up to its counts") {
        const Int threads = GENERATE(1, 2);
        CAPTURE(threads);
        MipSolver solver;
        solver.setVerbose(true);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(threads);
        // It prunes the children before their LPs, so none is dropped (#233).
        solver.setObjectivePropagationEnabled(false);
        solver.setNodeLpIterationLimit(0);
        solver.load(buildBranchingMip());
        const std::string log = mipx::test::loggedBy([&] { solver.solve(); });

        INFO(log);
        const auto& stats = solver.getLpStats();
        REQUIRE(stats.nodes_dropped_no_verdict > 0);
        Int dropped = 0;
        for (const NodeDropCount& drop : stats.node_drops) {
            CHECK(drop.place == NodeDropPlace::NodeLp);
            CHECK(drop.status == Status::IterLimit);
            dropped += drop.nodes;
        }
        CHECK(dropped == stats.nodes_dropped_no_verdict + stats.nodes_dropped_time_limit);
        CHECK(log.find("Dropped nodes: " + std::to_string(dropped) +
                       " at the node LP (iteration limit)") != std::string::npos);
    }
}

TEST_CASE("MipSolver: root heuristics provide incumbent before branching", "[mip]") {
    auto lp = buildRootRoundingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setNodeLimit(1);  // root only
    solver.load(lp);
    auto result = solver.solve();

    CHECK((result.status == Status::NodeLimit || result.status == Status::Optimal));
    REQUIRE(!result.solution.empty());
    CHECK_THAT(result.objective, WithinAbs(0.0, 1e-6));
    CHECK_THAT(result.solution[0], WithinAbs(0.0, 1e-6));
}

TEST_CASE("MipSolver: LP-based root portfolio can bootstrap incumbent", "[mip]") {
    auto lp = buildRootFractionalHeuristicMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setNodeLimit(1);  // root only
    solver.load(lp);
    auto result = solver.solve();

    CHECK((result.status == Status::NodeLimit || result.status == Status::Optimal));
    REQUIRE(!result.solution.empty());
    CHECK(result.solution[0] >= 0.0);
    CHECK(result.solution[0] <= 4.6 + 1e-6);
}

TEST_CASE("MipSolver: in-tree cut telemetry is populated", "[mip][cuts]") {
    auto lp = buildTreeCutMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(true);
    solver.setMaxCutRounds(0);  // emphasize in-tree cuts over root rounds
    solver.load(lp);
    auto result = solver.solve();

    CHECK((result.status == Status::Optimal || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
    const auto& cut_stats = solver.getCutStats();
    CHECK(cut_stats.tree_nodes_with_cuts + cut_stats.tree_nodes_skipped >= 1);
    CHECK(cut_stats.tree_rounds >= 0);
}

TEST_CASE("MipSolver: tree cut deductions stay within their node and batch",
          "[mip][cuts][domain][parallel]") {
    const bool reject = GENERATE(false, true);
    const bool cover = GENERATE(false, true);
    const bool scheduled = GENERATE(false, true);
#ifdef MIPX_HAS_TBB
    const bool parallel = GENERATE(false, true);
#else
    const bool parallel = false;
#endif
    CAPTURE(reject, cover, parallel, scheduled);
    // The two sides on s make the root optimum branch at b=1/4, y=1.
    // On b=0, the LP has y=1/2, and a cut fixes y=0, waking y+z>=1.
    // The sibling b=1 needs y=1 and z=0 to attain the optimum. The Cover
    // case uses the complementary coordinate for b and the same geometry.
    LpProblem lp;
    lp.num_cols = reject ? 6 : 4;
    lp.num_rows = reject ? 6 : 4;
    lp.obj = {cover ? -0.75 : 0.75, -1, 0.25, 100};
    lp.col_lower = {0, 0, 0, 0};
    lp.col_upper = {1, 1, 1, kInf};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous, VarType::Continuous};
    lp.row_lower = {cover ? 1 : -1.0 / 3.0, cover ? -3.0 : 1, -kInf, 1};
    lp.row_upper = {kInf, kInf, cover ? 5.0 : 1, kInf};
    const Real sign = cover ? -1 : 1;
    std::vector<Triplet> entries{{0, 0, -sign * 4.0 / 3.0}, {0, 3, 1}, {1, 0, sign * 4}, {1, 3, 1},
                                 {2, 0, -sign * 4},         {2, 1, 2}, {3, 1, 1},        {3, 2, 1}};
    if (reject) {
        // The free terms hide y>=1/4 at b=0 from interval propagation.
        // The staged bounds are contradictory when the node LP re-solves.
        lp.obj.insert(lp.obj.end(), 2, 0);
        lp.col_type.insert(lp.col_type.end(), 2, VarType::Continuous);
        lp.col_lower.insert(lp.col_lower.end(), 2, -kInf);
        lp.col_upper.insert(lp.col_upper.end(), 2, kInf);
        lp.row_lower.insert(lp.row_lower.end(), {cover ? 0 : 0.25, -kInf});
        lp.row_upper.insert(lp.row_upper.end(), {kInf, 0});
        entries.insert(
            entries.end(),
            {{4, 0, sign * 0.25}, {4, 1, 1}, {4, 4, 1}, {4, 5, -1}, {5, 4, 1}, {5, 5, -1}});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);

    MipSolver solver;
    // These make the fixings that this test counts.
    solver.setNodeCliquePropagation(false);
    solver.setNodePropagationLoopEnabled(false);
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setTreeCutsEnabled(true);
    solver.setMaxCutRounds(0);
    solver.setRootHeuristicThresholds(1, 1);
    solver.setRootFeasibilityJumpRestarts(0);
    solver.setCutoffProbing(false);
    solver.setNumThreads(parallel ? 2 : 1);
    solver.setParallelMode(ParallelMode::Deterministic);
    for (Int f = 1; f < static_cast<Int>(CutFamily::Count); ++f) {
        const auto family = static_cast<CutFamily>(f);
        solver.setCutFamilyEnabled(family,
                                   family == (cover ? CutFamily::Cover : CutFamily::Gomory));
    }
    solver.load(lp);
    if (!reject) {
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(solver.getCutStats().tree_cut_propagation.rows.visits == 0);
    }

    solver.setTreeCutPropagationEnabled(true);
    solver.setPropagationSchedulerEnabled(scheduled);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(cover ? 99.0 : 99.75, 1e-8));
    REQUIRE(result.solution.size() == static_cast<std::size_t>(lp.num_cols));
    CHECK_THAT(result.solution[0], WithinAbs(cover ? 0.0 : 1, 1e-8));
    CHECK_THAT(result.solution[1], WithinAbs(1, 1e-8));
    CHECK_THAT(result.solution[2], WithinAbs(0, 1e-8));

    const auto cuts = solver.getCutStats();
    CHECK(cuts.tree_cut_propagation.rows.visits > 0);
    const auto& scheduled_rows =
        cuts.tree_propagation_schedule
            .producers[static_cast<std::size_t>(PropagationProducer::Rows)];
    CHECK(scheduled_rows.calls == (scheduled ? cuts.tree_cut_propagation.rows.visits : 0));
    CHECK(cuts.tree_cut_propagation_resolves > 0);
    if (reject) {
        CHECK(cuts.tree_cut_propagation_backouts > 0);
        CHECK(cuts.tree_cut_propagation.rows.tightenings == 0);
        CHECK(cuts.tree_cuts_local + cuts.tree_cuts_global == 0);
    } else {
        CHECK(cuts.tree_cut_propagation_backouts == 0);
        CHECK(cuts.tree_cut_propagation.rows.tightenings >= 2);
        CHECK(cuts.tree_cuts_local + cuts.tree_cuts_global > 0);
        if (parallel) {
            CHECK(cuts.tree_cuts_global == 0);
        } else if (cover) {
            CHECK(cuts.tree_cuts_global > 0);
        }
    }
    if (parallel || scheduled) {
        const auto replay = solver.solve();
        REQUIRE(replay.status == Status::Optimal);
        CHECK(replay.objective == result.objective);
        CHECK(replay.nodes == result.nodes);
        CHECK(replay.work_units == result.work_units);
        const auto& repeated = solver.getCutStats();
        CHECK(repeated.tree_cut_propagation.rows.visits == cuts.tree_cut_propagation.rows.visits);
        CHECK(repeated.tree_cut_propagation.rows.tightenings ==
              cuts.tree_cut_propagation.rows.tightenings);
        CHECK(repeated.tree_cut_propagation_backouts == cuts.tree_cut_propagation_backouts);
        CHECK(repeated.tree_propagation_schedule.producers ==
              cuts.tree_propagation_schedule.producers);
    }
}

TEST_CASE("MipSolver: symmetry cuts are applied when presolve is off", "[mip][symmetry]") {
    auto lp = buildSymmetryProbeMip();

    MipSolver without_symmetry;
    without_symmetry.setVerbose(false);
    without_symmetry.setCutsEnabled(false);
    without_symmetry.setPresolve(false);
    without_symmetry.setSymmetryEnabled(false);
    without_symmetry.load(lp);
    const auto off = without_symmetry.solve();

    MipSolver with_symmetry;
    with_symmetry.setVerbose(false);
    with_symmetry.setCutsEnabled(false);
    with_symmetry.setPresolve(false);
    with_symmetry.setSymmetryEnabled(true);
    with_symmetry.load(lp);
    const auto on = with_symmetry.solve();

    CHECK((off.status == Status::Optimal || off.status == Status::NodeLimit ||
           off.status == Status::TimeLimit));
    CHECK((on.status == Status::Optimal || on.status == Status::NodeLimit ||
           on.status == Status::TimeLimit));
    CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-9));

    const auto& off_stats = without_symmetry.getSymmetryStats();
    CHECK(off_stats.orbits == 0);
    CHECK(off_stats.cuts_added == 0);
    CHECK_FALSE(off_stats.cuts_applied);

    const auto& on_stats = with_symmetry.getSymmetryStats();
    CHECK(on_stats.orbits == 1);
    CHECK(on_stats.cuts_added == 1);
    CHECK(on_stats.cuts_applied);
    CHECK(on_stats.detect_work_units > 0.0);
    CHECK(on_stats.cut_work_units > 0.0);
    // The symmetry steps count in the units of the rest of the work, which is
    // far below one unit here. A budget on the total work holds both (#955).
    CHECK(on.work_units < 1.0);
}

TEST_CASE("MipSolver: issue 185 model A keeps the optimum at defaults", "[mip][symmetry]") {
    const auto lp = buildIssue185ModelA();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto on = solver.solve();

    REQUIRE(on.status == Status::Optimal);
    CHECK_THAT(on.objective, WithinAbs(-23.0, 1e-6));

    MipSolver without_symmetry;
    without_symmetry.setVerbose(false);
    without_symmetry.setSymmetryEnabled(false);
    without_symmetry.load(lp);
    const auto off = without_symmetry.solve();

    REQUIRE(off.status == Status::Optimal);
    CHECK_THAT(off.objective, WithinAbs(on.objective, 1e-6));
}

TEST_CASE("MipSolver: issue 185 model B keeps the optimum at defaults", "[mip][symmetry]") {
    const auto lp = buildIssue185ModelB();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto on = solver.solve();

    REQUIRE(on.status == Status::Optimal);
    CHECK_THAT(on.objective, WithinAbs(-11.0, 1e-6));

    // The reported point must satisfy R0..R2, not just carry the right value.
    REQUIRE(on.solution.size() == 6);
    const auto activity = [&](Index row) {
        Real sum = 0.0;
        auto r = lp.matrix.row(row);
        for (Index k = 0; k < r.size(); ++k) {
            sum += r.values[k] * on.solution[static_cast<std::size_t>(r.indices[k])];
        }
        return sum;
    };
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Real act = activity(i);
        CHECK(act >= lp.row_lower[static_cast<std::size_t>(i)] - 1e-6);
        CHECK(act <= lp.row_upper[static_cast<std::size_t>(i)] + 1e-6);
    }

    MipSolver without_symmetry;
    without_symmetry.setVerbose(false);
    without_symmetry.setSymmetryEnabled(false);
    without_symmetry.load(lp);
    const auto off = without_symmetry.solve();

    REQUIRE(off.status == Status::Optimal);
    CHECK_THAT(off.objective, WithinAbs(on.objective, 1e-6));
}

TEST_CASE("MipSolver: MIPLIB gt2", "[mip][miplib]") {
    std::string path = mipx::test::testDataDir() + "/miplib/gt2.mps.gz";
    if (!std::filesystem::exists(path)) {
        SKIP("gt2.mps.gz not found (run download_miplib.sh --small)");
    }

    auto problem = readMps(path);
    REQUIRE(problem.hasIntegers());

    MipSolver solver;
    solver.setVerbose(true);
    solver.setNodeLimit(10000);
    solver.setTimeLimit(60.0);
    solver.load(problem);
    auto result = solver.solve();

    // gt2 optimal: 21166.0
    if (result.status == Status::Optimal) {
        CHECK_THAT(result.objective, WithinAbs(21166.0, 1.0));
    }
    // If not solved to optimality, at least it shouldn't crash.
    CHECK((result.status == Status::Optimal || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
}

TEST_CASE("MipSolver: work units are positive", "[mip][work_units]") {
    auto problem = buildBranchingMip();
    MipSolver solver;
    solver.setVerbose(false);
    solver.load(problem);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK(result.work_units > 0.0);
}

TEST_CASE("MipSolver: setLpOptions reaches the root and node LPs", "[mip][work_units]") {
    // kBlocks copies of min x + 2y subject to x + y >= b, b = 4.5 in the first
    // and 4 in the others: one pivot per block at the root, and only the
    // first block branches.
    constexpr Index kBlocks = 30;
    LpProblem problem;
    problem.name = "blocks";
    problem.sense = Sense::Minimize;
    problem.num_cols = 2 * kBlocks;
    problem.num_rows = kBlocks;
    problem.col_lower.assign(2 * kBlocks, 0.0);
    problem.col_upper.assign(2 * kBlocks, kInf);
    problem.col_type.assign(2 * kBlocks, VarType::Integer);
    problem.row_lower.assign(kBlocks, 4.0);
    problem.row_lower[0] = 4.5;
    problem.row_upper.assign(kBlocks, kInf);
    std::vector<Triplet> trips;
    for (Index i = 0; i < kBlocks; ++i) {
        problem.obj.push_back(1.0);
        problem.obj.push_back(2.0);
        trips.push_back({i, 2 * i, 1.0});
        trips.push_back({i, 2 * i + 1, 1.0});
    }
    problem.matrix = SparseMatrix(kBlocks, 2 * kBlocks, std::move(trips));

    // Deterministic workers only: which worker takes a node may change the
    // iterations of opportunistic ones.
    const Int threads = GENERATE(1, 2);
    CAPTURE(threads);
    // An update limit of 1 factorizes the basis after every pivot. That takes
    // the same path, as every number here is exact and pure DSE has no cost
    // fallback for the work to trigger. Every solve factorizes at its start:
    // kept updates would add work to the arm without the limit alone.
    const auto lpOptions = [](bool refactor) {
        auto options = MipSolver{}.getLpOptions();
        options.keep_start_factors = false;
        options.pricing = PricingStrategy::SteepestEdge;
        options.lu_update_limit = refactor ? 1 : 0;
        return options;
    };
    const auto solve = [&](Int node_limit, bool refactor) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setSymmetryEnabled(false);
        solver.setTreePresolveEnabled(false);
        solver.setObjectivePropagationEnabled(false);
        solver.setObjectiveIntegralityEnabled(false);
        solver.setNumThreads(threads);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setNodeLimit(node_limit);
        solver.setLpOptions(lpOptions(refactor));
        solver.load(problem);
        return solver.solve();
    };
    const auto root_plain = solve(1, false);
    const auto root_refactor = solve(1, true);
    const auto tree_plain = solve(10, false);
    const auto tree_refactor = solve(10, true);
    REQUIRE(root_plain.status == Status::NodeLimit);
    REQUIRE(root_plain.lp_iterations >= kBlocks);
    REQUIRE(tree_plain.status == Status::Optimal);
    REQUIRE(tree_plain.lp_iterations > root_plain.lp_iterations);
    CHECK(root_refactor.lp_iterations == root_plain.lp_iterations);
    CHECK(tree_refactor.lp_iterations == tree_plain.lp_iterations);
    CHECK(tree_refactor.nodes == tree_plain.nodes);

    // What the factorizations add to an iteration, from the LP on its own. The
    // MIP's LPs add as much, so none, at the root or in the tree, went without
    // the option: one of the tree's iterations alone would miss its bound.
    const auto solveLp = [&](bool refactor) {
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.setOptions(lpOptions(refactor));
        lp.load(problem);
        const auto result = lp.solve();
        REQUIRE(result.status == Status::Optimal);
        REQUIRE(result.iterations == kBlocks);
        return result.work_units;
    };
    const double per_iteration = (solveLp(true) - solveLp(false)) / kBlocks;
    REQUIRE(per_iteration > 0.0);
    const double root_extra = root_refactor.work_units - root_plain.work_units;
    const double tree_extra = tree_refactor.work_units - tree_plain.work_units;
    CAPTURE(per_iteration, root_extra, tree_extra);
    CHECK(root_extra > root_plain.lp_iterations * per_iteration);
    CHECK(tree_extra - root_extra >
          (tree_plain.lp_iterations - root_plain.lp_iterations) * per_iteration);
}

TEST_CASE("MipSolver: exact refinement default remains off and non-regressive",
          "[mip][exact_refinement]") {
    auto lp = buildBranchingMip();

    MipSolver solver_default;
    solver_default.setVerbose(false);
    solver_default.setCutsEnabled(false);
    solver_default.load(lp);
    const auto default_result = solver_default.solve();

    MipSolver solver_explicit_off;
    solver_explicit_off.setVerbose(false);
    solver_explicit_off.setCutsEnabled(false);
    solver_explicit_off.setExactRefinementMode(ExactRefinementMode::Off);
    solver_explicit_off.load(lp);
    const auto off_result = solver_explicit_off.solve();

    REQUIRE(default_result.status == Status::Optimal);
    REQUIRE(off_result.status == Status::Optimal);
    CHECK_THAT(default_result.objective, WithinAbs(off_result.objective, 1e-9));
    CHECK_THAT(default_result.work_units, WithinAbs(off_result.work_units, 1e-9));

    const auto& default_stats = solver_default.getExactRefinementStats();
    CHECK(default_stats.mode == ExactRefinementMode::Off);
    CHECK_FALSE(default_stats.triggered);
    CHECK(default_stats.evaluation_work_units == 0.0);
}

TEST_CASE("MipSolver: exact refinement forced mode is deterministic", "[mip][exact_refinement]") {
    auto lp = buildBranchingMip();

    MipSolver solver_a;
    solver_a.setVerbose(false);
    solver_a.setCutsEnabled(false);
    solver_a.setPresolve(false);
    solver_a.setExactRefinementMode(ExactRefinementMode::On);
    solver_a.setExactRefinementRationalCheck(true);
    solver_a.load(lp);
    const auto a = solver_a.solve();

    MipSolver solver_b;
    solver_b.setVerbose(false);
    solver_b.setCutsEnabled(false);
    solver_b.setPresolve(false);
    solver_b.setExactRefinementMode(ExactRefinementMode::On);
    solver_b.setExactRefinementRationalCheck(true);
    solver_b.load(lp);
    const auto b = solver_b.solve();

    REQUIRE(a.status == Status::Optimal);
    REQUIRE(b.status == Status::Optimal);
    CHECK_THAT(a.objective, WithinAbs(b.objective, 1e-9));
    CHECK_THAT(a.work_units, WithinAbs(b.work_units, 1e-9));

    const auto& sa = solver_a.getExactRefinementStats();
    const auto& sb = solver_b.getExactRefinementStats();
    CHECK(sa.mode == ExactRefinementMode::On);
    CHECK(sb.mode == ExactRefinementMode::On);
    CHECK(sa.rational_verification_enabled);
    CHECK(sb.rational_verification_enabled);
    CHECK(sa.triggered);
    CHECK(sb.triggered);
    CHECK(sa.rounds >= 1);
    CHECK(sa.evaluation_work_units > 0.0);
    CHECK_THAT(sa.evaluation_work_units, WithinAbs(sb.evaluation_work_units, 1e-9));
    CHECK(sa.resolve_calls == sb.resolve_calls);
    CHECK(sa.resolve_iterations == sb.resolve_iterations);
}

TEST_CASE("MipSolver: exact refinement auto mode triggers on unsupported rational checks",
          "[mip][exact_refinement]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setExactRefinementMode(ExactRefinementMode::Auto);
    solver.setExactRefinementRationalCheck(true);
    solver.setExactRefinementRationalScale(1.0e10);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& stats = solver.getExactRefinementStats();
    CHECK(stats.triggered);
    CHECK_FALSE(stats.rational_supported);
    CHECK_FALSE(stats.rational_certificate_passed);
    CHECK_FALSE(stats.certificate_passed);
}

TEST_CASE("MipSolver: exact refinement evaluates active root LP rows including cuts",
          "[mip][exact_refinement][cuts]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setCutsEnabled(true);
    solver.setCutEffortMode(CutEffortMode::Aggressive);
    solver.setExactRefinementMode(ExactRefinementMode::On);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& cut_stats = solver.getCutStats();
    REQUIRE(cut_stats.root_cuts_added > 0);

    const auto& stats = solver.getExactRefinementStats();
    CHECK(stats.rows_evaluated == lp.num_rows + cut_stats.root_cuts_added);
    CHECK(stats.cols_evaluated == lp.num_cols);
}

TEST_CASE("MipSolver: exact refinement off mode does not evaluate certificate rows",
          "[mip][exact_refinement][cuts]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setCutsEnabled(true);
    solver.setCutEffortMode(CutEffortMode::Aggressive);
    solver.setExactRefinementMode(ExactRefinementMode::Off);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& cut_stats = solver.getCutStats();
    REQUIRE(cut_stats.root_cuts_added > 0);

    const auto& stats = solver.getExactRefinementStats();
    CHECK(stats.mode == ExactRefinementMode::Off);
    CHECK_FALSE(stats.triggered);
    CHECK(stats.rows_evaluated == 0);
    CHECK(stats.cols_evaluated == 0);
    CHECK(stats.evaluation_work_units == 0.0);
}

TEST_CASE("MipSolver: root cut propagation carries discrete bounds across cut rounds",
          "[mip][cuts][domain]") {
    // The original rows imply no column bound by activity. The first cut
    // forces x=1, which makes z fractional in the re-solved LP. The next
    // separation then produces a bound fixing z=1 as well.
    LpProblem lp;
    lp.num_cols = 4;
    lp.obj = {1.0, 0.0, 1.0, 0.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, 1.0);
    lp.col_type.assign(4, VarType::Binary);
    lp.num_rows = 4;
    lp.row_lower = {1.0, 0.0, -0.5, 0.0};
    lp.row_upper.assign(4, kInf);
    lp.matrix = SparseMatrix(4, 4,
                             {{0, 0, 1.0},
                              {0, 1, 1.0},
                              {1, 0, 1.0},
                              {1, 1, -1.0},
                              {2, 0, -1.0},
                              {2, 2, 1.0},
                              {2, 3, 1.0},
                              {3, 2, 1.0},
                              {3, 3, -1.0}});
    DomainPropagator original_rows;
    original_rows.load(lp);
    REQUIRE(original_rows.propagate());
    CHECK(original_rows.numTightened() == 0);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setExactRefinementMode(ExactRefinementMode::On);
    // The root cut defaults before #778.
    solver.setRootCutLimits({});
    solver.setRootCutRecheck(false);
    solver.setPathCuts(false);
    solver.load(lp);

    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getCutStats().root_cut_bound_tightenings == 0);
    const Int no_propagation_rounds = solver.getCutStats().root_rounds;

    solver.setRootCutPropagationRowBudget(1);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getCutStats().root_rounds == no_propagation_rounds);
    CHECK(solver.getCutStats().root_cut_propagation_row_visits == 0);
    CHECK(solver.getCutStats().root_cut_propagation_budget_exhaustions == 0);

    solver.setRootCutPropagationEnabled(true);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(2.0, 1e-8));
        const auto& cuts = solver.getCutStats();
        CHECK(cuts.root_rounds == 1);
        CHECK(cuts.root_cut_propagation_row_visits == 1);
        CHECK(cuts.root_cut_propagation_budget_exhaustions == 1);
        CHECK(solver.getExactRefinementStats().certificate_passed);
    }

    solver.setRootCutPropagationRowBudget(0);
    solver.setMaxCutRounds(1);
    REQUIRE(solver.solve().status == Status::Optimal);
    const auto first_round_visits = solver.getCutStats().root_cut_propagation_row_visits;
    REQUIRE(first_round_visits > 1);

    solver.setMaxCutRounds(2);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(2.0, 1e-8));
        REQUIRE(result.solution.size() == 4);
        CHECK_THAT(result.solution[0], WithinAbs(1.0, 1e-8));
        CHECK_THAT(result.solution[2], WithinAbs(1.0, 1e-8));
        const auto& cuts = solver.getCutStats();
        CHECK(cuts.root_rounds == 2);
        CHECK(cuts.root_cut_bound_tightenings == 2);
        CHECK(cuts.root_cut_bound_tightenings_backed_out == 0);
        CHECK(cuts.root_cut_propagation_row_visits > first_round_visits + 1);
        CHECK(cuts.root_cut_propagation_budget_exhaustions == 0);
        const auto& certificate = solver.getExactRefinementStats();
        CHECK(certificate.rows_evaluated ==
              lp.num_rows + cuts.root_cuts_added - cuts.root_cuts_removed);
        CHECK(certificate.certificate_passed);
    }

    solver.setRootCutPropagationRowBudget(static_cast<Int>(first_round_visits) + 1);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(2.0, 1e-8));
    CHECK(solver.getCutStats().root_rounds == 2);
    CHECK(solver.getCutStats().root_cut_propagation_row_visits == first_round_visits + 1);
    CHECK(solver.getCutStats().root_cut_propagation_budget_exhaustions == 1);
}

TEST_CASE("MipSolver: a backed-out root cut batch discards its propagated bounds",
          "[mip][cuts][domain]") {
    // An installed x>=1 cut forces x=1 by propagation. The two rows with
    // free columns imply x<=0.75 jointly, which the LP detects but interval
    // propagation on either row cannot detect.
    LpProblem lp;
    lp.num_cols = 4;
    lp.obj = {1.0, 0.0, 0.0, 0.0};
    lp.col_lower = {0.0, 0.0, -kInf, -kInf};
    lp.col_upper = {1.0, 1.0, kInf, kInf};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous, VarType::Continuous};
    lp.num_rows = 4;
    lp.row_lower = {1.0, 0.0, -kInf, -kInf};
    lp.row_upper = {kInf, kInf, 0.75, 0.0};
    lp.matrix = SparseMatrix(4, 4,
                             {{0, 0, 1.0},
                              {0, 1, 1.0},
                              {1, 0, 1.0},
                              {1, 1, -1.0},
                              {2, 0, 1.0},
                              {2, 2, 1.0},
                              {2, 3, -1.0},
                              {3, 2, -1.0},
                              {3, 3, 1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setRootCutPropagationEnabled(true);
    solver.setExactRefinementMode(ExactRefinementMode::On);
    solver.load(lp);

    for (const Int budget : {0, 1}) {
        CAPTURE(budget);
        solver.setRootCutPropagationRowBudget(budget);
        REQUIRE(solver.solve().status == Status::Infeasible);
        const auto& cuts = solver.getCutStats();
        CHECK(cuts.root_rounds_backed_out == 1);
        CHECK(cuts.root_cuts_added == 0);
        CHECK(cuts.root_cut_bound_tightenings == 0);
        CHECK(cuts.root_cut_bound_tightenings_backed_out == 1);
        if (budget == 1) {
            CHECK(cuts.root_cut_propagation_row_visits == 1);
            CHECK(cuts.root_cut_propagation_budget_exhaustions == 1);
        } else {
            CHECK(cuts.root_cut_propagation_row_visits > 1);
            CHECK(cuts.root_cut_propagation_budget_exhaustions == 0);
        }
        const auto& certificate = solver.getExactRefinementStats();
        CHECK(certificate.rows_evaluated == lp.num_rows);
        CHECK(certificate.max_col_violation_before == 0.0);
        CHECK(certificate.certificate_passed);
    }
}

TEST_CASE("MipSolver: root cut clique deductions feed the next implied-bound round",
          "[mip][cuts][domain][clique]") {
    const bool reject = GENERATE(false, true);
    // The first LP has a=1, y=0.5. Cover separation from 2a+2y<=3
    // yields a+y<=1. Its clique fixes y=0 and wakes y+z>=1.
    // With z>=1 and x<=1, x+b+z<=2.5 yields x+0.5b<=1, which
    // cuts the second LP point (x,b)=(1,0.5).
    LpProblem lp;
    lp.num_cols = reject ? 8 : 5;
    lp.num_rows = reject ? 5 : 3;
    lp.col_lower = {1, 0, 0, 0, 0};
    lp.col_upper = {1, 1, 1, 1, 1};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Continuous,
                   VarType::Continuous};
    lp.obj = {0, -100, -1, -10, 0};
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {3, 2.5};
    std::vector<Triplet> entries{{0, 0, 2}, {0, 1, 2}, {1, 2, 1}, {1, 3, 1}, {1, 4, 1}};
    if (reject) {
        // These two rows jointly require y>=0.25. The free columns keep
        // interval propagation from spotting the contradiction before the LP.
        lp.col_lower.insert(lp.col_lower.end(), 2, -kInf);
        lp.col_upper.insert(lp.col_upper.end(), 2, kInf);
        lp.col_type.insert(lp.col_type.end(), 2, VarType::Continuous);
        lp.obj.insert(lp.obj.end(), 2, 0);
        lp.row_lower.insert(lp.row_lower.end(), {0.25, -kInf});
        lp.row_upper.insert(lp.row_upper.end(), {kInf, 0});
        entries.insert(entries.end(), {{2, 1, 1}, {2, 5, 1}, {2, 6, -1}, {3, 5, 1}, {3, 6, -1}});
    }
    lp.row_lower.push_back(1);
    lp.row_upper.push_back(kInf);
    entries.insert(entries.end(), {{lp.num_rows - 1, 1, 1}, {lp.num_rows - 1, 4, 1}});
    if (reject) {
        // The one-row probe of y learns !y => w from its last incident row.
        lp.col_lower.push_back(0);
        lp.col_upper.push_back(1);
        lp.col_type.push_back(VarType::Binary);
        lp.obj.push_back(0);
        lp.row_lower.push_back(1);
        lp.row_upper.push_back(kInf);
        entries.insert(entries.end(), {{lp.num_rows, 1, 1}, {lp.num_rows, 7, 1}});
        ++lp.num_rows;
    }
    // Later, unrelated rows would precede the woken model row in a LIFO
    // full sweep. The small cap must reach the woken row first.
    lp.num_rows += 3;
    lp.row_lower.insert(lp.row_lower.end(), 3, -kInf);
    lp.row_upper.insert(lp.row_upper.end(), 3, kInf);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setCliqueTableEnabled(true);
    solver.setRootCutRecheck(true);
    // The defaults before #874, which the counts below are of.
    solver.setRootCutOrthogonalSelection(false);
    solver.setRowVariableBounds(false);
    solver.setExactRefinementMode(ExactRefinementMode::On);
    if (reject) {
        solver.setSystematicProbingEnabled(true);
        solver.setSystematicProbingMaxPairs(1);
        solver.setSystematicProbingRowsPerBranch(1);
    }
    for (Int f = 1; f < static_cast<Int>(CutFamily::Count); ++f) {
        const auto family = static_cast<CutFamily>(f);
        solver.setCutFamilyEnabled(family,
                                   family == CutFamily::Cover || family == CutFamily::ImpliedBound);
    }
    const auto installed = [&](CutFamily family) {
        return solver.getRootCutFamilyStats().families[static_cast<std::size_t>(family)].installed;
    };
    solver.load(lp);
    if (!reject) {
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(installed(CutFamily::Cover) == 1);
        CHECK(installed(CutFamily::ImpliedBound) == 0);
        CHECK(solver.getCutStats().root_cut_inference.cliques.visits == 0);
    }

    solver.setRootCutInferenceEnabled(true);
    if (!reject) {
        // One inference visit goes to the appended clique. Two row visits
        // suffice to carry its fixing into the different model row.
        solver.setRootCutPropagationRowBudget(3);
        REQUIRE(solver.solve().status == Status::Optimal);
        const auto& stats = solver.getCutStats();
        CHECK(stats.root_cut_inference.cliques.visits == 1);
        CHECK(stats.root_cut_inference.cliques.tightenings == 1);
        CHECK(stats.root_cut_inference.rows.visits == 2);
        CHECK(stats.root_cut_inference.rows.tightenings == 1);
        CHECK(stats.root_cut_propagation_budget_exhaustions == 1);
        CHECK(installed(CutFamily::ImpliedBound) == 0);
    }

    solver.setRootCutPropagationRowBudget(0);
    const auto result = solver.solve();
    const auto& stats = solver.getCutStats();
    CHECK(stats.root_cut_inference.cliques.visits > 0);
    if (reject) {
        REQUIRE(result.status == Status::Infeasible);
        CHECK(stats.root_rounds_backed_out == 1);
        CHECK(stats.root_cuts_added == 0);
        CHECK(stats.root_cut_bound_tightenings == 0);
        CHECK(stats.root_cut_bound_tightenings_backed_out == 3);
        CHECK(stats.root_cut_inference.cliques.tightenings == 0);
        CHECK(stats.root_cut_inference.rows.tightenings == 0);
        CHECK(solver.getProbingStats().implications_found > 0);
        CHECK(stats.root_cut_inference.implications.visits > 0);
        CHECK(stats.root_cut_inference.implications.tightenings == 0);
        CHECK(solver.getCliqueStats().cliques_from_cuts == 0);
        CHECK(solver.getExactRefinementStats().rows_evaluated == lp.num_rows);
        CHECK(solver.getExactRefinementStats().certificate_passed);
    } else {
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-10, 1e-8));
        CHECK(stats.root_cut_inference.cliques.tightenings == 1);
        CHECK(stats.root_cut_inference.rows.tightenings >= 1);
        CHECK(solver.getCliqueStats().cliques_from_cuts == 1);
        CHECK(installed(CutFamily::ImpliedBound) == 1);
    }
}

TEST_CASE("MipSolver: inactive root pool deductions retain and roll back with the cut batch",
          "[mip][cuts][domain]") {
    const bool reject = GENERATE(false, true);
    const bool scheduled = GENERATE(false, true);
    CAPTURE(reject, scheduled);
    // Four covers compete for two slots. The third cover stays in the
    // pool, but its y=0 deduction wakes y+z>=1. A second round can then
    // tighten from the fourth cover without installing another row.
    LpProblem lp;
    lp.num_cols = reject ? 8 : 6;
    lp.num_rows = reject ? 7 : 5;
    lp.obj = {0, -1, -1, -1, 0, -1};
    lp.col_lower = {1, 0, 0, 0, 0, 0};
    lp.col_upper.assign(6, 1);
    lp.col_type = {VarType::Binary, VarType::Binary,     VarType::Binary,
                   VarType::Binary, VarType::Continuous, VarType::Binary};
    lp.row_lower = {-kInf, -kInf, -kInf, 1, -kInf};
    lp.row_upper = {3, 3, 2.5, kInf, 2.25};
    std::vector<Triplet> entries{{0, 0, 2}, {0, 1, 2}, {1, 0, 2}, {1, 2, 2}, {2, 0, 2},
                                 {2, 3, 2}, {3, 3, 1}, {3, 4, 1}, {4, 0, 2}, {4, 5, 2}};
    if (reject) {
        // Jointly these rows require the first cover's binary to be positive,
        // which rejects the batch at LP reoptimization.
        lp.obj.insert(lp.obj.end(), 2, 0);
        lp.col_lower.insert(lp.col_lower.end(), 2, -kInf);
        lp.col_upper.insert(lp.col_upper.end(), 2, kInf);
        lp.col_type.insert(lp.col_type.end(), 2, VarType::Continuous);
        lp.row_lower.insert(lp.row_lower.end(), {0.25, -kInf});
        lp.row_upper.insert(lp.row_upper.end(), {kInf, 0});
        entries.insert(entries.end(), {{5, 1, 1}, {5, 6, 1}, {5, 7, -1}, {6, 6, 1}, {6, 7, -1}});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setMaxCutRounds(1);
    solver.setMaxCutsPerRound(1);
    solver.setRootCutLimits({});  // the root cut defaults before #778
    solver.setRootCutRecheck(false);
    solver.setRootCutOrthogonalSelection(false);  // and before #874
    solver.setPathCuts(false);
    solver.setExactRefinementMode(ExactRefinementMode::On);
    for (Int f = 1; f < static_cast<Int>(CutFamily::Count); ++f) {
        const auto family = static_cast<CutFamily>(f);
        solver.setCutFamilyEnabled(family, family == CutFamily::Cover);
    }
    solver.load(lp);

    if (!reject) {
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(solver.getCutStats().root_cut_inference.inactive_cuts.visits == 0);
        CHECK(solver.getCutStats().root_cuts_added == 2);
    }
    solver.setRootInactiveCutPropagationEnabled(true);
    solver.setPropagationSchedulerEnabled(scheduled);
    solver.setRootCutPropagationRowBudget(2);
    const auto result = solver.solve();
    const auto& stats = solver.getCutStats();
    CHECK(stats.root_cut_inference.inactive_cuts.visits == 1);
    CHECK(stats.root_cut_propagation_row_visits == 1);
    CHECK(stats.root_cut_propagation_budget_exhaustions == 1);
    const auto rows = static_cast<std::size_t>(PropagationProducer::Rows);
    const auto pool = static_cast<std::size_t>(PropagationProducer::InactiveCuts);
    const auto budget = static_cast<std::size_t>(PropagationExit::Budget);
    const auto first_schedule = stats.root_propagation_schedule.producers;
    CHECK(first_schedule[pool].calls == (scheduled ? 1U : 0U));
    CHECK(first_schedule[rows].calls == (scheduled ? 1U : 0U));
    CHECK(first_schedule[pool].exits[budget] == (scheduled ? 1U : 0U));
    const auto& certificate = solver.getExactRefinementStats();
    CHECK(certificate.certificate_passed);
    if (reject) {
        REQUIRE(result.status == Status::Infeasible);
        CHECK(stats.root_rounds_backed_out == 1);
        CHECK(stats.root_cuts_added == 0);
        CHECK(stats.root_cut_bound_tightenings_backed_out >= 2);
        CHECK(stats.root_cut_inference.inactive_cuts.tightenings == 0);
        CHECK(stats.root_cut_inference.rows.tightenings == 0);
        CHECK(certificate.rows_evaluated == lp.num_rows);
    } else {
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(0, 1e-8));
        CHECK(stats.root_cuts_added == 2);
        CHECK(stats.root_cut_inference.inactive_cuts.tightenings == 1);
        CHECK(stats.root_cut_inference.rows.tightenings >= 1);
        REQUIRE(result.solution.size() == 6);
        CHECK_THAT(result.solution[4], WithinAbs(1, 1e-8));
        CHECK(certificate.rows_evaluated == lp.num_rows + 2);

        solver.setRootCutPropagationRowBudget(0);
        solver.setMaxCutRounds(3);
        const auto bound_only = solver.solve();
        REQUIRE(bound_only.status == Status::Optimal);
        CHECK_THAT(bound_only.objective, WithinAbs(0, 1e-8));
        CHECK(stats.root_rounds == 2);
        CHECK(stats.root_cuts_added == 2);
        if (scheduled) {
            const auto baseline = stats.root_propagation_schedule.producers;
            CHECK(baseline[pool].calls == 4);
            CHECK(baseline[pool].endpoints == 2);
            CHECK(baseline[rows].calls == 4);
            const auto replay = solver.solve();
            REQUIRE(replay.status == Status::Optimal);
            CHECK(replay.objective == bound_only.objective);
            CHECK(replay.nodes == bound_only.nodes);
            CHECK(stats.root_propagation_schedule.producers == baseline);
        } else {
            CHECK(stats.root_cut_inference.inactive_cuts.visits == 2);
        }
        CHECK(stats.root_cut_inference.inactive_cuts.tightenings == 2);
        CHECK(certificate.rows_evaluated == lp.num_rows + 2);
    }
}

TEST_CASE("MipSolver: root cutoff feedback needs a validated incumbent", "[mip][cuts][domain]") {
    const bool pre_root = GENERATE(false, true);
    const Int row_budget = GENERATE(0, 1);
    const bool scheduled = GENERATE(false, true);
    const Int extra_columns = GENERATE(0, 128);
    CAPTURE(pre_root, row_budget, scheduled, extra_columns);
    // Two independent fractional optima keep the LP below the incumbent
    // after a cut on either pair. The pricey fifth variable has reduced cost.
    LpProblem model;
    model.num_cols = 5 + extra_columns;
    model.obj = {-1.0, 0.0, -1.0, 0.0, -10.0};
    model.obj.resize(model.num_cols, 0.0);
    model.obj_offset = 7.0;
    model.sense = Sense::Maximize;
    model.col_lower.assign(model.num_cols, 0.0);
    model.col_upper.assign(5, 1.0);
    model.col_upper.resize(model.num_cols, 0.0);
    model.col_type.assign(5, VarType::Binary);
    model.col_type.resize(model.num_cols, VarType::Continuous);
    model.num_rows = 4;
    model.row_lower = {1.0, 0.0, 1.0, 0.0};
    model.row_upper.assign(4, kInf);
    model.matrix = SparseMatrix(4, model.num_cols,
                                {{0, 0, 1.0},
                                 {0, 1, 1.0},
                                 {1, 0, 1.0},
                                 {1, 1, -1.0},
                                 {2, 2, 1.0},
                                 {2, 3, 1.0},
                                 {3, 2, 1.0},
                                 {3, 3, -1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setRootCutoffFeedbackEnabled(true);
    solver.setRootCutPropagationRowBudget(row_budget);
    solver.setPropagationSchedulerEnabled(scheduled);
    solver.setPreRootFeasibilityJumpEnabled(pre_root);
    solver.setPreRootLocalMipEnabled(false);
    solver.setMaxCutRounds(2);
    solver.setMaxCutsPerRound(1);
    solver.setRootCutLimits({});  // the mode's own, the defaults before #778
    solver.setPathCuts(false);
    solver.setCutEffortMode(CutEffortMode::Conservative);
    solver.setRootCutRecheck(true);
    solver.setRootCutOrthogonalSelection(false);  // the default before #874
    solver.setExactRefinementMode(ExactRefinementMode::On);
    solver.load(model);

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(5.0, 1e-8));
    const auto& stats = solver.getCutStats();
    CHECK(stats.root_rounds == (pre_root && row_budget == 1 ? 1 : 2));
    const bool run_scans = scheduled && pre_root && row_budget == 0;
    CHECK(stats.root_cutoff_feedbacks == (pre_root ? 1 : 0));
    CHECK(stats.root_cutoff_reduced_cost_tightenings == (pre_root && !scheduled ? 1 : 0));
    // Cheap-first scheduling lets the objective row reach the priced column
    // first. Under a one-visit cap, only the new cut row runs.
    CHECK(stats.root_cutoff_objective_tightenings == (run_scans ? 1 : 0));
    CHECK(stats.root_cutoff_resolves_backed_out == 0);
    if (!pre_root || row_budget == 1) {
        CHECK(stats.root_cut_propagation_row_visits == (pre_root ? 1 : 0));
        CHECK(stats.root_cut_propagation_budget_exhaustions == (pre_root ? 1 : 0));
    }
    const auto& producers = stats.root_propagation_schedule.producers;
    const auto& objective = producers[static_cast<std::size_t>(PropagationProducer::Objective)];
    const auto& prices = producers[static_cast<std::size_t>(PropagationProducer::ReducedCost)];
    const auto objective_calls = extra_columns > 0 ? 1U : 2U;
    CHECK(objective.calls == (run_scans ? objective_calls : 0U));
    CHECK(prices.calls == (run_scans ? 1U : 0U));
    if (run_scans && extra_columns > 0) {
        CHECK(prices.work > static_cast<std::uint64_t>(model.num_rows));
    }
    if (scheduled && pre_root && row_budget == 1) {
        const auto budget = static_cast<std::size_t>(PropagationExit::Budget);
        CHECK(objective.exits[budget] == 1);
        CHECK(prices.exits[budget] == 1);
    }
    CHECK(solver.getExactRefinementStats().certificate_passed);
}

TEST_CASE("Pre-root Feasibility Jump publishes a feasible point before solving the LP",
          "[mip][heuristics]") {
    const bool binary = GENERATE(false, true);
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 2;
    model.obj = {1.0, 0.0};
    model.col_lower = {0.0, 0.0};
    if (binary) {
        // Every initial flip trades one violation for another. Bumping the
        // violated side of the first row lets the search leave that minimum.
        model.col_type = {VarType::Binary, VarType::Binary};
        model.col_upper = {1.0, 1.0};
        model.row_lower = {1.0, 0.0};
        model.row_upper = {kInf, 0.0};
        model.matrix = SparseMatrix(2, 2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, -1.0}});
    } else {
        // The row kink at x = 6 1/3 requires an integer jump beyond a unit
        // step, followed by a continuous jump to repair the equality.
        model.col_type = {VarType::Integer, VarType::Continuous};
        model.col_upper = {20.0, 0.25};
        model.row_lower = {3.8, 4.5};
        model.row_upper = {3.8, kInf};
        model.matrix = SparseMatrix(2, 2, {{0, 0, 0.6}, {0, 1, 1.0}, {1, 0, 1.0}});
    }

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setNumThreads(1);
    solver.load(model);
    std::vector<Real> first;
    std::string first_source;
    solver.setIncumbentObserver([&](std::span<const Real> point, const std::string& source) {
        if (first.empty()) {
            first.assign(point.begin(), point.end());
            first_source = source;
        }
    });

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(first_source == "pre_root_feasibility_jump");
    REQUIRE(pointHoldsModel(model, first));
    CHECK(first[0] == (binary ? 1.0 : 6.0));
    CHECK_THAT(first[1], WithinAbs(binary ? 1.0 : 0.2, 1e-8));
}

TEST_CASE("MipSolver: root central rounding finds the first point", "[mip]") {
    // y binary, locked both ways, has a point at 1 only; the best is x = 1.
    LpProblem problem;
    problem.num_cols = 2;
    problem.obj = {1.0, 0.0};
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {3.0, 1.0};
    problem.col_type = {VarType::Continuous, VarType::Binary};
    problem.col_names = {"x", "y"};
    problem.num_rows = 3;
    problem.row_lower = {-kInf, 2.0, -kInf};
    problem.row_upper = {0.0, kInf, 9.0};
    problem.row_names = {"open", "demand", "cap"};
    problem.matrix = SparseMatrix(
        3, 2, {{0, 0, 1.0}, {0, 1, -4.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 0, 1.0}, {2, 1, 6.0}});
    CHECK_FALSE(MipSolver{}.getRootCentralRoundingEnabled());
    for (const bool enabled : {false, true}) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setPreRootFeasibilityJumpEnabled(false);
        solver.setPreRootLocalMipEnabled(false);
        solver.setRootCentralRoundingEnabled(enabled);
        std::string first;
        solver.setIncumbentObserver([&](std::span<const Real>, const std::string& source) {
            if (first.empty()) {
                first = source;
            }
        });
        solver.load(problem);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(1.0, 1e-7));
        CHECK((first == "central_rounding") == enabled);
    }
}

TEST_CASE("MipSolver: root central rounding goes on from the root LP's vertex", "[mip]") {
    // min x1 + 2 x2 + ... + 5 x5 over binaries with 1.5 <= sum x <= 4.5. The centre, 0.6
    // each, rounds to four ones at 10; the vertex (1, 0.5, 0, 0, 0) to the optimum, 3.
    LpProblem problem;
    problem.num_cols = 5;
    problem.obj = {1.0, 2.0, 3.0, 4.0, 5.0};
    problem.col_lower.assign(5, 0.0);
    problem.col_upper.assign(5, 1.0);
    problem.col_type.assign(5, VarType::Binary);
    problem.num_rows = 1;
    problem.row_lower = {1.5};
    problem.row_upper = {4.5};
    problem.matrix =
        SparseMatrix(1, 5, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {0, 3, 1.0}, {0, 4, 1.0}});
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootCentralRoundingEnabled(true);
    std::vector<Real> objectives;
    solver.setIncumbentObserver([&](std::span<const Real> x, const std::string& source) {
        if (source == "central_rounding") {
            objectives.push_back(std::inner_product(x.begin(), x.end(), problem.obj.begin(), 0.0));
        }
    });
    solver.load(problem);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(3.0, 1e-7));
    REQUIRE(objectives.size() == 2);
    CHECK_THAT(objectives[0], WithinAbs(10.0, 1e-7));
    CHECK_THAT(objectives[1], WithinAbs(3.0, 1e-7));
}

TEST_CASE("Pre-root Feasibility Jump bounds deterministic work on conflicting rows",
          "[mip][heuristics]") {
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

    const auto first = heuristic_detail::runPreRootFeasibilityJump(model, 1, {}, 0);
    const auto repeat = heuristic_detail::runPreRootFeasibilityJump(model, 1, {}, 0);
    const auto expired =
        heuristic_detail::runPreRootFeasibilityJump(model, 1, Deadline::after(0.0), 7);
    CHECK_FALSE(first.solution);
    CHECK_FALSE(repeat.solution);
    CHECK_FALSE(expired.solution);
    CHECK(first.work > 0);
    CHECK(first.work == repeat.work);
    CHECK(expired.work == 0);
}

TEST_CASE("Pre-root Feasibility Jump starts from a given point", "[mip][heuristics]") {
    // x0 + x1 + y >= 4, x0 and x1 integer in [0, 5], y in [0, 1].
    LpProblem model;
    model.num_cols = 3;
    model.num_rows = 1;
    model.obj = {1.0, 1.0, 1.0};
    model.col_type = {VarType::Integer, VarType::Integer, VarType::Continuous};
    model.col_lower = {0.0, 0.0, 0.0};
    model.col_upper = {5.0, 5.0, 1.0};
    model.row_lower = {4.0};
    model.row_upper = {kInf};
    model.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});
    const auto from = [&](const std::vector<Real>& start) {
        return heuristic_detail::runPreRootFeasibilityJump(model, 1, {}, 0, 256, start);
    };

    SECTION("a feasible start comes back as it is") {
        const std::vector<Real> start{3.0, 2.0, 0.25};
        const auto result = from(start);
        REQUIRE(result.solution);
        CHECK(result.solution->values == start);
        CHECK_THAT(result.solution->objective, WithinAbs(5.25, 1e-12));
    }
    SECTION("rounded on integer columns and clamped to the bounds") {
        const auto result = from({2.6, 1e30, -4.0});
        REQUIRE(result.solution);
        CHECK(result.solution->values == std::vector<Real>{3.0, 5.0, 0.0});
    }
    SECTION("a value that is not finite counts as 0") {
        const auto result = from({kInf, 4.0, std::numeric_limits<Real>::quiet_NaN()});
        REQUIRE(result.solution);
        CHECK(result.solution->values == std::vector<Real>{0.0, 4.0, 0.0});
    }
    SECTION("an infeasible start is repaired") {
        const auto result = from({1.0, 1.0, 0.5});
        REQUIRE(result.solution);
        CHECK(pointHoldsModel(model, result.solution->values));
    }
    SECTION("no start is the zero start") {
        const auto none = heuristic_detail::runPreRootFeasibilityJump(model, 1, {}, 0);
        const auto zero = from({0.0, 0.0, 0.0});
        REQUIRE(none.solution);
        REQUIRE(zero.solution);
        CHECK(none.solution->values == zero.solution->values);
        CHECK(none.work == zero.work);
    }
    SECTION("another size is refused") {
        CHECK_THROWS_AS(from({1.0}), std::invalid_argument);
    }
}

TEST_CASE("Pre-root Feasibility Jump goes on from its first point for the objective",
          "[mip][heuristics]") {
    // As many binaries as possible, no two neighbors on a cycle. All at 0 is the
    // first point, and no binary improves on it until the objective has a weight (#941).
    constexpr Index kBinaries = 30;
    LpProblem model;
    model.num_cols = kBinaries;
    model.num_rows = kBinaries;
    model.obj.assign(kBinaries, -1.0);
    model.col_type.assign(kBinaries, VarType::Binary);
    model.col_lower.assign(kBinaries, 0.0);
    model.col_upper.assign(kBinaries, 1.0);
    model.row_lower.assign(kBinaries, -kInf);
    model.row_upper.assign(kBinaries, 1.0);
    std::vector<Triplet> entries;
    for (Index j = 0; j < kBinaries; ++j) {
        entries.push_back({j, j, 1.0});
        entries.push_back({j, (j + 1) % kBinaries, 1.0});
    }
    model.matrix = SparseMatrix(kBinaries, kBinaries, entries);
    const auto run = [&](std::uint64_t seed, Int objective_work,
                         const std::vector<Real>& start = {}) {
        return heuristic_detail::runPreRootFeasibilityJump(model, seed, {}, 0, 1024, start,
                                                           objective_work);
    };
    const auto objective_of = [](const std::vector<Real>& x) {
        return -std::accumulate(x.begin(), x.end(), 0.0);
    };

    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        const auto first = run(seed, 0);
        REQUIRE(first.solution);
        CHECK(first.solution->objective == 0.0);
        const auto better = run(seed, 256);
        REQUIRE(better.solution);
        CHECK(pointHoldsModel(model, better.solution->values));
        CHECK(better.solution->objective == objective_of(better.solution->values));
        // With a weight of 1 it adds binaries until each one left out has a neighbor in.
        CHECK(better.solution->objective <= -kBinaries / 3.0);
        CHECK(run(seed, 256).work == better.work);
        // The first point comes back too, for a caller that refuses the better one (#965).
        CHECK_FALSE(first.first);
        REQUIRE(better.first);
        CHECK(better.first->values == first.solution->values);
        CHECK(better.first->objective == first.solution->objective);
        // At most four times the cap after the first point, and the set-up of the scores.
        CHECK(better.work <= first.work + (4 * 256 + 20) * 2ULL * kBinaries);
        // It never returns a worse point than the one it starts from.
        std::vector<Real> best(kBinaries, 0.0);
        for (Index j = 0; j < kBinaries; j += 2) {
            best[j] = 1.0;
        }
        const auto kept = run(seed, 256, best);
        REQUIRE(kept.solution);
        CHECK(kept.solution->values == best);
        CHECK_FALSE(kept.first);
    }

    SECTION("the work has a ceiling whatever the option asks for") {
        // So that the clock does not end the search on a large model (#965).
        const auto result = run(1, 100'000'000);
        CHECK_FALSE(result.timed_out);
        CHECK(result.work > 1ULL << 27);
        CHECK(result.work <= run(1, 0).work + (1ULL << 28) + 20 * 2ULL * kBinaries);
    }
    SECTION("a model without an objective ends at its first point") {
        model.obj.assign(kBinaries, 0.0);
        CHECK(run(1, 256).work == run(1, 0).work);
    }
    SECTION("the solver takes the better point unless it is told to stop at the first") {
        const auto first_objective = [&](std::optional<Int> objective_work) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setSymmetryEnabled(false);
            solver.setNumThreads(1);
            if (objective_work) {
                solver.setPreRootFeasibilityJumpObjectiveWork(*objective_work);
            }
            std::optional<Real> objective;
            solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
                if (!objective) {
                    CHECK(source == "pre_root_feasibility_jump");
                    objective = objective_of(x);
                }
            });
            solver.load(model);
            CHECK(solver.solve().status == Status::Optimal);
            return objective.value_or(kInf);
        };
        CHECK(first_objective(0) == 0.0);
        CHECK(first_objective(-1) == 0.0);
        CHECK(first_objective(256) <= -kBinaries / 3.0);
        CHECK(first_objective(std::nullopt) == first_objective(256));
    }
}

TEST_CASE("Pre-root Feasibility Jump climbs to a better point at the cost of its moves",
          "[mip][heuristics]") {
    // The cycle above, so large that a pass over the model at each better point would use
    // up the work after some hundred of them. A climb has a thousand steps or more (#941).
    constexpr Index kBinaries = 3000;
    LpProblem model;
    model.num_cols = kBinaries;
    model.num_rows = kBinaries;
    model.obj.assign(kBinaries, -1.0);
    model.col_type.assign(kBinaries, VarType::Binary);
    model.col_lower.assign(kBinaries, 0.0);
    model.col_upper.assign(kBinaries, 1.0);
    model.row_lower.assign(kBinaries, -kInf);
    model.row_upper.assign(kBinaries, 1.0);
    std::vector<Triplet> entries;
    for (Index j = 0; j < kBinaries; ++j) {
        entries.push_back({j, j, 1.0});
        entries.push_back({j, (j + 1) % kBinaries, 1.0});
    }
    model.matrix = SparseMatrix(kBinaries, kBinaries, entries);
    // At a work of 16 the cap ends the search within its first climbs, and the point it
    // got to is kept.
    for (const Int work : {16, 256}) {
        CAPTURE(work);
        const auto result =
            heuristic_detail::runPreRootFeasibilityJump(model, 1, {}, 0, 1024, {}, work);
        REQUIRE(result.solution);
        CHECK(pointHoldsModel(model, result.solution->values));
        CHECK(result.solution->objective <= -kBinaries / 3.0);
    }
}

TEST_CASE("Pre-root Feasibility Jump improves the point of a retry", "[mip][heuristics]") {
    // The model of the retry test below, which traps the first search on some seeds, and
    // beside it integers that start at 3, cost 1 each and share a row with room for all.
    // In a retry each move makes the search score the others anew. Only if it counts the
    // objective then do they all go to 0 (#941).
    constexpr Index kBinaries = 12;
    constexpr Index kIntegers = 30;
    LpProblem model;
    model.num_cols = kBinaries + 1 + kIntegers;
    model.num_rows = kBinaries + 2;
    model.obj.assign(model.num_cols, 1.0);
    std::fill_n(model.obj.begin(), kBinaries, 0.0);
    model.col_type.assign(model.num_cols, VarType::Integer);
    std::fill_n(model.col_type.begin(), kBinaries, VarType::Binary);
    model.col_type[kBinaries] = VarType::Continuous;
    model.col_lower.assign(model.num_cols, 0.0);
    model.col_upper.assign(model.num_cols, 3.0);
    std::fill_n(model.col_upper.begin(), kBinaries, 1.0);
    model.col_upper[kBinaries] = kInf;
    model.row_lower.assign(model.num_rows, 1.0);
    model.row_upper.assign(model.num_rows, kInf);
    model.row_lower[kBinaries] = -kInf;
    model.row_upper[kBinaries] = 1.0;
    model.row_lower[kBinaries + 1] = -kInf;
    model.row_upper[kBinaries + 1] = 3.0 * kIntegers;
    std::vector<Triplet> entries;
    for (Index j = 0; j < kBinaries; ++j) {
        entries.push_back({j, j, 1.0});
        entries.push_back({kBinaries, j, 1.0});
    }
    entries.push_back({kBinaries, kBinaries, -1.0});
    std::vector<Real> start(model.num_cols, 0.0);
    for (Index j = kBinaries + 1; j < model.num_cols; ++j) {
        entries.push_back({kBinaries + 1, j, 1.0});
        start[j] = 3.0;
    }
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, entries);

    const auto run = [&](std::uint64_t seed, Int retries, Int objective_work) {
        return heuristic_detail::runPreRootFeasibilityJump(model, seed, {}, retries, 1024, start,
                                                           objective_work);
    };
    // A move scores 30 columns anew, much work for so few nonzeros.
    constexpr Int kWork = 2048;
    Int retried = 0;
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        if (run(seed, 0, kWork).solution) {
            continue;
        }
        ++retried;
        const auto better = run(seed, 1, kWork);
        REQUIRE(better.solution);
        CHECK(pointHoldsModel(model, better.solution->values));
        CHECK_THAT(better.solution->objective, WithinAbs(kBinaries - 1.0, 1e-6));
    }
    CHECK(retried > 0);
}

TEST_CASE("Pre-root Feasibility Jump passes over a row that no jump can violate",
          "[mip][heuristics]") {
    // A cover of each pair of neighbors on a cycle, with or without a budget row over
    // every binary that has room for all of them and one more (#895).
    constexpr Index kBinaries = 200;
    const auto cover = [](bool budget) {
        LpProblem model;
        model.num_cols = kBinaries;
        model.num_rows = kBinaries + budget;
        model.obj.assign(kBinaries, 1.0);
        model.col_type.assign(kBinaries, VarType::Binary);
        model.col_lower.assign(kBinaries, 0.0);
        model.col_upper.assign(kBinaries, 1.0);
        model.row_lower.assign(model.num_rows, 1.0);
        model.row_upper.assign(model.num_rows, kInf);
        std::vector<Triplet> entries;
        for (Index j = 0; j < kBinaries; ++j) {
            entries.push_back({j, j, 1.0});
            entries.push_back({j, (j + 1) % kBinaries, 1.0});
            if (budget) {
                entries.push_back({kBinaries, j, 1.0});
            }
        }
        if (budget) {
            model.row_lower.back() = -kInf;
            model.row_upper.back() = kBinaries + 1.0;
        }
        model.matrix = SparseMatrix(model.num_rows, kBinaries, entries);
        return model;
    };
    const auto without = cover(false);
    const auto with = cover(true);
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        CAPTURE(seed);
        const auto plain = heuristic_detail::runPreRootFeasibilityJump(without, seed, {}, 0);
        const auto budget = heuristic_detail::runPreRootFeasibilityJump(with, seed, {}, 0);
        REQUIRE(plain.solution);
        REQUIRE(budget.solution);
        CHECK(pointHoldsModel(with, budget.solution->values));
        CHECK(budget.solution->values == plain.solution->values);
        // Set-up reads the row a fixed number of times. At least half of the binaries
        // move, and visiting the row for each would add about 100 reads of it.
        CHECK(budget.work - plain.work < 20ULL * kBinaries);
    }
}

TEST_CASE("Pre-root Feasibility Jump scores a satisfied row that a jump can violate",
          "[mip][heuristics]") {
    // The only point is x2 = z = 1, x1 = u = 0. The search raises x1 first, for the
    // large row, and then x2 for its own. The large row holds before and after x2
    // moves, but only after it can x1 go back to 0 without violating the row. Were
    // the row passed over there (#895), x1 would keep a score of about -kLarge, and
    // the search would move u up and down until its work cap.
    constexpr Real kLarge = 1e6;
    const Real side = GENERATE(1.0, -1.0);  // The large row as a >= or as a <= row.
    CAPTURE(side);
    enum : Index { x1, x2, z, u, kCols };
    LpProblem model;
    model.num_cols = kCols;
    model.num_rows = 5;
    model.obj.assign(kCols, 0.0);
    model.col_type.assign(kCols, VarType::Binary);
    model.col_lower.assign(kCols, 0.0);
    model.col_upper.assign(kCols, 1.0);
    model.row_lower = {side > 0.0 ? kLarge : -kInf, 5.0, 1.0, -kInf, -kInf};
    model.row_upper = {side > 0.0 ? kInf : -kLarge, kInf, kInf, 0.0, 0.0};
    model.matrix = SparseMatrix(model.num_rows, kCols,
                                {{0, x1, side * kLarge},
                                 {0, x2, side * kLarge},
                                 {1, x1, 5.0},
                                 {1, z, 5.0},
                                 {2, x2, 1.0},
                                 {3, x1, 1.0},
                                 {3, u, -1.0},
                                 {4, u, 3.0}});
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        const auto found = heuristic_detail::runPreRootFeasibilityJump(model, seed, {}, 0);
        REQUIRE(found.solution);
        CHECK(pointHoldsModel(model, found.solution->values));
    }
}

TEST_CASE("Pre-root Feasibility Jump retries refresh the target of a continuous slack",
          "[mip][heuristics]") {
    // Rows force every binary to 1, and their sum may exceed 1 only by y. Once y
    // has moved and that row holds, its target is 0. Without a refresh it stays 0
    // while more binaries move, which repairs nothing, so y is stuck (#875).
    constexpr Index kBinaries = 12;
    LpProblem model;
    model.num_cols = kBinaries + 1;
    model.num_rows = kBinaries + 1;
    model.obj.assign(model.num_cols, 0.0);
    model.obj.back() = 1.0;
    model.col_type.assign(model.num_cols, VarType::Binary);
    model.col_type.back() = VarType::Continuous;
    model.col_lower.assign(model.num_cols, 0.0);
    model.col_upper.assign(model.num_cols, 1.0);
    model.col_upper.back() = kInf;
    model.row_lower.assign(model.num_rows, 1.0);
    model.row_lower.back() = -kInf;
    model.row_upper.assign(model.num_rows, kInf);
    model.row_upper.back() = 1.0;
    std::vector<Triplet> entries;
    for (Index j = 0; j < kBinaries; ++j) {
        entries.push_back({j, j, 1.0});
        entries.push_back({kBinaries, j, 1.0});
    }
    entries.push_back({kBinaries, kBinaries, -1.0});
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, entries);

    const auto run = [&](std::uint64_t seed, Int retries) {
        return heuristic_detail::runPreRootFeasibilityJump(model, seed, {}, retries);
    };
    // The draws of a seed depend on the standard library. In a few of them y first
    // moves after the last binary and is not trapped, so check many seeds.
    Int trapped = 0;
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        const auto stale = run(seed, 0);
        const auto fresh = run(seed, 1);
        REQUIRE(fresh.solution);
        CHECK(pointHoldsModel(model, fresh.solution->values));
        // A search that finds a point ends the retries.
        CHECK(run(seed, 3).work == fresh.work);
        if (stale.solution) {
            CHECK(fresh.work == stale.work);
        } else {
            CHECK(fresh.work > stale.work);
            // A retry stops at its own work cap, here too small for its set-up.
            CHECK_FALSE(
                heuristic_detail::runPreRootFeasibilityJump(model, seed, {}, 1, 1).solution);
            ++trapped;
        }
    }
    CHECK(trapped > 0);

    // The solver retries by default, and not with zero retries.
    const auto first_source = [&](std::uint64_t seed, std::optional<Int> retries,
                                  std::optional<Int> work = std::nullopt) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setSymmetryEnabled(false);
        solver.setNumThreads(1);
        solver.setHeuristicSeed(seed);
        if (retries) {
            solver.setPreRootFeasibilityJumpFreshRetries(*retries);
        }
        if (work) {
            solver.setPreRootFeasibilityJumpFreshWork(*work);
        }
        solver.load(model);
        std::string first;
        solver.setIncumbentObserver([&](std::span<const Real>, const std::string& source) {
            if (first.empty()) {
                first = source;
            }
        });
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(kBinaries - 1.0, 1e-6));
        return first;
    };
    Int missed = 0;
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        CHECK(first_source(seed, std::nullopt) == "pre_root_feasibility_jump");
        const bool miss = first_source(seed, 0) != "pre_root_feasibility_jump";
        // A work cap too small for a retry leaves the first search alone.
        CHECK((first_source(seed, std::nullopt, 1) != "pre_root_feasibility_jump") == miss);
        missed += miss;
    }
    CHECK(missed > 0);
}

namespace {

// As many binaries as possible, no two neighbors on a cycle, and at least `least` of them.
LpProblem cycleModel(Index n, Real least) {
    LpProblem model;
    model.num_cols = n;
    model.num_rows = n + 1;
    model.obj.assign(n, -1.0);
    model.col_type.assign(n, VarType::Binary);
    model.col_lower.assign(n, 0.0);
    model.col_upper.assign(n, 1.0);
    model.row_lower.assign(n, -kInf);
    model.row_upper.assign(n, 1.0);
    model.row_lower.push_back(least);
    model.row_upper.push_back(kInf);
    std::vector<Triplet> entries;
    for (Index j = 0; j < n; ++j) {
        entries.push_back({j, j, 1.0});
        entries.push_back({j, (j + 1) % n, 1.0});
        entries.push_back({n, j, 1.0});
    }
    model.matrix = SparseMatrix(n + 1, n, entries);
    return model;
}

}  // namespace

TEST_CASE("LocalMIP finds a point without a start and goes on for better ones",
          "[mip][heuristics]") {
    constexpr Index kBinaries = 30;
    constexpr std::uint64_t kWork = 20'000'000;
    const LpProblem model = cycleModel(kBinaries, 12.0);
    const auto objective_of = [](const std::vector<Real>& x) {
        return -std::accumulate(x.begin(), x.end(), 0.0);
    };
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        CAPTURE(seed);
        const auto first = heuristic_detail::runPreRootLocalMip(model, seed, {}, kWork);
        REQUIRE(first.solution);
        CHECK(pointHoldsModel(model, first.solution->values));
        CHECK(first.solution->objective == objective_of(first.solution->values));
        CHECK_FALSE(first.first);
        CHECK_FALSE(first.timed_out);
        CHECK(first.first_work > 0);
        CHECK(first.first_work <= first.work);

        const auto better = heuristic_detail::runPreRootLocalMip(model, seed, {}, kWork, 1'000'000);
        REQUIRE(better.solution);
        CHECK(pointHoldsModel(model, better.solution->values));
        CHECK(better.solution->objective == -kBinaries / 2.0);
        CHECK(better.first_work == first.first_work);
        // The first point comes back too, for a caller that refuses the better one.
        if (better.first) {
            CHECK(better.first->values == first.solution->values);
            CHECK(better.first->objective > better.solution->objective);
        } else {
            CHECK(better.solution->values == first.solution->values);
        }

        const auto repeat = heuristic_detail::runPreRootLocalMip(model, seed, {}, kWork, 1'000'000);
        REQUIRE(repeat.solution);
        CHECK(repeat.solution->values == better.solution->values);
        CHECK(repeat.work == better.work);
    }
}

TEST_CASE("LocalMIP ends at its work limit or its deadline", "[mip][heuristics]") {
    // The cycle holds 15 binaries at most.
    const LpProblem model = cycleModel(30, 16.0);
    for (const std::uint64_t limit : {std::uint64_t{1}, std::uint64_t{100'000}}) {
        CAPTURE(limit);
        const auto result = heuristic_detail::runPreRootLocalMip(model, 1, {}, limit);
        CHECK_FALSE(result.solution);
        CHECK_FALSE(result.first);
        CHECK_FALSE(result.timed_out);
        CHECK(result.first_work == 0);
        CHECK(result.work >= limit);
        // One step, or one rebuild of the row sums, past the limit.
        CHECK(result.work <= limit + 50'000);
        CHECK(result.work == heuristic_detail::runPreRootLocalMip(model, 1, {}, limit).work);
    }
    const auto expired =
        heuristic_detail::runPreRootLocalMip(model, 1, Deadline::after(0.0), 1'000'000'000);
    CHECK_FALSE(expired.solution);
    CHECK(expired.timed_out);

    LpProblem conflict;  // x >= 1 and x <= 0
    conflict.num_cols = 1;
    conflict.num_rows = 2;
    conflict.obj = {0.0};
    conflict.col_type = {VarType::Binary};
    conflict.col_lower = {0.0};
    conflict.col_upper = {1.0};
    conflict.row_lower = {1.0, -kInf};
    conflict.row_upper = {kInf, 0.0};
    conflict.matrix = SparseMatrix(2, 1, {{0, 0, 1.0}, {1, 0, 1.0}});
    CHECK_FALSE(heuristic_detail::runPreRootLocalMip(conflict, 1, {}, 100'000).solution);

    LpProblem empty_row = conflict;  // 0 >= 1: no move helps, and the work still ends it.
    empty_row.matrix = SparseMatrix(2, 1, {{1, 0, 1.0}});
    CHECK_FALSE(heuristic_detail::runPreRootLocalMip(empty_row, 1, {}, 100'000).solution);

    conflict.col_lower = {0.25};  // No integer between the bounds.
    conflict.col_upper = {0.75};
    const auto none = heuristic_detail::runPreRootLocalMip(conflict, 1, {}, 100'000);
    CHECK_FALSE(none.solution);
    CHECK(none.work == 0);
}

TEST_CASE("LocalMIP starts from a given point", "[mip][heuristics]") {
    // x0 + x1 + y >= 4, x0 and x1 integer in [0, 5], y in [0, 1].
    LpProblem model;
    model.num_cols = 3;
    model.num_rows = 1;
    model.obj = {1.0, 1.0, 1.0};
    model.col_type = {VarType::Integer, VarType::Integer, VarType::Continuous};
    model.col_lower = {0.0, 0.0, 0.0};
    model.col_upper = {5.0, 5.0, 1.0};
    model.row_lower = {4.0};
    model.row_upper = {kInf};
    model.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});
    const auto from = [&](const std::vector<Real>& start, std::uint64_t stall_work = 0) {
        return heuristic_detail::runPreRootLocalMip(model, 1, {}, 1'000'000, stall_work, start);
    };

    const std::vector<Real> feasible{3.0, 2.0, 0.25};
    const auto same = from(feasible);
    REQUIRE(same.solution);
    CHECK(same.solution->values == feasible);
    CHECK_THAT(same.solution->objective, WithinAbs(5.25, 1e-12));

    const auto better = from(feasible, 100'000);
    REQUIRE(better.solution);
    CHECK_THAT(better.solution->objective, WithinAbs(4.0, 1e-6));
    // The start is the caller's own point, so it does not come back as the first.
    if (better.first) {
        CHECK(better.first->objective < same.solution->objective);
        CHECK(better.first->objective > better.solution->objective);
    }

    const auto clamped = from({2.6, 1e30, -4.0});
    REQUIRE(clamped.solution);
    CHECK(clamped.solution->values == std::vector<Real>{3.0, 5.0, 0.0});

    const auto not_finite = from({kInf, 4.0, std::numeric_limits<Real>::quiet_NaN()});
    REQUIRE(not_finite.solution);
    CHECK(not_finite.solution->values == std::vector<Real>{0.0, 4.0, 0.0});

    const auto repaired = from({1.0, 1.0, 0.5});
    REQUIRE(repaired.solution);
    CHECK(pointHoldsModel(model, repaired.solution->values));

    CHECK_THROWS_AS(from({1.0}), std::invalid_argument);
}

TEST_CASE("LocalMIP does not lift an integer column past a row", "[mip][heuristics]") {
    // The first row has room for 2.9999995 units, which rounds to 3 in the column's
    // tolerance and breaks the row by 5e-4.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 1;
    model.obj = {-10.0, -1.0};
    model.col_type = {VarType::Integer, VarType::Continuous};
    model.col_lower = {0.0, 0.0};
    model.col_upper = {10.0, 5.0};
    model.row_lower = {-kInf};
    model.row_upper = {2999.9995};
    model.matrix = SparseMatrix(1, 2, {{0, 0, 1000.0}});
    // The lift of y is the first step, so the work of a few steps is enough.
    const std::vector<Real> start{2.0, 0.0};
    const auto result = heuristic_detail::runPreRootLocalMip(model, 1, {}, 40, 40, start);
    REQUIRE(result.solution);
    CHECK(result.solution->values == std::vector<Real>{2.0, 5.0});

    // The same downwards.
    model.obj = {10.0, 1.0};
    model.col_lower = {-10.0, -5.0};
    model.row_lower = {-2999.9995};
    model.row_upper = {kInf};
    const std::vector<Real> mirrored{-2.0, 0.0};
    const auto down = heuristic_detail::runPreRootLocalMip(model, 1, {}, 40, 40, mirrored);
    REQUIRE(down.solution);
    CHECK(down.solution->values == std::vector<Real>{-2.0, -5.0});

    // 1000 x + 1000 w <= 2999.9995 and w >= y: raising x costs w, and with it y.
    LpProblem repair;
    repair.num_cols = 3;
    repair.num_rows = 2;
    repair.obj = {-10.0, 0.0, -1.0};
    repair.col_type.assign(3, VarType::Integer);
    repair.col_lower.assign(3, 0.0);
    repair.col_upper = {2.0, 1.0, 1.0};
    repair.row_lower = {-kInf, 0.0};
    repair.row_upper = {2999.9995, kInf};
    repair.matrix = SparseMatrix(2, 3, {{0, 0, 1000.0}, {0, 1, 1000.0}, {1, 1, 1.0}, {1, 2, -1.0}});
    const std::vector<Real> blocked{0.0, 1.0, 0.0};
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        CAPTURE(seed);
        const auto best =
            heuristic_detail::runPreRootLocalMip(repair, seed, {}, 5'000'000, 1'000'000, blocked);
        REQUIRE(best.solution);
        CHECK(best.solution->values == std::vector<Real>{2.0, 0.0, 0.0});
    }
}

TEST_CASE("LocalMIP keeps the last point of a run of lifts", "[mip][heuristics]") {
    // One lift a column and no rows between them: the run ends at the optimum.
    constexpr Index kCols = 250;
    LpProblem model;
    model.num_cols = kCols;
    model.num_rows = kCols;
    model.obj.assign(kCols, -1.0);
    model.col_type.assign(kCols, VarType::Integer);
    model.col_lower.assign(kCols, 0.0);
    model.col_upper.assign(kCols, 9.0);
    model.row_lower.assign(kCols, -kInf);
    model.row_upper.assign(kCols, 7.5);
    std::vector<Triplet> entries;
    for (Index j = 0; j < kCols; ++j) {
        entries.push_back({j, j, 1.0});
    }
    model.matrix = SparseMatrix(kCols, kCols, entries);
    const std::vector<Real> start(kCols, 0.0);
    const auto all = heuristic_detail::runPreRootLocalMip(model, 1, {}, 10'000'000, 50'000, start);
    REQUIRE(all.solution);
    CHECK(all.solution->objective == -7.0 * kCols);

    // The work limit ends the run between two checks: the point there is kept too.
    Real previous = 0.0;
    for (const std::uint64_t limit : {10'000, 20'000, 30'000}) {
        CAPTURE(limit);
        const auto part =
            heuristic_detail::runPreRootLocalMip(model, 1, {}, limit, 10'000'000, start);
        REQUIRE(part.solution);
        CHECK(pointHoldsModel(model, part.solution->values));
        CHECK(part.solution->objective < previous);
        previous = part.solution->objective;
    }
    // A pass over the model for each point would leave room for some 40 lifts.
    CHECK(previous < -7.0 * 100);
}

TEST_CASE("LocalMIP restarts and still ends at its work limit", "[mip][heuristics]") {
    // x + y >= 3 over two binaries: a few units of work a step, so the limit lies well past
    // the 200,000 steps without progress that a restart takes.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 1;
    model.obj = {1.0, 1.0};
    model.col_type.assign(2, VarType::Binary);
    model.col_lower.assign(2, 0.0);
    model.col_upper.assign(2, 1.0);
    model.row_lower = {3.0};
    model.row_upper = {kInf};
    model.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});
    constexpr std::uint64_t kWork = 20'000'000;
    const auto result = heuristic_detail::runPreRootLocalMip(model, 1, {}, kWork);
    CHECK_FALSE(result.solution);
    CHECK(result.work >= kWork);
    CHECK(result.work <= kWork + 1'000);
    CHECK(result.work == heuristic_detail::runPreRootLocalMip(model, 1, {}, kWork).work);
}

TEST_CASE("LocalMIP ends on a model with nothing to move", "[mip][heuristics]") {
    // No rows, no costs, a fixed column and a free one at 0: a step looks at nothing.
    LpProblem model;
    model.num_cols = 2;
    model.obj = {0.0, 0.0};
    model.col_type = {VarType::Integer, VarType::Continuous};
    model.col_lower = {1.0, -kInf};
    model.col_upper = {1.0, kInf};
    model.matrix = SparseMatrix(0, 2, {});
    for (const std::uint64_t stall : {std::uint64_t{100}, std::uint64_t{1'000'000}}) {
        CAPTURE(stall);
        const auto result =
            heuristic_detail::runPreRootLocalMip(model, 1, Deadline::after(10.0), 10'000, stall);
        CHECK_FALSE(result.timed_out);
        CHECK(result.work <= 10'100);
        REQUIRE(result.solution);
        CHECK(result.solution->values == std::vector<Real>{1.0, 0.0});
    }
}

TEST_CASE("LocalMIP keeps free and unbounded columns finite", "[mip][heuristics]") {
    // min z over z free, n integer and free, s >= 0 without an upper bound:
    // z + 2 n = 7.5, n - s <= 1, z >= -100 as a row.
    LpProblem model;
    model.num_cols = 3;
    model.num_rows = 4;
    model.obj = {1.0, 0.0, 0.0};
    model.col_type = {VarType::Continuous, VarType::Integer, VarType::Continuous};
    model.col_lower = {-kInf, -kInf, 0.0};
    model.col_upper = {kInf, kInf, kInf};
    model.row_lower = {7.5, -kInf, -100.0, -kInf};
    model.row_upper = {7.5, 1.0, kInf, kInf};
    model.matrix = SparseMatrix(
        4, 3, {{0, 0, 1.0}, {0, 1, 2.0}, {1, 1, 1.0}, {1, 2, -1.0}, {2, 0, 1.0}, {3, 1, 1.0}});
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        CAPTURE(seed);
        const auto result =
            heuristic_detail::runPreRootLocalMip(model, seed, {}, 5'000'000, 500'000);
        REQUIRE(result.solution);
        CHECK(
            std::ranges::all_of(result.solution->values, [](Real v) { return std::isfinite(v); }));
        CHECK(pointHoldsModel(model, result.solution->values));
    }
}

TEST_CASE("MipSolver: LocalMIP before the root LP", "[mip][heuristics]") {
    const LpProblem model = cycleModel(30, 12.0);
    struct Outcome {
        std::vector<std::pair<std::string, Real>> points;
        Real objective = 0.0;
    };
    const auto solve = [&](bool jump, bool local_mip, bool improve, bool presolve) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(presolve);
        solver.setSymmetryEnabled(false);
        solver.setNumThreads(1);
        solver.setPreRootFeasibilityJumpEnabled(jump);
        solver.setPreRootFeasibilityJumpObjectiveWork(0);
        solver.setPreRootLocalMipEnabled(local_mip);
        solver.setPreRootLocalMipImprove(improve);
        Outcome outcome;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
            CHECK(pointHoldsModel(model, x));
            outcome.points.emplace_back(source, -std::accumulate(x.begin(), x.end(), 0.0));
        });
        solver.load(model);
        const auto result = solver.solve();
        CHECK(result.status == Status::Optimal);
        outcome.objective = result.objective;
        return outcome;
    };

    CHECK(MipSolver{}.getPreRootLocalMipEnabled());
    CHECK_FALSE(MipSolver{}.getPreRootLocalMipImprove());
    for (const bool presolve : {false, true}) {
        CAPTURE(presolve);
        // Without the jump there is no point, so it runs.
        const auto alone = solve(false, true, false, presolve);
        REQUIRE_FALSE(alone.points.empty());
        CHECK(alone.points.front().first == "pre_root_local_mip");
        CHECK_THAT(alone.objective, WithinAbs(-15.0, 1e-9));

        const auto count = [](const Outcome& outcome) {
            return std::ranges::count(outcome.points, "pre_root_local_mip",
                                      &std::pair<std::string, Real>::first);
        };
        CHECK(count(solve(false, false, true, presolve)) == 0);
        // The jump has a point: it runs only when it is to improve on that.
        const auto after = solve(true, true, false, presolve);
        REQUIRE_FALSE(after.points.empty());
        CHECK(after.points.front().first == "pre_root_feasibility_jump");
        CHECK(count(after) == 0);
        const auto improved = solve(true, true, true, presolve);
        CHECK_THAT(improved.objective, WithinAbs(-15.0, 1e-9));
        CHECK(improved.points.front() == after.points.front());
        for (std::size_t k = 1; k < improved.points.size(); ++k) {
            CHECK(improved.points[k].second < improved.points[k - 1].second);
        }
        if (after.points.front().second > -15.0) {
            CHECK(count(improved) == 1);
        }
    }
}

TEST_CASE("MipSolver: an integral root LP no better than the incumbent does not replace it",
          "[mip][heuristics]") {
    // One of three binaries at 1, each at cost 1: every point has the same objective, so
    // the root LP's vertex ties with the jump's point, whichever that is (#1099).
    LpProblem model;
    model.num_cols = 3;
    model.num_rows = 1;
    model.obj.assign(3, 1.0);
    model.col_type.assign(3, VarType::Binary);
    model.col_lower.assign(3, 0.0);
    model.col_upper.assign(3, 1.0);
    model.row_lower = {1.0};
    model.row_upper = {1.0};
    model.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setNumThreads(1);
    std::vector<std::pair<std::string, std::vector<Real>>> points;
    solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
        points.emplace_back(source, x);
    });
    solver.load(model);
    const auto result = solver.solve();
    CHECK(result.status == Status::Optimal);
    CHECK(result.objective == 1.0);
    CHECK(result.best_bound <= result.objective);
    REQUIRE(points.size() == 1);
    CHECK(points.front().first == "pre_root_feasibility_jump");
    CHECK(result.solution == points.front().second);
}

TEST_CASE("MipSolver: LocalMIP takes little work on a tiny model", "[mip][heuristics]") {
    // 2 x + 2 y = 7 has no integer point.
    LpProblem model;
    model.num_cols = 2;
    model.num_rows = 1;
    model.obj = {1.0, 1.0};
    model.col_type = {VarType::Integer, VarType::Integer};
    model.col_lower = {0.0, 0.0};
    model.col_upper = {10.0, 10.0};
    model.row_lower = {7.0};
    model.row_upper = {7.0};
    model.matrix = SparseMatrix(1, 2, {{0, 0, 2.0}, {0, 1, 2.0}});
    const auto work = [&](bool local_mip) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setSymmetryEnabled(false);
        solver.setNumThreads(1);
        solver.setPreRootLocalMipEnabled(local_mip);
        solver.load(model);
        const auto result = solver.solve();
        CHECK(result.status == Status::Infeasible);
        return result.work_units;
    };
    // At most 200000 visits a nonzero, in millions, and the last step over that.
    const double spent = work(true) - work(false);
    CHECK(spent > 0.0);
    CHECK(spent < 0.41);
}

TEST_CASE("A root deadline keeps the pre-root Feasibility Jump incumbent",
          "[mip][heuristics][time_limit]") {
    const bool presolve = GENERATE(false, true);
    LpProblem model;
    model.num_cols = 5;
    model.num_rows = 3;
    model.obj = {1.0, 1.0, 1.0, 0.0, 2.0};
    model.obj_offset = 5.0;
    model.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::SemiContinuous,
                      VarType::Continuous};
    model.col_lower = {0.0, 0.0, 0.0, 0.0, 3.0};
    model.col_upper = {1.0, 1.0, 1.0, 4.0, 3.0};
    model.col_semi_lower = {0.0, 0.0, 0.0, 2.0, 0.0};
    model.row_lower = {1.0, 1.0, 1.0};
    model.row_upper = {kInf, kInf, kInf};
    model.matrix = SparseMatrix(
        3, 5, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 1, 1.0}, {1, 2, 1.0}, {2, 0, 1.0}, {2, 2, 1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(presolve);
    solver.setSymmetryEnabled(false);
    solver.setNumThreads(1);
    solver.load(model);
    std::vector<Real> first;
    solver.setIncumbentObserver([&](const std::vector<Real>& point, const std::string& source) {
        REQUIRE(source == "pre_root_feasibility_jump");
        first = point;
        // Expire the deadline at publication so the test needs no timed race.
        solver.setTimeLimit(0.0);
    });

    const auto result = solver.solve();
    REQUIRE(result.status == Status::TimeLimit);
    CHECK(result.best_bound == 11.0);  // the offset and the fixed column
    CHECK(result.gap == (13.0 - 11.0) / 13.0);
    CHECK(result.lp_iterations == 0);
    CHECK(result.solution == first);
    REQUIRE(pointHoldsModel(linearizeModelFeatures(model), result.solution));
    CHECK(result.solution[4] == 3.0);
    CHECK(result.objective == 13.0);
}

TEST_CASE("MipSolver: scheduled cut rounds make progress at a flat objective",
          "[mip][cuts][domain]") {
    const bool scheduled = GENERATE(false, true);
    const bool recheck = GENERATE(false, true);
    CAPTURE(scheduled, recheck);
    // Each row yields x + y >= 1. The family cap admits only one row per
    // round. Without rechecking, extra pairs let separation discover fresh
    // cuts on each pass. Every feasible LP point has the same cost.
    LpProblem model;
    model.num_rows = recheck ? 3 : 9;
    model.num_cols = 2 * model.num_rows;
    model.obj.assign(model.num_cols, 0.0);
    model.col_lower.assign(model.num_cols, 0.0);
    model.col_upper.assign(model.num_cols, 1.0);
    model.col_type.assign(model.num_cols, VarType::Binary);
    model.row_lower.assign(model.num_rows, 0.5);
    model.row_upper.assign(model.num_rows, kInf);
    std::vector<Triplet> coefficients;
    for (Index row = 0; row < model.num_rows; ++row) {
        coefficients.push_back({row, 2 * row, 1.0});
        coefficients.push_back({row, 2 * row + 1, 1.0});
    }
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, coefficients);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setNumThreads(1);
    solver.setRootCutPropagationEnabled(true);
    solver.setPropagationSchedulerEnabled(scheduled);
    solver.setRootCutRecheck(recheck);
    solver.setRootCutOrthogonalSelection(false);  // the default before #874
    solver.setMaxCutsPerRound(1);
    solver.setMaxCutRounds(4);
    solver.setRootCutLimits({});  // the mode's own, the defaults before #778
    solver.setPathCuts(false);
    solver.setCutEffortMode(CutEffortMode::Conservative);
    for (Int f = 1; f < static_cast<Int>(CutFamily::Count); ++f) {
        const auto family = static_cast<CutFamily>(f);
        solver.setCutFamilyEnabled(family, family == CutFamily::Gomory);
    }
    solver.load(model);

    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == 0.0);
    CHECK(result.best_bound == 0.0);
    CHECK(solver.getCutStats().root_rounds == (scheduled ? 3 : 2));
    CHECK(solver.getCutStats().root_cuts_added == (scheduled ? 3 : 2));
}

TEST_CASE("MipSolver: deterministic heuristic mode reproduces with same seed",
          "[mip][heuristics]") {
    auto lp = buildRootFractionalHeuristicMip();

    MipSolver solver_a;
    solver_a.setVerbose(false);
    solver_a.setCutsEnabled(false);
    solver_a.setNodeLimit(1);
    solver_a.setParallelMode(ParallelMode::Deterministic);
    solver_a.setHeuristicSeed(1234);
    solver_a.load(lp);
    auto result_a = solver_a.solve();

    MipSolver solver_b;
    solver_b.setVerbose(false);
    solver_b.setCutsEnabled(false);
    solver_b.setNodeLimit(1);
    solver_b.setParallelMode(ParallelMode::Deterministic);
    solver_b.setHeuristicSeed(1234);
    solver_b.load(lp);
    auto result_b = solver_b.solve();

    REQUIRE((result_a.status == Status::NodeLimit || result_a.status == Status::Optimal));
    REQUIRE((result_b.status == Status::NodeLimit || result_b.status == Status::Optimal));
    CHECK_THAT(result_a.objective, WithinAbs(result_b.objective, 1e-9));
    REQUIRE(result_a.solution.size() == result_b.solution.size());
    for (size_t i = 0; i < result_a.solution.size(); ++i) {
        CHECK_THAT(result_a.solution[i], WithinAbs(result_b.solution[i], 1e-9));
    }
}

TEST_CASE("MipSolver: opportunistic heuristic mode solves", "[mip][heuristics]") {
    auto lp = buildRootFractionalHeuristicMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setNodeLimit(1);
    solver.setParallelMode(ParallelMode::Opportunistic);
    solver.setHeuristicSeed(7);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::NodeLimit || result.status == Status::Optimal));
    REQUIRE(!result.solution.empty());
    CHECK(result.solution[0] >= 0.0);
    CHECK(result.solution[0] <= 4.6 + 1e-6);
}

TEST_CASE("MipSolver: conflict learning learns and reuses no-goods", "[mip][conflicts]") {
    auto lp = buildConflictLearningMip();

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setNodeLimit(128);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK(result.status == Status::Infeasible);
    const auto& cstats = solver.getConflictStats();
    CHECK(cstats.learned >= 1);
    CHECK(cstats.lp_infeasible_conflicts >= 1);
    CHECK(cstats.minimized_literals >= 0);
}

TEST_CASE("MipSolver: conflict learning preserves feasible optimum", "[mip][conflicts]") {
    auto lp = buildBranchingMip();

    MipSolver with_conflicts;
    with_conflicts.setVerbose(false);
    with_conflicts.setCutsEnabled(false);
    with_conflicts.setConflictsEnabled(true);
    with_conflicts.load(lp);
    const auto with_result = with_conflicts.solve();

    MipSolver without_conflicts;
    without_conflicts.setVerbose(false);
    without_conflicts.setCutsEnabled(false);
    without_conflicts.setConflictsEnabled(false);
    without_conflicts.load(lp);
    const auto without_result = without_conflicts.solve();

    REQUIRE(with_result.status == Status::Optimal);
    REQUIRE(without_result.status == Status::Optimal);
    CHECK_THAT(with_result.objective, WithinAbs(without_result.objective, 1e-9));
}

TEST_CASE("Conflict watches agree with a scan across sibling paths and eviction",
          "[mip][conflicts]") {
    const std::vector<BranchDecision> interval = {{0, 3, false}, {0, 5, true}, {1, 2, false}};
    const std::vector<BranchDecision> singleton = {{2, 7, true}};
    // Same condition with a strict threshold, as used for ray-shortened clauses.
    const std::vector<BranchDecision> exact = {{2, 7, true}};
    const std::vector<BranchDecision> replacement = {{1, 2, false}};
    const std::vector<BranchDecision> spread = {{0, 3, false}, {1, 2, false}, {2, 7, true}};
    const std::vector<BranchDecision> shared = {{0, 3, false}, {1, 2, false}, {1, 4, true}};
    PathWatchIndex watches;
    struct Entry {
        PathWatchIndex::Id id;
        PathWatchIndex::Slot slot;
        std::span<const BranchDecision> literals;
        Real tolerance;
    };
    std::vector<Entry> active;
    PathWatchIndex::Id last_id = 0;
    const auto add = [&](std::span<const BranchDecision> literals, Real tolerance) {
        ++last_id;
        active.push_back({last_id, watches.add(last_id, literals, tolerance), literals, tolerance});
        return last_id;
    };
    const auto remove = [&](PathWatchIndex::Id id) {
        const auto entry = std::ranges::find(active, id, &Entry::id);
        watches.remove(entry->slot);
        active.erase(entry);
    };
    const auto interval_id = add(interval, 1e-9);
    const auto exact_id = add(exact, 0.0);
    const auto singleton_id = add(singleton, 1e-9);
    struct PathBound {
        Index col;
        Real lower;
        Real upper;
    };
    const auto check = [&](std::initializer_list<PathBound> path) {
        std::vector<Index> columns;
        for (const auto& bound : path) {
            columns.push_back(bound.col);
        }
        const auto entails = [&](const BranchDecision& lit, Real tolerance) {
            const auto bound = std::ranges::find(path, lit.variable, &PathBound::col);
            return bound != path.end() && (lit.is_upper ? bound->upper <= lit.bound + tolerance
                                                        : bound->lower >= lit.bound - tolerance);
        };
        const auto expected = std::ranges::find_if(active, [&](const Entry& entry) {
            return std::ranges::all_of(
                entry.literals, [&](const auto& lit) { return entails(lit, entry.tolerance); });
        });
        const auto result = watches.findTriggered(columns, entails);
        CHECK(result.triggered ==
              (expected == active.end() ? std::nullopt : std::optional(expected->id)));
        return result;
    };

    CHECK(check({{3, 0, 1}}).candidates == 0);
    const auto failed_watch = check({{0, 3, 6}, {1, 2, 4}});
    CHECK(failed_watch.body_scans == 0);
    CHECK(failed_watch.literal_checks == 2);
    // Both initial watches share column 0. Move one to the absent column 1,
    // then revisit a sibling whose relaxed upper bound blocks the other.
    CHECK(check({{0, 3, 5}}).body_scans == 1);
    CHECK(check({{0, 3, 6}, {1, 2, 4}}).body_scans == 0);
    CHECK(check({{1, 2, 4}, {0, 3, 5}, {2, 0, 7}}).triggered == interval_id);
    CHECK(check({{2, 0, 7.0 + 5e-10}}).triggered == singleton_id);
    CHECK(check({{2, 0, 7}}).triggered == exact_id);

    remove(interval_id);
    CHECK(check({{0, 3, 5}, {1, 2, 4}}).candidates == 0);
    const auto replacement_id = add(replacement, 1e-9);
    CHECK(check({{0, 3, 5}, {1, 2, 4}}).triggered == replacement_id);
    CHECK(check({{1, 2, 4}, {2, 0, 7}}).triggered == exact_id);

    add(spread, 1e-9);
    const auto shared_id = add(shared, 1e-9);
    remove(replacement_id);
    // Move the first watch to a new column in spread and to the column of
    // the other watch in shared. Neither clause should still visit column 0.
    CHECK(check({{0, 3, 5}, {1, 2, 5}}).body_scans == 2);
    CHECK(check({{0, 3, 5}}).candidates == 0);
    CHECK(check({{0, 3, 5}, {1, 2, 4}}).triggered == shared_id);
}

TEST_CASE("Watched clauses act as in a scan of all of them", "[mip][conflicts]") {
    // Random clauses over a few whole columns, read in domains that start at the
    // base bounds and get tighter by random changes and by the clauses. Clauses
    // come and go between the domains.
    constexpr Index kColumns = 12;
    constexpr Real kTop = 3.0;
    std::mt19937 random(1194);
    const auto draw = [&](Int count) { return static_cast<Int>(random() % count); };
    std::vector<Real> base_lower(kColumns, 0.0);
    std::vector<Real> base_upper(kColumns, kTop);
    base_lower[0] = 1.0;  // so that the base entails some literals
    base_upper[1] = 1.0;
    std::vector<VarType> types(kColumns, VarType::Integer);
    types[2] = VarType::Continuous;  // a clause never sets its bounds

    struct Clause {
        ClauseWatchIndex::Id id;
        ClauseWatchIndex::Slot slot;
        std::vector<BranchDecision> literals;
    };
    // What a read gave: the clause and, unless it closed the domain, the bound.
    using Act = std::tuple<ClauseWatchIndex::Id, Index, bool, Real>;
    struct Domain {
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::vector<Index> changes;
        void set(const BoundEndpoint& bound) {
            (bound.is_upper ? upper : lower)[bound.col] = bound.value;
            changes.push_back(bound.col);
        }
    };
    std::vector<Clause> pool;
    ClauseWatchIndex watches;
    const auto evaluate = [&](const Clause& clause, const Domain& domain) {
        return evaluateBoundConflict(clause.literals, {}, domain.lower, domain.upper, types);
    };
    // One read of a clause that may act. Returns false if it closed the domain.
    const auto read = [&](const Clause& clause, Domain& domain, std::vector<Act>& acts) {
        const auto inference = evaluate(clause, domain);
        if (!inference) {
            return true;
        }
        if (!inference->tightening) {
            acts.emplace_back(clause.id, -1, false, 0.0);
            return false;
        }
        const auto& [col, is_upper, value] = *inference->tightening;
        acts.emplace_back(clause.id, col, is_upper, value);
        domain.set(*inference->tightening);
        return domain.lower[col] <= domain.upper[col];
    };

    ClauseWatchIndex::Id last_id = 0;
    std::size_t acted = 0;
    std::size_t closed = 0;
    std::size_t taken = 0;
    std::size_t scanned = 0;
    for (Int round = 0; round < 3000; ++round) {
        for (Int change = draw(4); change > 0; --change) {
            if (pool.size() > 60 || (!pool.empty() && draw(3) == 0)) {
                const auto victim = pool.begin() + draw(static_cast<Int>(pool.size()));
                watches.remove(victim->slot);
                pool.erase(victim);
                continue;
            }
            std::vector<BranchDecision> literals;
            for (Int i = draw(5); i >= 0; --i) {
                const bool is_upper = draw(2) == 0;
                literals.push_back({.variable = draw(kColumns),
                                    .bound = draw(3) + (is_upper ? 0.0 : 1.0) + 0.5 * draw(2),
                                    .is_upper = is_upper});
            }
            ++last_id;
            auto& clause = pool.emplace_back(Clause{last_id, 0, std::move(literals)});
            clause.slot = watches.add(last_id, clause.literals);
        }

        Domain scan{base_lower, base_upper, {}};
        Domain watched = scan;
        std::vector<Act> scan_acts;
        std::vector<Act> watched_acts;
        watches.beginLoop(base_lower, base_upper);
        std::size_t noted = 0;
        std::uint64_t reads = 0;
        const auto note = [&] {
            for (; noted < watched.changes.size(); ++noted) {
                const Index col = watched.changes[noted];
                watches.noteChange(col, watched.lower, watched.upper, reads);
            }
        };
        bool open = true;
        for (Int pass = 0; open && pass < 6; ++pass) {
            // Stands for the rows: both domains get the same changes.
            for (Int i = draw(5); i > 0; --i) {
                const Index col = draw(kColumns);
                const bool is_upper = draw(2) == 0;
                const Real value = is_upper ? scan.upper[col] - 1.0 : scan.lower[col] + 1.0;
                if (scan.lower[col] < scan.upper[col]) {
                    scan.set({col, is_upper, value});
                    watched.set({col, is_upper, value});
                }
            }
            bool scan_open = true;
            for (std::size_t i = 0; scan_open && i < pool.size(); ++i) {
                ++scanned;
                scan_open = read(pool[i], scan, scan_acts);
            }
            watches.beginPass();
            note();
            while (open) {
                const auto slot = watches.take();
                if (!slot) {
                    break;
                }
                ++taken;
                const auto clause =
                    std::ranges::lower_bound(pool, watches.id(*slot), {}, &Clause::id);
                REQUIRE(clause != pool.end());
                REQUIRE(clause->slot == *slot);
                open = read(*clause, watched, watched_acts);
                note();
            }
            REQUIRE(open == scan_open);
            REQUIRE(watched_acts == scan_acts);
            REQUIRE(watched.lower == scan.lower);
            REQUIRE(watched.upper == scan.upper);
        }
        acted += scan_acts.size();
        closed += !open;
    }
    CHECK(acted > 1000);
    CHECK(closed > 100);
    CHECK(taken < scanned / 2);
}

TEST_CASE("A watched clause that is kept is taken in the next pass", "[mip][conflicts]") {
    const std::vector<BranchDecision> pair = {{0, 1, false}, {1, 1, false}};
    const std::vector<BranchDecision> unit = {{2, 1, false}};
    const std::vector<Real> base_lower(3, 0.0);
    const std::vector<Real> base_upper(3, 1.0);
    ClauseWatchIndex watches;
    const auto pair_slot = watches.add(1, pair);
    const auto unit_slot = watches.add(2, unit);
    watches.beginLoop(base_lower, base_upper);
    std::uint64_t reads = 0;

    watches.beginPass();
    const std::vector<Real> lower = {1.0, 0.0, 0.0};
    watches.noteChange(0, lower, base_upper, reads);
    CHECK(watches.take() == pair_slot);
    watches.keep(pair_slot);
    // The base leaves this one a single open literal, so every pass takes it.
    CHECK(watches.take() == unit_slot);
    CHECK_FALSE(watches.take());

    watches.beginPass();
    CHECK(watches.take() == pair_slot);
    CHECK(watches.take() == unit_slot);
    CHECK_FALSE(watches.take());

    // The next loop knows nothing of this one.
    watches.beginLoop(base_lower, base_upper);
    watches.beginPass();
    CHECK(watches.take() == unit_slot);
    CHECK_FALSE(watches.take());
}

TEST_CASE("MipSolver: watched no-goods preserve age purging", "[mip][conflicts]") {
    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setConflictWatchesEnabled(false);
    solver.load(buildSearchStagnationMip());

    const auto scan = solver.solve();
    const auto stats = solver.getConflictStats();
    REQUIRE(scan.status == Status::Infeasible);
    REQUIRE(stats.purged > 0);

    solver.setConflictWatchesEnabled(true);
    const auto watched = solver.solve();
    const auto& watched_stats = solver.getConflictStats();
    CHECK(watched.status == scan.status);
    CHECK(watched.nodes == scan.nodes);
    CHECK(watched.lp_iterations == scan.lp_iterations);
    CHECK(watched_stats.learned == stats.learned);
    CHECK(watched_stats.reused == stats.reused);
    CHECK(watched_stats.purged == stats.purged);
    CHECK(watched_stats.watch_candidates > 0);
}

TEST_CASE("MipSolver: tracking bound reasons preserves pre-LP search", "[mip][reasons]") {
    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It tracks the reasons itself.
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPreLpPropagationEnabled(true);
    solver.load(buildSearchStagnationMip());
    const auto baseline = solver.solve();
    const auto stats = solver.getLpStats();
    REQUIRE(baseline.status == Status::Infeasible);
    REQUIRE(stats.pre_lp_propagation_calls > 1);

    solver.setBoundReasonsEnabled(true);
    const auto recorded = solver.solve();
    CHECK(recorded.status == baseline.status);
    CHECK(recorded.nodes == baseline.nodes);
    CHECK(recorded.lp_iterations == baseline.lp_iterations);
    CHECK(solver.getLpStats().pre_lp_propagation_calls == stats.pre_lp_propagation_calls);
    CHECK(solver.getLpStats().pre_lp_propagation_pruned == stats.pre_lp_propagation_pruned);
}

TEST_CASE("MipSolver: bound conflicts learn and tighten serial nodes", "[mip][conflicts]") {
    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setNodePropagationLoopEnabled(false);  // Its rows leave the clauses no bound.
    solver.setConflictWatchesEnabled(false);
    solver.load(buildSearchStagnationMip());

    REQUIRE(solver.solve().status == Status::Infeasible);
    CHECK(solver.getConflictStats().bound_conflicts_learned == 0);
    CHECK(solver.getConflictStats().bound_conflict_tightenings == 0);

    solver.setBoundConflictLearningEnabled(true);
    REQUIRE(solver.solve().status == Status::Infeasible);
    const auto learned = solver.getConflictStats();
    REQUIRE(learned.bound_conflicts_learned > 0);
    CHECK(learned.bound_conflict_tightenings > 0);
    const auto& work = solver.getReasonWork();
    CHECK(work.loads == 0);
    CHECK(work.analyzed == 0);
    CHECK(learned.bound_literal_checks == 0);

    solver.setConflictBenchStats(true);
    REQUIRE(solver.solve().status == Status::Infeasible);
    const auto counted = solver.getConflictStats();
    CHECK(counted.bound_conflicts_learned == learned.bound_conflicts_learned);
    CHECK(counted.bound_conflict_tightenings == learned.bound_conflict_tightenings);
    CHECK(work.loads > 0);
    CHECK(work.bounds > 0);
    CHECK(work.supports > 0);
    CHECK(work.scanned > 0);
    CHECK(work.analyzed > 0);
    CHECK(counted.bound_literal_checks > 0);

    solver.setConflictBenchStats(false);
    REQUIRE(solver.solve().status == Status::Infeasible);
    CHECK(work.loads == 0);
    CHECK(work.bounds == 0);

    solver.setConflictWatchesEnabled(true);
    REQUIRE(solver.solve().status == Status::Infeasible);
    const auto watched = solver.getConflictStats();
    CHECK(watched.bound_conflicts_learned == learned.bound_conflicts_learned);
    CHECK(watched.bound_conflict_tightenings == learned.bound_conflict_tightenings);
    CHECK(watched.bound_conflict_cutoffs == learned.bound_conflict_cutoffs);
    CHECK(watched.pruned == learned.pruned);
}

TEST_CASE("MipSolver: bound conflicts preserve a feasible optimum", "[mip][conflicts]") {
    auto lp = buildSearchStagnationMipWithEscape();

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setNodePropagationLoopEnabled(false);  // Its rows leave the clauses no bound.
    solver.load(lp);
    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    CHECK_THAT(baseline.objective, WithinAbs(1.0, 1e-9));

    solver.setBoundConflictLearningEnabled(true);
    const auto learned = solver.solve();
    REQUIRE(learned.status == Status::Optimal);
    CHECK_THAT(learned.objective, WithinAbs(baseline.objective, 1e-9));
    CHECK(solver.getConflictStats().bound_conflict_tightenings > 0);

    lp.col_type.back() = VarType::Continuous;
    solver.load(lp);
    const auto mixed = solver.solve();
    REQUIRE(mixed.status == Status::Optimal);
    CHECK_THAT(mixed.objective, WithinAbs(baseline.objective, 1e-9));
    const auto& stats = solver.getConflictStats();
    CHECK(stats.bound_conflicts_learned > 0);
    CHECK(stats.bound_conflict_tightenings > 0);
    CHECK(stats.bound_conflict_literals < stats.bound_conflict_path_literals);
}

TEST_CASE("MipSolver: the conflict back-off learns at fewer nodes while conflicts give little",
          "[mip][conflicts]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setNodePropagationLoopEnabled(false);  // Its rows leave the clauses no bound.
    solver.load(buildSearchStagnationMip());
    REQUIRE(solver.solve().status == Status::Infeasible);
    const auto always = solver.getConflictStats();
    CHECK(always.back_off_nodes == 0);

    REQUIRE(always.bound_conflict_tightenings > 20);

    solver.setConflictBackOffEnabled(true);
    const auto solve = [&](std::uint64_t window) {
        test::MipSolverConflictAccess::setBackOffWindow(solver, window);
        REQUIRE(solver.solve().status == Status::Infeasible);
        return solver.getConflictStats();
    };
    // Every window ends before 20 tightenings: the interval grows to its limit.
    const auto quiet = solve(1);
    CHECK(quiet.back_off_nodes > 0);
    CHECK(quiet.back_off_quiet > quiet.back_off_nodes / 2);
    CHECK(quiet.back_off_raised == 6);
    CHECK(quiet.back_off_reset == 0);
    CHECK(quiet.learned > 0);
    CHECK(quiet.learned < always.learned / 2);

    // The first window has too few, a later one enough.
    const auto reset = solve(6000);
    CHECK(reset.back_off_raised == 1);
    CHECK(reset.back_off_reset == 1);
    CHECK(reset.back_off_quiet > 0);
    CHECK(reset.back_off_quiet < reset.back_off_nodes / 2);

    // No window ends without them: all is learned as with the option off.
    const auto steady = solve(1'000'000);
    CHECK(steady.back_off_nodes > 0);
    CHECK(steady.back_off_quiet == 0);
    CHECK(steady.learned == always.learned);
    CHECK(steady.bound_conflict_tightenings == always.bound_conflict_tightenings);

    solver.load(buildSearchStagnationMipWithEscape());
    for (const std::uint64_t window : {1, 1000}) {
        test::MipSolverConflictAccess::setBackOffWindow(solver, window);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(1.0, 1e-9));
        CHECK(solver.getConflictStats().back_off_quiet > 0);
    }

    // For one thread only.
    solver.setParallelConflicts(true);
    solver.setNumThreads(2);
    test::MipSolverConflictAccess::setBackOffWindow(solver, 1);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getConflictStats().back_off_nodes == 0);
    CHECK(solver.getReasonWork().loads == 0);
}

TEST_CASE("MipSolver: learned and aged conflict activity changes a tree branch",
          "[mip][conflicts][branching]") {
    enum : Index { r, x, y, w, z, num_cols };
    // ROOT takes r=0.25. The r=0 subtree learns two conflicts on y, one
    // for each endpoint. Then r=w=1 has y=0.5 and the specified fractional x.
    const Real x_fraction = GENERATE(0.167, 0.2);
    LpProblem lp;
    lp.num_cols = num_cols;
    lp.obj = {1.0, 0.1, 0.01, 0.05, 1.5};
    lp.col_lower.assign(num_cols, 0.0);
    lp.col_upper.assign(num_cols, 1.0);
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary,
                   VarType::Continuous};
    lp.num_rows = 6;
    lp.row_lower = {0.25, -0.5, -x_fraction, 0.5, -0.5, -kInf};
    lp.row_upper = {kInf, kInf, kInf, kInf, kInf, 0.75};
    lp.matrix = SparseMatrix(6, num_cols,
                             {{0, r, 1.0},
                              {0, z, 1.0},
                              {1, w, 1.0},
                              {1, r, -1.0},
                              {2, x, 1.0},
                              {2, w, -2 * x_fraction},
                              {3, y, 1.0},
                              {3, r, 0.5},
                              {4, y, 1.0},
                              {4, w, -1.0},
                              {5, y, 1.0},
                              {5, r, -0.25}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    // The tree below is this score's, not the default's (#915).
    solver.setBranchScoreMode(BranchScoreMode::LargerGain);
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setIncumbentDive(0);  // The r=0 subtree has to come first.
    solver.setPlungeControls(1, 1.0);
    solver.setDirectionalInferenceEnabled(true);
    solver.setGapTolerance(0.0);
    solver.setNodeLimit(8);  // Visit only the first child of r=w=1.
    solver.load(lp);

    const auto down_children = [&](Index col) {
        const auto& down = solver.getBranchInferenceStats()[col].down;
        return down.samples + down.cutoffs + down.skipped;
    };
    solver.setConflictsEnabled(false);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(down_children(x) == 1);
    CHECK(down_children(y) == 1);
    const auto baseline = solver.getBranchingStats();

    solver.setConflictsEnabled(true);
    solver.setConflictActivityBranchingEnabled(true);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getConflictStats().learned == 4);
    // Two fresh bumps give y a score of 5/6. Aging across the intervening
    // nodes leaves it below 0.833 but above 0.8. Only x's fractional value
    // differs between the two cases, giving it score 0.833 or 0.8.
    const bool y_wins = x_fraction == 0.2;
    CHECK(down_children(x) == (y_wins ? 0 : 1));
    CHECK(down_children(y) == (y_wins ? 2 : 1));
    CHECK(solver.getBranchingStats().pseudocost_updates_tree == baseline.pseudocost_updates_tree);
}

TEST_CASE("MipSolver: watched no-goods preserve serial reuse across solves", "[mip][conflicts]") {
    // Minimizing x first branches on y=0.5. Both y children then take x=0.5.
    // The x>=1 child is LP-infeasible independently of y, so a ray-shortened
    // clause learned on the first side can prune it on the other side.
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {0.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 3;
    lp.row_lower = {0.5, -0.5, -kInf};
    lp.row_upper = {kInf, kInf, 0.5};
    lp.matrix =
        SparseMatrix(3, 2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, -1.0}, {1, 1, 1.0}, {2, 1, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setConflictRayShorteningEnabled(true);
    solver.setConflictBenchStats(true);
    solver.setConflictWatchesEnabled(false);
    solver.load(lp);
    const auto scan = solver.solve();
    const auto stats = solver.getConflictStats();
    REQUIRE(scan.status == Status::Infeasible);
    REQUIRE(stats.ray_reused > 0);
    CHECK(stats.watch_candidates == 0);
    CHECK(stats.linear_clause_checks > 0);
    CHECK(stats.linear_literal_checks >= stats.linear_clause_checks);
    REQUIRE(stats.root_bound_before_tree.has_value());
    CHECK_THAT(*stats.root_bound_before_tree, WithinAbs(0.0, 1e-9));

    solver.setConflictWatchesEnabled(true);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto watched = solver.solve();
        const auto& watched_stats = solver.getConflictStats();
        CHECK(watched.status == scan.status);
        CHECK(watched.objective == scan.objective);
        CHECK(watched.nodes == scan.nodes);
        CHECK(watched.lp_iterations == scan.lp_iterations);
        CHECK(watched_stats.learned == stats.learned);
        CHECK(watched_stats.reused == stats.reused);
        CHECK(watched_stats.pruned == stats.pruned);
        CHECK(watched_stats.purged == stats.purged);
        CHECK(watched_stats.ray_shortened == stats.ray_shortened);
        CHECK(watched_stats.ray_reused == stats.ray_reused);
        CHECK(watched_stats.watch_candidates > 0);
        CHECK(watched_stats.linear_clause_checks == 0);
        CHECK(watched_stats.linear_literal_checks == 0);
    }

    solver.setConflictsEnabled(false);
    CHECK(solver.solve().status == scan.status);
    CHECK(solver.getConflictStats().learned == 0);
    CHECK(solver.getConflictStats().watch_candidates == 0);
    solver.setConflictsEnabled(true);
    solver.setNumThreads(2);
    CHECK(solver.solve().status == scan.status);
    if (MipSolver::searchThreads(2) > 1) {
        CHECK(solver.getConflictStats().learned == 0);
        CHECK(solver.getConflictStats().watch_candidates == 0);
    }
}

TEST_CASE("MipSolver: a checked LP ray drops an irrelevant branch bound", "[mip][conflicts]") {
    // Root y=0.5 is the only fractional column. In y=0 the LP takes x=u=0.5.
    // Branching up on x is infeasible independently of y. The y=1 sibling
    // can take x=u=0, which is the global optimum.
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {1.0, 0.4, 1.2};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous};
    lp.col_names = {"y", "x", "u"};
    lp.num_rows = 3;
    lp.row_lower = {0.5, 0.5, -kInf};
    lp.row_upper = {kInf, kInf, 0.5};
    lp.matrix =
        SparseMatrix(3, 3, {{0, 0, 1.0}, {0, 2, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 1, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setNumThreads(1);
    solver.setObjectivePropagationEnabled(false);  // It prunes the ray's node (#233).
    solver.setCutoffProbing(false);
    solver.setLpObjectiveCutoffEnabled(false);  // It stops the LP short of the ray (#889).
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getConflictStats().ray_qualified == 0);

    solver.setConflictRayShorteningEnabled(true);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(1.0, 1e-8));
    REQUIRE(result.solution.size() == 3);
    CHECK_THAT(result.solution[0], WithinAbs(1.0, 1e-8));
    CHECK_THAT(result.solution[1], WithinAbs(0.0, 1e-8));
    CHECK_THAT(result.solution[2], WithinAbs(0.0, 1e-8));
    CHECK(solver.getConflictStats().ray_shortened >= 1);
    CHECK(solver.getConflictStats().ray_literals_dropped >= 1);
}

TEST_CASE("MIP conflict proofs use and need the incumbent's bound on a column",
          "[mip][conflicts]") {
    // Two jobs of size 2 on one machine give t >= 4 on x0 = x1 = 1. That is
    // infeasible only under t <= 3, which an incumbent of 3 implies. x2 is
    // irrelevant.
    LpProblem model;
    model.num_cols = 4;
    model.obj = {0.0, 0.0, 0.0, 1.0};
    model.col_lower.assign(4, 0.0);
    model.col_upper = {1.0, 1.0, 1.0, kInf};
    model.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Continuous};
    model.num_rows = 1;
    model.row_lower = {-kInf};
    model.row_upper = {0.0};
    model.matrix = SparseMatrix(1, 4, {{0, 0, 2.0}, {0, 1, 2.0}, {0, 3, -1.0}});
    const std::vector<BranchDecision> path{{0, 1.0, false, 1}, {1, 1.0, false, 2}, {2, 0.0, true}};
    auto bounded = model.col_upper;
    bounded[3] = 3.0;

    const std::array<Real, 1> ray{1.0};
    auto clause = path;
    CHECK_FALSE(shortenConflictWithRay(model, ray, {}, model.col_lower, model.col_upper, clause));
    CHECK(clause.size() == 3);
    REQUIRE(shortenConflictWithRay(model, ray, {}, model.col_lower, bounded, clause));
    REQUIRE(clause.size() == 2);
    CHECK(clause[0].variable == 0);
    CHECK(clause[1].variable == 1);

    // With a multiplier of 1.5 the objective leaves -0.5 t, which only the
    // bound on t can price.
    const std::array<Real, 1> dual{-1.5};
    clause = path;
    CHECK_FALSE(
        shortenConflictWithCutoff(model, dual, {}, model.col_lower, model.col_upper, 3.0, clause));
    REQUIRE(shortenConflictWithCutoff(model, dual, {}, model.col_lower, bounded, 3.0, clause));
    CHECK(clause.size() == 2);
}

TEST_CASE("MIP conflict ray resolves the clause bounds it needs to the path", "[mip][conflicts]") {
    // x0 = x1 = 1 is infeasible. The path sets x0 and x2; the clauses
    // not(x2 = x3 = 1) and not(x3 = x1 = 0) then set x3 = 0 and x1 = 1.
    LpProblem model;
    model.num_cols = 5;
    model.obj.assign(5, 0.0);
    model.col_lower.assign(5, 0.0);
    model.col_upper.assign(5, 1.0);
    model.col_type.assign(5, VarType::Binary);
    model.num_rows = 1;
    model.row_lower = {-kInf};
    model.row_upper = {1.0};
    model.matrix = SparseMatrix(1, 5, {{0, 0, 1.0}, {0, 1, 1.0}});
    const std::vector<BranchDecision> path{{0, 1.0, false, 1}, {2, 1.0, false, 2}, {4, 0.0, true}};
    const std::array<std::vector<BranchDecision>, 2> clauses{
        {{{2, 1.0, false}, {3, 1.0, false}}, {{1, 0.0, true}, {3, 0.0, true}}}};

    auto lower = model.col_lower;
    auto upper = model.col_upper;
    lower[0] = lower[2] = 1.0;
    upper[4] = 0.0;
    ClauseBoundTrail trail;
    for (const auto& clause : clauses) {
        const auto inference = evaluateBoundConflict(clause, {}, lower, upper, model.col_type);
        REQUIRE(inference);
        REQUIRE(inference->tightening);
        const auto [col, is_upper, value] = *inference->tightening;
        Real& bound = is_upper ? upper[col] : lower[col];
        trail.record(*inference, bound);
        bound = value;
    }
    REQUIRE(lower[1] == 1.0);

    const std::array<Real, 1> ray{1.0};
    auto literals = path;
    CHECK_FALSE(shortenConflictWithRay(model, ray, {}, model.col_lower, model.col_upper, literals));
    CHECK_FALSE(shortenConflictWithClauseBounds(model, ray, {}, model.col_lower, model.col_upper,
                                                {}, literals));
    REQUIRE(shortenConflictWithClauseBounds(model, ray, {}, model.col_lower, model.col_upper, trail,
                                            literals));
    REQUIRE(literals.size() == 2);
    CHECK(literals[0].variable == 0);
    CHECK(literals[0].level == 1);
    CHECK(literals[1].variable == 2);
    CHECK(literals[1].bound == 1.0);
    CHECK_FALSE(literals[1].is_upper);
    CHECK(literals[1].level == 2);

    // A premise that the persistent box holds needs no literal.
    auto fixed = model.col_lower;
    fixed[2] = 1.0;
    literals = path;
    REQUIRE(
        shortenConflictWithClauseBounds(model, ray, {}, fixed, model.col_upper, trail, literals));
    REQUIRE(literals.size() == 1);
    CHECK(literals[0].variable == 0);

    // Without x2 on the path, its bound came from elsewhere: keep the path.
    literals = {path[0], path[2]};
    CHECK_FALSE(shortenConflictWithClauseBounds(model, ray, {}, model.col_lower, model.col_upper,
                                                trail, literals));
    CHECK(literals.size() == 2);
}

TEST_CASE("MIP conflict proofs explain reduced-cost fixings by the bounds they need",
          "[mip][conflicts]") {
    // min 2x + 3y + z over x in 0..5 and binary y, z, w, and p <= x. Under the
    // cutoff 6 with y = z = 1, 2x <= 2. The fixing x <= 1 needs y only, as
    // x >= 2 costs 4 + 3 > 6 without z.
    const bool integral = GENERATE(true, false);
    CAPTURE(integral);
    constexpr Index x = 0;
    constexpr Index y = 1;
    constexpr Index z = 2;
    constexpr Index w = 3;
    constexpr Index p = 4;
    LpProblem model;
    model.num_cols = 5;
    model.obj = {2.0, 3.0, 1.0, 0.0, 0.0};
    model.col_lower.assign(5, 0.0);
    model.col_upper = {5.0, 1.0, 1.0, 1.0, 5.0};
    model.col_type.assign(5, VarType::Binary);
    model.col_type[x] = integral ? VarType::Integer : VarType::Continuous;
    model.col_type[p] = VarType::Integer;
    model.num_rows = 1;
    model.row_lower = {-kInf};
    model.row_upper = {0.0};
    model.matrix = SparseMatrix(1, 5, {{0, x, -1.0}, {0, p, 1.0}});

    DomainPropagator dp;
    dp.load(model, true);
    dp.setBranchBound(y, false, 1.0, 1);
    dp.setBranchBound(w, false, 1.0, 2);
    dp.setBranchBound(z, false, 1.0, 3);
    const auto& trail = *dp.boundReasons();
    const std::array<BoundEndpoint, 1> fixing{{{x, true, 1.0}}};
    const std::array<Real, 1> dual{0.0};
    auto reasons = explainReducedCostBounds(model, dual, {}, trail, 6.0, fixing);
    REQUIRE(reasons.size() == 1);
    CHECK(reasons[0].scope.cutoff == 6.0);
    CHECK_FALSE(reasons[0].scope.node_local);
    std::vector<Index> needed;
    for (const auto id : reasons[0].supports) {
        CHECK(trail.reason(id).source == BoundReasonSource::Branch);
        needed.push_back(trail.reason(id).endpoint.col);
    }
    if (integral) {
        CHECK(needed == std::vector<Index>{y});
        CHECK(reasons[0].endpoint.value == 1.0);
        // x >= 1 costs exactly the cutoff, which does not exclude it.
        const std::array<BoundEndpoint, 1> too_strong{{{x, true, 0.0}}};
        CHECK(explainReducedCostBounds(model, dual, {}, trail, 6.0, too_strong).empty());
    } else {
        std::ranges::sort(needed);
        CHECK(needed == std::vector<Index>{y, z});
        CHECK(reasons[0].endpoint.value >= 1.0);
        CHECK(reasons[0].endpoint.value < 1.0 + 1e-6);
    }

    // A dual on a local row cannot be used, as the row holds only here.
    const std::array<Index, 1> local_rows{1};
    CHECK(explainReducedCostBounds(model, std::array<Real, 2>{0.0, 0.5}, local_rows, trail, 6.0,
                                   fixing)
              .empty());
    CHECK(explainReducedCostBounds(model, std::array<Real, 2>{0.0, 0.0}, local_rows, trail, 6.0,
                                   fixing)
              .size() == 1);

    // Set first and explained later, the bound gets the same reason. Until then
    // no conflict can use the trail.
    {
        DomainPropagator late_dp = dp;
        DeferredFixings late(late_dp, &model);
        CHECK(late.set({0.0}, {}, 6.0, fixing) == 1);
        // The domain has that bound now, so there is nothing more to explain.
        CHECK(DeferredFixings(late_dp, &model).set({0.0}, {}, 6.0, fixing) == 0);
        const auto& late_trail = late.trail();
        const auto id = late_trail.current(x, true);
        const Real set = late_dp.getUpper(x);
        CHECK(set >= 1.0);
        CHECK(set <= (integral ? 1.0 : 1.0 + DeferredFixings::kContinuousSlack));
        REQUIRE(late_dp.propagate());
        const std::array bounds{late_trail.current(p, true)};
        CHECK(late_trail.hasDeferred());
        CHECK_FALSE(analyzeBoundConflict(late_trail, BoundReasonSupports(bounds), {}));
        const auto counts = late.explain();
        CHECK(counts.explained == 1);
        CHECK(counts.unexplained == 0);
        CHECK_FALSE(late_trail.hasDeferred());
        CHECK(std::ranges::equal(late_trail.reason(id).supports.ids(), reasons[0].supports));
        CHECK(late_trail.reason(id).scope.cutoff == 6.0);
        // p <= 1 now has the level of the fixing's latest premise.
        const auto& implied = late_trail.reason(late_trail.current(p, true));
        CHECK(implied.level == (integral ? 1 : 3));
        CHECK(implied.scope.cutoff == 6.0);
        CHECK(late.explain().explained == 0);
    }

    // On an implied integer column the reason gives the whole bound as set,
    // though its own arithmetic ends a little above it.
    if (!integral) {
        DomainPropagator marked_dp;
        marked_dp.load(model, true);
        const std::array<Index, 1> marked{x};
        marked_dp.setImpliedIntegers(marked);
        marked_dp.setBranchBound(y, false, 1.0, 1);
        marked_dp.setBranchBound(z, false, 1.0, 2);
        DeferredFixings late(marked_dp, &model);
        REQUIRE(late.set({0.0}, {}, 6.0, fixing) == 1);
        CHECK(marked_dp.getUpper(x) == 1.0);
        const auto counts = late.explain();
        CHECK(counts.explained == 1);
        const auto& reason = late.trail().reason(late.trail().current(x, true));
        CHECK(reason.source == BoundReasonSource::ReducedCost);
        CHECK(reason.endpoint.value == 1.0);
        CHECK(reason.scope.cutoff == 6.0);
        CHECK_FALSE(reason.scope.node_local);
        CHECK(reason.level == 2);
    }

    // A popped checkpoint takes the unexplained bounds with it, so that a
    // propagator used for the next node can give conflicts again.
    {
        DomainPropagator reused = dp;
        reused.pushCheckpoint();
        DeferredFixings late(reused, &model);
        REQUIRE(late.set({0.0}, {}, 6.0, fixing) == 1);
        REQUIRE(late.trail().hasDeferred());
        reused.popCheckpoint();
        const auto before = reused.boundReasons()->size();
        reused.pushCheckpoint();
        reused.setBound(x, 0.0, 1.0);
        CHECK(reused.boundReasons()->size() > before);
        CHECK_FALSE(reused.boundReasons()->hasDeferred());
        reused.popCheckpoint();
    }

    // A bound that the late explanation refuses is local to the node, and so is
    // what follows from it.
    if (integral) {
        DomainPropagator late_dp = dp;
        DeferredFixings late(late_dp, &model);
        const std::array<BoundEndpoint, 1> too_strong{{{x, true, 0.0}}};
        late.set({0.0}, {}, 6.0, too_strong);
        REQUIRE(late_dp.propagate());
        CHECK(late.explain().unexplained == 1);
        CHECK(late.trail().reason(late.trail().current(x, true)).source ==
              BoundReasonSource::Opaque);
        REQUIRE(late_dp.getUpper(p) == 0.0);
        CHECK(late.trail().reason(late.trail().current(p, true)).scope.node_local);
        CHECK(late.trail().explained(p, true) == trail.explained(p, true));
    }

    // Row propagation takes p <= 1 from the fixing. The ray of p >= 3 then needs
    // p's bound, which leads back through the fixing to the branching bounds.
    dp.setExplainedBound(reasons[0].endpoint, BoundReasonSource::ReducedCost, reasons[0].supports,
                         reasons[0].scope);
    REQUIRE(dp.propagate());
    REQUIRE(dp.getUpper(p) == 1.0);
    auto proof_rows = model;
    proof_rows.num_rows = 2;
    proof_rows.row_lower.push_back(3.0);
    proof_rows.row_upper.push_back(kInf);
    proof_rows.matrix = SparseMatrix(2, 5, {{0, x, -1.0}, {0, p, 1.0}, {1, p, 1.0}});
    const auto learned =
        shortenConflictWithReasons(proof_rows, std::array<Real, 2>{0.0, -1.0}, {}, trail, 7.0);
    REQUIRE(learned);
    CHECK(learned->scope.cutoff == 6.0);
    REQUIRE(learned->literals.size() == (integral ? 1 : 2));
    CHECK(learned->literals[0].variable == y);
    CHECK(learned->literals[0].bound == 1.0);
    CHECK_FALSE(learned->literals[0].is_upper);
    CHECK(learned->literals[0].level == 1);

    // Set without a reason, the same bound keeps the ray from qualifying.
    DomainPropagator opaque;
    opaque.load(model, true);
    opaque.setBranchBound(y, false, 1.0, 1);
    opaque.setBound(x, 0.0, 1.0);
    REQUIRE(opaque.propagate());
    REQUIRE(opaque.getUpper(p) == 1.0);
    CHECK_FALSE(shortenConflictWithReasons(proof_rows, std::array<Real, 2>{0.0, -1.0}, {},
                                           *opaque.boundReasons(), 7.0));
}

TEST_CASE("Bounds from learned clauses become steps of a node's reasons", "[mip][conflicts]") {
    LpProblem model;
    model.num_cols = 4;
    model.obj.assign(4, 0.0);
    model.col_lower.assign(4, 0.0);
    model.col_upper.assign(4, 1.0);
    model.col_type.assign(4, VarType::Binary);
    model.num_rows = 0;
    model.matrix = SparseMatrix(0, 4, {});

    // not(x0 = x1 = 1) under the cutoff 5 sets x1 = 0, and then
    // not(x1 = 0, x2 = 1) sets x2 = 0.
    auto lower = model.col_lower;
    auto upper = model.col_upper;
    lower[0] = 1.0;
    ClauseBoundTrail clauses;
    const std::array<std::vector<BranchDecision>, 2> conditions{
        {{{0, 1.0, false}, {1, 1.0, false}}, {{1, 0.0, true}, {2, 1.0, false}}}};
    const std::array<BoundReasonScope, 2> scopes{{{.cutoff = 5.0}, {}}};
    for (std::size_t i = 0; i < conditions.size(); ++i) {
        const auto inference =
            evaluateBoundConflict(conditions[i], scopes[i], lower, upper, model.col_type, 4.0);
        REQUIRE(inference);
        REQUIRE(inference->tightening);
        const auto [col, is_upper, value] = *inference->tightening;
        REQUIRE(is_upper);
        clauses.record(*inference, upper[col]);
        upper[col] = value;
    }

    const bool explained = GENERATE(true, false);
    CAPTURE(explained);
    DomainPropagator dp;
    dp.load(model, true);
    if (explained) {
        dp.setBranchBound(0, false, 1.0, 1);
    } else {
        dp.setBound(0, 1.0, 1.0);
    }
    explainClauseBounds(clauses, dp);
    const auto& trail = *dp.boundReasons();
    const auto& x2 = trail.reason(trail.current(2, true));
    if (!explained) {
        // x0's bound has no reason, so neither clause can be a step.
        CHECK(x2.source == BoundReasonSource::Model);
        CHECK(dp.getUpper(1) == 1.0);
        return;
    }
    CHECK(x2.source == BoundReasonSource::LearnedClause);
    CHECK(x2.endpoint.value == 0.0);
    CHECK(x2.scope.cutoff == 5.0);
    CHECK_FALSE(x2.scope.node_local);
    CHECK(x2.level == 1);
    REQUIRE(std::ranges::distance(x2.supports.ids()) == 1);
    CHECK(*x2.supports.ids().begin() == trail.current(1, true));
}

TEST_CASE("MipSolver reuses ray conflicts that need the incumbent's bounds", "[mip][conflicts]") {
    // Makespan on three machines. The incumbent bounds t, and a node whose
    // jobs overload a machine is infeasible only under that bound (#809).
    constexpr Index machines = 3;
    const std::array<std::array<Real, 8>, 3> instances{
        {{9, 8, 7, 6, 5, 5, 4, 3}, {11, 9, 8, 8, 7, 5, 3, 2}, {13, 11, 7, 7, 6, 4, 4, 3}}};
    constexpr Index jobs = 8;
    struct Config {
        Int threads;
        ParallelMode mode;
        bool watches;
    };
    const auto config = GENERATE(Config{1, ParallelMode::Deterministic, false},
                                 Config{1, ParallelMode::Deterministic, true},
                                 Config{3, ParallelMode::Deterministic, false},
                                 Config{3, ParallelMode::Opportunistic, false});
    const bool opportunistic = config.mode == ParallelMode::Opportunistic;
    CAPTURE(config.threads, opportunistic, config.watches);

    Int shortened = 0;
    Int scoped = 0;
    Int resolved = 0;
    Int reused = 0;
    Int samples = 0;
    for (const auto& size : instances) {
        LpProblem model;
        const Index t = machines * jobs;
        model.num_cols = t + 1;
        model.obj.assign(model.num_cols, 0.0);
        model.obj[t] = 1.0;
        model.col_lower.assign(model.num_cols, 0.0);
        model.col_upper.assign(model.num_cols, 1.0);
        model.col_upper[t] = kInf;
        model.col_type.assign(model.num_cols, VarType::Binary);
        model.col_type[t] = VarType::Continuous;
        model.num_rows = jobs + machines;
        model.row_lower.assign(model.num_rows, 1.0);
        model.row_upper.assign(model.num_rows, 1.0);
        std::vector<Triplet> entries;
        for (Index m = 0; m < machines; ++m) {
            model.row_lower[jobs + m] = -kInf;
            model.row_upper[jobs + m] = 0.0;
            entries.push_back({jobs + m, t, -1.0});
            for (Index j = 0; j < jobs; ++j) {
                entries.push_back({j, m * jobs + j, 1.0});
                entries.push_back({jobs + m, m * jobs + j, size[j]});
            }
        }
        model.matrix = SparseMatrix(model.num_rows, model.num_cols, std::move(entries));

        Real optimum = kInf;
        for (Int code = 0; code < 6561; ++code) {  // 3^8 assignments
            std::array<Real, machines> load{};
            Int rest = code;
            for (Index j = 0; j < jobs; ++j, rest /= machines) {
                load[rest % machines] += size[j];
            }
            optimum = std::min(optimum, std::ranges::max(load));
        }

        // The LP cutoff stops most LPs short of their rays (#889), inherited
        // bounds hold what the clauses found for the parent (#929), and the
        // objective's step closes most of the tree (#999). Probing and node
        // cliques leave so few nodes that some opportunistic runs give no
        // pseudocost sample. So the counts are taken without all of them and
        // the answers checked with them too.
        for (const bool defaults : {true, false}) {
            CAPTURE(defaults);
            MipSolver solver;
            solver.setBoundConflictLearningEnabled(defaults);  // It prunes a child before its LP.
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            solver.setGapTolerance(0.0);
            // With its objective phase the jump returns the optimum of the second
            // instance. The proximity heuristic, whose cutoff is 1e-6 below the
            // incumbent, then "improves" it by the tolerance of the rows.
            solver.setPreRootFeasibilityJumpObjectiveWork(0);
            solver.setNumThreads(config.threads);
            solver.setParallelMode(config.mode);
            solver.setParallelConflicts(config.threads > 1);
            solver.setConflictWatchesEnabled(config.watches);
            solver.setConflictRayShorteningEnabled(true);
            solver.setLpObjectiveCutoffEnabled(defaults);
            solver.setInheritBoundsEnabled(defaults);
            solver.setObjectiveIntegralityEnabled(defaults);
            solver.setProbeUntilBestReliable(defaults);
            solver.setNodeCliquePropagation(defaults);
            solver.load(model);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(optimum, 1e-6));
            const auto& stats = solver.getConflictStats();
            CHECK(stats.ray_path_literals >= stats.ray_qualified + stats.ray_literals_dropped);
            CHECK(stats.learned_literals >= stats.learned);
            if (defaults) {
                continue;
            }
            shortened += stats.ray_shortened;
            scoped += stats.ray_scoped;
            resolved += stats.ray_resolved;
            reused += stats.ray_reused + stats.ray_tightenings;
            samples += stats.clause_pseudocost_updates;
        }
    }
    CAPTURE(shortened, scoped, resolved, reused, samples);
    CHECK(shortened > 0);
    CHECK(scoped > 0);
    CHECK(resolved > 0);
    CHECK(reused > 0);
    CHECK(samples > 0);
}

TEST_CASE("MIP conflict ray recheck retains the path if a local row or bound is needed",
          "[mip][conflicts]") {
    LpProblem model;
    model.num_cols = 3;
    model.obj.assign(3, 0.0);
    model.col_lower.assign(3, 0.0);
    model.col_upper.assign(3, 1.0);
    model.col_type.assign(3, VarType::Binary);
    model.num_rows = 1;
    model.row_lower = {0.5};
    model.row_upper = {kInf};
    model.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 2, 1.0}});
    std::vector<BranchDecision> path{{0, 0.0, true}, {1, 0.0, true}};

    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    lp.setColBounds(0, 0.0, 0.0);
    lp.setColBounds(1, 0.0, 0.0);
    std::vector<Index> local_rows;
    if (GENERATE(false, true)) {
        // x=0 cannot satisfy this subtree's cut x>=0.5. Its ray is unusable
        // even though the globally valid row remains in the LP.
        lp.addRows(std::array<Index, 1>{0}, std::array<Index, 1>{0}, std::array<Real, 1>{1.0},
                   std::array<Real, 1>{0.5}, std::array<Real, 1>{kInf});
        local_rows.push_back(1);
    } else {
        // This fixing is absent from the persistent domain and branch path.
        lp.setColBounds(2, 0.0, 0.0);
    }
    REQUIRE(lp.solve().status == Status::Infeasible);
    const auto ray = lp.getDualRay();
    REQUIRE_FALSE(ray.empty());
    CHECK_FALSE(
        shortenConflictWithRay(model, ray, local_rows, model.col_lower, model.col_upper, path));
    REQUIRE(path.size() == 2);
    CHECK(path[0].variable == 0);
    CHECK(path[1].variable == 1);
}

TEST_CASE("A feasible child LP gives a checked objective cutoff clause", "[mip][conflicts]") {
    LpProblem model;
    model.num_cols = 3;
    model.obj = {0.0, 0.0, 1.0};
    model.obj_offset = 19.0;
    model.col_lower = {0.0, 0.0, 0.0};
    model.col_upper = {1.0, 1.0, 4.0};
    model.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous};
    model.num_rows = 1;
    model.row_lower = {-kInf};
    model.row_upper = {0.0};
    model.matrix = SparseMatrix(1, 3, {{0, 0, 8192.0}, {0, 2, -4096.0}});
    constexpr Real cutoff = 20.0;
    const std::vector<BranchDecision> path{{0, 1.0, false, 1}, {1, 0.0, true, 2}};

    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    lp.setColBounds(0, 1.0, 1.0);
    lp.setColBounds(1, 0.0, 0.0);
    const auto result = lp.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(21.0, 1e-8));
    const auto dual = lp.getDualValues();

    auto clause = path;
    REQUIRE(shortenConflictWithCutoff(model, dual, {}, model.col_lower, model.col_upper, cutoff,
                                      clause));
    REQUIRE(clause.size() == 1);
    CHECK(clause.front().variable == 0);
    CHECK(clause.front().bound == 1.0);
    CHECK_FALSE(clause.front().is_upper);
    const auto infer = [&](Real current_cutoff) {
        return evaluateBoundConflict(clause, {.cutoff = cutoff}, model.col_lower, model.col_upper,
                                     model.col_type, current_cutoff);
    };
    const auto unit = infer(19.5);
    REQUIRE(unit);
    REQUIRE(unit->tightening);
    CHECK(unit->tightening->col == 0);
    CHECK(unit->tightening->is_upper);
    CHECK(unit->tightening->value == 0.0);
    CHECK_FALSE(infer(20.5));
    CHECK_FALSE(infer(kInf));

    auto failed = path;
    const Real invalid = GENERATE(1.0, 0.0, std::numeric_limits<Real>::quiet_NaN());
    CHECK_FALSE(shortenConflictWithCutoff(model, std::array{invalid}, {}, model.col_lower,
                                          model.col_upper, cutoff, failed));
    CHECK_FALSE(shortenConflictWithCutoff(model, dual, {}, model.col_lower, model.col_upper,
                                          result.objective, failed));
    CHECK(failed.size() == path.size());

    auto global = model;
    global.num_rows = 0;
    global.row_lower.clear();
    global.row_upper.clear();
    global.matrix = SparseMatrix(0, 3, {});
    CHECK_FALSE(shortenConflictWithCutoff(global, dual, std::array<Index, 1>{0}, global.col_lower,
                                          global.col_upper, cutoff, failed));
}

TEST_CASE("A cutoff proof survives round-off on infinite bounds", "[mip][conflicts]") {
    // Columns x0, x1, z, w. z >= 4*x0 proves z >= 4 on x0 = 1. A dual that is
    // off by round-off leaves a tiny coefficient on z or w, and row 2 a
    // multiplier for a side it lacks.
    constexpr Real eps = 1e-13;
    LpProblem model;
    model.num_cols = 4;
    model.obj = {0.0, 0.0, 1.0, 0.0};
    model.col_lower = {0.0, 0.0, 0.0, 0.0};
    model.col_upper = {1.0, 1.0, kInf, kInf};
    model.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous, VarType::Continuous};
    model.num_rows = 4;
    model.row_lower = {-kInf, 0.0, 0.0, -kInf};
    model.row_upper = {0.0, kInf, kInf, 2.0};
    model.matrix = SparseMatrix(4, 4,
                                {{0, 0, 4.0},
                                 {0, 2, -1.0},
                                 {1, 2, 1.0},
                                 {1, 3, 1.0},
                                 {2, 1, 1.0},
                                 {3, 1, -8.0},
                                 {3, 3, 1.0}});
    const std::vector<BranchDecision> path{{0, 1.0, false, 1}, {1, 0.0, true, 2}};
    const auto prove = [&](std::array<Real, 4> dual, std::vector<BranchDecision>& clause) {
        return shortenConflictWithCutoff(model, dual, {}, model.col_lower, model.col_upper, 3.0,
                                         clause);
    };

    auto clause = path;
    SECTION("the upper bound follows from another row") {
        // w costs nothing, so the cutoff does not bound it: only row 3 does.
        REQUIRE(prove({-1.0, eps, 0.0, 0.0}, clause));
        REQUIRE(clause.size() == 1);
        CHECK(clause.front().variable == 0);
    }
    SECTION("nothing bounds the column") {
        model.row_upper[3] = kInf;
        CHECK(prove({-1.0, 0.0, 0.0, 0.0}, clause));
        clause = path;
        CHECK_FALSE(prove({-1.0, eps, 0.0, 0.0}, clause));
        CHECK(clause.size() == path.size());
    }
    SECTION("the lower bound follows from another row") {
        model.col_lower[2] = -kInf;
        REQUIRE(prove({-1.0 + eps, 0.0, -eps, 0.0}, clause));
        REQUIRE(clause.size() == 1);
        CHECK(clause.front().variable == 0);
    }
    SECTION("the upper bound follows from the cutoff") {
        REQUIRE(prove({-1.0 - eps, 0.0, -eps, 0.0}, clause));
        REQUIRE(clause.size() == 1);
        CHECK(clause.front().variable == 0);
    }
    SECTION("only round-off is priced at an implied bound") {
        // This leaves -0.5*z, which a wrong dual can do but round-off cannot.
        CHECK_FALSE(prove({-1.5, 0.0, 0.0, 0.0}, clause));
        CHECK(clause.size() == path.size());
    }
}

namespace {

// Facility location with aggregated linking rows, so that it branches. The
// objective has many terms: no single column's bound cuts a node off.
LpProblem facilityLocation(Int seed, Index sites, Index clients) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    const auto draw = [&](std::uint32_t low, std::uint32_t range) {
        return static_cast<Real>(low + rng() % range);
    };
    LpProblem model;
    model.num_cols = sites + sites * clients;
    model.num_rows = sites + clients;
    model.obj.resize(model.num_cols);
    model.col_lower.assign(model.num_cols, 0.0);
    model.col_upper.assign(model.num_cols, kInf);
    model.col_type.assign(model.num_cols, VarType::Continuous);
    model.row_lower.assign(model.num_rows, 1.0);
    model.row_upper.assign(model.num_rows, 1.0);
    std::vector<Triplet> entries;
    for (Index s = 0; s < sites; ++s) {
        model.obj[s] = draw(20, 20);
        model.col_upper[s] = 1.0;
        model.col_type[s] = VarType::Binary;
        model.row_lower[s] = -kInf;
        model.row_upper[s] = 0.0;
        entries.push_back({s, s, -static_cast<Real>(clients)});
        for (Index c = 0; c < clients; ++c) {
            const Index x = sites + s * clients + c;
            model.obj[x] = draw(1, 30);
            entries.push_back({s, x, 1.0});
            entries.push_back({sites + c, x, 1.0});
        }
    }
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, std::move(entries));
    return model;
}

}  // namespace

TEST_CASE("MipSolver learns cutoff clauses with objective propagation on", "[mip][conflicts]") {
    constexpr Index sites = 8;
    constexpr Index clients = 10;
    Int learned = 0;
    for (Int seed = 1; seed <= 4; ++seed) {
        const LpProblem model = facilityLocation(seed, sites, clients);

        Real optimum = kInf;
        for (Int open = 1; open < (1 << sites); ++open) {
            Real cost = 0.0;
            for (Index s = 0; s < sites; ++s) {
                cost += (open >> s & 1) != 0 ? model.obj[s] : 0.0;
            }
            for (Index c = 0; c < clients; ++c) {
                Real nearest = kInf;
                for (Index s = 0; s < sites; ++s) {
                    if ((open >> s & 1) != 0) {
                        nearest = std::min(nearest, model.obj[sites + s * clients + c]);
                    }
                }
                cost += nearest;
            }
            optimum = std::min(optimum, cost);
        }

        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setGapTolerance(0.0);
        solver.setNumThreads(1);
        solver.setConflictLpProofsEnabled(true);
        solver.load(model);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(optimum, 1e-6));
        learned += solver.getConflictStats().lp_cutoff_proofs_learned;
    }
    CHECK(learned > 0);
}

namespace {

struct ProofBudgetRun {
    MipResult result;
    MipConflictStats conflicts;
};

ProofBudgetRun solveWithProofBudget(const LpProblem& model, bool lp_proofs, Real budget,
                                    Int free_attempts = MipSolver::kLpProofFreeAttempts) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setGapTolerance(0.0);
    solver.setNumThreads(1);
    solver.setConflictLpProofsEnabled(lp_proofs);
    solver.setConflictLpProofBudget(budget, free_attempts);
    solver.load(model);
    auto result = solver.solve();
    return {std::move(result), solver.getConflictStats()};
}

}  // namespace

TEST_CASE("An LP proof budget that never binds changes nothing", "[mip][conflicts]") {
    const LpProblem model = facilityLocation(1, 8, 10);
    const auto unlimited = solveWithProofBudget(model, true, -1.0);
    const auto loose = solveWithProofBudget(model, true, 1e12);
    REQUIRE(unlimited.result.status == Status::Optimal);
    const auto& u = unlimited.conflicts;
    const auto& l = loose.conflicts;
    CHECK(u.lp_bound_proofs.tried + u.lp_ray_proofs.tried > 0);
    CHECK(u.lp_bound_proofs.skipped + u.lp_ray_proofs.skipped == 0);
    CHECK(l.lp_bound_proofs.skipped + l.lp_ray_proofs.skipped == 0);
    CHECK(loose.result.objective == unlimited.result.objective);
    CHECK(loose.result.nodes == unlimited.result.nodes);
    CHECK(loose.result.lp_iterations == unlimited.result.lp_iterations);
    CHECK(l.lp_bound_proofs.tried == u.lp_bound_proofs.tried);
    CHECK(l.lp_ray_proofs.tried == u.lp_ray_proofs.tried);
    CHECK(l.lp_cutoff_proofs_learned == u.lp_cutoff_proofs_learned);
    CHECK(l.lp_combined_proofs_learned == u.lp_combined_proofs_learned);
    CHECK(l.lp_bound_proofs.work == u.lp_bound_proofs.work);
    CHECK(l.lp_proof_node_lp_work > 0.0);
}

TEST_CASE("A zero LP proof budget leaves only the free attempts and the optimum",
          "[mip][conflicts]") {
    constexpr Int free_attempts = 3;
    Int skipped = 0;
    for (Int seed = 1; seed <= 4; ++seed) {
        CAPTURE(seed);
        const LpProblem model = facilityLocation(seed, 8, 10);
        const auto off = solveWithProofBudget(model, false, -1.0);
        const auto zero = solveWithProofBudget(model, true, 0.0, free_attempts);
        REQUIRE(off.result.status == Status::Optimal);
        REQUIRE(zero.result.status == Status::Optimal);
        CHECK_THAT(zero.result.objective, WithinAbs(off.result.objective, 1e-6));
        const auto& c = zero.conflicts;
        CHECK(c.lp_bound_proofs.tried <= free_attempts);
        CHECK(c.lp_ray_proofs.tried <= free_attempts);
        CHECK(c.lp_cutoff_proofs_learned <= c.lp_bound_proofs.tried);
        skipped += c.lp_bound_proofs.skipped + c.lp_ray_proofs.skipped;
    }
    CHECK(skipped > 0);
}

TEST_CASE("A combined cutoff proof resolves two propagated bounds to their branch",
          "[mip][conflicts]") {
    // x=1 fixes a and b to 0 by integer propagation, while the LP alone
    // permits a=b=0.5. Pricing either unproved endpoint at its global bound
    // would lose the cutoff. z is unrelated.
    LpProblem model;
    model.num_cols = 4;
    model.obj = {0.0, 0.0, -1.0, -1.0};
    model.col_lower.assign(4, 0.0);
    model.col_upper.assign(4, 1.0);
    model.col_type.assign(4, VarType::Binary);
    model.num_rows = 2;
    model.row_lower.assign(2, -kInf);
    model.row_upper.assign(2, 1.0);
    model.matrix = SparseMatrix(2, 4, {{0, 0, 0.5}, {0, 2, 1.0}, {1, 0, 0.5}, {1, 3, 1.0}});
    constexpr Real cutoff = -0.5;
    std::vector<BranchDecision> path{{0, 1.0, false, 1}, {1, 0.0, true, 2}};

    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    lp.setColBounds(0, 1.0, 1.0);
    lp.setColBounds(1, 0.0, 0.0);
    CHECK_THAT(lp.solve().objective, WithinAbs(-1.0, 1e-8));
    lp.setColBounds(2, 0.0, 0.0);
    lp.setColBounds(3, 0.0, 0.0);
    REQUIRE(lp.solve().status == Status::Optimal);
    CHECK_THAT(lp.getObjective(), WithinAbs(0.0, 1e-8));
    const auto dual = lp.getDualValues();
    CHECK_FALSE(
        shortenConflictWithCutoff(model, dual, {}, model.col_lower, model.col_upper, cutoff, path));

    enum class Reasons { Global, Local, Opaque, StrongerCutoff };
    const auto reasons =
        GENERATE(Reasons::Global, Reasons::Local, Reasons::Opaque, Reasons::StrongerCutoff);
    constexpr Real stronger_cutoff = cutoff - 0.25;
    auto replay_model = model;
    CliqueTable clique;
    DomainPropagator replay;
    if (reasons == Reasons::StrongerCutoff) {
        // The LP proof needs b<=0. Disable the row so the replay gets
        // that bound from a cutoff-scoped clique.
        replay_model.row_upper[1] = kInf;
        auto packing = model;
        packing.matrix = SparseMatrix(2, 4, {{1, 0, 1.0}, {1, 3, 1.0}});
        ConflictGraph graph;
        graph.build(packing);
        clique.build(packing, graph);
    }
    replay.load(replay_model, true, reasons == Reasons::Local ? 1 : -1);
    if (reasons == Reasons::StrongerCutoff) {
        replay.setCliqueTable(&clique, {.cutoff = stronger_cutoff});
    }
    for (const auto& decision : path) {
        replay.setBranchBound(decision.variable, decision.is_upper, decision.bound, decision.level);
    }
    if (reasons == Reasons::Opaque) {
        replay.setBound(3, 0.0, 0.0);  // Imported without a reason.
    }
    REQUIRE(replay.propagate());
    const auto learned =
        checkCombinedLpConflict(model, dual, {}, *replay.boundReasons(), {.cutoff = cutoff}, true);
    if (reasons != Reasons::Global) {
        CHECK_FALSE(learned);
        if (reasons == Reasons::StrongerCutoff) {
            const auto& trail = *replay.boundReasons();
            CHECK(trail.reason(trail.current(3, true)).source == BoundReasonSource::Clique);
            const auto stronger =
                checkCombinedLpConflict(model, dual, {}, trail, {.cutoff = stronger_cutoff}, true);
            REQUIRE(stronger);
            CHECK(stronger->scope.cutoff == stronger_cutoff);
        }
        return;
    }
    REQUIRE(learned);
    REQUIRE(learned->literals.size() == 1);
    CHECK(learned->literals[0].variable == 0);
    CHECK(learned->literals[0].bound == 1.0);
    CHECK_FALSE(learned->literals[0].is_upper);
    CHECK(learned->scope.cutoff == cutoff);
    CHECK(learned->lbd == 1);
    REQUIRE(dual.size() == 2);
    const std::array<Index, 1> local_row{2};
    const auto& trail = *replay.boundReasons();
    CHECK(checkCombinedLpConflict(model, std::array{dual[0], dual[1], 0.0}, local_row, trail,
                                  {.cutoff = cutoff}, true));
    CHECK_FALSE(checkCombinedLpConflict(model, std::array{dual[0], dual[1], -1.0}, local_row, trail,
                                        {.cutoff = cutoff}, true));
    CHECK_FALSE(checkCombinedLpConflict(model, std::array{1.0, 0.0}, {}, *replay.boundReasons(),
                                        {.cutoff = cutoff}, true));
}

TEST_CASE("MIPLIB gt2 keeps pseudocost samples from a shared cutoff unit",
          "[mip][miplib][conflicts]") {
    const auto path = mipx::test::testDataDir() + "/miplib/gt2.mps.gz";
    if (!std::filesystem::exists(path)) {
        SKIP("gt2.mps.gz not found (run download_miplib.sh --small)");
    }

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.setHeuristicSeed(1);
    solver.setRootLpPolicy(RootLpPolicy::DualDefault);
    solver.setConflictLpProofsEnabled(true);
    // The root's cuts and sub-MIPs close the model before there is a tree, and
    // a node that inherits its parent's bounds has the clause's already.
    solver.setCutsEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setInheritBoundsEnabled(false);
    solver.setGapTolerance(0.0);
    solver.setNodeLimit(1000);
    solver.setTimeLimit(kInf);
    solver.load(readMps(path));
    const auto result = solver.solve();

    REQUIRE((result.status == Status::Optimal || result.status == Status::NodeLimit));
    REQUIRE_FALSE(result.solution.empty());
    constexpr Real optimum = 21166.0;
    CHECK(result.best_bound <= optimum + 1e-6);
    CHECK(result.objective >= optimum - 1e-6);
    CHECK(solver.getConflictStats().lp_cutoff_proofs_learned > 0);
    CHECK(solver.getConflictStats().clause_pseudocost_updates > 0);
}

TEST_CASE("A Farkas conflict can need propagation as well as the LP rows", "[mip][conflicts]") {
    // x=1 fixes a=b=0 by rounding. Neither of the sum rows can detect the
    // resulting contradiction alone: p+q+r >= 2, p+q+r-a-b <= 1.
    LpProblem model;
    model.num_cols = 6;
    model.obj.assign(6, 0.0);
    model.col_lower.assign(6, 0.0);
    model.col_upper.assign(6, 1.0);
    model.col_type.assign(6, VarType::Binary);
    model.num_rows = 4;
    model.row_lower = {-kInf, -kInf, 2.0, -kInf};
    model.row_upper = {1.0, 1.0, kInf, 1.0};
    model.matrix = SparseMatrix(4, 6,
                                {{0, 0, 0.5},
                                 {0, 1, 1.0},
                                 {1, 0, 0.5},
                                 {1, 2, 1.0},
                                 {2, 3, 1.0},
                                 {2, 4, 1.0},
                                 {2, 5, 1.0},
                                 {3, 1, -1.0},
                                 {3, 2, -1.0},
                                 {3, 3, 1.0},
                                 {3, 4, 1.0},
                                 {3, 5, 1.0}});
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    lp.setColBounds(0, 1.0, 1.0);
    REQUIRE(lp.solve().status == Status::Optimal);
    lp.setColBounds(1, 0.0, 0.0);
    lp.setColBounds(2, 0.0, 0.0);
    REQUIRE(lp.solve().status == Status::Infeasible);
    const auto ray = lp.getDualRay();
    REQUIRE_FALSE(ray.empty());
    std::vector<BranchDecision> path{{0, 1.0, false, 1}};
    CHECK_FALSE(shortenConflictWithRay(model, ray, {}, model.col_lower, model.col_upper, path));

    DomainPropagator replay;
    replay.load(model, true);
    replay.setBranchBound(0, false, 1.0, 1);
    REQUIRE(replay.propagate());
    const auto learned = checkCombinedLpConflict(model, ray, {}, *replay.boundReasons(), {}, false);
    REQUIRE(learned);
    REQUIRE(learned->literals.size() == 1);
    CHECK(learned->literals.front().variable == 0);
    CHECK(learned->literals.front().bound == 1.0);
    CHECK_FALSE(learned->literals.front().is_upper);
    CHECK(learned->scope.cutoff == kInf);
}

TEST_CASE("A Farkas conflict resolves continuous bounds to discrete ones", "[mip][conflicts]") {
    // As above, but x=1 fixes only b=0 by rounding, and the continuous a <= b
    // follows it. The proof needs a's bound, which no clause can hold.
    constexpr Index x = 0, a = 1, b = 2, p = 3, q = 4;
    LpProblem model;
    model.num_cols = 5;
    model.obj.assign(5, 0.0);
    model.col_lower.assign(5, 0.0);
    model.col_upper.assign(5, 1.0);
    model.col_type = {VarType::Binary, VarType::Continuous, VarType::Binary, VarType::Continuous,
                      VarType::Continuous};
    model.num_rows = 4;
    model.row_lower = {-kInf, -kInf, 1.5, -kInf};
    model.row_upper = {1.0, 0.0, kInf, 1.0};
    model.matrix = SparseMatrix(4, 5,
                                {{0, x, 0.5},
                                 {0, b, 1.0},
                                 {1, a, 1.0},
                                 {1, b, -1.0},
                                 {2, p, 1.0},
                                 {2, q, 1.0},
                                 {3, a, -1.0},
                                 {3, p, 1.0},
                                 {3, q, 1.0}});
    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(model);
    lp.setColBounds(x, 1.0, 1.0);
    REQUIRE(lp.solve().status == Status::Optimal);
    lp.setColBounds(a, 0.0, 0.0);
    REQUIRE(lp.solve().status == Status::Infeasible);
    const auto ray = lp.getDualRay();
    REQUIRE_FALSE(ray.empty());

    DomainPropagator replay;
    replay.load(model, true);
    replay.setBranchBound(x, false, 1.0, 1);
    REQUIRE(replay.propagate());
    const auto learned = checkCombinedLpConflict(model, ray, {}, *replay.boundReasons(), {}, false);
    REQUIRE(learned);
    REQUIRE(learned->literals.size() == 1);
    CHECK(learned->literals.front().variable == b);
    CHECK(learned->literals.front().bound == 0.0);
    CHECK(learned->literals.front().is_upper);
    CHECK(learned->scope.cutoff == kInf);
}

TEST_CASE("MipSolver learns combined LP proofs on a model with a continuous column",
          "[mip][conflicts]") {
    // min z, z >= the value a two-row knapsack leaves out. Most of its closed
    // LPs give a plain cutoff proof, and a few need the combined one.
    constexpr Index n = 22;
    constexpr Index z = n;
    LpProblem lp;
    lp.num_cols = n + 1;
    lp.num_rows = 3;
    lp.obj.assign(lp.num_cols, 0.0);
    lp.obj[z] = 1.0;
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_type[z] = VarType::Continuous;
    std::vector<Triplet> entries{{2, z, 1.0}};
    Real weight0 = 0.0;
    Real weight1 = 0.0;
    Real value = 0.0;
    for (Index j = 0; j < n; ++j) {
        const Real a = 5.0 + (j * 4) % 11;
        const Real b = 4.0 + (j * 9) % 13;
        const Real c = a + b + (j * 2) % 7;
        entries.push_back({0, j, a});
        entries.push_back({1, j, b});
        entries.push_back({2, j, c});
        weight0 += a;
        weight1 += b;
        value += c;
    }
    lp.col_upper[z] = value;
    lp.row_lower = {-kInf, -kInf, value};
    lp.row_upper = {std::floor(weight0 / 2.0) + 0.5, std::floor(weight1 / 2.0) + 0.5, kInf};
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));

    MipSolver solver;
    solver.setProbeUntilBestReliable(false);  // It leaves fewer nodes.
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.load(lp);
    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);

    solver.setConflictLpProofsEnabled(true);
    const auto learned = solver.solve();
    REQUIRE(learned.status == Status::Optimal);
    CHECK_THAT(learned.objective, WithinAbs(baseline.objective, 1e-6));
    CHECK(solver.getConflictStats().lp_combined_proofs_learned > 0);
}

TEST_CASE("MipSolver learns from a feasible child above the incumbent", "[mip][conflicts]") {
    // y >= 4*x - 2 and y >= 1 - 2*x give x=0.5 at the root. The x=0
    // child gives the incumbent, while the x=1 child's feasible LP is worse.
    LpProblem model;
    model.num_cols = 2;
    model.obj = {0.0, -1.0};
    model.obj_offset = 19.0;
    model.sense = Sense::Maximize;
    model.col_lower = {0.0, 0.0};
    model.col_upper = {1.0, 4.0};
    model.col_type = {VarType::Binary, VarType::Continuous};
    model.num_rows = 2;
    model.row_lower = {-2.0, 1.0};
    model.row_upper = {kInf, kInf};
    model.matrix = SparseMatrix(2, 2, {{0, 0, -4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setCutoffProbing(false);
    solver.setNumThreads(1);
    // It prunes the child above the incumbent before its LP (#233).
    solver.setObjectivePropagationEnabled(false);
    solver.load(model);
    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    CHECK_THAT(baseline.objective, WithinAbs(18.0, 1e-8));
    CHECK(solver.getConflictStats().lp_cutoff_proofs_learned == 0);

    solver.setConflictLpProofsEnabled(true);
    solver.setConflictWatchesEnabled(true);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == baseline.objective);
    CHECK(solver.getConflictStats().lp_cutoff_proofs_learned == 1);
    CHECK(solver.getConflictStats().lp_infeasible_conflicts == 0);
}

TEST_CASE("MIP conflict rays map a promoted row past an unused local row", "[mip][conflicts]") {
    LpProblem global;
    global.num_cols = 2;
    global.num_rows = 2;
    global.col_lower = {0.0, 0.0};
    global.col_upper = {1.0, 1.0};
    global.row_lower = {-kInf, 0.5};
    global.row_upper = {1.0, kInf};
    global.matrix = SparseMatrix(2, 2, {{0, 1, 1.0}, {1, 0, 1.0}});
    // The second LP row is local. The last row is the promoted x>=0.5.
    const std::array<Real, 3> ray{0.0, 0.0, -1.0};
    const std::array<Index, 1> local_rows{1};
    std::vector<BranchDecision> path{{0, 0.0, true}, {1, 0.0, true}};

    REQUIRE(
        shortenConflictWithRay(global, ray, local_rows, global.col_lower, global.col_upper, path));
    REQUIRE(path.size() == 1);
    CHECK(path.front().variable == 0);
}

TEST_CASE("MipSolver: pre-LP propagation prunes a child and restores sibling bounds",
          "[mip][domain]") {
    // The root LP takes x=0.5, y=0.75, z=0. The x=0 child has a feasible LP
    // with y=0.5, but cannot satisfy integrality. The x=1 sibling is feasible.
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {1.0, 0.0, 1.5};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary,
                   GENERATE(VarType::Binary, VarType::Continuous)};
    lp.num_rows = 2;
    const Real parity_rhs = GENERATE(1.0, 1.0 - 2e-9);
    lp.row_lower = {parity_rhs, 0.5};
    lp.row_upper = {parity_rhs, kInf};
    lp.matrix = SparseMatrix(2, 3, {{0, 0, -1.0}, {0, 1, 2.0}, {1, 0, 1.0}, {1, 2, 1.0}});

    auto down_child = lp;
    down_child.col_upper[0] = 0.0;
    DualSimplexSolver relaxation;
    relaxation.load(down_child);
    REQUIRE(relaxation.solve().status == Status::Optimal);
    CHECK_THAT(relaxation.getPrimalValues()[1], WithinAbs(0.5, 1e-8));

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setObjectiveIntegralityEnabled(false);   // It closes the tree the counts need (#999).
    // The tree below is this score's, not the default's (#915).
    solver.setBranchScoreMode(BranchScoreMode::LargerGain);
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setNumThreads(1);
    solver.setCutoffProbing(false);
    // It closes the down child before pre-LP propagation sees it (#233).
    solver.setObjectivePropagationEnabled(false);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    const auto baseline_stats = solver.getLpStats();
    const auto baseline_branching = solver.getBranchingStats();
    CHECK(baseline_stats.pre_lp_propagation_calls == 0);
    CHECK(baseline_stats.pre_lp_propagation_pruned == 0);

    solver.setPreLpPropagationEnabled(true);
    solver.setDirectionalInferenceEnabled(true);
    solver.setBranchCutoffStatsEnabled(true);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto screened = solver.solve();
        REQUIRE(screened.status == Status::Optimal);
        CHECK_THAT(screened.objective, WithinAbs(1.0, 1e-8));
        REQUIRE(screened.solution.size() == 3);
        CHECK_THAT(screened.solution[0], WithinAbs(1.0, 1e-8));
        CHECK_THAT(screened.solution[1], WithinAbs(1.0, 1e-8));
        CHECK_THAT(screened.solution[2], WithinAbs(0.0, 1e-8));
        const auto& stats = solver.getLpStats();
        CHECK(stats.pre_lp_propagation_calls == 2);
        CHECK(stats.pre_lp_propagation_pruned == 1);
        const auto& inference = solver.getBranchInferenceStats();
        REQUIRE(inference.size() == 3);
        // The root chooses y for branching. Its down side implies x=-1.
        CHECK(inference[1].down.cutoffs == 1);
        CHECK(inference[1].down.samples == 0);
        CHECK(inference[1].down.tightened_columns == 0);
        CHECK(inference[1].down.skipped == 0);
        CHECK(inference[1].up.cutoffs == 0);
        CHECK(inference[1].up.samples == 1);
        const auto& cutoffs = solver.getBranchCutoffStats();
        REQUIRE(cutoffs.size() == 3);
        CHECK(cutoffs[1].down.qualified_attempts == 0);
        CHECK(cutoffs[1].down.cutoffs == 0);
        CHECK(cutoffs[1].up.qualified_attempts == 1);
        CHECK(stats.warm_starts + stats.cold_starts ==
              baseline_stats.warm_starts + baseline_stats.cold_starts - 1);
        CHECK(solver.getConflictStats().bound_infeasible_conflicts == 1);
        const auto& branching = solver.getBranchingStats();
        CHECK(branching.pseudocost_updates_tree + branching.pseudocost_tree_skipped ==
              baseline_branching.pseudocost_updates_tree +
                  baseline_branching.pseudocost_tree_skipped - 1);
    }

    solver.setPreLpPropagationEnabled(false);
    solver.setDirectionalInferenceEnabled(false);
    solver.setBranchCutoffStatsEnabled(false);
    const auto explicitly_off = solver.solve();
    CHECK(explicitly_off.status == baseline.status);
    CHECK(explicitly_off.objective == baseline.objective);
    CHECK(explicitly_off.nodes == baseline.nodes);
    CHECK(explicitly_off.lp_iterations == baseline.lp_iterations);
    CHECK(solver.getLpStats().pre_lp_propagation_calls == 0);
    CHECK(solver.getBranchInferenceStats().empty());
    CHECK(solver.getBranchCutoffStats().empty());
}

TEST_CASE("MipSolver: directional inference counts distinct columns at the first pass",
          "[mip][domain]") {
    // The root takes x=0.5, y=z=0. Down fixes x=0 and tightens both sides of y.
    // Up fixes x=1 and tightens z from below. Each direction infers one column.
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {1.0, 1.5, 0.2};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Continuous, VarType::Continuous};
    lp.num_rows = 3;
    lp.row_lower = {0.5, -kInf, -0.5};
    lp.row_upper = {kInf, 0.75, kInf};
    lp.matrix = SparseMatrix(
        3, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, -0.5}, {1, 1, 1.0}, {2, 0, -1.0}, {2, 2, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setNumThreads(1);
    solver.setPreLpPropagationEnabled(true);
    solver.setObjectivePropagationEnabled(false);  // Its tightenings shift the counts (#233).
    solver.setCutoffProbing(false);
    solver.setLpObjectiveCutoffEnabled(false);  // A probe would close a child (#889).
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    REQUIRE(baseline.nodes == 3);
    CHECK(solver.getBranchInferenceStats().empty());
    CHECK(solver.getBranchingStats().strong_branch_probes == 2);

    solver.setDirectionalInferenceEnabled(true);
    const auto& inference = solver.getBranchInferenceStats();
    for (const bool coverage : {false, true}) {
        solver.setInferenceBranchCoverageEnabled(coverage);
        const auto measured = solver.solve();
        CHECK(measured.status == baseline.status);
        CHECK(measured.objective == baseline.objective);
        CHECK(measured.solution == baseline.solution);
        CHECK(measured.nodes == baseline.nodes);
        CHECK(measured.lp_iterations == baseline.lp_iterations);
        CHECK(measured.work_units == baseline.work_units);
        REQUIRE(inference.size() == 3);
        for (const auto& direction : {inference[0].down, inference[0].up}) {
            CHECK(direction.samples == 1);
            CHECK(direction.tightened_columns == 1);
            CHECK(direction.cutoffs == 0);
            CHECK(direction.skipped == 0);
        }
        for (Index j : {1, 2}) {
            CHECK(inference[j].down.samples == 0);
            CHECK(inference[j].up.samples == 0);
        }
    }

    solver.setPreLpPropagationEnabled(false);
    const auto skipped = solver.solve();
    REQUIRE(skipped.status == Status::Optimal);
    REQUIRE(skipped.nodes == 3);
    REQUIRE(inference.size() == 3);
    for (const auto& direction : {inference[0].down, inference[0].up}) {
        CHECK(direction.samples == 0);
        CHECK(direction.tightened_columns == 0);
        CHECK(direction.cutoffs == 0);
        CHECK(direction.skipped == 1);
    }

    lp.sos_constraints = {{LpProblem::SosConstraint::Type::Sos2, {0, 1, 2}, {}, "sos2"}};
    solver.setSos2NativeBranching(true);
    solver.setNodeLimit(0);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getBranchInferenceStats().empty());
}

TEST_CASE("Root LP look-ahead warms a real root split within a deterministic work cap",
          "[mip][branching][root-lookahead]") {
    // Each binary x has a continuous t >= abs(x - 0.5). All binaries are
    // equally fractional at the root, but their directional LP gains differ.
    LpProblem model;
    model.num_cols = 6;
    model.num_rows = 6;
    model.obj = {0, 0, 0, 1, 3, 2};
    model.col_lower.assign(6, 0);
    model.col_upper = {1, 1, 1, kInf, kInf, kInf};
    model.col_type = {VarType::Binary,     VarType::Binary,     VarType::Binary,
                      VarType::Continuous, VarType::Continuous, VarType::Continuous};
    model.row_lower = {-0.5, 0.5, -0.5, 0.5, -0.5, 0.5};
    model.row_upper.assign(6, kInf);
    std::vector<Triplet> rows;
    for (Index col = 0; col < 3; ++col) {
        rows.insert(rows.end(), {{2 * col, col, -1},
                                 {2 * col, col + 3, 1},
                                 {2 * col + 1, col, 1},
                                 {2 * col + 1, col + 3, 1}});
    }
    model.matrix = SparseMatrix(6, 6, rows);

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0);
    solver.load(model);

    Real optimum = kInf;
    for (unsigned mask = 0; mask < 8; ++mask) {
        auto fixed = model;
        for (Index col = 0; col < 3; ++col) {
            fixed.col_lower[col] = fixed.col_upper[col] = (mask >> col) & 1u;
        }
        DualSimplexSolver lp;
        lp.setVerbose(false);
        lp.load(fixed);
        const auto result = lp.solve();
        REQUIRE(result.status == Status::Optimal);
        optimum = std::min(optimum, result.objective);
    }
    REQUIRE(optimum == 3);
    const auto check_optimal = [&](Real margin = 0) {
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(optimum, margin));
        CHECK_THAT(result.best_bound, WithinAbs(optimum, margin));
        REQUIRE(result.solution.size() == 6);
        CHECK(pointHoldsModel(model, result.solution));
    };
    check_optimal();
    CHECK(solver.getRootLpLookaheadStats().stop == RootLpLookaheadStop::NotRun);
    CHECK(solver.getBranchingStats().root_branch_variable == 0);

    solver.setRootLpLookaheadEnabled(true);
    const auto& stats = solver.getRootLpLookaheadStats();
    for (const Int depth : {2, 3}) {
        solver.setRootLpLookaheadDepth(depth);
        check_optimal();
        REQUIRE(stats.stop == RootLpLookaheadStop::Exhausted);
        REQUIRE(stats.samples.size() == (depth == 2 ? 12 : 28));
        // At depth three the third column has enough samples in both
        // directions to qualify as reliable.
        CHECK(solver.getBranchingStats().root_branch_variable == (depth == 2 ? 1 : 2));
        CHECK(stats.lp_solves == static_cast<Int>(stats.samples.size()));
        for (std::size_t i = 0; i < stats.samples.size(); ++i) {
            const auto& sample = stats.samples[i];
            CAPTURE(i, depth, sample.branch.variable);
            CHECK(sample.branch.level == (i < 4 ? 1 : i < 12 ? 2 : 3));
            CHECK(sample.branch.is_upper == (i % 2 == 0));
            CHECK(sample.branch.bound == (i % 2 == 0 ? 0 : 1));
            if (i < 4) {
                CHECK(sample.branch.variable == static_cast<Index>(i / 2));
            }
            CHECK(sample.inference.samples == 1);
            CHECK(sample.inference.tightened_columns == 1);
            REQUIRE(sample.lp_status == Status::Optimal);
            REQUIRE(sample.gain_per_unit);
            CHECK_THAT(*sample.gain_per_unit,
                       WithinAbs(model.obj[sample.branch.variable + 3], 1e-12));
        }
    }

    solver.setRootLpLookaheadWork(0);
    check_optimal();
    CHECK(stats.stop == RootLpLookaheadStop::WorkLimit);
    CHECK(stats.samples.empty());
    CHECK(solver.getBranchingStats().root_branch_variable == 0);

    // The first branch visits its two incident rows, one of them twice
    // after tightening t. A fourth unit starts an LP with zero pivots left.
    for (const Int work : {3, 4}) {
        solver.setRootLpLookaheadWork(work);
        check_optimal();
        CHECK(stats.stop == RootLpLookaheadStop::WorkLimit);
        CHECK(stats.row_visits + stats.lp_solves + stats.lp_iterations == work);
        REQUIRE(stats.samples.size() == 1);
        CHECK_FALSE(stats.samples.front().gain_per_unit);
        if (work == 3) {
            CHECK_FALSE(stats.samples.front().lp_status);
        } else {
            CHECK(stats.samples.front().lp_status == Status::IterLimit);
        }
        CHECK(solver.getBranchingStats().root_branch_variable == 0);
    }

    solver.setRootLpLookaheadWork(20000);
    solver.setSystematicProbingEnabled(true);
    solver.setSystematicProbingMaxPairs(1);
    solver.setRootRapidLearningEnabled(true);
    solver.setRootRapidLearningMaxNodes(1);
    solver.setTimeLimit(kInf);
    const auto& probing = solver.getProbingStats();
    const auto& rapid = solver.getRapidLearningStats();

    // Each stage draws from the same pool. A local limit can leave the
    // remaining work for a later stage, even if that stage runs out mid-probe.
    solver.setRootLearningAllowance(MipOverheadLimit{0.0, 6});
    check_optimal();
    CHECK(probing.variables_probed == 1);
    CHECK_FALSE(probing.stopped_by_learning_allowance);
    CHECK(rapid.nodes == 1);
    CHECK(rapid.stop == RapidLearningStop::NodeLimit);
    CHECK(stats.stop == RootLpLookaheadStop::Allowance);
    CHECK(stats.row_visits == 3);
    CHECK(stats.lp_solves == 1);
    CHECK(stats.lp_iterations == 0);
    CHECK(solver.getRootLearningUsage().work == 6);

    solver.setSystematicProbingMaxPairs(3);
    solver.setRootLearningAllowance(MipOverheadLimit{0.0, 1});
    check_optimal();
    CHECK(probing.variables_probed == 1);
    CHECK(probing.stopped_by_learning_allowance);
    CHECK(rapid.nodes == 0);
    CHECK(rapid.stop == RapidLearningStop::Allowance);
    CHECK(stats.stop == RootLpLookaheadStop::Allowance);
    CHECK(stats.samples.empty());
    CHECK(solver.getRootLearningUsage().work == 1);

    solver.setSystematicProbingMaxPairs(1);
    solver.setRootRapidLearningMaxNodes(100);
    solver.setRootLearningAllowance(MipOverheadLimit{0.0, 2});
    check_optimal();
    CHECK(probing.variables_probed == 1);
    CHECK(rapid.nodes == 1);
    CHECK(rapid.stop == RapidLearningStop::Allowance);
    CHECK(stats.stop == RootLpLookaheadStop::Allowance);
    CHECK(stats.samples.empty());
    CHECK(solver.getRootLearningUsage().work == 2);

    for (const double time_limit : {kInf, 60.0}) {
        CAPTURE(time_limit);
        solver.setTimeLimit(time_limit);
        solver.setRootLearningAllowance(MipOverheadLimit{0.0, time_limit == kInf ? 0u : 100u});
        check_optimal();
        CHECK(probing.variables_probed == 0);
        CHECK(probing.stopped_by_learning_allowance);
        CHECK(rapid.nodes == 0);
        CHECK(rapid.stop == RapidLearningStop::Allowance);
        CHECK(stats.stop == RootLpLookaheadStop::Allowance);
        CHECK(stats.samples.empty());
        CHECK(solver.getRootLearningUsage().work == 0);
        CHECK(solver.getLpStats().nodes_dropped_no_verdict == 0);
    }
    solver.setTimeLimit(kInf);
    solver.setRootLearningAllowance(MipOverheadLimit{0, 0});
    solver.setRootRapidLearningMaxNodes(0);
    solver.setRootLpLookaheadWork(0);
    check_optimal();
    CHECK(rapid.stop == RapidLearningStop::NodeLimit);
    CHECK(stats.stop == RootLpLookaheadStop::WorkLimit);
    CHECK(solver.getRootLearningUsage().work == 0);

    solver.setTimeLimit(60);
    solver.setRootRapidLearningMaxNodes(1);
    solver.setRootLpLookaheadWork(20000);
    solver.setRootLearningAllowance(std::nullopt);
    check_optimal();
    REQUIRE(stats.stop == RootLpLookaheadStop::Exhausted);
    REQUIRE_FALSE(stats.samples.empty());
    const auto unrestricted = stats;
    solver.setRootLearningAllowance(MipOverheadLimit{1, 0});
    check_optimal();
    CHECK_FALSE(probing.stopped_by_learning_allowance);
    CHECK(probing.variables_probed == 1);
    CHECK(rapid.stop == RapidLearningStop::NodeLimit);
    CHECK(rapid.nodes == 1);
    CHECK(stats.stop == unrestricted.stop);
    CHECK(stats.row_visits == unrestricted.row_visits);
    CHECK(stats.lp_solves == unrestricted.lp_solves);
    CHECK(stats.lp_iterations == unrestricted.lp_iterations);
    REQUIRE(stats.samples.size() == unrestricted.samples.size());
    for (std::size_t i = 0; i < stats.samples.size(); ++i) {
        CHECK(stats.samples[i].lp_status == unrestricted.samples[i].lp_status);
        CHECK(stats.samples[i].gain_per_unit == unrestricted.samples[i].gain_per_unit);
    }
    CHECK(solver.getRootLearningUsage().work ==
          static_cast<std::uint64_t>(2 + stats.row_visits + stats.lp_solves + stats.lp_iterations));

    solver.setTimeLimit(kInf);
    solver.setRootLearningAllowance(std::nullopt);
    solver.setSystematicProbingEnabled(false);
    solver.setRootRapidLearningEnabled(false);

    // With x0 = 1, propagation rounds x1's upper bound to 0, while the
    // pure-path LP still takes x1 = 0.5. The down branch can yield an LP
    // gain but has no first-pass inference of its own.
    rows.insert(rows.end(), {{6, 0, 1}, {6, 1, 2}});
    model.num_rows = 7;
    model.row_lower.push_back(-kInf);
    model.row_upper.push_back(2);
    model.matrix = SparseMatrix(7, 6, std::move(rows));
    solver.load(model);
    solver.setRootLpLookaheadDepth(2);
    solver.setRootLpLookaheadWork(20000);
    // Propagation bounds each t by its row less the row slack of kTol, and
    // which of the tied optima the search ends at decides if one sits there.
    check_optimal(6 * DomainPropagator::kTol + 1e-12);
    REQUIRE(stats.samples.size() > 6);
    const auto& already_entailed = stats.samples[6];
    CHECK(already_entailed.branch.level == 2);
    CHECK(already_entailed.branch.variable == 1);
    CHECK(already_entailed.branch.is_upper);
    CHECK(already_entailed.inference.skipped == 1);
    CHECK(already_entailed.inference.samples == 0);
    CHECK(already_entailed.inference.tightened_columns == 0);
    CHECK(already_entailed.lp_status == Status::Optimal);
    REQUIRE(already_entailed.gain_per_unit);
    CHECK_THAT(*already_entailed.gain_per_unit, WithinAbs(3.0, 1e-12));
}

TEST_CASE("MipSolver: branch diagnostics observe serial reliability decisions only",
          "[mip][branching]") {
    auto lp = buildRcFixingKnapsackMip();

    MipSolver solver;
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setPreLpPropagationEnabled(true);
    solver.setNumThreads(1);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    REQUIRE(baseline.nodes > 5);
    const auto& coverage = solver.getBranchInferenceCoverageStats();
    const auto& degeneracy = solver.getBranchDualDegeneracyStats();
    const auto measured_bases = [&] {
        return std::accumulate(degeneracy.histogram.begin(), degeneracy.histogram.end(),
                               std::uint64_t{0});
    };
    CHECK(coverage.fallback.decisions == 0);
    CHECK(measured_bases() == 0);
    CHECK(degeneracy.unavailable == 0);
    solver.setInferenceBranchCoverageEnabled(true);
    solver.setBranchDualDegeneracyEnabled(true);
    const auto measured = solver.solve();
    CHECK(measured.status == baseline.status);
    CHECK(measured.objective == baseline.objective);
    CHECK(measured.solution == baseline.solution);
    CHECK(measured.best_bound == baseline.best_bound);
    CHECK(measured.nodes == baseline.nodes);
    CHECK(measured.lp_iterations == baseline.lp_iterations);
    CHECK(measured.work_units == baseline.work_units);
    CHECK(coverage.fallback.decisions > 0);
    CHECK(measured_bases() > 1);
    CHECK(degeneracy.eligible >= measured_bases());
    CHECK(std::cmp_less(coverage.fallback.decisions, solver.getBranchingStats().selections));
    CHECK(solver.getBranchInferenceStats().empty());

    solver.setNumThreads(2);
    const auto two_threads = solver.solve();
    CHECK(two_threads.status == baseline.status);
    CHECK(two_threads.objective == baseline.objective);
#ifdef MIPX_HAS_TBB
    CHECK(coverage.reliable.decisions == 0);
    CHECK(coverage.fallback.decisions == 0);
    CHECK(measured_bases() == 0);
    CHECK(degeneracy.unavailable == 0);
#else
    CHECK(coverage.fallback.decisions > 0);
    CHECK(measured_bases() > 1);
#endif
}

TEST_CASE("MipSolver: first child LP cutoffs use original columns and normalized bounds",
          "[mip][branching]") {
    // The fixed first column is eliminated by presolve. The LP takes x=0.5,
    // while x=0 gives the incumbent and x=1 has a worse optimum.
    LpProblem lp;
    lp.num_cols = 3;
    lp.sense = Sense::Maximize;
    lp.obj = {0.0, 0.0, -1.0};
    lp.obj_offset = 19.0;
    lp.col_lower = {1.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 4.0};
    lp.col_type = {VarType::Continuous, VarType::Binary, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-2.0, 1.0};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 3, {{0, 1, -4.0}, {0, 2, 1.0}, {1, 1, 2.0}, {1, 2, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setObjectiveIntegralityEnabled(false);   // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setPreLpPropagationEnabled(false);
    solver.setTreePseudocostsEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setCutoffProbing(false);
    solver.setNumThreads(1);
    // It closes the child before its LP cutoff (#233).
    solver.setObjectivePropagationEnabled(false);
    // Integer-row strengthening (on for a MIP since #747) tightens both rows
    // to x2 >= 2 x1 and x1 + x2 >= 1, which moves the LP to x1 = 1/3 and
    // cuts the down child off at the incumbent.
    PresolveOptions presolve_options = PresolveOptions::mip();
    presolve_options.enable_integer_row_strengthening = false;
    solver.setRootPresolveOptions(presolve_options);

    SECTION("Optimal children count once and distinguish surviving and cutoff LPs") {
        solver.setPresolve(GENERATE(false, true));
        solver.load(lp);
        const auto baseline = solver.solve();
        REQUIRE(baseline.status == Status::Optimal);
        CHECK(solver.getBranchCutoffStats().empty());
        solver.setBranchCutoffStatsEnabled(true);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(18.0, 1e-9));
            CHECK(result.best_bound == baseline.best_bound);
            CHECK(result.nodes == baseline.nodes);
            CHECK(result.lp_iterations == baseline.lp_iterations);
            CHECK(result.work_units == baseline.work_units);
            const auto& stats = solver.getBranchCutoffStats();
            REQUIRE(stats.size() == 3);
            CHECK(stats[1].down.qualified_attempts == 1);
            CHECK(stats[1].down.cutoffs == 0);
            CHECK(stats[1].up.qualified_attempts == 1);
            CHECK(stats[1].up.cutoffs == 1);
            for (Index j : {0, 2}) {
                CHECK(stats[j].down.qualified_attempts == 0);
                CHECK(stats[j].up.qualified_attempts == 0);
            }
        }
        // A stop before the next tree must clear the previous solve's counts.
        lp.sos_constraints = {{LpProblem::SosConstraint::Type::Sos2, {0, 1, 2}, {}, "sos2"}};
        solver.setSos2NativeBranching(true);
        solver.setNodeLimit(0);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::NodeLimit);
        CHECK(solver.getBranchCutoffStats().empty());
    }

    SECTION("An infeasible LP counts even when no optimal objective exists") {
        lp.col_upper[2] = 1.5;
        solver.setPresolve(false);
        solver.setLpObjectiveCutoffEnabled(false);  // It ends the LP before its verdict (#889).
        solver.setBranchCutoffStatsEnabled(true);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        const auto& stats = solver.getBranchCutoffStats();
        REQUIRE(stats.size() == 3);
        CHECK(stats[1].up.qualified_attempts == 1);
        CHECK(stats[1].up.cutoffs == 1);
        CHECK(solver.getConflictStats().lp_infeasible_conflicts == 1);
    }

    SECTION("Queued children and LPs without a verdict supply no attempts") {
        solver.setPresolve(false);
        solver.setBranchCutoffStatsEnabled(true);
        solver.load(lp);
        solver.setNodeLimit(1);
        REQUIRE(solver.solve().status == Status::NodeLimit);
        const auto& stats = solver.getBranchCutoffStats();
        REQUIRE(stats.size() == 3);
        CHECK(stats[1].down.qualified_attempts == 0);
        CHECK(stats[1].up.qualified_attempts == 0);
        solver.setNodeLimit(20);
        solver.setNodeLpIterationLimit(0);
        REQUIRE(solver.solve().status != Status::Optimal);
        CHECK(solver.getLpStats().nodes_dropped_no_verdict > 0);
        REQUIRE(stats.size() == 3);
        CHECK(stats[1].down.qualified_attempts == 0);
        CHECK(stats[1].up.qualified_attempts == 0);
    }
}

TEST_CASE("MipSolver: pre-LP propagation leaves an inconclusive node LP intact", "[mip][domain]") {
    // x is binary, z continuous. Both children of the root's x=0.5 have an
    // LP solution. Propagation can tighten z in the down child, but that
    // tightening is deliberately not applied to the LP.
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.5};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Continuous};
    lp.num_rows = 1;
    lp.row_lower = {0.5};
    lp.row_upper = {kInf};
    lp.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setObjectivePropagationEnabled(false);  // Its tightenings shift the counts (#233).
    solver.setCutoffProbing(false);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    CHECK_THAT(baseline.objective, WithinAbs(0.75, 1e-8));
    const auto baseline_stats = solver.getLpStats();

    solver.setPreLpPropagationEnabled(true);
    const auto screened = solver.solve();
    CHECK(screened.status == baseline.status);
    CHECK(screened.objective == baseline.objective);
    CHECK(screened.nodes == baseline.nodes);
    CHECK(screened.lp_iterations == baseline.lp_iterations);
    const auto& stats = solver.getLpStats();
    CHECK(stats.pre_lp_propagation_calls > 0);
    CHECK(stats.pre_lp_propagation_pruned == 0);
    CHECK(stats.warm_starts == baseline_stats.warm_starts);
    CHECK(stats.cold_starts == baseline_stats.cold_starts);
}

TEST_CASE("MipSolver: a kept row fixing reaches the first LP and stays local", "[mip][domain]") {
    // The root LP takes x=0.5, z=0. The down child requires z=1, although
    // its unpropagated LP takes z=0.5. The up child wins with z=0.
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.5};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 1;
    lp.row_lower = {0.5};
    lp.row_upper = {kInf};
    lp.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setObjectiveIntegralityEnabled(false);   // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setTreePresolveAutoTuning(false);
    solver.setTreePresolveControls(1, 1, 1);
    solver.setObjectivePropagationEnabled(false);  // Its tightenings shift the counts (#233).
    solver.setCutoffProbing(false);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    CHECK(solver.getLpStats().pre_lp_propagation_fixings == 0);
    CHECK(solver.getTreePresolveStats().lp_resolves == 1);
    const auto baseline_branching = solver.getBranchingStats();

    solver.setPreLpPropagationBoundsEnabled(true);
    const auto tightened = solver.solve();
    REQUIRE(tightened.status == Status::Optimal);
    CHECK_THAT(tightened.objective, WithinAbs(1.0, 1e-8));
    REQUIRE(tightened.solution.size() == 2);
    CHECK_THAT(tightened.solution[0], WithinAbs(1.0, 1e-8));
    CHECK_THAT(tightened.solution[1], WithinAbs(0.0, 1e-8));
    const auto& stats = solver.getLpStats();
    CHECK(stats.pre_lp_propagation_calls == 2);
    CHECK(stats.pre_lp_propagation_fixings == 1);
    CHECK(stats.warm_starts + stats.cold_starts == 2);
    CHECK(solver.getTreePresolveStats().lp_resolves == 0);
    const auto& branching = solver.getBranchingStats();
    // z's fixing is part of what branching x does, so the sample counts.
    CHECK(branching.pseudocost_updates_tree + branching.pseudocost_tree_skipped ==
          baseline_branching.pseudocost_updates_tree + baseline_branching.pseudocost_tree_skipped);

    // It does not count where children do not inherit such bounds.
    solver.setInheritBoundsEnabled(false);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(branching.pseudocost_updates_tree + branching.pseudocost_tree_skipped ==
          baseline_branching.pseudocost_updates_tree + baseline_branching.pseudocost_tree_skipped -
              1);
    solver.setInheritBoundsEnabled(true);

    // It does not depend on the depths that tree presolve is scheduled at.
    solver.setTreePresolveControls(1, 1, 2);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK(solver.getLpStats().pre_lp_propagation_calls == 2);
    CHECK(solver.getLpStats().pre_lp_propagation_fixings == 1);
    CHECK(solver.getTreePresolveStats().lp_resolves == 0);
}

TEST_CASE("MipSolver: on a mixed model only integer row bounds reach the node LP",
          "[mip][domain]") {
    // As above, with a continuous w >= z that costs nothing. The down child's
    // LP takes z=0.5 and has to branch again, unless it gets z=1. With z=1 in
    // the up child too, the optimum would be 2.5.
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {1.0, 1.5, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {0.5, 0.0};
    lp.row_upper = {kInf, kInf};
    lp.matrix = SparseMatrix(2, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 1, -1.0}, {1, 2, 1.0}});
    const auto solve = [&](bool keep, bool z_integer) {
        lp.col_type[1] = z_integer ? VarType::Binary : VarType::Continuous;
        // The row then fixes a continuous z at 0.5 in the down child.
        lp.col_upper[1] = z_integer ? 1.0 : 0.5;
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setStrongBranchingEnabled(false);
        solver.setBoundConflictLearningEnabled(false);
        solver.setObjectiveIntegralityEnabled(false);
        solver.setObjectivePropagationEnabled(false);
        solver.setCutoffProbing(false);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setPreLpPropagationBoundsEnabled(keep);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(z_integer ? 1.0 : 0.75, 1e-8));
        return std::pair{result.nodes, solver.getLpStats().pre_lp_propagation_fixings};
    };
    const auto dropped = solve(false, true);
    const auto kept = solve(true, true);
    CHECK(dropped.second == 0);
    CHECK(kept.second == 1);
    CHECK(kept.first < dropped.first);
    // The fixing of a continuous z stays out of the LP, which would count it.
    CHECK(solve(true, false) == solve(false, false));
}

TEST_CASE("MipSolver: no pseudocost sample where row bounds move the branched column on",
          "[mip][domain][branching]") {
    // x = 2y with both integer, and the cost is 10 (2.5 - x) below 2.5 and
    // x - 2.5 above. Branching up from x=2.5 gives x >= 3, which the row makes
    // x >= 4: that LP's gain is not one of moving x by a half. The pass visits
    // as many rows as the model has, so rows on a column of their own let it
    // reach its end.
    constexpr Index other_rows = 9;
    LpProblem lp;
    lp.num_cols = 4;
    lp.obj = {0.0, 0.0, 1.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 5.0, 100.0, 1.0};
    lp.col_type = {VarType::Integer, VarType::Integer, VarType::Continuous, VarType::Continuous};
    lp.num_rows = 3 + other_rows;
    lp.row_lower = {0.0, -2.5, 25.0};
    lp.row_upper = {0.0, kInf, kInf};
    std::vector<Triplet> entries{{0, 0, 1.0}, {0, 1, -2.0}, {1, 0, -1.0},
                                 {1, 2, 1.0}, {2, 0, 10.0}, {2, 2, 1.0}};
    for (Index i = 3; i < lp.num_rows; ++i) {
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(1.0);
        entries.push_back({i, 3, 1.0});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    const auto solve = [&](bool parity) {
        lp.row_lower[0] = parity ? 0.0 : -kInf;
        lp.row_upper[0] = parity ? 0.0 : kInf;
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setStrongBranchingEnabled(false);
        solver.setBoundConflictLearningEnabled(false);
        solver.setObjectiveIntegralityEnabled(false);
        solver.setObjectivePropagationEnabled(false);
        solver.setCutoffProbing(false);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setPreLpPropagationBoundsEnabled(true);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(parity ? 1.5 : 0.5, 1e-7));
        CHECK(result.nodes == 3);
        const auto& stats = solver.getBranchingStats();
        return stats.pseudocost_updates_tree + stats.pseudocost_tree_skipped;
    };
    // The incumbent's cutoff prunes the down child of both trees.
    CHECK(solve(true) == 0);
    CHECK(solve(false) == 1);
}

// ---------------------------------------------------------------------------
// Helper: set packing on an odd cycle (5-hole)
// min -x0 -x1 -x2 -x3 -x4  s.t. x_i + x_{i+1 mod 5} <= 1, all binary
// LP relaxation optimum is the fractional point (.5, ..., .5) with value -2.5;
// the MIP optimum is -2 and only branching closes the gap.
// ---------------------------------------------------------------------------

static LpProblem buildOddCycleSetPackingMip() {
    LpProblem lp;
    lp.name = "odd_cycle_set_packing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 5;
    lp.obj.assign(5, -1.0);
    lp.col_lower.assign(5, 0.0);
    lp.col_upper.assign(5, 1.0);
    lp.col_type.assign(5, VarType::Binary);
    lp.col_names = {"x0", "x1", "x2", "x3", "x4"};

    lp.num_rows = 5;
    lp.row_lower.assign(5, -kInf);
    lp.row_upper.assign(5, 1.0);
    lp.row_names = {"c0", "c1", "c2", "c3", "c4"};

    std::vector<Triplet> trips;
    for (Index i = 0; i < 5; ++i) {
        trips.push_back({i, i, 1.0});
        trips.push_back({i, (i + 1) % 5, 1.0});
    }
    lp.matrix = SparseMatrix(5, 5, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: single conflict row whose root LP stays fractional
// min -3x1 -2x2 -0.1x3  s.t. x1 + x2 + x3 <= 1.5, all binary
// Any two variables together exceed the capacity, so the MIP optimum is -3,
// while the root LP relaxation sits at x1 = 1, x2 = 0.5.
// ---------------------------------------------------------------------------

static LpProblem buildBinaryConflictRowMip() {
    LpProblem lp;
    lp.name = "binary_conflict_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-3.0, -2.0, -0.1};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x1", "x2", "x3"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.5};
    lp.row_names = {"cap"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {0, 2, 1.0},
    };
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

TEST_CASE("MipSolver: clique table is built at root and preserves optimum", "[mip][clique]") {
    const auto lp = buildOddCycleSetPackingMip();

    MipSolver with_cliques;
    with_cliques.setVerbose(false);
    with_cliques.setCliqueTableEnabled(true);
    with_cliques.load(lp);
    const auto with_result = with_cliques.solve();

    MipSolver without_cliques;
    without_cliques.setVerbose(false);
    without_cliques.setCliqueTableEnabled(false);
    without_cliques.load(lp);
    const auto without_result = without_cliques.solve();

    REQUIRE(with_result.status == Status::Optimal);
    REQUIRE(without_result.status == Status::Optimal);
    CHECK_THAT(with_result.objective, WithinAbs(without_result.objective, 1e-9));
    CHECK_THAT(with_result.objective, WithinAbs(-2.0, 1e-9));

    const MipCliqueStats stats = with_cliques.getCliqueStats();
    CHECK(stats.enabled);
    CHECK(stats.num_binaries >= 2);
    CHECK(stats.num_conflict_edges >= 1);
    CHECK(stats.num_cliques > 0);
    CHECK(stats.build_time_seconds >= 0.0);

    const MipCliqueStats off_stats = without_cliques.getCliqueStats();
    CHECK_FALSE(off_stats.enabled);
    CHECK(off_stats.node_attachments == 0);
    CHECK_FALSE(off_stats.skipped_too_large);
    CHECK(off_stats.num_binaries == 0);
    CHECK(off_stats.num_cliques == 0);
    CHECK(off_stats.cliques_from_cuts == 0);

    // A second solve() on the same object rebuilds the table from scratch
    // instead of accumulating on top of the first solve's state.
    const auto repeat_result = with_cliques.solve();
    REQUIRE(repeat_result.status == Status::Optimal);
    CHECK_THAT(repeat_result.objective, WithinAbs(with_result.objective, 1e-9));
    const MipCliqueStats repeat_stats = with_cliques.getCliqueStats();
    CHECK(repeat_stats.num_cliques == stats.num_cliques);
    CHECK(repeat_stats.num_conflict_edges == stats.num_conflict_edges);
    CHECK(repeat_stats.cliques_from_cuts == stats.cliques_from_cuts);
}

TEST_CASE("MipSolver: clique table is on by default at any thread count", "[mip][clique]") {
    const auto lp = buildOddCycleSetPackingMip();

    // On by default (#182): a one-thread solver left at its default builds it.
    MipSolver by_default;
    by_default.setVerbose(false);
    by_default.setNumThreads(1);
    CHECK(by_default.isCliqueTableEnabled());
    by_default.load(lp);
    const auto default_result = by_default.solve();
    REQUIRE(default_result.status == Status::Optimal);
    CHECK_THAT(default_result.objective, WithinAbs(-2.0, 1e-9));
    CHECK(by_default.getCliqueStats().enabled);
    CHECK(by_default.getCliqueStats().num_cliques > 0);

    // An explicit off holds with one thread.
    MipSolver off;
    off.setVerbose(false);
    off.setNumThreads(1);
    off.setCliqueTableEnabled(false);
    CHECK_FALSE(off.isCliqueTableEnabled());
    off.load(lp);
    const auto off_result = off.solve();
    REQUIRE(off_result.status == Status::Optimal);
    CHECK_THAT(off_result.objective, WithinAbs(-2.0, 1e-9));
    CHECK_FALSE(off.getCliqueStats().enabled);
    CHECK(off.getCliqueStats().num_cliques == 0);

    // With more threads it is on by default too (#770), and an explicit off holds.
    for (const bool opt_out : {false, true}) {
        MipSolver threaded;
        threaded.setVerbose(false);
        threaded.setNumThreads(2);
        if (opt_out) {
            threaded.setCliqueTableEnabled(false);
        }
        CHECK(threaded.isCliqueTableEnabled() == !opt_out);
        threaded.load(lp);
        const auto threaded_result = threaded.solve();
        REQUIRE(threaded_result.status == Status::Optimal);
        CHECK_THAT(threaded_result.objective, WithinAbs(-2.0, 1e-9));
        CHECK(threaded.getCliqueStats().enabled == !opt_out);
        CHECK((threaded.getCliqueStats().num_cliques > 0) == !opt_out);
    }
}

TEST_CASE("MipSolver: clique table is built over Integer [0, 1] columns", "[mip][clique]") {
    // The same 0/1 model with its columns typed the way MIPLIB's MARKER INTORG
    // integers read in (issue #218): the table must not come out empty.
    auto lp = buildOddCycleSetPackingMip();
    for (Index j = 0; j < lp.num_cols; ++j) {
        REQUIRE(lp.col_lower[j] == 0.0);
        REQUIRE(lp.col_upper[j] == 1.0);
        lp.col_type[j] = VarType::Integer;
    }

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCliqueTableEnabled(true);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-2.0, 1e-9));

    const MipCliqueStats stats = solver.getCliqueStats();
    CHECK(stats.num_binaries == lp.num_cols);
    CHECK(stats.num_conflict_edges >= 1);
    CHECK(stats.num_cliques > 0);
}

TEST_CASE("MipSolver: root cuts feed the clique table", "[mip][clique]") {
    const auto lp = buildBinaryConflictRowMip();

    MipSolver solver;
    solver.setVerbose(false);
    // Keep the root LP fractional so the cut loop actually runs.
    solver.setPresolve(false);
    solver.setCutsEnabled(true);
    solver.setCliqueTableEnabled(true);
    solver.setCutFamilyEnabled(CutFamily::Gomory, false);
    solver.setCutFamilyEnabled(CutFamily::Mir, false);
    solver.setCutFamilyEnabled(CutFamily::Cover, false);
    solver.setCutFamilyEnabled(CutFamily::ImpliedBound, false);
    solver.setCutFamilyEnabled(CutFamily::ZeroHalf, false);
    solver.setCutFamilyEnabled(CutFamily::Mixing, false);
    solver.setCutFamilyEnabled(CutFamily::Clique, true);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-3.0, 1e-9));

    const MipCliqueStats stats = solver.getCliqueStats();
    CHECK(stats.enabled);
    CHECK(stats.num_binaries == 3);
    // The single capacity row makes every pair conflict, so the root table
    // already holds the maximal clique, and the root cut loop hands at least
    // one unit-coefficient rhs-1 cut back to it.
    CHECK(stats.num_cliques >= 1);
    CHECK(stats.cliques_from_cuts >= 1);
}

// ---------------------------------------------------------------------------
// Helper: a 12-cycle of set-packing rows (which give the conflict graph real
// edges, hence real cliques) plus an equality row forcing sum(x) = 4.5. The
// equality is integer-infeasible, so the search cannot close at the root and
// must descend far enough for in-tree propagation to run. This is what makes
// the clique table observable at node level.
// ---------------------------------------------------------------------------

static LpProblem buildCliquePropagationMip() {
    constexpr Index n = 12;
    LpProblem lp;
    lp.name = "clique_propagation_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, -1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);

    lp.num_rows = n + 1;
    lp.row_lower.assign(n, -kInf);
    lp.row_upper.assign(n, 1.0);
    lp.row_lower.push_back(4.5);
    lp.row_upper.push_back(4.5);

    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 1.0});
        trips.push_back({i, (i + 1) % n, 1.0});
    }
    for (Index j = 0; j < n; ++j) {
        trips.push_back({n, j, 1.0});
    }
    lp.matrix = SparseMatrix(n + 1, n, std::move(trips));
    return lp;
}

TEST_CASE("MipSolver: clique table reaches the node propagators", "[mip][clique]") {
    const auto lp = buildCliquePropagationMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(true);
    solver.setCliqueTableEnabled(true);
    solver.setNodeLimit(300);
    solver.load(lp);
    const auto result = solver.solve();

    const MipCliqueStats stats = solver.getCliqueStats();
    REQUIRE(stats.enabled);
    REQUIRE(stats.num_cliques > 0);
    // Criterion 3: without the two setCliqueTable calls in processNode this is
    // zero and every other assertion in the clique tests still passes.
    CHECK(stats.node_attachments > 0);
    CHECK((result.status == Status::Infeasible || result.status == Status::NodeLimit ||
           result.status == Status::Optimal));

    MipSolver off;
    off.setVerbose(false);
    off.setCutsEnabled(false);
    off.setPresolve(false);
    off.setTreePresolveEnabled(true);
    off.setCliqueTableEnabled(false);
    off.setNodeLimit(300);
    off.load(lp);
    const auto off_result = off.solve();
    CHECK(off.getCliqueStats().node_attachments == 0);
    CHECK(off_result.status == result.status);
}

TEST_CASE("MipSolver: stable search profile is reproducible", "[mip][search]") {
    auto lp = buildSearchStagnationMip();

    MipSolver solver_a;
    solver_a.setVerbose(false);
    solver_a.setCutsEnabled(false);
    solver_a.setPresolve(false);
    solver_a.setSearchProfile(SearchProfile::Stable);
    solver_a.setHeuristicMode(HeuristicRuntimeMode::Deterministic);
    solver_a.setHeuristicSeed(42);
    solver_a.setNodeLimit(300);
    solver_a.load(lp);
    const auto a = solver_a.solve();

    MipSolver solver_b;
    solver_b.setVerbose(false);
    solver_b.setCutsEnabled(false);
    solver_b.setPresolve(false);
    solver_b.setSearchProfile(SearchProfile::Stable);
    solver_b.setHeuristicMode(HeuristicRuntimeMode::Deterministic);
    solver_b.setHeuristicSeed(42);
    solver_b.setNodeLimit(300);
    solver_b.load(lp);
    const auto b = solver_b.solve();

    REQUIRE(a.status == b.status);
    CHECK(a.nodes == b.nodes);
    CHECK_THAT(a.work_units, WithinAbs(b.work_units, 1e-9));
}

TEST_CASE("MipSolver: aggressive search profile switches and restarts", "[mip][search]") {
    auto lp = buildSearchStagnationMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setSearchProfile(SearchProfile::Aggressive);
    solver.setRestartsEnabled(true);
    solver.setRestartControls(8, 2);
    solver.setNodeLimit(300);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::Infeasible || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
    const auto& sstats = solver.getSearchStats();
    CHECK(sstats.policy_switches >= 1);
    CHECK(sstats.restarts >= 1);
    CHECK(sstats.restart_nodes_dropped == 0);
    CHECK(sstats.strong_budget_updates >= 1);
    CHECK_FALSE(solver.getSerialNodePolicyStats().policy.has_value());

    solver.setSerialNodePolicyOverride(NodePolicy::DepthBiased);
    const auto pinned = solver.solve();
    const auto& policy_stats = solver.getSerialNodePolicyStats();
    REQUIRE(policy_stats.policy == NodePolicy::DepthBiased);
    CHECK(sstats.policy_switches == 1);
    CHECK(policy_stats.restarts == sstats.restarts);
    CHECK(policy_stats.restarts >= 1);
    CHECK(sstats.restart_nodes_dropped == 0);
    CHECK(policy_stats.nodes_selected == pinned.nodes - 1);
}

TEST_CASE("MipSolver: overhead accounting uses the earlier scripted deadline", "[mip][overhead]") {
    using namespace std::chrono_literals;
    const Deadline::Clock::time_point start{};
    auto budget = test::MipSolverRestartAccess::overheadBudget();
    budget.setLimit(MipOverheadLimit{0.25, 3});
    budget.reset(20);

    const auto first = budget.start(19, start + 1s);
    CHECK(first.allowance_deadline);
    CHECK_FALSE(first.deadline.passed(start + 6s - 1ms));
    CHECK(first.deadline.passed(start + 6s));
    CHECK(first.work_left > 3);
    budget.charge(first, start + 3s, 7);

    // Ordinary search between charges leaves three seconds of allowance.
    const auto later = budget.start(7, start + 13s);
    CHECK(later.allowance_deadline);
    CHECK_FALSE(later.deadline.passed(start + 16s - 1ms));
    CHECK(later.deadline.passed(start + 16s));
    budget.charge(later, start + 15s, 1);
    CHECK(budget.secondsLeft(5) == 1);
    CHECK(budget.secondsLeft(0) == 0);

    // A separate solve reaches the global deadline with allowance left.
    auto clipped_budget = budget;
    const auto clipped = clipped_budget.start(0.5, start + 19500ms);
    CHECK_FALSE(clipped.allowance_deadline);
    CHECK_FALSE(clipped.deadline.passed(start + 20s - 1ms));
    CHECK(clipped.deadline.passed(start + 20s));
    clipped_budget.charge(clipped, start + 20s, 2);
    CHECK(clipped_budget.usage.seconds == 4.5);
    CHECK(clipped_budget.usage.work == 10);
    const auto tied = budget.start(1, start + 19s);
    CHECK_FALSE(tied.allowance_deadline);
    CHECK(tied.deadline.passed(start + 20s));

    const auto last = budget.start(4, start + 16s);
    CHECK(last.allowance_deadline);
    CHECK_FALSE(last.deadline.passed(start + 17s - 1ms));
    CHECK(last.deadline.passed(start + 17s));
    budget.charge(last, start + 17s, 1);
    CHECK(budget.usage.seconds == 5);
    CHECK(budget.usage.work == 9);
    CHECK(budget.start(3, start + 17s).deadline.passed(start + 17s));

    budget.reset(20);
    CHECK(budget.usage.seconds == 0);
    CHECK(budget.usage.work == 0);
    CHECK(budget.secondsLeft(20) == 5);

    budget.reset(kInf);
    const auto unlimited = budget.start(kInf, start);
    CHECK_FALSE(unlimited.deadline.isSet());
    CHECK(unlimited.work_left == 3);
    budget.charge(unlimited, start + 50s, 2);
    const auto remaining = budget.start(kInf, start + 60s);
    CHECK(remaining.work_left == 1);
    budget.charge(remaining, start + 120s, 1);
    CHECK(budget.start(kInf, start + 120s).work_left == 0);
    CHECK(budget.usage.work == 3);

    budget.setLimit(std::nullopt);
    budget.reset(20);
    const auto disabled = budget.start(4, start);
    CHECK_FALSE(disabled.allowance_deadline);
    CHECK(disabled.work_left > 3);
    CHECK(disabled.deadline.passed(start + 4s));
    budget.charge(disabled, start + 1s, 10);
    CHECK(budget.usage.seconds == 0);
    CHECK(budget.usage.work == 0);
}

TEST_CASE("MipSolver: geometric serial restart spacing starts fresh on every solve",
          "[mip][search]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setRestartsEnabled(true);
    solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    solver.setRestartControls(8, 2);
    solver.load(buildSearchStagnationMip());

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Infeasible);
    REQUIRE(solver.getSearchStats().restarts > 3);

    solver.setGeometricRestartsEnabled(true);
    // The root counts towards the node limit. A limit at the boundary
    // prevents another loop iteration, so the first restart needs limit 10.
    constexpr std::array<std::pair<Int, Int>, 6> cases{
        {{9, 0}, {10, 1}, {25, 1}, {26, 2}, {57, 2}, {58, 3}}};
    solver.setTimeLimit(kInf);
    for (const bool capped : {false, true}) {
        if (capped) {
            solver.setRestartOverheadAllowance(MipOverheadLimit{0.0, 2});
        }
        for (const auto& [limit, expected_restarts] : cases) {
            CAPTURE(capped, limit);
            solver.setNodeLimit(limit);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::NodeLimit);
            CHECK(result.nodes == limit);
            const Int funded = capped ? std::min(expected_restarts, 2) : expected_restarts;
            CHECK(solver.getSearchStats().restarts == funded);
            CHECK(solver.getRestartOverheadUsage().work ==
                  static_cast<std::uint64_t>(capped ? funded : 0));
            CHECK((solver.getRestartOverheadStats().skipped_budget > 0) ==
                  (capped && expected_restarts > 2));
            CHECK(solver.getSearchStats().restart_nodes_dropped == 0);
        }
    }

    solver.setNodeLimit(baseline.nodes + 1);
    const auto spaced = solver.solve();
    CHECK(spaced.status == baseline.status);
    CHECK(spaced.nodes == baseline.nodes);
    CHECK(solver.getSearchStats().restarts == 2);
    CHECK(solver.getRestartOverheadUsage().work == 2);
    CHECK(solver.getRestartOverheadStats().skipped_budget > 0);
    CHECK(solver.getSearchStats().restart_nodes_dropped == 0);

    solver.setRestartControls(8, baseline.nodes);
    CHECK(solver.solve().status == baseline.status);
    CHECK(solver.getSearchStats().restarts == 0);
    CHECK(solver.getRestartOverheadStats().skipped_small_frontier > 0);
    CHECK(solver.getRestartOverheadStats().skipped_budget == 0);
    CHECK(solver.getRestartOverheadUsage().work == 0);

    solver.setRestartControls(8, 2);
    solver.setSearchProfile(SearchProfile::Stable);
    CHECK(solver.solve().status == baseline.status);
    CHECK(solver.getSearchStats().restarts == 0);
}

// Three knapsacks over 12 binaries, optimum -72. The root's heuristics stop
// short of it without sub-MIPs and the feasibility jump, so the tree improves
// the incumbent.
static LpProblem buildTreeIncumbentMip() {
    LpProblem lp;
    lp.num_cols = 12;
    lp.num_rows = 3;
    lp.obj = {-16, -3, -8, -16, -18, -12, -19, -9, -8, -1, -18, -16};
    lp.col_lower.assign(lp.num_cols, 0);
    lp.col_upper.assign(lp.num_cols, 1);
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.row_lower.assign(lp.num_rows, -kInf);
    lp.row_upper = {52.5, 51.5, 44.5};
    constexpr Real weights[3][12] = {{2, 14, 4, 12, 4, 17, 10, 17, 15, 17, 3, 5},
                                     {19, 10, 20, 13, 11, 3, 16, 1, 17, 11, 6, 11},
                                     {11, 11, 9, 11, 12, 2, 17, 14, 1, 2, 6, 15}};
    std::vector<Triplet> entries;
    for (Index row = 0; row < lp.num_rows; ++row) {
        for (Index col = 0; col < lp.num_cols; ++col) {
            entries.push_back({row, col, weights[row][col]});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

TEST_CASE("MipSolver: an incumbent improvement preserves spent restart work", "[mip][overhead]") {
    const LpProblem lp = buildTreeIncumbentMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setTimeLimit(kInf);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setRestartsEnabled(true);
    solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    solver.setRestartControls(8, 2);
    solver.setGapTolerance(0);
    solver.setRestartOverheadAllowance(MipOverheadLimit{0, 1});
    solver.setObjectivePropagationEnabled(false);  // Its tightenings shift the counts (#233).
    solver.load(lp);

    // The first restart spends the allowance before the tree improves the
    // root incumbent. Later progress changes eligibility, but adds no work.
    solver.setNodeLimit(10);
    const auto early = solver.solve();
    REQUIRE(early.status == Status::NodeLimit);
    REQUIRE_FALSE(early.solution.empty());
    CHECK(solver.getSerialNodePolicyStats().incumbents_accepted == 0);
    CHECK(solver.getSearchStats().restarts == 1);
    CHECK(solver.getRestartOverheadUsage().work == 1);
    const auto first_skips = solver.getRestartOverheadStats();
    CHECK(first_skips.skipped_budget == 0);

    solver.setNodeLimit(std::numeric_limits<Int>::max());
    const auto complete = solver.solve();
    REQUIRE(complete.status == Status::Optimal);
    CHECK(complete.objective == -72);
    CHECK(complete.best_bound == -72);
    CHECK(complete.objective < early.objective);
    CHECK(solver.getSerialNodePolicyStats().incumbents_accepted > 0);
    CHECK(solver.getSearchStats().restarts == 1);
    CHECK(solver.getSearchStats().restart_nodes_dropped == 0);
    CHECK(solver.getRestartOverheadUsage().work == 1);
    CHECK(solver.getRestartOverheadStats().skipped_budget > first_skips.skipped_budget);
    CHECK(solver.getRestartOverheadStats().skipped_recent_progress >
          first_skips.skipped_recent_progress);
}

TEST_CASE("MipSolver: seeded branch diversification starts with actual serial restarts",
          "[mip][search]") {
    // Independent copies of the parity-with-escape row give the LP two
    // fractional candidates and the integer problem a known optimum of two.
    auto lp = buildSearchStagnationMipWithEscape();
    const Index cols_per_row = lp.num_cols;
    lp.num_rows = 2;
    lp.num_cols *= 2;
    lp.row_lower.resize(lp.num_rows, 4.5);
    lp.row_upper.resize(lp.num_rows, 4.5);
    lp.row_names.clear();
    lp.col_names.clear();
    lp.obj.resize(lp.num_cols, 0.0);
    lp.obj.back() = 1.0;
    lp.col_lower.resize(lp.num_cols, 0.0);
    lp.col_upper.resize(lp.num_cols, 1.0);
    lp.col_type.resize(lp.num_cols, VarType::Binary);
    std::vector<Triplet> entries;
    for (Index row = 0; row < lp.num_rows; ++row) {
        for (Index col = 0; col < cols_per_row; ++col) {
            entries.push_back({row, row * cols_per_row + col, col + 1 == cols_per_row ? 0.5 : 1.0});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));

    MipSolver solver;
    solver.setBoundConflictLearningEnabled(false);  // It prunes a child before its LP.
    solver.setObjectiveIntegralityEnabled(false);   // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setCutsEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setRestartsEnabled(true);
    solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    solver.setRestartControls(8, 2);
    solver.setGapTolerance(0.0);
    solver.setHeuristicSeed(2);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    REQUIRE(baseline.objective == 2.0);
    REQUIRE(solver.getSearchStats().restarts >= 2);
    CHECK(solver.getSearchStats().restart_branch_eligible == 0);

    solver.setRestartBranchDiversificationEnabled(true);
    solver.setNodeLimit(9);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getSearchStats().restarts == 0);
    CHECK(solver.getSearchStats().restart_branch_eligible == 0);
    solver.setNodeLimit(std::numeric_limits<Int>::max());

    const auto diversified = solver.solve();
    const auto stats = solver.getSearchStats();
    CHECK(diversified.status == baseline.status);
    CHECK(diversified.objective == baseline.objective);
    CHECK(diversified.best_bound == baseline.best_bound);
    CHECK(stats.restart_branch_changes > 0);
    CHECK(stats.first_restart_branch_phase > 0);
    CHECK(stats.restart_branch_last_phase > stats.first_restart_branch_phase);
    CHECK(stats.restart_branch_last_phase <= stats.restarts);
    CHECK(stats.first_restart_branch_variable != stats.first_restart_branch_baseline);
    CHECK(stats.restart_nodes_dropped == 0);
    CHECK(solver.getLpStats().nodes_dropped_no_verdict == 0);

    const auto repeated = solver.solve();
    const auto& again = solver.getSearchStats();
    CHECK(repeated.status == diversified.status);
    CHECK(repeated.objective == diversified.objective);
    CHECK(repeated.best_bound == diversified.best_bound);
    CHECK(repeated.nodes == diversified.nodes);
    CHECK(again.restarts == stats.restarts);
    CHECK(again.restart_branch_eligible == stats.restart_branch_eligible);
    CHECK(again.restart_branch_changes == stats.restart_branch_changes);
    CHECK(again.first_restart_branch_phase == stats.first_restart_branch_phase);
    CHECK(again.first_restart_branch_node_id == stats.first_restart_branch_node_id);
    CHECK(again.first_restart_branch_variable == stats.first_restart_branch_variable);

    lp.sos_constraints = {{LpProblem::SosConstraint::Type::Sos2, {0, 1, 2}, {}, "sos2"}};
    solver.setSos2NativeBranching(true);
    solver.setNodeLimit(0);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(again.restarts == 0);
    CHECK(again.restart_branch_eligible == 0);
    CHECK(again.restart_branch_changes == 0);
    CHECK(again.restart_branch_last_phase == 0);
    CHECK(again.first_restart_branch_phase == 0);
    CHECK(again.first_restart_branch_node_id == -1);
}

TEST_CASE("MipSolver: conflict restarts preserve open nodes and learned state",
          "[mip][conflicts][search]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setBoundConflictLearningEnabled(true);
    solver.setNodePropagationLoopEnabled(false);  // Its rows leave the clauses no bound.
    solver.setGapTolerance(0.0);
    // Fix the queue order so that a policy reset consumes activity without
    // changing which nodes, clauses, and pseudocost observations we see.
    solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    solver.setRestartControls(10000, 2);
    solver.load(buildSearchStagnationMipWithEscape());

    const auto both_off = solver.solve();
    REQUIRE(both_off.status == Status::Optimal);
    CHECK(both_off.objective == 1.0);
    CHECK(solver.getSearchStats().restarts == 0);

    solver.setConflictActivityBranchingEnabled(true);
    const auto baseline = solver.solve();
    const auto conflicts = solver.getConflictStats();
    const auto branching = solver.getBranchingStats();
    REQUIRE(baseline.status == both_off.status);
    CHECK(baseline.objective == both_off.objective);
    REQUIRE(conflicts.bound_conflicts_learned > 2);
    REQUIRE(conflicts.bound_conflict_tightenings > 0);
    REQUIRE(branching.pseudocost_updates_tree > 0);
    REQUIRE(branching.pseudocost_hits > 0);
    CHECK(solver.getSearchStats().restarts == 0);

    solver.setConflictRestartThreshold(2);
    const auto restarted = solver.solve();
    const auto search = solver.getSearchStats();
    const auto retained_scores = test::MipSolverRestartAccess::conflictScores(solver);
    REQUIRE(search.conflict_restarts > 1);
    REQUIRE(std::ranges::any_of(retained_scores, [](Real score) { return score > 0.0; }));
    CHECK(search.restarts == search.conflict_restarts);
    // At most one conflict is published per node in this fixture. Two
    // publications with intervening decay cannot reach the threshold of two.
    CHECK(search.conflict_restarts <= conflicts.learned / 3);
    CHECK(search.last_conflict_restart_activity > 2.0);
    CHECK(search.last_conflict_restart_activity < 3.0);
    CHECK(search.restart_nodes_dropped == 0);
    CHECK(restarted.status == baseline.status);
    CHECK(restarted.objective == baseline.objective);
    CHECK(restarted.nodes == baseline.nodes);
    CHECK(restarted.lp_iterations == baseline.lp_iterations);
    CHECK(solver.getConflictStats().bound_conflicts_learned == conflicts.bound_conflicts_learned);
    CHECK(solver.getConflictStats().bound_conflict_tightenings ==
          conflicts.bound_conflict_tightenings);
    CHECK(solver.getConflictStats().bound_conflict_cutoffs == conflicts.bound_conflict_cutoffs);
    CHECK(solver.getBranchingStats().pseudocost_updates_tree == branching.pseudocost_updates_tree);
    CHECK(solver.getBranchingStats().pseudocost_hits == branching.pseudocost_hits);
    CHECK(solver.getBranchingStats().strong_branch_probes == branching.strong_branch_probes);

    solver.setTimeLimit(kInf);
    solver.setRestartOverheadAllowance(MipOverheadLimit{0.0, 1});
    const auto capped = solver.solve();
    CHECK(capped.status == baseline.status);
    CHECK(capped.objective == baseline.objective);
    CHECK(capped.best_bound == baseline.best_bound);
    CHECK(capped.nodes == baseline.nodes);
    CHECK(solver.getSearchStats().restarts == 1);
    CHECK(solver.getSearchStats().conflict_restarts == 1);
    CHECK(solver.getRestartOverheadUsage().work == 1);
    CHECK(solver.getRestartOverheadStats().skipped_budget > 0);
    CHECK(solver.getRestartOverheadStats().skipped_recent_progress == 0);
    CHECK(solver.getSearchStats().restart_nodes_dropped == 0);
    solver.setRestartOverheadAllowance(std::nullopt);

    // The incumbent's path is already closed when the conflict restarts in
    // this fixture. Enabling guidance therefore leaves the traversal intact.
    solver.setIncumbentGuidedRestartsEnabled(true);
    const auto guided = solver.solve();
    CHECK(solver.getSearchStats().conflict_restarts == search.conflict_restarts);
    CHECK(solver.getSearchStats().incumbent_restart_no_match +
              solver.getSearchStats().incumbent_restart_no_incumbent ==
          search.conflict_restarts);
    CHECK(solver.getSearchStats().incumbent_restart_promotions == 0);
    CHECK(guided.status == restarted.status);
    CHECK(guided.objective == restarted.objective);
    CHECK(guided.nodes == restarted.nodes);
    CHECK(guided.lp_iterations == restarted.lp_iterations);
    CHECK(solver.getConflictStats().bound_conflict_tightenings ==
          conflicts.bound_conflict_tightenings);
    CHECK(solver.getConflictStats().bound_conflict_cutoffs == conflicts.bound_conflict_cutoffs);
    CHECK(solver.getBranchingStats().pseudocost_hits == branching.pseudocost_hits);
    CHECK(test::MipSolverRestartAccess::conflictScores(solver) == retained_scores);
    solver.setIncumbentGuidedRestartsEnabled(false);

    // Conflict activity alone fired several times above. A minimum interval
    // longer than the entire search defers all of those restarts.
    REQUIRE(baseline.nodes < 10000);
    solver.setGeometricRestartsEnabled(true);
    const auto deferred = solver.solve();
    CHECK(deferred.status == baseline.status);
    CHECK(deferred.objective == baseline.objective);
    CHECK(deferred.nodes == baseline.nodes);
    CHECK(solver.getSearchStats().restarts == 0);
    CHECK(solver.getConflictStats().bound_conflicts_learned == conflicts.bound_conflicts_learned);

    // Allow only the conflict trigger. Give the fixture time to publish
    // conflicts before checking each side of the first spacing boundary.
    solver.setRestartControls(32, 2);
    solver.setConflictRestartThreshold(1);
    solver.setNodeLimit(33);
    solver.setGeometricRestartsEnabled(false);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getSearchStats().conflict_restarts > 0);
    solver.setGeometricRestartsEnabled(true);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getSearchStats().conflict_restarts == 0);
    solver.setNodeLimit(34);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    CHECK(solver.getSearchStats().conflict_restarts == 1);
    CHECK(solver.getSearchStats().restart_nodes_dropped == 0);

    solver.setGeometricRestartsEnabled(false);
    solver.setRestartControls(10000, 2);
    solver.setConflictRestartThreshold(2);
    solver.setNodeLimit(std::numeric_limits<Int>::max());

    solver.setSerialNodePolicyOverride(std::nullopt);
    const auto scheduled = solver.solve();
    CHECK(scheduled.status == both_off.status);
    CHECK(scheduled.objective == both_off.objective);
    CHECK(solver.getSearchStats().conflict_restarts > 0);

    solver.setSearchProfile(SearchProfile::Stable);
    CHECK(solver.solve().status == Status::Optimal);
    CHECK(solver.getSearchStats().restarts == 0);
    CHECK(solver.getSearchStats().conflict_restarts == 0);
    CHECK(solver.getSearchStats().last_conflict_restart_activity == 0.0);
}

TEST_CASE("MipSolver: serial restarts prefer an incumbent-compatible path", "[mip][search]") {
    LpProblem lp;
    lp.num_cols = 12;
    lp.num_rows = 3;
    lp.obj = {-11, -15, -12, -14, -10, -17, -20, -17, -3, -2, -19, -17};
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.row_lower.assign(lp.num_rows, -kInf);
    lp.row_upper = {52.5, 51.5, 44.5};
    constexpr Real weights[3][12] = {{16, 14, 11, 8, 8, 14, 1, 13, 19, 1, 19, 15},
                                     {3, 5, 12, 13, 20, 18, 10, 14, 3, 18, 15, 5},
                                     {7, 3, 6, 15, 13, 2, 19, 15, 8, 9, 1, 20}};
    std::vector<Triplet> entries;
    for (Index row = 0; row < lp.num_rows; ++row) {
        for (Index col = 0; col < lp.num_cols; ++col) {
            entries.push_back({row, col, weights[row][col]});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));

    MipSolver solver;
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    // The tree below is this score's, not the default's (#915).
    solver.setBranchScoreMode(BranchScoreMode::LargerGain);
    solver.setInheritBoundsEnabled(false);        // Nor does it inherit bounds (#929).
    solver.setNodePropagationLoopEnabled(false);  // Nor keep a node's row bounds.
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setCutoffProbing(false);
    solver.setRestartsEnabled(true);
    solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    solver.setRestartControls(8, 2);
    solver.setGapTolerance(0.0);
    solver.load(lp);

    const auto baseline = solver.solve();
    REQUIRE(baseline.status == Status::Optimal);
    CHECK(baseline.objective == -73.0);
    REQUIRE(solver.getSearchStats().restarts > 0);
    CHECK(solver.getSearchStats().incumbent_restart_selections == 0);

    solver.setIncumbentGuidedRestartsEnabled(true);
    const auto guided = solver.solve();
    const auto& stats = solver.getSearchStats();
    CAPTURE(stats.incumbent_restart_selections, stats.incumbent_restart_no_incumbent,
            stats.incumbent_restart_no_match, stats.first_incumbent_restart_promoted_id,
            stats.first_incumbent_restart_policy_id);
    CHECK(stats.incumbent_restart_promotions > 0);
    CHECK(stats.first_incumbent_restart_promoted_id == 15);
    CHECK(stats.first_incumbent_restart_policy_id == 14);
    CHECK(std::isfinite(stats.first_incumbent_restart_pool_objective));
    CHECK(stats.restart_nodes_dropped == 0);
    CHECK(guided.status == baseline.status);
    CHECK(guided.objective == baseline.objective);
    CHECK(guided.best_bound == baseline.best_bound);
    CHECK(solver.getLpStats().nodes_dropped_no_verdict == 0);
    CHECK(solver.getLpStats().warm_starts > 8);

    const auto guided_stats = stats;
    solver.setTimeLimit(60);
    solver.setRestartOverheadAllowance(MipOverheadLimit{1, 0});
    const auto funded = solver.solve();
    CHECK(funded.status == guided.status);
    CHECK(funded.objective == guided.objective);
    CHECK(funded.best_bound == guided.best_bound);
    CHECK(funded.nodes == guided.nodes);
    CHECK(stats.restarts == guided_stats.restarts);
    CHECK(stats.incumbent_restart_promotions == guided_stats.incumbent_restart_promotions);
    CHECK(solver.getRestartOverheadStats().skipped_budget == 0);
    CHECK(solver.getRestartOverheadUsage().work > static_cast<std::uint64_t>(stats.restarts));
    solver.setRestartOverheadAllowance(std::nullopt);

    solver.setRestartsEnabled(false);
    const auto ordinary = solver.solve();
    REQUIRE(ordinary.status == Status::Optimal);
    REQUIRE(ordinary.objective == baseline.objective);
    solver.setRestartsEnabled(true);

    // One unit prepares the restart and one visits a queued node. The scan
    // cannot finish, so the next node is picked by the ordinary queue policy.
    solver.setTimeLimit(kInf);
    solver.setRestartOverheadAllowance(MipOverheadLimit{0.0, 2});
    const auto check_interrupted = [&] {
        const auto interrupted = solver.solve();
        REQUIRE(interrupted.status == ordinary.status);
        CHECK(interrupted.objective == ordinary.objective);
        CHECK(interrupted.best_bound == ordinary.best_bound);
        CHECK(interrupted.nodes == ordinary.nodes);
        CHECK(interrupted.lp_iterations == ordinary.lp_iterations);
        CHECK(stats.restarts == 0);
        CHECK(stats.incumbent_restart_selections == 0);
        CHECK(stats.incumbent_restart_no_match == 0);
        CHECK(stats.restart_nodes_dropped == 0);
        CHECK(solver.getLpStats().nodes_dropped_no_verdict == 0);
        CHECK(solver.getRestartOverheadUsage().work == 2);
        CHECK(solver.getRestartOverheadStats().skipped_budget > 0);
        CHECK(solver.getRestartOverheadStats().skipped_recent_progress > 0);
    };
    check_interrupted();
    const auto skipped = solver.getRestartOverheadStats();
    check_interrupted();
    CHECK(solver.getRestartOverheadStats().skipped_budget == skipped.skipped_budget);
    CHECK(solver.getRestartOverheadStats().skipped_recent_progress ==
          skipped.skipped_recent_progress);

    for (const double time_limit : {kInf, 60.0}) {
        CAPTURE(time_limit);
        solver.setTimeLimit(time_limit);
        solver.setRestartOverheadAllowance(MipOverheadLimit{0.0, time_limit == kInf ? 0u : 100u});
        const auto blocked = solver.solve();
        CHECK(blocked.status == ordinary.status);
        CHECK(blocked.objective == ordinary.objective);
        CHECK(blocked.best_bound == ordinary.best_bound);
        CHECK(blocked.nodes == ordinary.nodes);
        CHECK(stats.restarts == 0);
        CHECK(solver.getRestartOverheadUsage().work == 0);
        CHECK(solver.getRestartOverheadStats().skipped_budget > 0);
    }
    solver.setTimeLimit(kInf);
    solver.setRestartOverheadAllowance(std::nullopt);

    auto infeasible = buildSearchStagnationMip();
    std::vector<Triplet> with_clique;
    for (Index col = 0; col < infeasible.num_cols; ++col) {
        with_clique.push_back({0, col, 1.0});
    }
    with_clique.push_back({1, infeasible.num_cols, 1.0});
    with_clique.push_back({1, infeasible.num_cols + 1, 1.0});
    infeasible.num_cols += 2;
    ++infeasible.num_rows;
    infeasible.obj.resize(infeasible.num_cols, 0.0);
    infeasible.col_lower.resize(infeasible.num_cols, 0.0);
    infeasible.col_upper.resize(infeasible.num_cols, 1.0);
    infeasible.col_type.resize(infeasible.num_cols, VarType::Binary);
    infeasible.col_names.resize(infeasible.num_cols);
    infeasible.row_lower.push_back(-kInf);
    infeasible.row_upper.push_back(1.5);
    infeasible.row_names.emplace_back("packing");
    infeasible.matrix =
        SparseMatrix(infeasible.num_rows, infeasible.num_cols, std::move(with_clique));
    solver.setSystematicProbingEnabled(true);
    solver.setCliqueTableEnabled(true);
    solver.load(infeasible);
    const auto without_incumbent = solver.solve();
    REQUIRE(without_incumbent.status == Status::Infeasible);
    REQUIRE(stats.restarts > 0);
    CHECK(stats.incumbent_restart_no_incumbent == stats.restarts);
    CHECK(stats.incumbent_restart_selections == 0);
    CHECK(stats.first_incumbent_restart_promoted_id == -1);
    CHECK(stats.restart_nodes_dropped == 0);
    const Int implications = solver.getImplicationGraph().numImplications();
    const auto clique = solver.getCliqueStats();
    REQUIRE(implications > 0);
    REQUIRE(clique.num_cliques > 0);
    CHECK(clique.node_attachments > 0);

    solver.setIncumbentGuidedRestartsEnabled(false);
    const auto fallback = solver.solve();
    CHECK(fallback.status == without_incumbent.status);
    CHECK(fallback.nodes == without_incumbent.nodes);
    CHECK(fallback.lp_iterations == without_incumbent.lp_iterations);
    CHECK(solver.getImplicationGraph().numImplications() == implications);
    CHECK(solver.getCliqueStats().num_cliques == clique.num_cliques);
    CHECK(solver.getCliqueStats().node_attachments == clique.node_attachments);
}

TEST_CASE("MipSolver: serial node policy attributes work and resets on solve", "[mip][search]") {
    const auto policy =
        GENERATE(NodePolicy::BestFirst, NodePolicy::BestEstimate, NodePolicy::DepthBiased);
    MipSolver solver;
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setNumThreads(1);
    solver.setGapTolerance(0.0);
    solver.setSerialNodePolicyOverride(policy);
    solver.load(buildRootRoundingMip());

    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.objective == 0.0);
        CHECK(result.nodes == 3);
        const auto& stats = solver.getSerialNodePolicyStats();
        CHECK(stats.policy == policy);
        CHECK(stats.nodes_selected == 2);
        CHECK(stats.nodes_closed == 2);
        CHECK(stats.nodes_pruned_from_queue == 0);
        CHECK(stats.incumbents_accepted == 0);  // The incumbent was available at the root.
        CHECK(stats.restarts == 0);
        CHECK_THAT(stats.proof_bound_improvement, WithinAbs(0.49, 1e-9));
        CHECK(stats.proof_completed);
    }

    solver.setNodeLimit(1);
    const auto limited = solver.solve();
    REQUIRE(limited.status == Status::NodeLimit);
    const auto& limited_stats = solver.getSerialNodePolicyStats();
    CHECK_FALSE(limited_stats.policy.has_value());
    CHECK(limited_stats.nodes_selected == 0);
    CHECK(limited_stats.nodes_closed == 0);
    CHECK(limited_stats.proof_bound_improvement == 0.0);
    CHECK_FALSE(limited_stats.proof_completed);

    solver.setNodeLimit(300);
    solver.setObjectiveIntegralityEnabled(true);
    // The root's bound is within the objective's step of the incumbent, so the
    // solve ends there (#999) and no policy runs.
    const auto stopped = solver.solve();
    REQUIRE(stopped.status == Status::Optimal);
    CHECK(stopped.objective == 0.0);
    CHECK(stopped.nodes == 1);
    const auto& stopped_stats = solver.getSerialNodePolicyStats();
    CHECK_FALSE(stopped_stats.policy.has_value());
    CHECK(stopped_stats.nodes_selected == 0);
    CHECK(stopped_stats.nodes_closed == 0);
    CHECK(stopped_stats.nodes_pruned_from_queue == 0);
    CHECK_FALSE(stopped_stats.proof_completed);

    solver.setSerialNodePolicyOverride(std::nullopt);
    solver.setObjectiveIntegralityEnabled(false);
    REQUIRE(solver.solve().status == Status::Optimal);
    CHECK_FALSE(solver.getSerialNodePolicyStats().policy.has_value());
}

TEST_CASE("MipSolver: a tree incumbent prunes the queued nodes", "[mip][search]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setObjectivePropagationEnabled(false);
    solver.setGapTolerance(0.0);
    solver.setSerialNodePolicyOverride(NodePolicy::DepthBiased);
    // Improvements come in steps of 1, so the last incumbent closes the nodes
    // that could only match it.
    solver.setObjectiveIntegralityEnabled(true);
    solver.load(buildTreeIncumbentMip());
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == -72);
    const auto& stats = solver.getSerialNodePolicyStats();
    CHECK(stats.incumbents_accepted > 0);
    CHECK(stats.nodes_pruned_from_queue > 0);
    CHECK(stats.proof_completed);
}

namespace {

// Configure a solver the plunge tests share: no cuts, no presolve, so that the
// serial tree search is the only thing closing the gap.
void configurePlungeSolver(MipSolver& solver) {
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.setHeuristicMode(HeuristicRuntimeMode::Deterministic);
    solver.setHeuristicSeed(42);
    solver.setNodeLimit(300);
    solver.setIncumbentDive(0);
}

Int totalPlungeBacktracks(const MipSearchStats& stats) {
    return stats.plunge_backtracks_infeasible + stats.plunge_backtracks_depth +
           stats.plunge_backtracks_bound;
}

}  // namespace

TEST_CASE("MipSolver: plunging is disabled by default", "[mip][search]") {
    auto lp = buildSearchStagnationMip();

    MipSolver solver;
    configurePlungeSolver(solver);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::Infeasible || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
    const auto& stats = solver.getSearchStats();
    CHECK(stats.plunge_nodes == 0);
    CHECK(stats.plunge_backtracks_infeasible == 0);
    CHECK(stats.plunge_backtracks_depth == 0);
    CHECK(stats.plunge_backtracks_bound == 0);
    CHECK(stats.plunge_rounding_calls == 0);
    CHECK(stats.plunge_rounding_improvements == 0);
}

TEST_CASE("MipSolver: plunging dives, backtracks and stays deterministic", "[mip][search]") {
    auto lp = buildSearchStagnationMip();

    MipSolver baseline;
    configurePlungeSolver(baseline);
    baseline.load(lp);
    const auto baseline_result = baseline.solve();

    MipSolver plunged_a;
    configurePlungeSolver(plunged_a);
    plunged_a.setPlungeControls(4, 0.05);
    plunged_a.load(lp);
    const auto a = plunged_a.solve();

    MipSolver plunged_b;
    configurePlungeSolver(plunged_b);
    plunged_b.setPlungeControls(4, 0.05);
    plunged_b.load(lp);
    const auto b = plunged_b.solve();

    CHECK(a.status == baseline_result.status);
    REQUIRE(a.status == b.status);
    CHECK(a.nodes == b.nodes);

    const auto& stats = plunged_a.getSearchStats();
    CHECK(stats.plunge_nodes > 0);
    CHECK(totalPlungeBacktracks(stats) > 0);
    CHECK(stats.plunge_nodes <= a.nodes);
    // No node is lost to plunging: the restart path still drops nothing.
    CHECK(stats.restart_nodes_dropped == 0);
}

TEST_CASE("MipSolver: plunging preserves the optimal objective", "[mip][search]") {
    auto lp = buildRcFixingKnapsackMip();

    MipSolver baseline;
    configurePlungeSolver(baseline);
    baseline.load(lp);
    const auto baseline_result = baseline.solve();

    MipSolver plunged;
    configurePlungeSolver(plunged);
    plunged.setPlungeControls(6, 0.05);
    plunged.load(lp);
    const auto plunged_result = plunged.solve();

    MipSolver plunged_again;
    configurePlungeSolver(plunged_again);
    plunged_again.setPlungeControls(6, 0.05);
    plunged_again.load(lp);
    const auto repeat_result = plunged_again.solve();

    REQUIRE(baseline_result.status == Status::Optimal);
    REQUIRE(plunged_result.status == Status::Optimal);
    CHECK_THAT(plunged_result.objective, WithinAbs(baseline_result.objective, 1e-9));
    CHECK(plunged_result.nodes == repeat_result.nodes);

    const auto& stats = plunged.getSearchStats();
    CHECK(stats.plunge_nodes > 0);
    CHECK(totalPlungeBacktracks(stats) > 0);
    CHECK(baseline.getSearchStats().plunge_nodes == 0);
}

TEST_CASE("MipSolver: the incumbent dive is on by default", "[mip][search]") {
    CHECK(MipSolver{}.getIncumbentDive() == 100);
}

TEST_CASE("MipSolver: the incumbent dive backtracks and closes the whole tree", "[mip][search]") {
    // No integral point exists, so the search stays in the dive phase and has
    // to close every node to prove it.
    const auto lp = buildSearchStagnationMip();
    const auto solve = [&](Int dive_nodes) {
        MipSolver solver;
        configurePlungeSolver(solver);
        solver.setNodeLimit(20000);
        solver.setIncumbentDive(dive_nodes);
        Int branchings = 0;
        solver.setSerialBranchObserver([&](const SerialBranchEvent&) { ++branchings; }, 20000);
        solver.load(lp);
        const auto result = solver.solve();
        CHECK(result.status == Status::Infeasible);
        // The root and both children of every branching: no node is lost, none
        // is processed twice.
        CHECK(result.nodes == 1 + 2 * branchings);
        return std::pair{result.nodes, solver.getSearchStats()};
    };

    const auto off = solve(0).second;
    CHECK(off.incumbent_dives == 0);
    CHECK(off.incumbent_dive_nodes == 0);
    CHECK(off.incumbent_dive_backtracks == 0);

    // Without a node limit to speak of, one dive closes each child of the root.
    const auto [one_nodes, one] = solve(20000);
    CHECK(one.incumbent_dives == 2);
    CHECK(one.incumbent_dive_backtracks > 0);
    CHECK(one.incumbent_dive_nodes == one_nodes - 1);

    // A dive past its node limit stops at its next dead end, not before.
    const auto [limited_nodes, limited] = solve(1);
    CHECK(limited.incumbent_dives > 1);
    CHECK(limited.incumbent_dive_nodes > limited.incumbent_dives);
    CHECK(limited.incumbent_dive_backtracks == 0);
    CHECK(limited.incumbent_dive_nodes == limited_nodes - 1);

    const auto [repeat_nodes, repeat] = solve(1);
    CHECK(repeat_nodes == limited_nodes);
    CHECK(repeat.incumbent_dives == limited.incumbent_dives);
}

// An equality knapsack that no rounding of an LP point satisfies, so the first
// incumbent has to come from the tree. The optimum is from enumerating all
// 2^14 points.
static constexpr std::array<Real, 14> kEqualityKnapsackWeight = {
    1021, 1153, 1289, 1409, 1511, 1627, 1747, 1873, 1997, 2111, 2239, 2357, 2473, 2609};
static constexpr std::array<Real, 14> kEqualityKnapsackObj = {7, 3, 9, 4, 8, 2, 6,
                                                              5, 9, 3, 7, 4, 8, 6};
static constexpr int kEqualityKnapsackRhs = 1021 + 1409 + 1627 + 1997 + 2239 + 2609;

static LpProblem buildEqualityKnapsackMip() {
    constexpr auto n = static_cast<Index>(kEqualityKnapsackWeight.size());
    LpProblem lp;
    lp.name = "equality_knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(kEqualityKnapsackObj.begin(), kEqualityKnapsackObj.end());
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.num_rows = 1;
    lp.row_lower = {kEqualityKnapsackRhs};
    lp.row_upper = {kEqualityKnapsackRhs};
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, kEqualityKnapsackWeight[j]});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

static Real equalityKnapsackOptimum() {
    Real best = kInf;
    for (unsigned mask = 0; mask < (1U << kEqualityKnapsackWeight.size()); ++mask) {
        Real weight = 0.0;
        Real cost = 0.0;
        for (std::size_t j = 0; j < kEqualityKnapsackWeight.size(); ++j) {
            if ((mask >> j & 1U) != 0) {
                weight += kEqualityKnapsackWeight[j];
                cost += kEqualityKnapsackObj[j];
            }
        }
        if (weight == kEqualityKnapsackRhs) {
            best = std::min(best, cost);
        }
    }
    return best;
}

TEST_CASE("MipSolver: the incumbent dive stops at the first incumbent", "[mip][search]") {
    const auto lp = buildEqualityKnapsackMip();
    MipSolver solver;
    configurePlungeSolver(solver);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootSubMipsEnabled(false);
    solver.setNodeLimit(20000);
    solver.setIncumbentDive(100);
    const bool plunge = GENERATE(false, true);
    if (plunge) {
        solver.setPlungeControls(4, 1e9);
    }
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(equalityKnapsackOptimum(), 1e-9));
    // The opt-in plunge takes over once there is an incumbent.
    CHECK((solver.getSearchStats().plunge_nodes > 0) == plunge);
    const auto& stats = solver.getSearchStats();
    CHECK(stats.incumbent_dives > 0);
    CHECK(stats.incumbent_dive_nodes > 0);
    CHECK(stats.incumbent_dive_nodes < result.nodes - 1);
}

TEST_CASE("MipSolver: plunge depth limit ends the dive", "[mip][search]") {
    auto lp = buildCliquePropagationMip();

    MipSolver solver;
    configurePlungeSolver(solver);
    // A huge bound quotient disables the degradation trigger, so the depth
    // limit is the only thing that can end a dive that keeps branching.
    solver.setPlungeControls(2, 1e9);
    solver.load(lp);
    static_cast<void>(solver.solve());

    const auto& stats = solver.getSearchStats();
    CHECK(stats.plunge_nodes > 0);
    CHECK(stats.plunge_backtracks_depth > 0);
    CHECK(stats.plunge_backtracks_bound == 0);
}

TEST_CASE("MipSolver: plunge bound-degradation trigger is configurable", "[mip][search]") {
    auto lp = buildRcFixingKnapsackMip();

    MipSolver strict;
    configurePlungeSolver(strict);
    // Quotient 0 declines every dive whose child bound is worse than the best
    // bound left in the queue.
    strict.setPlungeControls(8, 0.0);
    strict.load(lp);
    const auto strict_result = strict.solve();

    MipSolver lenient;
    configurePlungeSolver(lenient);
    lenient.setPlungeControls(8, 1e9);
    lenient.load(lp);
    const auto lenient_result = lenient.solve();

    REQUIRE(strict_result.status == Status::Optimal);
    REQUIRE(lenient_result.status == Status::Optimal);
    CHECK_THAT(strict_result.objective, WithinAbs(lenient_result.objective, 1e-9));
    CHECK(strict.getSearchStats().plunge_backtracks_bound > 0);
    CHECK(lenient.getSearchStats().plunge_backtracks_bound == 0);
}

TEST_CASE(
    "MipSolver: the plunge gap quotient replaces the bound quotient once there is an incumbent",
    "[mip][search]") {
    auto lp = buildRcFixingKnapsackMip();
    const auto solve = [&](Real bound_quotient, std::optional<Real> gap_quotient) {
        MipSolver solver;
        configurePlungeSolver(solver);
        solver.setPlungeControls(8, bound_quotient);
        solver.setPlungeGapQuotient(gap_quotient);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return std::pair{result.objective, solver.getSearchStats().plunge_backtracks_bound};
    };
    const auto [objective, lenient] = solve(1e9, std::nullopt);
    const auto [strict_objective, strict] = solve(1e9, 0.0);
    const auto [whole_gap_objective, whole_gap] = solve(1e9, 1.0);

    CHECK(lenient == 0);
    CHECK(strict > 0);
    // A child past the whole gap is pruned, not declined.
    CHECK(whole_gap == 0);
    CHECK_THAT(strict_objective, WithinAbs(objective, 1e-9));
    CHECK_THAT(whole_gap_objective, WithinAbs(objective, 1e-9));
}

TEST_CASE("MipSolver: the best-bound interval takes best-bound nodes from the queue",
          "[mip][search]") {
    auto lp = buildRcFixingKnapsackMip();
    const auto solve = [&](Int interval, NodePolicy policy) {
        MipSolver solver;
        configurePlungeSolver(solver);
        solver.setPlungeControls(8, 1e9);
        solver.setSerialNodePolicyOverride(policy);
        solver.setBestBoundInterval(interval);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return std::pair{result.objective, solver.getSearchStats().best_bound_picks};
    };
    const auto [objective, off] = solve(0, NodePolicy::HybridEstimate);
    const auto [on_objective, on] = solve(1, NodePolicy::HybridEstimate);
    const auto [best_first_objective, best_first] = solve(2, NodePolicy::BestFirst);

    CHECK(off == 0);
    CHECK(on > 0);
    // Every best-first pick is one already.
    CHECK(best_first == 0);
    CHECK_THAT(on_objective, WithinAbs(objective, 1e-9));
    CHECK_THAT(best_first_objective, WithinAbs(objective, 1e-9));
}

TEST_CASE("MipSolver: plunge leaves run the rounding heuristic", "[mip][search]") {
    auto lp = buildRcFixingKnapsackMip();

    MipSolver solver;
    configurePlungeSolver(solver);
    solver.setPlungeControls(8, 0.0);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& stats = solver.getSearchStats();
    CHECK(stats.plunge_rounding_calls > 0);
    CHECK(stats.plunge_rounding_improvements <= stats.plunge_rounding_calls);
}

// A plunge leaf whose rounded LP solution is actually an improvement, so the
// incumbent-acceptance path (submit + prune + nodes_since_incumbent reset) is
// exercised rather than just the call counter. Found by randomized search:
// asserting only `plunge_rounding_calls > 0` leaves that path untested, and a
// mutation discarding the rounded solution passes the whole suite.
static LpProblem buildPlungeRoundingImprovementMip() {
    LpProblem lp;
    lp.name = "plunge_rounding_improvement";
    lp.sense = Sense::Minimize;
    lp.num_cols = 10;
    lp.obj = {5.0, -8.0, 5.0, 1.0, -7.0, 8.0, 8.0, -3.0, -8.0, 2.0};
    lp.col_lower.assign(10, 0.0);
    lp.col_upper = {3.0, 3.0, 1.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0};
    lp.col_type = {VarType::Integer, VarType::Integer, VarType::Binary,  VarType::Binary,
                   VarType::Integer, VarType::Binary,  VarType::Integer, VarType::Binary,
                   VarType::Integer, VarType::Binary};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {6.0, 18.4};
    std::vector<Triplet> trips = {
        {0, 0, 6.0},  {0, 1, -3.0}, {0, 5, -2.0}, {0, 6, -3.0}, {0, 9, 1.0},
        {1, 0, -8.0}, {1, 1, 9.0},  {1, 2, -1.0}, {1, 3, -8.0}, {1, 4, 1.0},
        {1, 7, 4.0},  {1, 8, 8.0},  {1, 9, 7.0},
    };
    lp.matrix = SparseMatrix(2, 10, std::move(trips));
    return lp;
}

TEST_CASE("MipSolver: plunge rounding accepts an improving incumbent", "[mip][search]") {
    const auto lp = buildPlungeRoundingImprovementMip();

    MipSolver solver;
    solver.setRootSubMipsEnabled(false);
    configurePlungeSolver(solver);
    solver.setPlungeControls(8, 0.0);
    const bool measure_policy = GENERATE(false, true);
    if (measure_policy) {
        solver.setSerialNodePolicyOverride(NodePolicy::BestFirst);
    }
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    const auto& stats = solver.getSearchStats();
    CHECK(stats.plunge_rounding_calls > 0);
    CHECK(stats.plunge_rounding_improvements > 0);
    if (measure_policy) {
        const auto& policy = solver.getSerialNodePolicyStats();
        CHECK(policy.nodes_selected == result.nodes - 1);
        CHECK(policy.incumbents_accepted >= stats.plunge_rounding_improvements);
    }

    // The accepted incumbent must not corrupt the answer.
    MipSolver baseline;
    baseline.setVerbose(false);
    baseline.setCutsEnabled(false);
    baseline.setPresolve(false);
    baseline.load(lp);
    const auto base_result = baseline.solve();
    REQUIRE(base_result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(base_result.objective, 1e-9));
}

TEST_CASE("MipSolver: in-tree presolve telemetry is populated", "[mip][presolve][tree]") {
    auto lp = buildSearchStagnationMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(true);
    solver.setNodeLimit(300);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::Infeasible || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
    const auto& stats = solver.getTreePresolveStats();
    CHECK(stats.attempts >= 1);
    CHECK((stats.runs >= 1 || stats.infeasible >= 1));
    CHECK(stats.activity_tightenings >= 0);
    CHECK(stats.reduced_cost_tightenings >= 0);
}

TEST_CASE("MipSolver: tree presolve auto tuning classifies small pure-binary models",
          "[mip][presolve][tree]") {
    MipSolver pure_binary;
    pure_binary.setVerbose(false);
    pure_binary.load(buildKnapsackMip());
    CHECK(pure_binary.isTreePresolveAutoTuningEnabled());
    CHECK(pure_binary.isTreePresolveBinaryLiteProfileActive());

    pure_binary.setTreePresolveAutoTuning(false);
    CHECK_FALSE(pure_binary.isTreePresolveBinaryLiteProfileActive());

    MipSolver general_integer;
    general_integer.setVerbose(false);
    general_integer.load(buildBranchingMip());
    CHECK_FALSE(general_integer.isTreePresolveBinaryLiteProfileActive());
}

TEST_CASE("MipSolver: in-tree presolve preserves feasible optimum", "[mip][presolve][tree]") {
    auto lp = buildBranchingMip();

    MipSolver with_tree_presolve;
    with_tree_presolve.setVerbose(false);
    with_tree_presolve.setCutsEnabled(false);
    with_tree_presolve.setPresolve(false);
    with_tree_presolve.setTreePresolveEnabled(true);
    with_tree_presolve.setSearchProfile(SearchProfile::Stable);
    with_tree_presolve.load(lp);
    const auto a = with_tree_presolve.solve();

    MipSolver without_tree_presolve;
    without_tree_presolve.setVerbose(false);
    without_tree_presolve.setCutsEnabled(false);
    without_tree_presolve.setPresolve(false);
    without_tree_presolve.setTreePresolveEnabled(false);
    without_tree_presolve.setSearchProfile(SearchProfile::Stable);
    without_tree_presolve.load(lp);
    const auto b = without_tree_presolve.solve();

    REQUIRE(a.status == Status::Optimal);
    REQUIRE(b.status == Status::Optimal);
    CHECK_THAT(a.objective, WithinAbs(b.objective, 1e-9));
}

TEST_CASE("MipSolver: presolve does not double-count objective offset",
          "[mip][presolve][objective]") {
    const auto lp = buildPresolveOffsetRegressionMip();

    auto solve_with = [&](bool presolve) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setCutsEnabled(false);
        solver.setTreePresolveEnabled(false);
        solver.setSearchProfile(SearchProfile::Stable);
        solver.setNumThreads(1);
        solver.setPresolve(presolve);
        solver.load(lp);
        return solver.solve();
    };

    const auto on = solve_with(true);
    const auto off = solve_with(false);

    REQUIRE(on.status == Status::Optimal);
    REQUIRE(off.status == Status::Optimal);
    REQUIRE(on.solution.size() == 3);
    REQUIRE(off.solution.size() == 3);

    CHECK_THAT(on.objective, WithinAbs(100.0, 1e-6));
    CHECK_THAT(off.objective, WithinAbs(100.0, 1e-6));
    CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-9));
    CHECK_THAT(on.solution[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(off.solution[0], WithinAbs(1.0, 1e-9));
}

// ---------------------------------------------------------------------------
// Reduced-cost fixing as a tree tool (#124).
// ---------------------------------------------------------------------------

static MipResult solveRcFixing(const LpProblem& lp, bool tree_presolve, Int threads,
                               RcFixingStats& stats_out, MipTreePresolveStats& tp_stats_out) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(tree_presolve);
    solver.setNumThreads(threads);
    solver.setSearchProfile(SearchProfile::Stable);
    // It takes the tightenings reduced-cost fixing would count (#233).
    solver.setObjectivePropagationEnabled(false);
    solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
    solver.load(lp);
    const auto result = solver.solve();
    stats_out = solver.getRcFixingStats();
    tp_stats_out = solver.getTreePresolveStats();
    return result;
}

TEST_CASE("MipSolver: reduced-cost fixing reports root and tree phases separately",
          "[mip][rcfixer]") {
    const auto lp = buildRcFixingKnapsackMip();

    RcFixingStats stats{};
    MipTreePresolveStats tp_stats{};
    const auto result = solveRcFixing(lp, /*tree_presolve=*/false, /*threads=*/1, stats, tp_stats);

    REQUIRE(result.status == Status::Optimal);
    // Independent ground truth from the bounded-knapsack DP.
    CHECK_THAT(result.objective, WithinAbs(rcKnapsackOptimum(), 1e-9));

    // Statistics reach the getter without verbose logging enabled, split by
    // phase: root/global and tree/local.
    CHECK((stats.root_global_fixings + stats.root_global_tightenings) > 0);
    CHECK((stats.tree_local_fixings + stats.tree_local_tightenings) > 0);
}

TEST_CASE("MipSolver: node reduced-cost fixing re-triggers domain propagation", "[mip][rcfixer]") {
    const auto lp = buildRcFixingKnapsackMip();

    RcFixingStats stats{};
    MipTreePresolveStats tp_stats{};
    const auto result = solveRcFixing(lp, /*tree_presolve=*/false, /*threads=*/1, stats, tp_stats);

    REQUIRE(result.status == Status::Optimal);
    const Int tree_changes = stats.tree_local_fixings + stats.tree_local_tightenings;
    REQUIRE(tree_changes > 0);
    // One re-propagation per node whose bounds were tightened, and a node can
    // only trigger it after at least one tightening.
    CHECK(stats.propagation_triggers > 0);
    CHECK(stats.propagation_triggers <= tree_changes);
}

TEST_CASE("MipSolver: node reduced-cost fixing runs with in-tree presolve enabled",
          "[mip][rcfixer][tree]") {
    const auto lp = buildRcFixingTreePresolveMip();

    RcFixingStats off_stats{};
    MipTreePresolveStats off_tp{};
    const auto off = solveRcFixing(lp, /*tree_presolve=*/false, /*threads=*/1, off_stats, off_tp);

    RcFixingStats on_stats{};
    MipTreePresolveStats on_tp{};
    const auto on = solveRcFixing(lp, /*tree_presolve=*/true, /*threads=*/1, on_stats, on_tp);

    REQUIRE(off.status == Status::Optimal);
    REQUIRE(on.status == Status::Optimal);
    CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-9));

    // The node-level pass no longer requires tree presolve to have been skipped.
    CHECK((on_stats.tree_local_fixings + on_stats.tree_local_tightenings) > 0);
    CHECK(on_stats.propagation_triggers > 0);
    // The reduced-cost pass inside the tree-presolve block is the same engine,
    // so its counter moves together with the tree-local counters.
    CHECK(on_tp.reduced_cost_tightenings > 0);
}

TEST_CASE("MipSolver: node reduced-cost fixing runs with more than one thread",
          "[mip][rcfixer][parallel]") {
    const auto lp = buildRcFixingKnapsackMip();

    RcFixingStats serial_stats{};
    MipTreePresolveStats serial_tp{};
    const auto serial =
        solveRcFixing(lp, /*tree_presolve=*/true, /*threads=*/1, serial_stats, serial_tp);

    RcFixingStats parallel_stats{};
    MipTreePresolveStats parallel_tp{};
    const auto parallel =
        solveRcFixing(lp, /*tree_presolve=*/true, /*threads=*/4, parallel_stats, parallel_tp);

    REQUIRE(serial.status == Status::Optimal);
    REQUIRE(parallel.status == Status::Optimal);
    CHECK_THAT(parallel.objective, WithinAbs(serial.objective, 1e-9));
    CHECK_THAT(parallel.objective, WithinAbs(rcKnapsackOptimum(), 1e-9));

    CHECK((parallel_stats.tree_local_fixings + parallel_stats.tree_local_tightenings) > 0);
    CHECK(parallel_stats.propagation_triggers > 0);

    // Node-local fixings never feed the global counters, however many threads
    // produced them.
    CHECK(parallel_stats.root_global_fixings == serial_stats.root_global_fixings);
    CHECK(parallel_stats.root_global_tightenings == serial_stats.root_global_tightenings);
}

// Root reduced-cost fixing tightens the loaded problem in place, using bounds
// derived from the incumbent of the solve that is running. Those bounds must
// not survive the call: a second solve on the same object would otherwise
// start inside the first solve's optimality box and can report a worse
// objective as optimal.
TEST_CASE("MipSolver: a second solve is not narrowed by the first solve's RC fixing",
          "[mip][rcfixer]") {
    LpProblem lp;
    lp.name = "rc_fixing_repeated_solve";
    lp.sense = Sense::Minimize;
    lp.num_cols = 5;
    lp.num_rows = 2;
    lp.obj = {-2.0, -4.0, 1.0, 2.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {2.0, 1.0, 4.0, 1.0, 2.0};
    lp.col_type.assign(5, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2", "x3", "x4"};
    lp.row_lower = {-2.0, -kInf};
    lp.row_upper = {1.0, 9.0};
    lp.row_names = {"R0", "R1"};
    std::vector<Triplet> trips = {
        {0, 0, -5.0}, {0, 1, 1.0},  {0, 2, -5.0}, {0, 4, -3.0},
        {1, 0, 4.0},  {1, 1, -3.0}, {1, 4, 5.0},
    };
    lp.matrix = SparseMatrix(2, 5, std::move(trips));

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.load(lp);

    auto first = solver.solve();
    REQUIRE(first.status == Status::Optimal);
    CHECK_THAT(first.objective, WithinAbs(-5.0, 1e-9));

    auto second = solver.solve();
    REQUIRE(second.status == first.status);
    CHECK_THAT(second.objective, WithinAbs(first.objective, 1e-9));

    // Re-loading the same model is the other way a caller expects the original
    // bounds back.
    solver.load(lp);
    auto third = solver.solve();
    REQUIRE(third.status == first.status);
    CHECK_THAT(third.objective, WithinAbs(first.objective, 1e-9));
}

// ---------------------------------------------------------------------------
// Issue #186: branch-and-bound reported Status::Optimal with a suboptimal
// objective on small all-integer models.
//
// The cause was root reduced-cost fixing being handed reduced costs that no
// longer belonged to the root LP solution they were priced against: the root
// heuristics run on the same LP object and leave their own dual state behind,
// and restoring the saved basis afterwards does not recompute reduced costs.
// Fixing against stale duals removes bound values that hold the true optimum,
// and the search then proves optimality of a worse point.
//
// Only the second model below exercises that path: the ranged-row model the
// issue reports had already stopped reproducing by the time the cause was
// found, so it stands here as end-to-end coverage of the reported case rather
// than as the guard on root reduced-cost fixing. The second model, from the
// same randomized differential sweep, is the one that regresses to -22 the
// moment the reduced-cost snapshot is removed.
//
// Both models are all-integer, so every acceptance check can be made exactly:
// rows, bounds, integrality and objective.
// ---------------------------------------------------------------------------

namespace {

/// Assert that `solution` is integral, inside the column bounds, satisfies
/// every row of `lp`, and evaluates to `expected_obj`.
void checkIntegerSolution(const LpProblem& lp, const std::vector<Real>& solution,
                          Real expected_obj) {
    REQUIRE(static_cast<Index>(solution.size()) == lp.num_cols);

    Real obj = 0.0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        const Real x = solution[j];
        CHECK_THAT(x, WithinAbs(std::round(x), 1e-6));
        CHECK(x >= lp.col_lower[j] - 1e-6);
        CHECK(x <= lp.col_upper[j] + 1e-6);
        obj += lp.obj[j] * std::round(x);
    }
    CHECK_THAT(obj, WithinAbs(expected_obj, 1e-6));

    for (Index i = 0; i < lp.num_rows; ++i) {
        Real activity = 0.0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            activity += lp.matrix.coeff(i, j) * std::round(solution[j]);
        }
        CHECK(activity >= lp.row_lower[i] - 1e-6);
        CHECK(activity <= lp.row_upper[i] + 1e-6);
    }
}

/// The exact model from issue #186. Optimum is -10 at x = (1, 3, 2, 0).
LpProblem buildIssue186RangedRowMip() {
    LpProblem lp;
    lp.name = "issue186_ranged_rows";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.num_rows = 4;
    lp.obj = {-3.0, -3.0, 1.0, 2.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 4.0, 4.0, 1.0};
    lp.col_type.assign(4, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2", "x3"};
    lp.row_lower = {-4.0, -7.0, -5.0, -kInf};
    lp.row_upper = {kInf, 11.0, kInf, 6.0};
    lp.row_names = {"R0", "R1", "R2", "R3"};
    std::vector<Triplet> trips = {
        {0, 0, 5.0}, {1, 1, -5.0}, {1, 2, 5.0},  {1, 3, -5.0}, {2, 0, -5.0},
        {2, 2, 2.0}, {2, 3, -1.0}, {3, 0, -3.0}, {3, 1, 3.0},  {3, 3, -5.0},
    };
    lp.matrix = SparseMatrix(4, 4, std::move(trips));
    return lp;
}

/// A second model from the same randomized differential sweep as issue #186.
/// The optimum is -23 at x = (2, 3, 0, 2, 1, 0, 1, 3); the root LP relaxation
/// already attains -23, so the whole answer hangs on the root fixings being
/// derived from that LP's own reduced costs. Against stale duals the solver
/// used to fix x3 to at most 1 and then proved -22 optimal.
LpProblem buildIssue186RootFixingMip() {
    LpProblem lp;
    lp.name = "issue186_root_rc_fixing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 8;
    lp.num_rows = 1;
    lp.obj = {-3.0, -3.0, 2.0, 1.0, 2.0, -3.0, -3.0, -3.0};
    lp.col_lower.assign(8, 0.0);
    lp.col_upper = {2.0, 4.0, 1.0, 2.0, 1.0, 4.0, 1.0, 3.0};
    lp.col_type.assign(8, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"};
    lp.row_lower = {-kInf};
    lp.row_upper = {-7.0};
    lp.row_names = {"R0"};
    std::vector<Triplet> trips = {
        {0, 0, -3.0}, {0, 1, 3.0}, {0, 2, -1.0}, {0, 3, -1.0},
        {0, 4, -5.0}, {0, 5, 4.0}, {0, 7, -1.0},
    };
    lp.matrix = SparseMatrix(1, 8, std::move(trips));
    return lp;
}

/// Turn off every optional component the issue's isolation table covers, so a
/// failure can only be in the core branch-and-bound / node-LP path.
void disableOptionalComponents(MipSolver& solver) {
    solver.setSymmetryEnabled(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setTreeCutsEnabled(false);
    solver.setConflictsEnabled(false);
    solver.setRestartsEnabled(false);
}

/// The exact model from issue #194. R0 forces x2 = 0 while R3 forces x2 = 1,
/// so the model is infeasible; presolve used to tighten both singleton rows
/// into the same column without noticing the crossed bounds, drop them, and
/// report a bogus optimum at x = (1, 4, 0).
LpProblem buildIssue194ConflictingSingletonsMip() {
    LpProblem lp;
    lp.name = "issue194_conflicting_singletons";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.num_rows = 4;
    lp.obj = {5.0, -15.0, -18.0};
    lp.obj_offset = 3.0;
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 4.0, 1.0};
    lp.col_type.assign(3, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2"};
    lp.row_lower = {-kInf, -kInf, -kInf, 2.0};
    lp.row_upper = {0.0, -2.0, -1.0, 2.0};
    lp.row_names = {"R0", "R1", "R2", "R3"};
    std::vector<Triplet> trips = {
        {0, 2, 4.0}, {1, 0, -4.0}, {2, 0, -3.0}, {2, 2, -3.0}, {3, 2, 2.0},
    };
    lp.matrix = SparseMatrix(4, 3, std::move(trips));
    return lp;
}

/// Check a reported point against every row bound and against the integrality
/// of every integer column, without pinning an objective value. Unlike
/// checkIntegerSolution, usable where the optimum is not known up front.
void checkPointFeasible(const LpProblem& lp, const std::vector<Real>& solution) {
    REQUIRE(static_cast<Index>(solution.size()) == lp.num_cols);

    for (Index j = 0; j < lp.num_cols; ++j) {
        const Real x = solution[j];
        if (lp.col_type[j] != VarType::Continuous) {
            CHECK_THAT(x, WithinAbs(std::round(x), 1e-6));
        }
        CHECK(x >= lp.col_lower[j] - 1e-6);
        CHECK(x <= lp.col_upper[j] + 1e-6);
    }

    for (Index i = 0; i < lp.num_rows; ++i) {
        Real activity = 0.0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            activity += lp.matrix.coeff(i, j) * solution[j];
        }
        CHECK(activity >= lp.row_lower[i] - 1e-6);
        CHECK(activity <= lp.row_upper[i] + 1e-6);
    }
}
}  // namespace

TEST_CASE("MipSolver: issue 186 ranged-row model is solved to its true optimum",
          "[mip][issue186]") {
    const auto lp = buildIssue186RangedRowMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-10.0, 1e-6));
    checkIntegerSolution(lp, result.solution, -10.0);
}

TEST_CASE("MipSolver: issue 186 ranged-row model needs no optional component", "[mip][issue186]") {
    const auto lp = buildIssue186RangedRowMip();

    MipSolver solver;
    solver.setVerbose(false);
    disableOptionalComponents(solver);
    solver.load(lp);
    const auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-10.0, 1e-6));
    checkIntegerSolution(lp, result.solution, -10.0);
}

TEST_CASE("MipSolver: issue 186 root RC fixing keeps the optimum reachable", "[mip][issue186]") {
    const auto lp = buildIssue186RootFixingMip();

    SECTION("default settings") {
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(lp);
        const auto result = solver.solve();

        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-23.0, 1e-6));
        checkIntegerSolution(lp, result.solution, -23.0);
    }

    SECTION("optional components disabled") {
        MipSolver solver;
        solver.setVerbose(false);
        disableOptionalComponents(solver);
        solver.load(lp);
        const auto result = solver.solve();

        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-23.0, 1e-6));
        checkIntegerSolution(lp, result.solution, -23.0);
    }
}

TEST_CASE("MipSolver: issue 194 conflicting singleton rows stay infeasible",
          "[mip][presolve][issue194]") {
    const auto lp = buildIssue194ConflictingSingletonsMip();

    const auto solveWith = [&](bool presolve) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(presolve);
        solver.load(lp);
        const auto result = solver.solve();
        // A reported optimum has to be a genuine point of the model.
        if (result.status == Status::Optimal) {
            checkPointFeasible(lp, result.solution);
        }
        return result.status;
    };

    const Status with_presolve = solveWith(true);
    const Status without_presolve = solveWith(false);

    CHECK(with_presolve == Status::Infeasible);
    CHECK(without_presolve == Status::Infeasible);
    CHECK(with_presolve == without_presolve);
}

// Six copies of 6x + 10y + 15z = 31, integer in [0, 10], min x + y + z. The
// only point is x = y = z = 1 (z odd, then 6x + 10y = 16). The root LP sets
// z = 31/15, which no rounding repairs, and bound propagation fixes nothing.
static LpProblem buildRensEqualityTriplesMip() {
    constexpr Index kRows = 6;
    LpProblem lp;
    lp.name = "rens_equality_triples";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3 * kRows;
    lp.obj.assign(lp.num_cols, 1.0);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 10.0);
    lp.col_type.assign(lp.num_cols, VarType::Integer);
    lp.num_rows = kRows;
    lp.row_lower.assign(kRows, 31.0);
    lp.row_upper.assign(kRows, 31.0);
    std::vector<Triplet> trips;
    for (Index i = 0; i < kRows; ++i) {
        trips.push_back({i, 3 * i, 6.0});
        trips.push_back({i, 3 * i + 1, 10.0});
        trips.push_back({i, 3 * i + 2, 15.0});
    }
    lp.matrix = SparseMatrix(kRows, lp.num_cols, std::move(trips));
    return lp;
}

static MipResult solveRensEqualityTriples(MipSolver& solver, bool rens) {
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setNumThreads(1);
    solver.setNodeLimit(1);
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootHeuristicThresholds(1, 1);
    solver.setRootSubMipsEnabled(false);
    solver.setSubMipRensEnabled(rens);
    solver.load(buildRensEqualityTriplesMip());
    return solver.solve();
}

TEST_CASE("MipSolver: root sub-MIP RENS finds an incumbent rounding misses", "[mip][rens]") {
    MipSolver solver;
    const auto result = solveRensEqualityTriples(solver, true);
    const auto& stats = solver.getSubMipRensStats();
    CHECK(stats.ran);
    CHECK(stats.dive_nodes > 0);
    CHECK(stats.incumbents > 0);
    CHECK(stats.lp_iterations > 0);
    REQUIRE_FALSE(result.solution.empty());
    CHECK_THAT(result.objective, WithinAbs(18.0, 1e-7));
}

// #1095: with every dive LP solved again, the dive still gets to the only point.
TEST_CASE("MipSolver: root sub-MIP RENS goes on from a dive LP solved again", "[mip][rens]") {
    MipSolver solver;
    solver.setRootLpWorkCap(1);
    const auto result = solveRensEqualityTriples(solver, true);
    const auto& stats = solver.getSubMipRensStats();
    CHECK(stats.dive_lps_resolved > 0);
    CHECK(stats.incumbents > 0);
    REQUIRE_FALSE(result.solution.empty());
    CHECK_THAT(result.objective, WithinAbs(18.0, 1e-7));
}

TEST_CASE("MipSolver: root sub-MIP RENS alone is off by default", "[mip][rens]") {
    MipSolver plain;
    plain.setVerbose(false);
    plain.setRootSubMipsEnabled(false);
    plain.load(buildRensEqualityTriplesMip());
    (void)plain.solve();
    CHECK_FALSE(plain.getSubMipRensStats().ran);

    MipSolver solver;
    const auto result = solveRensEqualityTriples(solver, false);
    CHECK_FALSE(solver.getSubMipRensStats().ran);
    CHECK(result.solution.empty());
}
