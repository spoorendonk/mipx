#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "test_paths.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <filesystem>
#include <thread>

using namespace mipx;
using Catch::Matchers::WithinAbs;

// ---------------------------------------------------------------------------
// Helper: build a MIP that needs branching
// min -x - 2y  s.t. x + y <= 4.5, x,y >= 0, x,y integer
// MIP optimal: x=0, y=4, obj=-8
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

#ifndef MIPX_HAS_TBB
TEST_CASE("Parallel: without oneTBB four threads search as one", "[parallel]") {
    CHECK(MipSolver::searchThreads(1) == 1);
    CHECK(MipSolver::searchThreads(4) == 1);

    const auto lp = readLp(mipx::test::testDataDir() + "/branching_mip.lp");
    const auto solve = [&](MipSolver& solver, Int threads) {
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(threads);
        solver.load(lp);
        return solver.solve();
    };
    MipSolver serial;
    MipSolver four;
    const auto expected = solve(serial, 1);
    const auto result = solve(four, 4);
    REQUIRE(expected.status == Status::Optimal);
    CHECK(result.status == expected.status);
    CHECK(result.objective == expected.objective);
    CHECK(result.nodes == expected.nodes);
    CHECK(result.lp_iterations == expected.lp_iterations);
    CHECK(serial.getConflictStats().learned > 0);
    CHECK(four.getConflictStats().learned == serial.getConflictStats().learned);
}
#endif

#ifdef MIPX_HAS_TBB
static LpProblem buildSymmetryBranchingMip() {
    LpProblem lp;
    lp.name = "symmetry_branching_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x0", "x1"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.5};
    lp.row_names = {"sum"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

static LpProblem buildLpLightProbeMip() {
    constexpr Index n = 12;
    LpProblem lp;
    lp.name = "parallel_lplight_probe_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj = {-12.0, -11.0, -10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0};
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.col_names = {"x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {5.5};
    lp.row_names = {"cap"};

    std::vector<Triplet> trips;
    trips.reserve(n);
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, 1.0});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

static LpProblem buildSearchStagnationMip(Index n = 10) {
    LpProblem lp;
    lp.name = "parallel_search_stagnation_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, 0.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);

    lp.num_rows = 1;
    lp.row_lower = {static_cast<Real>((n - 1) / 2) + 0.5};
    lp.row_upper = lp.row_lower;
    lp.row_names = {"eq"};

    std::vector<Triplet> trips;
    trips.reserve(n);
    for (Index j = 0; j < n; ++j) {
        lp.col_names.push_back("x" + std::to_string(j + 1));
        trips.push_back({0, j, 1.0});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: Knapsack MIP
// max 6x1 + 5x2 + 4x3 s.t. 3x1 + 2x2 + 2x3 <= 5, x binary
// Optimal: x1=1, x2=1, x3=0, obj=-11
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
#endif

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST_CASE("Parallel: single thread matches serial", "[parallel]") {
    auto lp = buildBranchingMip();

    // Serial solve.
    MipSolver serial;
    serial.setVerbose(false);
    serial.setNumThreads(1);
    serial.load(lp);
    auto serial_result = serial.solve();

    // "Parallel" with 1 thread (should behave identically).
    MipSolver par1;
    par1.setVerbose(false);
    par1.setNumThreads(1);
    par1.load(lp);
    auto par1_result = par1.solve();

    REQUIRE(serial_result.status == Status::Optimal);
    REQUIRE(par1_result.status == Status::Optimal);
    CHECK_THAT(serial_result.objective, WithinAbs(par1_result.objective, 1e-6));
}

#ifdef MIPX_HAS_TBB
TEST_CASE("Parallel: pre-LP propagation counts work from both search modes", "[parallel][tbb]") {
    const auto lp = buildBranchingMip();
    for (const auto mode : {ParallelMode::Deterministic, ParallelMode::Opportunistic}) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(2);
        solver.setParallelMode(mode);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setStrongBranchingEnabled(false);
        solver.setPreLpPropagationEnabled(true);
        solver.setObjectivePropagationEnabled(false);  // It prunes those nodes first (#770).
        solver.load(lp);

        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-8.0, 1e-8));
        CHECK(solver.getLpStats().pre_lp_propagation_calls > 0);
        CHECK(solver.getLpStats().pre_lp_propagation_pruned > 0);
    }
}

TEST_CASE("Parallel: multi-thread finds optimal", "[parallel][tbb]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(4);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-8.0, 1e-6));
    REQUIRE(result.solution.size() == 2);
}

TEST_CASE("Parallel: knapsack multi-thread", "[parallel][tbb]") {
    auto lp = buildKnapsackMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(4);
    solver.setNodeLimit(1000);
    solver.load(lp);
    auto result = solver.solve();

    REQUIRE((result.status == Status::Optimal || result.status == Status::NodeLimit));
    if (result.status == Status::Optimal) {
        CHECK_THAT(result.objective, WithinAbs(-11.0, 1e-6));
    }
}

TEST_CASE("Parallel: node limit respected", "[parallel][tbb]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(4);
    solver.setNodeLimit(2);
    solver.load(lp);
    auto result = solver.solve();

    // With node limit 2, we should stop early.
    // The parallel solver may overshoot slightly due to concurrent processing.
    CHECK(result.nodes <= 10);  // Allow some overshoot.
    CHECK((result.status == Status::NodeLimit || result.status == Status::Optimal));
}

TEST_CASE("Parallel: matches serial on knapsack", "[parallel][tbb]") {
    auto lp = buildKnapsackMip();

    MipSolver serial;
    serial.setVerbose(false);
    serial.setNumThreads(1);
    serial.setNodeLimit(1000);
    serial.load(lp);
    auto serial_result = serial.solve();

    MipSolver par;
    par.setVerbose(false);
    par.setNumThreads(4);
    par.setNodeLimit(1000);
    par.load(lp);
    auto par_result = par.solve();

    // Both should find the same optimal.
    if (serial_result.status == Status::Optimal && par_result.status == Status::Optimal) {
        CHECK_THAT(serial_result.objective, WithinAbs(par_result.objective, 1e-6));
    }
}

TEST_CASE("Parallel: deterministic heuristic mode is reproducible", "[parallel][tbb][heuristics]") {
    auto lp = buildBranchingMip();

    MipSolver solver_a;
    solver_a.setVerbose(false);
    solver_a.setNumThreads(4);
    solver_a.setCutsEnabled(false);
    solver_a.setParallelMode(ParallelMode::Deterministic);
    solver_a.setHeuristicSeed(77);
    solver_a.setSearchProfile(SearchProfile::Stable);
    solver_a.load(lp);
    const auto a = solver_a.solve();

    MipSolver solver_b;
    solver_b.setVerbose(false);
    solver_b.setNumThreads(4);
    solver_b.setCutsEnabled(false);
    solver_b.setParallelMode(ParallelMode::Deterministic);
    solver_b.setHeuristicSeed(77);
    solver_b.setSearchProfile(SearchProfile::Stable);
    solver_b.load(lp);
    const auto b = solver_b.solve();

    REQUIRE(a.status == Status::Optimal);
    REQUIRE(b.status == Status::Optimal);
    CHECK(a.nodes == b.nodes);
    CHECK(a.lp_iterations == b.lp_iterations);
    CHECK_THAT(a.objective, WithinAbs(b.objective, 1e-9));
    CHECK_THAT(a.work_units, WithinAbs(b.work_units, 1e-9));
    REQUIRE(a.solution.size() == b.solution.size());
    for (std::size_t i = 0; i < a.solution.size(); ++i) {
        CHECK_THAT(a.solution[i], WithinAbs(b.solution[i], 1e-9));
    }
}

TEST_CASE("Parallel: concurrent root heuristics keep the optimum", "[parallel][heuristics]") {
    // #793: the root heuristics side by side at 4 threads, opt-in, solve to
    // the same optimum as without them, in both modes.
    CHECK_FALSE(MipSolver{}.concurrentRootHeuristics());
    auto lp = buildKnapsackMip();
    for (const auto mode : {ParallelMode::Deterministic, ParallelMode::Opportunistic}) {
        auto solve = [&](bool concurrent) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(4);
            solver.setParallelMode(mode);
            solver.setConcurrentRootHeuristics(concurrent);
            solver.load(lp);
            return solver.solve();
        };
        const auto off = solve(false);
        const auto on = solve(true);
        REQUIRE(off.status == Status::Optimal);
        REQUIRE(on.status == Status::Optimal);
        CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-6));
    }
}

TEST_CASE("Parallel: deterministic heuristic mode preserves objective across thread counts",
          "[parallel][tbb][heuristics]") {
    auto lp = buildBranchingMip();

    MipSolver single_thread;
    single_thread.setVerbose(false);
    single_thread.setNumThreads(1);
    single_thread.setCutsEnabled(false);
    single_thread.setParallelMode(ParallelMode::Deterministic);
    single_thread.setHeuristicSeed(77);
    single_thread.setSearchProfile(SearchProfile::Stable);
    single_thread.load(lp);
    const auto one = single_thread.solve();

    MipSolver four_threads;
    four_threads.setVerbose(false);
    four_threads.setNumThreads(4);
    four_threads.setCutsEnabled(false);
    four_threads.setParallelMode(ParallelMode::Deterministic);
    four_threads.setHeuristicSeed(77);
    four_threads.setSearchProfile(SearchProfile::Stable);
    four_threads.load(lp);
    const auto four = four_threads.solve();

    REQUIRE(one.status == Status::Optimal);
    REQUIRE(four.status == Status::Optimal);
    CHECK_THAT(one.objective, WithinAbs(four.objective, 1e-9));
    REQUIRE(one.solution.size() == four.solution.size());
    for (std::size_t i = 0; i < one.solution.size(); ++i) {
        CHECK_THAT(one.solution[i], WithinAbs(four.solution[i], 1e-9));
    }
}

TEST_CASE("Parallel: deterministic mode with symmetry is reproducible",
          "[parallel][tbb][heuristics][symmetry]") {
    auto lp = buildSymmetryBranchingMip();

    MipSolver solver_a;
    solver_a.setVerbose(false);
    solver_a.setNumThreads(4);
    solver_a.setCutsEnabled(false);
    solver_a.setPresolve(false);
    solver_a.setSymmetryEnabled(true);
    solver_a.setParallelMode(ParallelMode::Deterministic);
    solver_a.setHeuristicSeed(101);
    solver_a.setSearchProfile(SearchProfile::Stable);
    solver_a.load(lp);
    const auto a = solver_a.solve();

    MipSolver solver_b;
    solver_b.setVerbose(false);
    solver_b.setNumThreads(4);
    solver_b.setCutsEnabled(false);
    solver_b.setPresolve(false);
    solver_b.setSymmetryEnabled(true);
    solver_b.setParallelMode(ParallelMode::Deterministic);
    solver_b.setHeuristicSeed(101);
    solver_b.setSearchProfile(SearchProfile::Stable);
    solver_b.load(lp);
    const auto b = solver_b.solve();

    REQUIRE(a.status == Status::Optimal);
    REQUIRE(b.status == Status::Optimal);
    CHECK(a.nodes == b.nodes);
    CHECK(a.lp_iterations == b.lp_iterations);
    CHECK_THAT(a.objective, WithinAbs(b.objective, 1e-9));
    CHECK_THAT(a.work_units, WithinAbs(b.work_units, 1e-9));
    REQUIRE(a.solution.size() == b.solution.size());
    for (std::size_t i = 0; i < a.solution.size(); ++i) {
        CHECK_THAT(a.solution[i], WithinAbs(b.solution[i], 1e-9));
    }
    CHECK(solver_a.getSymmetryStats().cuts_applied);
    CHECK(solver_b.getSymmetryStats().cuts_applied);
}

TEST_CASE("Parallel: opportunistic heuristic mode remains valid", "[parallel][tbb][heuristics]") {
    auto lp = buildBranchingMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(4);
    solver.setCutsEnabled(false);
    solver.setParallelMode(ParallelMode::Opportunistic);
    solver.setHeuristicSeed(99);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::Optimal || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
}

TEST_CASE("Parallel: persistent opportunistic workers respect the shared node budget",
          "[parallel][tbb]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setNumThreads(8);
    solver.setParallelMode(ParallelMode::Opportunistic);
    solver.setPersistentTreeWorkers(true);
    solver.load(buildSearchStagnationMip());

    SECTION("the limit counts active reservations") {
        solver.setNodeLimit(7);
        const auto limited = solver.solve();
        CHECK(limited.status == Status::NodeLimit);
        CHECK(limited.nodes == 7);
        CHECK(limited.best_bound == 0.0);
        CHECK(limited.solution.empty());
    }

    SECTION("an empty frontier eventually proves infeasibility") {
        const auto complete = solver.solve();
        CHECK(complete.status == Status::Infeasible);
        CHECK(complete.nodes > 7);
    }
}

TEST_CASE("Parallel: deterministic multi-thread pre-root LP-free is reproducible",
          "[parallel][tbb][heuristics][preroot][deterministic]") {
    auto lp = buildBranchingMip();

    auto run_once = [&]() {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(4);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setHeuristicSeed(4242);
        solver.setPreRootLpFreeEnabled(true);
        solver.setPreRootLpLightEnabled(false);
        solver.setPreRootPortfolioEnabled(false);
        solver.setPreRootLpFreeEarlyStop(false);
        solver.setPreRootLpFreeMaxRounds(8);
        solver.setPreRootLpFreeWorkBudget(1.0e6);
        solver.load(lp);
        auto result = solver.solve();
        return std::make_pair(result, solver.getPreRootStats());
    };

    const auto [a_result, a_stats] = run_once();
    const auto [b_result, b_stats] = run_once();

    CHECK((a_result.status == Status::NodeLimit || a_result.status == Status::Optimal));
    CHECK((b_result.status == Status::NodeLimit || b_result.status == Status::Optimal));
    CHECK(a_result.nodes == b_result.nodes);
    CHECK(a_result.lp_iterations == b_result.lp_iterations);
    CHECK_THAT(a_result.objective, WithinAbs(b_result.objective, 1e-9));
    CHECK_THAT(a_result.work_units, WithinAbs(b_result.work_units, 1e-9));
    REQUIRE(a_result.solution.size() == b_result.solution.size());
    for (std::size_t i = 0; i < a_result.solution.size(); ++i) {
        CHECK_THAT(a_result.solution[i], WithinAbs(b_result.solution[i], 1e-9));
    }
    CHECK(a_stats.enabled);
    CHECK(b_stats.enabled);
    CHECK(a_stats.calls == b_stats.calls);
    CHECK(a_stats.fj_calls == b_stats.fj_calls);
    CHECK(a_stats.fpr_calls == b_stats.fpr_calls);
    CHECK(a_stats.local_mip_calls == b_stats.local_mip_calls);
    CHECK_THAT(a_stats.work_units, WithinAbs(b_stats.work_units, 1e-9));
}

TEST_CASE("Parallel: deterministic multi-thread pre-root LP-light is reproducible",
          "[parallel][tbb][heuristics][preroot][lplight][deterministic]") {
    auto lp = buildLpLightProbeMip();

    auto run_once = [&]() {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(4);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setHeuristicSeed(5151);
        solver.setPreRootLpFreeEnabled(false);
        solver.setPreRootLpLightEnabled(true);
        solver.setPreRootPortfolioEnabled(false);
        solver.setPreRootLpFreeEarlyStop(false);
        solver.setPreRootLpFreeMaxRounds(1);
        solver.setPreRootLpFreeWorkBudget(1.0e9);
        solver.load(lp);
        auto result = solver.solve();
        return std::make_pair(result, solver.getPreRootStats());
    };

    const auto [a_result, a_stats] = run_once();
    const auto [b_result, b_stats] = run_once();

    CHECK((a_result.status == Status::NodeLimit || a_result.status == Status::Optimal));
    CHECK((b_result.status == Status::NodeLimit || b_result.status == Status::Optimal));
    CHECK(a_result.nodes == b_result.nodes);
    CHECK(a_result.lp_iterations == b_result.lp_iterations);
    CHECK_THAT(a_result.objective, WithinAbs(b_result.objective, 1e-9));
    CHECK_THAT(a_result.work_units, WithinAbs(b_result.work_units, 1e-9));
    REQUIRE(a_result.solution.size() == b_result.solution.size());
    for (std::size_t i = 0; i < a_result.solution.size(); ++i) {
        CHECK_THAT(a_result.solution[i], WithinAbs(b_result.solution[i], 1e-9));
    }
    CHECK(a_stats.enabled);
    CHECK(b_stats.enabled);
    CHECK(a_stats.lp_light_enabled == b_stats.lp_light_enabled);
    CHECK(a_stats.lp_light_available == b_stats.lp_light_available);
    CHECK(a_stats.lp_light_calls == b_stats.lp_light_calls);
    CHECK(a_stats.lp_light_fpr_calls == b_stats.lp_light_fpr_calls);
    CHECK(a_stats.lp_light_diving_calls == b_stats.lp_light_diving_calls);
    CHECK_THAT(a_stats.work_units, WithinAbs(b_stats.work_units, 1e-9));
}

TEST_CASE(
    "Parallel: deterministic multi-thread pre-root adaptive request is forced fixed and "
    "reproducible",
    "[parallel][tbb][heuristics][preroot][deterministic][portfolio]") {
    auto lp = buildLpLightProbeMip();

    auto run_once = [&]() {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(4);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setHeuristicSeed(7777);
        solver.setPreRootLpFreeEnabled(true);
        solver.setPreRootLpLightEnabled(true);
        solver.setPreRootPortfolioEnabled(true);  // request adaptive
        solver.setPreRootLpFreeEarlyStop(false);
        solver.setPreRootLpFreeMaxRounds(12);
        solver.setPreRootLpFreeWorkBudget(1.0e9);
        solver.load(lp);
        auto result = solver.solve();
        return std::make_pair(result, solver.getPreRootStats());
    };

    const auto [a_result, a_stats] = run_once();
    const auto [b_result, b_stats] = run_once();

    CHECK((a_result.status == Status::NodeLimit || a_result.status == Status::Optimal));
    CHECK((b_result.status == Status::NodeLimit || b_result.status == Status::Optimal));
    CHECK(a_result.nodes == b_result.nodes);
    CHECK(a_result.lp_iterations == b_result.lp_iterations);
    CHECK_THAT(a_result.objective, WithinAbs(b_result.objective, 1e-9));
    CHECK_THAT(a_result.work_units, WithinAbs(b_result.work_units, 1e-9));
    REQUIRE(a_result.solution.size() == b_result.solution.size());
    for (std::size_t i = 0; i < a_result.solution.size(); ++i) {
        CHECK_THAT(a_result.solution[i], WithinAbs(b_result.solution[i], 1e-9));
    }

    CHECK(a_stats.enabled);
    CHECK(b_stats.enabled);
    CHECK_FALSE(a_stats.portfolio_enabled);
    CHECK_FALSE(b_stats.portfolio_enabled);
    CHECK(a_stats.calls == b_stats.calls);
    CHECK(a_stats.fj_calls == b_stats.fj_calls);
    CHECK(a_stats.fpr_calls == b_stats.fpr_calls);
    CHECK(a_stats.local_mip_calls == b_stats.local_mip_calls);
    CHECK(a_stats.lp_light_calls == b_stats.lp_light_calls);
    CHECK(a_stats.lp_light_fpr_calls == b_stats.lp_light_fpr_calls);
    CHECK(a_stats.lp_light_diving_calls == b_stats.lp_light_diving_calls);
    CHECK_THAT(a_stats.work_units, WithinAbs(b_stats.work_units, 1e-9));
}

TEST_CASE("Parallel: deterministic multi-thread pre-root work-budget cutoff is reproducible",
          "[parallel][tbb][heuristics][preroot][deterministic][work_budget]") {
    auto lp = buildLpLightProbeMip();

    auto run_once = [&]() {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(4);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setHeuristicSeed(9090);
        solver.setPreRootLpFreeEnabled(true);
        solver.setPreRootLpLightEnabled(true);
        solver.setPreRootPortfolioEnabled(true);  // forced fixed in deterministic MT
        solver.setPreRootLpFreeEarlyStop(false);
        solver.setPreRootLpFreeMaxRounds(1000);
        solver.setPreRootLpFreeWorkBudget(100.0);
        solver.load(lp);
        auto result = solver.solve();
        return std::make_pair(result, solver.getPreRootStats());
    };

    const auto [a_result, a_stats] = run_once();
    const auto [b_result, b_stats] = run_once();

    CHECK((a_result.status == Status::NodeLimit || a_result.status == Status::Optimal));
    CHECK((b_result.status == Status::NodeLimit || b_result.status == Status::Optimal));
    CHECK(a_result.nodes == b_result.nodes);
    CHECK(a_result.lp_iterations == b_result.lp_iterations);
    CHECK_THAT(a_result.objective, WithinAbs(b_result.objective, 1e-9));
    CHECK_THAT(a_result.work_units, WithinAbs(b_result.work_units, 1e-9));
    REQUIRE(a_result.solution.size() == b_result.solution.size());
    for (std::size_t i = 0; i < a_result.solution.size(); ++i) {
        CHECK_THAT(a_result.solution[i], WithinAbs(b_result.solution[i], 1e-9));
    }

    CHECK(a_stats.enabled);
    CHECK(b_stats.enabled);
    CHECK_FALSE(a_stats.portfolio_enabled);
    CHECK_FALSE(b_stats.portfolio_enabled);
    CHECK(a_stats.calls == b_stats.calls);
    CHECK(a_stats.fj_calls == b_stats.fj_calls);
    CHECK(a_stats.fpr_calls == b_stats.fpr_calls);
    CHECK(a_stats.local_mip_calls == b_stats.local_mip_calls);
    CHECK(a_stats.lp_light_calls == b_stats.lp_light_calls);
    CHECK(a_stats.lp_light_fpr_calls == b_stats.lp_light_fpr_calls);
    CHECK(a_stats.lp_light_diving_calls == b_stats.lp_light_diving_calls);
    CHECK_THAT(a_stats.work_units, WithinAbs(b_stats.work_units, 1e-9));
}

TEST_CASE("Parallel: deterministic mode reports reproducible work-units metric",
          "[parallel][tbb][heuristics][deterministic][reporting]") {
    auto lp = buildLpLightProbeMip();

    auto run_once = [&]() {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(4);
        solver.setCutsEnabled(false);
        solver.setPresolve(false);
        solver.setNodeLimit(1);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setHeuristicSeed(321);
        solver.setPreRootLpFreeEnabled(true);
        solver.setPreRootLpLightEnabled(true);
        solver.setPreRootPortfolioEnabled(true);
        solver.setPreRootLpFreeEarlyStop(false);
        solver.setPreRootLpFreeMaxRounds(400);
        solver.setPreRootLpFreeWorkBudget(100.0);
        solver.load(lp);
        return solver.solve();
    };

    const auto a = run_once();
    const auto b = run_once();

    CHECK((a.status == Status::NodeLimit || a.status == Status::Optimal));
    CHECK((b.status == Status::NodeLimit || b.status == Status::Optimal));
    CHECK_THAT(a.work_units, WithinAbs(b.work_units, 1e-9));
    CHECK(a.time_seconds >= 0.0);
    CHECK(b.time_seconds >= 0.0);
}

TEST_CASE("Parallel: the deterministic mode repeats its search work by default (#808)",
          "[parallel][tbb][branching]") {
    const auto lp = buildSearchStagnationMip();
    for (const Int threads : {2, 4, 8}) {
        CAPTURE(threads);
        const auto run = [&] {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            solver.setSymmetryEnabled(false);
            solver.setNumThreads(threads);
            solver.setParallelMode(ParallelMode::Deterministic);
            solver.setSearchProfile(SearchProfile::Stable);
            solver.setNodeLimit(60);
            solver.setHeuristicSeed(1);
            solver.load(lp);
            const auto result = solver.solve();
            return std::pair{result, solver.getBranchingStats()};
        };

        const auto [expected, expected_branching] = run();
        REQUIRE(expected.status == Status::NodeLimit);
        REQUIRE(expected.nodes == 60);
        REQUIRE(expected_branching.strong_branch_calls > 1);
        REQUIRE(expected_branching.pseudocost_updates_strong > 0);
        REQUIRE(expected_branching.pseudocost_updates_tree > 0);
        for (Int repeat = 0; repeat < 8; ++repeat) {
            const auto [result, branching] = run();
            CHECK(result.status == expected.status);
            CHECK(result.objective == expected.objective);
            CHECK(result.best_bound == expected.best_bound);
            CHECK(result.nodes == expected.nodes);
            CHECK(result.lp_iterations == expected.lp_iterations);
            CHECK(result.work_units == expected.work_units);
            CHECK(branching.strong_branch_probes == expected_branching.strong_branch_probes);
            CHECK(branching.strong_branch_probe_iters ==
                  expected_branching.strong_branch_probe_iters);
            CHECK(branching.strong_branch_probe_work_units ==
                  expected_branching.strong_branch_probe_work_units);
            CHECK(branching.pseudocost_updates_strong ==
                  expected_branching.pseudocost_updates_strong);
            CHECK(branching.pseudocost_updates_tree == expected_branching.pseudocost_updates_tree);
        }
    }
}

TEST_CASE("Parallel: deterministic parallel strong branching repeats its search work (#799)",
          "[parallel][tbb][branching]") {
    const auto lp = buildSearchStagnationMip();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Hybrid);
    const auto run = [&](bool parallel_strong_branching) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setSymmetryEnabled(false);
        solver.setNumThreads(4);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setDeterministicBatchBranching(true);
        solver.setSearchProfile(SearchProfile::Stable);
        solver.setParallelStrongBranching(parallel_strong_branching);
        solver.setBranchScoreMode(mode);
        solver.setNodeLimit(60);
        solver.setHeuristicSeed(1);
        solver.load(lp);
        const auto result = solver.solve();
        return std::pair{result, solver.getBranchingStats()};
    };

    const auto [serial, serial_branching] = run(false);
    const auto [expected, expected_branching] = run(true);
    REQUIRE(expected.status == Status::NodeLimit);
    REQUIRE(expected.nodes == 60);
    REQUIRE(expected_branching.strong_branch_calls > 1);
    // The early batches, smaller than the thread count, probe on the spare
    // threads; with the option off every probe runs on the node's LP.
    CHECK(serial_branching.strong_branch_planned_probes == 0);
    CHECK(expected_branching.strong_branch_planned_probes > 0);
    for (Int repeat = 0; repeat < 4; ++repeat) {
        const auto [result, branching] = run(true);
        CHECK(result.status == expected.status);
        CHECK(result.objective == expected.objective);
        CHECK(result.best_bound == expected.best_bound);
        CHECK(result.nodes == expected.nodes);
        CHECK(result.lp_iterations == expected.lp_iterations);
        CHECK(result.work_units == expected.work_units);
        CHECK(branching.strong_branch_calls == expected_branching.strong_branch_calls);
        CHECK(branching.strong_branch_probes == expected_branching.strong_branch_probes);
        CHECK(branching.strong_branch_planned_probes ==
              expected_branching.strong_branch_planned_probes);
        CHECK(branching.strong_branch_probe_iters == expected_branching.strong_branch_probe_iters);
        CHECK(branching.strong_branch_probe_work_units ==
              expected_branching.strong_branch_probe_work_units);
        CHECK(branching.pseudocost_updates_strong == expected_branching.pseudocost_updates_strong);
        CHECK(branching.pseudocost_updates_tree == expected_branching.pseudocost_updates_tree);
    }
}

namespace {

// The search-stagnation parity model with an escape column: infeasible at
// escape = 0, optimal with objective one at escape = 1.
LpProblem buildSearchStagnationMipWithEscape() {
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

struct ConflictRun {
    MipResult result;
    MipConflictStats conflicts;
};

// Two knapsack rows over n binaries with a value per weight that varies, so
// the tree prunes children by bound and by infeasibility.
LpProblem buildProofKnapsack(Index n, Int salt) {
    LpProblem lp;
    lp.name = "parallel_proof_knapsack";
    lp.sense = Sense::Maximize;
    lp.num_cols = n;
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.num_rows = 2;
    std::vector<Triplet> trips;
    Real w0 = 0.0;
    Real w1 = 0.0;
    for (Index j = 0; j < n; ++j) {
        lp.col_names.push_back("x" + std::to_string(j));
        const Real a = 5.0 + static_cast<Real>((j * 7 + salt) % 11);
        const Real b = 4.0 + static_cast<Real>((j * 5 + 3 * salt) % 13);
        lp.obj.push_back(a + b + static_cast<Real>((j * 3 + salt) % 7));
        trips.push_back({0, j, a});
        trips.push_back({1, j, b});
        w0 += a;
        w1 += b;
    }
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {std::floor(w0 / 2.0) + 0.5, std::floor(w1 / 2.0) + 0.5};
    lp.matrix = SparseMatrix(2, n, std::move(trips));
    return lp;
}

ConflictRun solveWithConflicts(const LpProblem& lp, Int threads, bool parallel_conflicts,
                               ParallelMode mode = ParallelMode::Deterministic,
                               bool lp_proofs = false, Real lp_proof_budget = -1.0,
                               Int lp_proof_free_attempts = MipSolver::kLpProofFreeAttempts) {
    MipSolver solver;
    solver.setConflictRayShorteningEnabled(lp_proofs);
    solver.setConflictLpProofsEnabled(lp_proofs);
    solver.setConflictLpProofBudget(lp_proof_budget, lp_proof_free_attempts);
    if (lp_proofs) {
        // These prune a node before its LP could prove it (#233, #889).
        solver.setObjectivePropagationEnabled(false);
        solver.setCutoffProbing(false);
        solver.setLpObjectiveCutoffEnabled(false);
    }
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setBoundConflictLearningEnabled(true);
    solver.setNumThreads(threads);
    solver.setParallelMode(mode);
    solver.setDeterministicBatchBranching(true);
    solver.setParallelConflicts(parallel_conflicts);
    solver.setSearchProfile(SearchProfile::Stable);
    // Serial and both deterministic opt-in runs prove infeasibility in 671
    // nodes, the runs without conflicts in 923.
    solver.setNodeLimit(2000);
    solver.setHeuristicSeed(1);
    solver.load(lp);
    auto result = solver.solve();
    return {std::move(result), solver.getConflictStats()};
}

void checkSameConflictWork(const ConflictRun& run, const ConflictRun& expected) {
    CHECK(run.result.status == expected.result.status);
    CHECK(run.result.objective == expected.result.objective);
    CHECK(run.result.best_bound == expected.result.best_bound);
    CHECK(run.result.nodes == expected.result.nodes);
    CHECK(run.result.lp_iterations == expected.result.lp_iterations);
    CHECK(run.result.work_units == expected.result.work_units);
    const auto& c = run.conflicts;
    const auto& e = expected.conflicts;
    CHECK(c.learned == e.learned);
    CHECK(c.reused == e.reused);
    CHECK(c.pruned == e.pruned);
    CHECK(c.purged == e.purged);
    CHECK(c.lp_infeasible_conflicts == e.lp_infeasible_conflicts);
    CHECK(c.bound_infeasible_conflicts == e.bound_infeasible_conflicts);
    CHECK(c.bound_conflicts_learned == e.bound_conflicts_learned);
    CHECK(c.bound_conflict_tightenings == e.bound_conflict_tightenings);
    CHECK(c.bound_conflict_cutoffs == e.bound_conflict_cutoffs);
    CHECK(c.minimized_literals == e.minimized_literals);
    CHECK(c.ray_qualified == e.ray_qualified);
    CHECK(c.ray_resolved == e.ray_resolved);
    CHECK(c.ray_after_fixing == e.ray_after_fixing);
    CHECK(c.ray_after_fixing_qualified == e.ray_after_fixing_qualified);
    CHECK(c.ray_explained == e.ray_explained);
    CHECK(c.rc_bounds_deferred == e.rc_bounds_deferred);
    CHECK(c.rc_bounds_explained == e.rc_bounds_explained);
    CHECK(c.rc_bounds_unexplained == e.rc_bounds_unexplained);
    CHECK(c.bound_conflict_fallbacks == e.bound_conflict_fallbacks);
    CHECK(c.ray_shortened == e.ray_shortened);
    CHECK(c.ray_literals_dropped == e.ray_literals_dropped);
    CHECK(c.lp_cutoff_proofs_learned == e.lp_cutoff_proofs_learned);
    CHECK(c.lp_combined_proofs_learned == e.lp_combined_proofs_learned);
    for (const auto& [run_kind, expected_kind] : {std::pair{c.lp_bound_proofs, e.lp_bound_proofs},
                                                  std::pair{c.lp_ray_proofs, e.lp_ray_proofs}}) {
        CHECK(run_kind.tried == expected_kind.tried);
        CHECK(run_kind.skipped == expected_kind.skipped);
        CHECK(run_kind.work == expected_kind.work);
    }
    CHECK(c.lp_proof_node_lp_work == e.lp_proof_node_lp_work);
}

Int lpProofWork(const MipConflictStats& stats) {
    return stats.ray_shortened + stats.lp_cutoff_proofs_learned + stats.lp_combined_proofs_learned;
}

struct TreeCutRun {
    MipResult result;
    MipCutStats cuts;
    MipConflictStats conflicts;
    MipLpStats lps;
};

/// Where a run has root cuts: nowhere, at the root only (the parallel default),
/// or in the tree workers' LPs too (#807).
enum class RootCuts { None, AtRoot, InWorkers };

/// The tree cut pool's model. Its proof runs need a tree where most learn
/// some: on the smaller model four workers learn one proof or none, since
/// nodes start from their parent's bounds (#929, #1080). It must also find cuts
/// at depth two or less wherever the root cuts are: with them in the workers
/// some knapsacks of this size find none in half the runs or in all (#1145).
LpProblem buildTreeCutModel(bool lp_proofs) {
    return lp_proofs ? buildProofKnapsack(20, 4) : buildProofKnapsack(14, 0);
}

TreeCutRun solveWithTreeCuts(const LpProblem& lp, Int threads, bool pool, bool lp_proofs,
                             RootCuts root_cuts = RootCuts::None,
                             ParallelMode mode = ParallelMode::Deterministic,
                             bool persistent = false, Int node_limit = 5000) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setSymmetryEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setTreeCutsEnabled(true);
    if (root_cuts == RootCuts::None) {
        // The tree's rows are the model's and the tree cuts.
        solver.setMaxCutRounds(0);
    }
    solver.setParallelRootCuts(root_cuts == RootCuts::InWorkers);
    solver.setNumThreads(threads);
    solver.setParallelMode(mode);
    solver.setDeterministicBatchBranching(true);
    solver.setSearchProfile(SearchProfile::Stable);
    solver.setParallelTreeCuts(pool);
    solver.setPersistentTreeWorkers(persistent);
    if (lp_proofs) {
        // Worker proofs must read the pool's rows (#789, #796).
        solver.setParallelConflicts(true);
        solver.setConflictLpProofsEnabled(true);
        solver.setConflictRayShorteningEnabled(true);
        solver.setObjectivePropagationEnabled(false);
        solver.setCutoffProbing(false);
        solver.setLpObjectiveCutoffEnabled(false);  // It stops an LP short of its ray.
        // With the jump's objective phase the tree has no LP proofs left to count,
        // and the objective's step leaves few (#999, #1023).
        solver.setPreRootFeasibilityJumpObjectiveWork(0);
        solver.setObjectiveIntegralityEnabled(false);
    }
    solver.setNodeLimit(node_limit);
    solver.setHeuristicSeed(1);
    solver.load(lp);
    auto result = solver.solve();
    return {std::move(result), solver.getCutStats(), solver.getConflictStats(),
            solver.getLpStats()};
}

void checkSameTreeCutWork(const TreeCutRun& run, const TreeCutRun& expected) {
    CHECK(run.result.status == expected.result.status);
    CHECK(run.result.objective == expected.result.objective);
    CHECK(run.result.nodes == expected.result.nodes);
    CHECK(run.result.lp_iterations == expected.result.lp_iterations);
    CHECK(run.result.work_units == expected.result.work_units);
    const auto& c = run.cuts;
    const auto& e = expected.cuts;
    CHECK(c.tree_rounds == e.tree_rounds);
    CHECK(c.tree_cuts_local == e.tree_cuts_local);
    CHECK(c.tree_cut_pool_proposed == e.tree_cut_pool_proposed);
    CHECK(c.tree_cut_pool_admitted == e.tree_cut_pool_admitted);
    CHECK(c.tree_cut_pool_rows_synced == e.tree_cut_pool_rows_synced);
    CHECK(lpProofWork(run.conflicts) == lpProofWork(expected.conflicts));
}

}  // namespace

TEST_CASE("Parallel: deterministic conflicts learn and reuse in tree batches (#787)",
          "[parallel][tbb][conflicts]") {
    const auto lp = buildSearchStagnationMip();
    const auto serial = solveWithConflicts(lp, 1, false);
    REQUIRE(serial.result.status == Status::Infeasible);
    REQUIRE(serial.conflicts.learned > 0);

    for (const Int threads : {2, 4}) {
        CAPTURE(threads);
        const auto off = solveWithConflicts(lp, threads, false);
        CHECK(off.result.status == Status::Infeasible);
        CHECK(off.conflicts.learned == 0);
        CHECK(off.conflicts.reused == 0);
        CHECK(off.conflicts.bound_conflict_tightenings == 0);

        const auto expected = solveWithConflicts(lp, threads, true);
        CHECK(expected.result.status == Status::Infeasible);
        CHECK(expected.conflicts.learned > 0);
        CHECK(expected.conflicts.bound_conflicts_learned > 0);
        // Reuse is a bound-conflict tightening here: without ray shortening
        // (#789) a path no-good is the whole path, and a bound clause tightens
        // before it can cut off, so `reused` stays zero even at one thread.
        CHECK(expected.conflicts.reused + expected.conflicts.bound_conflict_tightenings > 0);
        // Learning pays: fewer nodes than the same search without it.
        CHECK(expected.result.nodes < off.result.nodes);
        for (Int repeat = 0; repeat < 4; ++repeat) {
            checkSameConflictWork(solveWithConflicts(lp, threads, true), expected);
        }
    }
}

TEST_CASE("Parallel: deterministic conflicts keep a feasible optimum (#787)",
          "[parallel][tbb][conflicts]") {
    const auto lp = buildSearchStagnationMipWithEscape();
    const auto serial = solveWithConflicts(lp, 1, false);
    REQUIRE(serial.result.status == Status::Optimal);
    REQUIRE_THAT(serial.result.objective, WithinAbs(1.0, 1e-9));
    for (const Int threads : {2, 4}) {
        CAPTURE(threads);
        const auto expected = solveWithConflicts(lp, threads, true);
        REQUIRE(expected.result.status == Status::Optimal);
        CHECK_THAT(expected.result.objective, WithinAbs(serial.result.objective, 1e-9));
        CHECK(expected.conflicts.learned > 0);
        checkSameConflictWork(solveWithConflicts(lp, threads, true), expected);
    }
}

TEST_CASE("Parallel: opportunistic conflicts learn and reuse through a shared pool (#788)",
          "[parallel][tbb][conflicts]") {
    // Worker timing varies the search, not its answer: every repeat must
    // learn, reuse and reach the serial verdict.
    for (const bool escape : {false, true}) {
        CAPTURE(escape);
        const auto lp = escape ? buildSearchStagnationMipWithEscape() : buildSearchStagnationMip();
        const auto serial = solveWithConflicts(lp, 1, false);
        REQUIRE(serial.result.status == (escape ? Status::Optimal : Status::Infeasible));

        const auto off = solveWithConflicts(lp, 4, false, ParallelMode::Opportunistic);
        CHECK(off.result.status == serial.result.status);
        CHECK(off.conflicts.learned == 0);
        CHECK(off.conflicts.bound_conflict_tightenings == 0);

        for (Int repeat = 0; repeat < 5; ++repeat) {
            CAPTURE(repeat);
            const auto run = solveWithConflicts(lp, 4, true, ParallelMode::Opportunistic);
            CHECK(run.result.status == serial.result.status);
            if (escape) {
                CHECK_THAT(run.result.objective, WithinAbs(serial.result.objective, 1e-9));
            }
            CHECK(run.conflicts.learned > 0);
            CHECK(run.conflicts.bound_conflicts_learned > 0);
            // As in the deterministic test: reuse shows as tightenings.
            CHECK(run.conflicts.reused + run.conflicts.bound_conflict_tightenings > 0);
        }
    }
}

TEST_CASE("Parallel: tree workers learn LP proofs and shortened rays (#789)",
          "[parallel][tbb][conflicts]") {
    // The serial run learns shortened rays, cutoff proofs and combined
    // proofs; the stagnation fixtures prune by propagation and learn none.
    // Few salts give a shortened ray.
    const auto lp = buildProofKnapsack(14, 2);
    const auto serial =
        solveWithConflicts(lp, 1, false, ParallelMode::Deterministic, /*lp_proofs=*/true);
    REQUIRE(serial.result.status == Status::Optimal);
    REQUIRE(serial.conflicts.ray_shortened > 0);
    REQUIRE(serial.conflicts.lp_cutoff_proofs_learned > 0);

    // Proofs stay behind the parallel-conflicts opt-in.
    const auto off = solveWithConflicts(lp, 4, false, ParallelMode::Deterministic, true);
    CHECK(off.result.status == Status::Optimal);
    CHECK_THAT(off.result.objective, WithinAbs(serial.result.objective, 1e-9));
    CHECK(off.conflicts.ray_qualified == 0);
    CHECK(lpProofWork(off.conflicts) == 0);

    const auto expected = solveWithConflicts(lp, 4, true, ParallelMode::Deterministic, true);
    REQUIRE(expected.result.status == Status::Optimal);
    CHECK_THAT(expected.result.objective, WithinAbs(serial.result.objective, 1e-9));
    CHECK(expected.conflicts.ray_shortened > 0);
    CHECK(expected.conflicts.lp_cutoff_proofs_learned > 0);
    CHECK(expected.conflicts.lp_combined_proofs_learned > 0);
    for (Int repeat = 0; repeat < 2; ++repeat) {
        checkSameConflictWork(solveWithConflicts(lp, 4, true, ParallelMode::Deterministic, true),
                              expected);
    }

    for (Int repeat = 0; repeat < 3; ++repeat) {
        CAPTURE(repeat);
        const auto run = solveWithConflicts(lp, 4, true, ParallelMode::Opportunistic, true);
        CHECK(run.result.status == Status::Optimal);
        CHECK_THAT(run.result.objective, WithinAbs(serial.result.objective, 1e-9));
        CHECK(lpProofWork(run.conflicts) > 0);
    }
}

TEST_CASE("Parallel: the LP proof budget is deterministic and keeps the optimum",
          "[parallel][tbb][conflicts]") {
    const auto lp = buildProofKnapsack(14, 0);
    const auto serial =
        solveWithConflicts(lp, 1, false, ParallelMode::Deterministic, /*lp_proofs=*/true);
    REQUIRE(serial.result.status == Status::Optimal);

    // A zero share leaves only each kind's free attempts.
    constexpr Int free_attempts = 3;
    const auto budgeted = [&](ParallelMode mode) {
        return solveWithConflicts(lp, 4, true, mode, true, /*lp_proof_budget=*/0.0, free_attempts);
    };
    const auto expected = budgeted(ParallelMode::Deterministic);
    REQUIRE(expected.result.status == Status::Optimal);
    CHECK_THAT(expected.result.objective, WithinAbs(serial.result.objective, 1e-9));
    const auto& bound = expected.conflicts.lp_bound_proofs;
    const auto& ray = expected.conflicts.lp_ray_proofs;
    CHECK(bound.skipped + ray.skipped > 0);
    // A batch's tasks read the counts as the batch began, so they may pass
    // the free attempts, but the budget still cuts the attempts.
    const auto unlimited = solveWithConflicts(lp, 4, true, ParallelMode::Deterministic, true);
    CHECK(unlimited.conflicts.lp_bound_proofs.skipped + unlimited.conflicts.lp_ray_proofs.skipped ==
          0);
    CHECK(bound.tried + ray.tried <
          unlimited.conflicts.lp_bound_proofs.tried + unlimited.conflicts.lp_ray_proofs.tried);
    checkSameConflictWork(budgeted(ParallelMode::Deterministic), expected);

    const auto run = budgeted(ParallelMode::Opportunistic);
    CHECK(run.result.status == Status::Optimal);
    CHECK_THAT(run.result.objective, WithinAbs(serial.result.objective, 1e-9));
}

TEST_CASE("Parallel: deterministic workers share global tree cuts through a pool (#796)",
          "[parallel][tbb][cuts]") {
    const bool lp_proofs = GENERATE(false, true);
    CAPTURE(lp_proofs);
    const auto lp = buildTreeCutModel(lp_proofs);
    const auto serial = solveWithTreeCuts(lp, 1, false, lp_proofs);
    REQUIRE(serial.result.status == Status::Optimal);
    REQUIRE(serial.cuts.tree_cuts_global > 0);

    // The pool stays behind its opt-in.
    const auto off = solveWithTreeCuts(lp, 4, false, lp_proofs);
    CHECK(off.result.status == Status::Optimal);
    CHECK_THAT(off.result.objective, WithinAbs(serial.result.objective, 1e-9));
    CHECK(off.cuts.tree_cut_pool_proposed == 0);
    CHECK(off.cuts.tree_cut_pool_rows_synced == 0);

    const auto expected = solveWithTreeCuts(lp, 4, true, lp_proofs);
    REQUIRE(expected.result.status == Status::Optimal);
    CHECK_THAT(expected.result.objective, WithinAbs(serial.result.objective, 1e-9));
    CHECK(expected.cuts.tree_cuts_global == 0);
    CHECK(expected.cuts.tree_cut_pool_admitted > 0);
    CHECK(expected.cuts.tree_cut_pool_admitted <= expected.cuts.tree_cut_pool_proposed);
    // Every worker's LP carries every admitted row: admission happens only
    // at depth two or less, so a later batch syncs all of them.
    CHECK(expected.cuts.tree_cut_pool_rows_synced == 4 * expected.cuts.tree_cut_pool_admitted);
    if (lp_proofs) {
        CHECK(lpProofWork(expected.conflicts) > 0);
    }
    for (Int repeat = 0; repeat < 2; ++repeat) {
        checkSameTreeCutWork(solveWithTreeCuts(lp, 4, true, lp_proofs), expected);
    }

    // Root cuts the workers do not hold: the root basis covers rows no worker
    // LP has, and a worker must not warm-start it against the pool's rows.
    // With them in the workers (#807) the pool's rows come after them, and the
    // root basis covers a prefix of that LP once pool rows are in it.
    for (const auto root_cuts : {RootCuts::AtRoot, RootCuts::InWorkers}) {
        CAPTURE(root_cuts == RootCuts::InWorkers);
        const auto rooted = solveWithTreeCuts(lp, 4, true, lp_proofs, root_cuts);
        REQUIRE(rooted.result.status == Status::Optimal);
        CHECK_THAT(rooted.result.objective, WithinAbs(serial.result.objective, 1e-9));
        CHECK(rooted.cuts.root_cuts_added > 0);
        checkSameTreeCutWork(solveWithTreeCuts(lp, 4, true, lp_proofs, root_cuts), rooted);

        // The root's children only: deeper, a node that had local cuts hands
        // its children no basis, so they start cold either way.
        const auto first = solveWithTreeCuts(lp, 4, true, lp_proofs, root_cuts,
                                             ParallelMode::Deterministic, false, /*node_limit=*/3);
        CHECK(first.lps.warm_starts + first.lps.cold_starts > 0);
        if (root_cuts == RootCuts::InWorkers) {
            CHECK(first.lps.cold_starts == 0);
        } else {
            CHECK(first.lps.cold_starts > 0);
        }
    }
}

TEST_CASE("Parallel: opportunistic workers share global tree cuts through a pool (#797)",
          "[parallel][tbb][cuts]") {
    const bool lp_proofs = GENERATE(false, true);
    CAPTURE(lp_proofs);
    constexpr auto kOpportunistic = ParallelMode::Opportunistic;
    const auto lp = buildTreeCutModel(lp_proofs);
    const auto serial = solveWithTreeCuts(lp, 1, false, lp_proofs);
    REQUIRE(serial.result.status == Status::Optimal);

    // The pool stays behind its opt-in.
    const auto off = solveWithTreeCuts(lp, 4, false, lp_proofs, RootCuts::None, kOpportunistic);
    CHECK(off.result.status == Status::Optimal);
    CHECK_THAT(off.result.objective, WithinAbs(serial.result.objective, 1e-9));
    CHECK(off.cuts.tree_cut_pool_proposed == 0);
    CHECK(off.cuts.tree_cut_pool_rows_synced == 0);

    // Worker timing varies the search, not its answer.
    for (const bool persistent : {false, true}) {
        for (const auto root_cuts : {RootCuts::None, RootCuts::AtRoot, RootCuts::InWorkers}) {
            CAPTURE(persistent, static_cast<int>(root_cuts));
            Int proof_work = 0;
            Int admitted = 0;
            Int rows_synced = 0;
            for (Int repeat = 0; repeat < 5; ++repeat) {
                CAPTURE(repeat);
                const auto run = solveWithTreeCuts(lp, 4, true, lp_proofs, root_cuts,
                                                   kOpportunistic, persistent);
                CAPTURE(run.result.best_bound, run.result.gap, run.result.nodes);
                CHECK(run.result.status == Status::Optimal);
                REQUIRE(run.result.solution.size() == static_cast<std::size_t>(lp.num_cols));
                CHECK_THAT(run.result.objective, WithinAbs(serial.result.objective, 1e-9));
                CHECK(run.cuts.tree_cuts_global == 0);
                CHECK(run.cuts.tree_cut_pool_admitted <= run.cuts.tree_cut_pool_proposed);
                // Workers' LPs carry admitted rows, each at most once per worker.
                CHECK(run.cuts.tree_cut_pool_rows_synced <= 4 * run.cuts.tree_cut_pool_admitted);
                admitted += run.cuts.tree_cut_pool_admitted;
                rows_synced += run.cuts.tree_cut_pool_rows_synced;
                proof_work += lpProofWork(run.conflicts);
            }
            // Only nodes at depth two or less propose cuts. With root cuts,
            // whether they find any varies with timing, as does whether any
            // worker learns a proof. The repeats count together (#1023, #1080).
            CHECK(admitted > 0);
            CHECK(rows_synced > 0);
            if (lp_proofs && root_cuts == RootCuts::None) {
                CHECK(proof_work > 0);
            }
        }
    }
}

TEST_CASE("Parallel: tree workers keep the root cuts on request (#807)", "[parallel][tbb][cuts]") {
    const auto mode = GENERATE(ParallelMode::Deterministic, ParallelMode::Opportunistic);
    const Int threads = GENERATE(2, 4);
    const bool lp_proofs = GENERATE(false, true);
    const bool worker_root_cuts = GENERATE(false, true);
    CAPTURE(mode == ParallelMode::Deterministic, threads, lp_proofs, worker_root_cuts);
    const auto lp = buildProofKnapsack(24, 0);
    const auto configure = [&](MipSolver& solver) {
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setSymmetryEnabled(false);
        solver.setTreeCutsEnabled(false);
        solver.setRootRestart(false);
        solver.setCutoffProbing(false);
        solver.setConflictBenchStats(true);
        solver.setHeuristicSeed(1);
        solver.load(lp);
    };
    MipSolver serial;
    configure(serial);
    const auto expected = serial.solve();
    REQUIRE(expected.status == Status::Optimal);

    for (const bool stop_early : {true, false}) {
        CAPTURE(stop_early);
        MipSolver solver;
        configure(solver);
        solver.setNumThreads(threads);
        solver.setParallelMode(mode);
        if (worker_root_cuts) {
            solver.setParallelRootCuts(true);
        }
        if (lp_proofs) {
            // Worker proofs read the rows the workers start from.
            solver.setParallelConflicts(true);
            solver.setConflictLpProofsEnabled(true);
            solver.setConflictRayShorteningEnabled(true);
            solver.setObjectivePropagationEnabled(false);
        }
        if (stop_early) {
            solver.setNodeLimit(4);
        }
        const auto result = solver.solve();
        REQUIRE(solver.getCutStats().root_cuts_added > 0);
        // With the root cuts every node starts from the root's basis or a
        // worker's, which fit every worker's LP. Without them, off by default,
        // the root's basis fits none, so its two children start cold.
        CHECK(solver.getLpStats().warm_starts > 0);
        // One worker can reach the node limit before another takes the second.
        if (worker_root_cuts) {
            CHECK(solver.getLpStats().cold_starts == 0);
        } else {
            CHECK(solver.getLpStats().cold_starts > 0);
            CHECK(solver.getLpStats().cold_starts <= 2);
        }
        if (stop_early) {
            REQUIRE(result.status == Status::NodeLimit);
            if (worker_root_cuts) {
                // The nodes' LPs are no weaker than the root's after its cuts.
                // The fixture maximizes.
                const auto root_bound = solver.getConflictStats().root_bound_before_tree;
                REQUIRE(root_bound.has_value());
                CHECK(result.best_bound <= *root_bound + 1e-6);
            }
        } else {
            CHECK(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-9));
            if (lp_proofs && mode == ParallelMode::Deterministic) {
                // Proof rows that do not match the workers' LPs are dropped,
                // and no proof is learned. Opportunistic timing varies this.
                CHECK(lpProofWork(solver.getConflictStats()) > 0);
            }
        }
    }
}

TEST_CASE("Parallel: opportunistic parallel strong branching finds the optimum (#799)",
          "[parallel][tbb][branching]") {
    const auto lp = buildProofKnapsack(14, 0);
    MipSolver serial;
    serial.setVerbose(false);
    serial.setPresolve(false);
    serial.setCutsEnabled(false);
    serial.load(lp);
    const auto expected = serial.solve();
    REQUIRE(expected.status == Status::Optimal);
    for (const bool persistent : {false, true}) {
        CAPTURE(persistent);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(4);
        solver.setParallelMode(ParallelMode::Opportunistic);
        solver.setPersistentTreeWorkers(persistent);
        solver.setParallelStrongBranching(true);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-9));
        CHECK(solver.getBranchingStats().strong_branch_probes > 0);
    }
}

// The arms a portfolio of `arms` runs on `threads` threads: the solver caps
// both by the host's cores, and runs no portfolio with fewer than two arms.
static Int expectedPortfolioArms(Int arms, Int threads) {
    const Int cores = std::max<Int>(1, static_cast<Int>(std::thread::hardware_concurrency()));
    const Int running = std::min({arms, threads, cores});
    return running > 1 ? running : 0;
}

TEST_CASE("Parallel: portfolio arms keep distinct node policies (#800)", "[parallel][tbb]") {
    CHECK(MipSolver::portfolioArmPolicy(0, NodePolicy::BestFirst) == NodePolicy::BestFirst);
    CHECK(MipSolver::portfolioArmPolicy(1, NodePolicy::BestFirst) == NodePolicy::DepthBiased);
    CHECK(MipSolver::portfolioArmPolicy(2, NodePolicy::BestFirst) == NodePolicy::BestEstimate);
    CHECK(MipSolver::portfolioArmPolicy(3, NodePolicy::BestFirst) == NodePolicy::BestFirst);
    CHECK(MipSolver::portfolioArmPolicy(0, NodePolicy::DepthFirst) == NodePolicy::DepthFirst);
    CHECK(MipSolver::portfolioArmPolicy(3, NodePolicy::DepthFirst) == NodePolicy::BestFirst);
    CHECK(MipSolver::portfolioArmPolicy(4, NodePolicy::DepthFirst) == NodePolicy::DepthFirst);
}

TEST_CASE("Parallel: a portfolio's racing arms reach the serial verdict (#800)",
          "[parallel][tbb]") {
    // Arm timing varies which arm proves the result, not the result: every
    // repeat must reach the serial objective, or prove infeasibility.
    for (const bool infeasible : {false, true}) {
        CAPTURE(infeasible);
        const auto lp = infeasible ? buildSearchStagnationMip() : buildProofKnapsack(14, 1);
        MipSolver serial;
        serial.setVerbose(false);
        serial.setPresolve(false);
        serial.setCutsEnabled(false);
        serial.load(lp);
        const auto expected = serial.solve();
        REQUIRE(expected.status == (infeasible ? Status::Infeasible : Status::Optimal));
        for (const bool persistent : {false, true}) {
            for (const Int arms : {2, 3}) {
                for (Int repeat = 0; repeat < 3; ++repeat) {
                    CAPTURE(persistent, arms, repeat);
                    MipSolver solver;
                    solver.setVerbose(false);
                    solver.setPresolve(false);
                    solver.setCutsEnabled(false);
                    solver.setNumThreads(4);
                    solver.setParallelMode(ParallelMode::Opportunistic);
                    solver.setPersistentTreeWorkers(persistent);
                    solver.setPortfolioArms(arms);
                    solver.load(lp);
                    const auto result = solver.solve();
                    CHECK(result.status == expected.status);
                    if (!infeasible) {
                        CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-9));
                    }
                    const auto& stats = solver.getSearchStats();
                    const Int expected_arms = expectedPortfolioArms(arms, 4);
                    CHECK(stats.portfolio_arms == expected_arms);
                    if (expected_arms > 0) {
                        CHECK(stats.portfolio_proved);
                        CHECK(stats.portfolio_result_arm >= 0);
                        CHECK(stats.portfolio_result_arm < expected_arms);
                    }
                }
            }
        }
    }
}

TEST_CASE("Parallel: portfolio arms keep the root cuts on request (#807)",
          "[parallel][tbb][cuts]") {
    const auto mode = GENERATE(ParallelMode::Deterministic, ParallelMode::Opportunistic);
    const bool worker_root_cuts = GENERATE(false, true);
    CAPTURE(mode == ParallelMode::Deterministic, worker_root_cuts);
    const auto lp = buildProofKnapsack(14, 0);
    const auto configure = [&](MipSolver& solver) {
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setSymmetryEnabled(false);
        solver.setRootRestart(false);
        solver.load(lp);
    };
    MipSolver serial;
    configure(serial);
    const auto expected = serial.solve();
    REQUIRE(expected.status == Status::Optimal);

    MipSolver solver;
    configure(solver);
    solver.setNumThreads(4);
    solver.setParallelMode(mode);
    solver.setPortfolioArms(2);
    solver.setParallelRootCuts(worker_root_cuts);
    const auto result = solver.solve();
    REQUIRE(solver.getCutStats().root_cuts_added > 0);
    CHECK(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(expected.objective, 1e-9));
    if (worker_root_cuts) {
        CHECK(solver.getLpStats().cold_starts == 0);
    } else {
        CHECK(solver.getLpStats().cold_starts > 0);
    }
}

TEST_CASE("Parallel: the opportunistic gap test counts nodes in flight (#827)", "[parallel][tbb]") {
    // A loose gap closes on the queue while a worker still holds a node of a
    // lower bound. Stopping there left that node's children open, and a run
    // with no limit set at TimeLimit. With root cuts the workers do not hold,
    // the root's children can solve below the bound they inherit, which must
    // not reopen a closed gap either. Timing decides whether a run meets
    // either case (10% of runs or more without the cuts, about 1% with them),
    // so each configuration repeats.
    struct Case {
        Index n;
        Int salt;
        bool cuts;
        Int repeats;
    };
    constexpr Real kGapTolerance = 0.01;
    const auto test = GENERATE(Case{24, 0, false, 25}, Case{14, 5, true, 50});
    const bool persistent = GENERATE(false, true);
    const Int arms = GENERATE(0, 2);
    const auto lp = buildProofKnapsack(test.n, test.salt);
    const auto configure = [&](MipSolver& solver) {
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(test.cuts);
        solver.setSymmetryEnabled(false);
        solver.setRootRestart(false);
        solver.load(lp);
    };
    MipSolver serial;
    configure(serial);
    const auto expected = serial.solve();
    REQUIRE(expected.status == Status::Optimal);

    for (Int repeat = 0; repeat < test.repeats; ++repeat) {
        CAPTURE(test.cuts, persistent, arms, repeat);
        MipSolver solver;
        configure(solver);
        solver.setGapTolerance(kGapTolerance);
        solver.setNumThreads(4);
        solver.setParallelMode(ParallelMode::Opportunistic);
        solver.setPersistentTreeWorkers(persistent);
        solver.setPortfolioArms(arms);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.gap < kGapTolerance);
        // The fixture maximizes.
        CHECK(result.best_bound >= expected.objective - 1e-6);
        CHECK_THAT(result.objective,
                   WithinAbs(expected.objective, kGapTolerance * expected.objective));
    }
}

TEST_CASE("Parallel: a portfolio shares its node limit across arms (#800)", "[parallel][tbb]") {
    for (const bool persistent : {false, true}) {
        CAPTURE(persistent);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setTreePresolveEnabled(false);
        solver.setSymmetryEnabled(false);
        solver.setStrongBranchingEnabled(false);
        solver.setNumThreads(8);
        solver.setParallelMode(ParallelMode::Opportunistic);
        solver.setPersistentTreeWorkers(persistent);
        solver.setPortfolioArms(2);
        solver.setNodeLimit(7);
        solver.load(buildSearchStagnationMip());
        const auto result = solver.solve();
        CHECK(result.status == Status::NodeLimit);
        // Each arm tests the shared count under its own lock, so each may
        // take one node past it.
        CHECK(result.nodes >= 7);
        CHECK(result.nodes <= 7 + 1);
        CHECK(result.best_bound == 0.0);
        CHECK_FALSE(solver.getSearchStats().portfolio_proved);
        CHECK(solver.getSearchStats().portfolio_arms == expectedPortfolioArms(2, 8));
    }
}

TEST_CASE("Parallel: the portfolio is off by default (#800, #801)", "[parallel][tbb]") {
    const auto lp = buildProofKnapsack(12, 2);
    for (const bool deterministic : {false, true}) {
        CAPTURE(deterministic);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(4);
        solver.setParallelMode(deterministic ? ParallelMode::Deterministic
                                             : ParallelMode::Opportunistic);
        CHECK(solver.portfolioArms() == 0);
        solver.load(lp);
        REQUIRE(solver.solve().status == Status::Optimal);
        CHECK(solver.getSearchStats().portfolio_arms == 0);
        CHECK(solver.getSearchStats().portfolio_result_arm == -1);
    }
}

TEST_CASE("Parallel: a deterministic portfolio repeats run to run (#801)", "[parallel][tbb]") {
    // The arms advance in lockstep and share only at batch boundaries, in
    // arm order, so a repeat gives the same tree, proving arm and result.
    // Batch branching keeps the probes' pseudocost updates to the boundary
    // too, as every deterministic repeat test needs.
    for (const bool infeasible : {false, true}) {
        CAPTURE(infeasible);
        const auto lp = infeasible ? buildSearchStagnationMip() : buildProofKnapsack(14, 1);
        MipSolver serial;
        serial.setVerbose(false);
        serial.setPresolve(false);
        serial.setCutsEnabled(false);
        serial.load(lp);
        const auto expected = serial.solve();
        REQUIRE(expected.status == (infeasible ? Status::Infeasible : Status::Optimal));
        for (const Int arms : {2, 3}) {
            CAPTURE(arms);
            const auto run = [&] {
                MipSolver solver;
                solver.setVerbose(false);
                solver.setPresolve(false);
                solver.setCutsEnabled(false);
                solver.setNumThreads(4);
                solver.setParallelMode(ParallelMode::Deterministic);
                solver.setDeterministicBatchBranching(true);
                solver.setPortfolioArms(arms);
                solver.load(lp);
                auto result = solver.solve();
                return std::pair{std::move(result), solver.getSearchStats()};
            };
            const auto [first, first_stats] = run();
            const auto [second, second_stats] = run();
            CHECK(first.status == expected.status);
            if (!infeasible) {
                CHECK_THAT(first.objective, WithinAbs(expected.objective, 1e-9));
            }
            CHECK(second.status == first.status);
            CHECK(second.objective == first.objective);
            CHECK(second.nodes == first.nodes);
            CHECK(second.lp_iterations == first.lp_iterations);
            CHECK(second.work_units == first.work_units);
            const Int expected_arms = expectedPortfolioArms(arms, 4);
            CHECK(first_stats.portfolio_arms == expected_arms);
            CHECK(second_stats.portfolio_arms == expected_arms);
            CHECK(second_stats.portfolio_result_arm == first_stats.portfolio_result_arm);
            CHECK(second_stats.portfolio_proved == first_stats.portfolio_proved);
            if (expected_arms > 0) {
                CHECK(first_stats.portfolio_proved);
                CHECK(first_stats.portfolio_result_arm >= 0);
                CHECK(first_stats.portfolio_result_arm < expected_arms);
            }
        }
    }
}

TEST_CASE("Parallel: a deterministic portfolio stops at its node limit (#801)", "[parallel][tbb]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setTreePresolveEnabled(false);
    solver.setSymmetryEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setNumThreads(8);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.setPortfolioArms(2);
    solver.setNodeLimit(7);
    solver.load(buildSearchStagnationMip());
    const auto result = solver.solve();
    CHECK(result.status == Status::NodeLimit);
    // The arms' batches are cut to the limit before they run.
    CHECK(result.nodes == 7);
    CHECK(result.best_bound == 0.0);
    CHECK_FALSE(solver.getSearchStats().portfolio_proved);
    CHECK(solver.getSearchStats().portfolio_arms == expectedPortfolioArms(2, 8));
}

TEST_CASE("Parallel: deterministic tree presolve tightens an all-discrete node",
          "[parallel][tbb][presolve]") {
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

    const auto run = [](const LpProblem& problem, Int threads, bool opt_in,
                        bool tree_presolve = true) {
        MipSolver solver;
        solver.setObjectiveIntegralityEnabled(false);  // It closes the tree the counts need (#999).
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setStrongBranchingEnabled(false);
        solver.setNumThreads(threads);
        solver.setParallelMode(ParallelMode::Deterministic);
        solver.setTreePresolveEnabled(tree_presolve);
        solver.setTreePresolveAutoTuning(false);
        solver.setTreePresolveControls(1, 1, 1);
        solver.setObjectivePropagationEnabled(false);  // It tightens the node first (#770).
        solver.setCutoffProbing(false);
        if (opt_in) {
            solver.setDeterministicTreePresolve(true);
        }
        solver.load(problem);
        const auto result = solver.solve();
        return std::pair{result, solver.getTreePresolveStats()};
    };

    for (const Int threads : {2, 4, 8}) {
        CAPTURE(threads);
        const auto [baseline, baseline_stats] = run(lp, threads, false);
        REQUIRE(baseline.status == Status::Optimal);
        REQUIRE(baseline.objective == 1.0);
        CHECK(baseline_stats.attempts == 0);

        // The down child takes the second binary at 0.5. Row propagation
        // fixes it to 1 and refreshes the bound from 0.75 to 1.5.
        const auto [expected, expected_stats] = run(lp, threads, true);
        REQUIRE(expected.status == Status::Optimal);
        CHECK(expected.objective == baseline.objective);
        CHECK(expected_stats.runs == 1);
        CHECK(expected_stats.activity_tightenings == 1);
        CHECK(expected_stats.lp_resolves == 1);
        CHECK(expected_stats.lp_delta == 0.75);
        for (Int repeat = 0; repeat < 3; ++repeat) {
            const auto [result, stats] = run(lp, threads, true);
            CHECK(result.status == expected.status);
            CHECK(result.objective == expected.objective);
            CHECK(result.nodes == expected.nodes);
            CHECK(result.lp_iterations == expected.lp_iterations);
            CHECK(result.work_units == expected.work_units);
            CHECK(stats.attempts == expected_stats.attempts);
            CHECK(stats.runs == expected_stats.runs);
            CHECK(stats.skipped == expected_stats.skipped);
            CHECK(stats.infeasible == expected_stats.infeasible);
            CHECK(stats.activity_tightenings == expected_stats.activity_tightenings);
            CHECK(stats.reduced_cost_tightenings == expected_stats.reduced_cost_tightenings);
            CHECK(stats.lp_resolves == expected_stats.lp_resolves);
            CHECK(stats.lp_delta == expected_stats.lp_delta);
        }
    }

    const auto [disabled, disabled_stats] = run(lp, 4, true, false);
    REQUIRE(disabled.status == Status::Optimal);
    CHECK(disabled.objective == 1.0);
    CHECK(disabled_stats.attempts == 0);

    lp.col_type[1] = VarType::Continuous;
    const auto [mixed, mixed_stats] = run(lp, 4, true);
    REQUIRE(mixed.status == Status::Optimal);
    CHECK(mixed.objective == 0.75);
    CHECK(mixed_stats.attempts == 0);
}

TEST_CASE("Parallel: deterministic presolve benefit history advances between batches",
          "[parallel][tbb][presolve]") {
    if (std::thread::hardware_concurrency() < 8) {
        SKIP("A batch of eight logical workers is needed to cross the four-run gate");
    }
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setStrongBranchingEnabled(false);
    solver.setNumThreads(8);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.setSearchProfile(SearchProfile::Stable);
    solver.setDeterministicTreePresolve(true);
    solver.setNodeLimit(300);
    solver.load(buildSearchStagnationMip(16));
    REQUIRE(solver.isTreePresolveBinaryLiteProfileActive());

    const auto result = solver.solve();
    REQUIRE(result.status == Status::NodeLimit);
    const auto& stats = solver.getTreePresolveStats();
    // The first eight depth-six nodes can all satisfy the row without fixing
    // any variable. All eight see zero prior runs, even though four unproductive
    // runs are enough to close the binary-lite gate for the following batches.
    CHECK(stats.runs == 8);
    CHECK(stats.activity_tightenings == 0);
    CHECK(stats.lp_resolves == 0);

    solver.setNumThreads(1);
    // Allow the serial search to reach more depth-six nodes after four runs.
    solver.setNodeLimit(2000);
    REQUIRE(solver.solve().status == Status::NodeLimit);
    const auto& serial_stats = solver.getTreePresolveStats();
    CHECK(serial_stats.runs == 4);
    CHECK(serial_stats.activity_tightenings == 0);
}

TEST_CASE("Parallel: deterministic aggressive search updates search controls",
          "[parallel][tbb][search]") {
    auto lp = buildSearchStagnationMip();

    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(4);
    solver.setCutsEnabled(false);
    solver.setPresolve(false);
    solver.setTreePresolveEnabled(false);
    solver.setSearchProfile(SearchProfile::Aggressive);
    solver.setRestartsEnabled(true);
    solver.setRestartControls(8, 2);
    solver.setNodeLimit(300);
    solver.setParallelMode(ParallelMode::Deterministic);
    solver.load(lp);
    const auto result = solver.solve();

    CHECK((result.status == Status::Infeasible || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
    const auto& sstats = solver.getSearchStats();
    CHECK(sstats.policy_switches >= 1);
    CHECK(sstats.restarts >= 1);
    CHECK(sstats.restart_nodes_dropped == 0);
    CHECK(sstats.strong_budget_updates >= 1);
}

TEST_CASE("Parallel: MIPLIB gt2", "[parallel][tbb][miplib]") {
    std::string path = mipx::test::testDataDir() + "/miplib/gt2.mps.gz";
    if (!std::filesystem::exists(path)) {
        SKIP("gt2.mps.gz not found (run download_miplib.sh --small)");
    }

    auto problem = readMps(path);
    REQUIRE(problem.hasIntegers());

    MipSolver solver;
    solver.setVerbose(true);
    solver.setNumThreads(4);
    solver.setNodeLimit(10000);
    solver.setTimeLimit(60.0);
    solver.load(problem);
    auto result = solver.solve();

    // gt2 optimal: 21166.0
    if (result.status == Status::Optimal) {
        CHECK_THAT(result.objective, WithinAbs(21166.0, 1.0));
    }
    CHECK((result.status == Status::Optimal || result.status == Status::NodeLimit ||
           result.status == Status::TimeLimit));
}
#endif
