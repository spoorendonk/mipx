#include "enumerated_models.h"
#include "logged_output.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/presolve.h"
#include "portable_random.h"
#include "root_cut_timeout.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace mipx::test {
struct MipSolverLoadedJumpAccess {
    /// Has the next run of this solve jump from `start`, a point of the model that the
    /// current run has presolved.
    static void jumpInNextRun(MipSolver& solver, std::vector<Real>& start) {
        start.assign(solver.problem_.num_cols, 0.0);
        solver.loaded_jump_point_ = &start;
    }
};
}  // namespace mipx::test

using namespace mipx;
using Catch::Matchers::WithinAbs;
using mipx::test::loggedBy;
using mipx::test::MipSolverLoadedJumpAccess;

namespace {

struct Counts {
    Int restarts = 0;
    Int found_after = 0;     // Solves whose answer was found after a restart.
    Int kept_incumbent = 0;  // Solves whose answer is the first restart's incumbent.
};

/// Solves random models with the restart on against their enumerated optimum.
Counts checkRandomModels(unsigned seed, Int models, Sense sense, Int threads, bool weak_root) {
    std::mt19937 rng(seed);
    Counts counts;
    for (Int k = 0; k < models; ++k) {
        LpProblem lp = randomModel(rng, 4 + k % 5);
        if (sense == Sense::Maximize) {
            lp.sense = sense;
            for (Real& c : lp.obj) {
                c = -c;
            }
        }
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(seed, k, optimum.value_or(kInf));

        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(threads);
        solver.setGapTolerance(0.0);
        solver.setRootRestart(true);
        if (weak_root) {
            // Only the start heuristic's point, so the tree has better ones to find.
            solver.setRootHeuristicThresholds(0, 0);
            solver.setCutsEnabled(false);
        }
        Real best_before = kInf;  // Observed before the first restart.
        Real best_observed = kInf;
        const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string&) {
            CHECK(holds(lp, x, 1e-6));
            best_observed = std::min(best_observed, sign * objectiveOf(lp, x));
            if (solver.getRootRestartStats().restarts == 0) {
                best_before = best_observed;
            }
        });
        solver.load(lp);
        // Twice: the restart must leave the loaded model as it was.
        for (Int repeat = 0; repeat < 2; ++repeat) {
            best_before = kInf;
            best_observed = kInf;
            const MipResult result = solver.solve();
            if (!optimum) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            CHECK_THAT(result.best_bound, WithinAbs(*optimum, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, kObjTol));
            CHECK_THAT(sign * best_observed, WithinAbs(*optimum, kObjTol));
            const auto& stats = solver.getRootRestartStats();
            CHECK(stats.columns_fixed >= stats.restarts);
            counts.restarts += stats.restarts;
            CHECK(stats.restarts <= 1);
            if (stats.restarts > 0) {
                ++(best_observed < best_before - kObjTol ? counts.found_after
                                                         : counts.kept_incumbent);
            }
        }
    }
    return counts;
}

/// randomModel() with continuous columns that help to cover its rows, under
/// packing rows of their own.
LpProblem mixedModel(std::mt19937& rng, Index rows) {
    constexpr Index kContinuous = 5;
    LpProblem lp = randomModel(rng, rows);
    const Index first = lp.num_cols;
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index p = 0; p < row.size(); ++p) {
            entries.push_back({i, row.indices[p], row.values[p]});
        }
        for (Index j = 0; i + 1 < lp.num_rows && j < kContinuous; ++j) {
            if (lp.row_lower[i] > -kInf && test::drawUnit(rng) < 0.6) {
                entries.push_back({i, first + j, static_cast<Real>(test::drawInt(rng, 1, 9))});
            }
        }
    }
    for (Index i = 0; i < 3; ++i) {
        for (Index j = 0; j < kContinuous; ++j) {
            entries.push_back(
                {lp.num_rows, first + j, static_cast<Real>(test::drawInt(rng, 1, 9))});
        }
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(9.0);
        ++lp.num_rows;
    }
    for (Index j = 0; j < kContinuous; ++j) {
        lp.obj.push_back(test::drawInt(rng, 1, 40));
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(2.0);
        lp.col_type.push_back(VarType::Continuous);
    }
    lp.num_cols += kContinuous;
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

/// The optimum of a wideModel(), without any root restart.
Real referenceOptimum(const LpProblem& lp) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setGapTolerance(0.0);
    solver.setRootRestart(false);
    solver.load(lp);
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    return result.objective;
}

/// The last line that starts with `label` gives the objective of `result`.
void checkLoggedObjective(const std::string& log, const std::string& label,
                          const MipResult& result) {
    const std::size_t at = log.rfind("\n" + label);
    REQUIRE(at != std::string::npos);
    CHECK_THAT(std::strtod(log.c_str() + at + 1 + label.size(), nullptr),
               WithinAbs(result.objective, 1e-6));
}

/// The last "(gap x%)" of `log` is the gap of `result`, to the digits printed.
void checkLastLoggedGap(const std::string& log, const MipResult& result) {
    const std::size_t at = log.rfind("(gap ");
    REQUIRE(at != std::string::npos);
    CHECK_THAT(std::strtod(log.c_str() + at + 5, nullptr),
               WithinAbs(100.0 * result.gap, 0.005 + 1e-9));
}

}  // namespace

TEST_CASE("Root restart: optima match enumeration", "[rootrestart]") {
    const Counts counts = checkRandomModels(764, 150, Sense::Minimize, 1, false);
    CHECK(counts.restarts > 0);
    CHECK(counts.kept_incumbent > 0);
}

TEST_CASE("Root restart: a point found after it maps back through both presolves",
          "[rootrestart]") {
    const Counts counts = checkRandomModels(765, 150, Sense::Minimize, 1, true);
    CHECK(counts.found_after > 0);
    CHECK(counts.kept_incumbent > 0);
}

TEST_CASE("Root restart: maximization", "[rootrestart]") {
    const Counts counts = checkRandomModels(771, 100, Sense::Maximize, 1, true);
    CHECK(counts.found_after > 0);
}

TEST_CASE("Root restart: parallel tree", "[rootrestart]") {
    const Counts counts = checkRandomModels(767, 60, Sense::Minimize, 3, true);
    CHECK(counts.restarts > 0);
}

TEST_CASE("Root restart: on by default, not when switched off or without presolve",
          "[rootrestart]") {
    std::mt19937 rng(765);
    Int by_default = 0;
    for (Int k = 0; k < 40; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        for (const int variant : {0, 1, 2}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setRootHeuristicThresholds(0, 0);
            solver.setCutsEnabled(false);
            if (variant == 1) {
                solver.setRootRestart(false);
            } else if (variant == 2) {
                solver.setPresolve(false);
            }
            solver.load(lp);
            solver.solve();
            if (variant == 0) {
                by_default += solver.getRootRestartStats().restarts;
            } else {
                CHECK(solver.getRootRestartStats().restarts == 0);
            }
        }
    }
    CHECK(by_default > 0);
}

TEST_CASE("Root restart: a node limit counts the first root", "[rootrestart]") {
    std::mt19937 rng(765);
    constexpr Int kNodeLimit = 3;
    Int restarted = 0;
    Int stopped = 0;
    for (Int k = 0; k < 60; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        CAPTURE(k, *optimum);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutsEnabled(false);
        solver.setRootRestart(true);
        solver.setNodeLimit(kNodeLimit);
        solver.load(lp);
        const MipResult result = solver.solve();
        if (solver.getRootRestartStats().restarts == 0) {
            continue;
        }
        ++restarted;
        // The incumbent the restart started from is never lost.
        REQUIRE(holds(lp, result.solution, 1e-6));
        CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(result.objective, 1e-6));
        CHECK(result.nodes >= 1);
        CHECK(result.nodes <= kNodeLimit);
        if (result.status == Status::NodeLimit) {
            ++stopped;
            CHECK(result.nodes == kNodeLimit);
        }
        CHECK(result.best_bound <= *optimum + kObjTol);
        CHECK(result.objective >= *optimum - kObjTol);
    }
    CHECK(restarted > 0);
    CHECK(stopped > 0);
}

TEST_CASE("Root restart: LocalMIP does not run after it", "[rootrestart]") {
    std::mt19937 rng(1083);
    Int restarted = 0;
    for (Int k = 0; k < 400 && restarted < 5; ++k) {
        const LpProblem lp = randomModel(rng, 6 + k % 6);
        CAPTURE(k);
        MipSolver solver;
        solver.setVerbose(true);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutsEnabled(false);
        solver.setRootRestart(true);
        solver.load(lp);
        const std::string log = loggedBy([&] { (void)solver.solve(); });
        // The first run's jump has a point, so LocalMIP has no reason to run in it.
        const auto jump = log.find("Pre-root feasibility jump:");
        if (solver.getRootRestartStats().restarts == 0 || jump == std::string::npos ||
            !log.substr(jump, log.find('\n', jump) - jump).contains("stop=feasible")) {
            continue;
        }
        ++restarted;
        INFO(log);
        CHECK_FALSE(log.contains("Pre-root LocalMIP:"));
    }
    CHECK(restarted > 0);
}

TEST_CASE("Root restart: a limit in the second root LP leaves the first root's gap in the log",
          "[rootrestart]") {
    // The observer sleeps past the limit on a point found between the restart
    // and its root LP, so that the run ends there, with no bound of its own.
    std::mt19937 rng(929);
    Int stopped = 0;
    for (Int k = 0; k < 400 && stopped < 2; ++k) {
        const LpProblem lp = randomModel(rng, 6 + k % 6);
        CAPTURE(k);
        MipSolver solver;
        solver.setVerbose(true);
        solver.setGapTolerance(0.0);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutsEnabled(false);
        solver.setRootRestart(true);
        constexpr double kLimit = 0.5;
        solver.setTimeLimit(kLimit);
        std::vector<Real> start;
        solver.setIncumbentObserver([&](const std::vector<Real>&, const std::string&) {
            if (solver.getRootRestartStats().restarts > 0) {
                std::this_thread::sleep_for(std::chrono::duration<double>(1.1 * kLimit));
            } else {
                // Else a restarted run looks for no point before its root LP.
                MipSolverLoadedJumpAccess::jumpInNextRun(solver, start);
            }
        });
        solver.load(lp);
        MipResult result;
        const std::string log = loggedBy([&] { result = solver.solve(); });
        if (!log.contains("Time limit reached in the root LP.")) {
            continue;
        }
        ++stopped;
        INFO(log);
        REQUIRE(solver.getRootRestartStats().restarts > 0);
        REQUIRE(result.status == Status::TimeLimit);
        REQUIRE(std::isfinite(result.gap));
        checkLastLoggedGap(log, result);
    }
    CHECK(stopped > 0);
}

TEST_CASE("Root restart: the last gap in the log is the one returned", "[rootrestart]") {
    // The run after the restart logs its own gap first, which is weaker where
    // the first root had the better bound.
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        for (const bool node_limit : {true, false}) {
            CAPTURE(sense == Sense::Maximize, node_limit);
            // Only about one wide model in 240 stops on the gap with the first
            // root's bound the better one: hence the seed, which has two in its
            // first 90, and the room for more on a platform that loses them.
            std::mt19937 rng(node_limit ? 930 : 933);
            const Int models = node_limit ? 300 : 1200;
            Int logged_again = 0;
            for (Int k = 0; k < models && (node_limit || logged_again < 1); ++k) {
                LpProblem lp = node_limit ? randomModel(rng, 6 + k % 6) : wideModel(rng);
                if (sense == Sense::Maximize) {
                    lp.sense = sense;
                    for (Real& c : lp.obj) {
                        c = -c;
                    }
                }
                CAPTURE(k);
                MipSolver solver;
                solver.setVerbose(true);
                solver.setRootHeuristicThresholds(0, 0);
                // A jump that goes on for the objective leaves no gap to log twice.
                solver.setPreRootFeasibilityJumpObjectiveWork(0);
                solver.setRootRestart(true);
                if (node_limit) {
                    solver.setGapTolerance(0.0);
                    solver.setNodeLimit(2);
                } else {
                    solver.setGapTolerance(0.01 * (1 + k % 8));
                    // Rounded to the objective's step the two bounds are the same (#1008).
                    solver.setObjectiveIntegralityEnabled(false);
                    // With plunging the sub-MIPs leave no gap to log twice (#947).
                    solver.setSubMipPlungeDepth(0);
                }
                solver.load(lp);
                MipResult result;
                const std::string log = loggedBy([&] { result = solver.solve(); });
                if (solver.getRootRestartStats().restarts == 0) {
                    continue;
                }
                INFO(log);
                const bool again = log.find("(gap ") != log.rfind("(gap ");
                if (result.status == Status::NodeLimit || result.gap_limit_reached) {
                    checkLastLoggedGap(log, result);
                    checkLoggedObjective(
                        log,
                        result.gap_limit_reached ? "Gap-limited: " : "Best solution: ", result);
                    logged_again += again ? 1 : 0;
                }
            }
            CHECK(logged_again > 0);
        }
    }
}

TEST_CASE("Root restart: the first root's bound closes a gap that dropped nodes leave open",
          "[rootrestart][issue1008]") {
    // Nodes of the tree after the restart are dropped at the iteration limit,
    // so it can run out with a point and the gap open. Where the first root's
    // bound closes that gap, the result is Optimal and not such a tree's Error.
    // At a fixed tolerance hardly one model in 5000 is such a case. So each gap
    // left open is solved for again at a tolerance just above it, which the
    // tree misses where its own bound is the weaker one: about one model in 750
    // then, hence the room for more on a platform that loses the first ones.
    std::mt19937 rng(1);
    Int closed = 0;
    Int open = 0;
    for (Int k = 0; k < 12000 && closed < 2; ++k) {
        const LpProblem lp = randomModel(rng, 6 + (k % 6));
        Real tolerance = 0.0;
        for (const bool again : {false, true}) {
            CAPTURE(k, again, tolerance);
            MipSolver solver;
            solver.setVerbose(true);
            solver.setGapTolerance(tolerance);
            solver.setRootRestart(true);
            solver.setRestartCuts(false);  // The second root's bound is weaker.
            // It prunes the children before their LPs, so none is dropped (#233).
            solver.setObjectivePropagationEnabled(false);
            // Rounded to the objective's step the two bounds are often the same.
            solver.setObjectiveIntegralityEnabled(false);
            solver.setNodeLpIterationLimit(1 + (k % 4));
            solver.setRootHeuristicThresholds(0, 0);
            solver.load(lp);
            MipResult result;
            const std::string log = loggedBy([&] { result = solver.solve(); });
            if (result.solution.empty() || solver.getRootRestartStats().restarts == 0 ||
                solver.getLpStats().nodes_dropped_no_verdict == 0) {
                break;
            }
            const bool within = result.gap < std::max(tolerance, 1e-9);
            CHECK((result.status == Status::Optimal) == within);
            CHECK(result.gap_limit_reached == (within && result.gap > 1e-9));
            CHECK(result.best_bound <= referenceOptimum(lp) + kObjTol);
            if (within) {
                // The tree's own closing line has the gap open.
                closed += log.find("\nBest solution: ") != std::string::npos ? 1 : 0;
                break;
            }
            ++open;
            tolerance = 1.001 * result.gap + 1e-6;
        }
    }
    CAPTURE(closed, open);
    CHECK(closed > 0);
    CHECK(open > 0);
}

TEST_CASE("Root restart: mixed-integer models, and an LP left after it", "[rootrestart]") {
    std::mt19937 rng(768);
    Int restarted = 0;
    Int lp_points = 0;
    for (Int k = 0; k < 400; ++k) {
        const LpProblem lp = mixedModel(rng, 4 + k % 5);
        CAPTURE(k);

        MipResult results[2];
        Real best_observed = kInf;
        for (const bool restart : {false, true}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setGapTolerance(0.0);
            solver.setRootHeuristicThresholds(0, 0);
            solver.setCutsEnabled(false);
            solver.setRootRestart(restart);
            if (restart) {
                solver.setIncumbentObserver(
                    [&](const std::vector<Real>& x, const std::string& source) {
                        best_observed = std::min(best_observed, objectiveOf(lp, x));
                        lp_points += source == "presolve_lp" ? 1 : 0;
                    });
            }
            solver.load(lp);
            results[restart] = solver.solve();
            restarted += solver.getRootRestartStats().restarts > 0 ? 1 : 0;
        }
        REQUIRE(results[1].status == results[0].status);
        if (results[0].status != Status::Optimal) {
            continue;
        }
        CHECK_THAT(results[1].objective, WithinAbs(results[0].objective, kObjTol));
        CHECK_THAT(results[1].best_bound, WithinAbs(results[0].objective, kObjTol));
        CHECK_THAT(objectiveOf(lp, results[1].solution), WithinAbs(results[0].objective, kObjTol));
        if (best_observed < kInf) {
            CHECK_THAT(best_observed, WithinAbs(results[0].objective, kObjTol));
        }
    }
    CHECK(restarted > 0);
    CHECK(lp_points > 0);
}

TEST_CASE("Root restart: the first root's cuts carry over", "[rootrestart]") {
    std::mt19937 rng(958);
    Int offered = 0;
    Int carried = 0;
    for (Int k = 0; k < 400; ++k) {
        const bool mixed = k % 2 == 0;
        LpProblem lp = mixed ? mixedModel(rng, 4 + k % 5) : randomModel(rng, 6 + k % 6);
        const Int threads = k % 10 == 9 ? 3 : 1;
        CAPTURE(k, threads);
        MipResult results[2];
        for (const bool keep : {false, true}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(threads);
            solver.setGapTolerance(0.0);
            solver.setRootRestart(keep);
            if (!keep) {
                solver.setRestartCuts(false);  // on by default (#960)
            }
            solver.setEarlyRootRestart(k % 4 == 0);
            solver.load(lp);
            results[keep] = solver.solve();
            const auto& stats = solver.getRootRestartStats();
            CHECK(stats.cuts_carried <= stats.cuts_offered);
            offered += stats.cuts_offered;
            carried += stats.cuts_carried;
        }
        REQUIRE(results[1].status == results[0].status);
        if (results[0].status != Status::Optimal) {
            continue;
        }
        CHECK_THAT(results[1].objective, WithinAbs(results[0].objective, kObjTol));
        CHECK_THAT(results[1].best_bound, WithinAbs(results[0].objective, kObjTol));
        CHECK_THAT(objectiveOf(lp, results[1].solution), WithinAbs(results[0].objective, kObjTol));
        CHECK(pointHoldsModel(lp, results[1].solution));
    }
    CHECK(offered > 0);
    CHECK(carried > 0);
}

// #1212: the time runs out in the LP re-solve after the carried cuts. The bound
// is then the one the restarted root had before them.
TEST_CASE("Root restart: a time limit in the carried cuts' solve keeps the bound before it",
          "[rootrestart][time_limit]") {
    std::mt19937 rng(958);
    Int stopped = 0;
    for (Int k = 0; k < 400; ++k) {
        LpProblem lp = k % 2 == 0 ? mixedModel(rng, 4 + k % 5) : randomModel(rng, 6 + k % 6);
        CAPTURE(k);
        MipResult results[2];
        std::optional<Real> bounds[2];
        Int timed_out = 0;
        for (const bool stop : {false, true}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setRootRestart(true);
            solver.setEarlyRootRestart(k % 4 == 0);
            solver.setConflictBenchStats(true);
            if (stop) {
                test::MipSolverRootCutTimeoutAccess::atCarriedCuts(solver);
            } else {
                solver.setRestartCuts(false);
            }
            solver.load(lp);
            results[stop] = solver.solve();
            bounds[stop] = solver.getConflictStats().root_bound_before_tree;
            timed_out = solver.getCutStats().root_back_outs_timed_out;
        }
        if (timed_out == 0) {
            continue;
        }
        ++stopped;
        REQUIRE(results[0].status == Status::Optimal);
        const Real sign = lp.sense == Sense::Maximize ? -1.0 : 1.0;
        CHECK(sign * results[1].best_bound <= sign * results[0].objective + kObjTol);
        REQUIRE(bounds[0].has_value());
        REQUIRE(bounds[1].has_value());
        CHECK_THAT(*bounds[1], WithinAbs(*bounds[0], kObjTol));
    }
    CHECK(stopped > 0);
}

TEST_CASE("Early root restart: answers below a cutoff match enumeration", "[rootrestart]") {
    Int before_cuts = 0;
    Int proved_none = 0;
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        std::mt19937 rng(918);
        for (Int k = 0; k < 150; ++k) {
            LpProblem lp = randomModel(rng, 4 + k % 5);
            const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
            if (sense == Sense::Maximize) {
                lp.sense = sense;
                for (Real& c : lp.obj) {
                    c = -c;
                }
            }
            const std::optional<Real> optimum = enumerateOptimum(lp);
            if (!optimum) {
                continue;
            }
            // The optimum beats the first two cutoffs and not the third.
            for (const Real margin : {3.0, 0.5, 0.0}) {
                CAPTURE(k, sign, *optimum, margin);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setGapTolerance(0.0);
                solver.setEarlyRootRestart(true);
                solver.setObjectiveCutoff(*optimum + sign * margin);
                solver.load(lp);
                const MipResult result = solver.solve();
                before_cuts += solver.getRootRestartStats().before_cuts;
                CHECK(solver.getRootRestartStats().restarts <= 1);
                if (margin == 0.0) {
                    CHECK(result.status == Status::Infeasible);
                    CHECK(result.solution.empty());
                    ++proved_none;
                    continue;
                }
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
                REQUIRE(holds(lp, result.solution, 1e-6));
                CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, kObjTol));
            }
        }
    }
    CHECK(before_cuts > 0);
    CHECK(proved_none > 0);
}

TEST_CASE("Early root restart: an incumbent of the run's own", "[rootrestart]") {
    std::mt19937 rng(919);
    Int before_cuts = 0;
    for (Int k = 0; k < 300; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(k, optimum.value_or(kInf));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setGapTolerance(0.0);
        solver.setEarlyRootRestart(true);
        solver.load(lp);
        const MipResult result = solver.solve();
        before_cuts += solver.getRootRestartStats().before_cuts;
        CHECK(solver.getRootRestartStats().restarts <= 1);
        if (!optimum) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        CHECK_THAT(result.best_bound, WithinAbs(*optimum, kObjTol));
        REQUIRE(holds(lp, result.solution, 1e-6));
        CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, kObjTol));
    }
    CHECK(before_cuts > 0);
}

TEST_CASE("Early root restart: too few fixings leave the run as it was", "[rootrestart]") {
    std::mt19937 rng(921);
    Int undone = 0;
    for (Int k = 0; k < 15; ++k) {
        const LpProblem lp = wideModel(rng);
        const Real optimum = referenceOptimum(lp);
        for (const Real margin : {2.0, 6.0, 12.0, 20.0}) {
            CAPTURE(k, optimum, margin);
            MipResult results[2];
            MipRootRestartStats stats;
            Int cuts[2] = {0, 0};
            // The early pass may end the run, with nothing undone. A later
            // probing pass that ends it sets the same flag and is skipped too.
            bool probing_ended = false;
            for (const bool early : {false, true}) {
                MipSolver solver;
                solver.setVerbose(false);
                solver.setGapTolerance(0.0);
                solver.setObjectiveCutoff(optimum + margin);
                solver.setEarlyRootRestart(early);
                solver.load(lp);
                results[early] = solver.solve();
                cuts[early] = solver.getCutStats().root_cuts_added;
                stats = solver.getRootRestartStats();
                probing_ended = solver.getCutoffProbingStats().incumbent_optimal;
            }
            // A restart after the cuts is the same in both runs, so it stays in.
            if (probing_ended || stats.before_cuts > 0 || stats.columns_fixed_before_cuts == 0) {
                continue;
            }
            ++undone;
            CHECK(results[1].status == results[0].status);
            CHECK(results[1].objective == results[0].objective);
            CHECK(results[1].best_bound == results[0].best_bound);
            CHECK(results[1].nodes == results[0].nodes);
            CHECK(results[1].lp_iterations == results[0].lp_iterations);
            CHECK(cuts[1] == cuts[0]);
        }
    }
    CHECK(undone > 0);
}

TEST_CASE("Early root restart: off by default and with the root restart off", "[rootrestart]") {
    std::mt19937 rng(918);
    for (Int k = 0; k < 60; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        for (const bool by_default : {true, false}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setObjectiveCutoff(*optimum + 0.5);
            if (!by_default) {
                solver.setEarlyRootRestart(true);
                solver.setRootRestart(false);
            }
            solver.load(lp);
            solver.solve();
            CHECK(solver.getRootRestartStats().before_cuts == 0);
        }
    }
}
