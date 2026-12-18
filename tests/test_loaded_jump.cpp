#include "enumerated_models.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <optional>
#include <random>
#include <string>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

const std::string kLoadedJump = "loaded_feasibility_jump";

LpProblem randomModelIn(std::mt19937& rng, Index rows, Sense sense) {
    LpProblem lp = randomModel(rng, rows);
    if (sense == Sense::Maximize) {
        lp.sense = sense;
        for (Real& c : lp.obj) {
            c = -c;
        }
    }
    return lp;
}

struct Counts {
    Int kept = 0;    // Solves whose answer is the loaded jump's point.
    Int beaten = 0;  // Solves that found a better one.
};

/// Solves random models with the loaded jump on against their enumerated optimum.
Counts checkRandomModels(unsigned seed, Int models, Sense sense, Int threads, bool weak_root) {
    std::mt19937 rng(seed);
    Counts counts;
    const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
    for (Int k = 0; k < models; ++k) {
        const LpProblem lp = randomModelIn(rng, 4 + k % 5, sense);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        CAPTURE(seed, k, optimum.value_or(kInf));

        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(threads);
        solver.setGapTolerance(0.0);
        solver.setFeasibilityJumpBeforePresolve(true);
        if (weak_root) {
            solver.setRootHeuristicThresholds(0, 0);
            solver.setCutsEnabled(false);
        }
        bool jumped = false;
        Real jump_objective = kInf;
        Real best_observed = kInf;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
            CHECK(holds(lp, x, 1e-6));
            const Real objective = sign * objectiveOf(lp, x);
            if (source == kLoadedJump) {
                CHECK(best_observed == kInf);
                jumped = true;
                jump_objective = objective;
            } else if (jumped) {
                CHECK(objective < jump_objective);
            }
            best_observed = std::min(best_observed, objective);
        });
        solver.load(lp);
        // Twice: the jump and its cutoff must leave the loaded model as it was.
        for (Int repeat = 0; repeat < 2; ++repeat) {
            jumped = false;
            jump_objective = kInf;
            best_observed = kInf;
            const MipResult result = solver.solve();
            if (!optimum) {
                CHECK(result.status == Status::Infeasible);
                CHECK(result.solution.empty());
                CHECK_FALSE(jumped);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
            CHECK_THAT(result.best_bound, WithinAbs(*optimum, kObjTol));
            REQUIRE(holds(lp, result.solution, 1e-6));
            CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(*optimum, kObjTol));
            CHECK_THAT(sign * best_observed, WithinAbs(*optimum, kObjTol));
            if (jumped) {
                ++(best_observed < jump_objective - kObjTol ? counts.beaten : counts.kept);
            }
        }
    }
    return counts;
}

}  // namespace

TEST_CASE("Loaded jump: optima match enumeration", "[loadedjump]") {
    for (const bool weak_root : {false, true}) {
        const Counts counts = checkRandomModels(897, 150, Sense::Minimize, 1, weak_root);
        CHECK(counts.kept > 0);
        CHECK(counts.beaten > 0);
    }
}

TEST_CASE("Loaded jump: maximization", "[loadedjump]") {
    const Counts counts = checkRandomModels(899, 150, Sense::Maximize, 1, true);
    CHECK(counts.kept > 0);
    CHECK(counts.beaten > 0);
}

TEST_CASE("Loaded jump: parallel tree", "[loadedjump]") {
    const Counts counts = checkRandomModels(899, 60, Sense::Minimize, 3, true);
    CHECK(counts.beaten > 0);
}

TEST_CASE("Loaded jump: off by default, and without presolve", "[loadedjump]") {
    std::mt19937 rng(897);
    Int seen[3] = {};
    for (Int k = 0; k < 20; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        for (const int variant : {0, 1, 2}) {
            MipSolver solver;
            solver.setVerbose(false);
            if (variant != 0) {
                solver.setFeasibilityJumpBeforePresolve(true);
            }
            solver.setPresolve(variant != 1);
            solver.setIncumbentObserver([&](const std::vector<Real>&, const std::string& source) {
                seen[variant] += source == kLoadedJump ? 1 : 0;
            });
            solver.load(lp);
            solver.solve();
        }
    }
    CHECK(seen[0] == 0);
    CHECK(seen[1] == 0);
    CHECK(seen[2] > 0);
}

TEST_CASE("Loaded jump: a caller's cutoff still holds", "[loadedjump]") {
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
        std::mt19937 rng(900);
        Int above_cutoff = 0;  // Solves whose loaded jump missed the cutoff.
        Int below_cutoff = 0;
        for (Int k = 0; k < 60; ++k) {
            const LpProblem lp = randomModelIn(rng, 4 + k % 5, sense);
            const std::optional<Real> optimum = enumerateOptimum(lp);
            if (!optimum) {
                continue;
            }
            // The costs are integers: 0 leaves nothing better, 1 only the optimum.
            for (const Real slack : {0.0, 1.0, 200.0}) {
                CAPTURE(k, *optimum, slack);
                MipSolver solver;
                solver.setVerbose(false);
                solver.setGapTolerance(0.0);
                solver.setFeasibilityJumpBeforePresolve(true);
                const Real cutoff = *optimum + sign * slack;
                solver.setObjectiveCutoff(cutoff);
                bool jumped = false;
                solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& s) {
                    if (s == kLoadedJump) {
                        jumped = true;
                        CHECK(sign * objectiveOf(lp, x) < sign * cutoff);
                    }
                });
                solver.load(lp);
                const MipResult result = solver.solve();
                ++(jumped ? below_cutoff : above_cutoff);
                if (slack == 0.0) {
                    CHECK(result.status == Status::Infeasible);
                    CHECK(result.solution.empty());
                    CHECK_FALSE(jumped);
                    continue;
                }
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
                REQUIRE(holds(lp, result.solution, 1e-6));
            }
        }
        CHECK(above_cutoff > 0);
        CHECK(below_cutoff > 0);
    }
}

TEST_CASE("Loaded jump: a node limit keeps its point", "[loadedjump]") {
    std::mt19937 rng(901);
    Int stopped = 0;
    for (Int k = 0; k < 80; ++k) {
        const LpProblem lp = randomModel(rng, 4 + k % 5);
        const std::optional<Real> optimum = enumerateOptimum(lp);
        if (!optimum) {
            continue;
        }
        CAPTURE(k, *optimum);
        MipSolver solver;
        solver.setVerbose(false);
        solver.setGapTolerance(0.0);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutsEnabled(false);
        solver.setRootRestart(false);
        solver.setNodeLimit(1);
        solver.setFeasibilityJumpBeforePresolve(true);
        Real best_observed = kInf;
        bool jumped = false;
        solver.setIncumbentObserver([&](const std::vector<Real>& x, const std::string& source) {
            jumped = jumped || source == kLoadedJump;
            best_observed = std::min(best_observed, objectiveOf(lp, x));
        });
        solver.load(lp);
        const MipResult result = solver.solve();
        if (!jumped) {
            continue;
        }
        REQUIRE(holds(lp, result.solution, 1e-6));
        CHECK_THAT(objectiveOf(lp, result.solution), WithinAbs(result.objective, 1e-6));
        CHECK(result.objective <= best_observed + 1e-6);
        CHECK(result.best_bound <= *optimum + kObjTol);
        CHECK(result.best_bound <= result.objective);
        if (result.status == Status::NodeLimit) {
            ++stopped;
        } else {
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(*optimum, kObjTol));
        }
    }
    CHECK(stopped > 0);
}
