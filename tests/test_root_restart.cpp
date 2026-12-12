#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

constexpr Index kBinaries = 12;
// The costs are integers, and the incumbent gate lets a point be 1e-6 off.
constexpr Real kObjTol = 1e-3;

/// Covering and packing rows over binaries, with one integer column in
/// [0, 3] and one that a singleton row fixes, so that the first presolve
/// removes a column too and both postsolves have work to do.
LpProblem randomModel(std::mt19937& rng, Index rows) {
    std::uniform_int_distribution<int> cost(1, 40);
    std::uniform_int_distribution<int> coefficient(1, 9);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    const Index n = kBinaries + 2;
    LpProblem lp;
    lp.num_cols = n;
    lp.num_rows = rows + 1;
    lp.obj_offset = 7.0;
    for (Index j = 0; j < n; ++j) {
        lp.obj.push_back((unit(rng) < 0.2 ? -1.0 : 1.0) * cost(rng));
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.col_type[kBinaries] = VarType::Integer;
    lp.col_upper[kBinaries] = 3.0;
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < n; ++j) {
            if (unit(rng) < 0.5) {
                const Real a = coefficient(rng);
                entries.push_back({i, j, a});
                sum += a;
            }
        }
        const bool cover = unit(rng) < 0.7;
        lp.row_lower.push_back(cover ? std::floor(0.5 * sum) : -kInf);
        lp.row_upper.push_back(cover ? kInf : std::ceil(0.6 * sum));
    }
    entries.push_back({rows, n - 1, 1.0});
    lp.row_lower.push_back(1.0);
    lp.row_upper.push_back(1.0);
    lp.matrix = SparseMatrix(lp.num_rows, n, std::move(entries));
    return lp;
}

Real objectiveOf(const LpProblem& lp, const std::vector<Real>& x) {
    return std::inner_product(x.begin(), x.end(), lp.obj.begin(), lp.obj_offset);
}

bool holds(const LpProblem& lp, const std::vector<Real>& x, Real tol) {
    if (static_cast<Index>(x.size()) != lp.num_cols) {
        return false;
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (x[j] < lp.col_lower[j] - tol || x[j] > lp.col_upper[j] + tol ||
            std::abs(x[j] - std::round(x[j])) > tol) {
            return false;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        if (activity < lp.row_lower[i] - tol || activity > lp.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

/// The optimum of a randomModel() by enumeration, in its own sense.
std::optional<Real> enumerateOptimum(const LpProblem& lp) {
    std::optional<Real> best;
    std::vector<Real> x(lp.num_cols);
    for (unsigned code = 0; code < (4U << kBinaries); ++code) {
        for (Index j = 0; j < kBinaries; ++j) {
            x[j] = (code >> j) & 1U;
        }
        x[kBinaries] = code >> kBinaries;
        x[kBinaries + 1] = 1.0;
        if (!holds(lp, x, 0.0)) {
            continue;
        }
        const Real objective = objectiveOf(lp, x);
        if (!best || (lp.sense == Sense::Minimize ? objective < *best : objective > *best)) {
            best = objective;
        }
    }
    return best;
}

struct Counts {
    Int restarts = 0;
    Int repeated = 0;        // Solves with more than one restart.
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
            counts.repeated += stats.restarts > 1 ? 1 : 0;
            if (stats.restarts > 0) {
                ++(best_observed < best_before - kObjTol ? counts.found_after
                                                         : counts.kept_incumbent);
            }
        }
    }
    return counts;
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
    CHECK(counts.repeated > 0);
}

TEST_CASE("Root restart: maximization", "[rootrestart]") {
    const Counts counts = checkRandomModels(766, 100, Sense::Maximize, 1, true);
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

TEST_CASE("Root restart: mixed-integer models, and an LP left after it", "[rootrestart]") {
    std::mt19937 rng(768);
    std::uniform_int_distribution<int> cost(1, 40);
    std::uniform_int_distribution<int> coefficient(1, 9);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    constexpr Index kContinuous = 5;
    Int restarted = 0;
    Int lp_points = 0;
    for (Int k = 0; k < 400; ++k) {
        // randomModel() with continuous columns that help to cover its rows,
        // under packing rows of their own.
        LpProblem lp = randomModel(rng, 4 + k % 5);
        const Index first = lp.num_cols;
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            for (Index p = 0; p < row.size(); ++p) {
                entries.push_back({i, row.indices[p], row.values[p]});
            }
            for (Index j = 0; i + 1 < lp.num_rows && j < kContinuous; ++j) {
                if (lp.row_lower[i] > -kInf && unit(rng) < 0.6) {
                    entries.push_back({i, first + j, static_cast<Real>(coefficient(rng))});
                }
            }
        }
        for (Index i = 0; i < 3; ++i) {
            for (Index j = 0; j < kContinuous; ++j) {
                entries.push_back({lp.num_rows, first + j, static_cast<Real>(coefficient(rng))});
            }
            lp.row_lower.push_back(-kInf);
            lp.row_upper.push_back(9.0);
            ++lp.num_rows;
        }
        for (Index j = 0; j < kContinuous; ++j) {
            lp.obj.push_back(cost(rng));
            lp.col_lower.push_back(0.0);
            lp.col_upper.push_back(2.0);
            lp.col_type.push_back(VarType::Continuous);
        }
        lp.num_cols += kContinuous;
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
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
