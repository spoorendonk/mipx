#include "enumerated_models.h"
#include "mipx/cutoff_probing.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/objective_integrality.h"
#include "mipx/objective_propagator.h"
#include "portable_random.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <numeric>
#include <random>
#include <utility>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace mipx::test {
struct MipSolverCutoffProbingAccess {
    static const LpProblem& problem(const MipSolver& solver) { return solver.problem_; }
    /// One pass on `lp`, which holds the root LP's optimum; true if it
    /// reports the root unchanged.
    static bool passLeavesRootUnchanged(MipSolver& solver, DualSimplexSolver& lp, Real incumbent,
                                        Real& bound, std::vector<Real>& primals,
                                        std::vector<BasisStatus>& basis,
                                        std::vector<Real>& reduced_costs) {
        double work = 0.0;
        return solver.runRootCutoffProbing(lp, incumbent, {bound, primals, basis, reduced_costs},
                                           work) == MipSolver::CutoffProbingOutcome::Unchanged;
    }
    /// The fixings ahead of the root cuts (#918) on `lp`, which holds the root
    /// LP's optimum; true if they were too few for a restart.
    static bool tooFewFixedBeforeCuts(MipSolver& solver, const DualSimplexSolver& lp,
                                      Real incumbent) {
        double work = 0.0;
        const auto primals = lp.getPrimalValues();
        const auto reduced_costs = lp.getReducedCosts();
        return solver.fixBeforeCuts(incumbent, {lp.getObjective(), primals, reduced_costs}, work) ==
               MipSolver::EarlyFixingOutcome::TooFew;
    }
};
}  // namespace mipx::test

namespace {

LpProblem binaryModel(std::vector<Real> obj, std::vector<Real> row_lower,
                      std::vector<Real> row_upper, std::vector<Triplet> entries) {
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.num_rows = static_cast<Index>(row_lower.size());
    lp.obj = std::move(obj);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

std::vector<Index> allColumns(const LpProblem& lp) {
    std::vector<Index> columns(lp.num_cols);
    std::iota(columns.begin(), columns.end(), 0);
    return columns;
}

/// Covering and packing rows over binaries and one integer column in [0, 3].
/// Costs are halves or, when `fractional`, anything.
LpProblem randomModel(std::mt19937& rng, Index binaries, Index rows, bool fractional) {
    const Index n = binaries + 1;
    std::vector<Real> obj;
    for (Index j = 0; j < n; ++j) {
        const Real scale = test::drawUnit(rng) < 0.2 ? -0.5 : 0.5;
        const Real cost = scale * test::drawInt(rng, 1, 12);
        obj.push_back(cost + (fractional ? test::drawUnit(rng) : 0.0));
    }
    std::vector<Triplet> entries;
    std::vector<Real> lower;
    std::vector<Real> upper;
    for (Index i = 0; i < rows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < n; ++j) {
            if (test::drawUnit(rng) < 0.4) {
                const Real a = test::drawInt(rng, 1, 5);
                entries.push_back({i, j, a});
                sum += a;
            }
        }
        const bool cover = test::drawUnit(rng) < 0.7;
        lower.push_back(cover ? std::floor(0.5 * sum) : -kInf);
        upper.push_back(cover ? kInf : std::ceil(0.6 * sum));
    }
    LpProblem lp = binaryModel(std::move(obj), std::move(lower), std::move(upper), entries);
    lp.col_type[binaries] = VarType::Integer;
    lp.col_upper[binaries] = 3.0;
    return lp;
}

struct Point {
    std::vector<Real> x;
    Real objective;
};

/// Every feasible point of a randomModel().
std::vector<Point> enumerate(const LpProblem& lp) {
    const Index binaries = lp.num_cols - 1;
    std::vector<Point> points;
    for (unsigned code = 0; code < (4U << binaries); ++code) {
        Point point{std::vector<Real>(lp.num_cols), 0.0};
        for (Index j = 0; j < binaries; ++j) {
            point.x[j] = (code >> j) & 1U;
        }
        point.x[binaries] = code >> binaries;
        bool feasible = true;
        for (Index i = 0; i < lp.num_rows && feasible; ++i) {
            const auto row = lp.matrix.row(i);
            Real activity = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                activity += row.values[k] * point.x[row.indices[k]];
            }
            feasible = activity >= lp.row_lower[i] && activity <= lp.row_upper[i];
        }
        if (feasible) {
            point.objective =
                std::inner_product(point.x.begin(), point.x.end(), lp.obj.begin(), 0.0);
            points.push_back(std::move(point));
        }
    }
    return points;
}

}  // namespace

TEST_CASE("Cutoff probing: a failed probe fixes through the cutoff only", "[cutoffprobe]") {
    // a + b >= 1 and a + c >= 1: at a = 0 both b and c cost 2.
    const LpProblem lp = binaryModel({3.0, 2.0, 2.0}, {1.0, 1.0}, {kInf, kInf},
                                     {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}});
    const std::vector<Index> candidates{0};
    std::vector<Real> lower;
    std::vector<Real> upper;

    const auto stats = probeUnderCutoff(lp, candidates, 4.0, lower, upper);
    CHECK(stats.infeasible_down == 1);
    CHECK(stats.infeasible_up == 0);
    CHECK_FALSE(stats.infeasible);
    // a = 1 costs 3, which leaves no room for b or c.
    CHECK(lower == std::vector<Real>{1.0, 0.0, 0.0});
    CHECK(upper == std::vector<Real>{1.0, 0.0, 0.0});
    CHECK(stats.columns_fixed == 3);

    const auto loose = probeUnderCutoff(lp, candidates, 100.0, lower, upper);
    CHECK(loose.variables_probed == 1);
    CHECK(loose.infeasible_down + loose.infeasible_up == 0);
    CHECK(lower == lp.col_lower);
    CHECK(upper == lp.col_upper);

    CHECK(probeUnderCutoff(lp, candidates, 3.0, lower, upper).infeasible);
}

TEST_CASE("Cutoff probing: a pass that fixes no column leaves the root alone", "[cutoffprobe]") {
    // 2a + 2b >= 1, a and b binary, y integer in [0, 5]; min a + b + y. The
    // root LP sets one of a and b to 0.5. Under the cutoff 3 both probes of
    // either succeed, and only y's upper bound comes down, to 3.
    enum : Index { a, b, y };
    LpProblem lp = binaryModel({1.0, 1.0, 1.0}, {1.0}, {kInf}, {{0, a, 2.0}, {0, b, 2.0}});
    lp.col_type[y] = VarType::Integer;
    lp.col_upper[y] = 5.0;

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutoffProbing(true);
    solver.load(lp);
    DualSimplexSolver root_lp;
    root_lp.setVerbose(false);
    root_lp.load(test::MipSolverCutoffProbingAccess::problem(solver));
    REQUIRE(root_lp.solve().status == Status::Optimal);
    Real bound = root_lp.getObjective();
    auto primals = root_lp.getPrimalValues();
    auto basis = root_lp.getBasis();
    auto reduced_costs = root_lp.getReducedCosts();
    REQUIRE_THAT(bound, WithinAbs(0.5, 1e-9));
    const Real bound_before = bound;
    const auto primals_before = primals;
    const auto basis_before = basis;
    const auto reduced_costs_before = reduced_costs;

    // The probe the pass runs: the root's fractional binaries, under the
    // cutoff the objective's lattice makes of the incumbent 4 (about 3).
    const Real cutoff = detectObjectiveLattice(lp).pruneBound(4.0) + ObjectivePropagator::kPruneTol;
    std::vector<Index> fractional;
    for (const Index j : {a, b}) {
        if (std::abs(primals[j] - std::round(primals[j])) > 1e-6) {
            fractional.push_back(j);
        }
    }
    {
        std::vector<Real> lower;
        std::vector<Real> upper;
        const auto probed = probeUnderCutoff(lp, fractional, cutoff, lower, upper);
        REQUIRE(probed.variables_probed == 1);
        REQUIRE(probed.columns_fixed == 0);
        REQUIRE(upper[y] == 3.0);
    }

    CHECK(test::MipSolverCutoffProbingAccess::passLeavesRootUnchanged(
        solver, root_lp, 4.0, bound, primals, basis, reduced_costs));
    const auto& stats = solver.getCutoffProbingStats();
    CHECK(stats.passes == 1);
    CHECK(stats.probing.variables_probed > 0);
    CHECK(stats.columns_tightened == 0);
    CHECK(stats.lp_iterations == 0);
    const LpProblem& problem = test::MipSolverCutoffProbingAccess::problem(solver);
    CHECK(problem.col_lower == lp.col_lower);
    CHECK(problem.col_upper == lp.col_upper);
    CHECK(bound == bound_before);
    CHECK(primals == primals_before);
    CHECK(basis == basis_before);
    CHECK(reduced_costs == reduced_costs_before);
    CHECK(root_lp.getBasis() == basis_before);
    CHECK(root_lp.getPrimalValues() == primals_before);
}

TEST_CASE("Early root restart: too few fixings are undone", "[cutoffprobe][rootrestart]") {
    std::mt19937 rng(922);
    Int undone = 0;
    Int kept = 0;
    for (Int k = 0; k < 40; ++k) {
        const LpProblem lp = wideModel(rng);
        for (Real margin = 1.0; margin < 40.0; margin *= 1.5) {
            CAPTURE(k, margin);
            MipSolver solver;
            solver.setVerbose(false);
            solver.load(lp);
            const LpProblem& problem = test::MipSolverCutoffProbingAccess::problem(solver);
            const auto lower = problem.col_lower;
            const auto upper = problem.col_upper;
            DualSimplexSolver root_lp;
            root_lp.setVerbose(false);
            root_lp.load(problem);
            REQUIRE(root_lp.solve().status == Status::Optimal);
            const bool too_few = test::MipSolverCutoffProbingAccess::tooFewFixedBeforeCuts(
                solver, root_lp, root_lp.getObjective() + margin);
            const Int fixed = solver.getRootRestartStats().columns_fixed_before_cuts;
            if (!too_few) {
                kept += fixed >= 4 ? 1 : 0;
                continue;
            }
            CHECK(fixed < 4);  // 10% of 40.
            undone += fixed > 0 ? 1 : 0;
            CHECK(problem.col_lower == lower);
            CHECK(problem.col_upper == upper);
        }
    }
    CHECK(undone > 0);
    CHECK(kept > 0);
}

TEST_CASE("Early root restart: no fixing stays in the loaded model", "[cutoffprobe][rootrestart]") {
    std::mt19937 rng(923);
    Int restarted = 0;
    for (Int k = 0; k < 40; ++k) {
        const LpProblem lp = wideModel(rng);
        DualSimplexSolver root_lp;
        root_lp.setVerbose(false);
        root_lp.load(lp);
        REQUIRE(root_lp.solve().status == Status::Optimal);
        for (const Real margin : {5.0, 15.0}) {
            CAPTURE(k, margin);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setEarlyRootRestart(true);
            solver.setObjectiveCutoff(root_lp.getObjective() + margin);
            solver.load(lp);
            const LpProblem& problem = test::MipSolverCutoffProbingAccess::problem(solver);
            const auto lower = problem.col_lower;
            const auto upper = problem.col_upper;
            solver.solve();
            restarted += solver.getRootRestartStats().before_cuts;
            CHECK(problem.col_lower == lower);
            CHECK(problem.col_upper == upper);
        }
    }
    CHECK(restarted > 0);
}

TEST_CASE("Cutoff probing: later probes use the implications of earlier ones", "[cutoffprobe]") {
    // a = 1 forces p = q = 1 and those b = 1, but b = 0 alone only says
    // p + q <= 1, and so nothing of a. With "b = 0 => a = 0" from a's probe,
    // b = 0 costs c1 + c2 + d = 3.
    enum : Index { a, b, p, q, c1, c2, d };
    const LpProblem lp = binaryModel({0, 0, 0, 0, 1, 1, 1}, {0.0, 0.0, -kInf, 1.0, 1.0, 1.0},
                                     {kInf, kInf, 1.0, kInf, kInf, kInf},
                                     {{0, p, 1.0},
                                      {0, a, -1.0},
                                      {1, q, 1.0},
                                      {1, a, -1.0},
                                      {2, p, 1.0},
                                      {2, q, 1.0},
                                      {2, b, -1.0},
                                      {3, a, 1.0},
                                      {3, c1, 1.0},
                                      {4, a, 1.0},
                                      {4, c2, 1.0},
                                      {5, b, 1.0},
                                      {5, d, 1.0}});
    std::vector<Real> lower;
    std::vector<Real> upper;

    const auto alone = probeUnderCutoff(lp, std::vector<Index>{b}, 3.0, lower, upper);
    CHECK(alone.infeasible_down + alone.infeasible_up == 0);
    CHECK(lower[b] == 0.0);

    const auto after = probeUnderCutoff(lp, std::vector<Index>{a, b}, 3.0, lower, upper);
    CHECK(after.infeasible_down == 1);
    CHECK(lower[b] == 1.0);
}

TEST_CASE("Cutoff probing: the bounds keep every point better than the cutoff", "[cutoffprobe]") {
    std::mt19937 rng(763);
    Int fixed = 0;
    Int failed = 0;
    Int infeasible = 0;
    Int kept = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const LpProblem lp = randomModel(rng, 9, 7, trial % 2 == 0);
        const auto points = enumerate(lp);
        if (points.empty()) {
            continue;
        }
        const Real best = std::ranges::min(points, {}, &Point::objective).objective;
        for (const Real slack : {0.0, 0.5, 1.0, 2.5, 6.0}) {
            const Real cutoff = best + slack;
            std::vector<Real> lower;
            std::vector<Real> upper;
            const auto stats = probeUnderCutoff(lp, allColumns(lp), cutoff, lower, upper);
            fixed += stats.columns_fixed;
            failed += stats.infeasible_down + stats.infeasible_up;
            infeasible += stats.infeasible;
            for (const auto& point : points) {
                if (point.objective >= cutoff - 1e-5) {
                    continue;
                }
                INFO("trial " << trial << " cutoff " << cutoff << " point " << point.objective);
                REQUIRE_FALSE(stats.infeasible);
                ++kept;
                for (Index j = 0; j < lp.num_cols; ++j) {
                    REQUIRE(point.x[j] >= lower[j]);
                    REQUIRE(point.x[j] <= upper[j]);
                }
            }
        }
    }
    // The models must put the step to work for the check to mean anything.
    CHECK(fixed > 500);
    CHECK(failed > 500);
    CHECK(infeasible > 100);
    CHECK(kept > 500);
}

TEST_CASE("Cutoff probing: the solver still finds the optimum", "[cutoffprobe][mip]") {
    std::mt19937 rng(7630);
    // By presolve off and on.
    std::array<Int, 2> refreshed{};
    std::array<Int, 2> proved{};
    for (int trial = 0; trial < 800; ++trial) {
        const LpProblem lp = randomModel(rng, 11, 8, trial % 2 == 0);
        const auto points = enumerate(lp);
        const bool presolve = trial % 4 >= 2;
        // The same model with the objective negated.
        const bool maximize = trial % 3 == 0;
        LpProblem loaded = lp;
        if (maximize) {
            loaded.sense = Sense::Maximize;
            for (Real& cost : loaded.obj) {
                cost = -cost;
            }
        }
        const Real sign = maximize ? -1.0 : 1.0;
        // With the root heuristics' full effort the first incumbent is often the
        // optimum, and a pass then proves it and refreshes nothing (#1167).
        for (const auto& [restart, weak_incumbent] :
             {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(presolve);
            // So that the root is left fractional.
            solver.setCutsEnabled(false);
            solver.setCutoffProbing(true);
            solver.setRootRestart(restart);
            if (weak_incumbent) {
                solver.setPreRootFeasibilityJumpObjectiveWork(0);
                solver.setRootSubMipsEnabled(false);
            }
            solver.load(loaded);
            const auto result = solver.solve();
            INFO("trial " << trial << ", restart " << restart << ", weak incumbent "
                          << weak_incumbent);
            if (points.empty()) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            const Real best = std::ranges::min(points, {}, &Point::objective).objective;
            REQUIRE(result.status == Status::Optimal);
            // The solver's point may use its 1e-6 feasibility tolerance.
            CHECK_THAT(sign * result.objective, WithinAbs(best, 1e-5));
            CHECK(sign * result.best_bound <= best + 1e-5);
            // The point itself, in the loaded model's columns.
            REQUIRE(result.solution.size() == static_cast<std::size_t>(lp.num_cols));
            std::vector<Real> x = result.solution;
            for (Index j = 0; j < lp.num_cols; ++j) {
                REQUIRE_THAT(x[j], WithinAbs(std::round(x[j]), 1e-5));
                x[j] = std::round(x[j]);
            }
            const auto match = std::ranges::find(points, x, &Point::x);
            REQUIRE(match != points.end());
            CHECK_THAT(match->objective, WithinAbs(best, 1e-5));
            if (!restart) {
                // After a restart these are the last run's.
                const auto& stats = solver.getCutoffProbingStats();
                proved[presolve] += stats.incumbent_optimal;
                refreshed[presolve] += stats.columns_tightened > 0 && !stats.incumbent_optimal;
            }
        }
    }
    for (const bool presolve : {false, true}) {
        INFO("presolve " << presolve << ", proved " << proved[presolve] << ", refreshed "
                         << refreshed[presolve]);
        CHECK(proved[presolve] > 10);
        // Only a pass that fixes a column refreshes the root (#772): in the
        // presolved trials 5 do, and 17 with the weak incumbent.
        CHECK(refreshed[presolve] > 5);
    }
}

TEST_CASE("Root fixing before the sub-MIPs keeps the optimum (#956)", "[cutoffprobe][mip]") {
    std::mt19937 rng(956);
    Int skipped = 0;
    Int ran_twice = 0;  // Before the sub-MIPs and after them.
    for (int trial = 0; trial < 600; ++trial) {
        const LpProblem lp = randomModel(rng, 11, 8, trial % 2 == 0);
        const auto points = enumerate(lp);
        std::array<bool, 2> sub_mips{};
        for (const bool before : {false, true}) {
            INFO("trial " << trial << ", before " << before);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(trial % 4 >= 2);
            // So that the root is left fractional.
            solver.setCutsEnabled(false);
            solver.setRootRestart(trial % 3 == 0);
            solver.setRootFixingAfterHeuristics(before);
            solver.load(lp);
            const auto result = solver.solve();
            sub_mips[before] =
                solver.getRootReducedCostStats().ran || solver.getSubMipRensStats().ran;
            const auto& probing = solver.getCutoffProbingStats();
            if (before) {
                ran_twice += sub_mips[1] && probing.passes_before_sub_mips > 0 &&
                             probing.passes > probing.passes_before_sub_mips;
            } else {
                CHECK(probing.passes_before_sub_mips == 0);
            }
            if (points.empty()) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            const Real best = std::ranges::min(points, {}, &Point::objective).objective;
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(best, 1e-5));
            CHECK(result.best_bound <= best + 1e-5);
            std::vector<Real> x = result.solution;
            for (Real& value : x) {
                value = std::round(value);
            }
            const auto match = std::ranges::find(points, x, &Point::x);
            REQUIRE(match != points.end());
            CHECK_THAT(match->objective, WithinAbs(best, 1e-5));
        }
        skipped += sub_mips[0] && !sub_mips[1];
    }
    INFO("skipped " << skipped << ", ran twice " << ran_twice);
    CHECK(skipped > 0);
    CHECK(ran_twice > 0);
}

TEST_CASE("Cutoff probing: the work limit stops it at the same point each time", "[cutoffprobe]") {
    std::mt19937 rng(1);
    const LpProblem lp = randomModel(rng, 40, 20, true);
    std::vector<Real> lower;
    std::vector<Real> upper;
    const auto full = probeUnderCutoff(lp, allColumns(lp), 1e6, lower, upper);
    REQUIRE(full.variables_probed == 40);
    REQUIRE_FALSE(full.stopped_at_work_limit);

    const auto half = probeUnderCutoff(lp, allColumns(lp), 1e6, lower, upper,
                                       {.work_limit = full.work / 2, .deadline = {}});
    CHECK(half.stopped_at_work_limit);
    CHECK(half.variables_probed > 0);
    CHECK(half.variables_probed < full.variables_probed);
    const auto again = probeUnderCutoff(lp, allColumns(lp), 1e6, lower, upper,
                                        {.work_limit = full.work / 2, .deadline = {}});
    CHECK(again.variables_probed == half.variables_probed);
    CHECK(again.work == half.work);
}

TEST_CASE("Cutoff probing: a semi-continuous column leaves the model alone", "[cutoffprobe]") {
    LpProblem lp = binaryModel({3.0, 2.0, 2.0}, {1.0, 1.0}, {kInf, kInf},
                               {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}});
    lp.col_type[2] = VarType::SemiContinuous;
    lp.col_lower[2] = 0.5;
    std::vector<Real> lower;
    std::vector<Real> upper;
    const auto stats = probeUnderCutoff(lp, std::vector<Index>{0}, 4.0, lower, upper);
    CHECK(stats.variables_probed == 0);
    CHECK(lower == lp.col_lower);
    CHECK(upper == lp.col_upper);
}
