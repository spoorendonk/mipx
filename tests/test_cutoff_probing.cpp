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
#include <catch2/generators/catch_generators.hpp>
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

const CutoffProbingConfig kKeepContinuous{
    .work_limit = 0, .deadline = {}, .continuous_bounds = true};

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

/// A small job shop: jobs of two operations on two machines, each job with its
/// own machine order. Columns: the operations' starts, the makespan (the
/// objective, whole at a best solution) and a binary for each pair on a machine.
struct JobShop {
    static constexpr Index kJobs = 3;
    static constexpr Index kStarts = 2 * kJobs;
    static constexpr Index kMakespan = kStarts;
    static constexpr Index kFirstBinary = kStarts + 1;

    struct Pair {
        Index a, b;  // The binary is 1 when a runs before b.
    };
    std::array<Index, kStarts> time{};
    std::vector<Pair> pairs;
    Real horizon = 0.0;
    LpProblem lp;

    explicit JobShop(std::mt19937& rng) {
        std::array<std::vector<Index>, 2> on_machine;
        for (Index job = 0; job < kJobs; ++job) {
            const bool swapped = test::drawUnit(rng) < 0.5;
            for (Index k = 0; k < 2; ++k) {
                time[2 * job + k] = test::drawInt(rng, 1, 9);
                horizon += time[2 * job + k];
                on_machine[(k == 1) != swapped].push_back(2 * job + k);
            }
        }
        for (const auto& ops : on_machine) {
            for (std::size_t i = 0; i < ops.size(); ++i) {
                for (std::size_t k = i + 1; k < ops.size(); ++k) {
                    pairs.push_back({ops[i], ops[k]});
                }
            }
        }
        std::vector<Triplet> entries;
        std::vector<Real> lower;
        std::vector<Real> upper;
        const auto addRow = [&](Real lo, Real up, std::vector<std::pair<Index, Real>> terms) {
            for (const auto& [col, value] : terms) {
                entries.push_back({static_cast<Index>(lower.size()), col, value});
            }
            lower.push_back(lo);
            upper.push_back(up);
        };
        for (Index op = 0; op < kStarts; ++op) {
            addRow(time[op], kInf, {{op % 2 == 0 ? op + 1 : kMakespan, 1.0}, {op, -1.0}});
        }
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const auto [a, b] = pairs[p];
            const Index z = kFirstBinary + static_cast<Index>(p);
            // b after a if z = 1, as a <= row, and a after b if z = 0, as a >= row.
            addRow(-kInf, horizon - time[a], {{a, 1.0}, {b, -1.0}, {z, horizon}});
            addRow(time[b], kInf, {{a, 1.0}, {b, -1.0}, {z, horizon}});
        }
        std::vector<Real> obj(kFirstBinary + pairs.size(), 0.0);
        obj[kMakespan] = 1.0;
        lp = binaryModel(std::move(obj), std::move(lower), std::move(upper), std::move(entries));
        for (Index j = 0; j < kFirstBinary; ++j) {
            lp.col_type[j] = VarType::Continuous;
            lp.col_upper[j] = horizon;
        }
    }

    /// The operations that must end before `op` starts, with the pairs ordered by `code`.
    [[nodiscard]] std::vector<Index> before(Index op, unsigned code) const {
        std::vector<Index> result;
        if (op % 2 == 1) {
            result.push_back(op - 1);
        }
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const bool a_first = (code >> p) & 1U;
            if (op == (a_first ? pairs[p].b : pairs[p].a)) {
                result.push_back(a_first ? pairs[p].a : pairs[p].b);
            }
        }
        return result;
    }
    /// The point with every start as early as it can be, empty if the order has a cycle.
    [[nodiscard]] std::vector<Real> earliest(unsigned code) const {
        std::vector<Real> x(lp.num_cols, 0.0);
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            x[kFirstBinary + p] = (code >> p) & 1U;
        }
        for (Index round = 0; round <= kStarts; ++round) {
            bool moved = false;
            for (Index op = 0; op < kStarts; ++op) {
                for (const Index prior : before(op, code)) {
                    if (x[prior] + time[prior] > x[op]) {
                        x[op] = x[prior] + time[prior];
                        moved = true;
                    }
                }
                x[kMakespan] = std::max(x[kMakespan], x[op] + time[op]);
            }
            if (!moved) {
                return x;
            }
        }
        return {};
    }
    /// The point of that order with every start as late as `makespan` allows.
    [[nodiscard]] std::vector<Real> latest(unsigned code, Real makespan) const {
        std::vector<Real> x = earliest(code);
        x[kMakespan] = makespan;
        for (Index op = 0; op < kStarts; ++op) {
            x[op] = makespan - time[op];
        }
        for (Index round = 0; round < kStarts; ++round) {
            for (Index op = 0; op < kStarts; ++op) {
                for (const Index prior : before(op, code)) {
                    x[prior] = std::min(x[prior], x[op] - time[prior]);
                }
            }
        }
        return x;
    }
    [[nodiscard]] Real best() const {
        Real result = kInf;
        for (unsigned code = 0; code < (1U << pairs.size()); ++code) {
            if (const auto x = earliest(code); !x.empty()) {
                result = std::min(result, x[kMakespan]);
            }
        }
        return result;
    }
};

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
    // either succeed, and only y's upper bound comes down, to 3, and with it that
    // of the continuous w <= y. No big-M gets smaller by that (#1179).
    enum : Index { a, b, y, w };
    const bool continuous_bounds = GENERATE(false, true);
    CAPTURE(continuous_bounds);
    LpProblem lp = binaryModel({1.0, 1.0, 1.0, 0.0}, {1.0, -kInf}, {kInf, 0.0},
                               {{0, a, 2.0}, {0, b, 2.0}, {1, w, 1.0}, {1, y, -1.0}});
    lp.col_type[y] = VarType::Integer;
    lp.col_upper[y] = 5.0;
    lp.col_type[w] = VarType::Continuous;
    lp.col_upper[w] = 5.0;

    MipSolver solver;
    solver.setVerbose(false);
    solver.setCutoffProbing(true);
    solver.setCutoffProbingContinuousBounds(continuous_bounds);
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
        REQUIRE(upper[w] == 5.0);
    }

    CHECK(test::MipSolverCutoffProbingAccess::passLeavesRootUnchanged(
        solver, root_lp, 4.0, bound, primals, basis, reduced_costs));
    const auto& stats = solver.getCutoffProbingStats();
    CHECK(stats.passes == 1);
    CHECK(stats.probing.variables_probed > 0);
    CHECK(stats.columns_tightened == 0);
    CHECK(stats.lp_iterations == 0);
    CHECK(stats.big_m.columns_narrowed == (continuous_bounds ? 1 : 0));
    CHECK(stats.big_m.rows == 0);
    CHECK(stats.big_m_shrink_kept == 0.0);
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

    const auto half =
        probeUnderCutoff(lp, allColumns(lp), 1e6, lower, upper,
                         {.work_limit = full.work / 2, .deadline = {}, .continuous_bounds = false});
    CHECK(half.stopped_at_work_limit);
    CHECK(half.variables_probed > 0);
    CHECK(half.variables_probed < full.variables_probed);
    const auto again =
        probeUnderCutoff(lp, allColumns(lp), 1e6, lower, upper,
                         {.work_limit = full.work / 2, .deadline = {}, .continuous_bounds = false});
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

TEST_CASE("Cutoff probing: how a continuous bound is kept", "[cutoffprobe]") {
    // min x + y + 0 b, x + y >= 0. Under the cutoff both columns are at most it.
    enum : Index { b, x, y };
    LpProblem lp = binaryModel({0.0, 1.0, 1.0}, {0.0}, {kInf}, {{0, x, 1.0}, {0, y, 1.0}});
    for (const Index j : {x, y}) {
        lp.col_type[j] = VarType::Continuous;
    }
    lp.col_upper = {1.0, 1000.0, kInf};
    std::vector<Real> lower;
    std::vector<Real> upper;

    // One unit is little of 860: out to a whole number.
    probeUnderCutoff(lp, std::vector<Index>{b}, 859.5, lower, upper, kKeepContinuous);
    CHECK(lower == lp.col_lower);
    CHECK(upper == std::vector<Real>{1.0, 860.0, 860.0});

    // It is much of 2.5 and of 0.25: relaxed by the feasibility tolerance.
    for (const Real cutoff : {2.5, 0.25}) {
        probeUnderCutoff(lp, std::vector<Index>{b}, cutoff, lower, upper, kKeepContinuous);
        for (const Index j : {x, y}) {
            CHECK(upper[j] >= cutoff + 0.9e-6);
            CHECK(upper[j] <= cutoff + 1e-5);
        }
    }

    probeUnderCutoff(lp, std::vector<Index>{b}, 2.5, lower, upper);
    CHECK(upper == lp.col_upper);
}

TEST_CASE("Cutoff probing: the shrink of the big-Ms", "[cutoffprobe]") {
    enum : Index { s, t, z, n };
    // s - t + 10 z <= 8, the same as a >= row, an equation, a row without an
    // integer column and one without a continuous column.
    LpProblem lp = binaryModel({0.0, 0.0, 0.0, 0.0}, {-kInf, -8.0, 0.0, -kInf, -kInf},
                               {8.0, kInf, 0.0, 50.0, 5.0},
                               {{0, s, 1.0},
                                {0, t, -1.0},
                                {0, z, 10.0},
                                {1, s, -1.0},
                                {1, t, 1.0},
                                {1, z, -10.0},
                                {2, s, 1.0},
                                {2, z, -10.0},
                                {3, s, 1.0},
                                {3, t, 1.0},
                                {4, z, 4.0},
                                {4, n, 4.0}});
    for (const Index j : {s, t}) {
        lp.col_type[j] = VarType::Continuous;
        lp.col_upper[j] = 10.0;
    }
    auto lower = lp.col_lower;
    auto upper = lp.col_upper;
    CHECK(measureBigMShrink(lp, lower, upper).columns_narrowed == 0);

    // A binary that is fixed does not count, though it moves the activity of row 4.
    upper[n] = 0.0;
    CHECK(measureBigMShrink(lp, lower, upper).columns_narrowed == 0);

    // The largest activity less the side goes from 12 to 6, below the 10.
    upper[s] = 4.0;
    auto shrink = measureBigMShrink(lp, lower, upper);
    CHECK(shrink.columns_narrowed == 1);
    CHECK(shrink.columns_made_finite == 0);
    CHECK_THAT(shrink.width_share, WithinAbs(0.6, 1e-12));
    CHECK(shrink.rows == 2);
    CHECK_THAT(shrink.shrink, WithinAbs(2 * 0.4 / 5, 1e-12));

    // The equation gives an infinite bound its value from before.
    lp.col_upper[s] = kInf;
    shrink = measureBigMShrink(lp, lower, upper);
    CHECK(shrink.columns_made_finite == 1);
    CHECK(shrink.width_share == 0.0);
    CHECK_THAT(shrink.shrink, WithinAbs(2 * 0.4 / 5, 1e-12));

    // To 11, still above the 10: nothing for presolve to do.
    upper[s] = 9.0;
    CHECK(measureBigMShrink(lp, lower, upper).rows == 0);
}

TEST_CASE("Cutoff probing: a makespan's bound shrinks the big-Ms of the starts", "[cutoffprobe]") {
    // s + 3 <= c and s - t + 10 z <= 8. With c <= 10 the start s is at most 7 and
    // the big-M 7 + 10 - 8 = 9; with c <= 6 they are 3 and 5.
    enum : Index { s, t, c, z };
    LpProblem lp =
        binaryModel({0.0, 0.0, 1.0, 0.0}, {3.0, -kInf}, {kInf, 8.0},
                    {{0, c, 1.0}, {0, s, -1.0}, {1, s, 1.0}, {1, t, -1.0}, {1, z, 10.0}});
    for (const Index j : {s, t, c}) {
        lp.col_type[j] = VarType::Continuous;
        lp.col_upper[j] = 10.0;
    }
    auto upper = lp.col_upper;
    upper[c] = 6.0;
    const auto shrink = measureBigMShrink(lp, lp.col_lower, upper);
    CHECK(shrink.columns_narrowed == 1);
    CHECK(shrink.rows == 1);
    CHECK_THAT(shrink.shrink, WithinAbs((1.0 - 5.0 / 9.0) / 2, 1e-12));
    // Reads each row for both big-Ms at least, and the rows it propagates.
    CHECK(shrink.work > 2 * static_cast<std::uint64_t>(lp.matrix.numNonzeros()));
}

namespace {

constexpr Index kStarts = 60;

/// s_k + 3 <= s_{k+1}, the last start at most 1000 and the others at most `upper`,
/// and s_k + 2000 z_k <= 1500. The rows alone bound every start, one link a
/// round, as they stand against the direction in which the bounds go.
LpProblem chainOfStarts(Real upper) {
    std::vector<Real> row_lower(kStarts - 1, 3.0);
    std::vector<Real> row_upper(kStarts - 1, kInf);
    std::vector<Triplet> entries;
    for (Index k = 0; k + 1 < kStarts; ++k) {
        entries.push_back({k, k + 1, 1.0});
        entries.push_back({k, k, -1.0});
    }
    for (Index k = 0; k < kStarts; ++k) {
        const Index row = kStarts - 1 + k;
        row_lower.push_back(-kInf);
        row_upper.push_back(1500.0);
        entries.push_back({row, k, 1.0});
        entries.push_back({row, kStarts + k, 2000.0});
    }
    LpProblem lp = binaryModel(std::vector<Real>(2 * kStarts, 0.0), row_lower, row_upper, entries);
    for (Index j = 0; j < kStarts; ++j) {
        lp.col_type[j] = VarType::Continuous;
        lp.col_upper[j] = upper;
    }
    lp.col_upper[kStarts - 1] = 1000.0;
    return lp;
}

}  // namespace

TEST_CASE("Cutoff probing: a long chain of starts counts what the pass adds only",
          "[cutoffprobe]") {
    // Without the bound from the rows a big-M is 2000, and with it about 1400.
    const LpProblem lp = chainOfStarts(kInf);

    // What the rows give anyway, with a little more at the first start.
    auto upper = lp.col_upper;
    for (Index k = 0; k < kStarts; ++k) {
        upper[k] = 1000.0 - 3.0 * (kStarts - 1 - k);
    }
    upper[0] -= 1.0;
    const auto shrink = measureBigMShrink(lp, lp.col_lower, upper);
    CHECK(shrink.complete);
    CHECK(shrink.columns_narrowed == kStarts - 1);
    CHECK(shrink.rows == 1);
    CHECK(shrink.shrink < 1e-3);

    // Cut, it says nothing.
    for (const std::uint64_t limit : {std::uint64_t{1}, shrink.work / 2}) {
        const auto cut =
            measureBigMShrink(lp, lp.col_lower, upper, {.work_limit = limit, .deadline = {}});
        CHECK_FALSE(cut.complete);
        CHECK(cut.shrink == 0.0);
        CHECK(cut.rows == 0);
        CHECK(cut.work < shrink.work);
    }
    CHECK_FALSE(
        measureBigMShrink(lp, lp.col_lower, upper, {.deadline = Deadline::after(0.0)}).complete);
    CHECK(
        measureBigMShrink(lp, lp.col_lower, upper, {.work_limit = 2 * shrink.work, .deadline = {}})
            .shrink == shrink.shrink);
}

TEST_CASE("Cutoff probing: small steps along a chain of starts do not count for the pass",
          "[cutoffprobe]") {
    // A link is worth 0.3% of a start's width. If the measure dropped it before
    // the pass's bounds, and took it with them, the shrink would be about 3.5%.
    const LpProblem lp = chainOfStarts(1000.0);
    auto upper = lp.col_upper;
    upper[kStarts - 1] = 985.0;
    Real expected = 0.0;
    for (Index k = 0; k < kStarts; ++k) {
        expected += 15.0 / (1500.0 - 3.0 * (kStarts - 1 - k));
    }
    const auto shrink = measureBigMShrink(lp, lp.col_lower, upper);
    CHECK(shrink.complete);
    CHECK(shrink.columns_narrowed == 1);
    CHECK(shrink.rows == kStarts);
    CHECK_THAT(shrink.shrink, WithinAbs(expected / lp.num_rows, 1e-9));
    CHECK(shrink.shrink < 0.006);
}

TEST_CASE("Cutoff probing: the big-M of a start without a lower bound", "[cutoffprobe]") {
    // s + 3 <= c and s + 10 z <= 8: from c <= 10 to 8, s <= 7 to 5 and the big-M,
    // s's largest value less 8 plus 10, from 9 to 7.
    enum : Index { s, c, z };
    LpProblem lp = binaryModel({0.0, 1.0, 0.0}, {3.0, -kInf}, {kInf, 8.0},
                               {{0, c, 1.0}, {0, s, -1.0}, {1, s, 1.0}, {1, z, 10.0}});
    for (const Index j : {s, c}) {
        lp.col_type[j] = VarType::Continuous;
        lp.col_upper[j] = 10.0;
    }
    lp.col_lower[s] = -kInf;
    lp.col_upper[s] = 7.0;
    auto upper = lp.col_upper;
    upper[c] = 8.0;
    CHECK_THAT(measureBigMShrink(lp, lp.col_lower, upper).shrink,
               WithinAbs((1.0 - 7.0 / 9.0) / 2, 1e-12));
}

TEST_CASE("Cutoff probing: a fixed column does not go around in the measure", "[cutoffprobe]") {
    // s is 1/3, and 3 s <= 1 - 1e-15 asks for less by a rounding error, each time.
    enum : Index { s, t, z };
    LpProblem lp = binaryModel(
        {0.0, 0.0, 0.0}, {-kInf, 0.0, -kInf}, {1.0 - 1e-15, 0.0, 8.0},
        {{0, s, 3.0}, {1, s, 0.1}, {1, t, -0.1}, {2, s, 1.0}, {2, t, 1.0}, {2, z, 10.0}});
    for (const Index j : {s, t}) {
        lp.col_type[j] = VarType::Continuous;
        lp.col_upper[j] = 1.0;
    }
    lp.col_lower[s] = lp.col_upper[s] = 1.0 / 3.0;
    auto upper = lp.col_upper;
    upper[t] = 0.5;
    const auto shrink = measureBigMShrink(lp, lp.col_lower, upper);
    CHECK(shrink.complete);
    CHECK(shrink.work < 20 * static_cast<std::uint64_t>(lp.matrix.numNonzeros()));
}

TEST_CASE("Cutoff probing: kept continuous bounds hold every better point", "[cutoffprobe]") {
    std::mt19937 rng(1179);
    Int narrowed = 0;
    Int kept = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const JobShop shop(rng);
        const LpProblem& lp = shop.lp;
        const Real best = shop.best();
        for (const Real slack : {0.5, 1.0, 3.0, 8.0}) {
            const Real cutoff = best + slack;
            std::vector<Real> lower;
            std::vector<Real> upper;
            const auto stats =
                probeUnderCutoff(lp, allColumns(lp), cutoff, lower, upper, kKeepContinuous);
            REQUIRE_FALSE(stats.infeasible);
            narrowed += measureBigMShrink(lp, lower, upper).columns_narrowed;
            for (unsigned code = 0; code < (1U << shop.pairs.size()); ++code) {
                const auto early = shop.earliest(code);
                if (early.empty() || early[JobShop::kMakespan] >= cutoff - 1e-5) {
                    continue;
                }
                ++kept;
                // No slack for the bounds: they are to hold a point at the edge.
                const auto late = shop.latest(code, std::min(cutoff, shop.horizon));
                INFO("trial " << trial << " cutoff " << cutoff << " order " << code);
                for (Index j = 0; j < lp.num_cols; ++j) {
                    REQUIRE(early[j] >= lower[j]);
                    REQUIRE(late[j] <= upper[j]);
                }
            }
        }
    }
    CHECK(narrowed > 1000);
    CHECK(kept > 1000);
}

TEST_CASE("Cutoff probing: smaller big-Ms restart the root once", "[cutoffprobe][mip]") {
    std::mt19937 rng(11790);
    // By presolve off and on.
    std::array<Int, 2> kept{};
    std::array<Int, 2> restarted{};
    for (int trial = 0; trial < 300; ++trial) {
        const JobShop shop(rng);
        const Real best = shop.best();
        const bool presolve = trial % 3 != 0;
        const bool maximize = trial % 2 == 0;
        LpProblem loaded = shop.lp;
        if (maximize) {
            loaded.sense = Sense::Maximize;
            loaded.obj[JobShop::kMakespan] = -1.0;
        }
        const Real sign = maximize ? -1.0 : 1.0;
        for (const Int threads : {1, 4}) {
            if (threads > 1 && trial >= 60) {
                continue;
            }
            CAPTURE(trial, presolve, threads);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(presolve);
            // So that the root is left fractional, with the cutoff as the incumbent.
            solver.setCutsEnabled(false);
            solver.setPreRootFeasibilityJumpObjectiveWork(0);
            solver.setRootSubMipsEnabled(false);
            solver.setNumThreads(threads);
            solver.setCutoffProbingContinuousBounds(true);
            solver.setObjectiveCutoff(sign * (best + 1.0 + trial % 4));
            solver.load(loaded);
            // A second solve gets its restart too: it does the work of the first.
            Int first_lp_iterations = 0;
            Int first_nodes = 0;
            for (int solve = 0; solve < 2; ++solve) {
                const auto result = solver.solve();
                if (solve == 0) {
                    first_lp_iterations = result.lp_iterations;
                    first_nodes = result.nodes;
                } else if (threads == 1) {
                    CHECK(result.lp_iterations == first_lp_iterations);
                    CHECK(result.nodes == first_nodes);
                }
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(sign * result.objective, WithinAbs(best, 1e-5));
                CHECK(sign * result.best_bound <= best + 1e-5);
                REQUIRE(result.solution.size() == static_cast<std::size_t>(loaded.num_cols));
                for (Index j = 0; j < loaded.num_cols; ++j) {
                    CHECK(result.solution[j] >= loaded.col_lower[j] - 1e-6);
                    CHECK(result.solution[j] <= loaded.col_upper[j] + 1e-6);
                }
                for (Index i = 0; i < loaded.num_rows; ++i) {
                    const auto row = loaded.matrix.row(i);
                    Real activity = 0.0;
                    for (Index k = 0; k < row.size(); ++k) {
                        activity += row.values[k] * result.solution[row.indices[k]];
                    }
                    CHECK(activity >= loaded.row_lower[i] - 1e-6);
                    CHECK(activity <= loaded.row_upper[i] + 1e-6);
                }
                const LpProblem& problem = test::MipSolverCutoffProbingAccess::problem(solver);
                CHECK(problem.col_lower == loaded.col_lower);
                CHECK(problem.col_upper == loaded.col_upper);
                const auto& restarts = solver.getRootRestartStats();
                CHECK(restarts.for_big_ms <= 1);
                CHECK(restarts.restarts - restarts.for_big_ms <= 1);
                CHECK(restarts.for_big_ms <= (presolve ? restarts.restarts : 0));
                restarted[presolve] += restarts.for_big_ms;
                kept[presolve] += solver.getCutoffProbingStats().big_m_shrink_kept > 0.0;
            }
        }
    }
    INFO("kept " << kept[0] << " and " << kept[1] << ", restarted " << restarted[1]);
    CHECK(kept[0] > 20);
    CHECK(restarted[0] == 0);  // A restart needs presolve.
    CHECK(restarted[1] > 20);
}

TEST_CASE("Cutoff probing: a root restarts for fixed columns and for smaller big-Ms, once each",
          "[cutoffprobe][mip]") {
    std::mt19937 rng(11860);
    Int both = 0;
    for (int trial = 0; trial < 400; ++trial) {
        // A job shop, whose big-Ms shrink, and beside it a vertex cover on a
        // 7-cycle, for binaries that the cutoff fixes.
        constexpr Index kNodes = 7;
        const JobShop shop(rng);
        LpProblem loaded = shop.lp;
        std::vector<Triplet> entries;
        for (Index i = 0; i < loaded.num_rows; ++i) {
            const auto row = loaded.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                entries.push_back({i, row.indices[k], row.values[k]});
            }
        }
        const Index first_node = loaded.num_cols;
        std::array<Index, kNodes> cost{};
        for (Index& c : cost) {
            c = test::drawInt(rng, 1, 3);
            loaded.obj.push_back(c);
            loaded.col_lower.push_back(0.0);
            loaded.col_upper.push_back(1.0);
            loaded.col_type.push_back(VarType::Binary);
        }
        for (Index i = 0; i < kNodes; ++i) {
            entries.push_back({loaded.num_rows + i, first_node + i, 1.0});
            entries.push_back({loaded.num_rows + i, first_node + (i + 1) % kNodes, 1.0});
            loaded.row_lower.push_back(1.0);
            loaded.row_upper.push_back(kInf);
        }
        loaded.num_cols += kNodes;
        loaded.num_rows += kNodes;
        loaded.matrix = SparseMatrix(loaded.num_rows, loaded.num_cols, std::move(entries));
        Index cover = std::accumulate(cost.begin(), cost.end(), Index{0});
        for (unsigned code = 0; code < (1U << kNodes); ++code) {
            Index total = 0;
            bool covers = true;
            for (Index i = 0; i < kNodes; ++i) {
                const bool taken = (code >> i) & 1U;
                total += taken ? cost[i] : 0;
                covers = covers && (taken || ((code >> ((i + 1) % kNodes)) & 1U));
            }
            cover = covers ? std::min(cover, total) : cover;
        }
        const Real best = shop.best() + cover;

        for (const Int threads : {1, 4}) {
            if (threads > 1 && trial >= 40) {
                continue;
            }
            CAPTURE(trial, threads);
            MipSolver solver;
            solver.setVerbose(false);
            solver.setCutsEnabled(false);
            solver.setPreRootFeasibilityJumpObjectiveWork(0);
            solver.setRootSubMipsEnabled(false);
            solver.setNumThreads(threads);
            solver.setCutoffProbingContinuousBounds(true);
            solver.setObjectiveCutoff(best + 1.0);
            solver.load(loaded);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(best, 1e-5));
            CHECK(result.best_bound <= best + 1e-5);
            const auto& restarts = solver.getRootRestartStats();
            CHECK(restarts.for_big_ms <= 1);
            CHECK(restarts.restarts - restarts.for_big_ms <= 1);
            both += restarts.restarts == 2 ? 1 : 0;
        }
    }
    INFO("solves with both restarts: " << both);
    CHECK(both > 3);
}
