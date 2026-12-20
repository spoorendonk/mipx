#include "central_rounding.h"

#include "common.h"
#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/presolve.h"
#include "mipx/work_units.h"
#include "rounded_point.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mipx::heuristic_detail {

namespace {

/// The LP over the continuous columns with the integer ones fixed as in
/// `domain`. Presolved, as in HiGHS: with them fixed little of it is left, and
/// unpresolved it took 12 s instead of 0.1 s on uccase9 (#1020).
void solveFixedLp(const LpProblem& problem, const DomainPropagator& domain,
                  std::span<const Index> order, Real incumbent, Deadline deadline,
                  CentralRoundingResult& out) {
    LpProblem fixed = problem;
    std::ranges::fill(fixed.col_type, VarType::Continuous);
    // Only the integer columns, as in completeRoundedPoint().
    for (const Index j : order) {
        fixed.col_lower[j] = domain.getLower(j);
        fixed.col_upper[j] = domain.getUpper(j);
    }
    Presolver presolver;
    presolver.setOptions(PresolveOptions::dualSimplex());
    presolver.setDeadline(deadline);
    const LpProblem reduced = presolver.presolve(fixed);
    if (presolver.isInfeasible() || deadline.passed()) {
        return;
    }
    DualSimplexSolver lp;
    DualSimplexOptions options;
    options.deadline = deadline;
    lp.setOptions(options);
    lp.setVerbose(false);
    lp.load(reduced);
    lp.setIterationLimit(RoundedPointLimits{}.lp_iterations - out.lp_iterations);
    const LpResult result = lp.solve();
    out.lp_iterations += result.iterations;
    out.work_units += result.work_units;
    if (result.status == Status::Optimal) {
        out.solution = acceptRoundedPoint(problem, order, presolver.postsolve(lp.getPrimalValues()),
                                          incumbent);
    }
}

}  // namespace

CentralPoint computeCentralPoint(const LpProblem& problem, double max_seconds,
                                 double max_factor_work) {
    LpProblem feasibility = problem;
    std::ranges::fill(feasibility.obj, 0.0);
    feasibility.obj_offset = 0.0;
    std::ranges::fill(feasibility.col_type, VarType::Continuous);
    BarrierOptions options;
    options.algorithm = BarrierAlgorithm::CpuAugmented;
    // Mehrotra's start diverges without an objective (unitcal_7), and the
    // relative gap, x'z over 1, stalls above 1e-8 on a point long feasible.
    options.initial_point = BarrierInitialPoint::Hipo;
    options.primal_dual_tol = 1e-4;
    options.verbose = false;
    options.presolve = false;
    options.crossover = false;
    options.max_solve_seconds = max_seconds;
    options.max_factor_work = max_factor_work;
    BarrierSolver solver;
    solver.setOptions(options);
    solver.load(feasibility);
    const LpResult result = solver.solve();
    CentralPoint out{.values = {},
                     .iterations = result.iterations,
                     .work_units = result.work_units * kLpOperationWorkUnit};
    if (result.status == Status::Optimal) {
        out.values = solver.getPrimalValues();
    }
    return out;
}

CentralRoundingResult runCentralRounding(const LpProblem& problem, std::span<const Real> vertex,
                                         std::span<const Real> centre, Real incumbent,
                                         Deadline deadline) {
    CentralRoundingResult out;
    const RowLocks locks = countRowLocks(problem);
    const std::vector<Index> order = integerColumnsByLocks(problem, locks);
    const std::span<const Real> start = vertex.empty() ? centre : vertex;
    std::vector<Real> rounded(problem.num_cols, 0.0);
    Real alpha = 0.0;
    while (alpha < 1.0 && !deadline.passed() &&
           out.lp_iterations < RoundedPointLimits{}.lp_iterations) {
        Real next_alpha = 1.0;
        bool at_centre = true;
        for (const Index j : order) {
            if (locks.up[j] == 0) {
                rounded[j] = std::ceil(std::max(start[j], centre[j]) - kFeasTol);
                continue;
            }
            if (locks.down[j] == 0) {
                rounded[j] = std::floor(std::min(start[j], centre[j]) + kFeasTol);
                continue;
            }
            rounded[j] = std::floor((1.0 - alpha) * start[j] + alpha * centre[j] + 0.5);
            if (rounded[j] == std::floor(centre[j] + 0.5)) {
                continue;
            }
            at_centre = false;
            // HiGHS's step, exact for a column that rises or starts integral.
            const Real step =
                (rounded[j] + 0.5 + kFeasTol - start[j]) / std::abs(centre[j] - start[j]);
            if (step < next_alpha && step > alpha + 1e-2) {
                next_alpha = step;
            }
        }
        ++out.points;
        const auto fixed = fixRoundedPoint(
            problem, order, [&](Index j) { return rounded[j]; },
            RoundedPointLimits{}.propagation_rounds, deadline);
        if (fixed.feasible && std::cmp_equal(order.size(), problem.num_cols)) {
            out.solution = acceptRoundedPoint(
                problem, {}, lowerBounds(fixed.domain, problem.num_cols), incumbent);
        } else if (fixed.feasible) {
            solveFixedLp(problem, fixed.domain, order, incumbent, deadline, out);
        }
        if (out.solution || at_centre) {
            return out;
        }
        alpha = next_alpha;
    }
    return out;
}

}  // namespace mipx::heuristic_detail
