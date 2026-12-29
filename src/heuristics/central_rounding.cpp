#include "central_rounding.h"

#include "common.h"
#include "mipx/barrier.h"
#include "mipx/work_units.h"
#include "rounded_point.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mipx::heuristic_detail {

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
            auto completed = solveWithIntegersFixed(
                problem, order, [&](Index j) { return fixed.domain.getLower(j); }, incumbent,
                deadline, RoundedPointLimits{}.lp_iterations - out.lp_iterations);
            out.solution = std::move(completed.solution);
            out.lp_iterations += completed.lp_iterations;
            out.work_units += completed.work_units;
        }
        if (out.solution || at_centre) {
            return out;
        }
        alpha = next_alpha;
    }
    return out;
}

}  // namespace mipx::heuristic_detail
