#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"
#include "mipx/lp_problem.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx::heuristic_detail {

/// Five times what any centre needed that was found on 24 runs of eight models,
/// and under half of one factorization where none came in 10 s (#1024).
inline constexpr double kCentreFactorWork = 1e10;

struct CentralPoint {
    std::vector<Real> values;  // Empty when the barrier found none.
    Int iterations = 0;
    double work_units = 0.0;
};

/// A point near the analytic centre of `problem`'s LP relaxation: the
/// barrier's, on one thread, without an objective, presolve or crossover.
/// Presolve could put integer columns back on their bounds. Unlike HiGHS's, it
/// is not centred further once it is feasible. None past `max_factor_work`
/// (BarrierOptions::max_factor_work) or `max_seconds`. Only `max_seconds` covers
/// the ordering, which runs before the work is known.
[[nodiscard]] CentralPoint computeCentralPoint(const LpProblem& problem, double max_seconds,
                                               double max_factor_work = kCentreFactorWork);

struct CentralRoundingResult {
    std::optional<HeuristicSolution> solution;
    Int points = 0;  // Rounded points tried.
    Int lp_iterations = 0;
    double work_units = 0.0;
};

/// HiGHS's centralRounding: round the points on the line from the LP optimum
/// `vertex` to `centre`, at each step that moves an integer column to its
/// rounding at the centre, and complete each by propagation and a presolved LP
/// until one is feasible. The LPs share RoundedPointLimits::lp_iterations; the
/// propagation is limited per point, all of it by `deadline` only. With an empty
/// `vertex`, round the centre alone.
[[nodiscard]] CentralRoundingResult runCentralRounding(const LpProblem& problem,
                                                       std::span<const Real> vertex,
                                                       std::span<const Real> centre, Real incumbent,
                                                       Deadline deadline);

}  // namespace mipx::heuristic_detail
