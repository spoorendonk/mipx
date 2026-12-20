#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"
#include "mipx/lp_problem.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx::heuristic_detail {

struct CentralPoint {
    std::vector<Real> values;  // Empty when the barrier found none.
    Int iterations = 0;
    double work_units = 0.0;
};

/// A point near the analytic centre of `problem`'s LP relaxation: the
/// barrier's, on one thread, without an objective, presolve or crossover.
/// Presolve could put integer columns back on their bounds. Unlike HiGHS's, it
/// is not centred further once it is feasible.
[[nodiscard]] CentralPoint computeCentralPoint(const LpProblem& problem, double max_seconds);

struct CentralRoundingResult {
    std::optional<HeuristicSolution> solution;
    Int points = 0;  // Rounded points tried.
    Int lp_iterations = 0;
    double work_units = 0.0;
};

/// HiGHS's centralRounding: round the points on the line from the LP optimum
/// `vertex` to `centre`, at each step that moves an integer column to its
/// rounding at the centre, and complete each by propagation and a presolved LP
/// until one is feasible. With an empty `vertex`, round the centre alone.
[[nodiscard]] CentralRoundingResult runCentralRounding(const LpProblem& problem,
                                                       std::span<const Real> vertex,
                                                       std::span<const Real> centre, Real incumbent,
                                                       Deadline deadline);

}  // namespace mipx::heuristic_detail
