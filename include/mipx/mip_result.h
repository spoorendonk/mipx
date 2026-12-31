#pragma once

#include "mipx/core.h"

#include <vector>

namespace mipx {

/// The outcome of a MIP solve.
struct MipResult {
    /// How the solve ended.
    Status status = Status::Error;
    /// The objective value of the best point, in the model's own sense.
    Real objective = 0.0;
    /// A bound on the optimum's value, or with setObjectiveCutoff on the better
    /// of that and the cutoff. Where the objective moves in steps it is rounded
    /// to the next one (setObjectiveIntegralityEnabled).
    Real best_bound = -kInf;
    /// The relative gap between objective and best_bound.
    Real gap = kInf;
    /// The search stopped at the gap tolerance.
    bool gap_limit_reached = false;
    /// Nodes of the search tree.
    Int nodes = 0;
    /// Iterations of every LP.
    Int lp_iterations = 0;
    /// The work done, a measure that does not depend on the machine's speed.
    double work_units = 0.0;
    /// Wall-clock seconds.
    double time_seconds = 0.0;
    /// The value of each column in the best point; empty without one.
    std::vector<Real> solution;
};

}  // namespace mipx
