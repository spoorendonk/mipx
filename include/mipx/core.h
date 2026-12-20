#pragma once

#include <cmath>

namespace mipx {

using Real = double;
using Int = int;
using Index = int;

/// How a solve ended.
enum class Status {
    Optimal,     ///< Solved: to the tolerances, and for a MIP to the gap tolerance.
    Infeasible,  ///< No point satisfies the model.
    Unbounded,   ///< The objective improves without limit.
    IterLimit,   ///< Stopped at the iteration or the work limit of an LP.
    TimeLimit,   ///< Stopped at the time limit.
    NodeLimit,   ///< Stopped at the node limit.
    Error,       ///< The solve failed, for instance numerically.
    /// The dual simplex proved its objective cutoff
    /// (DualSimplexSolver::setObjectiveCutoff) and stopped there.
    ObjectiveCutoff,
};

/// The direction of the objective.
enum class Sense {
    Minimize,
    Maximize,
};

/// The type of a column.
enum class VarType {
    Continuous,
    Integer,
    Binary,
    SemiContinuous,  ///< Zero, or between its semi-continuous lower bound and its upper.
    SemiInteger,     ///< As SemiContinuous, and integer.
};

enum class ConstraintSense {
    Leq,
    Geq,
    Eq,
    Range,
};

/// Compare objectives respecting optimization sense.
/// A non-finite incumbent (e.g. +/-kInf) means "no incumbent yet", so any
/// candidate is considered better.
[[nodiscard]] inline bool betterObjective(Sense sense, Real candidate, Real incumbent) {
    if (!std::isfinite(incumbent)) {
        return true;
    }
    if (sense == Sense::Minimize) {
        return candidate < incumbent - 1e-6;
    }
    return candidate > incumbent + 1e-6;
}

}  // namespace mipx
