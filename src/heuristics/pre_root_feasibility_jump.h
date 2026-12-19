#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>
#include <optional>
#include <span>

namespace mipx::heuristic_detail {

struct PreRootJumpResult {
    std::optional<HeuristicSolution> solution;
    /// The first point, if the search went on to a better one. A caller whose checks
    /// refuse `solution` can still use it.
    std::optional<HeuristicSolution> first;
    std::uint64_t work = 0;
    bool timed_out = false;  ///< The deadline ended the last search, not its work cap.
};

/// LP-free search for a feasible point on the reduced model. When it finds no point,
/// up to `fresh_retries` more searches follow from the same start, each with its
/// own seed and a work cap of `fresh_work_per_nonzero` (at least 1) times the
/// matrix nonzeros. They also recompute the jump target of a non-binary column
/// when one of its rows changes, not only when it moves itself (#875).
///
/// Every search starts from `start` when it is not empty (#896), one value per
/// column, rounded on an integer column and clamped to the column's bounds. The
/// point need not be feasible. A value that is not finite counts as 0, which is
/// where every column starts without it.
///
/// A search ends at its first point when `objective_work_per_nonzero` is 0 or the
/// model has no objective. Else it goes on for better ones, with a growing weight on
/// the objective (#941), until that many times the matrix nonzeros of work bring
/// none, or four times as much in all, and returns the best. That work has a fixed
/// ceiling too, so that on a large model it, not the clock, ends the search (#965).
PreRootJumpResult runPreRootFeasibilityJump(const LpProblem& problem, std::uint64_t seed,
                                            Deadline deadline, Int fresh_retries,
                                            Int fresh_work_per_nonzero = 1024,
                                            std::span<const Real> start = {},
                                            Int objective_work_per_nonzero = 0);

}  // namespace mipx::heuristic_detail
