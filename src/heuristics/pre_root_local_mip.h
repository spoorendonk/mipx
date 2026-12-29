#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>
#include <optional>
#include <span>

namespace mipx::heuristic_detail {

struct PreRootLocalMipResult {
    std::optional<HeuristicSolution> solution;
    /// The first point, when `solution` is a later one. A feasible start does not count.
    std::optional<HeuristicSolution> first;
    std::uint64_t work = 0;
    std::uint64_t first_work = 0;  ///< The work at the first point, 0 without one.
    bool timed_out = false;        ///< The deadline ended the search, not its work.
};

/// LocalMIP: a local search for a feasible point on the reduced model, without its LP.
/// The model is a minimization, as MipSolver holds it.
///
/// It starts from `start` when it is not empty, one value per column, rounded on an
/// integer column and clamped to the column's bounds. Else it builds a start: every
/// column at its value nearest 0, then one greedy sweep of tight moves.
///
/// It ends at the deadline or after `max_work` nonzeros visited. After its first point it
/// goes on for better ones until `stall_work` nonzeros bring none, and returns the best;
/// a `stall_work` of 0 ends it at the first point. Every point returned holds the rows,
/// within 1e-6, on row sums computed afresh.
PreRootLocalMipResult runPreRootLocalMip(const LpProblem& problem, std::uint64_t seed,
                                         Deadline deadline, std::uint64_t max_work,
                                         std::uint64_t stall_work = 0,
                                         std::span<const Real> start = {});

}  // namespace mipx::heuristic_detail
