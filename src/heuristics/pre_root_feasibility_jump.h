#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>

namespace mipx::heuristic_detail {

struct PreRootJumpResult {
    std::optional<HeuristicSolution> solution;
    std::uint64_t work = 0;
};

/// LP-free, first-feasible search on the reduced model.
PreRootJumpResult runPreRootFeasibilityJump(const LpProblem& problem, std::uint64_t seed,
                                            Deadline deadline);

}  // namespace mipx::heuristic_detail
