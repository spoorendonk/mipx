#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>

namespace mipx::heuristic_detail {

struct PreRootJumpResult {
    std::optional<HeuristicSolution> solution;
    std::uint64_t work = 0;
};

/// LP-free, first-feasible search on the reduced model. When it finds no point,
/// up to `fresh_retries` more searches follow from the same start, each with its
/// own seed and a work cap of `fresh_work_per_nonzero` (at least 1) times the
/// matrix nonzeros. They also recompute the jump target of a non-binary column
/// when one of its rows changes, not only when it moves itself (#875).
PreRootJumpResult runPreRootFeasibilityJump(const LpProblem& problem, std::uint64_t seed,
                                            Deadline deadline, Int fresh_retries,
                                            Int fresh_work_per_nonzero = 1024);

}  // namespace mipx::heuristic_detail
