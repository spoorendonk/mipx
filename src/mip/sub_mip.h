#pragma once

#include "mipx/core.h"
#include "mipx/mip_solver.h"

#include <cstdint>
#include <optional>

namespace mipx {

/// How a heuristic's restricted sub-MIP is solved: one thread, deterministic
/// heuristics, gap 0, no pre-root stages and no nested sub-MIP RENS. The
/// LP-light polish (#355) and the root sub-MIP RENS (#718) share it.
struct SubMipSettings {
    const DualSimplexOptions& lp_options;
    bool row_price_actual_work = false;
    std::optional<bool> retain_dse;
    std::uint64_t seed = 0;
    Int node_limit = 0;
    bool presolve = false;
    bool cuts = false;
};

/// Solve `sub` with `settings`, stopping at `deadline` when it is set.
[[nodiscard]] MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                                    const Deadline& deadline);

}  // namespace mipx
