#pragma once

#include "mipx/core.h"
#include "mipx/mip_solver.h"

#include <cstdint>
#include <optional>

namespace mipx {

/// How a heuristic's restricted sub-MIP is solved: one thread, deterministic
/// heuristics, gap 0 and no pre-root stages. The LP-light polish (#355) and
/// the root sub-MIPs (#718, #765) share it.
struct SubMipSettings {
    const DualSimplexOptions& lp_options;
    bool row_price_actual_work = false;
    std::optional<bool> retain_dse = std::nullopt;
    std::uint64_t seed = 0;
    Int node_limit = 0;
    bool presolve = false;
    bool cuts = false;
    /// Only points with an objective below it are looked for.
    Real cutoff = kInf;
    /// The sub-MIP's MipSolver::setRootSubMipLevel, from 1, when it runs the
    /// root sub-MIPs itself. 0 for a sub-MIP without them.
    Int root_submip_level = 0;
};

/// Solve `sub` with `settings`, stopping at `deadline` when it is set.
[[nodiscard]] MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                                    const Deadline& deadline);

}  // namespace mipx
