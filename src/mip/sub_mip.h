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
    /// MipSolver::setSubMipRinsEnabled.
    bool submip_rins = false;
};

/// What a sub-MIP's own root sub-MIPs did: its MipSolver getters after the solve.
struct NestedSubMips {
    Int deepest_level = 0;
    bool rins_ran = false;  // RINS in the sub-MIP's own tree.
};

/// Solve `sub` with `settings`, stopping at `deadline` when it is set.
[[nodiscard]] MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                                    const Deadline& deadline, NestedSubMips* nested = nullptr);

/// The LP iterations of a sub-MIP that count in its parent's heuristic budget:
/// as in HiGHS, its total scaled by the share of the columns left unfixed.
/// Unlike HiGHS, `lp_iterations` holds the sub-MIP's own sub-MIPs in full, and
/// the parent's total, which the budget is a share of, holds them all in full
/// too (#765; see rootSubMipAllowed in mip_solver.cpp).
[[nodiscard]] inline Real budgetedSubMipIterations(Int lp_iterations, Real unfixed_share) {
    return unfixed_share * static_cast<Real>(lp_iterations);
}

}  // namespace mipx
