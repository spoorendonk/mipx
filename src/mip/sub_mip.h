#pragma once

#include "mipx/core.h"
#include "mipx/domain.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace mipx {

/// How a heuristic's restricted sub-MIP is solved: one thread, deterministic
/// heuristics, gap 0 and no pre-root stages. The root sub-MIPs
/// (#718, #765) use it.
struct SubMipSettings {
    const DualSimplexOptions& lp_options;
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
    /// MipSolver::setRootCentralRoundingEnabled; only for a first incumbent.
    bool central_rounding = false;
    /// MipSolver::setStallNodeLimit.
    Int stall_nodes = 0;
    /// MipSolver::setLpIterationLimit.
    std::optional<Int> lp_iterations = std::nullopt;
    /// The depth of MipSolver::setPlungeControls, for the sub-MIPs nested in it too.
    Int plunge_depth = 0;
    /// MipSolver::setNestedSubMipCutRounds: for this sub-MIP from level 2 on, and
    /// for those nested in it.
    Int nested_cut_rounds = 0;
    /// MipSolver::setSubMipDefaultsShare: for this sub-MIP and those nested in it.
    double defaults_share = 0.0;
    /// The work of the search that starts it, up to here.
    double parent_work = 0.0;
    /// MipSolver::setRootLpWorkCap: for this sub-MIP and those nested in it.
    std::uint64_t root_lp_work_cap = 0;
    /// PresolveOptions::aggregator_fill_refusals: for this sub-MIP and those
    /// nested in it, but not for one without integers, which is an LP.
    Index aggregator_fill_refusals = PresolveOptions{}.aggregator_fill_refusals;
};

/// What a sub-MIP's own root sub-MIPs did: its MipSolver getters after the solve.
struct NestedSubMips {
    Int deepest_level = 0;
    bool rins_ran = false;        // RINS in the sub-MIP's own tree.
    bool stalled = false;         // The sub-MIP's own tree ended at its stall limit.
    bool lp_limited = false;      // It ended at its LP iteration limit.
    Int nested_stalled = 0;       // The sub-MIPs in it that did.
    Int nodes = 0;                // Theirs, as its node limit counts them.
    Int plunge_nodes = 0;         // Those the sub-MIP's own tree dived into.
    Int nested_plunge_nodes = 0;  // Those the trees of the sub-MIPs in it did.
    Int root_lps_resolved = 0;    // Root LPs solved again at the work cap, its own and theirs.
};

/// `problem` with its integer columns at `domain`'s bounds. Continuous columns
/// keep the model's: propagation relaxes theirs by a margin, so a point resting
/// on one is just outside the rows, where presolve may prove the sub-MIP
/// infeasible (#937).
[[nodiscard]] LpProblem fixedSubMip(const LpProblem& problem, const DomainPropagator& domain);

/// Add the rows of `lp` that `sub` does not have, the cuts, to it: `lp` is on
/// the columns of `sub` and starts with its rows.
void addCutRows(LpProblem& sub, const DualSimplexSolver& lp);

/// Load `sub` into `sub_solver`, a new MipSolver, with `settings` and without
/// the MipSolver defaults that were measured on whole solves only, most of which
/// it keeps under SubMipSettings::defaults_share.
void loadSubMip(MipSolver& sub_solver, const LpProblem& sub, const SubMipSettings& settings);

/// Solve `sub` with `settings`, stopping at `deadline` when it is set.
[[nodiscard]] MipResult solveSubMip(const LpProblem& sub, const SubMipSettings& settings,
                                    const Deadline& deadline, NestedSubMips* nested = nullptr);

/// The work a sub-MIP's root cut loop may use at least, under
/// MipSolver::setSubMipDefaultsShare. A sub-MIP nested in another starts when its
/// parent has used about 10 units, of which a share would end the loop after one
/// round. On #977's 13 nested sub-MIPs floors of 5, 20, 50 and 100 gave a point
/// on 5, 8, 10 and 11, each at a higher cost; 20 is the cheapest that came near a
/// fixed limit of 10 rounds over all of #1094's sub-MIPs.
inline constexpr double kSubMipCutWorkFloor = 20.0;

/// How far a plunge in a sub-MIP may go above the best open bound, relative to
/// it (MipSolver::setPlungeControls).
inline constexpr Real kSubMipPlungeBoundQuotient = 0.05;

/// The fewest nodes from one RINS of a tree to its next (#936). HiGHS considers
/// its heuristics once before it plunges, for up to 100 nodes; here the solve's
/// own tree does not plunge by default, so every node under an incumbent is
/// taken from the queue, and the effort rule alone let RINS run at several in a
/// row. Sub-MIPs plunge (#947) and keep the spacing.
inline constexpr Int kSubMipRinsNodeSpacing = 100;

/// The fewest nodes to a tree's next RINS after `failures` calls in a row that
/// found no incumbent: twice as many for each (#940). Deviation: HiGHS keeps
/// calling at the same rate, which cost time on models that mipx solves.
[[nodiscard]] constexpr Int subMipRinsSpacing(Int failures) {
    return kSubMipRinsNodeSpacing << std::min<Int>(failures, 20);
}

/// Add one run's counts to the total; the fixing rate is the last run's.
void addSubMipStats(MipRootSubMipStats& total, const MipRootSubMipStats& run);

/// Up to `count` integer columns open in `domain`, the nearest to a drawn one: a
/// breadth-first search from it over the rows of `problem`, through open columns
/// of any type, a column's neighbours in a drawn order. Where nothing more is
/// linked it goes on from another. `salt` decides the draws.
[[nodiscard]] std::vector<Index> linkedIntegerColumns(const LpProblem& problem,
                                                      const DomainPropagator& domain, Index count,
                                                      std::uint64_t salt);

/// Whether another heuristic may start: below 80% of the iterations in a
/// sub-MIP; else below 5% and 10000 as the tree starts. Later on, below 5% of
/// what the whole solve is estimated to take, times a factor that rises from
/// 0.375 to 1 as the tree closes, and below 100000 and half of the iterations
/// not spent on the heuristics.
///
/// Deviation: HiGHS counts strong branching's iterations apart, outside `tree`
/// and outside the half of the total that bounds the heuristics.
[[nodiscard]] bool treeHeuristicAllowed(const TreeHeuristicEffort& effort);

/// What `effort.heuristic` has to stay below for treeHeuristicAllowed(). It is the
/// limit at this `effort`: the total, which holds the heuristics' iterations too,
/// moves it.
[[nodiscard]] Real treeHeuristicLimit(const TreeHeuristicEffort& effort);

/// What one call of RINS in the solve's own tree may use at least, under
/// MipSolver::setSubMipRinsIterationLimit: what treeHeuristicLimit() starts
/// with. In step 1 of #971, 17 of the 22 better points that calls without a
/// limit found came before it.
inline constexpr Real kSubMipRinsCallFloor = 10000.0;

/// What the root sub-MIPs may use of a solve's `lp_iterations` once there is an
/// incumbent: 5% and 10000, or in a sub-MIP 80%, there without `unscaled`, what
/// budgetedSubMipIterations leaves out of them.
///
/// Held to 80% of a total with the nested sub-MIPs in full, each level could go
/// on for as long as those below it did: on neos-4413714-turia hundreds of
/// one-node sub-MIPs took 350000 to 580000 iterations (#938).
[[nodiscard]] inline Real rootSubMipAllowance(Real lp_iterations, Real unscaled, bool sub_mip) {
    return sub_mip ? 0.8 * (lp_iterations - unscaled) : 0.05 * lp_iterations + 10000.0;
}

/// The LP iterations of a sub-MIP that count in its parent's heuristic budget:
/// as in HiGHS, its total scaled by the share of the columns left unfixed.
/// Unlike HiGHS, `lp_iterations` holds the sub-MIP's own sub-MIPs in full. The
/// parent's total, which the budget is a share of, holds them scaled too in a
/// sub-MIP (#938) and for RINS (MipSolver::subMipRinsEffort), but in full for
/// the root sub-MIPs of the solve itself, where HiGHS scales them (#765; see
/// rootSubMipAllowed in mip_solve_run.cpp).
[[nodiscard]] inline Real budgetedSubMipIterations(Int lp_iterations, Real unfixed_share) {
    return unfixed_share * static_cast<Real>(lp_iterations);
}

}  // namespace mipx
