#pragma once

#include "mipx/bound_conflict.h"
#include "mipx/core.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx {

struct BranchDecision;
struct LpProblem;

/// Recheck a node LP ray on the global rows and the given persistent bounds.
/// The ray is in LP row order, with the sorted local row indices interleaved.
/// On success, greedily drop bounds from the coalesced path sorted by column
/// and then by direction, lower first. Keep at least one literal so a proof
/// of the whole root box does not enter the path pool.
/// A failed recheck leaves the path intact.
bool shortenConflictWithRay(const LpProblem& global_rows, std::span<const Real> ray,
                            std::span<const Index> local_rows, std::span<const Real> global_lower,
                            std::span<const Real> global_upper, std::vector<BranchDecision>& path);

/// As shortenConflictWithRay, for a ray that also needs bounds that learned
/// clauses (#822) or cliques (#1065) set at the node. Each such bound the proof
/// keeps is replaced by its premises, until only path bounds are left. The result
/// holds only where those clauses do, so the caller scopes it. Fails, leaving
/// the path intact, if a premise follows from neither the path nor the given
/// persistent bounds.
bool shortenConflictWithClauseBounds(const LpProblem& global_rows, std::span<const Real> ray,
                                     std::span<const Index> local_rows,
                                     std::span<const Real> global_lower,
                                     std::span<const Real> global_upper,
                                     const ClauseBoundTrail& trail,
                                     std::vector<BranchDecision>& path);

/// Replace the path by the part of it that conditions entailed at the node
/// follow from. Conditions that contradict the model give a conflict that way,
/// scoped as for shortenConflictWithClauseBounds, and failing as it does.
bool resolveThroughClauseBounds(std::span<const BranchDecision> conditions,
                                std::span<const Real> global_lower,
                                std::span<const Real> global_upper, const ClauseBoundTrail& trail,
                                std::vector<BranchDecision>& path);

/// As shortenConflictWithRay, for a ray that also needs bounds that `trail`
/// explains: those propagated at the node, and the reduced-cost fixings and
/// clause bounds they rest on (#828). The bounds the proof keeps are resolved to
/// the branching bounds they follow from, which the trail must record at levels
/// above zero. The scope covers `cutoff` and every reason used.
std::optional<LearnedBoundConflict> shortenConflictWithReasons(const LpProblem& global_rows,
                                                               std::span<const Real> ray,
                                                               std::span<const Index> local_rows,
                                                               const BoundReasonTrail& trail,
                                                               Real cutoff);

struct ReducedCostReason {
    BoundEndpoint endpoint;
    BoundReasonSupports supports;
    BoundReasonScope scope;
};

/// Explain bounds that reduced-cost fixing set from an LP with these unscaled
/// simplex duals. The duals combine the global rows and the cutoff into one
/// inequality, and each bound follows from it and the bounds `trail` explains on
/// the other columns. A bound is left out if a recheck with safe rounding does
/// not give it. That of a continuous column comes back weaker by the rounding.
std::vector<ReducedCostReason> explainReducedCostBounds(const LpProblem& global_rows,
                                                        std::span<const Real> dual,
                                                        std::span<const Index> local_rows,
                                                        const BoundReasonTrail& trail, Real cutoff,
                                                        std::span<const BoundEndpoint> fixings);

/// Prove that c*x + offset is strictly above cutoff in the minimization
/// model's units. The unscaled simplex duals use the opposite row signs to a
/// Farkas ray. On success, keep only the necessary path bounds, as for a ray.
bool shortenConflictWithCutoff(const LpProblem& global_rows, std::span<const Real> dual,
                               std::span<const Index> local_rows,
                               std::span<const Real> global_lower,
                               std::span<const Real> global_upper, Real cutoff,
                               std::vector<BranchDecision>& path);

/// Recheck an LP proof using explained endpoints from a replay of the branch
/// path, then resolve the retained premises through the reason trail. Here
/// weights are a simplex dual for an objective proof or a Farkas ray otherwise.
std::optional<LearnedBoundConflict> checkCombinedLpConflict(
    const LpProblem& global_rows, std::span<const Real> weights, std::span<const Index> local_rows,
    const BoundReasonTrail& trail, BoundReasonScope scope, bool objective_proof);

}  // namespace mipx
