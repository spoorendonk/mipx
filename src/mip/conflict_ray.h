#pragma once

#include "mipx/bound_conflict.h"
#include "mipx/core.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx {

struct BranchDecision;
class DomainPropagator;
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

/// Bounds that reduced-cost fixing set in a propagator that records reasons.
/// Explaining them combines all rows with a nonzero dual, so it waits until a
/// conflict asks (#1064). Keeps what the LP and the caller may change until
/// then: the duals, the local rows and the cutoff. The bounds the reasons rest
/// on are those the trail held before the fixings, which it keeps itself.
class DeferredFixings {
public:
    /// `dp` and `global_rows` must outlive this.
    DeferredFixings(DomainPropagator& dp, const LpProblem* global_rows)
        : dp_(dp), rows_(global_rows) {}

    /// Set the bounds that an LP with these unscaled simplex duals gives under
    /// the cutoff. Safe rounding explains only a slightly weaker bound on a
    /// continuous column, so one weaker by kContinuousSlack is set. At most once,
    /// and `dp` may not go back to a checkpoint from before it. Returns how many
    /// bounds tightened the domain, which are those that explain() counts.
    Int set(std::vector<Real> dual, std::span<const Index> local_rows, Real cutoff,
            std::span<const BoundEndpoint> fixings);

    struct Counts {
        Int explained = 0;
        Int unexplained = 0;
    };
    /// Give the bounds their reasons, as explainReducedCostBounds would have
    /// when they were set. A reason that explains only a weaker bound counts
    /// too. Counts nothing if that is done or none were set.
    Counts explain();

    [[nodiscard]] const BoundReasonTrail& trail() const;

    /// Relative to the bound, or absolute below 1.
    static constexpr Real kContinuousSlack = 1e-6;

private:
    DomainPropagator& dp_;
    const LpProblem* rows_;
    std::vector<Real> dual_;
    std::vector<Index> local_rows_;
    Real cutoff_ = kInf;
    BoundReasonId before_ = kNoBoundReason;  // the first fixing's id
    std::vector<BoundEndpoint> fixings_;     // as set
    std::vector<BoundReasonId> ids_;
};

struct ReducedCostReason {
    BoundEndpoint endpoint;
    std::vector<BoundReasonId> supports;
    BoundReasonScope scope;
};

/// Explain bounds that reduced-cost fixing set from an LP with these unscaled
/// simplex duals. The duals combine the global rows and the cutoff into one
/// inequality, and each bound follows from it and the bounds `trail` explains on
/// the other columns. A bound is left out if a recheck with safe rounding does
/// not give it. That of a continuous column comes back weaker by the rounding.
/// `before` leaves out the bounds that `trail` recorded from that id on.
std::vector<ReducedCostReason> explainReducedCostBounds(const LpProblem& global_rows,
                                                        std::span<const Real> dual,
                                                        std::span<const Index> local_rows,
                                                        const BoundReasonTrail& trail, Real cutoff,
                                                        std::span<const BoundEndpoint> fixings,
                                                        BoundReasonId before = kNoBoundReason);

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
