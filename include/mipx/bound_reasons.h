#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace mipx {

struct BoundEndpoint {
    Index col;
    bool is_upper;
    Real value;
};

enum class BoundReasonSource {
    Model,
    Branch,
    Opaque,
    IntegerRounding,
    Row,
    Implication,
    Clique,
    Objective,
    ReducedCost,
    LearnedClause,
    Crossing
};

// Local rows restrict reuse to the current node. Cutoff proofs also require
// a cutoff at least as strong, even when the rows they use are all global.
struct BoundReasonScope {
    bool node_local = false;
    Real cutoff = kInf;
};

using BoundReasonId = std::size_t;
inline constexpr BoundReasonId kNoBoundReason = static_cast<BoundReasonId>(-1);

// All deductions from one activity sum can share its snapshot. Each skips
// the target term when taking the residual, and zero terms use kNoBoundReason.
class BoundReasonSupports {
public:
    using Snapshot = std::shared_ptr<const std::vector<BoundReasonId>>;

    BoundReasonSupports() = default;
    BoundReasonSupports(std::initializer_list<BoundReasonId> supports);
    BoundReasonSupports(std::vector<BoundReasonId> supports);
    BoundReasonSupports(Snapshot snapshot, std::size_t excluded = kNoBoundReason);

    [[nodiscard]] auto ids() const {
        const auto snapshot = snapshot_ ? std::span<const BoundReasonId>{*snapshot_}
                                        : std::span<const BoundReasonId>{};
        return std::views::iota(std::size_t{0}, snapshot.size()) |
               std::views::filter([snapshot, excluded = excluded_](std::size_t k) {
                   return k != excluded && snapshot[k] != kNoBoundReason;
               }) |
               std::views::transform([snapshot](std::size_t k) { return snapshot[k]; });
    }

private:
    friend class BoundReasonTrail;

    Snapshot snapshot_;
    std::size_t excluded_ = kNoBoundReason;
};

struct BoundReason {
    BoundEndpoint endpoint;
    BoundReasonSource source;
    Index source_index;
    Int level;
    BoundReasonScope scope;
    BoundReasonSupports supports;
    BoundReasonId previous;
};

/// The reason of a bound that was recorded without one. It may explain only a
/// weaker `value` than the one recorded.
struct DeferredBoundReason {
    Real value;
    BoundReasonSupports supports;
    BoundReasonScope scope;
};

struct BoundContradiction {
    BoundReasonSource source;
    Index source_index;
    BoundReasonScope scope;
    BoundReasonSupports supports;
};

// IDs name immutable snapshots of endpoints. They remain valid until the
// checkpoint that created them is popped or the domain is loaded again.
class BoundReasonTrail {
public:
    [[nodiscard]] BoundReasonId current(Index col, bool is_upper) const {
        return current_[col][is_upper];
    }
    [[nodiscard]] const BoundReason& reason(BoundReasonId id) const { return reasons_[id]; }
    [[nodiscard]] std::size_t size() const { return reasons_.size(); }
    /// The strongest bound recorded on this side that is not local to the node.
    /// The model's own bound always is one. `before` leaves out the bounds
    /// recorded from that id on.
    [[nodiscard]] BoundReasonId explained(Index col, bool is_upper,
                                          BoundReasonId before = kNoBoundReason) const;
    /// The weakest such bound that still implies `value`, if there is one.
    [[nodiscard]] BoundReasonId explaining(Index col, bool is_upper, Real value) const;
    [[nodiscard]] const std::optional<BoundContradiction>& contradiction() const {
        return contradiction_;
    }
    /// The column takes fractional values, so the negation of one of its
    /// bounds is a strict inequality and no bound of a domain can hold it.
    [[nodiscard]] bool isContinuous(Index col) const { return continuous_[col]; }
    /// A bound still waits for its reason (DomainPropagator::setDeferredBound),
    /// so nothing may be concluded from the trail.
    [[nodiscard]] bool hasDeferred() const { return first_deferred_ < reasons_.size(); }

private:
    friend class DomainPropagator;

    struct ActivitySummary {
        std::size_t local_term = kNoBoundReason;
        bool another_local = false;
        std::size_t cutoff_term = kNoBoundReason;
        Real cutoff = kInf;
        Real next_cutoff = kInf;
        std::size_t level_term = kNoBoundReason;
        Int level = std::numeric_limits<Int>::lowest();
        Int next_level = std::numeric_limits<Int>::lowest();
    };

    // The summary is only needed during one propagation visit. The IDs can
    // outlive the visit in any reasons that used the activity.
    struct ActivitySupports {
        BoundReasonSupports::Snapshot ids;
        std::optional<ActivitySummary> summary = std::nullopt;
    };

    void load(std::span<const Real> lower, std::span<const Real> upper,
              std::span<const VarType> types);
    void pushCheckpoint();
    void popCheckpoint();
    BoundReasonId record(BoundEndpoint endpoint, BoundReasonSource source,
                         BoundReasonSupports supports = {}, Index source_index = -1,
                         BoundReasonScope scope = {}, Int level = 0, bool applied = true);
    void recordActivity(BoundEndpoint endpoint, BoundReasonSource source,
                        ActivitySupports& activity, std::size_t excluded, Index source_index,
                        BoundReasonScope scope, Int level);
    [[nodiscard]] ActivitySummary summarizeActivity(const std::vector<BoundReasonId>& ids) const;
    BoundReasonId append(BoundEndpoint endpoint, BoundReasonSource source,
                         BoundReasonSupports supports, Index source_index, BoundReasonScope scope,
                         Int level, bool applied);
    void fail(BoundReasonSource source, BoundReasonSupports supports, Index source_index = -1,
              BoundReasonScope scope = {});
    /// Before a deferred bound of a continuous column: an unused entry that
    /// settle() turns into the weaker bound a reason explains, if it does not
    /// explain the one in use.
    void reserveWeaker(Index col, bool is_upper);
    void settle(std::span<const BoundReasonId> ids,
                std::span<const std::optional<DeferredBoundReason>> reasons, Int opaque_level);
    static void inheritActivity(const ActivitySummary& summary, std::size_t excluded,
                                BoundReasonScope& scope, Int& level);

    struct Checkpoint {
        std::size_t size;
        std::optional<BoundContradiction> contradiction;
    };

    std::vector<std::array<BoundReasonId, 2>> current_;
    std::vector<bool> continuous_;
    std::vector<BoundReason> reasons_;
    std::optional<BoundContradiction> contradiction_;
    std::vector<Checkpoint> checkpoints_;
    BoundReasonId first_deferred_ = kNoBoundReason;
};

}  // namespace mipx
