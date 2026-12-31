#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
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

using BoundReasonId = std::uint32_t;
inline constexpr BoundReasonId kNoBoundReason = static_cast<BoundReasonId>(-1);
/// No term of an activity sum is left out of its supports.
inline constexpr std::size_t kNoExcludedTerm = static_cast<std::size_t>(-1);

// A view of the reasons that a deduction rests on. All deductions from one
// activity sum share its ids. Each skips the target term when taking the
// residual, and zero terms use kNoBoundReason. The view of a recorded reason
// holds until the trail records or drops another one.
class BoundReasonSupports {
public:
    BoundReasonSupports() = default;
    BoundReasonSupports(std::span<const BoundReasonId> supports,
                        std::size_t excluded = kNoExcludedTerm)
        : supports_(supports), excluded_(excluded) {}

    [[nodiscard]] auto ids() const {
        return std::views::iota(std::size_t{0}, supports_.size()) |
               std::views::filter([supports = supports_, excluded = excluded_](std::size_t k) {
                   return k != excluded && supports[k] != kNoBoundReason;
               }) |
               std::views::transform([supports = supports_](std::size_t k) { return supports[k]; });
    }

private:
    std::span<const BoundReasonId> supports_;
    std::size_t excluded_ = kNoExcludedTerm;
};

/// Where the trail holds the supports of a reason: a run of its ids, less the one
/// of the excluded term.
struct BoundReasonSupportRun {
    std::size_t begin = 0;
    std::size_t excluded = kNoExcludedTerm;
    Index count = 0;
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
    std::vector<BoundReasonId> supports;
    BoundReasonScope scope;
};

struct BoundContradiction {
    BoundReasonSource source;
    Index source_index;
    BoundReasonScope scope;
    BoundReasonSupports supports;
};

/// What recording reasons takes, and resolving conflicts through them, summed
/// over all the trails that count into it, from any thread.
struct BoundReasonWork {
    /// Domains loaded, the bounds recorded in them and the supports stored.
    std::atomic<std::uint64_t> loads = 0;
    std::atomic<std::uint64_t> bounds = 0;
    std::atomic<std::uint64_t> supports = 0;
    /// Supports read for the scope and level of the bounds that rest on them.
    std::atomic<std::uint64_t> scanned = 0;
    /// Conditions that conflict analysis took up.
    std::atomic<std::uint64_t> analyzed = 0;

    void reset() {
        for (auto* counter : {&loads, &bounds, &supports, &scanned, &analyzed}) {
            counter->store(0, std::memory_order_relaxed);
        }
    }
};

// IDs name immutable snapshots of endpoints. They remain valid until the
// checkpoint that created them is popped or the domain is loaded again.
//
// The model's own bounds have the first ids, two a column, and take no entry:
// a propagator is loaded at most nodes, and most columns keep those bounds. The
// supports of all entries lie one after the other in one array, so recording a
// bound allocates nothing once the arrays have grown.
class BoundReasonTrail {
public:
    [[nodiscard]] BoundReasonId current(Index col, bool is_upper) const {
        return current_[col][is_upper];
    }
    [[nodiscard]] BoundReason reason(BoundReasonId id) const {
        if (isModel(id)) {
            return {.endpoint = modelBound(id),
                    .source = BoundReasonSource::Model,
                    .source_index = -1,
                    .level = 0,
                    .scope = {},
                    .supports = {},
                    .previous = kNoBoundReason};
        }
        const auto& entry = entryOf(id);
        return {.endpoint = entry.endpoint,
                .source = entry.source,
                .source_index = entry.source_index,
                .level = entry.level,
                .scope = entry.scope,
                .supports = view(entry.supports),
                .previous = entry.previous};
    }
    [[nodiscard]] std::size_t size() const { return num_model_ + entries_.size(); }
    /// The strongest bound recorded on this side that is not local to the node.
    /// The model's own bound always is one. `before` leaves out the bounds
    /// recorded from that id on.
    [[nodiscard]] BoundReasonId explained(Index col, bool is_upper,
                                          BoundReasonId before = kNoBoundReason) const;
    /// The weakest such bound that still implies `value`, if there is one.
    [[nodiscard]] BoundReasonId explaining(Index col, bool is_upper, Real value) const;
    /// Like that of a reason, its view of the supports is only good until the
    /// trail changes.
    [[nodiscard]] std::optional<BoundContradiction> contradiction() const {
        if (!contradiction_) {
            return std::nullopt;
        }
        return BoundContradiction{.source = contradiction_->source,
                                  .source_index = contradiction_->source_index,
                                  .scope = contradiction_->scope,
                                  .supports = view(contradiction_->supports)};
    }
    /// The column takes fractional values, so the negation of one of its
    /// bounds is a strict inequality and no bound of a domain can hold it.
    [[nodiscard]] bool isContinuous(Index col) const {
        return types_[col] == VarType::Continuous || types_[col] == VarType::SemiContinuous;
    }
    /// A bound still waits for its reason (DomainPropagator::setDeferredBound),
    /// so nothing may be concluded from the trail.
    [[nodiscard]] bool hasDeferred() const { return first_deferred_ < size(); }
    /// Conflict analysis took up this many conditions.
    void countAnalyzed(std::size_t conditions) const {
        count(&BoundReasonWork::analyzed, conditions);
    }

private:
    friend class DomainPropagator;

    using Supports = BoundReasonSupportRun;

    struct Entry {
        BoundEndpoint endpoint;
        BoundReasonScope scope;
        Supports supports;
        Index source_index;
        Int level;
        BoundReasonSource source;
        BoundReasonId previous;
    };

    struct Contradiction {
        BoundReasonSource source;
        Index source_index;
        BoundReasonScope scope;
        Supports supports;
    };

    struct ActivitySummary {
        std::size_t local_term = kNoExcludedTerm;
        bool another_local = false;
        std::size_t cutoff_term = kNoExcludedTerm;
        Real cutoff = kInf;
        Real next_cutoff = kInf;
        std::size_t level_term = kNoExcludedTerm;
        Int level = std::numeric_limits<Int>::lowest();
        Int next_level = std::numeric_limits<Int>::lowest();
    };

    // The summary is only needed during one propagation visit. The IDs can
    // outlive the visit in any reasons that used the activity.
    struct ActivitySupports {
        Supports ids;
        std::optional<ActivitySummary> summary = std::nullopt;
    };

    [[nodiscard]] bool isModel(BoundReasonId id) const { return id < num_model_; }
    [[nodiscard]] BoundEndpoint modelBound(BoundReasonId id) const {
        const auto col = static_cast<Index>(id / 2);
        const bool is_upper = id % 2 != 0;
        return {col, is_upper, is_upper ? model_upper_[col] : model_lower_[col]};
    }
    [[nodiscard]] const Entry& entryOf(BoundReasonId id) const { return entries_[id - num_model_]; }
    [[nodiscard]] Entry& entryOf(BoundReasonId id) { return entries_[id - num_model_]; }
    [[nodiscard]] BoundEndpoint endpointOf(BoundReasonId id) const {
        return isModel(id) ? modelBound(id) : entryOf(id).endpoint;
    }
    [[nodiscard]] std::span<const BoundReasonId> allIds(const Supports& supports) const {
        return std::span(supports_).subspan(supports.begin,
                                            static_cast<std::size_t>(supports.count));
    }
    [[nodiscard]] BoundReasonSupports view(const Supports& supports) const {
        return {allIds(supports), supports.excluded};
    }

    void load(std::span<const Real> lower, std::span<const Real> upper,
              std::span<const VarType> types);
    void pushCheckpoint();
    void popCheckpoint();

    /// Add supports, of which none may lie in supports_ itself.
    Supports store(std::span<const BoundReasonId> supports);
    Supports store(std::initializer_list<BoundReasonId> supports) {
        return store(std::span(supports.begin(), supports.size()));
    }
    /// Or add them one by one: those added since beginSupports().
    [[nodiscard]] std::size_t beginSupports() const { return supports_.size(); }
    void addSupport(BoundReasonId id) { supports_.push_back(id); }
    [[nodiscard]] Supports endSupports(std::size_t begin) const {
        count(&BoundReasonWork::supports, supports_.size() - begin);
        return {.begin = begin, .count = static_cast<Index>(supports_.size() - begin)};
    }

    BoundReasonId record(BoundEndpoint endpoint, BoundReasonSource source, Supports supports = {},
                         Index source_index = -1, BoundReasonScope scope = {}, Int level = 0,
                         bool applied = true);
    void recordActivity(BoundEndpoint endpoint, BoundReasonSource source,
                        ActivitySupports& activity, std::size_t excluded, Index source_index,
                        BoundReasonScope scope, Int level);
    [[nodiscard]] ActivitySummary summarizeActivity(const Supports& supports) const;
    BoundReasonId append(BoundEndpoint endpoint, BoundReasonSource source, Supports supports,
                         Index source_index, BoundReasonScope scope, Int level, bool applied);
    void fail(BoundReasonSource source, Supports supports, Index source_index = -1,
              BoundReasonScope scope = {});
    /// Before a deferred bound of a continuous column: an unused entry that
    /// settle() turns into the weaker bound a reason explains, if it does not
    /// explain the one in use.
    void reserveWeaker(Index col, bool is_upper);
    void settle(std::span<const BoundReasonId> ids,
                std::span<const std::optional<DeferredBoundReason>> reasons, Int opaque_level);
    static void inheritActivity(const ActivitySummary& summary, std::size_t excluded,
                                BoundReasonScope& scope, Int& level);
    /// Take in the scope of a support, and its level if one is given.
    void inherit(BoundReasonId support, BoundReasonScope& scope, Int* level = nullptr) const;

    void count(std::atomic<std::uint64_t> BoundReasonWork::* counter, std::size_t amount) const {
        if (work_ != nullptr) {
            (work_->*counter).fetch_add(amount, std::memory_order_relaxed);
        }
    }

    struct Checkpoint {
        std::size_t entries;
        std::size_t supports;
        std::optional<Contradiction> contradiction;
    };

    std::vector<Real> model_lower_;
    std::vector<Real> model_upper_;
    std::vector<VarType> types_;
    std::size_t num_model_ = 0;  // the ids of the model's bounds, before any entry's
    std::vector<std::array<BoundReasonId, 2>> current_;
    std::vector<Entry> entries_;
    std::vector<BoundReasonId> supports_;
    std::optional<Contradiction> contradiction_;
    std::vector<Checkpoint> checkpoints_;
    std::size_t first_deferred_ = kNoExcludedTerm;
    BoundReasonWork* work_ = nullptr;
};

}  // namespace mipx
