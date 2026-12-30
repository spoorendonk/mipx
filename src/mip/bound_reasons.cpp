#include "mipx/bound_reasons.h"

#include <algorithm>
#include <utility>

namespace mipx {

namespace {

void inheritScope(BoundReasonScope& scope, const BoundReasonScope& dependency) {
    scope.node_local |= dependency.node_local;
    scope.cutoff = std::min(scope.cutoff, dependency.cutoff);
}

}  // namespace

BoundReasonSupports::BoundReasonSupports(std::initializer_list<BoundReasonId> supports)
    : BoundReasonSupports(std::vector<BoundReasonId>(supports)) {}

BoundReasonSupports::BoundReasonSupports(std::vector<BoundReasonId> supports)
    : snapshot_(std::make_shared<const std::vector<BoundReasonId>>(std::move(supports))) {}

BoundReasonSupports::BoundReasonSupports(Snapshot snapshot, std::size_t excluded)
    : snapshot_(std::move(snapshot)), excluded_(excluded) {}

void BoundReasonTrail::load(std::span<const Real> lower, std::span<const Real> upper,
                            std::span<const VarType> types) {
    current_.assign(lower.size(), {kNoBoundReason, kNoBoundReason});
    continuous_.resize(types.size());
    std::ranges::transform(types, continuous_.begin(), [](VarType type) {
        return type == VarType::Continuous || type == VarType::SemiContinuous;
    });
    reasons_.clear();
    contradiction_.reset();
    checkpoints_.clear();
    first_deferred_ = kNoBoundReason;
    for (Index col = 0; col < static_cast<Index>(lower.size()); ++col) {
        record({col, false, lower[col]}, BoundReasonSource::Model);
        record({col, true, upper[col]}, BoundReasonSource::Model);
    }
}

BoundReasonId BoundReasonTrail::explained(Index col, bool is_upper, BoundReasonId before) const {
    auto id = current(col, is_upper);
    while (id != kNoBoundReason && (id >= before || reasons_[id].scope.node_local)) {
        id = reasons_[id].previous;
    }
    return id;
}

BoundReasonId BoundReasonTrail::explaining(Index col, bool is_upper, Real value) const {
    auto found = kNoBoundReason;
    for (auto id = current(col, is_upper); id != kNoBoundReason; id = reasons_[id].previous) {
        const auto& reason = reasons_[id];
        if (is_upper ? reason.endpoint.value > value : reason.endpoint.value < value) {
            break;
        }
        if (!reason.scope.node_local) {
            found = id;
        }
    }
    return found;
}

void BoundReasonTrail::pushCheckpoint() {
    checkpoints_.push_back({reasons_.size(), contradiction_});
}

void BoundReasonTrail::popCheckpoint() {
    auto& checkpoint = checkpoints_.back();
    while (reasons_.size() > checkpoint.size) {
        const auto& entry = reasons_.back();
        auto& current_id = current_[entry.endpoint.col][entry.endpoint.is_upper];
        if (current_id == reasons_.size() - 1) {
            current_id = entry.previous;
        }
        reasons_.pop_back();
    }
    if (first_deferred_ >= reasons_.size()) {
        first_deferred_ = kNoBoundReason;
    }
    contradiction_ = std::move(checkpoint.contradiction);
    checkpoints_.pop_back();
}

BoundReasonId BoundReasonTrail::record(BoundEndpoint endpoint, BoundReasonSource source,
                                       BoundReasonSupports supports, Index source_index,
                                       BoundReasonScope scope, Int level, bool applied) {
    for (const auto support : supports.ids()) {
        inheritScope(scope, reasons_[support].scope);
        level = std::max(level, reasons_[support].level);
    }
    return append(endpoint, source, std::move(supports), source_index, scope, level, applied);
}

BoundReasonTrail::ActivitySummary BoundReasonTrail::summarizeActivity(
    const std::vector<BoundReasonId>& ids) const {
    ActivitySummary summary;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        if (ids[k] == kNoBoundReason) {
            continue;
        }
        const auto& reason = reasons_[ids[k]];
        if (reason.scope.node_local) {
            summary.another_local = summary.local_term != kNoBoundReason;
            summary.local_term = k;
        }
        // A tie can occupy the runner-up slot: excluding the first extremum
        // then leaves the same value from a different term.
        if (reason.scope.cutoff < summary.cutoff) {
            summary.next_cutoff = summary.cutoff;
            summary.cutoff = reason.scope.cutoff;
            summary.cutoff_term = k;
        } else if (reason.scope.cutoff < summary.next_cutoff) {
            summary.next_cutoff = reason.scope.cutoff;
        }
        if (reason.level > summary.level) {
            summary.next_level = summary.level;
            summary.level = reason.level;
            summary.level_term = k;
        } else if (reason.level > summary.next_level) {
            summary.next_level = reason.level;
        }
    }
    return summary;
}

void BoundReasonTrail::inheritActivity(const ActivitySummary& summary, std::size_t excluded,
                                       BoundReasonScope& scope, Int& level) {
    scope.node_local |= summary.another_local ||
                        (summary.local_term != kNoBoundReason && summary.local_term != excluded);
    scope.cutoff = std::min(scope.cutoff,
                            summary.cutoff_term == excluded ? summary.next_cutoff : summary.cutoff);
    level = std::max(level, summary.level_term == excluded ? summary.next_level : summary.level);
}

void BoundReasonTrail::recordActivity(BoundEndpoint endpoint, BoundReasonSource source,
                                      ActivitySupports& activity, std::size_t excluded,
                                      Index source_index, BoundReasonScope scope, Int level) {
    if (!activity.summary) {
        activity.summary = activity.ids ? summarizeActivity(*activity.ids) : ActivitySummary{};
    }
    inheritActivity(*activity.summary, excluded, scope, level);
    append(endpoint, source, {activity.ids, excluded}, source_index, scope, level, true);
}

BoundReasonId BoundReasonTrail::append(BoundEndpoint endpoint, BoundReasonSource source,
                                       BoundReasonSupports supports, Index source_index,
                                       BoundReasonScope scope, Int level, bool applied) {
    auto& current_id = current_[endpoint.col][endpoint.is_upper];
    const auto id = reasons_.size();
    reasons_.push_back(
        {endpoint, source, source_index, level, scope, std::move(supports), current_id});
    if (applied) {
        current_id = id;
    }
    return id;
}

void BoundReasonTrail::fail(BoundReasonSource source, BoundReasonSupports supports,
                            Index source_index, BoundReasonScope scope) {
    for (const auto support : supports.ids()) {
        inheritScope(scope, reasons_[support].scope);
    }
    contradiction_ = BoundContradiction{source, source_index, scope, std::move(supports)};
}

void BoundReasonTrail::reserveWeaker(Index col, bool is_upper) {
    // Opaque and local to the node, so no reader of the chain takes it.
    append(reasons_[current(col, is_upper)].endpoint, BoundReasonSource::Opaque, {}, -1,
           {.node_local = true}, 0, true);
}

void BoundReasonTrail::settle(std::span<const BoundReasonId> ids,
                              std::span<const std::optional<DeferredBoundReason>> reasons,
                              Int opaque_level) {
    for (std::size_t k = 0; k < ids.size(); ++k) {
        auto& entry = reasons_[ids[k]];
        const auto& reason = reasons[k];
        const auto [col, is_upper, value] = entry.endpoint;
        const auto implies = [upper = is_upper](Real bound, Real other) {
            return upper ? bound <= other : bound >= other;
        };
        if (reason && implies(reason->value, value)) {
            entry.supports = reason->supports;
            inheritScope(entry.scope, reason->scope);
            continue;
        }
        if (reason && isContinuous(col)) {
            // No bound rests on the reserved entry, so its value may change.
            auto& weaker = reasons_[entry.previous];
            if (!implies(weaker.endpoint.value, reason->value)) {
                weaker.endpoint.value = reason->value;
                weaker.source = entry.source;
                weaker.scope = reason->scope;
                weaker.supports = reason->supports;
            }
        }
        entry.source = BoundReasonSource::Opaque;
        entry.scope.node_local = true;
        entry.level = opaque_level;
    }
    // A bound takes the highest level and the narrowest scope of its supports,
    // and a deferred one was recorded with the lowest and widest it can have.
    // So what is stored needs only to take in its supports again, in order. The
    // bounds that one row visit gave share a snapshot, whose summary is reused.
    const std::vector<BoundReasonId>* summarized = nullptr;
    ActivitySummary summary;
    for (auto id = first_deferred_; id < reasons_.size(); ++id) {
        auto& entry = reasons_[id];
        const auto& supports = entry.supports;
        if (!supports.snapshot_ || supports.snapshot_->empty()) {
            continue;
        }
        if (supports.snapshot_->size() == 1) {  // as rounding has
            for (const auto support : supports.ids()) {
                inheritScope(entry.scope, reasons_[support].scope);
                entry.level = std::max(entry.level, reasons_[support].level);
            }
            continue;
        }
        if (supports.snapshot_.get() != summarized) {
            summarized = supports.snapshot_.get();
            summary = summarizeActivity(*summarized);
        }
        inheritActivity(summary, supports.excluded_, entry.scope, entry.level);
    }
    if (contradiction_) {
        for (const auto support : contradiction_->supports.ids()) {
            inheritScope(contradiction_->scope, reasons_[support].scope);
        }
    }
    first_deferred_ = kNoBoundReason;
}

}  // namespace mipx
