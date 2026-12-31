#include "mipx/bound_reasons.h"

#include <algorithm>
#include <utility>

namespace mipx {

namespace {

constexpr std::size_t kNoDeferred = static_cast<std::size_t>(-1);

void inheritScope(BoundReasonScope& scope, const BoundReasonScope& dependency) {
    scope.node_local |= dependency.node_local;
    scope.cutoff = std::min(scope.cutoff, dependency.cutoff);
}

}  // namespace

void BoundReasonTrail::load(std::span<const Real> lower, std::span<const Real> upper,
                            std::span<const VarType> types) {
    model_lower_.assign(lower.begin(), lower.end());
    model_upper_.assign(upper.begin(), upper.end());
    types_.assign(types.begin(), types.end());
    num_model_ = 2 * lower.size();
    current_.resize(lower.size());
    for (std::size_t col = 0; col < current_.size(); ++col) {
        const auto id = static_cast<BoundReasonId>(2 * col);
        current_[col] = {id, id + 1};
    }
    entries_.clear();
    supports_.clear();
    contradiction_.reset();
    checkpoints_.clear();
    first_deferred_ = kNoDeferred;
}

BoundReasonId BoundReasonTrail::explained(Index col, bool is_upper, BoundReasonId before) const {
    auto id = current(col, is_upper);
    while (!isModel(id) && (id >= before || entryOf(id).scope.node_local)) {
        id = entryOf(id).previous;
    }
    return id < before ? id : kNoBoundReason;
}

BoundReasonId BoundReasonTrail::explaining(Index col, bool is_upper, Real value) const {
    const auto implies = [&](Real bound) { return is_upper ? bound <= value : bound >= value; };
    auto found = kNoBoundReason;
    auto id = current(col, is_upper);
    for (; !isModel(id); id = entryOf(id).previous) {
        const auto& entry = entryOf(id);
        if (!implies(entry.endpoint.value)) {
            return found;
        }
        if (!entry.scope.node_local) {
            found = id;
        }
    }
    return implies(modelBound(id).value) ? id : found;
}

void BoundReasonTrail::pushCheckpoint() {
    checkpoints_.push_back({entries_.size(), supports_.size(), contradiction_});
}

void BoundReasonTrail::popCheckpoint() {
    const auto& checkpoint = checkpoints_.back();
    while (entries_.size() > checkpoint.entries) {
        const auto& entry = entries_.back();
        auto& current_id = current_[entry.endpoint.col][entry.endpoint.is_upper];
        if (current_id == size() - 1) {
            current_id = entry.previous;
        }
        entries_.pop_back();
    }
    supports_.resize(checkpoint.supports);
    if (first_deferred_ >= size()) {
        first_deferred_ = kNoDeferred;
    }
    contradiction_ = checkpoint.contradiction;
    checkpoints_.pop_back();
}

BoundReasonTrail::Supports BoundReasonTrail::store(std::span<const BoundReasonId> supports) {
    const auto begin = beginSupports();
    supports_.insert(supports_.end(), supports.begin(), supports.end());
    return endSupports(begin);
}

void BoundReasonTrail::inherit(BoundReasonId support, BoundReasonScope& scope, Int* level) const {
    // The model's bounds hold at every node, at level zero.
    const auto* entry = isModel(support) ? nullptr : &entryOf(support);
    if (entry != nullptr) {
        inheritScope(scope, entry->scope);
    }
    if (level != nullptr) {
        *level = std::max(*level, entry != nullptr ? entry->level : 0);
    }
}

BoundReasonId BoundReasonTrail::record(BoundEndpoint endpoint, BoundReasonSource source,
                                       Supports supports, Index source_index,
                                       BoundReasonScope scope, Int level, bool applied) {
    count(&BoundReasonWork::scanned, static_cast<std::size_t>(supports.count));
    for (const auto support : view(supports).ids()) {
        inherit(support, scope, &level);
    }
    return append(endpoint, source, supports, source_index, scope, level, applied);
}

BoundReasonTrail::ActivitySummary BoundReasonTrail::summarizeActivity(
    const Supports& supports) const {
    ActivitySummary summary;
    const auto ids = allIds(supports);
    count(&BoundReasonWork::scanned, ids.size());
    for (std::size_t k = 0; k < ids.size(); ++k) {
        if (ids[k] == kNoBoundReason) {
            continue;
        }
        BoundReasonScope scope;
        Int level = 0;
        if (!isModel(ids[k])) {
            const auto& entry = entryOf(ids[k]);
            scope = entry.scope;
            level = entry.level;
        }
        if (scope.node_local) {
            summary.another_local = summary.local_term != kNoExcludedTerm;
            summary.local_term = k;
        }
        // A tie can occupy the runner-up slot: excluding the first extremum
        // then leaves the same value from a different term.
        if (scope.cutoff < summary.cutoff) {
            summary.next_cutoff = summary.cutoff;
            summary.cutoff = scope.cutoff;
            summary.cutoff_term = k;
        } else if (scope.cutoff < summary.next_cutoff) {
            summary.next_cutoff = scope.cutoff;
        }
        if (level > summary.level) {
            summary.next_level = summary.level;
            summary.level = level;
            summary.level_term = k;
        } else if (level > summary.next_level) {
            summary.next_level = level;
        }
    }
    return summary;
}

void BoundReasonTrail::inheritActivity(const ActivitySummary& summary, std::size_t excluded,
                                       BoundReasonScope& scope, Int& level) {
    scope.node_local |= summary.another_local ||
                        (summary.local_term != kNoExcludedTerm && summary.local_term != excluded);
    scope.cutoff = std::min(scope.cutoff,
                            summary.cutoff_term == excluded ? summary.next_cutoff : summary.cutoff);
    level = std::max(level, summary.level_term == excluded ? summary.next_level : summary.level);
}

void BoundReasonTrail::recordActivity(BoundEndpoint endpoint, BoundReasonSource source,
                                      ActivitySupports& activity, std::size_t excluded,
                                      Index source_index, BoundReasonScope scope, Int level) {
    if (!activity.summary) {
        activity.summary = summarizeActivity(activity.ids);
    }
    inheritActivity(*activity.summary, excluded, scope, level);
    auto supports = activity.ids;
    supports.excluded = excluded;
    append(endpoint, source, supports, source_index, scope, level, true);
}

BoundReasonId BoundReasonTrail::append(BoundEndpoint endpoint, BoundReasonSource source,
                                       Supports supports, Index source_index,
                                       BoundReasonScope scope, Int level, bool applied) {
    auto& current_id = current_[endpoint.col][endpoint.is_upper];
    const auto id = static_cast<BoundReasonId>(size());
    count(&BoundReasonWork::bounds, 1);
    entries_.push_back({.endpoint = endpoint,
                        .scope = scope,
                        .supports = supports,
                        .source_index = source_index,
                        .level = level,
                        .source = source,
                        .previous = current_id});
    if (applied) {
        current_id = id;
    }
    return id;
}

void BoundReasonTrail::fail(BoundReasonSource source, Supports supports, Index source_index,
                            BoundReasonScope scope) {
    for (const auto support : view(supports).ids()) {
        inherit(support, scope);
    }
    contradiction_ = Contradiction{source, source_index, scope, supports};
}

void BoundReasonTrail::reserveWeaker(Index col, bool is_upper) {
    // Opaque and local to the node, so no reader of the chain takes it.
    append(endpointOf(current(col, is_upper)), BoundReasonSource::Opaque, {}, -1,
           {.node_local = true}, 0, true);
}

void BoundReasonTrail::settle(std::span<const BoundReasonId> ids,
                              std::span<const std::optional<DeferredBoundReason>> reasons,
                              Int opaque_level) {
    for (std::size_t k = 0; k < ids.size(); ++k) {
        auto& entry = entryOf(ids[k]);
        const auto& reason = reasons[k];
        const auto [col, is_upper, value] = entry.endpoint;
        const auto implies = [upper = is_upper](Real bound, Real other) {
            return upper ? bound <= other : bound >= other;
        };
        if (reason && implies(reason->value, value)) {
            entry.supports = store(reason->supports);
            inheritScope(entry.scope, reason->scope);
            continue;
        }
        if (reason && isContinuous(col)) {
            // No bound rests on the reserved entry, so its value may change.
            auto& weaker = entryOf(entry.previous);
            if (!implies(weaker.endpoint.value, reason->value)) {
                weaker.endpoint.value = reason->value;
                weaker.source = entry.source;
                weaker.scope = reason->scope;
                weaker.supports = store(reason->supports);
            }
        }
        entry.source = BoundReasonSource::Opaque;
        entry.scope.node_local = true;
        entry.level = opaque_level;
    }
    // A checkpoint set after the bounds must not take their supports with it.
    for (auto& checkpoint : checkpoints_) {
        if (num_model_ + checkpoint.entries > first_deferred_) {
            checkpoint.supports = supports_.size();
        }
    }
    // A bound takes the highest level and the narrowest scope of its supports,
    // and a deferred one was recorded with the lowest and widest it can have.
    // So what is stored needs only to take in its supports again, in order. The
    // bounds that one row visit gave share their ids, whose summary is reused.
    std::optional<std::size_t> summarized;
    ActivitySummary summary;
    for (auto id = first_deferred_; id < size(); ++id) {
        auto& entry = entryOf(static_cast<BoundReasonId>(id));
        const auto& supports = entry.supports;
        if (supports.count == 0) {
            continue;
        }
        if (supports.count == 1) {  // as rounding has
            count(&BoundReasonWork::scanned, 1);
            for (const auto support : view(supports).ids()) {
                inherit(support, entry.scope, &entry.level);
            }
            continue;
        }
        if (summarized != supports.begin) {
            summarized = supports.begin;
            summary = summarizeActivity(supports);
        }
        inheritActivity(summary, supports.excluded, entry.scope, entry.level);
    }
    if (contradiction_) {
        for (const auto support : view(contradiction_->supports).ids()) {
            inherit(support, contradiction_->scope);
        }
    }
    first_deferred_ = kNoDeferred;
}

}  // namespace mipx
