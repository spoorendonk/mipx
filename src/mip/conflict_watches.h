#pragma once

#include "mipx/bnb_node.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

/// Learned conflicts, each listed at the endpoints of two of its literals. The
/// owner keeps each literal buffer valid and unchanged until it removes the
/// conflict.
class ConflictWatchLists {
public:
    /// Increases from one conflict to the next that is added.
    using Id = std::uint64_t;
    /// Names a conflict until it is removed.
    using Slot = std::uint32_t;

    [[nodiscard]] Id id(Slot slot) const { return conflicts_[slot].id; }

protected:
    struct Conflict {
        std::span<const BranchDecision> literals;
        Id id = 0;
        Real tolerance = 0.0;
        // The watched literals, and where their lists have them. A conflict
        // with one literal has it twice and is listed once.
        std::array<std::uint32_t, 2> watches{};
        std::array<std::uint32_t, 2> places{};
        std::uint64_t queued = 0;
        bool listed = false;
    };
    struct Watcher {
        Real bound;
        Slot slot;
        std::uint32_t which;
    };

    [[nodiscard]] static std::size_t endpoint(Index col, bool is_upper) {
        return 2 * static_cast<std::size_t>(col) + (is_upper ? 1 : 0);
    }

    Slot insert(Id id, std::span<const BranchDecision> literals, Real tolerance) {
        if (free_.empty()) {
            free_.push_back(static_cast<Slot>(conflicts_.size()));
            conflicts_.emplace_back();
        }
        const Slot slot = free_.back();
        free_.pop_back();
        conflicts_[slot] = {.literals = literals, .id = id, .tolerance = tolerance};
        return slot;
    }

    void release(Slot slot) {
        conflicts_[slot] = {};
        free_.push_back(slot);
    }

    void list(Slot slot, std::uint32_t first, std::uint32_t second) {
        conflicts_[slot].listed = true;
        link(slot, 0, first);
        conflicts_[slot].watches[1] = second;
        if (second != first) {
            link(slot, 1, second);
        }
    }

    void unlist(Slot slot) {
        Conflict& conflict = conflicts_[slot];
        unlink(slot, 0);
        if (conflict.watches[1] != conflict.watches[0]) {
            unlink(slot, 1);
        }
        conflict.listed = false;
    }

    /// Only for a conflict with two watches.
    void moveWatch(Slot slot, std::uint32_t which, std::size_t literal) {
        unlink(slot, which);
        link(slot, which, static_cast<std::uint32_t>(literal));
    }

    [[nodiscard]] std::span<const Watcher> watchers(Index col, bool is_upper) const {
        const auto at = endpoint(col, is_upper);
        return at < lists_.size() ? std::span<const Watcher>(lists_[at])
                                  : std::span<const Watcher>{};
    }

    std::vector<Conflict> conflicts_;
    std::vector<std::vector<Watcher>> lists_;  // by endpoint()

private:
    void link(Slot slot, std::uint32_t which, std::uint32_t literal) {
        Conflict& conflict = conflicts_[slot];
        const auto& [col, bound, is_upper, level] = conflict.literals[literal];
        const auto at = endpoint(col, is_upper);
        if (at >= lists_.size()) {
            lists_.resize(at + 1);
        }
        conflict.watches[which] = literal;
        conflict.places[which] = static_cast<std::uint32_t>(lists_[at].size());
        lists_[at].push_back({bound, slot, which});
    }

    void unlink(Slot slot, std::uint32_t which) {
        const Conflict& conflict = conflicts_[slot];
        const auto& literal = conflict.literals[conflict.watches[which]];
        auto& list = lists_[endpoint(literal.variable, literal.is_upper)];
        const auto place = conflict.places[which];
        list[place] = list.back();
        conflicts_[list[place].slot].places[list[place].which] = place;
        list.pop_back();
    }

    std::vector<Slot> free_;
};

/// Finds the no-good that a path triggers: one without a scope, all of whose
/// literals the path's own bounds entail.
class PathWatchIndex : public ConflictWatchLists {
public:
    struct QueryResult {
        std::optional<Id> triggered;
        std::uint64_t candidates = 0;
        std::uint64_t body_scans = 0;
        std::uint64_t literal_checks = 0;
    };

    /// Add a conflict with at least one literal.
    Slot add(Id id, std::span<const BranchDecision> literals, Real tolerance) {
        const Slot slot = insert(id, literals, tolerance);
        list(slot, 0, literals.size() > 1 ? 1 : 0);
        return slot;
    }

    void remove(Slot slot) {
        unlist(slot);
        release(slot);
    }

    /// The first triggered conflict in the order of their ids. Paths are
    /// independent snapshots: a triggered conflict must have its watched
    /// columns explicitly present, regardless of earlier paths or why a
    /// condition was chosen as a watch.
    template <typename Entails>
    QueryResult findTriggered(std::span<const Index> path_columns, Entails entails) {
        // Collect the candidates before moving any watches.
        candidates_.clear();
        for (const Index col : path_columns) {
            for (const bool is_upper : {false, true}) {
                for (const Watcher& watcher : watchers(col, is_upper)) {
                    candidates_.emplace_back(id(watcher.slot), watcher.slot);
                }
            }
        }
        std::ranges::sort(candidates_);
        const auto repeated = std::ranges::unique(candidates_);
        candidates_.erase(repeated.begin(), repeated.end());
        QueryResult result;
        for (const auto& [id, slot] : candidates_) {
            ++result.candidates;
            const Conflict& conflict = conflicts_[slot];
            const auto entailed = [&](std::size_t i) {
                ++result.literal_checks;
                return entails(conflict.literals[i], conflict.tolerance);
            };
            const auto [first, second] = conflict.watches;
            if (!entailed(first) || (second != first && !entailed(second))) {
                continue;
            }
            bool all = true;
            if (conflict.literals.size() > 2) {
                ++result.body_scans;
                for (std::size_t i = 0; all && i < conflict.literals.size(); ++i) {
                    if (i != first && i != second && !entailed(i)) {
                        moveWatch(slot, 0, i);
                        all = false;
                    }
                }
            }
            if (all) {
                result.triggered = id;
                break;
            }
        }
        return result;
    }

private:
    std::vector<std::pair<Id, Slot>> candidates_;
};

/// Finds the clauses that can set a bound or close a domain that only gets
/// tighter: those with at most one literal that the domain does not entail.
///
/// A clause is watched at two literals that the base bounds, where every domain
/// starts, do not entail. Until a bound change entails one of them, two literals
/// are open and the clause can do nothing. So the changes since the base say
/// which clauses to read, whatever domain was read before, and a clause that is
/// not read is one that evaluateBoundConflict() gives nothing for.
///
/// One loop over a domain is beginLoop(), then for each pass beginPass(),
/// noteChange() for every change not yet noted, and take() until it is empty.
/// A change that a clause makes is noted before the next take(). Clauses then
/// come as a scan of the whole pool would read them: in the order of their ids,
/// those before the present one in the next pass.
class ClauseWatchIndex : public ConflictWatchLists {
public:
    /// Add a clause with at least one literal.
    Slot add(Id id, std::span<const BranchDecision> literals) {
        const Slot slot = insert(id, literals, 0.0);
        append(fresh_, slot);
        return slot;
    }

    void remove(Slot slot) {
        const Conflict& clause = conflicts_[slot];
        if (clause.listed) {
            unlist(slot);
        } else {
            // A slot is in one of the two.
            const auto place = clause.places[0];
            auto& list = place < fresh_.size() && fresh_[place] == slot ? fresh_ : always_;
            list[place] = list.back();
            conflicts_[list[place]].places[0] = place;
            list.pop_back();
        }
        release(slot);
    }

    /// The base bounds stay the same for as long as the index is used.
    void beginLoop(std::span<const Real> base_lower, std::span<const Real> base_upper) {
        base_lower_ = base_lower;
        base_upper_ = base_upper;
        lists_.resize(std::max(lists_.size(), 2 * base_lower.size()));
        for (const Slot slot : fresh_) {
            place(slot);
        }
        fresh_.clear();
        ++loop_;
        current_ = 0;
        now_.clear();
        next_.clear();
    }

    void beginPass() {
        now_.insert(now_.end(), next_.begin(), next_.end());
        next_.clear();
        std::ranges::make_heap(now_, std::greater{});
        current_ = 0;
        for (const Slot slot : always_) {
            queue(slot);
        }
    }

    /// The column's bounds changed: queue the clauses that may act now, and move
    /// the watches of the others. Adds what it read to `reads`.
    void noteChange(Index col, std::span<const Real> lower, std::span<const Real> upper,
                    std::uint64_t& reads) {
        // No watched literal is entailed by a base bound.
        if (lower[col] > base_lower_[col]) {
            wake(endpoint(col, false), lower, upper, reads,
                 [value = lower[col]](Real bound) { return value >= bound; });
        }
        if (upper[col] < base_upper_[col]) {
            wake(endpoint(col, true), lower, upper, reads,
                 [value = upper[col]](Real bound) { return value <= bound; });
        }
    }

    /// The pass's next clause that a change may have made act.
    [[nodiscard]] std::optional<Slot> take() {
        if (now_.empty()) {
            return std::nullopt;
        }
        std::ranges::pop_heap(now_, std::greater{});
        const auto [id, slot] = now_.back();
        now_.pop_back();
        conflicts_[slot].queued = 0;
        current_ = id;
        return slot;
    }

    /// Take the clause in the next pass too, as it may act then without a change
    /// at its watches.
    void keep(Slot slot) { queue(slot); }

private:
    template <typename Reached>
    void wake(std::size_t at, std::span<const Real> lower, std::span<const Real> upper,
              std::uint64_t& reads, Reached reached) {
        const auto& list = lists_[at];
        for (std::size_t i = 0; i < list.size();) {
            const auto [bound, slot, which] = list[i];
            ++reads;
            // A queued clause is read anyway.
            if (reached(bound) && conflicts_[slot].queued != loop_ &&
                mayAct(slot, lower, upper, reads)) {
                queue(slot);
            }
            // A watch that moved away left its place to the list's last one.
            i += i < list.size() && list[i].slot == slot && list[i].which == which;
        }
    }

    /// Whether at most one literal of a listed clause is open, and none refuted.
    /// If not, its watches are moved to literals that the domain does not entail.
    [[nodiscard]] bool mayAct(Slot slot, std::span<const Real> lower, std::span<const Real> upper,
                              std::uint64_t& reads) {
        const Conflict& clause = conflicts_[slot];
        enum class State { Entailed, Open, Refuted };
        const auto state = [&](std::size_t i) {
            ++reads;
            const auto& [col, bound, is_upper, level] = clause.literals[i];
            if (is_upper ? upper[col] <= bound : lower[col] >= bound) {
                return State::Entailed;
            }
            return (is_upper ? lower[col] > bound : upper[col] < bound) ? State::Refuted
                                                                        : State::Open;
        };
        const std::array<std::size_t, 2> watched = {clause.watches[0], clause.watches[1]};
        const State first = state(watched[0]);
        const State second = first == State::Refuted ? first : state(watched[1]);
        if (second == State::Refuted) {
            return false;
        }
        std::array<std::uint32_t, 2> entailed{};
        std::size_t left = 0;
        if (first == State::Entailed) {
            entailed[left++] = 0;
        }
        if (second == State::Entailed) {
            entailed[left++] = 1;
        }
        for (std::size_t i = 0; left > 0 && i < clause.literals.size(); ++i) {
            if (i == watched[0] || i == watched[1]) {
                continue;
            }
            const State found = state(i);
            if (found == State::Entailed) {
                continue;
            }
            moveWatch(slot, entailed[--left], i);
            if (found == State::Refuted) {
                return false;
            }
        }
        return left > 0;
    }

    void append(std::vector<Slot>& list, Slot slot) {
        conflicts_[slot].places[0] = static_cast<std::uint32_t>(list.size());
        list.push_back(slot);
    }

    void place(Slot slot) {
        const auto literals = conflicts_[slot].literals;
        std::array<std::uint32_t, 2> open{};
        std::size_t found = 0;
        for (std::uint32_t i = 0; found < 2 && i < literals.size(); ++i) {
            const auto& [col, bound, is_upper, level] = literals[i];
            if (!(is_upper ? base_upper_[col] <= bound : base_lower_[col] >= bound)) {
                open[found++] = i;
            }
        }
        if (found == 2) {
            list(slot, open[0], open[1]);
        } else {
            append(always_, slot);
        }
    }

    void queue(Slot slot) {
        Conflict& clause = conflicts_[slot];
        if (clause.queued == loop_) {
            return;
        }
        clause.queued = loop_;
        if (clause.id > current_) {
            now_.emplace_back(clause.id, slot);
            std::ranges::push_heap(now_, std::greater{});
        } else {
            next_.emplace_back(clause.id, slot);
        }
    }

    std::span<const Real> base_lower_;
    std::span<const Real> base_upper_;
    std::vector<Slot> fresh_;   // added since the last loop, so not placed yet
    std::vector<Slot> always_;  // the base leaves at most one literal open: in every pass
    std::uint64_t loop_ = 0;
    Id current_ = 0;
    std::vector<std::pair<Id, Slot>> now_;  // a heap, the lowest id first
    std::vector<std::pair<Id, Slot>> next_;
};

}  // namespace mipx
