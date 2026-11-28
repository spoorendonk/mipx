#pragma once

#include "mipx/branching.h"

#include <map>

namespace mipx {

/// Account for proof closures as the serial queue processes or drops nodes.
/// Retain only open nodes and their ancestors. A branch direction is sampled
/// once, with the work of the child itself and all of its descendants.
class SubtreeHistory {
public:
    SubtreeHistory(std::span<MipBranchSubtreeStats> stats, std::span<const Index> original_columns)
        : stats_(stats), original_columns_(original_columns) {}

    void open(Int id, Int parent, const BranchDecision& branch) {
        Index original = branch.variable;
        if (original >= 0 && !original_columns_.empty()) {
            original = original_columns_[original];
        }
        history_.emplace(id,
                         Pending{.parent = parent, .column = original, .down = branch.is_upper});
        if (parent >= 0) {
            ++history_.at(parent).open_children;
        }
    }

    void processed(Int id, Int lp_iterations, bool qualified) {
        auto& entry = history_.at(id);
        ++entry.processed_nodes;
        entry.lp_iterations += static_cast<std::uint64_t>(lp_iterations);
        entry.qualified &= qualified;
        entry.finished = true;
        closeReady(id);
    }

    void pruned(Int id) {
        auto& entry = history_.at(id);
        ++entry.queued_prunes;
        entry.finished = true;
        closeReady(id);
    }

    void recordNodeLimit() {
        for (const auto& [id, entry] : history_) {
            if (entry.column >= 0) {
                ++direction(entry).unfinished_at_node_limit;
            }
        }
    }

private:
    struct Pending {
        Int parent;
        Index column;
        bool down;
        Int open_children = 0;
        bool finished = false;
        bool qualified = true;
        std::uint64_t processed_nodes = 0;
        std::uint64_t lp_iterations = 0;
        std::uint64_t queued_prunes = 0;
    };

    MipDirectionalSubtreeStats& direction(const Pending& entry) const {
        auto& column = stats_[entry.column];
        return entry.down ? column.down : column.up;
    }

    void closeReady(Int id) {
        while (id >= 0) {
            const auto it = history_.find(id);
            const Pending entry = it->second;
            if (!entry.finished || entry.open_children > 0) {
                break;
            }
            if (entry.column >= 0) {
                auto& sample = direction(entry);
                if (entry.qualified) {
                    ++sample.closed;
                    sample.processed_nodes += entry.processed_nodes;
                    sample.lp_iterations += entry.lp_iterations;
                    sample.queued_prunes += entry.queued_prunes;
                } else {
                    ++sample.unqualified;
                }
            }
            history_.erase(it);
            id = entry.parent;
            if (id >= 0) {
                auto& parent = history_.at(id);
                --parent.open_children;
                parent.qualified &= entry.qualified;
                parent.processed_nodes += entry.processed_nodes;
                parent.lp_iterations += entry.lp_iterations;
                parent.queued_prunes += entry.queued_prunes;
            }
        }
    }

    std::span<MipBranchSubtreeStats> stats_;
    std::span<const Index> original_columns_;
    std::map<Int, Pending> history_;
};

}  // namespace mipx
