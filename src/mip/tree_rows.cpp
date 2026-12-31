#include "tree_rows.h"

#include "slack_cuts.h"

#include <algorithm>
#include <functional>
#include <utility>

namespace mipx {

void TreeRows::append(std::span<const std::shared_ptr<const Cut>> cuts) {
    for (const auto& cut : cuts) {
        rows_.push_back({cut});
    }
}

void TreeRows::age(const DualSimplexSolver& lp) {
    const auto basis = lp.getBasis();
    for (Index k = 0; k < size(); ++k) {
        const bool unused = basis[lp.numCols() + first_row_ + k] == BasisStatus::Basic;
        rows_[k].age = unused ? rows_[k].age + 1 : 0;
    }
}

void TreeRows::store(const DualSimplexSolver& lp, BnbNode& node) const {
    node.basis = lp.getBasis();
    const auto first = static_cast<std::size_t>(lp.numCols() + first_row_);
    node.tree_rows.clear();
    for (std::size_t k = 0; k < rows_.size(); ++k) {
        if (node.basis[first + k] != BasisStatus::Basic) {
            node.tree_rows.push_back({rows_[k].cut, node.basis[first + k]});
        }
    }
    node.basis.resize(first);
    node.basis.shrink_to_fit();
    node.basis_rows = first_row_;
}

TreeRows::Needed* TreeRows::findNeeded(const Cut* cut) {
    const auto it = std::ranges::lower_bound(needed_, cut, std::less<>{}, &Needed::cut);
    return it != needed_.end() && it->cut == cut ? &*it : nullptr;
}

TreeRows::Installed TreeRows::install(DualSimplexSolver& lp, const BnbNode& node,
                                      SlackCutPool& pool, LpProblem* certificate) {
    Installed result;
    needed_.clear();
    for (const auto& [cut, status] : node.tree_rows) {
        needed_.push_back({cut.get(), needed_.size(), status, false});
    }
    // Of a cut listed twice the first status counts.
    std::ranges::sort(needed_, [](const Needed& a, const Needed& b) {
        return a.cut != b.cut ? std::less<>{}(a.cut, b.cut) : a.place < b.place;
    });
    const auto repeated = std::ranges::unique(needed_, std::equal_to<>{}, &Needed::cut);
    needed_.erase(repeated.begin(), repeated.end());

    std::vector<Index> old;
    std::size_t num_kept = 0;
    std::size_t num_needed_rows = 0;
    basis_.assign(node.basis.begin(), node.basis.end());
    for (Index k = 0; k < size(); ++k) {
        auto& row = rows_[k];
        Needed* const needed = findNeeded(row.cut.get());
        if (row.age >= kAgeLimit && needed == nullptr) {
            old.push_back(first_row_ + k);
            pool.takeBack(std::move(row.cut));
            continue;
        }
        basis_.push_back(needed != nullptr ? needed->status : BasisStatus::Basic);
        if (needed != nullptr && !needed->is_row) {
            needed->is_row = true;
            ++num_needed_rows;
        }
        if (num_kept != static_cast<std::size_t>(k)) {
            rows_[num_kept] = std::move(row);
        }
        ++num_kept;
    }
    rows_.resize(num_kept);
    if (!old.empty()) {
        // The node's basis replaces this one, so save removeRows() its update.
        lp.clearBasis();
        lp.removeRows(old);
        if (certificate != nullptr) {
            dropRows(*certificate, old);
        }
        result.removed = static_cast<Int>(old.size());
    }

    if (num_needed_rows < needed_.size()) {
        std::vector<Index> starts;
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const auto& [cut, status] : node.tree_rows) {
            const Needed& needed = *findNeeded(cut.get());
            if (needed.is_row) {
                continue;
            }
            basis_.push_back(needed.status);
            starts.push_back(static_cast<Index>(indices.size()));
            indices.insert(indices.end(), cut->indices.begin(), cut->indices.end());
            values.insert(values.end(), cut->values.begin(), cut->values.end());
            lower.push_back(cut->lower);
            upper.push_back(cut->upper);
            pool.remove(cut.get());
            result.added.push_back(cut);
        }
        lp.addRows(starts, indices, values, lower, upper);
        append(result.added);
    }

    lp.setBasis(basis_);
    return result;
}

}  // namespace mipx
