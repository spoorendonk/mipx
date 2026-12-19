#include "tree_rows.h"

#include "slack_cuts.h"

#include <unordered_map>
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

TreeRows::Installed TreeRows::install(DualSimplexSolver& lp, const BnbNode& node,
                                      SlackCutPool& pool, LpProblem* certificate) {
    Installed result;
    std::unordered_map<const Cut*, BasisStatus> needed;
    for (const auto& [cut, status] : node.tree_rows) {
        needed.emplace(cut.get(), status);
    }

    std::vector<Index> old;
    std::vector<Row> kept;
    for (Index k = 0; k < size(); ++k) {
        auto& row = rows_[k];
        if (row.age >= kAgeLimit && !needed.contains(row.cut.get())) {
            old.push_back(first_row_ + k);
            pool.takeBack(std::move(row.cut));
        } else {
            kept.push_back(std::move(row));
        }
    }
    rows_ = std::move(kept);
    if (!old.empty()) {
        // The node's basis replaces this one, so save removeRows() its update.
        lp.clearBasis();
        lp.removeRows(old);
        if (certificate != nullptr) {
            dropRows(*certificate, old);
        }
        result.removed = static_cast<Int>(old.size());
    }

    std::unordered_map<const Cut*, BasisStatus> missing = needed;
    for (const auto& row : rows_) {
        missing.erase(row.cut.get());
    }
    if (!missing.empty()) {
        std::vector<Index> starts;
        std::vector<Index> indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const auto& [cut, status] : node.tree_rows) {
            if (!missing.contains(cut.get())) {
                continue;
            }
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

    auto basis = node.basis;
    basis.reserve(basis.size() + rows_.size());
    for (const auto& row : rows_) {
        const auto found = needed.find(row.cut.get());
        basis.push_back(found != needed.end() ? found->second : BasisStatus::Basic);
    }
    lp.setBasis(basis);
    return result;
}

}  // namespace mipx
