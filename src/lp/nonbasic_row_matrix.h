#pragma once

#include "mipx/core.h"
#include "mipx/sparse_matrix.h"

#include <span>
#include <vector>

namespace mipx {

/// A row-wise copy of a matrix whose rows hold their nonbasic columns'
/// entries first, for a row price over the nonbasic columns only (#549), as
/// HiGHS's HMatrix row copy does.
///
/// Unlike HMatrix, which swaps an entry with the partition's edge, the
/// nonbasic part of each row keeps the matrix's own order of the row: an
/// entry leaves it by shifting the ones after it down, and comes back at its
/// original offset. A row price over it then adds each alpha_j in the order
/// of a full scan and meets the nonbasic columns in the same order, so it
/// gives the full scan's nonbasic alpha_j and support order bit for bit. The
/// basic part is unordered.
///
/// Moving column j costs, in each row j has an entry in, a scan of that row
/// and a shift of its nonbasic part: O(sum of those rows' lengths), as
/// HMatrix's search for the entry is.
class NonbasicRowMatrix {
public:
    /// Copy `a` row-wise, column j nonbasic iff `is_nonbasic[j]`.
    void build(const SparseMatrix& a, std::span<const char> is_nonbasic);

    /// Column j, nonbasic, becomes basic. Throws std::logic_error, with the
    /// rows before the one that shows it already moved, if j is not nonbasic.
    void makeBasic(const SparseMatrix& a, Index j);
    /// Column j, basic, becomes nonbasic. Throws as makeBasic does.
    void makeNonbasic(const SparseMatrix& a, Index j);

    /// Row i's nonbasic entries, in the order of a.row(i).
    [[nodiscard]] SparseVectorView nonbasicRow(Index i) const {
        const auto b = static_cast<std::size_t>(starts_[static_cast<std::size_t>(i)]);
        const auto e = static_cast<std::size_t>(split_[static_cast<std::size_t>(i)]);
        return {std::span<const Index>(indices_).subspan(b, e - b),
                std::span<const Real>(values_).subspan(b, e - b)};
    }

    [[nodiscard]] Index numRows() const { return static_cast<Index>(split_.size()); }

    /// Whether every row's nonbasic part is in its matrix order and holds
    /// exactly the columns `is_nonbasic` names, and its basic part each of
    /// the row's other entries exactly once. For tests.
    [[nodiscard]] bool consistentWith(const SparseMatrix& a,
                                      std::span<const char> is_nonbasic) const;

private:
    std::vector<Index> starts_;   // row i occupies [starts_[i], starts_[i + 1])
    std::vector<Index> split_;    // row i's nonbasic part is [starts_[i], split_[i])
    std::vector<Index> indices_;  // column index
    std::vector<Real> values_;
    std::vector<Index> offset_;  // the entry's offset within a.row(i)
};

}  // namespace mipx
