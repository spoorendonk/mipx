#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <mutex>
#include <span>
#include <vector>

namespace mipx {

class Deadline;
class SparseLU;

/// One entry of a matrix.
struct Triplet {
    Index row;
    Index col;
    Real val;
};

/// The entries of one row or column, owned by the matrix.
struct SparseVectorView {
    std::span<const Index> indices;
    std::span<const Real> values;

    [[nodiscard]] Index size() const { return static_cast<Index>(indices.size()); }
};

/// A sparse matrix, stored by rows.
class SparseMatrix {
public:
    // Thread-safety contract:
    // - Concurrent const reads (row/col/coeff/multiply) are supported.
    // - Structural mutations (addRow/removeRow/removeRowStable) must not run
    //   concurrently with reads or other mutations on the same matrix.
    // - Copy/move assignment also mutates and follows the same rule.
    // - In solver parallel regions, treat SparseMatrix as immutable.

    /// A matrix of the given dimensions without entries.
    SparseMatrix(Index rows, Index cols);

    /// Construct from triplets. Sorts by (row, col) and sums duplicates.
    SparseMatrix(Index rows, Index cols, std::vector<Triplet> triplets);

    /// Construct from pre-formed CSR arrays (moved in). col_indices must be
    /// sorted within each row, without repeats.
    SparseMatrix(Index rows, Index cols, std::vector<Real> values, std::vector<Index> col_indices,
                 std::vector<Index> row_starts);
    SparseMatrix(const SparseMatrix& other);
    SparseMatrix& operator=(const SparseMatrix& other);
    SparseMatrix(SparseMatrix&& other) noexcept;
    SparseMatrix& operator=(SparseMatrix&& other) noexcept;

    /// The number of rows.
    [[nodiscard]] Index numRows() const { return rows_; }
    /// The number of columns.
    [[nodiscard]] Index numCols() const { return cols_; }
    /// The number of entries stored.
    [[nodiscard]] Index numNonzeros() const { return static_cast<Index>(values_.size()); }

    /// The entries of row i.
    [[nodiscard]] SparseVectorView row(Index i) const;

    /// The entries of column j. The first call after a change builds a copy by
    /// columns.
    [[nodiscard]] SparseVectorView col(Index j) const;

    /// The coefficient (i, j), 0 where there is no entry. A binary search.
    [[nodiscard]] Real coeff(Index i, Index j) const;

    /// y = A * x (CSR-based).
    void multiply(std::span<const Real> x, std::span<Real> y) const;

    /// y = A^T * x (CSR scatter, no CSC needed).
    void multiplyTranspose(std::span<const Real> x, std::span<Real> y) const;

    /// Append a row. Drops the copy by columns.
    void addRow(std::span<const Index> indices, std::span<const Real> values);

    /// Remove row i by swapping with last row (O(1)). Invalidates CSC cache.
    void removeRow(Index i);

    /// Remove row i preserving order (O(nnz)). Invalidates CSC cache.
    void removeRowStable(Index i);

    /// Append a batch of rows in CSR form (`starts` has one entry more than
    /// there are rows) and `new_cols` empty columns before them. The new rows
    /// are what building from triplets gives: entries in any order, duplicates
    /// summed, sums of zero dropped. The old ones stay as they are, with any
    /// zero they store. A CSC cache at hand is extended, not
    /// dropped, so the cost beyond the new rows is moving memory (#961).
    void appendRows(std::span<const Index> starts, std::span<const Index> indices,
                    std::span<const Real> values, Index new_cols = 0);

    /// Remove the rows that `row_map` sends to -1; it sends the others to
    /// their new indices, in order. A CSC cache at hand is kept up to date.
    /// With `first_row_col` >= 0 the columns from there on are one per row, in
    /// order, each with no entry outside its row (the logicals of [A | -I]),
    /// and go with their rows.
    void removeRows(std::span<const Index> row_map, Index first_row_col = -1);

    /// Raw CSR access.
    [[nodiscard]] std::span<const Real> csr_values() const { return values_; }
    [[nodiscard]] std::span<const Index> csr_col_indices() const { return col_indices_; }
    [[nodiscard]] std::span<const Index> csr_row_starts() const { return row_starts_; }

private:
    friend class DomainPropagator;
    friend class SparseLU;
    [[nodiscard]] bool ensureCSC(const Deadline& deadline) const;
    [[nodiscard]] bool buildCSC(const Deadline& deadline) const;
    /// col(j) once ensureCSC has succeeded: no per-call check (#576).
    [[nodiscard]] SparseVectorView colBuilt(Index j) const {
        assert(j >= 0 && j < cols_);
        const Index start = csc_col_starts_[static_cast<std::size_t>(j)];
        const Index end = csc_col_starts_[static_cast<std::size_t>(j) + 1];
        return {std::span<const Index>(csc_row_indices_.data() + start,
                                       static_cast<std::size_t>(end - start)),
                std::span<const Real>(csc_values_.data() + start,
                                      static_cast<std::size_t>(end - start))};
    }
    void invalidateCSC() const;
    void appendRowsToCSC(Index old_rows);
    void removeRowsFromCSC(std::span<const Index> row_map, Index first_removed,
                           Index first_row_col);

    Index rows_;
    Index cols_;
    std::vector<Real> values_;
    std::vector<Index> col_indices_;
    std::vector<Index> row_starts_;

    // Lazy CSC cache (mutable for const col() access).
    mutable std::atomic<bool> csc_valid_{false};
    mutable std::mutex csc_mutex_;
    mutable std::vector<Real> csc_values_;
    mutable std::vector<Index> csc_row_indices_;
    mutable std::vector<Index> csc_col_starts_;
};

}  // namespace mipx
