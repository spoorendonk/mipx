// Translated from HiGHS 1.16.1: highs/mip/HighsGFkSolve.{h,cpp}, with the splay
// tree of highs/util/HighsSplay.h, for mod-k cut separation (#756, the first
// part of #755). HiGHS's licence is in presolve/presolve_clique_table.h.
//
// Deviations from HiGHS:
// - One right-hand side only: HiGHS's mod-k separator uses no more.
// - setRhs reduces a negative value to its nonnegative residue, as the matrix
//   entries are; HiGHS takes the residue of its absolute value. The two agree
//   on the nonnegative values the separator passes.

#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

/// A sparse linear system A x = b over GF(k), k a small prime known at compile
/// time (2, 3, 5 and 7 are used), solved by Gaussian elimination. solve()
/// reports a subset of the basic solutions: one, then at most one more per
/// nonbasic column. Columns are stored as linked lists and rows as splay trees.
class GFkSolver {
public:
    /// A nonzero of a solution: column `index` has value `weight` in [1, k).
    struct SolutionEntry {
        Index index;
        unsigned weight;

        bool operator==(const SolutionEntry&) const = default;
    };

    /// Load A, in CSC form, reduced mod k, and clear the right-hand side. A
    /// column must not hold a row twice.
    template <unsigned k>
    void fromCSC(std::span<const std::int64_t> values, std::span<const Index> row_indices,
                 std::span<const Index> col_starts, Index num_rows);

    /// Set the right-hand side of a row (0 after fromCSC).
    template <unsigned k>
    void setRhs(Index row, std::int64_t value) {
        rhs_[row] = residue<k>(value);
    }

    /// Factorize, then call `report(std::vector<SolutionEntry>&)` for each
    /// solution. Reports none exactly when the system has no solution. The
    /// callback may reorder or change the vector, and must not use this solver.
    /// Destroys the loaded system: call fromCSC before solving again.
    template <unsigned k, typename ReportSolution>
    void solve(ReportSolution&& report);

private:
    template <unsigned k>
    static unsigned residue(std::int64_t value) {
        std::int64_t r = value % static_cast<std::int64_t>(k);
        if (r < 0) {
            r += k;
        }
        return static_cast<unsigned>(r);
    }

    /// The inverse of a nonzero residue, a^(k-2) mod k (Fermat).
    template <unsigned k>
    static constexpr unsigned inverse(unsigned a) {
        unsigned result = 1;
        for (unsigned i = 2; i < k; ++i) {
            result = result * a % k;
        }
        return result;
    }

    void link(Index pos);
    void unlink(Index pos);
    void storeRowPositions(Index pos);
    void addNonzero(Index row, Index col, unsigned value);
    /// The position of entry (row, col), or -1. Splays the row's tree.
    Index findNonzero(Index row, Index col);

    /// Top-down splay of the row tree at `root` on column `col`: returns the
    /// new root, the node of `col` if the tree has one and the last node of a
    /// search for it otherwise.
    Index splay(Index col, Index root);

    Index num_cols_ = 0;
    Index num_rows_ = 0;

    // Triplets. A freed slot has value 0 and waits in free_slots_.
    std::vector<Index> entry_row_;
    std::vector<Index> entry_col_;
    std::vector<unsigned> entry_value_;

    // Rows count every entry; columns, once elimination runs, only the entries
    // in rows not yet pivoted on.
    std::vector<Index> row_size_;
    std::vector<Index> col_size_;

    // Column linked lists.
    std::vector<Index> col_head_;
    std::vector<Index> next_;
    std::vector<Index> prev_;

    // Row splay trees, keyed by column.
    std::vector<Index> row_root_;
    std::vector<Index> left_;
    std::vector<Index> right_;

    std::vector<unsigned> rhs_;

    // Factorization: pivot i is (factor_row_[i], factor_col_[i]).
    std::vector<Index> factor_col_;
    std::vector<Index> factor_row_;
    // 1 basic, 0 nonbasic, -1 nonbasic and queued to enter the basis.
    std::vector<std::int8_t> col_basis_status_;
    std::vector<std::uint8_t> row_used_;

    // Working memory.
    std::vector<Index> stack_;
    std::vector<Index> row_positions_;
    std::vector<Index> row_pos_col_sizes_;

    std::priority_queue<Index, std::vector<Index>, std::greater<>> free_slots_;
};

template <unsigned k>
void GFkSolver::fromCSC(std::span<const std::int64_t> values, std::span<const Index> row_indices,
                        std::span<const Index> col_starts, Index num_rows) {
    entry_value_.clear();
    entry_col_.clear();
    entry_row_.clear();
    free_slots_ = {};

    num_cols_ = static_cast<Index>(col_starts.size()) - 1;
    num_rows_ = num_rows;

    col_head_.assign(num_cols_, -1);
    col_size_.assign(num_cols_, 0);
    rhs_.assign(num_rows_, 0);
    row_root_.assign(num_rows_, -1);
    row_size_.assign(num_rows_, 0);

    entry_value_.reserve(values.size());
    entry_col_.reserve(values.size());
    entry_row_.reserve(values.size());

    for (Index col = 0; col < num_cols_; ++col) {
        for (Index p = col_starts[col]; p < col_starts[col + 1]; ++p) {
            const unsigned value = residue<k>(values[p]);
            if (value == 0) {
                continue;
            }
            entry_value_.push_back(value);
            entry_col_.push_back(col);
            entry_row_.push_back(row_indices[p]);
        }
    }

    const std::size_t nnz = entry_value_.size();
    next_.resize(nnz);
    prev_.resize(nnz);
    left_.resize(nnz);
    right_.resize(nnz);
    for (std::size_t pos = 0; pos < nnz; ++pos) {
        link(static_cast<Index>(pos));
    }
}

// One function, as in HiGHS: the elimination, the consistency check and the
// enumeration of basic solutions share the factorization state throughout.
template <unsigned k, typename ReportSolution>
void GFkSolver::solve(ReportSolution&& report) {
    // (column size, column), smallest size first. A column whose size has
    // changed since it was pushed is pushed again when it is popped.
    using SizedColumn = std::pair<Index, Index>;
    auto larger = [](const SizedColumn& a, const SizedColumn& b) { return a.first > b.first; };
    std::priority_queue<SizedColumn, std::vector<SizedColumn>, decltype(larger)> queue(larger);
    for (Index col = 0; col < num_cols_; ++col) {
        queue.emplace(col_size_[col], col);
    }

    const Index max_pivots = std::min(num_rows_, num_cols_);
    factor_col_.clear();
    factor_row_.clear();
    factor_col_.reserve(max_pivots);
    factor_row_.reserve(max_pivots);
    col_basis_status_.assign(num_cols_, 0);
    row_used_.assign(num_rows_, 0);
    Index num_pivots = 0;

    while (!queue.empty()) {
        const auto [old_size, pivot_col] = queue.top();
        queue.pop();

        if (col_size_[pivot_col] == 0) {
            continue;
        }
        assert(col_basis_status_[pivot_col] == 0);
        if (col_size_[pivot_col] != old_size) {
            queue.emplace(col_size_[pivot_col], pivot_col);
            continue;
        }

        // The shortest unused row of the column.
        Index pivot = -1;
        Index pivot_row = -1;
        Index pivot_row_len = std::numeric_limits<Index>::max();
        for (Index pos = col_head_[pivot_col]; pos != -1; pos = next_[pos]) {
            const Index row = entry_row_[pos];
            if (row_used_[row] != 0) {
                continue;
            }
            if (row_size_[row] < pivot_row_len) {
                pivot_row_len = row_size_[row];
                pivot_row = row;
                pivot = pos;
            }
        }
        assert(pivot != -1);
        assert(entry_value_[pivot] > 0 && entry_value_[pivot] < k);

        const unsigned pivot_inverse = inverse<k>(entry_value_[pivot]);
        assert(entry_value_[pivot] * pivot_inverse % k == 1);

        row_positions_.clear();
        row_pos_col_sizes_.clear();
        storeRowPositions(row_root_[pivot_row]);
        assert(pivot_row_len == static_cast<Index>(row_positions_.size()));

        // Eliminate the column from the other unused rows.
        Index next = -1;
        for (Index col_pos = col_head_[pivot_col]; col_pos != -1; col_pos = next) {
            next = next_[col_pos];
            if (col_pos == pivot) {
                continue;
            }
            const Index row = entry_row_[col_pos];
            if (row_used_[row] != 0) {
                continue;
            }

            const unsigned scale = pivot_inverse * (k - entry_value_[col_pos]);
            rhs_[row] = (rhs_[row] + scale * rhs_[pivot_row]) % k;

            for (const Index pivot_row_pos : row_positions_) {
                const Index col = entry_col_[pivot_row_pos];
                const Index pos = findNonzero(row, col);
                if (pos == -1) {
                    assert(col != pivot_col);
                    const unsigned value = scale * entry_value_[pivot_row_pos] % k;
                    if (value != 0) {
                        addNonzero(row, col, value);
                    }
                } else {
                    entry_value_[pos] =
                        (entry_value_[pos] + scale * entry_value_[pivot_row_pos]) % k;
                    assert(col != pivot_col || entry_value_[pos] == 0);
                    if (entry_value_[pos] == 0) {
                        unlink(pos);
                    }
                }
            }
        }

        ++num_pivots;
        factor_col_.push_back(pivot_col);
        factor_row_.push_back(pivot_row);
        col_basis_status_[pivot_col] = 1;
        row_used_[pivot_row] = 1;
        if (num_pivots == max_pivots) {
            break;
        }

        // The pivot row is used now, so it leaves the sizes of its columns. A
        // column is pushed again only if it got smaller: otherwise its queue
        // entry is at most its size, and is corrected when popped.
        for (std::size_t i = 0; i < row_positions_.size(); ++i) {
            const Index col = entry_col_[row_positions_[i]];
            --col_size_[col];
            assert(col_size_[col] >= 0);
            if (col_size_[col] == 0) {
                continue;
            }
            assert(col != pivot_col);
            if (col_size_[col] < row_pos_col_sizes_[i]) {
                queue.emplace(col_size_[col], col);
            }
        }
    }

    // An unused row is all zero by now: the system has a solution only if its
    // right-hand side is zero too.
    for (Index row = 0; row < num_rows_; ++row) {
        if (row_used_[row] == 0 && rhs_[row] != 0) {
            return;
        }
    }

    // Queue each nonbasic column once, to enter the basis at the last pivot
    // row that holds it. The later pivot rows do not hold it, so the basis
    // stays triangular. A column that leaves the basis does not enter again.
    const auto num_factor_rows = static_cast<Index>(factor_row_.size());
    std::vector<std::pair<Index, Index>> basis_swaps;
    assert(stack_.empty());
    for (Index i = num_factor_rows - 1; i >= 0; --i) {
        stack_.push_back(row_root_[factor_row_[i]]);
        while (!stack_.empty()) {
            const Index pos = stack_.back();
            stack_.pop_back();
            assert(pos != -1);
            if (left_[pos] != -1) {
                stack_.push_back(left_[pos]);
            }
            if (right_[pos] != -1) {
                stack_.push_back(right_[pos]);
            }

            const Index col = entry_col_[pos];
            if (col_basis_status_[col] != 0) {
                continue;
            }
            col_basis_status_[col] = -1;
            basis_swaps.emplace_back(i, col);
        }
    }

    std::vector<SolutionEntry> solution;
    solution.reserve(num_cols_);
    std::size_t swap_pos = 0;
    while (true) {
        // Back substitution, with every nonbasic column at zero.
        solution.clear();
        for (Index i = num_factor_rows - 1; i >= 0; --i) {
            const Index row = factor_row_[i];
            unsigned value = 0;
            for (const SolutionEntry& entry : solution) {
                const Index pos = findNonzero(row, entry.index);
                if (pos != -1) {
                    value += entry_value_[pos] * entry.weight;
                }
            }
            value = rhs_[row] + k - (value % k);

            const Index col = factor_col_[i];
            const Index pos = findNonzero(row, col);
            assert(pos != -1);
            value = value * inverse<k>(entry_value_[pos]) % k;
            if (value != 0) {
                solution.push_back({col, value});
            }
        }
        report(solution);

        if (swap_pos == basis_swaps.size()) {
            break;
        }
        const auto [basis_index, entering_col] = basis_swaps[swap_pos];
        ++swap_pos;
        const Index leaving_col = factor_col_[basis_index];
        assert(col_basis_status_[leaving_col] == 1);
        factor_col_[basis_index] = entering_col;
        col_basis_status_[entering_col] = 1;
        col_basis_status_[leaving_col] = 0;
    }
}

}  // namespace mipx
