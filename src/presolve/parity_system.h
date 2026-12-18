#pragma once

#include "mipx/core.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

/// A linear system over GF(2) (#871): each row says that an even or an odd
/// number of its columns are odd. solve() finds the columns whose parity is
/// the same in every solution, by Gaussian elimination on bit rows. mipx's own
/// (GFkSolver, for the mod-k cuts, reports single solutions instead).
class ParitySystem {
public:
    struct FixedParity {
        Index col;
        bool odd;

        bool operator==(const FixedParity&) const = default;
    };

    struct Result {
        /// No assignment of parities meets the rows.
        bool infeasible = false;
        /// The columns of known parity, by column.
        std::vector<FixedParity> fixed;
        /// Rows left out when the work or memory limit was reached. The result
        /// then holds for the rows taken, so it stays valid but may miss some.
        Index rows_skipped = 0;
        /// The work limit stopped the back substitution, which may miss some
        /// fixed columns too.
        bool back_stopped = false;
    };

    /// Add the row sum(cols) = odd (mod 2). `cols` holds no column twice.
    void addRow(std::span<const Index> cols, bool odd);

    [[nodiscard]] Index numRows() const { return static_cast<Index>(rows_.size()); }

    /// Solve the system, the shortest rows first. `max_word_ops` limits the
    /// 64-bit words the elimination combines, checked before each row (so one
    /// row's worth may go over it), and `max_words` those it stores. The result
    /// depends on the system and these limits only.
    [[nodiscard]] Result solve(std::uint64_t max_word_ops, std::uint64_t max_words) const;

private:
    struct Row {
        std::size_t begin;
        std::size_t end;
        bool odd;
    };

    std::vector<Row> rows_;
    std::vector<Index> cols_;
};

}  // namespace mipx
