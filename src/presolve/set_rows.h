#pragma once

#include "mipx/core.h"

#include <cstdint>

namespace mipx {

struct LpProblem;

/// What a row over 0/1 columns says about its literals, each a column or the
/// complement of one (#1137).
enum class SetRow : std::uint8_t {
    kGeneral,       ///< None of the others.
    kPacking,       ///< At most one literal is 1.
    kPartitioning,  ///< Exactly one literal is 1.
    kCovering,      ///< At least one literal is 1.
};

/// Row @p i's kind. All its columns are 0/1 with the bounds [0, 1], and its
/// coefficients differ in sign only; the literals are the columns as they stand
/// in the row, or all of their complements. A row of two literals that is no
/// equation is both a packing and a covering row, of opposite literals: it
/// counts as packing, as the clique table takes it. A row whose two sides both
/// bind without making it a partitioning row is general, and so is one that no
/// point or every point meets.
[[nodiscard]] SetRow classifySetRow(const LpProblem& problem, Index i);

/// How many of a model's rows are of each kind.
struct SetRowCounts {
    Index rows = 0;  ///< Rows with an entry and a finite side.
    Index packing = 0;
    Index partitioning = 0;
    Index covering = 0;
};

/// Without the model's last @p added_rows rows: those that the solver added.
[[nodiscard]] SetRowCounts countSetRows(const LpProblem& problem, Index added_rows = 0);

}  // namespace mipx
