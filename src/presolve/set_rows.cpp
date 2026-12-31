#include "set_rows.h"

#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>

namespace mipx {

namespace {

/// How far a side may be from a whole number of literals and still count as it.
constexpr Real kSideTol = 1e-9;

}  // namespace

SetRow classifySetRow(const LpProblem& problem, Index i) {
    const SparseVectorView row = problem.matrix.row(i);
    const Index n = row.size();
    if (n < 2) {
        return SetRow::kGeneral;
    }
    const Real scale = std::abs(row.values[0]);
    Index negative = 0;
    for (Index k = 0; k < n; ++k) {
        const Index j = row.indices[k];
        if (std::abs(row.values[k]) != scale || !isBinaryColumn(problem, j) ||
            problem.col_lower[j] != 0.0 || problem.col_upper[j] != 1.0) {
            return SetRow::kGeneral;
        }
        negative += row.values[k] < 0.0 ? 1 : 0;
    }
    if (scale == 0.0) {
        return SetRow::kGeneral;
    }

    // With the columns of negative coefficients complemented, `least` to `most`
    // literals are 1. An infinite side stays infinite and is cut to [0, n].
    const Real size = n;
    const Real least = std::max(std::ceil(problem.row_lower[i] / scale + negative - kSideTol), 0.0);
    const Real most =
        std::min(std::floor(problem.row_upper[i] / scale + negative + kSideTol), size);
    if ((least == 1.0 && most == 1.0) || (least == size - 1.0 && most == size - 1.0)) {
        return SetRow::kPartitioning;
    }
    // The second of each is over the complements.
    if ((least == 0.0 && most == 1.0) || (least == size - 1.0 && most == size)) {
        return SetRow::kPacking;
    }
    if ((least == 1.0 && most == size) || (least == 0.0 && most == size - 1.0)) {
        return SetRow::kCovering;
    }
    return SetRow::kGeneral;
}

SetRowCounts countSetRows(const LpProblem& problem, Index added_rows) {
    SetRowCounts counts;
    for (Index i = 0; i < problem.num_rows - added_rows; ++i) {
        if (problem.matrix.row(i).size() == 0 ||
            (std::isinf(problem.row_lower[i]) && std::isinf(problem.row_upper[i]))) {
            continue;
        }
        ++counts.rows;
        switch (classifySetRow(problem, i)) {
            case SetRow::kPacking:
                ++counts.packing;
                break;
            case SetRow::kPartitioning:
                ++counts.partitioning;
                break;
            case SetRow::kCovering:
                ++counts.covering;
                break;
            case SetRow::kGeneral:
                break;
        }
    }
    return counts;
}

}  // namespace mipx
