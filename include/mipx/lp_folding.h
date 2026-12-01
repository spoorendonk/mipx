#pragma once

#include "mipx/lp_problem.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx {

/// An LP with the rows and columns merged that colour refinement cannot tell
/// apart (#612): Grohe, Kersting, Mladenov, Selman, "Dimension Reduction via
/// Colour Refinement" (ESA 2014, arXiv:1307.5697).
///
/// Columns of a class have one cost and one pair of bounds, rows of a class
/// one pair of sides, and the classes are equitable: every row of a class has
/// the same sum of coefficients over each column class, and every column of a
/// class the same sum over each row class. Averaging over the classes then
/// maps feasible points to feasible points of the same objective, so the
/// folded LP is infeasible (unbounded) exactly when the original is and has
/// its optimal value.
///
/// A lifted point is in general not a basic solution, and there are no duals:
/// do not fold where a basis or duals are needed (MIP nodes, warm starts,
/// column generation).
struct LpFold {
    /// One column per column class, its variable the value every column of the
    /// class takes; one row per row class.
    LpProblem problem;
    /// Folded column of each original column.
    std::vector<Index> col_class;
    /// Folded row of each original row.
    std::vector<Index> row_class;

    /// The original point: each column takes its class's value.
    [[nodiscard]] std::vector<Real> lift(std::span<const Real> folded) const;
};

/// Fold @p lp by the coarsest equitable partition. Nullopt when nothing
/// merges, and when the fold is refused: integer columns, declared features
/// (SOS, indicators, semi-continuous columns), NaN, coefficients whose
/// exponents are too far apart to add exactly in 128 bits, a folded cost or
/// coefficient that overflows, or a folded coefficient that nearly cancels (a
/// nonzero sum below 1e-9 of its terms' size), which is rounding rather than
/// data. Coefficients, costs, bounds and sides are compared exactly, with no
/// tolerance. O(nnz log n) and not interruptible: it takes no deadline.
[[nodiscard]] std::optional<LpFold> foldLp(const LpProblem& lp);

}  // namespace mipx
