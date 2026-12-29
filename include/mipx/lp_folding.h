#pragma once

#include "mipx/lp_problem.h"
#include "mipx/lp_solver.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx {

class Deadline;
class DualSimplexSolver;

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
/// Duals lift too (#654): each row takes its class's dual over the class
/// size, and each column its class's reduced cost over the class size. For
/// row class R and column class C, with A_RC the folded coefficient (one row
/// of R summed over C), each column of C sums to |R| A_RC / |C| over R, so
/// c_j - sum_i a_ij y_i = (|C| c_j - sum_R A_RC Y_R) / |C| = D_C / |C|.
/// The signs and the bounds and sides they sit at are the folded LP's, so a
/// lifted optimal pair is an optimal pair, with the same dual objective.
///
/// A lifted point is in general not a basic solution: do not fold where a
/// basis is needed (MIP nodes, warm starts, column generation) without
/// crossoverLifted() after it.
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
    /// The original row duals: each row takes its class's dual over the
    /// class size, in whatever sign convention @p folded has. @p folded has
    /// one value per folded row (LazyRowsResult::duals has; a lazy rows
    /// solver's own getDualValues() has fewer), else std::invalid_argument.
    [[nodiscard]] std::vector<Real> liftDuals(std::span<const Real> folded) const;
    /// The original reduced costs: each column takes its class's reduced
    /// cost over the class size. One value per folded column, else
    /// std::invalid_argument.
    [[nodiscard]] std::vector<Real> liftReducedCosts(std::span<const Real> folded) const;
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

/// An optimal basis of @p lp from a lifted optimum, one entry per
/// column and then per row: the basis PDLP's crossover builds, then the
/// barrier's dual and primal pushes from the lifted pair, which is optimal
/// and complementary already. @p primal and @p reduced_costs have one value
/// per column and @p duals one per row, else std::invalid_argument; the duals
/// y are those of reduced costs c - A^T y, as the dual simplex gives them.
/// Nullopt when @p deadline passes or the pushes fail. The basis is optimal
/// to the pushes' tolerances: a simplex from it confirms that.
[[nodiscard]] std::optional<std::vector<BasisStatus>> liftedBasis(
    const LpProblem& lp, std::span<const Real> primal, std::span<const Real> reduced_costs,
    std::span<const Real> duals, const Deadline& deadline);

/// Crossover from a lifted optimum to a basis of @p lp: liftedBasis(),
/// then the dual simplex from it. Where the pushes fail, or @p duals is empty,
/// the simplex starts from the basis PDLP's crossover builds, and the sign of
/// @p reduced_costs does not matter. Loads @p lp into
/// @p simplex, which keeps its options but for its deadline, limited by
/// @p deadline's time (its stop flag stops the build and load, the simplex's
/// own stop_flag the solve), and, after Optimal, the optimal basis, point
/// and duals.
/// Unlike PDLP's, an optimum from a cold start is returned too: its
/// basisStartStats() tell whether the basis held or the solve started cold.
/// TimeLimit when @p deadline passes before the basis is built and loaded.
/// Opt-in: nothing calls it but the CLI's --lp-folding-crossover.
[[nodiscard]] LpResult crossoverLifted(const LpProblem& lp, std::span<const Real> primal,
                                       std::span<const Real> reduced_costs,
                                       std::span<const Real> duals, DualSimplexSolver& simplex,
                                       const Deadline& deadline);

}  // namespace mipx
