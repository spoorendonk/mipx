#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <span>
#include <vector>

namespace mipx {

/// The outcome of an LP solve.
struct LpResult {
    /// How the solve ended.
    Status status = Status::Error;
    /// The objective value, in the model's own sense.
    Real objective = 0.0;
    /// Iterations of the method, crossover's simplex included.
    Int iterations = 0;
    /// The work done, a measure that does not depend on the machine's speed.
    /// The barrier and PDLP count operations, the dual simplex millions of them.
    double work_units = 0.0;
};

/// Where a column or a row stands in a basis.
enum class BasisStatus {
    Basic,
    AtLower,
    AtUpper,
    Fixed,  ///< Nonbasic, with equal bounds.
    Free,   ///< Nonbasic at zero, without a finite bound.
};

/// The interface of the LP methods. Integer columns are taken as continuous.
class LpSolver {
public:
    virtual ~LpSolver() = default;

    /// Load a copy of the model.
    virtual void load(const LpProblem& problem) = 0;

    /// Solve the LP relaxation of the loaded model.
    virtual LpResult solve() = 0;

    /// How the last solve ended.
    virtual Status getStatus() const = 0;
    /// The objective value of the last solve.
    virtual Real getObjective() const = 0;

    /// The value of each column.
    virtual std::vector<Real> getPrimalValues() const = 0;
    /// The dual value of each row.
    virtual std::vector<Real> getDualValues() const = 0;
    /// The reduced cost of each column.
    virtual std::vector<Real> getReducedCosts() const = 0;

    /// Farkas certificate of primal infeasibility (a dual ray), one entry per
    /// row, in the space of the loaded problem (unscaled, original row order).
    ///
    /// Returned when the last solve() proved the LP infeasible; empty after any
    /// other status, after any change to the rows, columns or their bounds
    /// since that solve (the status still reads Infeasible), and from backends
    /// that do not produce one (the default). The dual simplex checks a warm
    /// re-solve's ray against the contract below in the model's units and
    /// re-solves cold when it fails; if no budget is left for that, or the
    /// cold run stops on a limit or Error, it reports that status and no ray.
    /// A cold solve's ray that fails the contract on a scaled
    /// model is re-solved on the unscaled model from its basis; if the ray
    /// still fails, or that re-solve stops on a limit, or the model is not
    /// scaled, the dual simplex reports Error and no ray: it never returns an
    /// Infeasible whose ray fails.
    ///
    /// Contract, for the ray y and d = A^T y:
    ///   - y_i > 0 only where row_upper_i is finite, y_i < 0 only where
    ///     row_lower_i is finite (so y_i >= 0 on a <= row, y_i <= 0 on a >= row,
    ///     either sign on an equality or ranged row);
    ///   - every feasible x satisfies y^T A x <= beta, with
    ///       beta = sum_i (y_i > 0 ? y_i * row_upper_i : y_i * row_lower_i);
    ///   - over the column bounds, d^T x is at least
    ///       alpha = sum_j (d_j > 0 ? d_j * col_lower_j : d_j * col_upper_j),
    ///     and alpha > beta, so no x within its bounds meets the rows.
    ///
    /// For x >= 0 this is the textbook form: the sign conditions plus
    /// beta < 0. The ray's length is arbitrary, and it does not depend on the
    /// objective or its sense.
    ///
    /// Floating point: the row sign conditions hold exactly, but d is only
    /// right up to the solver's tolerances -- treat |d_j| below a tolerance
    /// (relative to |y|) as zero before using an infinite column bound. The
    /// dual simplex may prove infeasibility against bounds its internal
    /// perturbation has tightened by a small epsilon, so alpha - beta can fall
    /// short against the original bounds by about that much. A consumer that
    /// needs a rigorous proof recomputes alpha and beta itself.
    virtual std::vector<Real> getDualRay() const { return {}; }

    /// Certificate of unboundedness (a primal ray), one entry per column, in
    /// the space of the loaded problem (unscaled, original column order).
    ///
    /// Returned when the last solve() proved the LP unbounded; empty after any
    /// other status, after any change to the model since that solve (rows,
    /// column bounds or objective; the status still reads Unbounded), and
    /// from backends that do not produce one (the default; only the dual
    /// simplex does). It certifies unboundedness only together with a
    /// feasible point, which the Unbounded status does not provide.
    ///
    /// Contract, for the ray r and q = A r:
    ///   - c^T r < 0 for minimize, c^T r > 0 for maximize;
    ///   - r_j > 0 only where col_upper_j is infinite, r_j < 0 only where
    ///     col_lower_j is infinite;
    ///   - q_i > 0 only where row_upper_i is infinite, q_i < 0 only where
    ///     row_lower_i is infinite.
    ///
    /// So x + t r stays feasible for every t >= 0 from any feasible x, and the
    /// objective improves without bound. The ray's length is arbitrary.
    ///
    /// Floating point: the column sign conditions hold exactly, but q and the
    /// sign of c^T r only up to the solver's tolerances -- treat |q_i| below
    /// a tolerance (relative to |r| times the row's coefficients) as zero
    /// before using an infinite row side. The dual simplex drops entries its
    /// ratio test skipped; their size is bounded relative to the whole
    /// direction in its scaled space, slacks included, so on badly scaled
    /// models q_i can exceed that tolerance. A consumer that needs a rigorous
    /// proof recomputes q and c^T r itself.
    virtual std::vector<Real> getPrimalRay() const { return {}; }

    /// One status per column, then one per row. Empty after the barrier or PDLP
    /// without crossover. The dual simplex's form a basis only after a solve()
    /// or setBasis().
    virtual std::vector<BasisStatus> getBasis() const = 0;
    /// Start the next solve from this basis, in getBasis()'s order. The barrier
    /// and PDLP ignore it.
    virtual void setBasis(std::span<const BasisStatus> basis) = 0;

    /// Append rows: row i has the entries indices[starts[i] .. starts[i + 1])
    /// (column indices) and values. starts has one entry more than there are
    /// rows, the last indices.size().
    virtual void addRows(std::span<const Index> starts, std::span<const Index> indices,
                         std::span<const Real> values, std::span<const Real> lower,
                         std::span<const Real> upper) = 0;
    /// Remove rows; the others keep their order.
    virtual void removeRows(std::span<const Index> rows) = 0;

    /// Append columns, as column generation does.
    ///
    /// It appends k = obj.size() columns, given column-wise: column t
    /// has the entries indices[starts[t] .. end_t) (row indices) and values,
    /// where end_t is starts[t + 1], or indices.size() for the last column.
    /// starts has k entries, or k + 1 with starts[k] == indices.size(). The
    /// new columns take indices num_cols .. num_cols + k - 1, and obj, lower
    /// and upper (k entries each) are in the model's own sense and units. A
    /// solver that keeps a basis keeps it: the new columns enter nonbasic at
    /// their lower bound when it is finite, else at their upper bound when
    /// that is finite, else (free) at 0. A primal feasible basis stays primal
    /// feasible when those values are 0 (the usual x >= 0 column), since the
    /// row activities do not move; otherwise the basic values shift by the
    /// new columns' contribution.
    /// Throws std::invalid_argument on malformed input (see
    /// checkColumnBatch), changing nothing.
    virtual void addCols(std::span<const Index> starts, std::span<const Index> indices,
                         std::span<const Real> values, std::span<const Real> obj,
                         std::span<const Real> lower, std::span<const Real> upper) = 0;
    /// Remove columns; the survivors keep their relative order. A solver that
    /// keeps a basis keeps it, with a row's logical in place of each removed
    /// basic column. Throws std::invalid_argument on an index out of range,
    /// changing nothing.
    virtual void removeCols(std::span<const Index> cols) = 0;

    /// The bounds of one column.
    virtual void setColBounds(Index col, Real lower, Real upper) = 0;
    /// Row bounds lower <= a_row^T x <= upper, in the model's units.
    virtual void setRowBounds(Index row, Real lower, Real upper) = 0;
    /// The cost of every column, in the model's sense and units.
    virtual void setObjective(std::span<const Real> obj) = 0;
    /// One column's objective coefficient, in the model's sense and units.
    virtual void setColObjective(Index col, Real cost) = 0;
};

}  // namespace mipx
