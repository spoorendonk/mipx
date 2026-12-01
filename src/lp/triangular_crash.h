#pragma once

#include "mipx/core.h"
#include "mipx/dual_simplex.h"
#include "mipx/sparse_matrix.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx::detail {

/// The LP the crash reads: min c'x, row_lower <= Ax <= row_upper, and bounds.
struct TriangularCrashLp {
    const SparseMatrix& matrix;
    std::span<const Real> obj;
    std::span<const Real> col_lower;
    std::span<const Real> col_upper;
    std::span<const Real> row_lower;
    std::span<const Real> row_upper;
};

struct TriangularCrashTolerances {
    Real primal = 1e-7;
    Real dual = 1e-7;
    Real pivot = 1e-3;
};

/// Structural `col` becomes basic in `row`, whose logical goes to its upper
/// bound (`at_upper`) or its lower one.
struct TriangularCrashPivot {
    Index row = -1;
    Index col = -1;
    bool at_upper = false;
};

struct TriangularCrashResult {
    std::vector<TriangularCrashPivot> pivots;
    /// The structurals' reduced costs at the crash basis, zero for the pivots'
    /// columns. The basis is triangular in the order of `pivots`.
    std::vector<Real> reduced_cost;
    /// Whether a structural sits at its upper bound, for those not in `pivots`.
    std::vector<std::uint8_t> col_at_upper;
    Index set_rows = 0;         // rows of the GUB or network set
    Index infeasible_rows = 0;  // those found infeasible when reached
    Index blocked_rows = 0;     // those with an entry of an earlier pivot column
    std::uint64_t visited = 0;  // entries visited, for the work counter
};

/// The rows of the set, in the order the crash takes them: disjoint rows (Gub),
/// or rows that are a network after row and column scaling and reflection
/// (Network), each taken greedily by ascending conflicts (the sum over a row's
/// columns of their other entries).
[[nodiscard]] std::vector<Index> triangularCrashRows(const SparseMatrix& matrix,
                                                     TriangularCrash mode, std::uint64_t& visited);

/// A crash basis from the slack basis (#614). For each row of the set that no
/// earlier pivot column has an entry in, and whose activity misses a bound,
/// the dual ratio test (bound flips included) over the row's columns picks the
/// entering one and the row's logical leaves to that bound. So every step is a
/// dual simplex pivot whose pivot row is the row itself, and a reduced cost
/// that is dual feasible at the slack basis stays so. A step the wrong way
/// from a reduced cost infeasible within tol.dual can leave others infeasible
/// by up to tol.dual times their entry in the row; the simplex absorbs those.
/// `x` holds the structurals' values at the slack basis.
[[nodiscard]] TriangularCrashResult triangularCrash(const TriangularCrashLp& lp,
                                                    std::span<const Real> x, TriangularCrash mode,
                                                    const TriangularCrashTolerances& tol);

}  // namespace mipx::detail
