#pragma once

#include "mipx/lp_solver.h"

#include <optional>
#include <span>
#include <vector>

namespace mipx {

class Deadline;
class DualSimplexSolver;
struct DualSimplexOptions;

struct CrossoverBound {
    BasisStatus status;
    Real distance;
};

CrossoverBound nearestCrossoverBound(Real value, Real lower, Real upper);

// Construct a full-rank simplex start in the original model's space from an
// interior solution. The basis still needs simplex cleanup to prove optimality.
std::optional<std::vector<BasisStatus>> crossoverBasis(const LpProblem& lp,
                                                       std::span<const Real> primal,
                                                       std::span<const Real> reduced_costs,
                                                       const Deadline& deadline);

struct CrossoverPushStats {
    Int dual_pushes = 0;
    Int dual_push_pivots = 0;
    Int primal_pushes = 0;
    Int primal_push_pivots = 0;
    Int lu_factors = 0;
};

// From crossoverBasis()'s basis to one that is optimal for the clipped point
// and prices, `matrix` being [A | -I] and `row_prices` y with reduced costs
// c - A^T y. Nullopt on the deadline or numerical trouble.
std::optional<std::vector<BasisStatus>> pushCrossoverBasis(
    const LpProblem& lp, const SparseMatrix& matrix, std::span<const Real> primal,
    std::span<const Real> row_prices, std::vector<BasisStatus> basis, const Deadline& deadline,
    CrossoverPushStats& stats);

// The options of the simplex that cleans up after a barrier or PDLP solve, and
// of the barrier's cold one, but for the deadline and the stop flag. `mip` is
// for the root LP of a MIP.
DualSimplexOptions crossoverCleanupOptions(bool mip);

// Clean up the candidate in an already loaded simplex solver, leaving the
// factorization and solution available to callers that need to reoptimize.
LpResult solveCrossoverBasis(DualSimplexSolver& simplex, std::span<const BasisStatus> basis);

}  // namespace mipx
