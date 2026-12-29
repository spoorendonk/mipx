#pragma once

#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristics.h"
#include "mipx/lp_problem.h"

#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace mipx::heuristic_detail {

/// Rows that block raising (up) or lowering (down) each column.
struct RowLocks {
    std::vector<Int> up;
    std::vector<Int> down;
};

[[nodiscard]] RowLocks countRowLocks(const LpProblem& problem);

/// The integer columns, most up-times-down locks first, as HiGHS's
/// setupIntCols.
[[nodiscard]] std::vector<Index> integerColumnsByLocks(const LpProblem& problem,
                                                       const RowLocks& locks);

struct RoundedPointLimits {
    Int lp_iterations = 10000;
    /// Passes' worth over the rows that all the fixings of a point may
    /// propagate together; past it the rest is fixed without propagating.
    Int propagation_rounds = 100;
};

struct RoundedPointResult {
    std::optional<HeuristicSolution> solution;
    bool executed_solve = false;
    Int lp_iterations = 0;
    Int row_visits = 0;
    double work_units = 0.0;
};

struct RoundedPointDomain {
    DomainPropagator domain;
    bool feasible = false;  // Every fixing held and the deadline has not passed.
    Int row_visits = 0;
};

/// Fix the integer columns in `order` at `value_of(column)`, each moved into
/// the bounds that propagating the fixings before it left.
[[nodiscard]] RoundedPointDomain fixRoundedPoint(const LpProblem& problem,
                                                 std::span<const Index> order,
                                                 const std::function<Real(Index)>& value_of,
                                                 Int propagation_rounds, Deadline deadline);

/// `x` with the columns in `order` rounded, if it is feasible and better than
/// `incumbent`.
[[nodiscard]] std::optional<HeuristicSolution> acceptRoundedPoint(const LpProblem& problem,
                                                                  std::span<const Index> order,
                                                                  std::vector<Real> x,
                                                                  Real incumbent);

[[nodiscard]] std::vector<Real> lowerBounds(const DomainPropagator& domain, Index num_cols);

/// HiGHS's tryRoundedPoint: fixRoundedPoint(), then solve `lp`, on the rows of `problem` or more,
/// for the continuous columns. `lp` gets its basis and bounds back, its solution is not. No
/// solution once the LP's deadline has passed.
[[nodiscard]] RoundedPointResult completeRoundedPoint(
    const LpProblem& problem, DualSimplexSolver& lp, std::span<const Index> order,
    const std::function<Real(Index)>& value_of, Real incumbent, const RoundedPointLimits& limits);

/// The LP over the continuous columns with each integer one fixed at `value_of(column)`,
/// which has to be integral and within its bounds. Presolved, as in HiGHS: with them fixed
/// little of it is left, and unpresolved it took 12 s instead of 0.1 s on uccase9 (#1020).
[[nodiscard]] RoundedPointResult solveWithIntegersFixed(const LpProblem& problem,
                                                        std::span<const Index> order,
                                                        const std::function<Real(Index)>& value_of,
                                                        Real incumbent, Deadline deadline,
                                                        Int iteration_limit);

}  // namespace mipx::heuristic_detail
