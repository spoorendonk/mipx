#include "rounded_point.h"

#include "common.h"
#include "mipx/domain.h"
#include "mipx/presolve.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace mipx::heuristic_detail {

RowLocks countRowLocks(const LpProblem& problem) {
    RowLocks locks{std::vector<Int>(problem.num_cols, 0), std::vector<Int>(problem.num_cols, 0)};
    for (Index i = 0; i < problem.num_rows; ++i) {
        const Int has_upper = problem.row_upper[i] < kInf ? 1 : 0;
        const Int has_lower = problem.row_lower[i] > -kInf ? 1 : 0;
        const auto row = problem.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            const Real a = row.values[k];
            if (a > 0.0) {
                locks.up[j] += has_upper;
                locks.down[j] += has_lower;
            } else if (a < 0.0) {
                locks.up[j] += has_lower;
                locks.down[j] += has_upper;
            }
        }
    }
    return locks;
}

std::vector<Index> integerColumnsByLocks(const LpProblem& problem, const RowLocks& locks) {
    std::vector<Index> order;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (isIntegerVar(problem.col_type[j])) {
            order.push_back(j);
        }
    }
    std::ranges::stable_sort(order, std::ranges::greater{}, [&](Index j) {
        return (kFeasTol + locks.up[j]) * (kFeasTol + locks.down[j]);
    });
    return order;
}

RoundedPointDomain fixRoundedPoint(const LpProblem& problem, std::span<const Index> order,
                                   const std::function<Real(Index)>& value_of,
                                   Int propagation_rounds, Deadline deadline) {
    RoundedPointDomain out;
    DomainPropagator& domain = out.domain;
    domain.load(problem);
    // One budget for all the fixings: one per fixing let a model with many
    // integer columns propagate for minutes (#759). Once it is spent the rest
    // is rounded without propagating, and the LP or the feasibility check
    // decides.
    const Int row_visits = static_cast<Int>(
        std::min<int64_t>(int64_t{propagation_rounds} * std::max<Index>(problem.num_rows, 1),
                          std::numeric_limits<Int>::max()));
    Int row_visits_left = row_visits;
    for (const Index j : order) {
        const Real value = std::max(domain.getLower(j), std::min(domain.getUpper(j), value_of(j)));
        if (domain.getLower(j) == value && domain.getUpper(j) == value) {
            continue;
        }
        domain.setBound(j, value, value);
        const bool feasible = domain.propagateWithRowBudget(row_visits_left, &deadline);
        out.row_visits = row_visits - row_visits_left;
        if (!feasible || deadline.passed()) {
            return out;
        }
    }
    out.feasible = true;
    return out;
}

std::optional<HeuristicSolution> acceptRoundedPoint(const LpProblem& problem,
                                                    std::span<const Index> order,
                                                    std::vector<Real> x, Real incumbent) {
    for (const Index j : order) {
        x[j] = std::round(x[j]);
    }
    const Real objective = computeObjective(problem, x);
    if (!betterObjective(problem.sense, objective, incumbent) || !isFeasiblePoint(problem, x)) {
        return std::nullopt;
    }
    return HeuristicSolution{std::move(x), objective};
}

std::vector<Real> lowerBounds(const DomainPropagator& domain, Index num_cols) {
    std::vector<Real> x(num_cols);
    for (Index j = 0; j < num_cols; ++j) {
        x[j] = domain.getLower(j);
    }
    return x;
}

RoundedPointResult completeRoundedPoint(const LpProblem& problem, DualSimplexSolver& lp,
                                        std::span<const Index> order,
                                        const std::function<Real(Index)>& value_of, Real incumbent,
                                        const RoundedPointLimits& limits) {
    RoundedPointResult out;
    const auto fixed = fixRoundedPoint(problem, order, value_of, limits.propagation_rounds,
                                       lp.getOptions().deadline);
    const DomainPropagator& domain = fixed.domain;
    out.row_visits = fixed.row_visits;
    if (!fixed.feasible) {
        return out;
    }
    if (std::cmp_equal(order.size(), problem.num_cols)) {
        out.solution =
            acceptRoundedPoint(problem, {}, lowerBounds(domain, problem.num_cols), incumbent);
        return out;
    }

    struct SavedBound {
        Index col;
        Real lower;
        Real upper;
    };
    std::vector<SavedBound> saved;
    const auto basis = lp.getBasis();
    const Int iteration_limit = lp.getIterationLimit();
    // Only the integer columns: propagation pads a continuous column's bound by
    // the row tolerance, and an LP resting on it returns a point that beats the
    // optimum by that much. The rows hold these columns anyway.
    for (const Index j : order) {
        Real lower = -kInf;
        Real upper = kInf;
        lp.getColBounds(j, lower, upper);
        if (lower != domain.getLower(j) || upper != domain.getUpper(j)) {
            saved.push_back({j, lower, upper});
            lp.setColBounds(j, domain.getLower(j), domain.getUpper(j));
        }
    }
    lp.setIterationLimit(limits.lp_iterations);
    const auto result = lp.solve();
    out.executed_solve = true;
    out.lp_iterations = result.iterations;
    out.work_units = result.work_units;
    if (result.status == Status::Optimal) {
        out.solution = acceptRoundedPoint(problem, order, lp.getPrimalValues(), incumbent);
    }
    for (const auto& bound : saved) {
        lp.setColBounds(bound.col, bound.lower, bound.upper);
    }
    lp.setBasis(basis);
    lp.setIterationLimit(iteration_limit);
    return out;
}

RoundedPointResult solveWithIntegersFixed(const LpProblem& problem, std::span<const Index> order,
                                          const std::function<Real(Index)>& value_of,
                                          Real incumbent, Deadline deadline, Int iteration_limit) {
    RoundedPointResult out;
    LpProblem fixed = problem;
    std::ranges::fill(fixed.col_type, VarType::Continuous);
    // Only the integer columns, as in completeRoundedPoint().
    for (const Index j : order) {
        fixed.col_lower[j] = value_of(j);
        fixed.col_upper[j] = fixed.col_lower[j];
    }
    Presolver presolver;
    presolver.setOptions(PresolveOptions::dualSimplex());
    presolver.setDeadline(deadline);
    const LpProblem reduced = presolver.presolve(fixed);
    if (presolver.isInfeasible() || deadline.passed()) {
        return out;
    }
    DualSimplexSolver lp;
    DualSimplexOptions options;
    options.deadline = deadline;
    lp.setOptions(options);
    lp.setVerbose(false);
    lp.load(reduced);
    lp.setIterationLimit(iteration_limit);
    const LpResult result = lp.solve();
    out.executed_solve = true;
    out.lp_iterations = result.iterations;
    out.work_units = result.work_units;
    if (result.status == Status::Optimal) {
        out.solution = acceptRoundedPoint(problem, order, presolver.postsolve(lp.getPrimalValues()),
                                          incumbent);
    }
    return out;
}

}  // namespace mipx::heuristic_detail
