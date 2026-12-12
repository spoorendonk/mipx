#include "common.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace mipx {

using namespace heuristic_detail;

namespace {

/// splitmix64's next value in [0.1, 0.9), HiGHS's range for the threshold.
Real nextThreshold(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return 0.1 + 0.8 * static_cast<Real>(z >> 11U) * 0x1.0p-53;
}

struct RowLocks {
    std::vector<Int> up;
    std::vector<Int> down;
};

/// Rows that block raising (up) or lowering (down) each column.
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

}  // namespace

std::optional<HeuristicSolution> LpRoundingHeuristic::run(const LpProblem& problem,
                                                          DualSimplexSolver& lp,
                                                          std::span<const Real> primals,
                                                          Real incumbent) {
    last_executed_solve_ = false;
    last_lp_iterations_ = 0;
    last_row_visits_ = 0;
    last_work_units_ = 0.0;

    const Index n = problem.num_cols;
    const RowLocks locks = countRowLocks(problem);
    std::vector<Index> order;
    for (Index j = 0; j < n; ++j) {
        if (isIntegerVar(problem.col_type[j])) {
            order.push_back(j);
        }
    }
    // Most up-times-down locks first, as HiGHS's setupIntCols.
    std::ranges::stable_sort(order, std::ranges::greater{}, [&](Index j) {
        return (kFeasTol + locks.up[j]) * (kFeasTol + locks.down[j]);
    });

    DomainPropagator domain;
    domain.load(problem);
    // One budget for all the fixings: one per fixing let a model with many
    // integer columns propagate for minutes (#759). Once it is spent the rest
    // is rounded without propagating, and the LP or the feasibility check
    // decides.
    const Deadline deadline = lp.getOptions().deadline;
    const Int row_visits = static_cast<Int>(
        std::min<int64_t>(int64_t{propagation_rounds_} * std::max<Index>(problem.num_rows, 1),
                          std::numeric_limits<Int>::max()));
    Int row_visits_left = row_visits;
    uint64_t state = seed_;
    for (const Index j : order) {
        Real value = 0.0;
        if (locks.up[j] == 0) {
            value = std::ceil(primals[j] - kFeasTol);
        } else if (locks.down[j] == 0) {
            value = std::floor(primals[j] + kFeasTol);
        } else {
            value = std::floor(primals[j] + nextThreshold(state));
        }
        value = std::max(domain.getLower(j), std::min(domain.getUpper(j), value));
        if (domain.getLower(j) == value && domain.getUpper(j) == value) {
            continue;
        }
        domain.setBound(j, value, value);
        const bool feasible = domain.propagateWithRowBudget(row_visits_left, &deadline);
        last_row_visits_ = row_visits - row_visits_left;
        if (!feasible || deadline.passed()) {
            return std::nullopt;
        }
    }

    if (std::cmp_equal(order.size(), n)) {
        std::vector<Real> x(n);
        for (Index j = 0; j < n; ++j) {
            x[j] = domain.getLower(j);
        }
        const Real objective = computeObjective(problem, x);
        if (!betterObjective(problem.sense, objective, incumbent) || !isFeasiblePoint(problem, x)) {
            return std::nullopt;
        }
        return HeuristicSolution{std::move(x), objective};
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
    lp.setIterationLimit(subproblem_iter_limit_);
    const auto result = lp.solve();
    last_executed_solve_ = true;
    last_lp_iterations_ = result.iterations;
    last_work_units_ = result.work_units;
    std::optional<HeuristicSolution> found;
    if (result.status == Status::Optimal) {
        auto x = lp.getPrimalValues();
        for (const Index j : order) {
            x[j] = std::round(x[j]);
        }
        const Real objective = computeObjective(problem, x);
        if (betterObjective(problem.sense, objective, incumbent) && isFeasiblePoint(problem, x)) {
            found = HeuristicSolution{std::move(x), objective};
        }
    }
    for (const auto& bound : saved) {
        lp.setColBounds(bound.col, bound.lower, bound.upper);
    }
    lp.setBasis(basis);
    lp.setIterationLimit(iteration_limit);
    return found;
}

}  // namespace mipx
