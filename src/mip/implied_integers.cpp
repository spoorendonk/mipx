#include "implied_integers.h"

#include "mipx/domain.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace mipx {

namespace {

// What a row may be off by in a solution.
constexpr Real kRowTol = 1e-6;

// Propagation and reduced-cost fixing round a marked column's bounds with this.
static_assert(DomainPropagator::kImpliedRoundTol >=
              ImpliedIntegers::kMaxError + DomainPropagator::kIntRoundTol);

}  // namespace

ImpliedIntegers::ImpliedIntegers(const LpProblem& problem)
    : problem_(problem), integral_(problem.num_cols, 0), open_in_row_(problem.num_rows, 0) {
    for (Index j = 0; j < problem.num_cols; ++j) {
        const Real lower = problem.col_lower[j];
        integral_[j] =
            static_cast<char>(isIntegralType(problem.col_type[j]) ||
                              (problem.col_type[j] == VarType::Continuous &&
                               lower == problem.col_upper[j] && lower == std::round(lower)));
    }
    for (Index i = 0; i < problem.num_rows; ++i) {
        const auto row = problem.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            open_in_row_[i] += row.values[k] != 0.0 && integral_[row.indices[k]] == 0 ? 1 : 0;
        }
    }
    // Moving a member to a whole number could break its set or its row.
    const auto tie = [&](std::span<const Index> members) {
        tied_.resize(problem.num_cols, 0);
        for (const Index j : members) {
            tied_[j] = 1;
        }
    };
    for (const auto& members : problem.native_sos1) {
        tie(members);
    }
    for (const auto& members : problem.native_sos2) {
        tie(members);
    }
    for (const auto& set : problem.sos_constraints) {
        tie(set.vars);
    }
    for (const auto& indicator : problem.indicator_constraints) {
        tie(indicator.indices);
    }
}

Implied ImpliedIntegers::of(Index j) const {
    const auto col = problem_.matrix.col(j);
    bool all_rows = true;
    for (Index k = 0; k < col.size(); ++k) {
        const Real a = col.values[k];
        if (a == 0.0) {
            continue;
        }
        const Index i = col.indices[k];
        if (!rowInMultiples(i, j, a)) {
            all_rows = false;
        } else if (problem_.row_lower[i] == problem_.row_upper[i]) {
            return Implied::ByEquation;
        }
    }
    // With the integer columns held, each row and bound then ends the
    // column's range at a whole number, and a best value is at an end.
    // No two such columns share a row, so all of them can move at once.
    const auto whole = [](Real bound) {
        return !std::isfinite(bound) || bound == std::round(bound);
    };
    const bool movable = tied_.empty() || tied_[j] == 0;
    return all_rows && movable && whole(problem_.col_lower[j]) && whole(problem_.col_upper[j])
               ? Implied::AtBest
               : Implied::No;
}

std::vector<Index> ImpliedIntegers::byEquations(const LpProblem& problem, Real max_error) {
    ImpliedIntegers known(problem);
    const auto equationInOneColumn = [&](Index i) {
        return known.open_in_row_[i] == 1 && problem.row_lower[i] == problem.row_upper[i];
    };
    std::vector<Index> todo;
    for (Index i = 0; i < problem.num_rows; ++i) {
        if (equationInOneColumn(i)) {
            todo.push_back(i);
        }
    }
    // How far each marked column can be from a whole number.
    std::vector<Real> error(problem.num_cols, 0.0);
    std::vector<Index> marked;
    // Breadth first, so that a chain is as short as the rows allow.
    for (std::size_t at = 0; at < todo.size(); ++at) {
        const Index i = todo[at];
        if (known.open_in_row_[i] != 1) {
            continue;  // Another equation has marked its column.
        }
        Index j = -1;
        Real a = 0.0;
        Real row_error = kRowTol;
        const auto row = problem.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            const Index col = row.indices[k];
            if (row.values[k] != 0.0 && known.integral_[col] == 0) {
                j = col;
                a = row.values[k];
            } else {
                row_error += std::abs(row.values[k]) * error[col];
            }
        }
        if (problem.col_type[j] != VarType::Continuous || !known.rowInMultiples(i, j, a) ||
            !(row_error <= max_error * std::abs(a))) {
            continue;
        }
        known.integral_[j] = 1;
        error[j] = row_error / std::abs(a);
        marked.push_back(j);
        const auto col = problem.matrix.col(j);
        for (Index k = 0; k < col.size(); ++k) {
            const Index r = col.indices[k];
            if (col.values[k] != 0.0) {
                --known.open_in_row_[r];
                if (equationInOneColumn(r)) {
                    todo.push_back(r);
                }
            }
        }
    }
    std::ranges::sort(marked);
    return marked;
}

// Whether row i, in which column j has coefficient a, has only integral
// other columns, and their coefficients and the finite sides are whole
// multiples of a: each side then holds x_j to a whole number. The multiples
// are exact (fmod does not round), as a ratio that is only nearly whole
// strays without limit over a wide column.
bool ImpliedIntegers::rowInMultiples(Index i, Index j, Real a) const {
    // A row holds to a tolerance only, which leaves x_j that over |a| from
    // a whole number. Presolve has the same limit (#990).
    constexpr Real kMinCoefficient = 1.0;
    // Column j is not integral itself, so each row is read at most once.
    if (open_in_row_[i] != 1 || !(std::abs(a) >= kMinCoefficient)) {
        return false;
    }
    const auto multiple = [a](Real v) { return std::fmod(v, a) == 0.0; };
    for (const Real side : {problem_.row_lower[i], problem_.row_upper[i]}) {
        if (std::isfinite(side) && !multiple(side)) {
            return false;
        }
    }
    const auto row = problem_.matrix.row(i);
    for (Index k = 0; k < row.size(); ++k) {
        if (row.indices[k] != j && !multiple(row.values[k])) {
            return false;
        }
    }
    return true;
}

LpProblem withIntegerColumns(const LpProblem& problem, std::span<const Index> cols) {
    LpProblem typed = problem;
    for (const Index j : cols) {
        const Real lower = std::ceil(problem.col_lower[j] - ImpliedIntegers::kMaxError);
        const Real upper = std::floor(problem.col_upper[j] + ImpliedIntegers::kMaxError);
        if (lower <= upper) {
            typed.col_type[j] = VarType::Integer;
            typed.col_lower[j] = lower;
            typed.col_upper[j] = upper;
        }
    }
    return typed;
}

}  // namespace mipx
