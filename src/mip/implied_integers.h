#pragma once

#include "mipx/core.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

struct LpProblem;

/// Whether every value of a column of this type is whole.
[[nodiscard]] inline bool isIntegralType(VarType type) {
    return type == VarType::Integer || type == VarType::Binary || type == VarType::SemiInteger;
}

/// How a continuous column is known to take whole values (#999).
enum class Implied : std::uint8_t {
    No,
    /// By an equation, in every solution.
    ByEquation,
    /// In some solution at least as good as any given one, so in a best one.
    AtBest,
};

/// Continuous columns that their rows make integer. Both rules are HiGHS's
/// (HPresolve::isImpliedIntegral): the equation's is its primal detection, the
/// one over all rows its dual detection.
class ImpliedIntegers {
public:
    explicit ImpliedIntegers(const LpProblem& problem);

    /// Column j is continuous and not fixed. Columns accepted here do not count
    /// as integer for another: for AtBest that would need an argument for all
    /// of them at once.
    [[nodiscard]] Implied of(Index j) const;

    /// The unfixed continuous columns that an equation makes integer in every
    /// solution, sorted, with a column found this way counted as integer for
    /// the next equation (#1149). An equation holds to a tolerance only, so a
    /// chain of them lets a column stray further from a whole number at each
    /// step: a column that could stray by more than max_error is left out.
    [[nodiscard]] static std::vector<Index> byEquations(const LpProblem& problem,
                                                        Real max_error = kMaxError);

    /// Ten equations with coefficients of one, each off by the row tolerance.
    static constexpr Real kMaxError = 1e-5;

private:
    [[nodiscard]] bool rowInMultiples(Index i, Index j, Real a) const;

    const LpProblem& problem_;
    std::vector<char> integral_;
    std::vector<Index> open_in_row_;  // Each row's columns that are not integral.
    std::vector<char> tied_;          // In a set or an indicator row; empty without any.
};

/// The problem with these columns of byEquations() typed Integer, for code that
/// takes an integer column's bounds to be whole, as load() makes them: theirs
/// are rounded inward. A column with no whole number in its bounds, which
/// leaves the problem without a solution, stays as it is.
[[nodiscard]] LpProblem withIntegerColumns(const LpProblem& problem, std::span<const Index> cols);

}  // namespace mipx
