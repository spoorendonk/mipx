#include "mipx/objective_integrality.h"

#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace mipx {

namespace {

constexpr std::int64_t kMaxDenominator = 1000;
constexpr std::int64_t kMaxScale = 1000000;
// Absolute, as SCIP's integrality epsilon is: a relative one would snap any
// coefficient past ~1e9 to an integer whatever its fraction.
constexpr Real kRationalTol = 1e-9;
// The pruning tolerance every node test used before #261.
constexpr Real kStandardPruneTol = 1e-6;
// The margin left above incumbent - s for the LP bound's own rounding: a share
// of s, or a relative one on large objectives, whichever is larger.
constexpr Real kLatticeMargin = 1e-3;
constexpr Real kRelativeMargin = 1e-7;
// Coefficients beyond this are integers or rejected: m * c must stay exact.
constexpr Real kMaxCoefficient = 1e9;
// The most a solution's objective may stray from the lattice through the
// coefficients' own rounding, sum |c_j - k_j s| max(|l_j|, |u_j|), as a share
// of the margin pruneBound leaves (kLatticeMargin s).
constexpr Real kMaxDriftShare = 0.1;

bool isIntegralType(VarType type) {
    return type == VarType::Integer || type == VarType::Binary || type == VarType::SemiInteger;
}

// The denominator of the first continued-fraction convergent of x > 0 within
// kRationalTol of it, or 0 when none has a denominator up to kMaxDenominator.
std::int64_t rationalDenominator(Real x) {
    const Real tol = kRationalTol;
    if (std::abs(x - std::round(x)) <= tol) {
        return 1;
    }
    if (x > kMaxCoefficient) {
        return 0;
    }
    // h/k runs through the convergents, seeded with h_-2/k_-2 = 0/1 and
    // h_-1/k_-1 = 1/0.
    std::int64_t h_prev = 0;
    std::int64_t h = 1;
    std::int64_t k_prev = 1;
    std::int64_t k = 0;
    Real r = x;
    while (true) {
        const auto a = static_cast<std::int64_t>(std::floor(r));
        const std::int64_t h_next = a * h + h_prev;
        const std::int64_t k_next = a * k + k_prev;
        if (k_next > kMaxDenominator) {
            return 0;
        }
        // k x - h, rounded once: the quotient h / k would hide up to an ulp of x.
        const auto k_real = static_cast<Real>(k_next);
        if (std::abs(std::fma(k_real, x, -static_cast<Real>(h_next))) <= tol * k_real) {
            return k_next;
        }
        h_prev = h;
        h = h_next;
        k_prev = k;
        k = k_next;
        const Real frac = r - static_cast<Real>(a);
        if (frac <= 0.0) {
            return 0;
        }
        r = 1.0 / frac;
        // From here k >= 1, so a partial quotient past the limit takes the
        // next denominator past it too; stopping here keeps a * h exact.
        if (r > static_cast<Real>(kMaxDenominator) + 1.0) {
            return 0;
        }
    }
}

}  // namespace

Real ObjectiveLattice::pruneBound(Real incumbent) const {
    const Real standard = incumbent - kStandardPruneTol;
    if (!detected() || !std::isfinite(incumbent)) {
        return standard;
    }
    // A best solution that the standard test keeps is below `standard` and on
    // the lattice, so at or below the last lattice point there. Others need not
    // be on it, nor the incumbent: a column can be implied integer at a best
    // solution only, and a root fixing may exclude the incumbent.
    const Real below = offset + (std::floor((standard - offset) / scale) * scale);
    return std::min(standard, below + margin(below));
}

Real ObjectiveLattice::margin(Real value) const {
    return std::max(kLatticeMargin * scale, kRelativeMargin * std::max(1.0, std::abs(value)));
}

Real ObjectiveLattice::roundUpBound(Real bound) const {
    if (!detected() || !std::isfinite(bound)) {
        return bound;
    }
    const Real point = offset + (std::ceil((bound - margin(bound) - offset) / scale) * scale);
    return std::max(bound, point);
}

namespace {

struct CostedColumn {
    Index col;
    Real coef;  // |c_j|
};

// How a continuous column is known to take whole values (#999).
enum class Implied : std::uint8_t {
    No,
    // By an equation, in every solution.
    ByEquation,
    // In some solution at least as good as any given one, so in a best one.
    AtBest,
};

// Both rules are HiGHS's (HPresolve::isImpliedIntegral): the equation's is its
// primal detection, the one over all rows its dual detection.
class ImpliedIntegers {
public:
    explicit ImpliedIntegers(const LpProblem& problem)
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

    // Column j is continuous and not fixed. Columns accepted here do not count
    // as integer for another: for AtBest that would need an argument for all
    // of them at once, and for ByEquation it found none on #999's 89 models.
    [[nodiscard]] Implied of(Index j) const {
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

private:
    // Whether row i, in which column j has coefficient a, has only integral
    // other columns, and their coefficients and the finite sides are whole
    // multiples of a: each side then holds x_j to a whole number. The multiples
    // are exact (fmod does not round), as a ratio that is only nearly whole
    // strays without limit over a wide column.
    [[nodiscard]] bool rowInMultiples(Index i, Index j, Real a) const {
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

    const LpProblem& problem_;
    std::vector<char> integral_;
    std::vector<Index> open_in_row_;  // Each row's columns that are not integral.
    std::vector<char> tied_;          // In a set or an indicator row; empty without any.
};

// The unfixed columns with a cost into `costed`, the fixed ones' contribution
// into the lattice's offset. False when one of them rules a lattice out.
bool collectCostedColumns(const LpProblem& problem, bool accept_implied,
                          std::vector<CostedColumn>& costed, ObjectiveLattice& lattice) {
    std::optional<ImpliedIntegers> implied;
    for (Index j = 0; j < problem.num_cols; ++j) {
        const Real c = problem.obj[j];
        if (c == 0.0) {
            continue;
        }
        if (!std::isfinite(c)) {
            return false;
        }
        const VarType type = problem.col_type[j];
        // A semi-continuous column is 0 or anywhere in [l, u], fixed or not.
        if (type == VarType::SemiContinuous) {
            return false;
        }
        if (type != VarType::SemiInteger && problem.col_lower[j] == problem.col_upper[j]) {
            lattice.offset += c * problem.col_lower[j];
            continue;
        }
        if (!isIntegralType(type)) {
            if (!accept_implied) {
                return false;
            }
            if (!implied) {
                implied.emplace(problem);
            }
            switch (implied->of(j)) {
                case Implied::No:
                    return false;
                case Implied::ByEquation:
                    ++lattice.implied_by_equation;
                    break;
                case Implied::AtBest:
                    ++lattice.implied_at_best;
                    break;
            }
        }
        costed.push_back({j, std::abs(c)});
    }
    return true;
}

// The lcm m of the coefficients' rational denominators, or 0 when one has
// none or m passes kMaxScale.
std::int64_t commonDenominator(const std::vector<CostedColumn>& costed) {
    std::int64_t m = 1;
    for (const CostedColumn& entry : costed) {
        const std::int64_t q = rationalDenominator(entry.coef);
        if (q == 0) {
            return 0;
        }
        m = std::lcm(m, q);
        if (m > kMaxScale) {
            return 0;
        }
    }
    return m;
}

// s = gcd(m c_j) / m, or 0 when a coefficient is not within kRationalTol of
// its lattice point k_j / m, or when their distances, times how far each
// column reaches, could move a solution off the lattice by more than
// kMaxDriftShare of pruneBound's margin.
Real latticeScale(const LpProblem& problem, const std::vector<CostedColumn>& costed,
                  std::int64_t m) {
    const Real scale_m = static_cast<Real>(m);
    std::int64_t g = 0;
    Real drift = 0.0;
    for (const CostedColumn& entry : costed) {
        const Real mc = scale_m * entry.coef;
        if (mc > 9.0e15) {
            return 0.0;
        }
        const std::int64_t k = std::llround(mc);
        // m c - k, rounded once: the quotient k / m would hide up to an ulp of c.
        const Real delta = std::abs(std::fma(scale_m, entry.coef, -static_cast<Real>(k))) / scale_m;
        if (delta > kRationalTol) {
            return 0.0;
        }
        if (delta > 0.0) {
            const Real reach = std::max(std::abs(problem.col_lower[entry.col]),
                                        std::abs(problem.col_upper[entry.col]));
            if (std::isfinite(reach)) {
                drift += delta * reach;
            } else if (entry.coef != static_cast<Real>(k) / scale_m) {
                // Without a limit on the column only k / m as written will do:
                // a cost of 0.1 is the double nearest to 1 / 10, never 1 / 10.
                return 0.0;
            }
        }
        g = std::gcd(g, k);
    }
    if (g == 0) {
        return 0.0;
    }
    const Real scale = static_cast<Real>(g) / scale_m;
    return drift > kMaxDriftShare * kLatticeMargin * scale ? 0.0 : scale;
}

}  // namespace

ObjectiveLattice detectObjectiveLattice(const LpProblem& problem, bool accept_implied) {
    ObjectiveLattice lattice;
    lattice.offset = problem.obj_offset;
    std::vector<CostedColumn> costed;
    if (!collectCostedColumns(problem, accept_implied, costed, lattice) || costed.empty() ||
        !std::isfinite(lattice.offset)) {
        return {};
    }
    const std::int64_t m = commonDenominator(costed);
    if (m == 0) {
        return {};
    }
    lattice.scale = latticeScale(problem, costed, m);
    return lattice.detected() ? lattice : ObjectiveLattice{};
}

}  // namespace mipx
