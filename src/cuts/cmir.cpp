// The CMIR separator's cut generation is translated from HiGHS 1.16.1:
// highs/mip/HighsCutGeneration.cpp (preprocessBaseInequality and
// cmirCutGenerationHeuristic), #739. HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// Deviations from HiGHS, none a correctness matter:
// - The base inequality is one row (either side), with each column shifted to
//   its finite lower bound or complemented to its finite upper bound; HiGHS's
//   HighsTransformedLp can also substitute variable bounds.
// - HiGHS computes the final cut in its double-double HighsCDouble; here in
//   double. The cut then passes addViolatedCut's numerical screen.
// - HiGHS's postprocessCut is not translated: a coefficient below kTinyCoef is
//   relaxed away against its bound in the transformed space instead.

#include "../presolve/integral_scale.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace mipx {

namespace {

constexpr Real kCoeffTol = 1e-10;
// An integer column's bound within this of an integer is that integer.
constexpr Real kIntBoundTol = 1e-9;

// HiGHS's constants, at its default mip_feasibility_tolerance.
constexpr Real kFeasTol = 1e-6;
constexpr Real kHighsTiny = 1e-14;
constexpr Real kHighsInvMacheps = 1.0 / std::numeric_limits<Real>::epsilon();
constexpr Real kMaxCmirScale = 1e6;
constexpr Real kF0Min = 0.005;
constexpr Real kF0Max = 0.995;
// HiGHS calls the heuristic with a minimum efficacy of 10 * feastol.
constexpr Real kMinEfficacy = 10.0 * kFeasTol;
// A transformed cut coefficient smaller than this is relaxed away.
constexpr Real kTinyCoef = 1e-12;

/// One base inequality sum_i vals[i] * x'_i <= rhs over transformed columns
/// x'_i = sign[i] * x_{cols[i]} + offset[i], each in [0, upper[i]], with the
/// point's value solval[i]. Complementing x'_i (flip) keeps that form.
struct BaseInequality {
    std::vector<Index> cols;
    std::vector<Real> vals;
    std::vector<Real> upper;
    std::vector<Real> solval;
    std::vector<Real> sign;
    std::vector<Real> offset;
    std::vector<char> integral;
    Real rhs = 0.0;

    [[nodiscard]] std::size_t size() const { return cols.size(); }

    void clear() {
        cols.clear();
        vals.clear();
        upper.clear();
        solval.clear();
        sign.clear();
        offset.clear();
        integral.clear();
        rhs = 0.0;
    }

    /// HighsCutGeneration::flipComplementation: x'' = upper - x'.
    void flip(std::size_t i) {
        solval[i] = upper[i] - solval[i];
        rhs -= upper[i] * vals[i];
        vals[i] = -vals[i];
        sign[i] = -sign[i];
        offset[i] = upper[i] - offset[i];
    }

    /// Drop the zero coefficients, keeping the order of the rest.
    void removeZeros() {
        std::size_t out = 0;
        for (std::size_t i = 0; i < size(); ++i) {
            if (vals[i] == 0.0) {
                continue;
            }
            cols[out] = cols[i];
            vals[out] = vals[i];
            upper[out] = upper[i];
            solval[out] = solval[i];
            sign[out] = sign[i];
            offset[out] = offset[i];
            integral[out] = integral[i];
            ++out;
        }
        cols.resize(out);
        vals.resize(out);
        upper.resize(out);
        solval.resize(out);
        sign.resize(out);
        offset.resize(out);
        integral.resize(out);
    }

    /// HighsCutGeneration::updateViolationAndNorm.
    void updateViolationAndNorm(std::size_t i, Real aj, Real& violation, Real& norm) const {
        violation += aj * solval[i];
        if (aj > 0 && solval[i] <= kFeasTol) {
            return;
        }
        if (aj < 0 && solval[i] >= upper[i] - kFeasTol) {
            return;
        }
        norm += aj * aj;
    }
};

/// Transform `side` * row <= `side_rhs` into a base inequality over columns
/// at their lower bound, or complemented to their upper bound where the lower
/// one is infinite. False when a column is free.
bool transformRow(const LpProblem& problem, std::span<const Index> indices,
                  std::span<const Real> values, Real side, Real side_rhs,
                  std::span<const Real> primals, BaseInequality& base) {
    base.clear();
    base.rhs = side_rhs;
    for (std::size_t p = 0; p < indices.size(); ++p) {
        const Index j = indices[p];
        const Real a = side * values[p];
        // An integer column's shift must be integral, or x' is not integer:
        // round its bounds inward, as HiGHS's domain holds them.
        const bool integer = problem.col_type[j] != VarType::Continuous;
        const Real lb =
            integer ? std::ceil(problem.col_lower[j] - kIntBoundTol) : problem.col_lower[j];
        const Real ub =
            integer ? std::floor(problem.col_upper[j] + kIntBoundTol) : problem.col_upper[j];
        if (a == 0.0) {
            continue;
        }
        if (std::abs(a) < kCoeffTol) {
            // Relaxed against the bound that makes a * x smallest.
            const Real bound = a > 0.0 ? lb : ub;
            if (!std::isfinite(bound)) {
                return false;
            }
            base.rhs -= a * bound;
            continue;
        }
        const Real x = j < static_cast<Index>(primals.size()) ? primals[j] : 0.0;
        Real val = 0.0;
        Real sign = 0.0;
        Real offset = 0.0;
        Real upper = kInf;
        if (std::isfinite(lb)) {
            // x' = x - lb.
            base.rhs -= a * lb;
            val = a;
            sign = 1.0;
            offset = -lb;
            upper = std::isfinite(ub) ? ub - lb : kInf;
        } else if (std::isfinite(ub)) {
            // x' = ub - x.
            base.rhs -= a * ub;
            val = -a;
            sign = -1.0;
            offset = ub;
        } else {
            return false;
        }
        base.cols.push_back(j);
        base.vals.push_back(val);
        base.upper.push_back(upper);
        base.solval.push_back(std::clamp(sign * x + offset, 0.0, upper));
        base.sign.push_back(sign);
        base.offset.push_back(offset);
        base.integral.push_back(0);
    }
    return base.size() > 0;
}

/// HighsCutGeneration::scale: multiply the inequality by a power of two that
/// brings `max_abs_val` near 1, at most 2^10. Returns the factor.
Real scaleBase(BaseInequality& base, Real max_abs_val) {
    int expshift = 0;
    std::frexp(max_abs_val, &expshift);
    expshift = std::min(10, -expshift);
    base.rhs = std::ldexp(base.rhs, expshift);
    for (Real& v : base.vals) {
        v = std::ldexp(v, expshift);
    }
    return std::ldexp(1.0, expshift);
}

/// HighsCutGeneration::preprocessBaseInequality. Returns false when the
/// inequality is redundant or unusable. `initial_scale` is the factor the
/// inequality was scaled by.
bool preprocessBase(const LpProblem& problem, BaseInequality& base, Real& initial_scale) {
    Real maxact = -kFeasTol;
    Real max_abs_val = 0.0;
    for (Real v : base.vals) {
        max_abs_val = std::max(std::abs(v), max_abs_val);
    }
    initial_scale = scaleBase(base, max_abs_val);

    std::size_t num_zeros = 0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        // Integer columns with small coefficients are relaxed to continuous
        // ones, for numerical safety.
        base.integral[i] = problem.col_type[base.cols[i]] != VarType::Continuous &&
                           std::abs(base.vals[i]) > 10.0 * kFeasTol;
        if (base.integral[i] == 0) {
            if (base.upper[i] < 2.0 * base.solval[i]) {
                base.flip(i);
            }
            // Relax positive continuous columns and those with small
            // contributions.
            if (base.vals[i] > 0.0 || std::abs(base.vals[i]) * base.upper[i] <= 10.0 * kFeasTol) {
                if (base.vals[i] < 0.0) {
                    if (!std::isfinite(base.upper[i])) {
                        return false;
                    }
                    base.rhs -= base.vals[i] * base.upper[i];
                }
                ++num_zeros;
                base.vals[i] = 0.0;
                continue;
            }
        } else {
            if (std::isfinite(base.upper[i]) &&
                std::abs(base.vals[i] * base.upper[i]) > kHighsInvMacheps) {
                return false;
            }
            if (base.vals[i] > 0.0) {
                maxact += base.vals[i] * base.upper[i];
            }
        }
    }

    const auto max_len = static_cast<std::size_t>(100 + 0.15 * problem.num_cols);
    if (base.size() - num_zeros > max_len) {
        const std::size_t num_cancel = base.size() - num_zeros - max_len;
        std::vector<std::size_t> cancel;
        for (std::size_t i = 0; i < base.size(); ++i) {
            const Real slack = base.vals[i] > 0.0 ? base.solval[i] : base.upper[i] - base.solval[i];
            if (slack <= kFeasTol) {
                cancel.push_back(i);
            }
        }
        if (cancel.size() < num_cancel) {
            return false;
        }
        if (cancel.size() > num_cancel) {
            std::partial_sort(cancel.begin(),
                              cancel.begin() + static_cast<std::ptrdiff_t>(num_cancel),
                              cancel.end(), [&](std::size_t a, std::size_t b) {
                                  return std::abs(base.vals[a]) < std::abs(base.vals[b]);
                              });
        }
        for (std::size_t k = 0; k < num_cancel; ++k) {
            const std::size_t j = cancel[k];
            if (base.vals[j] < 0.0) {
                base.rhs -= base.vals[j] * base.upper[j];
            } else {
                maxact -= base.vals[j] * base.upper[j];
            }
            base.vals[j] = 0.0;
        }
    }

    base.removeZeros();
    return maxact > base.rhs;
}

/// Violation and squared norm of the CMIR inequality for divisor `delta`, in
/// HiGHS's efficacy measure. False when delta's rhs fraction is unusable.
bool cmirEfficacy(const BaseInequality& base, const std::vector<std::size_t>& integer_inds,
                  Real continuous_contribution, Real continuous_sqrnorm, Real delta,
                  Real& efficacy) {
    const Real scale = 1.0 / delta;
    const Real scalrhs = base.rhs * scale;
    const Real downrhs = std::floor(scalrhs);
    const Real f0 = scalrhs - downrhs;
    if (f0 < kF0Min || f0 > kF0Max) {
        return false;
    }
    const Real oneoveroneminusf0 = 1.0 / (1.0 - f0);
    if (oneoveroneminusf0 > kMaxCmirScale) {
        return false;
    }
    const Real contscale = scale * oneoveroneminusf0;
    Real sqrnorm = contscale * contscale * continuous_sqrnorm;
    Real viol = contscale * continuous_contribution - downrhs;
    for (std::size_t j : integer_inds) {
        const Real scalaj = base.vals[j] * scale;
        const Real downaj = std::floor(scalaj + kHighsTiny);
        const Real fj = scalaj - downaj;
        const Real aj = downaj + std::max(0.0, (fj - f0) * oneoveroneminusf0);
        base.updateViolationAndNorm(j, aj, viol, sqrnorm);
    }
    efficacy = viol / std::sqrt(sqrnorm);
    return true;
}

/// HighsCutGeneration::cmirCutGenerationHeuristic, without its
/// onlyInitialCMIRScale mode. On success `base` holds the cut. The
/// complementation flips are quadratic in the row, so they stop, keeping the
/// flips made so far, once `past_deadline` says so (#336).
template <typename PastDeadline>
bool cmirHeuristic(BaseInequality& base, Real initial_scale, const PastDeadline& past_deadline) {
    Real continuous_contribution = 0.0;
    Real continuous_sqrnorm = 0.0;
    std::vector<Real> deltas;
    deltas.reserve(base.size() + 3);
    std::vector<std::size_t> integer_inds;
    integer_inds.reserve(base.size());
    Real maxabsdelta = 0.0;

    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.integral[i] != 0) {
            integer_inds.push_back(i);
            if (base.upper[i] < 2.0 * base.solval[i]) {
                base.flip(i);
            }
            if (base.solval[i] > kFeasTol) {
                const Real delta = std::abs(base.vals[i]);
                if (delta <= 1e-4 || delta == maxabsdelta) {
                    continue;
                }
                maxabsdelta = std::max(maxabsdelta, delta);
                deltas.push_back(delta);
            }
        } else {
            base.updateViolationAndNorm(i, base.vals[i], continuous_contribution,
                                        continuous_sqrnorm);
        }
    }

    if (continuous_sqrnorm == 0.0 && deltas.size() > 1) {
        const Real int_scale = integral_scale_detail::integralScale(deltas, kFeasTol, kHighsTiny);
        if (int_scale != 0.0 && int_scale <= 1e4) {
            const Real scalrhs = base.rhs * int_scale;
            const Real f0 = scalrhs - std::floor(scalrhs);
            if (f0 >= kF0Min && f0 <= kF0Max) {
                deltas.push_back(1.0 / int_scale);
            }
        }
    }

    deltas.push_back(std::min(1.0, initial_scale));
    deltas.push_back(maxabsdelta + std::min(1.0, initial_scale));

    std::sort(deltas.begin(), deltas.end());
    Real curdelta = deltas[0];
    for (std::size_t i = 1; i < deltas.size(); ++i) {
        if (deltas[i] - curdelta <= 10.0 * kFeasTol) {
            deltas[i] = 0.0;
        } else {
            curdelta = deltas[i];
        }
    }
    std::erase(deltas, 0.0);

    Real bestdelta = -1.0;
    Real bestefficacy = kMinEfficacy;
    for (Real delta : deltas) {
        Real efficacy = 0.0;
        if (cmirEfficacy(base, integer_inds, continuous_contribution, continuous_sqrnorm, delta,
                         efficacy) &&
            efficacy > bestefficacy) {
            bestdelta = delta;
            bestefficacy = efficacy;
        }
    }
    if (bestdelta == -1.0) {
        return false;
    }

    // Try whether multiplying the best delta by 2, 4 or 8 is better.
    const Real base_bestdelta = bestdelta;
    for (int k = 1; k <= 3; ++k) {
        const Real delta = base_bestdelta * static_cast<Real>(1 << k);
        Real efficacy = 0.0;
        if (cmirEfficacy(base, integer_inds, continuous_contribution, continuous_sqrnorm, delta,
                         efficacy) &&
            efficacy > bestefficacy) {
            bestdelta = delta;
            bestefficacy = efficacy;
        }
    }

    // Try flipping the complementation of the integers.
    for (std::size_t k : integer_inds) {
        if (past_deadline()) {
            break;
        }
        if (!std::isfinite(base.upper[k]) || base.solval[k] <= kFeasTol) {
            continue;
        }
        base.flip(k);
        Real efficacy = 0.0;
        if (cmirEfficacy(base, integer_inds, continuous_contribution, continuous_sqrnorm, bestdelta,
                         efficacy) &&
            efficacy > bestefficacy) {
            bestefficacy = efficacy;
        } else {
            base.flip(k);
        }
    }

    const Real scale = 1.0 / bestdelta;
    const Real scalrhs = base.rhs * scale;
    const Real downrhs = std::floor(scalrhs);
    const Real f0 = scalrhs - downrhs;
    const Real oneoveroneminusf0 = 1.0 / (1.0 - f0);

    base.rhs = downrhs * bestdelta;
    for (std::size_t j = 0; j < base.size(); ++j) {
        if (base.vals[j] == 0.0) {
            continue;
        }
        if (base.integral[j] == 0) {
            base.vals[j] = base.vals[j] > 0.0 ? 0.0 : base.vals[j] * oneoveroneminusf0;
        } else {
            const Real scalaj = scale * base.vals[j];
            const Real downaj = std::floor(scalaj + kHighsTiny);
            const Real fj = scalaj - downaj;
            Real aj = downaj;
            if (fj > f0) {
                aj += (fj - f0) * oneoveroneminusf0;
            }
            base.vals[j] = aj * bestdelta;
        }
    }
    return true;
}

/// Map the cut in `base`, sum vals[i] x'_i <= rhs in the scaled space, back
/// to the original columns. A tiny coefficient is relaxed against x'_i's
/// bounds first. False when the cut is empty or that relaxation needs an
/// infinite bound.
bool untransformCut(BaseInequality& base, Real initial_scale, Cut& cut) {
    Real rhs = base.rhs;
    std::vector<std::pair<Index, Real>> terms;
    terms.reserve(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
        const Real c = base.vals[i];
        if (c == 0.0) {
            continue;
        }
        if (std::abs(c) < kTinyCoef) {
            // 0 <= x'_i <= upper[i].
            if (c < 0.0) {
                if (!std::isfinite(base.upper[i])) {
                    return false;
                }
                rhs -= c * base.upper[i];
            }
            continue;
        }
        rhs -= c * base.offset[i];
        terms.emplace_back(base.cols[i], c * base.sign[i] / initial_scale);
    }
    if (terms.empty()) {
        return false;
    }
    std::sort(terms.begin(), terms.end());
    cut.lower = -kInf;
    cut.upper = rhs / initial_scale;
    cut.indices.clear();
    cut.values.clear();
    for (const auto& [col, val] : terms) {
        cut.indices.push_back(col);
        cut.values.push_back(val);
    }
    return true;
}

}  // namespace

Int SeparatorManager::separateCmir(DualSimplexSolver& lp, const LpProblem& problem,
                                   std::span<const Real> primals, CutPool& pool,
                                   CutFamilyStats& stats) {
    (void)lp;  // LP solver not needed for row-based CMIR.
    if (!config_.cmir_delta_search) {
        return separateCmirLegacy(problem, primals, pool, stats);
    }
    Int accepted = 0;
    // The longest integer row a row-based separator takes, as HiGHS's mod-k
    // separator bounds it (maxIntRowLen, HighsModkSeparator.cpp). The
    // complementation flips below re-derive the row per flip, so they are
    // quadratic in the row: an aggregated knapsack row of 190k binaries
    // (turia, #738) took the whole time limit.
    const Index max_int_row_len = 1000 + static_cast<Index>(0.1 * problem.num_cols);
    BaseInequality base;

    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        auto row = problem.matrix.row(i);
        if (row.size() < 2) {
            continue;
        }
        Index num_integer = 0;
        for (Index p = 0; p < row.size(); ++p) {
            if (std::abs(row.values[p]) >= kCoeffTol &&
                problem.col_type[row.indices[p]] != VarType::Continuous) {
                ++num_integer;
            }
        }
        if (num_integer == 0 || num_integer > max_int_row_len) {
            continue;
        }

        // Each finite side is a base inequality: row <= upper, -row <= -lower.
        for (const Real side : {1.0, -1.0}) {
            if (accepted >= max_cuts_per_family_ || pastDeadline()) {
                break;
            }
            const Real side_rhs = side > 0.0 ? problem.row_upper[i] : -problem.row_lower[i];
            if (!std::isfinite(side_rhs)) {
                continue;
            }
            ++stats.attempted;
            Real initial_scale = 1.0;
            if (!transformRow(problem, row.indices, row.values, side, side_rhs, primals, base) ||
                !preprocessBase(problem, base, initial_scale) ||
                !cmirHeuristic(base, initial_scale, [this] { return pastDeadline(); })) {
                continue;
            }
            Cut cut;
            cut.family = CutFamily::Cmir;
            if (!untransformCut(base, initial_scale, cut)) {
                continue;
            }
            if (addViolatedCut(std::move(cut), primals, pool, stats)) {
                ++accepted;
            }
        }
    }

    return accepted;
}

Int SeparatorManager::separateStrongCg(DualSimplexSolver& lp, const LpProblem& problem,
                                       std::span<const Real> primals, CutPool& pool,
                                       CutFamilyStats& stats) {
    (void)lp;  // LP solver not needed for row-based Strong CG.
    // Strong Chvatal-Gomory cuts.
    // For each row: sum a_j x_j <= b
    // CG cut: sum floor(a_j) x_j <= floor(b) for integer variables.
    // Strong CG: multiply row by a scalar t before rounding.
    // Continuous columns cannot be rounded, so they are relaxed away before the
    // right-hand side is floored (see the loop below).
    // We try several multipliers t to find the best violation.
    Int accepted = 0;

    const std::vector<Real> multipliers = {0.5, 1.0, 2.0, 3.0, 0.25, 0.75, 1.5};

    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf)
            continue;
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs))
            continue;

        auto row = problem.matrix.row(i);
        if (row.size() < 1)
            continue;

        bool has_integer = false;
        bool valid = true;
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            if (problem.col_type[j] != VarType::Continuous)
                has_integer = true;
            if (problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
        }
        if (!has_integer || !valid)
            continue;
        ++stats.attempted;

        Real best_violation = min_violation_;
        Cut best_cut;
        bool found = false;

        for (Real t : multipliers) {
            const Real scaled_rhs = t * rhs;
            // The snapping tolerance is kept here, unlike on the coefficient
            // floor below: rounding the right-hand side *up* only weakens the
            // cut, and the guard on the next line discards exactly those cases.
            const Real floored_rhs = std::floor(scaled_rhs + 1e-9);
            if (floored_rhs + 1e-9 >= scaled_rhs)
                continue;  // No rounding.

            Cut cut;
            cut.family = CutFamily::StrongCg;
            cut.lower = -kInf;
            cut.upper = floored_rhs;
            bool changed = (floored_rhs + 1e-9 < scaled_rhs);

            for (Index p = 0; p < row.size(); ++p) {
                const Index j = row.indices[p];
                const Real a = row.values[p];
                const Real scaled_a = t * a;
                if (scaled_a < 0.0) {
                    // Negative coefficient on a nonnegative variable: the term
                    // could only be dropped by *raising* the left-hand side, so
                    // no cut may be taken with this multiplier. The test is
                    // exact rather than tolerance-based because dropping even a
                    // tiny negative coefficient scales with the column's upper
                    // bound.
                    changed = false;
                    break;
                }
                if (problem.col_type[j] == VarType::Continuous) {
                    // Rounding the right-hand side down is only valid when the
                    // left-hand side is integral, and a continuous term never
                    // is. Keeping it while flooring the right-hand side makes
                    // the cut stronger than the row implies and removes
                    // integer-feasible points. Such a term can only be relaxed
                    // away: x_j >= 0 and t*a_j >= 0 here (a negative scaled
                    // coefficient rejected the multiplier above), so
                    // t*a_j*x_j >= 0 and dropping it weakens the scaled row.
                    continue;
                }

                // Plain floor, with no snapping tolerance. Chvatal-Gomory
                // rounding is a relaxation only while floor(t*a_j) <= t*a_j: the
                // rounded term must not exceed the original, or the left-hand
                // side is strengthened and flooring the right-hand side is no
                // longer justified. Adding a tolerance before the floor rounds a
                // coefficient just below an integer *up*, which strengthens that
                // term by up to the tolerance times the column's upper bound and
                // can cut off integer-feasible points.
                const Real rounded = std::floor(scaled_a);
                if (rounded <= 0.0)
                    continue;
                if (rounded + 1e-9 < scaled_a)
                    changed = true;
                cut.indices.push_back(j);
                cut.values.push_back(rounded);
            }

            if (!changed || cut.indices.empty())
                continue;

            // Compute violation.
            Real lhs = 0.0;
            for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                const Index j = cut.indices[k];
                if (j >= 0 && j < static_cast<Index>(primals.size())) {
                    lhs += cut.values[k] * primals[j];
                }
            }
            const Real violation = lhs - cut.upper;
            if (violation > best_violation) {
                Real norm_sq = 0.0;
                for (Real v : cut.values)
                    norm_sq += v * v;
                if (norm_sq < kCoeffTol)
                    continue;
                cut.efficacy = violation / std::sqrt(norm_sq);
                if (std::isfinite(cut.efficacy) && cut.efficacy > 0.0) {
                    best_violation = violation;
                    best_cut = std::move(cut);
                    found = true;
                }
            }
        }

        if (!found)
            continue;
        if (addViolatedCut(std::move(best_cut), primals, pool, stats)) {
            ++accepted;
        }
    }

    return accepted;
}

}  // namespace mipx
