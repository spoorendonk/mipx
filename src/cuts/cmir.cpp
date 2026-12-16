// The CMIR separator's cut generation is HiGHS 1.16.1's (#739), translated in
// cut_generation.{h,cpp}.
//
// Deviations from HiGHS, none a correctness matter:
// - The base inequality is one row (either side), with each column shifted to
//   its finite lower bound or complemented to its finite upper bound; HiGHS's
//   HighsTransformedLp can also substitute variable bounds.
// - HiGHS computes the final cut in its double-double HighsCDouble; here in
//   double. The cut then passes addViolatedCut's numerical screen.
// - HiGHS's postprocessCut is not applied: a coefficient below kTinyCoef is
//   relaxed away against its bound in the transformed space instead.
// - The lifted cover HiGHS tries first is opt-in (#757).

#include "cut_generation.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mipx {

using cut_generation::BaseInequality;
using cut_generation::CmirScales;
using cut_generation::preprocessBase;
using cut_generation::tryGenerateCut;

namespace {

constexpr Real kCoeffTol = 1e-10;
// An integer column's bound within this of an integer is that integer.
constexpr Real kIntBoundTol = 1e-9;

// A transformed cut coefficient smaller than this is relaxed away.
constexpr Real kTinyCoef = 1e-12;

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
        base.integral.push_back(integer ? 1 : 0);
    }
    return base.size() > 0;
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
                !preprocessBase(base, problem.num_cols, initial_scale) ||
                !tryGenerateCut(base, initial_scale, CmirScales::All, config_.cut_generation_covers,
                                static_cast<std::uint64_t>(stats.attempted),
                                [this] { return pastDeadline(); })) {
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

    work_ += base.work;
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
