// Translated from HiGHS 1.16.1, highs/mip/HighsCutGeneration.cpp; see
// cut_generation.h.

#include "cut_generation.h"

#include "../presolve/integral_scale.h"
#include "cover_lifting.h"
#include "transformed_lp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mipx::cut_generation {

namespace {

constexpr Real kHighsInvMacheps = 1.0 / std::numeric_limits<Real>::epsilon();
constexpr Real kMaxCmirScale = 1e6;
constexpr Real kF0Min = 0.005;
constexpr Real kF0Max = 0.995;
// kHighsIInf: HiGHS takes an integer column's upper bound from here on as none.
constexpr Real kMaxIntUpper = std::numeric_limits<std::int32_t>::max();

// Ticks per entry of a base inequality: for its transformation to a base and
// back, and for one look at a divisor's efficacy.
constexpr std::uint64_t kBaseTicks = 32;
constexpr std::uint64_t kEfficacyTicks = 4;

/// HighsCutGeneration::scale's factor: the power of two that brings `val` near
/// 1, at most 2^10, as its exponent.
int scaleExponent(Real val) {
    int expshift = 0;
    std::frexp(val, &expshift);
    return std::min(10, -expshift);
}

/// Multiply the inequality by the power of two that brings `max_abs_val` near
/// 1. Returns the factor.
Real scaleBase(BaseInequality& base, Real max_abs_val) {
    const int expshift = scaleExponent(max_abs_val);
    base.rhs = std::ldexp(base.rhs, expshift);
    for (Real& v : base.vals) {
        v = std::ldexp(v, expshift);
    }
    return std::ldexp(1.0, expshift);
}

/// Violation and squared norm of the CMIR inequality for divisor `delta`, in
/// HiGHS's efficacy measure. False when delta's rhs fraction is unusable.
bool cmirEfficacy(BaseInequality& base, const std::vector<std::size_t>& integer_inds,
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
    base.work += kEfficacyTicks * integer_inds.size();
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

}  // namespace

bool preprocessBase(BaseInequality& base, Index num_cols, Real& initial_scale) {
    Real maxact = -kFeasTol;
    Real max_abs_val = 0.0;
    base.work += kBaseTicks * base.size();
    for (Real v : base.vals) {
        max_abs_val = std::max(std::abs(v), max_abs_val);
    }
    initial_scale = scaleBase(base, max_abs_val);

    std::size_t num_zeros = 0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        // Integer columns with small coefficients are relaxed to continuous
        // ones, for numerical safety.
        base.integral[i] =
            base.integral[i] != 0 && std::abs(base.vals[i]) > 10.0 * kFeasTol ? 1 : 0;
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

    const auto max_len = static_cast<std::size_t>(100 + 0.15 * num_cols);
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

bool complementToPositive(BaseInequality& base) {
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.integral[i] != 0 && base.upper[i] >= kMaxIntUpper) {
            return false;
        }
    }
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.integral[i] != 0 && base.vals[i] <= 0.0) {
            base.flip(i);
        }
    }
    return true;
}

bool cmirHeuristic(BaseInequality& base, Real initial_scale, CmirScales scales, Real min_efficacy,
                   const std::function<bool()>& past_deadline) {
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
            if (scales == CmirScales::InitialOnly) {
                continue;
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
    if (scales == CmirScales::All) {
        deltas.push_back(maxabsdelta + std::min(1.0, initial_scale));
    }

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
    Real bestefficacy = min_efficacy;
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
    for (int k = 1; k <= 3 && scales == CmirScales::All; ++k) {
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

bool tryGenerateCut(BaseInequality& base, Real& scale, CmirScales scales, bool lifted_covers,
                    std::uint64_t tie_seed, const std::function<bool()>& past_deadline) {
    if (!lifted_covers || !complementToPositive(base)) {
        return cmirHeuristic(base, scale, scales, kMinEfficacy, past_deadline);
    }

    BaseInequality cover = base;
    base.work += kBaseTicks * base.size();
    const CoverResult result = liftedCover(cover, tie_seed, past_deadline);
    Real cover_efficacy = 0.0;
    if (result != CoverResult::None) {
        Real violation = -cover.rhs;
        Real sqrnorm = 0.0;
        for (std::size_t i = 0; i < cover.size(); ++i) {
            cover.updateViolationAndNorm(i, cover.vals[i], violation, sqrnorm);
        }
        cover_efficacy = violation / std::sqrt(sqrnorm);
    }
    // False for a NaN efficacy, of 0 <= 0, which HiGHS lets pass.
    const bool use_cover = cover_efficacy > kMinEfficacy;
    const Real min_efficacy = use_cover ? kMinEfficacy + cover_efficacy : kMinEfficacy;
    if (cmirHeuristic(base, scale, scales, min_efficacy, past_deadline)) {
        return true;
    }
    if (!use_cover) {
        return false;
    }
    cover.work = base.work;
    base = std::move(cover);
    if (result == CoverResult::IntegralCut) {
        scale = 1.0;
    }
    return true;
}

bool postprocessCut(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs,
                    std::span<const Real> lower, std::span<const Real> upper,
                    std::span<const char> integral) {
    // HiGHS keeps the right-hand side in double-double.
    long double exact_rhs = rhs < 0.0 && rhs > -kEpsilon ? 0.0 : rhs;

    Real max_abs = 0.0;
    for (Real v : vals) {
        max_abs = std::max(std::abs(v), max_abs);
    }
    const Real min_coef = 100.0 * kFeasTol * std::max(max_abs, 1e-3);

    bool integral_support = true;
    std::size_t out = 0;
    for (std::size_t i = 0; i < inds.size(); ++i) {
        const Index col = inds[i];
        const Real val = vals[i];
        if (val == 0.0) {
            continue;
        }
        if (std::abs(val) <= min_coef) {
            const Real bound = val < 0.0 ? upper[col] : lower[col];
            if (!std::isfinite(bound)) {
                return false;
            }
            exact_rhs -= static_cast<long double>(bound) * val;
            continue;
        }
        integral_support = integral_support && integral[col] != 0;
        inds[out] = col;
        vals[out] = val;
        ++out;
    }
    inds.resize(out);
    vals.resize(out);
    if (out == 0) {
        return false;
    }

    Real scale_to_one = max_abs;
    if (integral_support) {
        bool integral_coefs = false;
        const Real int_scale = integral_scale_detail::integralScale(vals, kFeasTol, kEpsilon);
        if (int_scale != 0.0 && int_scale * std::max(1.0, max_abs) <= 0x1p52) {
            exact_rhs *= int_scale;
            max_abs = std::floor(max_abs * int_scale + 0.5);
            for (std::size_t i = 0; i < out; ++i) {
                const long double scaled = static_cast<long double>(int_scale) * vals[i];
                const Real rounded = std::floor(static_cast<Real>(scaled) + 0.5);
                const long double delta = scaled - rounded;
                vals[i] = rounded;
                // Rounding the coefficient changes the term by -delta * x:
                // weaken the right-hand side by the most that can be.
                const Real bound = delta < 0.0 ? upper[inds[i]] : lower[inds[i]];
                if (!std::isfinite(bound)) {
                    return false;
                }
                exact_rhs -= delta * bound;
            }
            exact_rhs = std::floor(exact_rhs + kFeasTol);
            integral_coefs = int_scale * max_abs * kFeasTol < 0.5;
        }
        if (integral_coefs) {
            rhs = static_cast<Real>(exact_rhs);
            return true;
        }
        // No scale, or one with very large coefficients: bring the smallest
        // near 1 instead.
        scale_to_one = kInf;
        for (Real v : vals) {
            scale_to_one = std::min(std::abs(v), scale_to_one);
        }
    }

    const int expshift = scaleExponent(scale_to_one - kEpsilon);
    for (Real& v : vals) {
        v = std::ldexp(v, expshift);
    }
    rhs = std::ldexp(static_cast<Real>(exact_rhs), expshift);
    return true;
}

bool generateCut(TransformedLp& trans_lp, std::vector<Index>& inds, std::vector<Real>& vals,
                 Real& rhs, BaseInequality& base, CmirScales scales, bool lifted_covers,
                 std::uint64_t tie_seed, const std::function<bool()>& past_deadline) {
    base.clear();
    bool ints_positive = true;
    if (!trans_lp.transform(inds, vals, rhs, base.upper, base.solval, ints_positive, false)) {
        return false;
    }
    base.cols = inds;
    base.vals = vals;
    base.rhs = rhs;
    base.sign.assign(inds.size(), 1.0);
    base.offset.assign(inds.size(), 0.0);
    for (Index j : inds) {
        base.integral.push_back(trans_lp.isIntegral(j) ? 1 : 0);
    }

    Real initial_scale = 1.0;
    if (!preprocessBase(base, trans_lp.numCols(), initial_scale)) {
        return false;
    }
    if (!ints_positive) {
        complementToPositive(base);
    }
    if (!tryGenerateCut(base, initial_scale, scales, lifted_covers, tie_seed, past_deadline)) {
        return false;
    }

    // Undo the complementations: x'' = sign * x' + offset.
    inds.clear();
    vals.clear();
    rhs = base.rhs;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.vals[i] != 0.0) {
            rhs -= base.vals[i] * base.offset[i];
            inds.push_back(base.cols[i]);
            vals.push_back(base.vals[i] * base.sign[i]);
        }
    }
    return trans_lp.untransform(inds, vals, rhs) &&
           postprocessCut(inds, vals, rhs, trans_lp.lower(), trans_lp.upper(), trans_lp.integral());
}

}  // namespace mipx::cut_generation
