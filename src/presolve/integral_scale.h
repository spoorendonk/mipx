// Translated from HiGHS 1.16.1: highs/util/HighsIntegers.h (denominator and
// integralScale), for the clique row normalisation (#734). HiGHS's licence
// is in presolve_clique_table.h.
//
// Deviation from HiGHS, not a correctness matter: HiGHS computes in its
// double-double HighsCDouble; here the products are exact through an FMA
// (a double-double of their own) and the continued fraction runs in double,
// so a value within an ulp of a fraction's limit can come out the other way.
// A scale is only ever a candidate: the caller rounds the scaled row itself.

#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <span>

namespace mipx::integral_scale_detail {

/// HighsIntegers::denominator: a small denominator of a rational
/// approximation of x, by continued fractions, at most `maxdenom`.
inline std::int64_t denominator(Real x, Real eps, std::int64_t maxdenom) {
    auto ai = static_cast<std::int64_t>(x);
    std::int64_t m[] = {ai, 1, 1, 0};

    Real xi = x;
    Real fraction = xi - static_cast<Real>(ai);

    while (fraction > eps) {
        xi = 1.0 / fraction;
        if (xi > static_cast<Real>(std::int64_t{1} << 53)) {
            break;
        }

        ai = static_cast<std::int64_t>(xi);
        std::int64_t t = m[2] * ai + m[3];
        if (t > maxdenom) {
            break;
        }

        m[3] = m[2];
        m[2] = t;

        t = m[0] * ai + m[1];
        m[1] = m[0];
        m[0] = t;

        fraction = xi - static_cast<Real>(ai);
    }

    ai = (maxdenom - m[3]) / m[2];
    m[1] += m[0] * ai;
    m[3] += m[2] * ai;

    const Real x0 = static_cast<Real>(m[0]) / static_cast<Real>(m[2]);
    const Real x1 = static_cast<Real>(m[1]) / static_cast<Real>(m[3]);
    x = std::abs(x);
    const Real err0 = std::abs(x - x0);
    const Real err1 = std::abs(x - x1);

    if (err0 < err1) {
        return m[2];
    }
    return m[3];
}

/// floor(d * v + delta) and d * v less it, with d * v exact (FMA).
inline void scaledFloor(Real d, Real v, Real delta, Real& down, Real& fraction) {
    const Real hi = d * v;
    const Real lo = std::fma(d, v, -hi);
    const Real base = std::floor(hi);
    // hi - base is exact, and the fraction of hi + lo is within an ulp of
    // [0, 1), so the floor moves by at most one.
    const Real f = (hi - base) + lo;
    const Real k = std::floor(f + delta);
    down = base + k;
    fraction = f - k;
}

/// HighsIntegers::integralScale: a positive scale that makes every value
/// integral to within deltadown below and deltaup above, or 0 when none
/// with small denominators does.
inline Real integralScale(std::span<const Real> vals, Real deltadown, Real deltaup) {
    if (vals.empty()) {
        return 0.0;
    }

    const auto [minit, maxit] = std::minmax_element(
        vals.begin(), vals.end(), [](Real a, Real b) { return std::abs(a) < std::abs(b); });
    const Real minval = *minit;
    const Real maxval = *maxit;

    int expshift = 0;

    // to cover many small denominators at once use a denominator of 75 * 2^n
    // with n-3 being large enough so that the smallest value is not below 0.5
    // but ignore tiny values below deltadown/deltaup.
    if (minval < -deltadown || minval > deltaup) {
        std::frexp(minval, &expshift);
    }
    expshift = std::max(-expshift, 0) + 3;

    // guard against making the largest value too big which may cause
    // overflows with intermediate gcd values
    int exp_max_val = 0;
    std::frexp(maxval, &exp_max_val);
    exp_max_val = std::min(exp_max_val, 32);
    if (exp_max_val + expshift > 32) {
        expshift = 32 - exp_max_val;
    }

    std::uint64_t denom = std::uint64_t{75} << expshift;
    auto startdenom = static_cast<std::int64_t>(denom);
    // now check if the values are integral and if not compute a common
    // denominator for their remaining fraction
    Real downval = 0.0;
    Real fraction = 0.0;
    scaledFloor(static_cast<Real>(startdenom), vals[0], deltaup, downval, fraction);

    if (fraction > deltadown) {
        // use a continued fraction algorithm to compute small missing
        // denominators for the remaining fraction
        denom *= static_cast<std::uint64_t>(denominator(fraction, deltaup, 1000));
        scaledFloor(static_cast<Real>(denom), vals[0], deltaup, downval, fraction);

        // if this is not sufficient for reaching integrality, we stop here
        if (fraction > deltadown) {
            return 0.0;
        }
    }

    auto currgcd = static_cast<std::uint64_t>(std::abs(downval));

    for (std::size_t i = 1; i != vals.size(); ++i) {
        scaledFloor(static_cast<Real>(denom), vals[i], deltaup, downval, fraction);

        if (fraction > deltadown) {
            Real unused = 0.0;
            scaledFloor(static_cast<Real>(startdenom), vals[i], 0.0, unused, fraction);
            denom *= static_cast<std::uint64_t>(denominator(fraction, deltaup, 1000));
            scaledFloor(static_cast<Real>(denom), vals[i], deltaup, downval, fraction);

            if (fraction > deltadown) {
                return 0.0;
            }
        }

        if (currgcd != 1) {
            currgcd = static_cast<std::uint64_t>(
                std::gcd(static_cast<std::int64_t>(currgcd), static_cast<std::int64_t>(downval)));

            // if the denominator is large, divide by the current gcd to
            // prevent unnecessary overflows
            if (denom > std::numeric_limits<unsigned int>::max()) {
                denom /= currgcd;
                if (startdenom != 1) {
                    startdenom /= std::gcd(static_cast<std::int64_t>(currgcd), startdenom);
                }
                currgcd = 1;
            }
        }
    }

    return static_cast<Real>(denom) / static_cast<Real>(currgcd);
}

}  // namespace mipx::integral_scale_detail
