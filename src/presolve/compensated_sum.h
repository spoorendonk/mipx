#pragma once

#include "mipx/lp_problem.h"

#include <cmath>
#include <limits>

namespace mipx {

/// A sum kept as hi + lo with the rounding error of every addition in lo
/// (Knuth's TwoSum), as HiGHS keeps activities (HighsCDouble). A term much
/// larger than the rest, e.g. 1e17 next to 0.5, can then be taken back out
/// and leave the rest, where a plain sum leaves 0 (#300).
struct CompensatedSum {
    Real hi = 0.0;
    Real lo = 0.0;

    void add(Real x) {
        const Real s = hi + x;
        const Real bb = s - hi;
        lo += (hi - (s - bb)) + (x - bb);
        hi = s;
    }
    /// The sum less x, rounded once.
    [[nodiscard]] Real without(Real x) const {
        const Real s = hi - x;
        const Real bb = s - hi;
        const Real err = (hi - (s - bb)) + (-x - bb);
        return s + (err + lo);
    }
    [[nodiscard]] Real value() const { return hi + lo; }
};

/// TwoSum: x + y as s + e exactly, s the rounded sum.
inline void twoSumExact(Real x, Real y, Real& s, Real& e) {
    s = x + y;
    const Real bb = s - x;
    e = (x - (s - bb)) + (y - bb);
}

/// A sum of products a b kept in double-double: each product split into its
/// rounded value and its error (fma), the rounded values summed by TwoSum
/// into hi, every error into lo by TwoSum as well, and what those additions
/// into lo drop summed in `dropped`. The exact sum is then within dropped()
/// of hi + lo, and exactly hi + lo when nothing was dropped (#669).
struct ProductSum {
    Real hi = 0.0;
    Real lo = 0.0;
    Real dropped_abs = 0.0;
    int count = 0;

    void addLow(Real x) {
        Real r = 0.0;
        twoSumExact(lo, x, lo, r);
        dropped_abs += std::abs(r);
        ++count;
    }
    void add(Real a, Real b) {
        const Real p = a * b;
        const Real pe = std::fma(a, b, -p);
        Real e = 0.0;
        twoSumExact(hi, p, hi, e);
        addLow(e);
        addLow(pe);
    }
    /// Bounds |hi + lo - exact sum|: what the additions into lo dropped,
    /// with the rounding of that sum of |dropped| (count additions, each
    /// within 2^-53 of its partial sum).
    [[nodiscard]] Real dropped() const {
        return dropped_abs * (1.0 + 0x1p-52 * static_cast<Real>(count + 1));
    }
};

/// The bound (side - (sum - a b)) / a, the sum's own term for x_j taken
/// back out exactly, rounded outward (`upper`: toward +inf) past every
/// rounding the sum and the quotient carry, and exact when they carry none:
/// what activity tightening writes for x_j from a row side through x_j's
/// coefficient a (b is the bound of x_j at which the sum took its term;
/// `in_sum` false when the sum left the term out as infinite). Taken in
/// plain doubles, the numerator's rounding came out times 1/|a|, a bound
/// that could cut off the optimum (#669, seed 28184).
inline Real outwardResidualQuotient(Real side, const ProductSum& sum, Real a, Real b, bool in_sum,
                                    bool upper) {
    Real p = 0.0;
    Real pe = 0.0;
    if (in_sum) {
        p = a * b;
        pe = std::fma(a, b, -p);
    }
    // side - hi + p by TwoSum; their errors, -lo and pe into a small sum,
    // whose own roundings go into `err` as in ProductSum.
    Real s = 0.0;
    Real e1 = 0.0;
    twoSumExact(side, -sum.hi, s, e1);
    Real s2 = 0.0;
    Real e2 = 0.0;
    twoSumExact(s, p, s2, e2);
    Real small = 0.0;
    Real err = 0.0;
    for (const Real x : {e1, -sum.lo, pe, e2}) {
        Real r = 0.0;
        twoSumExact(small, x, small, r);
        err += std::abs(r);
    }
    Real num = 0.0;
    Real r = 0.0;
    twoSumExact(s2, small, num, r);
    err = (err + std::abs(r) + sum.dropped()) * (1.0 + 0x1p-48);

    // The exact numerator is within err of num: take its end that puts the
    // quotient furthest out, rounded outward, then round the division the
    // same way, by the sign of its exact remainder.
    const Real inf = std::numeric_limits<Real>::infinity();
    const bool num_up = upper == (a > 0.0);
    if (err > 0.0) {
        num = num_up ? num + err : num - err;
        num = std::nextafter(num, num_up ? inf : -inf);
    }
    Real q = num / a;
    const Real rem = std::fma(q, a, -num);  // q a - num, exactly
    // q a < num with a > 0 means q < num / a; with a < 0, q > num / a.
    const bool q_below = a > 0.0 ? rem < 0.0 : rem > 0.0;
    const bool q_above = a > 0.0 ? rem > 0.0 : rem < 0.0;
    if (upper && q_below) {
        q = std::nextafter(q, inf);
    } else if (!upper && q_above) {
        q = std::nextafter(q, -inf);
    }
    return q;
}

}  // namespace mipx
