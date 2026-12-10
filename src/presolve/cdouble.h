// Translated from HiGHS 1.16.1: highs/util/HighsCDouble.h, the compensated
// double that HiGHS's integer-row strengthening computes in (#748). HiGHS's
// licence is in presolve_clique_table.h.
//
// Deviation from HiGHS, not a correctness matter: two_product takes the
// product's error from an FMA instead of Dekker's split. Both are exact, so
// the results agree; the split is not exact under FP contraction, which
// GCC's default -ffp-contract=fast may apply to it. Only the operations the
// strengthening uses are carried over.

#pragma once

#include "mipx/core.h"

#include <cmath>

namespace mipx::cdouble_detail {

/// A value kept as hi + lo, with roughly quad precision on these operations.
class CDouble {
    Real hi_ = 0.0;
    Real lo_ = 0.0;

    // Rump, "High precision evaluation of nonlinear functions", 2005.
    /// x + y = a + b exactly, x = fl(a + b).
    static void twoSum(Real& x, Real& y, Real a, Real b) {
        x = a + b;
        const Real z = x - a;
        y = (a - (x - z)) + (b - z);
    }
    /// x + y = a * b exactly, x = fl(a * b).
    static void twoProduct(Real& x, Real& y, Real a, Real b) {
        x = a * b;
        y = std::fma(a, b, -x);
    }

    CDouble(Real hi, Real lo) : hi_(hi), lo_(lo) {}

    void renormalize() { twoSum(hi_, lo_, hi_, lo_); }

public:
    CDouble() = default;
    // Implicit, as HighsCDouble's: the strengthening mixes the two freely.
    CDouble(Real val) : hi_(val) {}  // NOLINT(google-explicit-constructor)

    explicit operator Real() const { return hi_ + lo_; }

    CDouble& operator+=(Real v) {
        Real c = 0.0;
        twoSum(hi_, c, v, hi_);
        lo_ += c;
        return *this;
    }
    CDouble& operator+=(const CDouble& v) {
        *this += v.hi_;
        lo_ += v.lo_;
        return *this;
    }
    CDouble& operator-=(Real v) { return *this += -v; }
    CDouble& operator-=(const CDouble& v) {
        *this -= v.hi_;
        lo_ -= v.lo_;
        return *this;
    }
    CDouble& operator*=(Real v) {
        const Real c = lo_ * v;
        twoProduct(hi_, lo_, hi_, v);
        *this += c;
        return *this;
    }
    CDouble& operator*=(const CDouble& v) {
        const Real c1 = hi_ * v.lo_;
        const Real c2 = lo_ * v.hi_;
        twoProduct(hi_, lo_, hi_, v.hi_);
        *this += c1;
        *this += c2;
        return *this;
    }
    // Accurate for normalized operands only, hence the renormalizing (HiGHS
    // issue #3604); it does not change the value.
    CDouble& operator/=(const CDouble& v) {
        CDouble vn = v;
        vn.renormalize();
        renormalize();
        const CDouble d(hi_ / vn.hi_, lo_ / vn.hi_);
        CDouble c = d * vn - *this;
        c.hi_ /= vn.hi_;
        c.lo_ /= vn.hi_;
        *this = d - c;
        return *this;
    }

    CDouble operator-() const { return {-hi_, -lo_}; }

    CDouble operator+(Real v) const {
        CDouble res;
        twoSum(res.hi_, res.lo_, hi_, v);
        res.lo_ += lo_;
        return res;
    }
    CDouble operator+(const CDouble& v) const {
        CDouble res = *this + v.hi_;
        res.lo_ += v.lo_;
        return res;
    }
    friend CDouble operator+(Real a, const CDouble& b) { return b + a; }

    CDouble operator-(Real v) const {
        CDouble res;
        twoSum(res.hi_, res.lo_, hi_, -v);
        res.lo_ += lo_;
        return res;
    }
    CDouble operator-(const CDouble& v) const {
        CDouble res = *this - v.hi_;
        res.lo_ -= v.lo_;
        return res;
    }
    friend CDouble operator-(Real a, const CDouble& b) { return -b + a; }

    CDouble operator*(Real v) const {
        CDouble res;
        twoProduct(res.hi_, res.lo_, hi_, v);
        res += lo_ * v;
        return res;
    }
    CDouble operator*(const CDouble& v) const {
        CDouble res = *this * v.hi_;
        res += hi_ * v.lo_;
        return res;
    }
    friend CDouble operator*(Real a, const CDouble& b) { return b * a; }

    CDouble operator/(const CDouble& v) const {
        CDouble res = *this;
        res /= v;
        return res;
    }

    // Comparisons are of the rounded values, as HighsCDouble's.
    friend bool operator<(const CDouble& a, const CDouble& b) { return Real(a) < Real(b); }
    friend bool operator>(const CDouble& a, const CDouble& b) { return Real(a) > Real(b); }
    friend bool operator<=(const CDouble& a, const CDouble& b) { return Real(a) <= Real(b); }
    friend bool operator>=(const CDouble& a, const CDouble& b) { return Real(a) >= Real(b); }
    friend bool operator==(const CDouble& a, const CDouble& b) { return Real(a) == Real(b); }

    friend CDouble abs(const CDouble& v) { return v < 0.0 ? -v : v; }

    friend CDouble floor(const CDouble& x) {
        // |x| < 1 is a special case (HiGHS #2041).
        if (abs(x) < 1.0) {
            return (x == 0.0 || x > 0.0) ? CDouble(0.0) : CDouble(-1.0);
        }
        const Real floor_x = std::floor(Real(x));
        CDouble res;
        twoSum(res.hi_, res.lo_, floor_x, std::floor(Real(x - floor_x)));
        return res;
    }

    friend CDouble ceil(const CDouble& x) {
        if (abs(x) < 1.0) {
            return (x == 0.0 || x < 0.0) ? CDouble(0.0) : CDouble(1.0);
        }
        const Real ceil_x = std::ceil(Real(x));
        CDouble res;
        twoSum(res.hi_, res.lo_, ceil_x, std::ceil(Real(x - ceil_x)));
        return res;
    }
};

}  // namespace mipx::cdouble_detail
