#pragma once

#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>

namespace mipx::presolve_detail {

/// A nonempty outward enclosure of real values. Infinite endpoints denote a
/// missing bound. Loaded finite doubles are exact inputs to the proof.
struct ProofInterval {
    Real lower = -kInf;
    Real upper = kInf;

    [[nodiscard]] static ProofInterval point(Real value) {
        return std::isfinite(value) ? ProofInterval{value, value} : ProofInterval{};
    }
};

/// One step toward the outside encloses a rounded operation on doubles,
/// including rounding to zero or overflow. An indeterminate endpoint gives
/// no bound in that direction.
[[nodiscard]] inline Real proofOutward(Real rounded, Real direction) {
    return std::isnan(rounded) ? direction : std::nextafter(rounded, direction);
}

/// Enclose side - coefficient * bound. Used for a fixed-column fold and for
/// building the residual activity that implies a bound. Carry the entire
/// bound interval even if the working model snapped it to a point. Use a
/// fused operation so cancellation retains the product's low bits.
[[nodiscard]] inline ProofInterval subtractProduct(ProofInterval side, ProofInterval coefficient,
                                                   ProofInterval bound) {
    const auto at = [](Real endpoint, Real a, Real x, Real direction) {
        if (a == 0.0 || x == 0.0) {
            return endpoint;
        }
        return proofOutward(std::fma(-a, x, endpoint), direction);
    };

    ProofInterval result{kInf, -kInf};
    for (Real a : {coefficient.lower, coefficient.upper}) {
        for (Real x : {bound.lower, bound.upper}) {
            result.lower = std::min(result.lower, at(side.lower, a, x, -kInf));
            result.upper = std::max(result.upper, at(side.upper, a, x, kInf));
        }
    }
    return result;
}

/// Divide a residual by a coefficient of known sign. Both ends are needed
/// when the coefficient is negative or carries its own rounding. If its
/// enclosure reaches zero, the row implies no usable bound this way.
[[nodiscard]] inline ProofInterval boundFromResidual(ProofInterval residual,
                                                     ProofInterval coefficient) {
    if (coefficient.lower <= 0.0 && coefficient.upper >= 0.0) {
        return {};
    }

    const auto at = [](Real side, Real a, Real direction) {
        if (std::abs(a) == 1.0) {
            return side / a;
        }
        return proofOutward(side / a, direction);
    };
    ProofInterval result{kInf, -kInf};
    for (Real side : {residual.lower, residual.upper}) {
        for (Real a : {coefficient.lower, coefficient.upper}) {
            result.lower = std::min(result.lower, at(side, a, -kInf));
            result.upper = std::max(result.upper, at(side, a, kInf));
        }
    }
    return result;
}

}  // namespace mipx::presolve_detail
