#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <cmath>

namespace mipx {

// MIR on a <= row with nonnegative variables. The continuous terms with
// negative coefficients form the slack on the right of the integer sum.
inline Real mirCoefficient(Real a, Real rhs_fraction, bool continuous) {
    if (continuous) {
        return std::min(a, 0.0) / (1.0 - rhs_fraction);
    }
    constexpr Real kTolerance = 1e-10;
    const Real floor = std::floor(a);
    Real fraction = a - floor;
    if (fraction > 1.0 - kTolerance) {
        fraction = 0.0;
    }
    return fraction <= rhs_fraction + kTolerance
               ? floor
               : floor + (fraction - rhs_fraction) / (1.0 - rhs_fraction);
}

}  // namespace mipx
