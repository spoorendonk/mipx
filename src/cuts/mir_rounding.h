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
    // A fraction just below 1 (a = 3 - 1e-11, or a column's weight times its
    // reciprocal) takes the formula, which gives about floor + 1. Snapping it
    // to 0 dropped a unit from the cut, and snapping a to floor + 1 would
    // overstate the MIR value by up to kTolerance / (1 - f0) per unit (#743).
    const Real fraction = a - floor;
    return fraction <= rhs_fraction + kTolerance
               ? floor
               : floor + (fraction - rhs_fraction) / (1.0 - rhs_fraction);
}

}  // namespace mipx
