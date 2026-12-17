#pragma once

#include "mipx/core.h"
#include "mipx/sparse_work_vector.h"

#include <span>

namespace mipx {

/// y.addScaled(scale, indices, values), four entries at a time where the
/// library is built with AVX2 and addScaled() itself where it is not (#857).
/// An index repeated in the list must sit next to its repeats, as in a matrix
/// row with sorted columns: with scaling off the simplex keeps the caller's
/// matrix, which may repeat a column within a row.
/// Values, touched list and its order are addScaled()'s, bit for bit.
///
/// Only the arithmetic is vectorized: the loads and stores stay scalar, which
/// beat AVX-512's gather and scatter on Zen 4. It is defined in its own source
/// file, not inline, as only the library is compiled with the SIMD flags.
void addScaledSimd(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                   std::span<const Real> values);

}  // namespace mipx
