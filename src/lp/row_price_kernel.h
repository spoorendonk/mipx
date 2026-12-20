#pragma once

#include "mipx/core.h"
#include "mipx/sparse_work_vector.h"

#include <span>

namespace mipx {

/// y.addScaled(scale, indices, values), four entries at a time where the
/// library has a vector type (simd.h: AVX2, NEON) and addScaled() itself where it
/// has none (#857).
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

/// y[indices[p]] += scale * values[p] for every p, in order, each product
/// rounded before its sum as in addScaled(), with no list of the entries
/// touched: for a row that will touch most of them (#894). Any index may
/// repeat.
void addScaledUntracked(Real* y, Real scale, std::span<const Index> indices,
                        std::span<const Real> values);

/// Writes the k < n with x[k] != 0 to out, ascending, and returns their
/// number. out has room for n + 8 entries: the ones past the count are
/// overwritten with anything.
Index nonzeroIndices(const Real* x, Index n, Index* out);

/// addScaledSimd()'s loop over the portable type in every build, for the tests.
void addScaledPortable(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                       std::span<const Real> values);

}  // namespace mipx
