#include "row_price_kernel.h"

#include "../simd.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#endif

namespace mipx {

namespace {

// Under MIPX_FP_CONTRACT_OFF too: the products and sums are addScaled()'s.
template <class Real4>
void addScaledBlocks(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                     std::span<const Real> values) {
    assert(indices.size() == values.size());
    const std::size_t n = indices.size();
    if (n < 4) {
        y.addScaled(scale, indices, values);
        return;
    }
    // As in addScaled(): the slot after the list takes the writes not kept.
    std::vector<Index>& list = y.touchedMut();
    std::size_t count = list.size();
    list.resize(std::min(count + n, static_cast<std::size_t>(y.size())) + 1);
    Index* const touched = list.data();
    Real* const dense = y.data();
    const Index* const idx = indices.data();
    const Real* const val = values.data();

    const auto addOne = [&](std::size_t p) {
        const Index i = idx[p];
        assert(i >= 0 && i < y.size());
        const Real delta = scale * val[p];
        if (delta == 0.0) [[unlikely]] {
            return;
        }
        const Real before = dense[i];
        const Real sum = before + delta;
        touched[count] = i;
        count += static_cast<std::size_t>(before == 0.0);
        dense[i] = sum == 0.0 ? SparseWorkVector::kCancelled : sum;
    };

    const Real4 scale4 = Real4::broadcast(scale);
    const Real4 cancelled = Real4::broadcast(SparseWorkVector::kCancelled);
    std::size_t p = 0;
    for (; p + 4 <= n; p += 4) {
        const Real4 delta = scale4 * Real4::load(val + p);
        const Index* const i = idx + p;
        // A zero product, or a column repeated next to itself, as a caller's
        // CSR with sorted rows may hold, takes the scalar loop.
        if (delta.zeroBits() != 0 || i[0] == i[1] || i[1] == i[2] || i[2] == i[3]) [[unlikely]] {
            for (std::size_t q = p; q < p + 4; ++q) {
                addOne(q);
            }
            continue;
        }
        assert(std::min({i[0], i[1], i[2], i[3]}) >= 0 &&
               std::max({i[0], i[1], i[2], i[3]}) < y.size());
        assert(i[0] != i[2] && i[0] != i[3] && i[1] != i[3]);
        const Real4 before = Real4::loadAt(dense, i);
        const unsigned first = before.zeroBits();
        if (first != 0) {
            for (unsigned l = 0; l < 4; ++l) {
                touched[count] = i[l];
                count += (first >> l) & 1U;
            }
        }
        (before + delta).orWhereZero(cancelled).storeAt(dense, i);
    }
    for (; p < n; ++p) {
        addOne(p);
    }
    list.resize(count);
}

}  // namespace

void addScaledSimd(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                   std::span<const Real> values) {
    if constexpr (simd::kHasNativeReal4) {
        addScaledBlocks<simd::NativeReal4>(y, scale, indices, values);
    } else {
        y.addScaled(scale, indices, values);
    }
}

void addScaledUntracked(Real* y, Real scale, std::span<const Index> indices,
                        std::span<const Real> values) {
    assert(indices.size() == values.size());
    const Index* const idx = indices.data();
    const Real* const val = values.data();
    const std::size_t n = indices.size();
    for (std::size_t p = 0; p < n; ++p) {
        y[idx[p]] += simd::noContract(scale * val[p]);
    }
}

Index nonzeroIndices(const Real* x, Index n, Index* out) {
    Index count = 0;
    Index k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
    __m256i index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i step = _mm256_set1_epi32(8);
    for (; k + 8 <= n; k += 8) {
        const __mmask8 nonzero =
            _mm512_cmp_pd_mask(_mm512_loadu_pd(x + k), _mm512_setzero_pd(), _CMP_NEQ_UQ);
        // Compressed in a register: the store form is microcoded on Zen 4.
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + count),
                            _mm256_maskz_compress_epi32(nonzero, index));
        count += std::popcount(static_cast<unsigned>(nonzero));
        index = _mm256_add_epi32(index, step);
    }
#endif
    for (; k < n; ++k) {
        out[count] = k;
        count += static_cast<Index>(x[k] != 0.0);
    }
    return count;
}

void addScaledPortable(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                       std::span<const Real> values) {
    addScaledBlocks<simd::PortableReal4>(y, scale, indices, values);
}

}  // namespace mipx
