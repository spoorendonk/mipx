#include "row_price_kernel.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

// Also under MIPX_FP_CONTRACT_OFF: the products and sums are the scalar loop's.
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mipx {

void addScaledSimd(SparseWorkVector& y, Real scale, std::span<const Index> indices,
                   std::span<const Real> values) {
#if defined(__AVX2__)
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

    const __m256d scale4 = _mm256_set1_pd(scale);
    const __m256d cancelled = _mm256_set1_pd(SparseWorkVector::kCancelled);
    const __m256d zero = _mm256_setzero_pd();
    std::size_t p = 0;
    for (; p + 4 <= n; p += 4) {
        const __m256d delta = _mm256_mul_pd(scale4, _mm256_loadu_pd(val + p));
        const Index i0 = idx[p];
        const Index i1 = idx[p + 1];
        const Index i2 = idx[p + 2];
        const Index i3 = idx[p + 3];
        // A zero product, or a column repeated next to itself, as a caller's
        // CSR with sorted rows may hold, takes the scalar loop.
        if (_mm256_movemask_pd(_mm256_cmp_pd(delta, zero, _CMP_EQ_OQ)) != 0 || i0 == i1 ||
            i1 == i2 || i2 == i3) [[unlikely]] {
            for (std::size_t q = p; q < p + 4; ++q) {
                addOne(q);
            }
            continue;
        }
        assert(std::min({i0, i1, i2, i3}) >= 0 && std::max({i0, i1, i2, i3}) < y.size());
        assert(i0 != i2 && i0 != i3 && i1 != i3);
        const __m128d lo = _mm_loadh_pd(_mm_load_sd(dense + i0), dense + i1);
        const __m128d hi = _mm_loadh_pd(_mm_load_sd(dense + i2), dense + i3);
        const __m256d before = _mm256_set_m128d(hi, lo);
        __m256d sum = _mm256_add_pd(before, delta);
        sum = _mm256_blendv_pd(sum, cancelled, _mm256_cmp_pd(sum, zero, _CMP_EQ_OQ));
        const auto first =
            static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(before, zero, _CMP_EQ_OQ)));
        if (first != 0) {
            touched[count] = i0;
            count += first & 1U;
            touched[count] = i1;
            count += (first >> 1) & 1U;
            touched[count] = i2;
            count += (first >> 2) & 1U;
            touched[count] = i3;
            count += first >> 3;
        }
        const __m128d sum_lo = _mm256_castpd256_pd128(sum);
        const __m128d sum_hi = _mm256_extractf128_pd(sum, 1);
        _mm_store_sd(dense + i0, sum_lo);
        _mm_storeh_pd(dense + i1, sum_lo);
        _mm_store_sd(dense + i2, sum_hi);
        _mm_storeh_pd(dense + i3, sum_hi);
    }
    for (; p < n; ++p) {
        addOne(p);
    }
    list.resize(count);
#else
    y.addScaled(scale, indices, values);
#endif
}

}  // namespace mipx
