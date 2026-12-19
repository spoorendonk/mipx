#pragma once

#include "mipx/core.h"

#include <array>
#include <bit>
#include <cstddef>
#include <type_traits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// The vector types the hand-written kernels are written in (#894). A kernel is
// a template over the type, so one source serves every instruction set and the
// portable type, which is always compiled, is what the tests hold the others
// to. Include it from source files only: which types exist depends on the SIMD
// flags, which only the library is compiled with.
//
// Every Real4 has four lanes and the same operations, lane by lane in IEEE
// double, so a kernel gives the same bits with each, but for mulAdd(): it
// rounds once where the instruction set has a fused multiply-add and twice
// where it has none. PortableReal4's is left to the compiler's contraction.
// operator* keeps its product from being contracted into a following sum,
// which GCC does to the intrinsics' too.
// Another instruction set (NEON, as two float64x2_t) needs one more struct of
// this shape and a line at NativeReal4.
namespace mipx::simd {

// Returns x unchanged, but as a rounded value the compiler cannot contract
// into a following add/sub. Emits no instructions. Keeps the update's
// rounding as it was before #532 (GCC would otherwise fuse it into an FMA,
// and the changed rounding changes the pivots). Do not remove.
[[gnu::always_inline]] inline Real noContract(Real x) {
#if defined(__GNUC__) && defined(__x86_64__)
    asm("" : "+x"(x));
#elif defined(__GNUC__) && defined(__aarch64__)
    asm("" : "+w"(x));
#elif defined(__GNUC__)
    asm("" : "+m"(x));  // other targets: a store/reload, still exact
#endif
    return x;
}

struct PortableReal4 {
    std::array<Real, 4> v;

    static PortableReal4 load(const Real* p) { return {{p[0], p[1], p[2], p[3]}}; }
    static PortableReal4 broadcast(Real x) { return {{x, x, x, x}}; }
    /// base[i[0]], ..., base[i[3]].
    static PortableReal4 loadAt(const Real* base, const Index* i) {
        return {{base[i[0]], base[i[1]], base[i[2]], base[i[3]]}};
    }
    void store(Real* p) const {
        for (std::size_t l = 0; l < 4; ++l) {
            p[l] = v[l];
        }
    }
    /// The four indices must differ.
    void storeAt(Real* base, const Index* i) const {
        for (std::size_t l = 0; l < 4; ++l) {
            base[i[l]] = v[l];
        }
    }
    /// to[l] = base[i[l]] for l < 8.
    static void copyAt8(Real* to, const Real* base, const Index* i) {
        for (std::size_t l = 0; l < 8; ++l) {
            to[l] = base[i[l]];
        }
    }
    /// The same for l < 16 over a type of four bytes.
    template <class T>
        requires(sizeof(T) == 4)
    static void copyAt16(T* to, const T* base, const Index* i) {
        for (std::size_t l = 0; l < 16; ++l) {
            to[l] = base[i[l]];
        }
    }
    friend PortableReal4 operator+(PortableReal4 a, PortableReal4 b) {
        for (std::size_t l = 0; l < 4; ++l) {
            a.v[l] += b.v[l];
        }
        return a;
    }
    friend PortableReal4 operator*(PortableReal4 a, PortableReal4 b) {
        for (std::size_t l = 0; l < 4; ++l) {
            a.v[l] = noContract(a.v[l] * b.v[l]);
        }
        return a;
    }
    /// a * b + c.
    static PortableReal4 mulAdd(PortableReal4 a, PortableReal4 b, PortableReal4 c) {
        for (std::size_t l = 0; l < 4; ++l) {
            c.v[l] += a.v[l] * b.v[l];
        }
        return c;
    }
    /// Bit l is set where lane l is zero, of either sign.
    [[nodiscard]] unsigned zeroBits() const {
        unsigned bits = 0;
        for (std::size_t l = 0; l < 4; ++l) {
            bits |= static_cast<unsigned>(v[l] == 0.0) << l;
        }
        return bits;
    }
    /// The lanes, with `other`'s where this one is zero.
    [[nodiscard]] PortableReal4 orWhereZero(PortableReal4 other) const {
        for (std::size_t l = 0; l < 4; ++l) {
            other.v[l] = v[l] == 0.0 ? other.v[l] : v[l];
        }
        return other;
    }
};

#if defined(__AVX2__)
struct Avx2Real4 {
    __m256d v;

    static Avx2Real4 load(const Real* p) { return {_mm256_loadu_pd(p)}; }
    static Avx2Real4 broadcast(Real x) { return {_mm256_set1_pd(x)}; }
    // Scalar loads and stores: they beat AVX2's and AVX-512's gather and
    // scatter on Zen 4 (#857).
    static Avx2Real4 loadAt(const Real* base, const Index* i) {
        const __m128d lo = _mm_loadh_pd(_mm_load_sd(base + i[0]), base + i[1]);
        const __m128d hi = _mm_loadh_pd(_mm_load_sd(base + i[2]), base + i[3]);
        return {_mm256_set_m128d(hi, lo)};
    }
    void store(Real* p) const { _mm256_storeu_pd(p, v); }
    void storeAt(Real* base, const Index* i) const {
        const __m128d lo = _mm256_castpd256_pd128(v);
        const __m128d hi = _mm256_extractf128_pd(v, 1);
        _mm_store_sd(base + i[0], lo);
        _mm_storeh_pd(base + i[1], lo);
        _mm_store_sd(base + i[2], hi);
        _mm_storeh_pd(base + i[3], hi);
    }
    // Both copies store the widest vectors there are: a reader as wide would
    // stall on narrower stores that have not left the store queue, which cost
    // the ratio test's gather and scan 16 to 24 % of their time (#932).
    static void copyAt8(Real* to, const Real* base, const Index* i) {
        const __m256d lo = loadAt(base, i).v;
        const __m256d hi = loadAt(base, i + 4).v;
#if defined(__AVX512F__)
        _mm512_storeu_pd(to, _mm512_insertf64x4(_mm512_castpd256_pd512(lo), hi, 1));
#else
        _mm256_storeu_pd(to, lo);
        _mm256_storeu_pd(to + 4, hi);
#endif
    }
    template <class T>
        requires(sizeof(T) == 4)
    static void copyAt16(T* to, const T* base, const Index* i) {
        const auto four = [base](const Index* at) {
            const auto bits = [base, at](int l) { return std::bit_cast<int>(base[at[l]]); };
            return _mm_insert_epi32(
                _mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(bits(0)), bits(1), 1), bits(2),
                                 2),
                bits(3), 3);
        };
        const __m256i lo = _mm256_set_m128i(four(i + 4), four(i));
        const __m256i hi = _mm256_set_m128i(four(i + 12), four(i + 8));
#if defined(__AVX512F__)
        _mm512_storeu_si512(to, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
#else
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to + 8), hi);
#endif
    }
    friend Avx2Real4 operator+(Avx2Real4 a, Avx2Real4 b) { return {_mm256_add_pd(a.v, b.v)}; }
    friend Avx2Real4 operator*(Avx2Real4 a, Avx2Real4 b) {
        __m256d product = _mm256_mul_pd(a.v, b.v);
#if defined(__GNUC__)
        asm("" : "+x"(product));  // noContract(), for four lanes
#endif
        return {product};
    }
    static Avx2Real4 mulAdd(Avx2Real4 a, Avx2Real4 b, Avx2Real4 c) {
#if defined(__FMA__)
        return {_mm256_fmadd_pd(a.v, b.v, c.v)};
#else
        return {_mm256_add_pd(c.v, _mm256_mul_pd(a.v, b.v))};
#endif
    }
    [[nodiscard]] unsigned zeroBits() const {
        return static_cast<unsigned>(
            _mm256_movemask_pd(_mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_EQ_OQ)));
    }
    [[nodiscard]] Avx2Real4 orWhereZero(Avx2Real4 other) const {
        return {_mm256_blendv_pd(v, other.v, _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_EQ_OQ))};
    }
};
using NativeReal4 = Avx2Real4;
#else
using NativeReal4 = PortableReal4;
#endif

/// Whether NativeReal4 is an instruction set's own type.
inline constexpr bool kHasNativeReal4 = !std::is_same_v<NativeReal4, PortableReal4>;

/// Whether the dense kernels use it: not under MIPX_FP_CONTRACT_OFF, which
/// wants the scalar loops' rounding and summation order (#524).
#if defined(MIPX_FP_CONTRACT_OFF)
inline constexpr bool kDenseReal4 = false;
#else
inline constexpr bool kDenseReal4 = kHasNativeReal4;
#endif

/// y[k] += a * x[k] for k < n.
template <class Real4>
inline void axpy(Real* y, const Real* x, Real a, std::size_t n) {
    const Real4 a4 = Real4::broadcast(a);
    std::size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        Real4::mulAdd(a4, Real4::load(x + k), Real4::load(y + k)).store(y + k);
    }
    for (; k < n; ++k) {
        y[k] += a * x[k];
    }
}

/// The sum of a[k] * x[k] for k < n: four partial sums, so in another order
/// than the plain loop's.
template <class Real4>
[[nodiscard]] inline Real dot(const Real* a, const Real* x, std::size_t n) {
    Real4 acc = Real4::broadcast(0.0);
    std::size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        acc = Real4::mulAdd(Real4::load(a + k), Real4::load(x + k), acc);
    }
    std::array<Real, 4> lanes;
    acc.store(lanes.data());
    Real sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; k < n; ++k) {
        sum += a[k] * x[k];
    }
    return sum;
}

}  // namespace mipx::simd
