#include "simd_dense.h"

#include "simd.h"

namespace mipx::simd {

void axpyNative(Real* y, const Real* x, Real a, std::size_t n) {
    axpy<NativeReal4>(y, x, a, n);
}

Real dotNative(const Real* a, const Real* x, std::size_t n) {
    return dot<NativeReal4>(a, x, n);
}

void axpyPortable(Real* y, const Real* x, Real a, std::size_t n) {
    axpy<PortableReal4>(y, x, a, n);
}

Real dotPortable(const Real* a, const Real* x, std::size_t n) {
    return dot<PortableReal4>(a, x, n);
}

}  // namespace mipx::simd
