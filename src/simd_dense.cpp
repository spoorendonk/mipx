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

void copyAt8Native(Real* to, const Real* base, const Index* i) {
    NativeReal4::copyAt8(to, base, i);
}

void copyAt16Native(Index* to, const Index* base, const Index* i) {
    NativeReal4::copyAt16(to, base, i);
}

}  // namespace mipx::simd
