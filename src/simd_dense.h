#pragma once

#include "mipx/core.h"

#include <cstddef>

// simd.h's dense kernels and indexed copies out of line, for the tests: they are compiled without
// the library's SIMD flags, so they cannot include simd.h. The solver calls
// the inline ones.
namespace mipx::simd {

/// axpy() and dot() over NativeReal4.
void axpyNative(Real* y, const Real* x, Real a, std::size_t n);
[[nodiscard]] Real dotNative(const Real* a, const Real* x, std::size_t n);

/// The same over PortableReal4.
void axpyPortable(Real* y, const Real* x, Real a, std::size_t n);
[[nodiscard]] Real dotPortable(const Real* a, const Real* x, std::size_t n);

/// NativeReal4's copyAt8() and copyAt16(), here over Index.
void copyAt8Native(Real* to, const Real* base, const Index* i);
void copyAt16Native(Index* to, const Index* base, const Index* i);

}  // namespace mipx::simd
