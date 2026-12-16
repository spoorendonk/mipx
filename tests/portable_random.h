#pragma once

// Draws that are the same under every standard library. The standard fixes
// std::mt19937's output but not the distributions', so a test that draws its
// models with std::uniform_int_distribution runs other models under libc++
// than under libstdc++ (#810). Nor may two draws be unsequenced, as in
// `draw() * draw()`: their order is the compiler's choice.

#include "mipx/core.h"

#include <cstdint>
#include <random>

namespace mipx::test {

/// An integer in [lo, hi]. The modulo's bias is nothing to a test.
inline int drawInt(std::mt19937& rng, int lo, int hi) {
    const auto span = static_cast<std::uint32_t>(hi - lo) + 1U;
    return lo + static_cast<int>(static_cast<std::uint32_t>(rng()) % span);
}

/// A multiple of 2^-32 in [0, 1).
inline Real drawUnit(std::mt19937& rng) {
    return static_cast<Real>(rng()) / 4294967296.0;
}

}  // namespace mipx::test
