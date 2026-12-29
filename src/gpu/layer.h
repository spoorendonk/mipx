#pragma once

// One kernel source for Metal, CUDA and the CPU (#1104).
//
// A kernel is a header that includes only this one. Metal compiles it at run time
// from the text CMake embeds, so a build needs no Metal compiler; a .cu file or a
// .cpp file includes it as any other header.
//
// A kernel runs in groups of kLanes lanes: a threadgroup on Metal, a block on CUDA,
// and on the CPU a loop, which is how the gate tests a kernel without a GPU and
// how a debugger or a sanitizer gets at one. For the loop to be possible, a kernel
// keeps to these rules:
//
//   GPU_LANES(self, lane) { ... }   runs once per lane. No `return` or `break` out
//                                   of it; `continue` ends the lane's part.
//   GPU_SINGLE(self) { ... }        runs on one lane.
//   GPU_SYNC();                     follows each of the two before another part
//                                   reads what it wrote.
//
// Code outside both runs on every lane, so it reads group memory and its own
// locals only, and writes nothing but those locals: what a lane keeps for a later
// part goes to group memory. No part writes what another lane of the same part
// reads or writes, so a kernel's result does not depend on how lanes are timed.
//
// Metal has no 64-bit floating point. FloatPair holds about 48 bits in two floats.
// It needs each float operation rounded as written: the CPU file is compiled with
// -ffp-contract=off, Metal with math mode "safe" and the pragma below. Then all
// give the same bits, as Metal rounds +, -, *, / and fma correctly.

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define GPU_DEVICE device
#define GPU_GROUP threadgroup
#define GPU_FN inline
#define GPU_LANES(self, lane) \
    for (uint lane = (self).lane, lane##_once = 0; lane##_once == 0; ++lane##_once)
#define GPU_SINGLE(self) if ((self).lane == 0)
#define GPU_SYNC() \
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)

namespace mipx::gpu {
inline float fusedMultiplyAdd(float a, float b, float c) {
    return metal::fma(a, b, c);
}
inline float roundDown(float a) {
    return metal::floor(a);
}

#elif defined(__CUDACC__)

#include <cmath>
#include <cstdint>

#define GPU_DEVICE
#define GPU_GROUP
#define GPU_FN __device__ inline
#define GPU_LANES(self, lane) \
    for (uint lane = (self).lane, lane##_once = 0; lane##_once == 0; ++lane##_once)
#define GPU_SINGLE(self) if ((self).lane == 0)
#define GPU_SYNC() __syncthreads()

namespace mipx::gpu {
using uint = std::uint32_t;
using ulong = std::uint64_t;
__device__ inline float fusedMultiplyAdd(float a, float b, float c) {
    return fmaf(a, b, c);
}
__device__ inline float roundDown(float a) {
    return floorf(a);
}

#else

#include <cmath>
#include <cstdint>

#define GPU_DEVICE
#define GPU_GROUP
#define GPU_FN inline
#define GPU_LANES(self, lane) \
    for (uint lane = (static_cast<void>(self), 0U); lane < ::mipx::gpu::kLanes; ++lane)
#define GPU_SINGLE(self) if (static_cast<void>(self), true)
#define GPU_SYNC() static_cast<void>(0)

namespace mipx::gpu {
using uint = std::uint32_t;
using ulong = std::uint64_t;
inline float fusedMultiplyAdd(float a, float b, float c) {
    return std::fma(a, b, c);
}
inline float roundDown(float a) {
    return std::floor(a);
}

#endif

// Lanes in a group: the SIMD width of an Apple GPU, and CUDA's warp.
#define GPU_LANE_COUNT 32
enum : uint { kLanes = GPU_LANE_COUNT };

/// Which lane of which group runs. On the CPU, `lane` is not used.
struct Self {
    uint group;
    uint lane;
};

/// hi + lo, with |lo| at most half a unit in the last place of hi. An infinite value
/// has lo = 0 and takes no part in arithmetic.
struct FloatPair {
    float hi;
    float lo;
};

GPU_FN FloatPair makePair(float hi, float lo) {
    FloatPair p;
    p.hi = hi;
    p.lo = lo;
    return p;
}

/// The exact sum of two floats (Knuth's two-sum).
GPU_FN FloatPair twoSum(float a, float b) {
    const float s = a + b;
    const float t = s - a;
    return makePair(s, (a - (s - t)) + (b - t));
}

/// The same for |a| >= |b| (Dekker's fast two-sum).
GPU_FN FloatPair quickTwoSum(float a, float b) {
    const float s = a + b;
    return makePair(s, b - (s - a));
}

GPU_FN FloatPair add(FloatPair a, FloatPair b) {
    const FloatPair high = twoSum(a.hi, b.hi);
    const FloatPair low = twoSum(a.lo, b.lo);
    const FloatPair part = quickTwoSum(high.hi, high.lo + low.hi);
    return quickTwoSum(part.hi, part.lo + low.lo);
}

GPU_FN FloatPair negate(FloatPair a) {
    return makePair(-a.hi, -a.lo);
}

GPU_FN FloatPair subtract(FloatPair a, FloatPair b) {
    return add(a, negate(b));
}

GPU_FN FloatPair multiply(FloatPair a, FloatPair b) {
    const float high = a.hi * b.hi;
    const float error = fusedMultiplyAdd(a.hi, b.hi, -high);
    return quickTwoSum(high, error + (a.hi * b.lo + a.lo * b.hi));
}

GPU_FN FloatPair divide(FloatPair a, FloatPair b) {
    const float first = a.hi / b.hi;
    const FloatPair rest = subtract(a, multiply(b, makePair(first, 0.0f)));
    const float second = rest.hi / b.hi;
    const FloatPair last = subtract(rest, multiply(b, makePair(second, 0.0f)));
    const FloatPair sum = quickTwoSum(first, second);
    return add(sum, makePair(last.hi / b.hi, 0.0f));
}

GPU_FN FloatPair floorPair(FloatPair a) {
    const float high = roundDown(a.hi);
    return high == a.hi ? quickTwoSum(high, roundDown(a.lo)) : makePair(high, 0.0f);
}

GPU_FN bool less(FloatPair a, FloatPair b) {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

GPU_FN bool equal(FloatPair a, FloatPair b) {
    return a.hi == b.hi && a.lo == b.lo;
}

GPU_FN float magnitude(float a) {
    return a < 0.0f ? -a : a;
}

GPU_FN bool isFinite(float a) {
    return magnitude(a) <= 3.4e38f;
}

GPU_FN bool isFinite(FloatPair a) {
    return isFinite(a.hi);
}

/// Random numbers without state to keep: one draw for each key, equal on every device.
GPU_FN uint mix(uint x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

GPU_FN uint nextKey(uint key, uint value) {
    return mix(key ^ (value + 0x9e3779b9u + (key << 6) + (key >> 2)));
}

/// A draw in [0, count), for count above 0.
GPU_FN uint below(uint random, uint count) {
    return static_cast<uint>((static_cast<ulong>(random) * count) >> 32);
}

}  // namespace mipx::gpu
