#include "lp/row_price_kernel.h"
#include "mipx/sparse_work_vector.h"
#include "simd_dense.h"

#include <algorithm>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace mipx {
namespace {

using Catch::Approx;

TEST_CASE("SparseWorkVector tracks touched entries uniquely", "[core]") {
    SparseWorkVector vec(8);

    vec.add(3, 1.5);
    vec.add(3, 2.0);
    vec.set(5, -4.0);

    CHECK(vec[3] == Approx(3.5));
    CHECK(vec[5] == Approx(-4.0));
    CHECK(vec.touched().size() == 2);
    CHECK(vec.touched()[0] == 3);
    CHECK(vec.touched()[1] == 5);
}

TEST_CASE("SparseWorkVector clear only resets touched entries", "[core]") {
    SparseWorkVector vec(6);

    vec.set(1, 2.0);
    vec.set(4, -3.0);
    vec.clear();

    CHECK(vec[1] == Approx(0.0));
    CHECK(vec[4] == Approx(0.0));
    CHECK(vec.touched().empty());

    vec.add(4, 7.0);
    CHECK(vec[4] == Approx(7.0));
    REQUIRE(vec.touched().size() == 1);
    CHECK(vec.touched()[0] == 4);
}

TEST_CASE("SparseWorkVector clearDense resets dense state", "[core]") {
    SparseWorkVector vec(5);

    vec.set(0, 1.0);
    vec.set(2, 2.0);
    vec.set(4, 3.0);
    vec.clearDense();

    for (Index i = 0; i < vec.size(); ++i) {
        CHECK(vec[i] == Approx(0.0));
    }
    CHECK(vec.touched().empty());
}

TEST_CASE("SparseWorkVector setup leaves no entry of the last use", "[core]") {
    // Few and many touched entries, then the same, a larger and a smaller size.
    for (const Index touched : {2, 9}) {
        for (const Index size : {10, 25, 4}) {
            CAPTURE(touched, size);
            SparseWorkVector vec(10);
            for (Index i = 0; i < touched; ++i) {
                vec.set(9 - i, 1.0 + i);
            }
            vec.setup(size);
            CHECK(vec.size() == size);
            CHECK(vec.touched().empty());
            CHECK(std::ranges::count(vec.dense(), 0.0) == size);
            vec.add(size - 1, 2.0);
            REQUIRE(vec.touched().size() == 1);
            CHECK(vec.touched()[0] == size - 1);
        }
    }
}

TEST_CASE("SparseWorkVector keeps an entry that cancels to zero", "[core]") {
    SparseWorkVector vec(4);

    vec.add(2, 1.5);
    vec.add(2, -1.5);
    CHECK(vec.isTouched(2));
    CHECK(vec[2] * vec[2] == 0.0);
    CHECK(vec.touched().size() == 1);

    // Listed once, and the next add starts from an exact zero.
    vec.add(2, 0.1);
    CHECK(vec[2] == 0.1);
    CHECK(vec.touched().size() == 1);

    vec.set(2, 0.0);
    vec.set(3, 0.0);  // never touched, so it stays out
    CHECK(vec.isTouched(2));
    CHECK_FALSE(vec.isTouched(3));
    CHECK(vec.touched().size() == 1);

    vec.clear();
    CHECK(vec[2] == 0.0);
    CHECK_FALSE(vec.isTouched(2));
}

TEST_CASE("SparseWorkVector addScaled matches add entry for entry", "[core]") {
    std::mt19937 rng(815);
    for (const Index size : {1, 7, 200}) {
        SparseWorkVector bulk(size);
        SparseWorkVector single(size);
        std::uniform_int_distribution<Index> index(0, size - 1);
        std::uniform_int_distribution<int> value(-2, 2);  // zeros and exact cancellation
        for (int round = 0; round < 20; ++round) {
            // Enough rows to touch every index: the list fills to size().
            for (int row = 0; row < 12; ++row) {
                std::vector<Index> indices;
                std::vector<Real> values;
                for (Index p = 0; p < size; ++p) {
                    indices.push_back(index(rng));
                    values.push_back(value(rng));
                }
                const Real scale = 0.5 * value(rng);
                bulk.addScaled(scale, indices, values);
                for (std::size_t p = 0; p < indices.size(); ++p) {
                    single.add(indices[p], scale * values[p]);
                }
            }
            CHECK(std::ranges::equal(bulk.touched(), single.touched()));
            CHECK(std::ranges::equal(bulk.dense(), single.dense()));
            for (Index i = 0; i < size; ++i) {
                CHECK(bulk.isTouched(i) == single.isTouched(i));
            }
            bulk.clear();
            single.clear();
        }
    }
}

TEST_CASE("addScaledSimd matches addScaled bit for bit", "[core][row_price][simd]") {
    const auto kernel = GENERATE(&addScaledSimd, &addScaledPortable);
    std::mt19937 rng(857);
    std::uniform_real_distribution<Real> real(-3.0, 3.0);  // rounds, so a fused multiply-add shows
    std::uniform_int_distribution<int> small(-2, 2);       // zeros and exact cancellation
    for (const Index size : {1, 4, 7, 200}) {
        std::vector<Index> all(static_cast<std::size_t>(size));
        std::iota(all.begin(), all.end(), 0);
        SparseWorkVector simd(size);
        SparseWorkVector scalar(size);
        std::uniform_int_distribution<Index> length(0, size);
        for (int round = 0; round < 60; ++round) {
            const bool rounding = round % 2 == 0;
            // The last row touches every index: the list fills to size().
            for (int row = 0; row < 12; ++row) {
                std::ranges::shuffle(all, rng);
                auto n = static_cast<std::size_t>(row == 11 ? size : length(rng));
                std::vector<Index> indices(all.begin(),
                                           all.begin() + static_cast<std::ptrdiff_t>(n));
                if (round % 3 == 0 && n > 0) {
                    // Sorted, with repeats next to each other, as a caller's
                    // CSR may hold them.
                    std::ranges::sort(indices);
                    for (std::size_t p = 0; p < n; p += 3) {
                        indices.insert(indices.begin() + static_cast<std::ptrdiff_t>(p),
                                       indices[p]);
                        ++n;
                    }
                }
                std::vector<Real> values;
                for (std::size_t p = 0; p < n; ++p) {
                    values.push_back(rounding ? real(rng) : small(rng));
                }
                const Real scale = rounding ? real(rng) : 0.5 * small(rng);
                kernel(simd, scale, indices, values);
                scalar.addScaled(scale, indices, values);
            }
            CHECK(std::ranges::equal(simd.touched(), scalar.touched()));
            CHECK(std::ranges::equal(simd.dense(), scalar.dense(), [](Real a, Real b) {
                return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
            }));
            simd.clear();
            scalar.clear();
        }
    }
}

TEST_CASE("simd: the indexed copies give each entry's bits", "[core][simd]") {
    std::mt19937 rng(932);
    std::uniform_real_distribution<Real> real(-3.0, 3.0);
    std::uniform_int_distribution<Index> index(0, 99);
    std::vector<Real> values(100);
    std::ranges::generate(values, [&] { return real(rng); });
    values[7] = -0.0;
    values[8] = std::numeric_limits<Real>::infinity();
    std::vector<Index> ints(100);
    std::ranges::generate(ints, [&] { return index(rng) - 50; });
    for (int round = 0; round < 50; ++round) {
        std::vector<Index> at(16);  // repeats allowed
        std::ranges::generate(at, [&] { return index(rng); });
        at[3] = 7;
        at[11] = 8;
        // One more slot than is written.
        std::vector<Real> reals_to(9, 42.0);
        std::vector<Index> ints_to(17, 42);
        simd::copyAt8Native(reals_to.data(), values.data(), at.data());
        simd::copyAt16Native(ints_to.data(), ints.data(), at.data());
        for (std::size_t l = 0; l < 8; ++l) {
            CHECK(std::bit_cast<std::uint64_t>(reals_to[l]) ==
                  std::bit_cast<std::uint64_t>(values[static_cast<std::size_t>(at[l])]));
        }
        for (std::size_t l = 0; l < 16; ++l) {
            CHECK(ints_to[l] == ints[static_cast<std::size_t>(at[l])]);
        }
        CHECK(reals_to[8] == 42.0);
        CHECK(ints_to[16] == 42);
    }
}

TEST_CASE("addScaledUntracked and nonzeroIndices give addScaled's row", "[core][row_price][simd]") {
    std::mt19937 rng(894);
    std::uniform_real_distribution<Real> real(-3.0, 3.0);
    std::uniform_int_distribution<int> small(-2, 2);  // zeros and exact cancellation
    for (const Index size : {1, 7, 8, 9, 200}) {
        std::uniform_int_distribution<Index> index(0, size - 1);  // repeats
        std::uniform_int_distribution<Index> length(0, size);
        for (int round = 0; round < 60; ++round) {
            const bool rounding = round % 2 == 0;
            std::vector<Real> untracked(static_cast<std::size_t>(size), 0.0);
            SparseWorkVector scalar(size);
            for (int row = 0; row < 6; ++row) {
                std::vector<Index> indices;
                std::vector<Real> values;
                for (Index p = length(rng); p > 0; --p) {
                    indices.push_back(index(rng));
                    values.push_back(rounding ? real(rng) : small(rng));
                }
                const Real scale = rounding ? real(rng) : 0.5 * small(rng);
                addScaledUntracked(untracked.data(), scale, indices, values);
                scalar.addScaled(scale, indices, values);
            }
            std::vector<Index> expected;
            for (Index i = 0; i < size; ++i) {
                // An entry that cancelled is kCancelled there and zero here.
                const Real want = scalar[i] == SparseWorkVector::kCancelled ? 0.0 : scalar[i];
                CHECK(untracked[static_cast<std::size_t>(i)] == want);
                if (want != 0.0) {
                    expected.push_back(i);
                }
            }
            std::vector<Index> listed(static_cast<std::size_t>(size) + 8, -1);
            const Index count = nonzeroIndices(untracked.data(), size, listed.data());
            listed.resize(static_cast<std::size_t>(count));
            CHECK(listed == expected);
        }
    }
}

TEST_CASE("The SIMD layer's axpy and dot match the portable ones", "[core][simd]") {
    std::mt19937 rng(894);
    std::uniform_real_distribution<Real> real(-3.0, 3.0);
    for (std::size_t n = 0; n < 40; ++n) {
        std::vector<Real> x(n);
        std::vector<Real> y(n);
        for (std::size_t k = 0; k < n; ++k) {
            x[k] = real(rng);
            y[k] = real(rng);
        }
        const Real a = real(rng);
        std::vector<Real> native = y;
        std::vector<Real> portable = y;
        simd::axpyNative(native.data(), x.data(), a, n);
        simd::axpyPortable(portable.data(), x.data(), a, n);
        Real sum = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const Real want = y[k] + a * x[k];
            CHECK(std::abs(native[k] - want) <= 1e-14);
            CHECK(std::abs(portable[k] - want) <= 1e-14);
            sum += x[k] * y[k];
        }
        CHECK(std::abs(simd::dotNative(x.data(), y.data(), n) - sum) <= 1e-12);
        CHECK(std::abs(simd::dotPortable(x.data(), y.data(), n) - sum) <= 1e-12);
    }
}

TEST_CASE("SparseWorkVector sortTouched orders the list and keeps its entries", "[core]") {
    std::mt19937 rng(815);
    // Around the comparison sort's limit, a bitmap word and a summary word.
    for (const Index size : {1, 32, 33, 64, 65, 4096, 4097, 20000}) {
        SparseWorkVector vec(size);
        std::vector<Index> all(static_cast<std::size_t>(size));
        std::iota(all.begin(), all.end(), 0);
        for (const Index wanted : {0, 1, 32, 33, 500, size}) {
            const Index count = std::min(wanted, size);
            std::ranges::shuffle(all, rng);
            // As BTRAN fills it: the list and the values, each on its own.
            vec.touchedMut().assign(all.begin(), all.begin() + count);
            for (Index i : vec.touched()) {
                vec.data()[i] = i + 1.0;
            }
            std::vector<Index> expected(vec.touched().begin(), vec.touched().end());
            std::ranges::sort(expected);
            vec.sortTouched();
            CHECK(std::ranges::equal(vec.touched(), expected));
            vec.clear();
            CHECK(std::ranges::all_of(vec.dense(), [](Real v) { return v == 0.0; }));
        }
    }
}

}  // namespace
}  // namespace mipx
