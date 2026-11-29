#include "lp/nonbasic_row_matrix.h"
#include "mipx/sparse_matrix.h"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <random>
#include <vector>

using namespace mipx;

namespace {

SparseMatrix randomMatrix(Index rows, Index cols, double density, std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<Triplet> t;
    for (Index i = 0; i < rows; ++i) {
        for (Index j = 0; j < cols; ++j) {
            if (unit(rng) < density) {
                t.push_back({i, j, unit(rng) - 0.5});
            }
        }
    }
    // A dense row, so moves shift long nonbasic parts.
    for (Index j = 0; j < cols; ++j) {
        t.push_back({rows - 1, j, 1.0 + static_cast<double>(j)});
    }
    return {rows, cols, std::move(t)};
}

}  // namespace

TEST_CASE("NonbasicRowMatrix: build splits each row in its own order", "[nonbasic_row_matrix]") {
    // Row 0: cols 0..4; columns 1 and 3 basic.
    const SparseMatrix a(
        2, 5, {{0, 0, 1.0}, {0, 1, 2.0}, {0, 2, 3.0}, {0, 3, 4.0}, {0, 4, 5.0}, {1, 3, 6.0}});
    const std::vector<char> nonbasic = {1, 0, 1, 0, 1};
    NonbasicRowMatrix m;
    m.build(a, nonbasic);
    REQUIRE(m.consistentWith(a, nonbasic));
    const auto r0 = m.nonbasicRow(0);
    REQUIRE(r0.size() == 3);
    CHECK(r0.indices[0] == 0);
    CHECK(r0.indices[1] == 2);
    CHECK(r0.indices[2] == 4);
    CHECK(r0.values[1] == 3.0);
    CHECK(m.nonbasicRow(1).size() == 0);
}

TEST_CASE("NonbasicRowMatrix: moves keep the rows consistent with the basis",
          "[nonbasic_row_matrix]") {
    std::mt19937 rng(549);
    const Index rows = 30;
    const Index cols = 80;
    const SparseMatrix a = randomMatrix(rows, cols, 0.15, rng);
    std::vector<char> nonbasic(static_cast<std::size_t>(cols), 1);
    std::vector<Index> basic;
    for (Index j = 0; j < cols; j += 3) {
        nonbasic[static_cast<std::size_t>(j)] = 0;
        basic.push_back(j);
    }
    NonbasicRowMatrix m;
    m.build(a, nonbasic);
    REQUIRE(m.consistentWith(a, nonbasic));

    std::uniform_int_distribution<Index> pick_col(0, cols - 1);
    for (int step = 0; step < 400; ++step) {
        // A pivot: a nonbasic column enters, a basic one leaves.
        Index entering = pick_col(rng);
        while (nonbasic[static_cast<std::size_t>(entering)] == 0) {
            entering = pick_col(rng);
        }
        std::uniform_int_distribution<std::size_t> pick_basic(0, basic.size() - 1);
        const std::size_t slot = pick_basic(rng);
        const Index leaving = basic[slot];
        basic[slot] = entering;
        nonbasic[static_cast<std::size_t>(entering)] = 0;
        nonbasic[static_cast<std::size_t>(leaving)] = 1;
        m.makeBasic(a, entering);
        m.makeNonbasic(a, leaving);
        REQUIRE(m.consistentWith(a, nonbasic));
    }

    // A rebuild from the moved state gives the same rows.
    NonbasicRowMatrix fresh;
    fresh.build(a, nonbasic);
    for (Index i = 0; i < rows; ++i) {
        const auto x = m.nonbasicRow(i);
        const auto y = fresh.nonbasicRow(i);
        REQUIRE(x.size() == y.size());
        for (Index p = 0; p < x.size(); ++p) {
            CHECK(x.indices[p] == y.indices[p]);
            CHECK(x.values[p] == y.values[p]);
        }
    }
}
