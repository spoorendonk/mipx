#include "presolve/parity_system.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using namespace mipx;

namespace {

constexpr std::uint64_t kNoLimit = std::numeric_limits<std::uint64_t>::max();

struct ParityRow {
    std::vector<Index> cols;
    bool odd;
};

ParitySystem::Result solveRows(const std::vector<ParityRow>& rows,
                               std::uint64_t max_word_ops = kNoLimit,
                               std::uint64_t max_words = kNoLimit) {
    ParitySystem system;
    for (const ParityRow& row : rows) {
        system.addRow(row.cols, row.odd);
    }
    return system.solve(max_word_ops, max_words);
}

/// The same by trying every assignment of `num_cols` columns.
ParitySystem::Result enumerateRows(const std::vector<ParityRow>& rows, int num_cols) {
    std::uint32_t ever_odd = 0;
    std::uint32_t ever_even = 0;
    bool feasible = false;
    for (std::uint32_t x = 0; x < (1U << num_cols); ++x) {
        bool holds = true;
        for (const ParityRow& row : rows) {
            bool sum = false;
            for (const Index j : row.cols) {
                sum ^= ((x >> j) & 1U) != 0;
            }
            holds = holds && sum == row.odd;
        }
        if (holds) {
            feasible = true;
            ever_odd |= x;
            ever_even |= ~x;
        }
    }
    ParitySystem::Result result;
    result.infeasible = !feasible;
    for (Index j = 0; feasible && j < num_cols; ++j) {
        const bool odd = ((ever_odd >> j) & 1U) != 0;
        const bool even = ((ever_even >> j) & 1U) != 0;
        if (odd != even) {
            result.fixed.push_back({j, odd});
        }
    }
    return result;
}

}  // namespace

TEST_CASE("Parity system: fixes the columns every solution agrees on", "[presolve]") {
    // x5 + x9 = 1, x9 + x70 = 1, x5 + x9 + x70 = 0: all three are odd, even,
    // odd; x2 + x3 = 1 fixes neither. Column numbers need not be dense.
    const auto result =
        solveRows({{{5, 9}, true}, {{9, 70}, true}, {{5, 9, 70}, false}, {{2, 3}, true}});
    CHECK_FALSE(result.infeasible);
    CHECK(result.rows_skipped == 0);
    // x5 = x70, so x9 = x5 + x70 = 0.
    CHECK(result.fixed ==
          std::vector<ParitySystem::FixedParity>{{5, true}, {9, false}, {70, true}});
}

TEST_CASE("Parity system: no solution", "[presolve]") {
    CHECK(solveRows({{{0, 1}, true}, {{1, 2}, true}, {{0, 2}, true}}).infeasible);
    CHECK(solveRows({{{}, true}}).infeasible);
    CHECK_FALSE(solveRows({{{}, false}}).infeasible);
    CHECK_FALSE(solveRows({}).infeasible);
}

TEST_CASE("Parity system: agrees with enumeration on random systems", "[presolve]") {
    std::mt19937 rng(871);
    int infeasible = 0;
    int fixed = 0;
    for (int t = 0; t < 2000; ++t) {
        const int num_cols = 1 + static_cast<int>(rng() % 9);
        const int num_rows = 1 + static_cast<int>(rng() % 9);
        std::vector<ParityRow> rows;
        for (int i = 0; i < num_rows; ++i) {
            ParityRow row{{}, rng() % 2 != 0};
            for (Index j = 0; j < num_cols; ++j) {
                if (rng() % 3 == 0) {
                    row.cols.push_back(j);
                }
            }
            rows.push_back(row);
        }
        const auto expected = enumerateRows(rows, num_cols);
        const auto result = solveRows(rows);
        INFO("system " << t);
        CHECK(result.infeasible == expected.infeasible);
        if (!expected.infeasible) {
            CHECK(result.fixed == expected.fixed);
        }
        infeasible += expected.infeasible ? 1 : 0;
        fixed += static_cast<int>(expected.fixed.size());
    }
    CHECK(infeasible > 100);
    CHECK(fixed > 100);
}

TEST_CASE("Parity system: spans several words", "[presolve]") {
    // A chain x0 = 1, x_j + x_{j+1} = 1 over 200 columns: they alternate.
    std::vector<ParityRow> rows = {{{0}, true}};
    for (Index j = 0; j + 1 < 200; ++j) {
        rows.push_back({{j, j + 1}, true});
    }
    const auto result = solveRows(rows);
    REQUIRE(result.fixed.size() == 200);
    for (Index j = 0; j < 200; ++j) {
        CHECK(result.fixed[static_cast<std::size_t>(j)] ==
              ParitySystem::FixedParity{j, j % 2 == 0});
    }
}

TEST_CASE("Parity system: its limits leave rows out and keep the rest", "[presolve]") {
    // One word a row. The two short rows fix x0 and x1, the long one x2.
    const std::vector<ParityRow> rows = {{{0, 1, 2}, true}, {{0}, true}, {{1}, true}};
    CHECK(solveRows(rows).fixed.size() == 3);
    const auto two_rows = solveRows(rows, kNoLimit, 2);
    CHECK(two_rows.rows_skipped == 1);
    CHECK(two_rows.fixed == std::vector<ParitySystem::FixedParity>{{0, true}, {1, true}});
    const auto no_work = solveRows(rows, 0);
    CHECK(no_work.rows_skipped == 3);
    CHECK(no_work.fixed.empty());
    CHECK_FALSE(no_work.infeasible);
}

TEST_CASE("Parity system: any work limit fixes a subset, never wrongly", "[presolve]") {
    // The chain of the test above, whose long way back a limit cuts short.
    std::vector<ParityRow> rows = {{{0}, true}};
    for (Index j = 0; j + 1 < 40; ++j) {
        rows.push_back({{j, j + 1}, true});
    }
    // Ending the chain at the other end makes every row wait for the way back.
    rows.front() = {{39}, true};
    bool back_stopped = false;
    for (std::uint64_t limit = 0; limit < 4000; limit += 7) {
        const auto result = solveRows(rows, limit);
        CHECK_FALSE(result.infeasible);
        for (const auto& [col, odd] : result.fixed) {
            CHECK(odd == (col % 2 != 0));
        }
        if (result.rows_skipped == 0 && !result.back_stopped) {
            CHECK(result.fixed.size() == 40);
        }
        back_stopped = back_stopped || result.back_stopped;
    }
    CHECK(back_stopped);
    CHECK(solveRows(rows).fixed.size() == 40);
}
