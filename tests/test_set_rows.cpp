#include "mipx/lp_problem.h"
#include "mipx/presolve.h"
#include "presolve/set_rows.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

/// Rows over 0/1 columns, typed Integer.
LpProblem model(const std::vector<std::vector<Real>>& rows, std::vector<Real> lower,
                std::vector<Real> upper) {
    LpProblem lp;
    lp.num_rows = static_cast<Index>(rows.size());
    lp.num_cols = static_cast<Index>(rows[0].size());
    const auto cols = rows[0].size();
    lp.obj.assign(cols, 0.0);
    lp.col_lower.assign(cols, 0.0);
    lp.col_upper.assign(cols, 1.0);
    lp.col_type.assign(cols, VarType::Integer);
    lp.row_lower = std::move(lower);
    lp.row_upper = std::move(upper);
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (rows[i][j] != 0.0) {
                entries.push_back({i, j, rows[i][j]});
            }
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

SetRow kind(const std::vector<Real>& row, Real lower, Real upper) {
    return classifySetRow(model({row}, {lower}, {upper}), 0);
}

}  // namespace

TEST_CASE("Set rows: the three kinds over plain columns", "[presolve][set-rows]") {
    CHECK(kind({1, 1, 1}, -kInf, 1) == SetRow::kPacking);
    CHECK(kind({1, 1, 1}, 0, 1) == SetRow::kPacking);
    CHECK(kind({1, 1, 1}, 1, 1) == SetRow::kPartitioning);
    CHECK(kind({1, 1, 1}, 1, kInf) == SetRow::kCovering);
    CHECK(kind({1, 1, 1}, 1, 3) == SetRow::kCovering);
}

TEST_CASE("Set rows: scaled, negated and complemented rows", "[presolve][set-rows]") {
    CHECK(kind({2, 2, 2}, -kInf, 3) == SetRow::kPacking);
    CHECK(kind({-1, -1, -1}, -kInf, -1) == SetRow::kCovering);
    // x + y <= 1 + z: with z complemented, at most two of three literals are
    // 1, so at least one of the opposite ones is.
    CHECK(kind({1, 1, -1}, -kInf, 1) == SetRow::kCovering);
    // x + y <= z: at most one of x, y and the complement of z.
    CHECK(kind({1, 1, -1}, -kInf, 0) == SetRow::kPacking);
    CHECK(kind({1, 1, -1}, 0, 0) == SetRow::kPartitioning);
    // At least three of four, so at most one complement.
    CHECK(kind({1, 1, 1, 1}, 3, kInf) == SetRow::kPacking);
    CHECK(kind({1, 1, 1, 1}, 3, 3) == SetRow::kPartitioning);
}

TEST_CASE("Set rows: two literals are a packing row", "[presolve][set-rows]") {
    CHECK(kind({1, 1}, 1, kInf) == SetRow::kPacking);
    CHECK(kind({1, 1}, -kInf, 1) == SetRow::kPacking);
    CHECK(kind({1, -1}, -kInf, 0) == SetRow::kPacking);
    CHECK(kind({1, 1}, 1, 1) == SetRow::kPartitioning);
}

TEST_CASE("Set rows: rows that are general", "[presolve][set-rows]") {
    CHECK(kind({1, 1, 1, 1}, -kInf, 2) == SetRow::kGeneral);
    CHECK(kind({1, 1, 1, 1}, 1, 2) == SetRow::kGeneral);
    CHECK(kind({1, 1, 1, 1}, 1, 3) == SetRow::kGeneral);
    CHECK(kind({1, 2, 1}, -kInf, 1) == SetRow::kGeneral);
    CHECK(kind({1, 0, 0}, 1, 1) == SetRow::kGeneral);
    CHECK(kind({1, 1, 1}, -kInf, 3) == SetRow::kGeneral);
    CHECK(kind({1, 1, 1}, 4, kInf) == SetRow::kGeneral);
    CHECK(kind({1, 1, 1}, -kInf, kInf) == SetRow::kGeneral);

    LpProblem lp = model({{1, 1, 1}}, {-kInf}, {1});
    lp.col_upper[1] = 2.0;
    CHECK(classifySetRow(lp, 0) == SetRow::kGeneral);
    lp.col_upper[1] = 1.0;
    lp.col_type[1] = VarType::Continuous;
    CHECK(classifySetRow(lp, 0) == SetRow::kGeneral);
    lp.col_type[1] = VarType::Binary;
    CHECK(classifySetRow(lp, 0) == SetRow::kPacking);
}

TEST_CASE("Set rows: each kind says how many literals are 1", "[presolve][set-rows]") {
    // Every sign pattern over four columns with every pair of whole sides,
    // held against the row's points.
    constexpr Index kCols = 4;
    for (int signs = 0; signs < (1 << kCols); ++signs) {
        std::vector<Real> row(kCols);
        for (Index j = 0; j < kCols; ++j) {
            row[j] = (signs >> j & 1) != 0 ? -1.0 : 1.0;
        }
        for (int lower = -kCols - 1; lower <= kCols + 1; ++lower) {
            for (int upper = lower; upper <= kCols + 1; ++upper) {
                // Which counts of literals at 1 the row allows, and forbids.
                std::vector<bool> allowed(kCols + 1, false);
                for (int point = 0; point < (1 << kCols); ++point) {
                    int activity = 0;
                    Index literals = 0;
                    for (Index j = 0; j < kCols; ++j) {
                        const bool one = (point >> j & 1) != 0;
                        activity += one ? static_cast<int>(row[j]) : 0;
                        literals += one == (row[j] > 0.0) ? 1 : 0;
                    }
                    if (activity >= lower && activity <= upper) {
                        allowed[literals] = true;
                    }
                }
                std::vector<bool> mirrored(allowed.rbegin(), allowed.rend());
                const auto either = [&](const std::vector<bool>& counts) {
                    return allowed == counts || mirrored == counts;
                };
                SetRow expected = SetRow::kGeneral;
                if (either({false, true, false, false, false})) {
                    expected = SetRow::kPartitioning;
                } else if (either({true, true, false, false, false})) {
                    expected = SetRow::kPacking;
                } else if (either({false, true, true, true, true})) {
                    expected = SetRow::kCovering;
                }
                CAPTURE(signs, lower, upper);
                CHECK(kind(row, lower, upper) == expected);
            }
        }
    }
}

TEST_CASE("Set rows: the count leaves out rows that say nothing", "[presolve][set-rows]") {
    const LpProblem lp = model({{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 2, 3}, {1, 1, 1}, {0, 0, 0}},
                               {-kInf, 1, 1, 0, -kInf, 0}, {1, 1, kInf, 4, kInf, 0});
    const SetRowCounts counts = countSetRows(lp);
    CHECK(counts.rows == 4);
    CHECK(counts.packing == 1);
    CHECK(counts.partitioning == 1);
    CHECK(counts.covering == 1);
}

TEST_CASE("Set rows: dominated columns on covering models alone", "[presolve][set-rows]") {
    // Random models over 0/1 columns: every row a covering row, or all but one
    // a knapsack row that no scaling makes one.
    std::mt19937 rng(1137);
    const auto pick = [&](int lo, int up) {
        return std::uniform_int_distribution<int>(lo, up)(rng);
    };
    const auto fixed = [](const LpProblem& lp, bool covering_only) {
        PresolveOptions options = PresolveOptions::mip();
        options.enable_pairwise_dominated_columns = !covering_only;
        options.enable_covering_dominated_columns = covering_only;
        Presolver presolver;
        presolver.setOptions(options);
        (void)presolver.presolve(lp);
        return presolver.stats().pairwise_dominated_col_changes;
    };
    CHECK(PresolveOptions::mip().enable_covering_dominated_columns);
    CHECK_FALSE(PresolveOptions::mip().enable_pairwise_dominated_columns);
    CHECK_FALSE(PresolveOptions{}.enable_covering_dominated_columns);
    CHECK_FALSE(PresolveOptions::dualSimplex().enable_covering_dominated_columns);
    constexpr int kRows = 8;
    constexpr int kCols = 16;
    for (const bool covering : {true, false}) {
        CAPTURE(covering);
        Index everywhere = 0;
        Index covering_only = 0;
        for (int t = 0; t < 50; ++t) {
            std::vector<std::vector<Real>> rows(kRows, std::vector<Real>(kCols, 0.0));
            std::vector<Real> lower(kRows, 1.0);
            for (int i = 0; i < kRows; ++i) {
                const bool knapsack = !covering && i > 0;
                for (Real& a : rows[i]) {
                    const bool in_row = pick(0, 2) < (knapsack ? 2 : 1);
                    a = !in_row ? 0.0 : (knapsack ? pick(3, 9) : 1);
                }
                // Dense, and over several columns' worth: presolve does not
                // cut these down to covering rows.
                lower[i] = knapsack ? 25.0 : 1.0;
            }
            LpProblem lp = model(rows, lower, std::vector<Real>(kRows, kInf));
            for (Real& c : lp.obj) {
                c = pick(5, 9);
            }
            everywhere += fixed(lp, false);
            covering_only += fixed(lp, true);
        }
        CHECK(everywhere > 0);
        CHECK(covering_only == (covering ? everywhere : 0));
    }
}
