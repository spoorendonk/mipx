#include "mip/implied_integers.h"
#include "mipx/lp_problem.h"

#include <catch2/catch_test_macros.hpp>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

struct Row {
    std::vector<Real> coefs;  // dense
    Real lower;
    Real upper;
};

/// A model with these rows and columns over [0, 100].
LpProblem model(const std::vector<VarType>& types, const std::vector<Row>& rows) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(types.size());
    lp.obj.assign(types.size(), 1.0);
    lp.col_lower.assign(types.size(), 0.0);
    lp.col_upper.assign(types.size(), 100.0);
    lp.col_type = types;
    lp.num_rows = static_cast<Index>(rows.size());
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (rows[i].coefs[j] != 0.0) {
                entries.push_back({i, j, rows[i].coefs[j]});
            }
        }
        lp.row_lower.push_back(rows[i].lower);
        lp.row_upper.push_back(rows[i].upper);
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

constexpr VarType I = VarType::Integer;
constexpr VarType C = VarType::Continuous;

/// x0 integer, y1 = x0 + 1, y2 = y1 + 1, ...: length continuous columns, the
/// rows from the last to the first.
LpProblem chain(Index length) {
    std::vector<VarType> types(length + 1, C);
    types[0] = I;
    std::vector<Row> rows;
    for (Index k = length; k >= 1; --k) {
        Row row{std::vector<Real>(length + 1, 0.0), 1.0, 1.0};
        row.coefs[k] = 1.0;
        row.coefs[k - 1] = -1.0;
        rows.push_back(row);
    }
    return model(types, rows);
}

using Columns = std::vector<Index>;

}  // namespace

TEST_CASE("ImpliedIntegers: an equation marks its one continuous column", "[implint]") {
    // y = 3 x0 + 2 x1 + 1
    CHECK(ImpliedIntegers::byEquations(model({I, I, C}, {{{-3, -2, 1}, 1, 1}})) == Columns{2});
    // A coefficient of two with everything else even.
    CHECK(ImpliedIntegers::byEquations(model({I, I, C}, {{{4, 6, -2}, 8, 8}})) == Columns{2});
    // Its own bounds do not have to be whole.
    LpProblem bounds = model({I, I, C}, {{{-3, -2, 1}, 1, 1}});
    bounds.col_lower[2] = 0.5;
    CHECK(ImpliedIntegers::byEquations(bounds) == Columns{2});
}

TEST_CASE("ImpliedIntegers: rows that mark nothing", "[implint]") {
    const auto none = [](const LpProblem& lp) { return ImpliedIntegers::byEquations(lp).empty(); };
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, -kInf, 1}})));  // no equation
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, 1, 2}})));      // a range
    CHECK(none(model({I, I, C}, {{{-3, -2.5, 1}, 1, 1}})));    // a fractional multiple
    CHECK(none(model({I, I, C}, {{{-3, -2, 1}, 0.5, 0.5}})));  // a fractional side
    CHECK(none(model({I, I, C}, {{{-1, -1, 0.5}, 1, 1}})));    // a small coefficient
    CHECK(none(model({I, C, C}, {{{-3, 1, 1}, 1, 1}})));       // two continuous columns
    CHECK(none(model({I, I, VarType::SemiContinuous}, {{{-3, -2, 1}, 1, 1}})));
    // In a best solution only, which of() takes.
    const LpProblem best = model({I, I, C}, {{{1, 1, 1}, -kInf, 3}});
    CHECK(none(best));
    CHECK(ImpliedIntegers(best).of(2) == Implied::AtBest);
}

TEST_CASE("ImpliedIntegers: a marked column counts for the next equation", "[implint]") {
    // y1 = x0 + 1 and 2 y1 - y2 = 0, while y3 shares its row with y4.
    const LpProblem lp =
        model({I, C, C, C, C},
              {{{0, 2, -1, 0, 0}, 0, 0}, {{-1, 1, 0, 0, 0}, 1, 1}, {{0, 1, 0, 1, 1}, 4, 4}});
    CHECK(ImpliedIntegers::byEquations(lp) == Columns{1, 2});
    // The objective's rule takes one step only.
    CHECK(ImpliedIntegers(lp).of(1) == Implied::ByEquation);
    CHECK(ImpliedIntegers(lp).of(2) == Implied::No);

    // Two equations in the same column: it is marked once.
    CHECK(ImpliedIntegers::byEquations(
              model({I, C, C}, {{{-1, 1, 0}, 1, 1}, {{-2, 1, 0}, 0, 0}, {{0, 1, -1}, 0, 0}})) ==
          Columns{1, 2});

    // A continuous column fixed at a whole value counts, at another not.
    LpProblem fixed = model({I, C, C}, {{{-1, 1, 1}, 1, 1}});
    fixed.col_lower[1] = fixed.col_upper[1] = 3.0;
    CHECK(ImpliedIntegers::byEquations(fixed) == Columns{2});
    fixed.col_lower[1] = fixed.col_upper[1] = 3.5;
    CHECK(ImpliedIntegers::byEquations(fixed).empty());
}

TEST_CASE("ImpliedIntegers: a chain ends where its error is too large", "[implint]") {
    // Each equation may be off by 1e-6, and passes that on.
    CHECK(ImpliedIntegers::byEquations(chain(6)) == Columns{1, 2, 3, 4, 5, 6});
    CHECK(ImpliedIntegers::byEquations(chain(30), 5.5e-6) == Columns{1, 2, 3, 4, 5});
    CHECK(ImpliedIntegers::byEquations(chain(30), 1.0).size() == 30);
    // y2 = 1000 y1 is off by a thousand times what y1 is.
    const LpProblem steep = model({I, C, C}, {{{-1, 1, 0}, 1, 1}, {{0, -1000, 1}, 0, 0}});
    CHECK(ImpliedIntegers::byEquations(steep) == Columns{1});
}

TEST_CASE("ImpliedIntegers: typed integer, a column's bounds are whole", "[implint]") {
    LpProblem lp = model({I, C, C, C}, {{{-1, 1, 0, 0}, 1, 1}});
    lp.col_lower = {0, 0.5, 0.25, 0.25};
    lp.col_upper = {9, 3.5, 0.75, 3.5};
    const LpProblem typed = withIntegerColumns(lp, Columns{1, 2});
    CHECK(typed.col_type == std::vector<VarType>{I, I, C, C});
    CHECK(typed.col_lower == std::vector<Real>{0, 1, 0.25, 0.25});
    CHECK(typed.col_upper == std::vector<Real>{9, 3, 0.75, 3.5});
}
