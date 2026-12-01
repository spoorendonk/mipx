// LP folding by colour refinement (#612): the fold, its lift, and that the
// folded LP has the original's status and optimal value.

#include "mipx/dual_simplex.h"
#include "mipx/lp_folding.h"
#include "mipx/presolve.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

struct Row {
    Real lower = -kInf;
    std::vector<std::pair<Index, Real>> terms;
    Real upper = kInf;
};

struct Col {
    Real cost = 0.0;
    Real lower = -kInf;
    Real upper = kInf;
};

LpProblem makeLp(const std::vector<Col>& cols, const std::vector<Row>& rows) {
    LpProblem lp;
    lp.num_cols = static_cast<Index>(cols.size());
    lp.num_rows = static_cast<Index>(rows.size());
    for (const Col& c : cols) {
        lp.obj.push_back(c.cost);
        lp.col_lower.push_back(c.lower);
        lp.col_upper.push_back(c.upper);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.push_back("c" + std::to_string(lp.col_names.size()));
    }
    std::vector<Triplet> triplets;
    for (Index i = 0; i < lp.num_rows; ++i) {
        lp.row_lower.push_back(rows[i].lower);
        lp.row_upper.push_back(rows[i].upper);
        lp.row_names.push_back("r" + std::to_string(i));
        for (const auto& [j, v] : rows[i].terms) {
            triplets.push_back({i, j, v});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(triplets));
    return lp;
}

/// @p copies of @p block side by side, rows and columns shuffled by @p seed;
/// with @p coupled, one row per column of the block bounds the sum of its
/// copies far above anything the block allows on its own.
LpProblem copiesOf(const std::vector<Col>& cols, const std::vector<Row>& rows, Index copies,
                   std::uint64_t seed, const std::vector<Row>& coupling = {}) {
    const auto n = static_cast<Index>(cols.size());
    std::vector<Index> col_at(static_cast<std::size_t>(n * copies));
    std::iota(col_at.begin(), col_at.end(), 0);
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    for (Index j = n * copies - 1; j > 0; --j) {
        std::swap(col_at[j], col_at[mipx::test::validityInt(rng, 0, j)]);
    }
    std::vector<Col> all_cols(col_at.size());
    std::vector<Row> all_rows;
    for (Index c = 0; c < copies; ++c) {
        for (Index j = 0; j < n; ++j) {
            all_cols[col_at[c * n + j]] = cols[j];
        }
        for (Row row : rows) {
            for (auto& term : row.terms) {
                term.first = col_at[c * n + term.first];
            }
            all_rows.push_back(std::move(row));
        }
    }
    for (const Row& couple : coupling) {
        Row row{couple.lower, {}, couple.upper};
        for (const auto& [j, v] : couple.terms) {
            for (Index c = 0; c < copies; ++c) {
                row.terms.emplace_back(col_at[c * n + j], v);
            }
        }
        all_rows.push_back(std::move(row));
    }
    for (std::size_t i = all_rows.size(); i-- > 1;) {
        std::swap(all_rows[i], all_rows[mipx::test::validityInt(rng, 0, static_cast<int>(i))]);
    }
    return makeLp(all_cols, all_rows);
}

struct Solved {
    Status status = Status::Error;
    Real objective = 0.0;
    std::vector<Real> x;
};

Solved solve(const LpProblem& lp) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const LpResult result = solver.solve();
    return {result.status, result.objective, solver.getPrimalValues()};
}

Real objectiveAt(const LpProblem& lp, const std::vector<Real>& x) {
    return std::inner_product(x.begin(), x.end(), lp.obj.begin(), lp.obj_offset);
}

/// The classes are equitable and refine costs, bounds and sides, checked on
/// integer coefficients, where double sums are exact.
void checkEquitable(const LpProblem& lp, const LpFold& fold) {
    std::map<Index, std::map<Index, Real>> row_sums;
    std::map<Index, std::map<Index, Real>> col_sums;
    const auto nonzero = [](std::map<Index, Real> sums) {
        std::erase_if(sums, [](const auto& kv) { return kv.second == 0.0; });
        return sums;
    };
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        std::map<Index, Real> sums;
        for (Index k = 0; k < row.size(); ++k) {
            sums[fold.col_class[row.indices[k]]] += row.values[k];
        }
        sums = nonzero(sums);
        const auto [it, fresh] = row_sums.emplace(fold.row_class[i], sums);
        REQUIRE(it->second == sums);
        const auto folded = fold.problem.matrix.row(fold.row_class[i]);
        REQUIRE(static_cast<std::size_t>(folded.size()) == sums.size());
        for (Index k = 0; k < folded.size(); ++k) {
            REQUIRE(sums.at(folded.indices[k]) == folded.values[k]);
        }
        REQUIRE(fold.problem.row_lower[fold.row_class[i]] == lp.row_lower[i]);
        REQUIRE(fold.problem.row_upper[fold.row_class[i]] == lp.row_upper[i]);
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        const auto col = lp.matrix.col(j);
        std::map<Index, Real> sums;
        for (Index k = 0; k < col.size(); ++k) {
            sums[fold.row_class[col.indices[k]]] += col.values[k];
        }
        sums = nonzero(sums);
        const auto [it, fresh] = col_sums.emplace(fold.col_class[j], sums);
        REQUIRE(it->second == sums);
        REQUIRE(fold.problem.col_lower[fold.col_class[j]] == lp.col_lower[j]);
        REQUIRE(fold.problem.col_upper[fold.col_class[j]] == lp.col_upper[j]);
    }
}

}  // namespace

TEST_CASE("LP folding: a cycle folds to one row and one column", "[lp_folding]") {
    // Fractional vertex cover on a 5-cycle: the optimum is 2.5 at 1/2 each.
    std::vector<Row> rows;
    for (Index i = 0; i < 5; ++i) {
        rows.push_back({1.0, {{i, 1.0}, {(i + 1) % 5, 1.0}}, kInf});
    }
    const LpProblem lp = makeLp(std::vector<Col>(5, {1.0, 0.0, 1.0}), rows);
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    CHECK(fold->problem.num_cols == 1);
    CHECK(fold->problem.num_rows == 1);
    CHECK(fold->problem.obj[0] == 5.0);
    CHECK(fold->problem.matrix.coeff(0, 0) == 2.0);
    const Solved folded = solve(fold->problem);
    REQUIRE(folded.status == Status::Optimal);
    CHECK_THAT(folded.objective, WithinAbs(2.5, 1e-9));
    const auto x = fold->lift(folded.x);
    CHECK(x == std::vector<Real>(5, folded.x[0]));
    CHECK(pointHoldsModel(lp, x));
}

TEST_CASE("LP folding: it merges what has no automorphism", "[lp_folding]") {
    // A 6-cycle beside two triangles: 12 vertices no automorphism maps from
    // one part to the other, but colour refinement cannot tell them apart.
    std::vector<Row> rows;
    for (Index i = 0; i < 6; ++i) {
        rows.push_back({1.0, {{i, 1.0}, {(i + 1) % 6, 1.0}}, kInf});
    }
    for (const Index base : {6, 9}) {
        for (Index i = 0; i < 3; ++i) {
            rows.push_back({1.0, {{base + i, 1.0}, {base + (i + 1) % 3, 1.0}}, kInf});
        }
    }
    const LpProblem lp = makeLp(std::vector<Col>(12, {1.0, 0.0, 1.0}), rows);
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    CHECK(fold->problem.num_cols == 1);
    checkEquitable(lp, *fold);
    CHECK_THAT(solve(fold->problem).objective, WithinAbs(6.0, 1e-9));
}

TEST_CASE("LP folding: nothing merges across costs, bounds, sides or rounding", "[lp_folding]") {
    const std::vector<Row> one_row = {{1.0, {{0, 1.0}, {1, 1.0}}, kInf}};
    CHECK(foldLp(makeLp({{1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}}, one_row)).has_value());
    CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 1.0}, {2.0, 0.0, 1.0}}, one_row)).has_value());
    CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 1.0}, {1.0, 0.0, 2.0}}, one_row)).has_value());
    CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 1.0}, {1.0, -1.0, 1.0}}, one_row)).has_value());
    const std::vector<Row> split_sides = {{1.0, {{0, 1.0}}, kInf}, {1.5, {{1, 1.0}}, kInf}};
    CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 9.0}, {1.0, 0.0, 9.0}}, split_sides)).has_value());
    // 0.1 + 0.2 is not 0.3 in doubles: exact sums keep the rows apart, and
    // with them the columns.
    const std::vector<Row> decimal = {{1.0, {{0, 0.1}, {1, 0.2}}, kInf}, {1.0, {{2, 0.3}}, kInf}};
    CHECK_FALSE(
        foldLp(makeLp({{1.0, 0.0, 9.0}, {1.0, 0.0, 9.0}, {1.0, 0.0, 9.0}}, decimal)).has_value());
}

TEST_CASE("LP folding: the cases it refuses", "[lp_folding]") {
    const std::vector<Col> twins = {{1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}};
    const auto sum = [](Real v) { return std::vector<Row>{{v, {{0, v}, {1, v}}, kInf}}; };
    REQUIRE(foldLp(makeLp(twins, sum(1.0))).has_value());
    SECTION("integer columns") {
        LpProblem lp = makeLp(twins, sum(1.0));
        lp.col_type[1] = VarType::Integer;
        CHECK_FALSE(foldLp(lp).has_value());
    }
    SECTION("SOS sets") {
        LpProblem lp = makeLp(twins, sum(1.0));
        lp.sos_constraints.push_back(
            {LpProblem::SosConstraint::Type::Sos1, {0, 1}, {1.0, 2.0}, "s"});
        CHECK_FALSE(foldLp(lp).has_value());
    }
    SECTION("exponents too far apart for exact sums") {
        std::vector<Row> rows = sum(1e-30);
        rows.push_back({-kInf, {{0, 1e30}, {1, 1e30}}, 1e30});
        CHECK_FALSE(foldLp(makeLp(twins, rows)).has_value());
    }
    SECTION("a folded coefficient that is rounding") {
        // 0.1 + 0.2 - 0.3 is 2.8e-17 exactly. Two rows and three shifted
        // columns make every column sum and every row sum the same.
        std::vector<Row> rows;
        const std::vector<Real> values = {0.1, 0.2, -0.3};
        for (Index i = 0; i < 3; ++i) {
            rows.push_back({1.0, {}, kInf});
            for (Index j = 0; j < 3; ++j) {
                rows.back().terms.emplace_back(j, values[(i + j) % 3]);
            }
        }
        CHECK_FALSE(foldLp(makeLp(std::vector<Col>(3, {1.0, -1e6, 1e6}), rows)).has_value());
    }
    SECTION("an exact cancellation is data") {
        std::vector<Row> rows = {{-1.0, {{0, 1.0}, {1, -1.0}}, 1.0},
                                 {-1.0, {{0, -1.0}, {1, 1.0}}, 1.0}};
        const auto fold = foldLp(makeLp(twins, rows));
        REQUIRE(fold.has_value());
        CHECK(fold->problem.matrix.numNonzeros() == 0);
    }
}

TEST_CASE("LP folding: infeasible and unbounded LPs stay so", "[lp_folding]") {
    // Infeasible only through the coupling row: each copy has x + y >= 2 and
    // the copies' x + y add up to at most 5.
    const std::vector<Col> cols = {{1.0, 0.0, kInf}, {2.0, 0.0, kInf}};
    const std::vector<Row> rows = {{2.0, {{0, 1.0}, {1, 1.0}}, kInf}};
    const LpProblem infeasible = copiesOf(cols, rows, 3, 1, {{-kInf, {{0, 1.0}, {1, 1.0}}, 5.0}});
    CHECK(solve(infeasible).status == Status::Infeasible);
    const auto infeasible_fold = foldLp(infeasible);
    REQUIRE(infeasible_fold.has_value());
    CHECK(infeasible_fold->problem.num_cols == 2);
    CHECK(solve(infeasible_fold->problem).status == Status::Infeasible);
    // The coupling row at 6 is tight and feasible.
    const LpProblem tight = copiesOf(cols, rows, 3, 1, {{-kInf, {{0, 1.0}, {1, 1.0}}, 6.0}});
    const auto tight_fold = foldLp(tight);
    REQUIRE(tight_fold.has_value());
    const Solved tight_solved = solve(tight_fold->problem);
    REQUIRE(tight_solved.status == Status::Optimal);
    CHECK_THAT(tight_solved.objective, WithinAbs(6.0, 1e-9));

    const std::vector<Col> falling = {{-1.0, 0.0, kInf}, {0.5, 0.0, kInf}};
    const std::vector<Row> ray = {{-kInf, {{0, 1.0}, {1, -1.0}}, 1.0}};
    const LpProblem unbounded = copiesOf(falling, ray, 4, 2);
    CHECK(solve(unbounded).status == Status::Unbounded);
    const auto unbounded_fold = foldLp(unbounded);
    REQUIRE(unbounded_fold.has_value());
    CHECK(unbounded_fold->problem.num_cols == 2);
    CHECK(solve(unbounded_fold->problem).status == Status::Unbounded);
}

TEST_CASE("LP folding: random symmetric LPs keep status and optimum", "[lp_folding]") {
    int optimal = 0;
    int infeasible = 0;
    int unbounded = 0;
    for (std::uint64_t trial = 0; trial < 400; ++trial) {
        std::mt19937 rng(static_cast<std::uint32_t>(1000 + trial));
        const auto pick = [&](int low, int high) {
            return mipx::test::validityInt(rng, low, high);
        };
        const Index n = pick(1, 4);
        std::vector<Col> cols;
        for (Index j = 0; j < n; ++j) {
            Col c;
            c.cost = pick(-3, 3);
            c.lower = pick(0, 3) == 0 ? -kInf : pick(-3, 0);
            c.upper = pick(0, 3) == 0 ? kInf : pick(1, 4);
            cols.push_back(c);
        }
        const auto randomRow = [&] {
            Row row;
            for (Index j = 0; j < n; ++j) {
                if (const int v = pick(-2, 3); v != 0) {
                    row.terms.emplace_back(j, v);
                }
            }
            const int side = pick(-4, 8);
            if (pick(0, 1) == 0) {
                row.upper = side;
            } else {
                row.lower = side;
            }
            return row;
        };
        std::vector<Row> rows;
        for (int i = pick(1, 4); i > 0; --i) {
            rows.push_back(randomRow());
        }
        std::vector<Row> coupling;
        for (int i = pick(0, 2); i > 0; --i) {
            coupling.push_back(randomRow());
        }
        const LpProblem lp = copiesOf(cols, rows, pick(2, 5), trial, coupling);
        INFO("trial " << trial);
        const auto fold = foldLp(lp);
        REQUIRE(fold.has_value());
        REQUIRE(fold->problem.num_cols <= n);
        checkEquitable(lp, *fold);
        const Solved direct = solve(lp);
        const Solved folded = solve(fold->problem);
        REQUIRE(folded.status == direct.status);
        if (direct.status == Status::Optimal) {
            ++optimal;
            const auto x = fold->lift(folded.x);
            CHECK(pointHoldsModel(lp, x));
            const Real tolerance = 1e-6 * std::max(1.0, std::abs(direct.objective));
            CHECK_THAT(folded.objective, WithinAbs(direct.objective, tolerance));
            CHECK_THAT(objectiveAt(lp, x), WithinAbs(direct.objective, tolerance));
        } else {
            (direct.status == Status::Infeasible ? infeasible : unbounded) += 1;
        }
    }
    CHECK(optimal > 100);
    CHECK(infeasible > 20);
    CHECK(unbounded > 20);
}

TEST_CASE("LP folding: badly scaled LPs keep status and optimum", "[lp_folding]") {
    struct Case {
        const char* name;
        std::vector<Col> cols;
        std::vector<Row> rows;
        Real optimum;  ///< Of one copy, by exact arithmetic.
    };
    // #598's 2a, 2b (as a minimum) and 2c, and #603's B.
    const std::vector<Case> cases = {
        {"598-2a",
         {{1000.0, -kInf, 1.0}, {-0.001, -kInf, 1.0}},
         {{-kInf, {{0, -1e6}, {1, 0.001}}, -999999.999}},
         999.999},
        {"598-2b",
         {{-2.0, 0.0, kInf}, {-0.3, 0.001, 0.101}},
         {{-kInf, {{0, 49.0}, {1, 0.001}}, 1000000.000001}},
         -40816.35683061224},
        {"598-2c",
         {{1.0, -kInf, -999999.0}, {0.0, -49.0, kInf}},
         {{349000.0, {{0, -0.3}, {1, -1000.0}}, kInf},
          {-1000000000350.0, {{0, 1e6}, {1, 7.0}}, -999999000350.0}},
         -1000000.000007},
        {"603-B",
         {{0.0, 1.0, kInf}, {0.0, 0.0, 2e-8}, {1.0, -kInf, kInf}},
         {{-kInf, {{0, 1e-6}, {1, -0.1}}, 1.005e-6}, {-10.0, {{0, -1.0}, {2, 1.0}}, kInf}},
         -9.0},
    };
    for (const Case& c : cases) {
        for (const Index copies : {2, 7}) {
            INFO(c.name << " x " << copies);
            const LpProblem lp = copiesOf(c.cols, c.rows, copies, 5);
            const auto fold = foldLp(lp);
            REQUIRE(fold.has_value());
            CHECK(fold->problem.num_cols == static_cast<Index>(c.cols.size()));
            const Solved folded = solve(fold->problem);
            REQUIRE(folded.status == Status::Optimal);
            const Real want = c.optimum * static_cast<Real>(copies);
            CHECK_THAT(folded.objective, WithinAbs(want, 1e-6 * std::max(1.0, std::abs(want))));
            CHECK(pointViolation(lp, fold->lift(folded.x)) <= 1e-6);
        }
    }
}

TEST_CASE("LP folding: #602's infeasible LP folds to itself", "[lp_folding]") {
    // The simplex may call this LP Optimal (#602, open); the fold must not
    // change what it says of one copy.
    const std::vector<Col> cols = {
        {10.0, -kInf, kInf}, {-1.0, -kInf, kInf}, {0.0, -kInf, 97.0}, {-10000.0, -kInf, 1e-4}};
    const std::vector<Row> rows = {{-0.47, {{1, -1.0}, {2, -0.01}}, -0.47},
                                   {-998.5, {{0, -1000.0}, {1, 3.0}, {3, -10000.0}}, -998.5},
                                   {-kInf, {{0, -0.3}, {3, -1e6}}, -0.3},
                                   {6.049994, {{0, -3.0}, {2, -3.0}}, 6.049994},
                                   {-10000.00999, {{0, -10000.0}, {3, 0.3}}, -10000.00999}};
    const LpProblem lp = copiesOf(cols, rows, 3, 9);
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    CHECK(fold->problem.num_cols == 4);
    CHECK(fold->problem.num_rows == 5);
    const Solved folded = solve(fold->problem);
    if (folded.status == Status::Optimal) {
        CHECK(pointViolation(lp, fold->lift(folded.x)) > 1e-6);
    } else {
        CHECK(folded.status == Status::Infeasible);
    }
}
