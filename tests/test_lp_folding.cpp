// LP folding by colour refinement (#612): the fold, its lift, and that the
// folded LP has the original's status and optimal value.

#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_folding.h"
#include "mipx/presolve.h"
#include "validity_rng.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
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

struct SymmetricLp {
    LpProblem lp;
    Index block_cols = 0;  ///< Columns of the block that is copied.
};

/// 2 to 5 copies of a random block of up to 4 columns and 4 rows, with up to
/// 2 coupling rows; optimal, infeasible and unbounded all come up.
SymmetricLp randomSymmetricLp(std::uint64_t trial) {
    std::mt19937 rng(static_cast<std::uint32_t>(1000 + trial));
    const auto pick = [&](int low, int high) { return mipx::test::validityInt(rng, low, high); };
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
    return {copiesOf(cols, rows, pick(2, 5), trial, coupling), n};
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

/// The coarsest equitable partition by the definition, round by round, on
/// integer coefficients: vertex classes of columns, then rows.
struct NaivePartition {
    std::vector<Index> cols;
    std::vector<Index> rows;
    int rounds = 0;
};

NaivePartition naivePartition(const LpProblem& lp) {
    using Sums = std::map<Index, Real>;
    NaivePartition out;
    const auto recolour = [](const auto& keys) {
        std::map<std::decay_t<decltype(keys[0])>, Index> ids;
        std::vector<Index> colours;
        for (const auto& key : keys) {
            colours.push_back(ids.emplace(key, static_cast<Index>(ids.size())).first->second);
        }
        return std::pair{colours, ids.size()};
    };
    std::vector<std::array<Real, 3>> col_keys;
    std::vector<std::array<Real, 2>> row_keys;
    for (Index j = 0; j < lp.num_cols; ++j) {
        col_keys.push_back({lp.obj[j], lp.col_lower[j], lp.col_upper[j]});
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        row_keys.push_back({lp.row_lower[i], lp.row_upper[i]});
    }
    auto [cols, num_cols] = recolour(col_keys);
    auto [rows, num_rows] = recolour(row_keys);
    for (;; ++out.rounds) {
        std::vector<std::pair<Index, Sums>> row_sig;
        std::vector<std::pair<Index, Sums>> col_sig;
        const auto add = [](Sums& sums, Index c, Real v) {
            if ((sums[c] += v) == 0.0) {
                sums.erase(c);
            }
        };
        for (Index i = 0; i < lp.num_rows; ++i) {
            row_sig.emplace_back(rows[i], Sums{});
            const auto row = lp.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                add(row_sig.back().second, cols[row.indices[k]], row.values[k]);
            }
        }
        for (Index j = 0; j < lp.num_cols; ++j) {
            col_sig.emplace_back(cols[j], Sums{});
            const auto col = lp.matrix.col(j);
            for (Index k = 0; k < col.size(); ++k) {
                add(col_sig.back().second, rows[col.indices[k]], col.values[k]);
            }
        }
        auto [next_rows, next_num_rows] = recolour(row_sig);
        auto [next_cols, next_num_cols] = recolour(col_sig);
        const bool stable = next_num_rows == num_rows && next_num_cols == num_cols;
        rows = std::move(next_rows);
        cols = std::move(next_cols);
        num_rows = next_num_rows;
        num_cols = next_num_cols;
        if (stable) {
            break;
        }
    }
    out.cols = std::move(cols);
    out.rows = std::move(rows);
    return out;
}

/// Class ids renumbered by first member.
std::vector<Index> canonical(const std::vector<Index>& ids) {
    std::map<Index, Index> seen;
    std::vector<Index> out;
    for (const Index id : ids) {
        out.push_back(seen.emplace(id, static_cast<Index>(seen.size())).first->second);
    }
    return out;
}

/// foldLp() finds the naive partition, or nothing when it is all singletons.
void checkCoarsest(const LpProblem& lp) {
    const NaivePartition naive = naivePartition(lp);
    const auto cols = canonical(naive.cols);
    const auto rows = canonical(naive.rows);
    const auto fold = foldLp(lp);
    const bool trivial =
        std::ranges::max(cols) + 1 == lp.num_cols && std::ranges::max(rows) + 1 == lp.num_rows;
    REQUIRE(fold.has_value() == !trivial);
    if (fold) {
        REQUIRE(canonical(fold->col_class) == cols);
        REQUIRE(canonical(fold->row_class) == rows);
        checkEquitable(lp, *fold);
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

TEST_CASE("LP folding: a path folds onto its middle over many rounds", "[lp_folding]") {
    // Only the distance to the nearer end tells the vertices apart, and each
    // round reaches one vertex further in.
    for (const Index length : {2, 3, 29, 30, 101}) {
        INFO("length " << length);
        std::vector<Row> rows;
        for (Index i = 0; i + 1 < length; ++i) {
            rows.push_back({1.0, {{i, 1.0}, {i + 1, 1.0}}, kInf});
        }
        const LpProblem lp =
            makeLp(std::vector<Col>(static_cast<std::size_t>(length), {1.0, 0.0, 1.0}), rows);
        checkCoarsest(lp);
        const auto fold = foldLp(lp);
        REQUIRE(fold.has_value());
        CHECK(fold->problem.num_cols == (length + 1) / 2);
    }
}

TEST_CASE("LP folding: it is the coarsest partition on sparse random LPs", "[lp_folding]") {
    // Sparse graphs with few distinct numbers settle only after several
    // rounds, where a wrong requeue would leave the partition too coarse.
    int long_refinements = 0;
    for (std::uint32_t trial = 0; trial < 3000; ++trial) {
        std::mt19937 rng(trial);
        const auto pick = [&](int low, int high) {
            return mipx::test::validityInt(rng, low, high);
        };
        const Index n = pick(2, 24);
        const Index m = pick(1, 24);
        std::vector<Col> cols(static_cast<std::size_t>(n), {1.0, 0.0, 1.0});
        if (pick(0, 1) == 0) {
            cols[0].cost = 2.0;
        }
        std::vector<Row> rows;
        const int shape = pick(0, 2);
        for (Index i = 0; i < m; ++i) {
            Row row{pick(0, 9) == 0 ? 2.0 : 1.0, {}, kInf};
            if (shape == 0) {
                // Paths and cycles of ones.
                row.terms = {{i % n, 1.0}, {(i + 1) % n, 1.0}};
            } else {
                for (Index j = 0; j < n; ++j) {
                    if (pick(0, n / 2) == 0) {
                        Real value = 1.0;
                        if (shape == 2) {
                            value = pick(1, 3);
                            if (pick(0, 3) == 0) {
                                value -= 4.0;
                            }
                        }
                        row.terms.emplace_back(j, value);
                    }
                }
            }
            rows.push_back(std::move(row));
        }
        const LpProblem lp = makeLp(cols, rows);
        INFO("trial " << trial);
        checkCoarsest(lp);
        long_refinements += naivePartition(lp).rounds >= 4 ? 1 : 0;
    }
    CHECK(long_refinements > 100);
}

TEST_CASE("LP folding: sums are exact, neither rounded nor within a tolerance", "[lp_folding]") {
    // The rows hold 0.1, 0.2 and 0.3 in three orders, whose double sums
    // differ (0.6 and 0.6000000000000001): only exact sums merge them.
    std::vector<Row> circulant;
    for (Index i = 0; i < 3; ++i) {
        circulant.push_back({1.0, {}, kInf});
        for (Index j = 0; j < 3; ++j) {
            circulant.back().terms.emplace_back(j, std::array{0.1, 0.2, 0.3}[(i + j) % 3]);
        }
    }
    const auto exact = foldLp(makeLp(std::vector<Col>(3, {1.0, 0.0, 9.0}), circulant));
    REQUIRE(exact.has_value());
    CHECK(exact->problem.num_cols == 1);
    CHECK_THAT(exact->problem.matrix.coeff(0, 0), WithinAbs(0.6, 1e-15));
    // One part in 2^40 apart: not equal.
    const std::vector<Row> close = {{1.0, {{0, 1.0}}, kInf}, {1.0, {{1, 1.0 + 0x1p-40}}, kInf}};
    CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 9.0}, {1.0, 0.0, 9.0}}, close)).has_value());
    // A sum of 1e-5 of its terms is data, not rounding.
    const std::vector<Row> partial = {{-1.0, {{0, 1.0}, {1, -0.99999}}, 1.0},
                                      {-1.0, {{0, -0.99999}, {1, 1.0}}, 1.0}};
    const auto kept = foldLp(makeLp({{1.0, 0.0, 9.0}, {1.0, 0.0, 9.0}}, partial));
    REQUIRE(kept.has_value());
    CHECK_THAT(kept->problem.matrix.coeff(0, 0), WithinAbs(1e-5, 1e-15));
}

TEST_CASE("LP folding: the exponent range that adds exactly", "[lp_folding]") {
    // 2 terms per row and column: 2^0 and 2^top need top + 1 bits and two for
    // the sums of two, 126 in all.
    const auto twins = [](Real large) {
        return makeLp(
            {{1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}},
            {{-kInf, {{0, 1.0}, {1, 1.0}}, 1.0}, {-kInf, {{0, large}, {1, large}}, large}});
    };
    CHECK(foldLp(twins(0x1p123)).has_value());
    CHECK_FALSE(foldLp(twins(0x1p124)).has_value());
    CHECK(foldLp(twins(0x1p110)).has_value());
}

TEST_CASE("LP folding: names, sense, offset and bad numbers", "[lp_folding]") {
    LpProblem lp = makeLp({{1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {1.0, 0.0, 2.0}},
                          {{-kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}, 2.5}});
    lp.sense = Sense::Maximize;
    lp.obj_offset = 7.0;
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    CHECK(fold->problem.sense == Sense::Maximize);
    CHECK(fold->problem.obj_offset == 7.0);
    CHECK(fold->problem.col_names == std::vector<std::string>{"c0", "c2"});
    const Solved folded = solve(fold->problem);
    REQUIRE(folded.status == Status::Optimal);
    CHECK_THAT(folded.objective, WithinAbs(9.5, 1e-9));
    CHECK_THAT(objectiveAt(lp, fold->lift(folded.x)), WithinAbs(9.5, 1e-9));
    SECTION("names shorter than the model") {
        lp.col_names.resize(1);
        lp.row_names.clear();
        const auto short_names = foldLp(lp);
        REQUIRE(short_names.has_value());
        CHECK(short_names->problem.col_names == std::vector<std::string>{"c0", ""});
    }
    SECTION("NaN") {
        lp.obj[2] = std::numeric_limits<Real>::quiet_NaN();
        CHECK_FALSE(foldLp(lp).has_value());
    }
    SECTION("a cost that overflows") {
        lp.obj[0] = lp.obj[1] = 1e308;
        CHECK_FALSE(foldLp(lp).has_value());
    }
    SECTION("a coefficient that overflows") {
        CHECK_FALSE(foldLp(makeLp({{1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}},
                                  {{-kInf, {{0, 1e308}, {1, 1e308}}, 1e308}}))
                        .has_value());
    }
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
        const auto [lp, n] = randomSymmetricLp(trial);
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

TEST_CASE("LP folding: a cycle's dual lifts to the original's", "[lp_folding]") {
    // The folded LP, min 5 y with 2 y >= 1, has dual 5/2: each of the five
    // rows takes 1/2, and each column 1 - 1/2 - 1/2 = 0.
    std::vector<Row> rows;
    for (Index i = 0; i < 5; ++i) {
        rows.push_back({1.0, {{i, 1.0}, {(i + 1) % 5, 1.0}}, kInf});
    }
    const LpProblem lp = makeLp(std::vector<Col>(5, {1.0, 0.0, 1.0}), rows);
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    const std::vector<Real> folded_dual = {2.5};
    const std::vector<Real> folded_reduced = {0.0};
    CHECK(fold->liftDuals(folded_dual) == std::vector<Real>(5, 0.5));
    CHECK(fold->liftReducedCosts(folded_reduced) == std::vector<Real>(5, 0.0));
    // One value per folded row or column, as for crossover one per column.
    const std::vector<Real> two = {2.5, 0.0};
    CHECK_THROWS_AS(fold->liftDuals(two), std::invalid_argument);
    CHECK_THROWS_AS(fold->liftReducedCosts(std::span<const Real>{}), std::invalid_argument);
    DualSimplexSolver simplex;
    const std::vector<Real> five(5, 0.5);
    CHECK_THROWS_AS(crossoverLifted(lp, two, five, {}, simplex, Deadline{}), std::invalid_argument);
    CHECK_THROWS_AS(crossoverLifted(lp, five, two, {}, simplex, Deadline{}), std::invalid_argument);
    // The deadline given limits the clean-up's too.
    simplex.setVerbose(false);
    CHECK_FALSE(simplex.getOptions().deadline.isSet());
    const std::vector<Real> reduced(5, 0.0);
    CHECK(crossoverLifted(lp, five, reduced, {}, simplex, Deadline::after(3600.0)).status ==
          Status::Optimal);
    CHECK(simplex.getOptions().deadline.isSet());
}

TEST_CASE("LP folding: lifted duals are an optimal dual of the original", "[lp_folding]") {
    // The original's reduced costs at the lifted duals are the lifted reduced
    // costs, and with the lifted point they meet dual feasibility and
    // complementary slackness: each sign agrees with the bound or side the
    // point is at. The LPs minimize, so d = c - A^T y >= 0 at a lower bound
    // and y >= 0 at a lower side, the dual simplex's convention.
    int checked = 0;
    for (std::uint64_t trial = 0; trial < 400; ++trial) {
        const auto [lp, n] = randomSymmetricLp(trial);
        INFO("trial " << trial);
        const auto fold = foldLp(lp);
        REQUIRE(fold.has_value());
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(fold->problem);
        if (solver.solve().status != Status::Optimal) {
            continue;
        }
        ++checked;
        const auto x = fold->lift(solver.getPrimalValues());
        const auto y = fold->liftDuals(solver.getDualValues());
        const auto d = fold->liftReducedCosts(solver.getReducedCosts());
        REQUIRE(y.size() == static_cast<std::size_t>(lp.num_rows));
        REQUIRE(d.size() == static_cast<std::size_t>(lp.num_cols));
        constexpr Real kTol = 1e-7;
        std::vector<Real> priced = lp.obj;
        for (Index i = 0; i < lp.num_rows; ++i) {
            const auto row = lp.matrix.row(i);
            Real activity = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                priced[row.indices[k]] -= row.values[k] * y[i];
                activity += row.values[k] * x[row.indices[k]];
            }
            INFO("row " << i << " activity " << activity << " dual " << y[i]);
            if (activity > lp.row_lower[i] + kTol) {
                CHECK(y[i] <= kTol);
            }
            if (activity < lp.row_upper[i] - kTol) {
                CHECK(y[i] >= -kTol);
            }
        }
        for (Index j = 0; j < lp.num_cols; ++j) {
            INFO("column " << j << " value " << x[j] << " reduced cost " << d[j]);
            CHECK_THAT(priced[j], WithinAbs(d[j], kTol));
            if (x[j] > lp.col_lower[j] + kTol) {
                CHECK(d[j] <= kTol);
            }
            if (x[j] < lp.col_upper[j] - kTol) {
                CHECK(d[j] >= -kTol);
            }
        }
    }
    CHECK(checked > 100);
}

TEST_CASE("LP folding: crossover from the lifted point finds an optimal basis", "[lp_folding]") {
    int crossed = 0;
    for (std::uint64_t trial = 0; trial < 400; ++trial) {
        const auto [lp, n] = randomSymmetricLp(trial);
        INFO("trial " << trial);
        const auto fold = foldLp(lp);
        REQUIRE(fold.has_value());
        DualSimplexSolver folded;
        folded.setVerbose(false);
        folded.load(fold->problem);
        if (folded.solve().status != Status::Optimal) {
            continue;
        }
        ++crossed;
        const auto x = fold->lift(folded.getPrimalValues());
        DualSimplexSolver simplex;
        simplex.setVerbose(false);
        const auto reduced = fold->liftReducedCosts(folded.getReducedCosts());
        const auto duals = fold->liftDuals(folded.getDualValues());
        // With the duals the pushes leave the simplex nothing to do (#1112).
        const bool pushes = trial % 2 == 0;
        const LpResult result = crossoverLifted(
            lp, x, reduced, pushes ? std::span<const Real>(duals) : std::span<const Real>{},
            simplex, Deadline{});
        REQUIRE(result.status == Status::Optimal);
        if (pushes) {
            CHECK(result.iterations == 0);
            CHECK(liftedBasis(lp, x, reduced, duals, Deadline{}).has_value());
        }
        const Real tolerance = 1e-6 * std::max(1.0, std::abs(objectiveAt(lp, x)));
        CHECK_THAT(result.objective, WithinAbs(objectiveAt(lp, x), tolerance));
        CHECK(pointHoldsModel(lp, simplex.getPrimalValues()));
        const auto starts = simplex.basisStartStats();
        CHECK_FALSE(starts.cold_start);
        CHECK_FALSE(starts.singular_recovery);
        const auto basis = simplex.getBasis();
        CHECK(std::ranges::count(basis, BasisStatus::Basic) == lp.num_rows);
    }
    CHECK(crossed > 100);
}

TEST_CASE("LP folding: the pushes take a maximization model's duals", "[lp_folding]") {
    // The fractional stable set of a 5-cycle, 2.5.
    std::vector<Row> rows;
    for (Index i = 0; i < 5; ++i) {
        rows.push_back({-kInf, {{i, 1.0}, {(i + 1) % 5, 1.0}}, 1.0});
    }
    LpProblem lp = makeLp(std::vector<Col>(5, {1.0, 0.0, 1.0}), rows);
    lp.sense = Sense::Maximize;
    lp.obj_offset = 7.0;
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    DualSimplexSolver folded;
    folded.setVerbose(false);
    folded.load(fold->problem);
    REQUIRE(folded.solve().status == Status::Optimal);
    const auto x = fold->lift(folded.getPrimalValues());
    const auto reduced = fold->liftReducedCosts(folded.getReducedCosts());
    auto duals = fold->liftDuals(folded.getDualValues());
    CHECK(liftedBasis(lp, x, reduced, duals, Deadline{}).has_value());
    const std::atomic<bool> stop{true};
    CHECK_FALSE(liftedBasis(lp, x, reduced, duals, Deadline{}.orStop(&stop)).has_value());
    DualSimplexSolver simplex;
    simplex.setVerbose(false);
    const LpResult pushed = crossoverLifted(lp, x, reduced, duals, simplex, Deadline{});
    CHECK(pushed.status == Status::Optimal);
    CHECK(pushed.iterations == 0);
    CHECK_THAT(pushed.objective, WithinAbs(9.5, 1e-9));
    // The pushes refuse a dual that is no number: the rank screen's basis stands in.
    duals[0] = std::numeric_limits<Real>::quiet_NaN();
    CHECK_FALSE(liftedBasis(lp, x, reduced, duals, Deadline{}).has_value());
    DualSimplexSolver fallback;
    fallback.setVerbose(false);
    const LpResult screened = crossoverLifted(lp, x, reduced, duals, fallback, Deadline{});
    CHECK(screened.status == Status::Optimal);
    CHECK_THAT(screened.objective, WithinAbs(9.5, 1e-9));
}

// #1116: a MIP's root takes the bound that its folded LP proved, stopped or not.
TEST_CASE("LP folding: a folded solve's bound holds for the original", "[lp_folding]") {
    const bool maximize = GENERATE(false, true);
    const Real sign = maximize ? -1.0 : 1.0;
    std::mt19937 rng(1116);
    const auto pick = [&](int low, int high) { return mipx::test::validityInt(rng, low, high); };
    std::vector<Col> cols;
    for (Index j = 0; j < 30; ++j) {
        cols.push_back({sign * pick(5, 40), 0.0, 3.0});
    }
    std::vector<Row> rows;
    for (Index i = 0; i < 24; ++i) {
        Row row{static_cast<Real>(pick(2, 9)), {}, kInf};
        for (Index j = i % 3; j < 30; j += pick(1, 5)) {
            row.terms.emplace_back(j, pick(1, 4));
        }
        rows.push_back(std::move(row));
    }
    LpProblem lp = copiesOf(cols, rows, 3, 7);
    lp.sense = maximize ? Sense::Maximize : Sense::Minimize;
    lp.obj_offset = -1234.5;
    const Solved original = solve(lp);
    REQUIRE(original.status == Status::Optimal);
    const auto fold = foldLp(lp);
    REQUIRE(fold.has_value());
    REQUIRE(fold->problem.num_cols < lp.num_cols);

    DualSimplexSolver ended;
    ended.setVerbose(false);
    ended.load(fold->problem);
    const auto full = ended.solve();
    REQUIRE(full.status == Status::Optimal);
    CHECK_THAT(ended.provenBound(), WithinAbs(original.objective, 1e-5));
    int stops = 0;
    for (Int limit = 1; limit < full.iterations; ++limit) {
        CAPTURE(maximize, limit);
        DualSimplexSolver stopped;
        stopped.setVerbose(false);
        stopped.load(fold->problem);
        stopped.setIterationLimit(limit);
        if (stopped.solve().status == Status::IterLimit) {
            ++stops;
            CHECK(sign * stopped.provenBound() <= sign * original.objective + 1e-6);
        }
    }
    CHECK(stops > 0);
}

TEST_CASE("LP folding: crossover stops on a passed deadline", "[lp_folding]") {
    const auto [lp, n] = randomSymmetricLp(0);
    const std::vector<Real> zero(static_cast<std::size_t>(lp.num_cols), 0.0);
    DualSimplexSolver simplex;
    simplex.setVerbose(false);
    CHECK(crossoverLifted(lp, zero, zero, {}, simplex, Deadline::after(0.0)).status ==
          Status::TimeLimit);
    const std::vector<Real> duals(static_cast<std::size_t>(lp.num_rows), 0.0);
    CHECK(crossoverLifted(lp, zero, zero, duals, simplex, Deadline::after(0.0)).status ==
          Status::TimeLimit);
    CHECK_FALSE(liftedBasis(lp, zero, zero, duals, Deadline::after(0.0)).has_value());
    CHECK_THROWS_AS(liftedBasis(lp, zero, zero, {}, Deadline{}), std::invalid_argument);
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
