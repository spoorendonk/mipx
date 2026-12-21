#include "mipx/lp_problem.h"
#include "mipx/sparse_matrix.h"
#include "mipx/symmetry_detection.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

struct RowSides {
    Real lower;
    Real upper;
};

/// A model of `num_cols` columns of one type, bounds and cost, and the rows
/// given by their sides and nonzeros.
LpProblem makeModel(Index num_cols, const std::vector<RowSides>& rows,
                    std::vector<Triplet> triplets, VarType type = VarType::Binary) {
    LpProblem lp;
    lp.num_cols = num_cols;
    lp.obj.assign(static_cast<std::size_t>(num_cols), 1.0);
    lp.col_lower.assign(static_cast<std::size_t>(num_cols), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(num_cols), 1.0);
    lp.col_type.assign(static_cast<std::size_t>(num_cols), type);
    lp.num_rows = static_cast<Index>(rows.size());
    for (const auto& row : rows) {
        lp.row_lower.push_back(row.lower);
        lp.row_upper.push_back(row.upper);
    }
    lp.matrix = SparseMatrix(lp.num_rows, num_cols, std::move(triplets));
    return lp;
}

using RowKey = std::tuple<Real, Real, std::vector<std::pair<Index, Real>>>;

/// The rows as sets of (column, coefficient) with their sides, columns renamed
/// by `perm`, sorted so that two models compare as sets of rows.
std::vector<RowKey> rowKeys(const LpProblem& lp, const std::vector<Index>& perm) {
    const auto values = lp.matrix.csr_values();
    const auto cols = lp.matrix.csr_col_indices();
    const auto starts = lp.matrix.csr_row_starts();
    std::vector<RowKey> keys;
    for (Index i = 0; i < lp.num_rows; ++i) {
        std::vector<std::pair<Index, Real>> entries;
        for (Index k = starts[i]; k < starts[i + 1]; ++k) {
            entries.emplace_back(perm[cols[k]], values[k]);
        }
        std::sort(entries.begin(), entries.end());
        keys.emplace_back(lp.row_lower[i], lp.row_upper[i], std::move(entries));
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::vector<Index> denseOf(const ColumnPermutation& gen, Index num_cols) {
    std::vector<Index> perm(static_cast<std::size_t>(num_cols));
    std::iota(perm.begin(), perm.end(), 0);
    for (std::size_t k = 0; k < gen.cols.size(); ++k) {
        perm[gen.cols[k]] = gen.images[k];
    }
    return perm;
}

/// Whether the generator is a bijection on the columns that keeps every
/// column's data and maps the rows onto the rows.
bool isModelSymmetry(const LpProblem& lp, const ColumnPermutation& gen) {
    if (gen.cols.size() != gen.images.size() || gen.cols.empty()) {
        return false;
    }
    const std::vector<Index> perm = denseOf(gen, lp.num_cols);
    std::vector<char> hit(static_cast<std::size_t>(lp.num_cols), 0);
    for (Index j = 0; j < lp.num_cols; ++j) {
        const Index pj = perm[j];
        if (pj < 0 || pj >= lp.num_cols || hit[pj] != 0) {
            return false;
        }
        hit[pj] = 1;
        if (lp.obj[j] != lp.obj[pj] || lp.col_lower[j] != lp.col_lower[pj] ||
            lp.col_upper[j] != lp.col_upper[pj] || lp.col_type[j] != lp.col_type[pj]) {
            return false;
        }
    }
    std::vector<Index> identity(static_cast<std::size_t>(lp.num_cols));
    std::iota(identity.begin(), identity.end(), 0);
    return rowKeys(lp, perm) == rowKeys(lp, identity);
}

void requireAllSymmetries(const LpProblem& lp, const SymmetryDetectionResult& result) {
    for (const auto& gen : result.generators) {
        CHECK(isModelSymmetry(lp, gen));
    }
}

/// The order of the group the generators make on the columns, by closure.
std::size_t groupOrder(const SymmetryDetectionResult& result, Index num_cols) {
    std::vector<std::vector<Index>> gens;
    for (const auto& gen : result.generators) {
        gens.push_back(denseOf(gen, num_cols));
    }
    std::vector<Index> identity(static_cast<std::size_t>(num_cols));
    std::iota(identity.begin(), identity.end(), 0);
    std::set<std::vector<Index>> group{identity};
    std::vector<std::vector<Index>> frontier{identity};
    while (!frontier.empty()) {
        std::vector<std::vector<Index>> next;
        for (const auto& element : frontier) {
            for (const auto& gen : gens) {
                std::vector<Index> product(static_cast<std::size_t>(num_cols));
                for (Index j = 0; j < num_cols; ++j) {
                    product[j] = gen[element[j]];
                }
                if (group.insert(product).second) {
                    next.push_back(std::move(product));
                }
            }
        }
        frontier = std::move(next);
    }
    return group.size();
}

/// A vertex cover model of a graph: x_u + x_v >= 1 per edge.
LpProblem vertexCover(Index num_vertices, const std::vector<std::pair<Index, Index>>& edges) {
    std::vector<RowSides> rows;
    std::vector<Triplet> trips;
    for (const auto& [u, v] : edges) {
        const auto i = static_cast<Index>(rows.size());
        rows.push_back({1.0, kInf});
        trips.push_back({i, u, 1.0});
        trips.push_back({i, v, 1.0});
    }
    return makeModel(num_vertices, rows, std::move(trips));
}

/// Items with distinct weights, each in exactly one of `bins` bins of one
/// capacity: column item * bins + bin.
LpProblem assignment(const std::vector<Real>& weights, Index bins) {
    const auto items = static_cast<Index>(weights.size());
    std::vector<RowSides> rows;
    std::vector<Triplet> trips;
    for (Index i = 0; i < items; ++i) {
        const auto r = static_cast<Index>(rows.size());
        rows.push_back({1.0, 1.0});
        for (Index b = 0; b < bins; ++b) {
            trips.push_back({r, i * bins + b, 1.0});
        }
    }
    for (Index b = 0; b < bins; ++b) {
        const auto r = static_cast<Index>(rows.size());
        rows.push_back({-kInf, 6.0});
        for (Index i = 0; i < items; ++i) {
            trips.push_back({r, i * bins + b, weights[i]});
        }
    }
    return makeModel(items * bins, rows, std::move(trips));
}

}  // namespace

TEST_CASE("Symmetry detection: two identical columns swap", "[symmetry-detection]") {
    const LpProblem lp = makeModel(2, {{-kInf, 1.0}}, {{0, 0, 1.0}, {0, 1, 1.0}});
    const auto result = detectSymmetry(lp);
    CHECK_FALSE(result.skipped);
    CHECK_FALSE(result.work_limit_reached);
    REQUIRE(result.generators.size() == 1);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.orbits[0] == std::vector<Index>{0, 1});
    CHECK(result.columns_moved == 2);
    // One row of two columns that swap: a 1 x 2 orbitope.
    REQUIRE(result.orbitopes.size() == 1);
    CHECK(result.orbitopes[0].rows == 1);
    CHECK(result.orbitopes[0].cols == 2);
}

TEST_CASE("Symmetry detection: coefficients colour the edges", "[symmetry-detection]") {
    SECTION("x0 + 2 x1 <= 3 and 2 x0 + x1 <= 3 swap x0 and x1 with the rows") {
        const LpProblem lp =
            makeModel(2, {{-kInf, 3.0}, {-kInf, 3.0}},
                      {{0, 0, 1.0}, {0, 1, 2.0}, {1, 0, 2.0}, {1, 1, 1.0}}, VarType::Integer);
        const auto result = detectSymmetry(lp);
        REQUIRE(result.generators.size() == 1);
        requireAllSymmetries(lp, result);
        REQUIRE(result.orbits.size() == 1);
        CHECK(result.orbits[0] == std::vector<Index>{0, 1});
    }
    SECTION("x0 + 2 x1 <= 3 alone has no symmetry") {
        const LpProblem lp =
            makeModel(2, {{-kInf, 3.0}}, {{0, 0, 1.0}, {0, 1, 2.0}}, VarType::Integer);
        const auto result = detectSymmetry(lp);
        CHECK(result.generators.empty());
        CHECK(result.orbits.empty());
        CHECK(result.columns_moved == 0);
    }
}

TEST_CASE("Symmetry detection: a column's bounds break its symmetry", "[symmetry-detection]") {
    LpProblem lp =
        makeModel(3, {{-kInf, 2.0}}, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}}, VarType::Integer);
    lp.col_upper[2] = 2.0;
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.orbits[0] == std::vector<Index>{0, 1});
    CHECK(groupOrder(result, lp.num_cols) == 2);
}

TEST_CASE("Symmetry detection: costs and types break symmetry", "[symmetry-detection]") {
    LpProblem lp = makeModel(
        4, {{-kInf, 2.0}}, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {0, 3, 1.0}}, VarType::Integer);
    lp.obj[1] = 2.0;
    lp.col_type[3] = VarType::Continuous;
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.orbits[0] == std::vector<Index>{0, 2});
}

TEST_CASE("Symmetry detection: bins of an assignment make a full orbitope",
          "[symmetry-detection]") {
    const LpProblem lp = assignment({1.0, 2.0, 3.0}, 4);
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 3);
    for (Index i = 0; i < 3; ++i) {
        CHECK(result.orbits[i] == std::vector<Index>{4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3});
    }
    CHECK(result.columns_moved == 12);
    CHECK(groupOrder(result, lp.num_cols) == 24);
    REQUIRE(result.orbitopes.size() == 1);
    const Orbitope& orbitope = result.orbitopes[0];
    CHECK(orbitope.rows == 3);
    CHECK(orbitope.cols == 4);
    REQUIRE(orbitope.columns.size() == 12);
    // Each row is one item's columns, and a matrix column is one bin.
    for (Index r = 0; r < 3; ++r) {
        for (Index c = 0; c < 4; ++c) {
            const Index col = orbitope.columns[static_cast<std::size_t>(r * 4 + c)];
            const Index row0 = orbitope.columns[static_cast<std::size_t>(c)];
            CHECK(col / 4 == orbitope.columns[static_cast<std::size_t>(r * 4)] / 4);
            CHECK(col % 4 == row0 % 4);
        }
    }
}

TEST_CASE("Symmetry detection: a 5-cycle's vertex cover has the dihedral group",
          "[symmetry-detection]") {
    const LpProblem lp = vertexCover(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}});
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.orbits[0] == std::vector<Index>{0, 1, 2, 3, 4});
    CHECK(result.orbitopes.empty());
    CHECK(groupOrder(result, lp.num_cols) == 10);
}

TEST_CASE("Symmetry detection: the Petersen graph's vertex cover has 120 symmetries",
          "[symmetry-detection]") {
    // Outer 5-cycle 0..4, spokes i -- i+5, inner pentagram 5..9.
    std::vector<std::pair<Index, Index>> edges;
    for (Index i = 0; i < 5; ++i) {
        edges.emplace_back(i, (i + 1) % 5);
        edges.emplace_back(i, i + 5);
        edges.emplace_back(5 + i, 5 + (i + 2) % 5);
    }
    const LpProblem lp = vertexCover(10, edges);
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.columns_moved == 10);
    CHECK(result.candidates_given_up == 0);
    CHECK(groupOrder(result, lp.num_cols) == 120);
}

TEST_CASE("Symmetry detection: an image refuted at the dead-end limit is not given up",
          "[symmetry-detection]") {
    // A 6-cycle and two triangles: every column is in two rows, so all 12
    // share one cell, and no hexagon vertex maps to a triangle vertex.
    std::vector<std::pair<Index, Index>> edges;
    for (Index i = 0; i < 6; ++i) {
        edges.emplace_back(i, (i + 1) % 6);
    }
    for (Index base : {6, 9}) {
        for (Index i = 0; i < 3; ++i) {
            edges.emplace_back(base + i, base + (i + 1) % 3);
        }
    }
    const LpProblem lp = vertexCover(12, edges);
    CHECK(groupOrder(detectSymmetry(lp), lp.num_cols) == 864);
    SymmetryDetectionOptions options;
    options.candidate_dead_ends = 1;
    const auto result = detectSymmetry(lp, options);
    requireAllSymmetries(lp, result);
    CHECK(result.candidates_given_up == 0);
}

TEST_CASE("Symmetry detection: the work limit stops it with true symmetries only",
          "[symmetry-detection]") {
    const LpProblem lp = assignment({1.0, 2.0, 3.0, 4.0}, 6);
    const auto full = detectSymmetry(lp);
    CHECK_FALSE(full.work_limit_reached);
    CHECK(groupOrder(full, lp.num_cols) == 720);
    for (const std::uint64_t limit : {std::uint64_t{1}, std::uint64_t{200}, full.work / 2}) {
        CAPTURE(limit);
        SymmetryDetectionOptions options;
        options.work_limit = limit;
        const auto result = detectSymmetry(lp, options);
        CHECK(result.work_limit_reached);
        CHECK(result.generators.size() <= full.generators.size());
        requireAllSymmetries(lp, result);
    }
}

TEST_CASE("Symmetry detection: an empty model has none", "[symmetry-detection]") {
    const LpProblem lp = makeModel(0, {}, {});
    const auto result = detectSymmetry(lp);
    CHECK_FALSE(result.skipped);
    CHECK(result.generators.empty());
    CHECK(result.orbits.empty());
}

TEST_CASE("Symmetry detection: columns in no row are symmetric by their data",
          "[symmetry-detection]") {
    LpProblem lp = makeModel(3, {}, {});
    lp.obj[2] = 5.0;
    const auto result = detectSymmetry(lp);
    requireAllSymmetries(lp, result);
    REQUIRE(result.orbits.size() == 1);
    CHECK(result.orbits[0] == std::vector<Index>{0, 1});
}

TEST_CASE("Symmetry detection: a model with SOS sets is skipped", "[symmetry-detection]") {
    LpProblem lp = makeModel(2, {{-kInf, 1.0}}, {{0, 0, 1.0}, {0, 1, 1.0}});
    LpProblem::SosConstraint sos;
    sos.type = LpProblem::SosConstraint::Type::Sos1;
    sos.vars = {0, 1};
    sos.weights = {1.0, 2.0};
    lp.sos_constraints.push_back(sos);
    const auto result = detectSymmetry(lp);
    CHECK(result.skipped);
    CHECK(result.generators.empty());
}
