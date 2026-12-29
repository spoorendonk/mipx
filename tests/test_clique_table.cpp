#include "mipx/clique_table.h"
#include "mipx/cut_pool.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;

namespace {

/// 5 binary vars, row x0+x1+x2 <= 1, row x2+x3+x4 <= 1.
LpProblem makeFiveBinarySetPacking() {
    LpProblem prob;
    prob.num_cols = 5;
    prob.num_rows = 2;
    prob.matrix = SparseMatrix(2, 5,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                                   {1, 2, 1.0},
                                   {1, 3, 1.0},
                                   {1, 4, 1.0},
                               });
    prob.row_lower = {-kInf, -kInf};
    prob.row_upper = {1.0, 1.0};
    prob.col_lower = {0.0, 0.0, 0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary,
                     VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0, 0.0, 0.0};
    return prob;
}

/// Helper: check if a clique contains a given variable (non-complemented).
bool cliqueContainsVar(const Clique& clq, Index var) {
    for (const auto& lit : clq.literals) {
        if (lit.var == var && !lit.complemented) {
            return true;
        }
    }
    return false;
}

/// The table by its definition: the conflicts as an explicit list per
/// literal, pair by pair, and each clique compared with every other.
struct ReferenceTable {
    std::vector<std::vector<Literal>> neighbors;
    std::vector<Clique> cliques;
    Index num_edges = 0;

    explicit ReferenceTable(const LpProblem& prob)
        : neighbors(2 * static_cast<std::size_t>(prob.num_cols)) {
        for (Index i = 0; i < prob.num_rows; ++i) {
            const auto row = prob.matrix.row(i);
            const Real rhs = prob.row_upper[i];
            if (std::ranges::any_of(row.values, [](Real a) { return a < 0.0; })) {
                continue;
            }
            for (Index p = 0; p < row.size(); ++p) {
                for (Index q = p + 1; q < row.size(); ++q) {
                    const Literal a{row.indices[p], false};
                    const Literal b{row.indices[q], false};
                    if (std::nextafter(row.values[p] + row.values[q], -kInf) > rhs + 1e-9 &&
                        !conflicts(a, b)) {
                        neighbors[a.id()].push_back(b);
                        neighbors[b.id()].push_back(a);
                        ++num_edges;
                    }
                }
            }
        }
        for (Index i = 0; i < prob.num_rows; ++i) {
            const auto row = prob.matrix.row(i);
            if (prob.row_upper[i] == 1.0 && row.size() >= 2 &&
                std::ranges::all_of(row.values, [](Real a) { return a == 1.0; })) {
                Clique clique;
                clique.is_equality = prob.row_lower[i] == 1.0;
                for (const Index j : row.indices) {
                    clique.literals.push_back({j, false});
                }
                cliques.push_back(clique);
            }
        }
        std::vector<bool> processed(prob.num_cols, false);
        for (Index j = 0; j < prob.num_cols; ++j) {
            Clique clique{.literals = {{j, false}}};
            if (processed[j] || neighbors[clique.literals[0].id()].empty()) {
                continue;
            }
            extend(clique);
            for (const auto& lit : clique.literals) {
                processed[lit.var] = true;
            }
            cliques.push_back(clique);
        }
        subsume();
    }

    [[nodiscard]] bool conflicts(Literal a, Literal b) const {
        return std::ranges::contains(neighbors[a.id()], b);
    }

    void extend(Clique& clique) const {
        for (const auto& candidate : neighbors[clique.literals[0].id()]) {
            if (std::ranges::all_of(clique.literals, [&](const Literal& lit) {
                    return !(lit == candidate) && conflicts(lit, candidate);
                })) {
                clique.literals.push_back(candidate);
            }
        }
    }

    void subsume() {
        const auto holds = [](const Clique& big, const Clique& small) {
            return std::ranges::all_of(small.literals, [&](const Literal& lit) {
                return std::ranges::contains(big.literals, lit);
            });
        };
        std::vector<Clique> kept;
        for (std::size_t i = 0; i < cliques.size(); ++i) {
            bool dead = false;
            for (std::size_t j = 0; j < cliques.size() && !dead; ++j) {
                dead = i != j && holds(cliques[j], cliques[i]) &&
                       (cliques[j].literals.size() > cliques[i].literals.size() || j < i);
            }
            if (!dead) {
                kept.push_back(cliques[i]);
            }
        }
        cliques = std::move(kept);
    }
};

void checkSameTable(const CliqueTable& table, const ReferenceTable& reference) {
    REQUIRE(static_cast<std::size_t>(table.numCliques()) == reference.cliques.size());
    std::int64_t literals = 0;
    for (Index i = 0; i < table.numCliques(); ++i) {
        const auto& expected = reference.cliques[static_cast<std::size_t>(i)];
        CHECK(table.clique(i).literals == expected.literals);
        CHECK(table.clique(i).is_equality == expected.is_equality);
        literals += static_cast<std::int64_t>(expected.literals.size());
        for (const auto& lit : expected.literals) {
            CHECK(std::ranges::contains(table.cliquesOf(lit), i));
        }
    }
    CHECK(table.numLiterals() == literals);
}

/// Set packing, set partitioning and knapsack rows, some with a negative
/// coefficient, over @p n binaries.
LpProblem randomPackingModel(std::mt19937& rng, Index n, Index m) {
    const auto draw = [&](int lo, int hi) { return std::uniform_int_distribution(lo, hi)(rng); };
    LpProblem prob;
    prob.num_cols = n;
    prob.num_rows = m;
    prob.col_lower.assign(n, 0.0);
    prob.col_upper.assign(n, 1.0);
    prob.col_type.assign(n, VarType::Binary);
    prob.obj.assign(n, 0.0);
    std::vector<Triplet> entries;
    std::vector<Index> cols(n);
    for (Index j = 0; j < n; ++j) {
        cols[j] = j;
    }
    for (Index i = 0; i < m; ++i) {
        std::ranges::shuffle(cols, rng);
        const int size = draw(1, std::min<int>(n, 7));
        const bool knapsack = draw(0, 1) == 1;
        for (int k = 0; k < size; ++k) {
            const Real a = knapsack ? draw(draw(0, 19) == 0 ? -1 : 1, 9) : 1.0;
            if (a != 0.0) {
                entries.push_back({i, cols[k], a});
            }
        }
        prob.row_upper.push_back(knapsack ? draw(3, 14) : 1.0);
        prob.row_lower.push_back(!knapsack && draw(0, 2) == 0 ? 1.0 : -kInf);
    }
    prob.matrix = SparseMatrix(m, n, entries);
    return prob;
}

}  // namespace

TEST_CASE("CliqueTable: random models give the table of the definition", "[clique_table]") {
    std::mt19937 rng(1070);
    Index subsumed = 0;
    Index extended = 0;
    Index replaced = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const Index n = std::uniform_int_distribution<Index>(3, 24)(rng);
        const Index m = std::uniform_int_distribution<Index>(1, 30)(rng);
        const auto prob = randomPackingModel(rng, n, m);
        INFO("trial " << trial);
        ReferenceTable reference(prob);
        ConflictGraph graph;
        graph.build(prob);
        CHECK(graph.numEdges() == reference.num_edges);
        for (Index j = 0; j < n; ++j) {
            CHECK(graph.neighbors({j, false}) == reference.neighbors[Literal{j, false}.id()]);
            for (Index k = 0; k < n; ++k) {
                CHECK(graph.conflicts({j, false}, {k, false}) ==
                      reference.conflicts({j, false}, {k, false}));
            }
        }
        CliqueTable table;
        table.build(prob, graph);
        CHECK_FALSE(table.truncated());
        checkSameTable(table, reference);

        // Two cuts, whose own literals need not conflict in the rows.
        for (int c = 0; c < 2; ++c) {
            const Index a = std::uniform_int_distribution<Index>(0, n - 2)(rng);
            const Index b = std::uniform_int_distribution<Index>(a + 1, n - 1)(rng);
            Cut cut;
            cut.indices = {a, b};
            cut.values = {1.0, 1.0};
            cut.lower = -kInf;
            cut.upper = 1.0;
            CHECK(table.extractFromCut(cut, prob, graph) == 1);
            Clique clique{.literals = {{a, false}, {b, false}}};
            reference.extend(clique);
            extended += static_cast<Index>(clique.literals.size() > 2);
            reference.cliques.push_back(clique);
        }
        // Comparing only the cuts' cliques with the table gives the same.
        const Index from = table.numCliques() - 2;
        CliqueTable whole = table;
        const auto before = reference.cliques.size();
        reference.subsume();
        const auto removed = static_cast<Int>(before - reference.cliques.size());
        subsumed += removed;
        CHECK(whole.mergeAndSubsume() == removed);
        checkSameTable(whole, reference);
        CHECK(table.mergeAndSubsume(from) == removed);
        checkSameTable(table, reference);
        replaced += static_cast<Index>(table.numCliques() < from);
    }
    CHECK(subsumed > 0);
    CHECK(extended > 0);
    CHECK(replaced > 0);  // Cuts took the place of the table's own cliques.
}

TEST_CASE("CliqueTable: no limit cuts a table of 2,000 binaries", "[clique_table]") {
    // Every row is 2 x_0 + ... + 2 x_{n-2} + 9 x_{n-1} <= 10: each column
    // conflicts with the last one alone, and each pair is in every row. The
    // rows take more reads than a larger model may spend.
    constexpr Index m = 26;
    const auto build = [](Index n, std::span<const Clique> known) {
        LpProblem prob;
        prob.num_cols = n;
        prob.num_rows = m;
        prob.col_lower.assign(n, 0.0);
        prob.col_upper.assign(n, 1.0);
        prob.col_type.assign(n, VarType::Binary);
        prob.obj.assign(n, 0.0);
        prob.row_lower.assign(m, -kInf);
        prob.row_upper.assign(m, 10.0);
        std::vector<Triplet> entries;
        for (Index i = 0; i < m; ++i) {
            for (Index j = 0; j < n; ++j) {
                entries.push_back({i, j, j + 1 == n ? 9.0 : 2.0});
            }
        }
        prob.matrix = SparseMatrix(m, n, entries);
        ConflictGraph graph;
        graph.build(prob);
        CliqueTable table;
        table.build(prob, graph, known);
        return std::pair{graph.numEdges(), std::move(table)};
    };

    constexpr Index n = ConflictGraph::kUnlimitedBinaries;
    const auto [edges, table] = build(n, {});
    CHECK(edges == n - 1);
    CHECK_FALSE(table.truncated());
    CHECK(table.numCliques() == n - 1);

    // One binary more, or a clique from elsewhere, and the limits hold.
    CHECK(build(n + 1, {}).second.truncated());
    const std::vector<Clique> known{{.literals = {{0, false}, {n - 1, false}}}};
    CHECK(build(n, known).second.truncated());
}

TEST_CASE("CliqueTable: an entry stored twice in a row is one member", "[clique_table]") {
    // x + y <= 1 and x + x + z <= 1. Counted twice, x would stand for y in the
    // second row, and {x, y, z} would cut off the feasible point y = z = 1.
    // Then the same with the second row a clique from elsewhere.
    const bool from_row = GENERATE(true, false);
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = from_row ? 2 : 1;
    prob.col_lower.assign(3, 0.0);
    prob.col_upper.assign(3, 1.0);
    prob.col_type.assign(3, VarType::Binary);
    prob.obj.assign(3, 0.0);
    prob.row_lower.assign(prob.num_rows, -kInf);
    prob.row_upper.assign(prob.num_rows, 1.0);
    prob.matrix = SparseMatrix(0, 3);
    prob.matrix.addRow(std::vector<Index>{0, 1}, std::vector<Real>{1.0, 1.0});
    if (from_row) {
        prob.matrix.addRow(std::vector<Index>{0, 0, 2}, std::vector<Real>{1.0, 1.0, 1.0});
        REQUIRE(prob.matrix.numNonzeros() == 5);
    }

    ConflictGraph graph;
    graph.build(prob);
    if (!from_row) {
        const std::vector<Clique> doubled{{.literals = {{0, false}, {0, false}, {2, false}}}};
        graph.addCliques(doubled);
    }
    CHECK(graph.conflicts({0, false}, {2, false}));
    CHECK_FALSE(graph.conflicts({1, false}, {2, false}));
    CliqueTable table;
    table.build(prob, graph);
    REQUIRE(table.numCliques() > 0);
    for (Index i = 0; i < table.numCliques(); ++i) {
        CHECK_FALSE(
            (cliqueContainsVar(table.clique(i), 1) && cliqueContainsVar(table.clique(i), 2)));
    }
}

TEST_CASE("ConflictGraph: the coefficients of an entry stored twice add up", "[clique_table]") {
    // 3x + 5x + 5y + 6z <= 8 is 8x + 5y + 6z <= 8: all three conflict.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 1;
    prob.col_lower.assign(3, 0.0);
    prob.col_upper.assign(3, 1.0);
    prob.col_type.assign(3, VarType::Binary);
    prob.obj.assign(3, 0.0);
    prob.row_lower = {-kInf};
    prob.row_upper = {8.0};
    prob.matrix = SparseMatrix(0, 3);
    prob.matrix.addRow(std::vector<Index>{0, 0, 1, 2}, std::vector<Real>{3.0, 5.0, 5.0, 6.0});

    ConflictGraph graph;
    graph.build(prob);
    CHECK(graph.numEdges() == 3);
    CHECK(graph.conflicts({0, false}, {1, false}));
    CliqueTable table;
    table.build(prob, graph);
    REQUIRE(table.numCliques() == 1);
    CHECK(table.clique(0).literals.size() == 3);
}

TEST_CASE("CliqueTable: a clique with an entry stored twice holds no other", "[clique_table]") {
    // Literals 0 and 64 share a bit of the subsumption's signatures, and x0 is
    // twice in the second row: counted so, that row would hold {x0, x32}.
    LpProblem prob;
    prob.num_cols = 33;
    prob.num_rows = 8;
    prob.col_lower.assign(33, 0.0);
    prob.col_upper.assign(33, 1.0);
    prob.col_type.assign(33, VarType::Binary);
    prob.obj.assign(33, 0.0);
    prob.row_lower.assign(8, -kInf);
    prob.row_upper.assign(8, 1.0);
    prob.matrix = SparseMatrix(0, 33);
    prob.matrix.addRow(std::vector<Index>{0, 32}, std::vector<Real>{1.0, 1.0});
    prob.matrix.addRow(std::vector<Index>{0, 0, 5}, std::vector<Real>{1.0, 1.0, 1.0});
    for (Index k = 10; k < 16; ++k) {
        prob.matrix.addRow(std::vector<Index>{k, 32}, std::vector<Real>{1.0, 1.0});
    }
    ConflictGraph graph;
    graph.build(prob);
    CliqueTable table;
    table.build(prob, graph);
    bool found = false;
    for (Index i = 0; i < table.numCliques(); ++i) {
        found = found ||
                (cliqueContainsVar(table.clique(i), 0) && cliqueContainsVar(table.clique(i), 32));
    }
    CHECK(found);
}

TEST_CASE("CliqueTable: a row over many binaries is one clique", "[clique_table]") {
    // 40,000 binaries in one row hold 800 million pairs, which no build may
    // list; a second row repeats half of the first.
    constexpr Index n = 40'000;
    LpProblem prob;
    prob.num_cols = n;
    prob.num_rows = 2;
    prob.row_lower = {-kInf, -kInf};
    prob.row_upper = {1.0, 1.0};
    prob.col_lower.assign(n, 0.0);
    prob.col_upper.assign(n, 1.0);
    prob.col_type.assign(n, VarType::Binary);
    prob.obj.assign(n, 0.0);
    std::vector<Triplet> entries;
    for (Index j = 0; j < n; ++j) {
        entries.push_back({0, j, 1.0});
        if (j % 2 == 0) {
            entries.push_back({1, j, 1.0});
        }
    }
    prob.matrix = SparseMatrix(2, n, entries);
    ConflictGraph graph;
    graph.build(prob);
    CliqueTable table;
    table.build(prob, graph);
    CHECK_FALSE(table.truncated());
    REQUIRE(table.numCliques() == 1);
    CHECK(table.clique(0).literals.size() == static_cast<std::size_t>(n));
    CHECK(table.numReads() < 20 * static_cast<std::int64_t>(n));
}

TEST_CASE("CliqueTable: build from set-packing", "[clique_table]") {
    auto prob = makeFiveBinarySetPacking();
    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // At least two cliques from the two set-packing rows.
    CHECK(table.numCliques() >= 2);

    // Every clique should have at least 2 literals.
    for (Index i = 0; i < table.numCliques(); ++i) {
        CHECK(table.clique(i).literals.size() >= 2);
    }
}

TEST_CASE("CliqueTable: greedy maximal clique extension", "[clique_table]") {
    auto prob = makeFiveBinarySetPacking();
    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // The two set-packing rows share x2, and x2 conflicts with x0,x1 and x3,x4.
    // Greedy extension may discover cliques containing x2 along with others.
    // Check that at least one clique contains x2.
    bool found_x2 = false;
    for (Index i = 0; i < table.numCliques(); ++i) {
        if (cliqueContainsVar(table.clique(i), 2)) {
            found_x2 = true;
            break;
        }
    }
    CHECK(found_x2);

    // Verify cliquesOf returns correct results for x2.
    Literal lit_x2 = {2, false};
    auto cliques_of_x2 = table.cliquesOf(lit_x2);
    CHECK(!cliques_of_x2.empty());
    for (Index ci : cliques_of_x2) {
        CHECK(cliqueContainsVar(table.clique(ci), 2));
    }
}

TEST_CASE("CliqueTable: mergeAndSubsume", "[clique_table]") {
    // Build a problem where one clique is a subset of another.
    // Row 0: x0 + x1 + x2 <= 1 (3-clique).
    // Row 1: x0 + x1 <= 1 (2-clique, subset of the 3-clique).
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 2;
    prob.matrix = SparseMatrix(2, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                                   {1, 0, 1.0},
                                   {1, 1, 1.0},
                               });
    prob.row_lower = {-kInf, -kInf};
    prob.row_upper = {1.0, 1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // After build (which calls mergeAndSubsume internally), the {x0,x1}
    // clique should have been subsumed by the {x0,x1,x2} clique.
    // All remaining cliques should have size >= 2 and the subset should
    // not be a separate entry.

    // Verify no clique is a proper subset of another.
    for (Index i = 0; i < table.numCliques(); ++i) {
        for (Index j = 0; j < table.numCliques(); ++j) {
            if (i == j) {
                continue;
            }
            const auto& ci = table.clique(i);
            const auto& cj = table.clique(j);
            if (ci.literals.size() > cj.literals.size()) {
                continue;
            }
            // ci should not be a subset of cj.
            bool subset = true;
            for (const auto& lit : ci.literals) {
                bool found = false;
                for (const auto& lit2 : cj.literals) {
                    if (lit.var == lit2.var && lit.complemented == lit2.complemented) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    subset = false;
                    break;
                }
            }
            CHECK_FALSE(subset);
        }
    }
}

TEST_CASE("CliqueTable: extractFromCut", "[clique_table]") {
    // Set up a minimal problem with 4 binary vars and one row (to build
    // the conflict graph).
    LpProblem prob;
    prob.num_cols = 4;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 4,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                               });
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    Index before = table.numCliques();

    // Create a cut that looks like x2 + x3 <= 1.
    Cut cut;
    cut.indices = {2, 3};
    cut.values = {1.0, 1.0};
    cut.lower = -kInf;
    cut.upper = 1.0;
    cut.family = CutFamily::Clique;

    // Valid only in a subtree, the same cut is no clique of the global table.
    Cut local_cut = cut;
    local_cut.local = true;
    CHECK(table.extractFromCut(local_cut, prob, graph) == 0);
    CHECK(table.numCliques() == before);

    Int added = table.extractFromCut(cut, prob, graph);
    CHECK(added == 1);
    CHECK(table.numCliques() == before + 1);

    // The new clique should contain x2 and x3.
    const auto& new_clq = table.clique(table.numCliques() - 1);
    CHECK(cliqueContainsVar(new_clq, 2));
    CHECK(cliqueContainsVar(new_clq, 3));
}

TEST_CASE("CliqueTable: extractFromCut with complemented columns", "[clique_table]") {
    LpProblem prob;
    prob.num_cols = 4;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 4, {{0, 0, 1.0}, {0, 1, 1.0}});
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0, 0.0};
    ConflictGraph graph;
    graph.build(prob);
    CliqueTable table;
    table.build(prob, graph);
    const Index before = table.numCliques();

    // x1 - x2 - x3 <= -1 is x1 + (1 - x2) + (1 - x3) <= 1.
    Cut cut;
    cut.indices = {1, 2, 3};
    cut.values = {1.0, -1.0, -1.0};
    cut.lower = -kInf;
    cut.upper = -1.0;
    cut.family = CutFamily::Clique;
    CHECK(table.extractFromCut(cut, prob, graph) == 0);  // Only when asked.
    REQUIRE(table.extractFromCut(cut, prob, graph, true) == 1);
    CHECK(table.numCliques() == before + 1);
    CHECK(table.clique(before).literals == std::vector<Literal>{{1, false}, {2, true}, {3, true}});

    // With a right-hand side one larger, two of the literals may be 1.
    cut.upper = 0.0;
    CHECK(table.extractFromCut(cut, prob, graph, true) == 0);
    // Another coefficient than 1 or -1 is no clique.
    cut.upper = -1.0;
    cut.values = {1.0, -2.0, -1.0};
    CHECK(table.extractFromCut(cut, prob, graph, true) == 0);
    CHECK(table.numCliques() == before + 1);
}

TEST_CASE("CliqueTable: known cliques join the graph and the table", "[clique_table]") {
    // x0 + x1 <= 1, and from elsewhere x0 + (1 - x2) <= 1 and
    // x1 + (1 - x2) <= 1: together the clique {x0, x1, 1 - x2}. x3 is a
    // general integer.
    LpProblem prob;
    prob.num_cols = 4;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 4, {{0, 0, 1.0}, {0, 1, 1.0}});
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0, 5.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Integer};
    prob.obj = {0.0, 0.0, 0.0, 0.0};
    std::vector<Clique> known(3);
    known[0].literals = {{0, false}, {2, true}};
    known[1].literals = {{1, false}, {2, true}};
    known[2].literals = {{0, false}, {3, false}};  // Not over binaries: left out.

    ConflictGraph graph;
    graph.build(prob);
    CHECK(graph.numEdges() == 1);
    graph.addCliques(known);
    CHECK(graph.numEdges() == 3);
    CHECK(graph.conflicts({2, true}, {0, false}));
    CHECK_FALSE(graph.conflicts({2, false}, {0, false}));
    CHECK_FALSE(graph.conflicts({3, false}, {0, false}));

    CliqueTable table;
    table.build(prob, graph, known);
    table.mergeAndSubsume();
    REQUIRE(table.numCliques() == 1);
    CHECK(table.clique(0).literals.size() == 3);

    // x0 = 1 fixes x1 to 0 and x2 to 1.
    const std::vector<Real> lower = {1.0, 0.0, 0.0, 0.0};
    std::vector<CliqueTable::BoundUpdate> updates;
    REQUIRE(table.propagate(lower, prob.col_upper, updates));
    REQUIRE(updates.size() == 2);
    for (const auto& update : updates) {
        if (update.col == 1) {
            CHECK(update.new_upper == 0.0);
        } else {
            CHECK(update.col == 2);
            CHECK(update.new_lower == 1.0);
        }
    }
}

TEST_CASE("CliqueTable: separateCliqueCover", "[clique_table]") {
    // 3 binary vars: x0 + x1 + x2 <= 1 (clique).
    // LP solution: x0=0.5, x1=0.5, x2=0.5 -> sum=1.5 > 1.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                               });
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    std::vector<Real> primals = {0.5, 0.5, 0.5};
    CutPool pool;
    pool.setMinEfficacy(0.0);  // Accept any cut.

    Int num_cuts = table.separateCliqueCover(prob, primals, pool);
    CHECK(num_cuts >= 1);
    CHECK(pool.size() >= 1);

    // The generated cut should be violated by the LP solution.
    for (Index i = 0; i < pool.size(); ++i) {
        const auto& c = pool[i];
        CHECK(c.family == CutFamily::Clique);
        // Evaluate: sum of values * primals should exceed upper.
        Real lhs = 0.0;
        for (Index k = 0; k < static_cast<Index>(c.indices.size()); ++k) {
            lhs += c.values[k] * primals[c.indices[k]];
        }
        CHECK(lhs > c.upper);
    }
}

TEST_CASE("CliqueTable: propagate basic", "[clique_table]") {
    // 3 binary vars: x0+x1+x2 <= 1 (clique). Fix x0=1.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                               });
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // Fix x0 = 1 via bounds.
    std::vector<Real> lower = {1.0, 0.0, 0.0};
    std::vector<Real> upper = {1.0, 1.0, 1.0};

    std::vector<CliqueTable::BoundUpdate> updates;
    bool feasible = table.propagate(lower, upper, updates);
    CHECK(feasible);

    // x1 and x2 should be fixed to 0.
    CHECK(!updates.empty());
    for (const auto& u : updates) {
        CHECK(u.new_upper == 0.0);
    }

    // Check that the updates cover x1 and x2.
    bool has_x1 = false;
    bool has_x2 = false;
    for (const auto& u : updates) {
        if (u.col == 1) {
            has_x1 = true;
        }
        if (u.col == 2) {
            has_x2 = true;
        }
    }
    CHECK(has_x1);
    CHECK(has_x2);
}

TEST_CASE("CliqueTable: propagate equality clique", "[clique_table]") {
    // 3 binary vars: x0+x1+x2 = 1 (equality clique).
    // Fix x0=0 and x1=0. The remaining x2 must be 1.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                               });
    prob.row_lower = {1.0};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // Verify the equality clique was detected.
    bool found_equality = false;
    for (Index i = 0; i < table.numCliques(); ++i) {
        if (table.clique(i).is_equality) {
            found_equality = true;
            break;
        }
    }
    CHECK(found_equality);

    // Fix x0=0, x1=0, x2 is free.
    std::vector<Real> lower = {0.0, 0.0, 0.0};
    std::vector<Real> upper = {0.0, 0.0, 1.0};

    std::vector<CliqueTable::BoundUpdate> updates;
    bool feasible = table.propagate(lower, upper, updates);
    CHECK(feasible);

    // x2 should be forced to 1.
    bool x2_forced = false;
    for (const auto& u : updates) {
        if (u.col == 2 && u.new_lower == 1.0) {
            x2_forced = true;
        }
    }
    CHECK(x2_forced);
}

TEST_CASE("CliqueTable: propagate infeasibility", "[clique_table]") {
    // 3 binary vars: x0+x1+x2 <= 1 (clique). Fix x0=1, x1=1.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 1;
    prob.matrix = SparseMatrix(1, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {0, 2, 1.0},
                               });
    prob.row_lower = {-kInf};
    prob.row_upper = {1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    // Fix x0=1 and x1=1 -- infeasible in any clique containing both.
    std::vector<Real> lower = {1.0, 1.0, 0.0};
    std::vector<Real> upper = {1.0, 1.0, 1.0};

    std::vector<CliqueTable::BoundUpdate> updates;
    bool feasible = table.propagate(lower, upper, updates);
    CHECK_FALSE(feasible);
}

TEST_CASE("CliqueTable: findObjectiveCliques", "[clique_table]") {
    // 4 binary vars with positive obj coefficients and mutual conflicts.
    // x0+x1 <= 1, x0+x2 <= 1, x1+x2 <= 1 (complete triangle).
    // x3 has positive obj but no conflicts with x0,x1,x2.
    LpProblem prob;
    prob.num_cols = 4;
    prob.num_rows = 3;
    prob.matrix = SparseMatrix(3, 4,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {1, 0, 1.0},
                                   {1, 2, 1.0},
                                   {2, 1, 1.0},
                                   {2, 2, 1.0},
                               });
    prob.row_lower = {-kInf, -kInf, -kInf};
    prob.row_upper = {1.0, 1.0, 1.0};
    prob.col_lower = {0.0, 0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {3.0, 2.0, 1.0, 0.5};
    prob.sense = Sense::Minimize;

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    auto obj_cliques = table.findObjectiveCliques(prob, graph);
    CHECK(!obj_cliques.empty());

    // The objective clique should contain a subset of {x0, x1, x2}
    // since they all mutually conflict and have positive obj coefficients.
    // x3 may or may not appear depending on its conflicts.
    for (const auto& clq : obj_cliques) {
        CHECK(clq.literals.size() >= 2);
    }
}

TEST_CASE("CliqueTable: cliquePartition", "[clique_table]") {
    // 5 binary vars: x0+x1+x2 <= 1, x2+x3+x4 <= 1.
    // Fractional LP: all at 0.4.
    auto prob = makeFiveBinarySetPacking();

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    std::vector<Real> primals = {0.4, 0.4, 0.4, 0.4, 0.4};
    auto partition = table.cliquePartition(primals, prob);

    // At least one partition element with >= 2 fractional variables.
    CHECK(!partition.empty());
    for (const auto& clq : partition) {
        CHECK(clq.literals.size() >= 2);
    }

    // Each variable should appear in at most one partition element.
    std::vector<int> counts(prob.num_cols, 0);
    for (const auto& clq : partition) {
        for (const auto& lit : clq.literals) {
            counts[lit.var]++;
        }
    }
    for (Index j = 0; j < prob.num_cols; ++j) {
        CHECK(counts[j] <= 1);
    }
}

TEST_CASE("CliqueTable: findSubstitutions", "[clique_table]") {
    // 2-clique equality: x0 + x1 = 1 => x1 = 1 - x0.
    LpProblem prob;
    prob.num_cols = 3;
    prob.num_rows = 2;
    prob.matrix = SparseMatrix(2, 3,
                               {
                                   {0, 0, 1.0},
                                   {0, 1, 1.0},
                                   {1, 1, 1.0},
                                   {1, 2, 1.0},
                               });
    prob.row_lower = {1.0, -kInf};
    prob.row_upper = {1.0, 1.0};
    prob.col_lower = {0.0, 0.0, 0.0};
    prob.col_upper = {1.0, 1.0, 1.0};
    prob.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    prob.obj = {0.0, 0.0, 0.0};

    ConflictGraph graph;
    graph.build(prob);

    CliqueTable table;
    table.build(prob, graph);

    auto subs = table.findSubstitutions(prob);
    CHECK(!subs.empty());

    // At least one substitution should involve x0 and x1
    // (the 2-clique equality pair).
    bool found = false;
    for (const auto& s : subs) {
        if ((s.eliminated == 1 && s.substitute == 0) || (s.eliminated == 0 && s.substitute == 1)) {
            found = true;
            // In a non-complemented 2-clique equality x0+x1=1,
            // the substitution should be x_eliminated = 1 - x_substitute,
            // so complement should be true.
            CHECK(s.complement);
        }
    }
    CHECK(found);
}

TEST_CASE("ConflictGraph: Integer [0, 1] columns count as binaries", "[clique_table]") {
    // MIPLIB declares 0/1 variables as MARKER INTORG integers with UP 1, which
    // the MPS reader types Integer, not Binary (issue #218).
    auto prob = makeFiveBinarySetPacking();
    for (auto& type : prob.col_type) {
        type = VarType::Integer;
    }

    ConflictGraph graph;
    graph.build(prob);
    CHECK(graph.numBinaries() == 5);
    // Every pair inside each of the two rows: 3 + 3.
    CHECK(graph.numEdges() == 6);
    CHECK(graph.conflicts({0, false}, {1, false}));
    CHECK(graph.conflicts({2, false}, {4, false}));
    CHECK_FALSE(graph.conflicts({0, false}, {3, false}));

    CliqueTable table;
    table.build(prob, graph);
    CHECK(table.numCliques() >= 2);
    const std::vector<Real> primals = {0.5, 0.5, 0.0, 0.5, 0.5};
    CHECK_FALSE(table.cliquePartition(primals, prob).empty());
}

TEST_CASE("ConflictGraph: a general integer column is not a binary", "[clique_table]") {
    // x2 ranges over {0, 1, 2}: the row still forbids x0 = x1 = 1, but x2
    // takes no part in the graph.
    auto prob = makeFiveBinarySetPacking();
    for (auto& type : prob.col_type) {
        type = VarType::Integer;
    }
    prob.col_upper[2] = 2.0;

    CHECK(isBinaryColumn(prob, 0));
    CHECK_FALSE(isBinaryColumn(prob, 2));

    ConflictGraph graph;
    graph.build(prob);
    CHECK(graph.numBinaries() == 4);
    CHECK_FALSE(graph.isBinary(2));
    CHECK(graph.conflicts({0, false}, {1, false}));
    CHECK(graph.conflicts({3, false}, {4, false}));
    CHECK(graph.numEdges() == 2);
}
