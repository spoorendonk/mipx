#include "../src/mip/conflict_ray.h"
#include "mipx/bound_conflict.h"
#include "mipx/clique_propagation.h"
#include "mipx/domain.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <numeric>
#include <random>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

LpProblem binaryModel(Index cols) {
    LpProblem model;
    model.num_cols = cols;
    model.obj.assign(cols, 0.0);
    model.col_lower.assign(cols, 0.0);
    model.col_upper.assign(cols, 1.0);
    model.col_type.assign(cols, VarType::Binary);
    model.matrix = SparseMatrix(0, cols, {});
    return model;
}

void setRows(LpProblem& model, std::vector<Triplet> entries) {
    model.num_rows = static_cast<Index>(model.row_upper.size());
    model.matrix = SparseMatrix(model.num_rows, model.num_cols, std::move(entries));
}

/// Packing and partitioning rows of random columns.
LpProblem randomCliqueModel(std::mt19937& rng, Index cols) {
    LpProblem model = binaryModel(cols);
    std::vector<Triplet> entries;
    std::vector<Index> order(cols);
    std::ranges::iota(order, 0);
    for (Index i = 0; i < cols / 2; ++i) {
        std::ranges::shuffle(order, rng);
        const auto size = 2 + rng() % 4;
        for (std::size_t k = 0; k < size; ++k) {
            entries.push_back({i, order[k], 1.0});
        }
        model.row_lower.push_back(rng() % 2 == 0 ? 1.0 : -kInf);
        model.row_upper.push_back(1.0);
    }
    setRows(model, std::move(entries));
    return model;
}

CliqueTable tableOf(const LpProblem& model) {
    ConflictGraph graph;
    graph.build(model);
    CliqueTable table;
    table.build(model, graph);
    return table;
}

/// The cliques of a random model, and some x <= y. No row gives a clique with a
/// complemented literal, so those come from the graph.
CliqueTable randomTable(std::mt19937& rng, Index cols) {
    const auto model = randomCliqueModel(rng, cols);
    ConflictGraph graph;
    graph.build(model);
    for (int k = 0; k < 3; ++k) {
        const auto x = static_cast<Index>(rng() % cols);
        const auto y = static_cast<Index>(rng() % cols);
        if (x != y) {
            graph.addConflict({x, false}, {y, true});
        }
    }
    CliqueTable table;
    table.build(model, graph);
    return table;
}

/// The table's cliques as the only rows of the model.
LpProblem writtenOut(const CliqueTable& table, Index cols) {
    LpProblem model = binaryModel(cols);
    std::vector<Triplet> entries;
    for (Index i = 0; i < table.numCliques(); ++i) {
        const auto& clique = table.clique(i);
        Real rhs = 1.0;
        for (const auto& literal : clique.literals) {
            entries.push_back({i, literal.var, literal.complemented ? -1.0 : 1.0});
            rhs -= literal.complemented ? 1.0 : 0.0;
        }
        model.row_lower.push_back(clique.is_equality ? rhs : -kInf);
        model.row_upper.push_back(rhs);
    }
    setRows(model, std::move(entries));
    return model;
}

/// A table with the one clique x0 + ... + x(n-1) = 1, or <= 1.
CliqueTable singleClique(Index cols, bool equality) {
    LpProblem model = binaryModel(cols);
    std::vector<Triplet> entries;
    for (Index j = 0; j < cols; ++j) {
        entries.push_back({0, j, 1.0});
    }
    model.row_lower = {equality ? 1.0 : -kInf};
    model.row_upper = {1.0};
    setRows(model, std::move(entries));
    auto table = tableOf(model);
    REQUIRE(table.numCliques() == 1);
    return table;
}

}  // namespace

TEST_CASE("CliquePropagation fixes what the cliques written out as rows fix", "[mip][clique]") {
    std::mt19937 rng(1065);
    constexpr Index cols = 14;
    int infeasible = 0;
    int by_equality = 0;
    int complemented = 0;
    for (int trial = 0; trial < 400; ++trial) {
        CAPTURE(trial);
        const auto table = randomTable(rng, cols);
        const auto rows = writtenOut(table, cols);
        for (Index i = 0; i < table.numCliques(); ++i) {
            complemented += std::ranges::any_of(table.clique(i).literals, &Literal::complemented);
        }
        DomainPropagator reference;
        reference.load(rows);
        auto lower = rows.col_lower;
        auto upper = rows.col_upper;
        std::vector<Index> touched;
        CliquePropagation cliques;
        cliques.reset(table, cols);
        // Fix a free column at a time, as a node's steps do.
        for (int step = 0; step < 6; ++step) {
            const auto col = static_cast<Index>(rng() % cols);
            if (lower[col] == upper[col]) {
                continue;
            }
            const Real value = rng() % 3 == 0 ? 1.0 : 0.0;
            lower[col] = upper[col] = value;
            touched.push_back(col);
            reference.setBound(col, value, value);
            const bool feasible = cliques.propagate(table, lower, upper, touched);
            REQUIRE(feasible == reference.propagate());
            for (const auto& fixing : cliques.fixings()) {
                by_equality += fixing.one < 0;
            }
            if (!feasible) {
                ++infeasible;
                break;
            }
            for (Index j = 0; j < cols; ++j) {
                CAPTURE(j);
                REQUIRE(lower[j] == reference.getLower(j));
                REQUIRE(upper[j] == reference.getUpper(j));
            }
        }
    }
    CHECK(infeasible > 10);
    CHECK(by_equality > 10);
    CHECK(complemented > 10);
}

TEST_CASE("CliquePropagation reads only the cliques of new columns", "[mip][clique]") {
    constexpr Index cols = 200;
    const auto table = singleClique(cols, true);
    auto model = binaryModel(cols);
    auto& lower = model.col_lower;
    auto& upper = model.col_upper;
    std::vector<Index> touched;
    CliquePropagation cliques;
    cliques.reset(table, cols);
    REQUIRE(cliques.propagate(table, lower, upper, touched));
    CHECK(cliques.literalsRead() == 0);

    // One literal after the other becomes zero: all scans together read each
    // literal once, plus the two watched ones each time.
    std::int64_t read = 0;
    for (Index j = 0; j + 1 < cols; ++j) {
        upper[j] = 0.0;
        touched.push_back(j);
        REQUIRE(cliques.propagate(table, lower, upper, touched));
        read += cliques.literalsRead();
    }
    CHECK(lower[cols - 1] == 1.0);
    CHECK(read <= 5 * cols);
    REQUIRE(cliques.propagate(table, lower, upper, touched));
    CHECK(cliques.literalsRead() == 0);

    // The next node starts over.
    lower.assign(cols, 0.0);
    upper.assign(cols, 1.0);
    lower[3] = 1.0;
    touched = {3};
    cliques.reset(table, cols);
    REQUIRE(cliques.propagate(table, lower, upper, touched));
    CHECK(cliques.fixings().size() == static_cast<std::size_t>(cols - 1));
    CHECK(cliques.literalsRead() <= 4 * cols);
}

TEST_CASE("Incremental cliques in DomainPropagator fix what the whole table does",
          "[domain][clique]") {
    std::mt19937 rng(65);
    constexpr Index cols = 14;
    int popped_after_fixings = 0;
    for (int trial = 0; trial < 300; ++trial) {
        CAPTURE(trial);
        const auto table = randomTable(rng, cols);
        auto empty = binaryModel(cols);
        // Some columns are fixed before the load.
        if (trial % 3 == 0) {
            empty.col_lower[rng() % cols] = 1.0;
        }
        DomainPropagator reference;
        reference.load(empty);
        reference.setCliqueTable(&table);
        DomainPropagator incremental;
        incremental.load(empty, true);
        incremental.setCliqueTable(&table);
        incremental.setIncrementalCliques(true);
        const auto fixRandom = [&] {
            const auto col = static_cast<Index>(rng() % cols);
            const Real value = rng() % 3 == 0 ? 1.0 : 0.0;
            if (incremental.getLower(col) != incremental.getUpper(col)) {
                incremental.setBound(col, value, value);
                reference.setBound(col, value, value);
            }
        };
        // Without rows to wake, the reference scans the table once a call.
        const auto propagateReference = [&] {
            for (;;) {
                const auto before = reference.numCliqueTightenings();
                if (!reference.propagate()) {
                    return false;
                }
                if (reference.numCliqueTightenings() == before) {
                    return true;
                }
            }
        };
        const auto propagateBoth = [&] {
            const bool feasible = incremental.propagate();
            REQUIRE(feasible == propagateReference());
            for (Index j = 0; feasible && j < cols; ++j) {
                CAPTURE(j);
                REQUIRE(incremental.getLower(j) == reference.getLower(j));
                REQUIRE(incremental.getUpper(j) == reference.getUpper(j));
            }
            return feasible;
        };
        // The first change is propagated only after the push, so the pop takes
        // back its fixings and not the change.
        fixRandom();
        for (int round = 0; round < 2; ++round) {
            incremental.pushCheckpoint();
            reference.pushCheckpoint();
            fixRandom();
            propagateBoth();
            popped_after_fixings += incremental.numCliqueTightenings() > 0;
            incremental.popCheckpoint();
            reference.popCheckpoint();
        }
        propagateBoth();
    }
    CHECK(popped_after_fixings > 100);
}

TEST_CASE("Conflicts resolve clique fixings to the path", "[mip][conflicts][clique]") {
    // x0 + x1 + x2 = 1 and x2 + x3 <= 1. The path x0 = x1 = 0 gives x2 = 1 and
    // then x3 = 0; x4 is on the path without a part in it.
    auto model = binaryModel(5);
    model.row_lower = {1.0, -kInf};
    model.row_upper = {1.0, 1.0};
    setRows(model, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {1, 2, 1.0}, {1, 3, 1.0}});
    const auto table = tableOf(model);
    const std::vector<BranchDecision> path{
        {0, 0.0, true, 1}, {4, 1.0, false, 2}, {1, 0.0, true, 3}};
    auto lower = model.col_lower;
    auto upper = model.col_upper;
    upper[0] = upper[1] = 0.0;
    lower[4] = 1.0;
    std::vector<Index> touched{0, 4, 1};
    CliquePropagation cliques;
    cliques.reset(table, model.num_cols);
    REQUIRE(cliques.propagate(table, lower, upper, touched));
    REQUIRE(lower[2] == 1.0);
    REQUIRE(upper[3] == 0.0);
    ClauseBoundTrail trail;
    for (const auto& fixing : cliques.fixings()) {
        trail.record(table, fixing);
    }

    SECTION("through the ray of a row that needs x3") {
        // -x3 <= -1.
        auto rows = model;
        rows.row_lower = {-kInf};
        rows.row_upper = {-1.0};
        setRows(rows, {{0, 3, -1.0}});
        const std::array<Real, 1> ray{1.0};
        auto literals = path;
        REQUIRE(shortenConflictWithClauseBounds(rows, ray, {}, model.col_lower, model.col_upper,
                                                trail, literals));
        REQUIRE(literals.size() == 2);
        CHECK(literals[0].variable == 0);
        CHECK(literals[0].level == 1);
        CHECK(literals[1].variable == 1);
        CHECK(literals[1].is_upper);
        CHECK(literals[1].level == 3);

        // x1 = 0 is not from the path: keep the path.
        literals = {path[0], path[1]};
        CHECK_FALSE(shortenConflictWithClauseBounds(rows, ray, {}, model.col_lower, model.col_upper,
                                                    trail, literals));
        CHECK(literals.size() == 2);
    }
    SECTION("as reasons in a propagator") {
        DomainPropagator dp;
        dp.load(model, true);
        for (const auto& decision : path) {
            dp.setBranchBound(decision.variable, decision.is_upper, decision.bound, decision.level);
        }
        explainClauseBounds(trail, dp);
        const auto& reasons = *dp.boundReasons();
        const auto& x3 = reasons.reason(reasons.current(3, true));
        CHECK(x3.source == BoundReasonSource::Clique);
        CHECK(x3.level == 3);
        CHECK_FALSE(x3.scope.node_local);
        REQUIRE(std::ranges::distance(x3.supports.ids()) == 1);
        const auto& x2 = reasons.reason(*x3.supports.ids().begin());
        CHECK(x2.endpoint.col == 2);
        CHECK(std::ranges::distance(x2.supports.ids()) == 2);
    }
    SECTION("from a clique's own conflict") {
        // x3 = 1 as well: x2 and x3 are both one.
        lower = model.col_lower;
        upper = model.col_upper;
        upper[0] = upper[1] = 0.0;
        lower[3] = lower[4] = 1.0;
        // Not a copy with a push_back: GCC 15 warns of its bounds, falsely.
        std::vector<BranchDecision> longer{path[0], path[1], path[2], {3, 1.0, false, 4}};
        touched = {3, 4, 1, 0};
        cliques.reset(table, model.num_cols);
        REQUIRE_FALSE(cliques.propagate(table, lower, upper, touched));
        ClauseBoundTrail before;
        for (const auto& fixing : cliques.fixings()) {
            before.record(table, fixing);
        }
        std::vector<BranchDecision> premises;
        CliquePropagation::appendPremises(table, cliques.conflict(), premises);
        REQUIRE(
            resolveThroughClauseBounds(premises, model.col_lower, model.col_upper, before, longer));
        REQUIRE(longer.size() == 3);
        CHECK(longer[0].variable == 0);
        CHECK(longer[1].variable == 1);
        CHECK(longer[2].variable == 3);
    }
}

TEST_CASE("MipSolver keeps the optimum with cliques propagated at every node", "[mip][clique]") {
    std::mt19937 rng(8);
    std::uint64_t fixings = 0;
    std::uint64_t cutoffs = 0;
    std::uint64_t explained = 0;
    for (int trial = 0; trial < 60; ++trial) {
        CAPTURE(trial);
        constexpr Index cols = 24;
        auto model = randomCliqueModel(rng, cols);
        // Two knapsacks, so that the relaxation is not integral.
        std::vector<Triplet> entries;
        for (Index i = 0; i < model.num_rows; ++i) {
            const auto row = model.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                entries.push_back({i, row.indices[k], row.values[k]});
            }
        }
        for (Index i = 0; i < 2; ++i) {
            for (Index j = 0; j < cols; ++j) {
                entries.push_back({model.num_rows + i, j, static_cast<Real>(5 + rng() % 23)});
            }
            model.row_lower.push_back(-kInf);
            model.row_upper.push_back(71.0);
        }
        setRows(model, std::move(entries));
        for (Real& cost : model.obj) {
            cost = -static_cast<Real>(10 + rng() % 17);
        }

        const auto solve = [&](bool enabled, bool inherit, Int threads, bool bounds = false) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.setCutsEnabled(false);
            // They refute a side before it is a node.
            solver.setStrongBranchingEnabled(false);
            solver.setProbingEnabled(false);
            solver.setInheritBoundsEnabled(inherit);
            solver.setNumThreads(threads);
            solver.setNodeCliquePropagation(enabled);
            // Its clauses set bounds that a clique's conflict may rest on.
            solver.setBoundConflictLearningEnabled(bounds);
            solver.load(model);
            const auto result = solver.solve();
            const auto stats = solver.getCliqueStats();
            if (enabled) {
                fixings += stats.entry_fixings;
                cutoffs += stats.entry_cutoffs;
                explained += stats.entry_cutoffs_explained;
            } else {
                CHECK(stats.entry_fixings == 0);
                CHECK(stats.entry_literals_read == 0);
            }
            return result;
        };
        const auto off = solve(false, true, 1);
        for (const auto& on : {solve(true, true, 1), solve(true, false, 1), solve(true, true, 2),
                               solve(true, true, 1, true)}) {
            REQUIRE(on.status == off.status);
            if (off.status == Status::Optimal) {
                CHECK_THAT(on.objective, WithinAbs(off.objective, 1e-6));
            }
        }
    }
    CAPTURE(fixings, cutoffs, explained);
    CHECK(fixings > 0);
    CHECK(cutoffs > 0);
    CHECK(explained > 0);
}
