#include "../src/mip/node_cuts.h"
#include "../src/mip/slack_cuts.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "portable_random.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <memory>
#include <optional>
#include <random>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

constexpr Index kPeriods = 8;

/// Lot sizing: in each period, produce x_t <= capacity * y_t at a fixed cost,
/// or carry stock s_t over. Columns x, s, then the binaries y.
LpProblem lotSizing(std::mt19937& rng) {
    LpProblem lp;
    lp.num_cols = 3 * kPeriods;
    lp.num_rows = 2 * kPeriods;
    lp.obj.resize(lp.num_cols);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 100.0);
    lp.col_type.assign(lp.num_cols, VarType::Continuous);
    std::vector<Triplet> entries;
    for (Index t = 0; t < kPeriods; ++t) {
        const Index x = t;
        const Index s = kPeriods + t;
        const Index y = 2 * kPeriods + t;
        lp.obj[x] = test::drawInt(rng, 1, 4);
        lp.obj[s] = test::drawInt(rng, 1, 4);
        lp.obj[y] = test::drawInt(rng, 40, 160);
        lp.col_upper[y] = 1.0;
        lp.col_type[y] = VarType::Binary;
        // s_{t-1} + x_t - s_t = d_t.
        entries.push_back({t, x, 1.0});
        entries.push_back({t, s, -1.0});
        if (t > 0) {
            entries.push_back({t, s - 1, 1.0});
        }
        const Real d = test::drawInt(rng, 5, 30);
        lp.row_lower.push_back(d);
        lp.row_upper.push_back(d);
        entries.push_back({kPeriods + t, x, 1.0});
        entries.push_back({kPeriods + t, y, -static_cast<Real>(test::drawInt(rng, 35, 70))});
    }
    lp.row_lower.resize(lp.num_rows, -kInf);
    lp.row_upper.resize(lp.num_rows, 0.0);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    return lp;
}

/// The least value of `objective` over the model's integer points, with one LP
/// for each choice of the binaries.
std::optional<Real> minimumOver(const LpProblem& model, const std::vector<Real>& objective) {
    LpProblem relaxed = model;
    relaxed.obj = objective;
    std::ranges::fill(relaxed.col_type, VarType::Continuous);
    std::optional<Real> best;
    DualSimplexSolver lp;
    lp.setVerbose(false);
    for (unsigned code = 0; code < (1U << kPeriods); ++code) {
        for (Index t = 0; t < kPeriods; ++t) {
            const Real value = (code >> t) & 1U;
            relaxed.col_lower[2 * kPeriods + t] = value;
            relaxed.col_upper[2 * kPeriods + t] = value;
        }
        lp.load(relaxed);
        const LpResult result = lp.solve();
        if (result.status != Status::Optimal) {
            REQUIRE(result.status == Status::Infeasible);
            continue;
        }
        best = std::min(best.value_or(kInf), result.objective);
    }
    return best;
}

/// No integer point of the model violates the cut.
void checkValid(const LpProblem& model, const Cut& cut) {
    std::vector<Real> row(model.num_cols, 0.0);
    for (std::size_t k = 0; k < cut.indices.size(); ++k) {
        row[cut.indices[k]] = cut.values[k];
    }
    if (cut.lower > -kInf) {
        CHECK(minimumOver(model, row).value_or(kInf) >= cut.lower - 1e-5);
    }
    if (cut.upper < kInf) {
        for (Real& value : row) {
            value = -value;
        }
        CHECK(-minimumOver(model, row).value_or(kInf) <= cut.upper + 1e-5);
    }
}

struct Run {
    MipResult result;
    MipCutStats stats;
    std::vector<Cut> cuts;
};

Run solveWithNodeCuts(const LpProblem& model, Int threads = 1, bool old_tree_cuts = false,
                      bool tableau = false) {
    Run run;
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(threads);
    solver.setGapTolerance(0.0);
    // The columns stay the model's, and the root leaves the nodes work to do.
    solver.setPresolve(false);
    solver.setRootRestart(false);
    solver.setMaxCutRounds(1);
    solver.setPathCuts(false);
    solver.setRootHeuristicThresholds(0, 0);
    solver.setTreeCutsEnabled(old_tree_cuts);
    solver.setNodeCuts(true);
    solver.setNodeTableauCuts(tableau);
    solver.setNodeCutObserver([&](const Cut& cut) { run.cuts.push_back(cut); });
    solver.load(model);
    run.result = solver.solve();
    run.stats = solver.getCutStats();
    return run;
}

Cut upperCut(std::vector<Index> indices, std::vector<Real> values, Real upper) {
    Cut cut;
    cut.indices = std::move(indices);
    cut.values = std::move(values);
    cut.upper = upper;
    return cut;
}

}  // namespace

TEST_CASE("Node cuts: no integer point violates one, and the optimum is kept", "[nodecuts]") {
    const bool tableau = GENERATE(false, true);
    CAPTURE(tableau);
    std::mt19937 rng(4);  // 27 cuts added on macOS arm64, where 946 has 18.
    Int pooled = 0;
    Int added = 0;
    Int from_tableau = 0;
    for (Int k = 0; k < 20; ++k) {
        CAPTURE(k);
        const LpProblem model = lotSizing(rng);
        const std::optional<Real> optimum = minimumOver(model, model.obj);
        const Run run = solveWithNodeCuts(model, 1, false, tableau);
        if (!optimum) {
            CHECK(run.result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(run.result.status == Status::Optimal);
        CHECK_THAT(run.result.objective, WithinAbs(*optimum, 1e-4));
        CHECK_THAT(run.result.best_bound, WithinAbs(*optimum, 1e-4));
        CHECK(static_cast<Int>(run.cuts.size()) == run.stats.node_cuts_pooled);
        for (const Cut& cut : run.cuts) {
            CHECK(cut.isUnconditionalGlobal());
            checkValid(model, cut);
            from_tableau += cut.family == CutFamily::Tableau ? 1 : 0;
        }
        pooled += run.stats.node_cuts_pooled;
        added += run.stats.node_cuts_added;
    }
    CHECK(pooled > 20);
    CHECK(added > 10);
    if (tableau) {
        CHECK(from_tableau > 10);
    } else {
        CHECK(from_tableau == 0);
    }
}

TEST_CASE("Node cuts: none with more threads or with the old tree cuts", "[nodecuts]") {
    std::mt19937 rng(946);
    const LpProblem model = lotSizing(rng);
    const Real objective = solveWithNodeCuts(model).result.objective;
    for (const bool old_tree_cuts : {false, true}) {
        const Run run = solveWithNodeCuts(model, old_tree_cuts ? 1 : 2, old_tree_cuts);
        REQUIRE(run.result.status == Status::Optimal);
        CHECK_THAT(run.result.objective, WithinAbs(objective, 1e-4));
        // A build without oneTBB searches on one thread, with node cuts.
        const bool none = old_tree_cuts || MipSolver::searchThreads(2) > 1;
        CHECK((run.stats.node_cut_calls == 0) == none);
        CHECK(run.cuts.empty() == none);
    }
}

TEST_CASE("Node cuts: the rows added are at most the model's own", "[nodecuts]") {
    std::mt19937 rng(946);
    const LpProblem model = lotSizing(rng);
    NodeCutSeparator separator(model, VariableBoundStore{}, true, CutFamilyConfig{}, false, false,
                               Deadline{});
    CHECK(separator.withinWorkBudget());
    separator.countRows(model.num_rows - 1);
    CHECK_FALSE(separator.atRowLimit());
    separator.countRows(1);
    CHECK(separator.atRowLimit());
}

TEST_CASE("Node cuts: the pool keeps the tighter of two parallel cuts", "[nodecuts]") {
    const std::vector<Real> lower(2, 0.0);
    const std::vector<Real> upper(2, 1.0);
    SlackCutPool pool({upperCut({0, 1}, {1.0, 1.0}, 1.0)});
    CHECK_FALSE(pool.addNodeCut(upperCut({0, 1}, {2.0, 2.0}, 2.0)));  // The same cut.
    CHECK_FALSE(pool.addNodeCut(upperCut({0, 1}, {2.0, 2.0}, 3.0)));  // Weaker.
    CHECK(pool.size() == 1);
    CHECK(pool.addNodeCut(upperCut({0, 1}, {2.0, 2.0}, 1.0)));  // Tighter: replaces it.
    CHECK(pool.size() == 1);
    CHECK(pool.addNodeCut(upperCut({0}, {1.0}, 0.5)));  // Other columns.
    CHECK(pool.size() == 2);

    const std::vector<Real> x{0.0, 0.9};
    const auto cuts = pool.separate(x, lower, upper);
    REQUIRE(cuts.size() == 1);
    CHECK(cuts[0]->upper == 1.0);
    CHECK(cuts[0]->values[0] == 2.0);
    CHECK(pool.numNodeCutsTaken() == 0);  // It stands for the root cut.

    CHECK(pool.addNodeCut(upperCut({1}, {1.0}, 0.5)));
    CHECK(pool.separate(x, lower, upper).size() == 1);
    CHECK(pool.numNodeCutsTaken() == 1);
}

TEST_CASE("Node cuts: a tighter cut in place of a former row counts as new", "[nodecuts]") {
    const std::vector<Real> lower(1, 0.0);
    const std::vector<Real> upper(1, 1.0);
    const std::vector<Real> x{0.9};
    SlackCutPool pool;
    pool.takeBack(std::make_shared<const Cut>(upperCut({0}, {1.0}, 0.5)));
    CHECK(pool.addNodeCut(upperCut({0}, {1.0}, 0.4)));
    CHECK(pool.size() == 1);
    const auto cuts = pool.separate(x, lower, upper);
    REQUIRE(cuts.size() == 1);
    CHECK(cuts[0]->upper == 0.4);
    CHECK(pool.numNodeCutsTaken() == 1);
    CHECK(pool.numTakenAgain() == 0);
}

TEST_CASE("Node cuts: root cuts and former rows outlive the dropped node cuts", "[nodecuts]") {
    SlackCutPool pool({upperCut({0, 1}, {1.0, 1.0}, 1.0)});
    CHECK(pool.addNodeCut(upperCut({0, 1}, {2.0, 2.0}, 1.0)));  // Replaces the root cut.
    CHECK(pool.addNodeCut(upperCut({0}, {1.0}, 0.5)));
    pool.takeBack(std::make_shared<const Cut>(upperCut({1}, {1.0}, 0.5)));
    CHECK(pool.size() == 3);
    pool.dropNodeCuts();
    CHECK(pool.size() == 2);
}

TEST_CASE("Node cuts: a row taken back into the pool is the same cut again", "[nodecuts]") {
    const std::vector<Real> lower(1, 0.0);
    const std::vector<Real> upper(1, 1.0);
    const std::vector<Real> x{0.9};
    SlackCutPool pool;
    CHECK(pool.addNodeCut(upperCut({0}, {1.0}, 0.5)));
    const auto cuts = pool.separate(x, lower, upper);
    REQUIRE(cuts.size() == 1);
    CHECK(pool.empty());
    pool.takeBack(cuts[0]);
    const auto again = pool.separate(x, lower, upper);
    REQUIRE(again.size() == 1);
    CHECK(again[0] == cuts[0]);
    CHECK(pool.numNodeCutsTaken() == 0);
    CHECK(pool.numTakenAgain() == 1);
    pool.takeBack(cuts[0]);
    pool.remove(cuts[0].get());
    CHECK(pool.empty());
}
