#include "mipx/bound_conflict.h"
#include "mipx/domain.h"
#include "mipx/mip_solver.h"
#include "mipx/objective_propagator.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

/// min obj^T x over a box, with no rows unless the caller adds them.
LpProblem makeObjectiveProblem(std::vector<Real> obj, std::vector<VarType> col_type,
                               std::vector<Real> col_lower, std::vector<Real> col_upper) {
    LpProblem prob;
    prob.num_cols = static_cast<Index>(obj.size());
    prob.num_rows = 0;
    prob.sense = Sense::Minimize;
    prob.obj = std::move(obj);
    prob.col_type = std::move(col_type);
    prob.col_lower = std::move(col_lower);
    prob.col_upper = std::move(col_upper);
    prob.matrix = SparseMatrix(0, prob.num_cols, {});
    return prob;
}

/// min 10x + y, x and y binary.
LpProblem tenXPlusY() {
    return makeObjectiveProblem({10.0, 1.0}, {VarType::Binary, VarType::Binary}, {0.0, 0.0},
                                {1.0, 1.0});
}

/// A bounded general-integer knapsack (the reduced-cost fixing test model)
/// that branches a few dozen times with root cuts off.
LpProblem integerKnapsack() {
    constexpr Index n = 10;
    LpProblem lp;
    lp.name = "objprop_knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj = {-15.0, -14.0, -17.0, -17.0, -2.0, -17.0, -14.0, -8.0, -14.0, -13.0};
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 5.0);
    lp.col_type.assign(n, VarType::Integer);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {82.0};
    const Real w[n] = {5.0, 5.0, 4.0, 9.0, 7.0, 5.0, 3.0, 5.0, 3.0, 1.0};
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, w[j]});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("ObjectivePropagator: the objective row alone forces a bound", "[objprop]") {
    const LpProblem lp = tenXPlusY();
    // 10x + y <= 5 leaves room for x = 0.5 at most, so x = 0 once rounded.
    ObjectivePropagator objective;
    objective.load(lp);
    std::vector<ObjectivePropagator::BoundUpdate> updates;
    REQUIRE(objective.propagate(5.0, lp.col_lower, lp.col_upper, updates));
    REQUIRE(updates.size() == 1);
    CHECK(updates[0].col == 0);
    CHECK(updates[0].new_lower == 0.0);
    CHECK(updates[0].new_upper == 0.0);

    SECTION("through DomainPropagator, and not without the objective attached") {
        DomainPropagator with;
        with.load(lp);
        with.setObjectiveCutoff(&objective, 5.0);
        REQUIRE(with.propagate());
        CHECK(with.getUpper(0) == 0.0);
        CHECK(with.getUpper(1) == 1.0);
        CHECK(with.numObjectiveTightenings() == 1);

        DomainPropagator without;
        without.load(lp);
        REQUIRE(without.propagate());
        CHECK(without.getUpper(0) == 1.0);
    }
}

TEST_CASE("ObjectivePropagator: min activity at the cutoff is infeasible", "[objprop]") {
    LpProblem lp = tenXPlusY();
    lp.col_lower[0] = 1.0;  // min activity 10
    ObjectivePropagator objective;
    objective.load(lp);
    std::vector<ObjectivePropagator::BoundUpdate> updates;
    CHECK_FALSE(objective.propagate(10.0, lp.col_lower, lp.col_upper, updates));
    CHECK(updates.empty());
    CHECK_FALSE(objective.propagate(9.0, lp.col_lower, lp.col_upper, updates));
    // Just above: still feasible, y is forced to 0 instead.
    REQUIRE(objective.propagate(10.5, lp.col_lower, lp.col_upper, updates));
    REQUIRE(updates.size() == 1);
    CHECK(updates[0].col == 1);
    CHECK(updates[0].new_upper == 0.0);

    DomainPropagator dp;
    dp.load(lp);
    dp.setObjectiveCutoff(&objective, 10.0);
    CHECK_FALSE(dp.propagate());
    CHECK(dp.objectiveInfeasible());
    CHECK(dp.numObjectiveTightenings() == 0);
}

TEST_CASE("ObjectivePropagator: offset and negative coefficients", "[objprop]") {
    // min 3 - 10x + y + 2z, z continuous in [0, 4].
    LpProblem lp = makeObjectiveProblem({-10.0, 1.0, 2.0},
                                        {VarType::Integer, VarType::Binary, VarType::Continuous},
                                        {0.0, 0.0, 0.0}, {2.0, 1.0, 4.0});
    lp.obj_offset = 3.0;
    ObjectivePropagator objective;
    objective.load(lp);
    std::vector<ObjectivePropagator::BoundUpdate> updates;
    // -10x + y + 2z <= -12: x >= 1.2 -> 2, and with x at most 2 the residual
    // is -20, leaving y + 2z <= 8: z stays at 4, y at 1.
    REQUIRE(objective.propagate(-9.0, lp.col_lower, lp.col_upper, updates));
    REQUIRE(updates.size() == 1);
    CHECK(updates[0].col == 0);
    CHECK(updates[0].new_lower == 2.0);
    CHECK(updates[0].new_upper == 2.0);

    // With x fixed at 2, cutoff -14 leaves y + 2z <= 3: z <= 1.5, y untouched.
    std::vector<Real> lower = {2.0, 0.0, 0.0};
    std::vector<Real> upper = {2.0, 1.0, 4.0};
    REQUIRE(objective.propagate(-14.0, lower, upper, updates));
    REQUIRE(updates.size() == 1);
    CHECK(updates[0].col == 2);
    CHECK_THAT(updates[0].new_upper, WithinAbs(1.5, 1e-12));
}

TEST_CASE("ObjectivePropagator: an infinite contribution limits what is tightened", "[objprop]") {
    // min x + y, y free below: only y is bounded by the row, x gets nothing.
    LpProblem lp = makeObjectiveProblem({1.0, 1.0}, {VarType::Continuous, VarType::Continuous},
                                        {0.0, -kInf}, {4.0, kInf});
    ObjectivePropagator objective;
    objective.load(lp);
    std::vector<ObjectivePropagator::BoundUpdate> updates;
    REQUIRE(objective.propagate(3.0, lp.col_lower, lp.col_upper, updates));
    REQUIRE(updates.size() == 1);
    CHECK(updates[0].col == 1);
    CHECK_THAT(updates[0].new_upper, WithinAbs(3.0, 1e-12));
    // No cutoff, nothing to do.
    REQUIRE(objective.propagate(kInf, lp.col_lower, lp.col_upper, updates));
    CHECK(updates.empty());
}

TEST_CASE("ObjectivePropagator: tightenings feed back into the rows", "[objprop]") {
    // min 10x + y + 0z with x + z >= 1: the cutoff forces x = 0, the row then z = 1.
    LpProblem lp =
        makeObjectiveProblem({10.0, 1.0, 0.0}, {VarType::Binary, VarType::Binary, VarType::Binary},
                             {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
    lp.num_rows = 1;
    lp.row_lower = {1.0};
    lp.row_upper = {kInf};
    lp.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 2, 1.0}});
    ObjectivePropagator objective;
    objective.load(lp);
    DomainPropagator dp;
    dp.load(lp);
    dp.setObjectiveCutoff(&objective, 5.0);
    REQUIRE(dp.propagate());
    CHECK(dp.getUpper(0) == 0.0);
    CHECK(dp.getLower(2) == 1.0);
}

TEST_CASE("ObjectiveCutoffBounds: a conflict through them holds under their cutoff",
          "[objprop][conflicts]") {
    // min 10x, b <= x: at cutoff 5, x <= 0.5 rules out b = 1.
    constexpr Index x = 0, b = 1;
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {10.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Binary};
    lp.num_rows = 1;
    lp.row_lower = {0.0};
    lp.row_upper = {kInf};
    lp.matrix = SparseMatrix(1, 2, {{0, x, 1.0}, {0, b, -1.0}});
    ObjectivePropagator objective;
    objective.load(lp);
    ObjectiveCutoffBounds bounds;
    bounds.load(lp, &objective, nullptr, nullptr);
    REQUIRE(bounds.refresh(5.0));

    // The node box takes x's bound from them. Without the explanation that
    // bound counts as local to the node.
    const std::vector<BranchDecision> path{{b, 1.0, false, 1}};
    const std::vector<Real> lower{0.0, 1.0};
    const std::vector<Real> upper{0.5, 1.0};
    for (const bool explained : {false, true}) {
        CAPTURE(explained);
        DomainPropagator dp;
        dp.load(lp, true);
        dp.setReasonLevel(1);
        if (explained) {
            bounds.explain(dp, lower, upper);
        }
        for (const Index j : {x, b}) {
            dp.setBound(j, lower[j], upper[j], path);
        }
        REQUIRE_FALSE(dp.propagate());
        const auto learned = analyzeBoundConflict(*dp.boundReasons());
        REQUIRE(learned.has_value() == explained);
        if (learned) {
            REQUIRE(learned->literals.size() == 1);
            CHECK(learned->literals.front().variable == b);
            CHECK(learned->literals.front().bound == 1.0);
            CHECK_FALSE(learned->literals.front().is_upper);
            CHECK(learned->scope.cutoff == 5.0);
            CHECK_FALSE(learned->scope.node_local);
        }
    }

    // A box set before the bounds were refreshed keeps its own.
    DomainPropagator dp;
    dp.load(lp, true);
    bounds.explain(dp, lp.col_lower, lp.col_upper);
    CHECK(dp.getUpper(x) == 1.0);
}

TEST_CASE("ObjectiveCutoffBounds: re-propagates only on a lower cutoff", "[objprop]") {
    const LpProblem lp = tenXPlusY();
    ObjectivePropagator objective;
    objective.load(lp);
    ObjectiveCutoffBounds bounds;
    bounds.load(lp, &objective, nullptr, nullptr);

    std::vector<Real> lower = lp.col_lower;
    std::vector<Real> upper = lp.col_upper;
    std::vector<Index> tightened;
    REQUIRE(bounds.enforce(lower, upper, tightened));
    CHECK(tightened.empty());

    CHECK_FALSE(bounds.refresh(kInf));
    CHECK(bounds.refresh(20.0));
    CHECK(bounds.numTightenings() == 0);
    CHECK_FALSE(bounds.refresh(20.0));
    CHECK(bounds.refresh(5.0));
    CHECK(bounds.numTightenings() == 1);
    CHECK_FALSE(bounds.refresh(7.0));

    Real cutoff = kInf;
    REQUIRE(bounds.enforce(lower, upper, tightened, &cutoff));
    REQUIRE(tightened.size() == 1);
    CHECK(tightened[0] == 0);
    CHECK(upper[0] == 0.0);
    CHECK(cutoff == 5.0);  // not the 7.0 asked for last

    // At or below the best the root can reach, nothing improves on it.
    CHECK(bounds.refresh(0.0));
    lower = lp.col_lower;
    upper = lp.col_upper;
    tightened.clear();
    CHECK_FALSE(bounds.enforce(lower, upper, tightened));
}

TEST_CASE("MipSolver: objective propagation tightens and keeps the optimum", "[mip][objprop]") {
    const LpProblem lp = integerKnapsack();

    MipSolver off;
    off.setVerbose(false);
    off.setNumThreads(1);
    off.setGapTolerance(0.0);
    off.setCutsEnabled(false);
    off.setRootRestart(false);                 // It closes the model without a tree.
    off.setNodePropagationLoopEnabled(false);  // It propagates the cutoff itself.
    off.setObjectivePropagationEnabled(false);
    off.load(lp);
    const auto off_result = off.solve();
    REQUIRE(off_result.status == Status::Optimal);
    const ObjPropStats off_stats = off.getObjPropStats();
    CHECK(off_stats.node_tightenings == 0);
    CHECK(off_stats.repropagations == 0);

    MipSolver on;
    on.setVerbose(false);
    on.setNumThreads(1);
    on.setGapTolerance(0.0);
    on.setCutsEnabled(false);
    on.setRootRestart(false);  // It closes the model without a tree.
    on.setNodePropagationLoopEnabled(false);
    on.setObjectivePropagationEnabled(true);
    on.load(lp);
    const auto on_result = on.solve();
    REQUIRE(on_result.status == Status::Optimal);
    CHECK_THAT(on_result.objective, WithinAbs(off_result.objective, 1e-6));
    const ObjPropStats stats = on.getObjPropStats();
    CHECK(stats.repropagations > 0);
    CHECK(stats.node_tightenings > 0);
    CHECK(stats.global_tightenings > 0);

    // On by default (#233): a solver left at its default runs as `on` does.
    MipSolver by_default;
    by_default.setVerbose(false);
    by_default.setNumThreads(1);
    by_default.setGapTolerance(0.0);
    by_default.setCutsEnabled(false);
    by_default.setRootRestart(false);
    by_default.setNodePropagationLoopEnabled(false);
    by_default.load(lp);
    const auto default_result = by_default.solve();
    REQUIRE(default_result.status == Status::Optimal);
    CHECK_THAT(default_result.objective, WithinAbs(off_result.objective, 1e-6));
    const ObjPropStats default_stats = by_default.getObjPropStats();
    CHECK(default_stats.repropagations == stats.repropagations);
    CHECK(default_stats.node_tightenings == stats.node_tightenings);
    CHECK(default_stats.global_tightenings == stats.global_tightenings);

    // With more threads it is on by default too (#770), and an explicit off holds.
    for (const bool opt_out : {false, true}) {
        MipSolver threaded;
        threaded.setVerbose(false);
        threaded.setNumThreads(2);
        threaded.setGapTolerance(0.0);
        threaded.setCutsEnabled(false);
        threaded.setRootRestart(false);
        if (opt_out) {
            threaded.setObjectivePropagationEnabled(false);
        }
        threaded.load(lp);
        const auto threaded_result = threaded.solve();
        REQUIRE(threaded_result.status == Status::Optimal);
        CHECK_THAT(threaded_result.objective, WithinAbs(off_result.objective, 1e-6));
        CHECK((threaded.getObjPropStats().repropagations > 0) == !opt_out);
    }
}

// Review of #117: root propagation can leave a continuous column crossed by
// less than its tolerance. The global cutoff bounds replayed that crossing on
// every node and pruned the whole tree, so a worse incumbent came back as
// optimal. Three continuous columns tied by equality rows with non-round
// coefficients, next to the integer knapsack, cross like that now and then.
TEST_CASE("ObjectiveCutoffBounds: a column pinned within tolerance prunes nothing",
          "[mip][objprop]") {
    // Three continuous columns linked by equalities: the first fixed, the
    // other two pinned within kTol of the point the rows force. Before #236
    // the propagator crossed such columns by a few 1e-12 (the #234 case);
    // until #911 its creep through the equality chain pinned them itself,
    // and the test searched for models where it did. A continuous bound now
    // needs a 30% shrink, so the model pins them. The cutoff bounds and the
    // solver must still lose nothing on such a domain.
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> coef(-50.0, 50.0);
    constexpr Real kPin = 0.5 * DomainPropagator::kTol;
    for (int t = 0; t < 3; ++t) {
        const double xs[3] = {coef(rng), coef(rng), coef(rng)};
        LpProblem lp = integerKnapsack();
        const Index n = lp.num_cols;
        std::vector<Triplet> trips;
        std::vector<Real> rhs;
        for (Index i = 0; i < 3; ++i) {
            Real sum = 0.0;
            for (Index j = 0; j < 3; ++j) {
                if (j == i) {
                    continue;
                }
                const Real a = coef(rng) / 7.0;
                trips.push_back({i, n + j, a});
                sum += a * xs[j];
            }
            rhs.push_back(sum);
        }
        for (Index j = 0; j < n; ++j) {
            trips.push_back({3, j, lp.matrix.row(0).values[j]});
        }
        lp.num_cols = n + 3;
        lp.num_rows = 4;
        lp.obj.insert(lp.obj.end(), 3, 0.0);
        lp.col_lower.insert(lp.col_lower.end(), {xs[0], xs[1], xs[2]});
        lp.col_upper.insert(lp.col_upper.end(), {xs[0], xs[1] + kPin, xs[2] + kPin});
        lp.col_type.insert(lp.col_type.end(), 3, VarType::Continuous);
        lp.row_lower = {rhs[0], rhs[1], rhs[2], -kInf};
        lp.row_upper = {rhs[0], rhs[1], rhs[2], lp.row_upper[0]};
        lp.matrix = SparseMatrix(4, lp.num_cols, std::move(trips));

        INFO("model t=" << t);
        DomainPropagator dp;
        dp.load(lp);
        REQUIRE(dp.propagate());

        ObjectivePropagator objective;
        objective.load(lp);
        ObjectiveCutoffBounds bounds;
        bounds.load(lp, &objective, nullptr, nullptr);
        REQUIRE(bounds.refresh(1e9));
        std::vector<Real> lower = lp.col_lower;
        std::vector<Real> upper = lp.col_upper;
        std::vector<Index> tightened;
        CHECK(bounds.enforce(lower, upper, tightened));

        Real objectives[2] = {0.0, 0.0};
        for (int on = 0; on < 2; ++on) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setNumThreads(1);
            solver.setGapTolerance(0.0);
            solver.setCutsEnabled(false);
            solver.setPresolve(false);
            solver.setObjectivePropagationEnabled(on == 1);
            solver.load(lp);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            objectives[on] = result.objective;
            if (on == 1) {
                // The tree ran past an incumbent, so the bounds were replayed.
                CHECK(solver.getObjPropStats().repropagations > 0);
                CHECK(result.nodes > 1);
            }
        }
        CHECK_THAT(objectives[1], WithinAbs(objectives[0], 1e-6));
    }
}

TEST_CASE("ObjectiveCutoffBounds: a node crossed within kCrossTol keeps its swapped interval",
          "[mip][objprop]") {
    // The #234 crossing, built directly: the cutoff bounds put x >= 3 and the
    // node has x <= 3 - d. Within the tolerance the swapped interval stays;
    // past it the node is pruned.
    const LpProblem lp = makeObjectiveProblem({-1.0}, {VarType::Continuous}, {0.0}, {10.0});
    ObjectivePropagator objective;
    objective.load(lp);
    ObjectiveCutoffBounds bounds;
    bounds.load(lp, &objective, nullptr, nullptr);
    REQUIRE(bounds.refresh(-3.0));
    for (const Real d : {1e-12, 1e-9, 1e-6}) {
        INFO("node upper bound 3 - " << d);
        std::vector<Real> lower = {0.0};
        std::vector<Real> upper = {3.0 - d};
        std::vector<Index> tightened;
        const bool kept = bounds.enforce(lower, upper, tightened);
        CHECK(kept == (d < 1e-8));
        if (kept) {
            CHECK(lower[0] <= upper[0]);
            CHECK_THAT(lower[0], WithinAbs(3.0 - d, 1e-15));
            CHECK_THAT(upper[0], WithinAbs(3.0, 1e-15));
        }
    }
}
