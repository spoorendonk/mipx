#include "logged_output.h"
#include "mipx/branching.h"
#include "mipx/dual_simplex.h"
#include "mipx/mip_solver.h"
#include "mipx/symmetry.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

using namespace mipx;

TEST_CASE("MostFractional selects variable closest to 0.5", "[branching]") {
    // x0 = 1.1 (frac 0.1), x1 = 2.5 (frac 0.5), x2 = 3.3 (frac 0.3)
    std::vector<Real> vals = {1.1, 2.5, 3.3};
    std::vector<VarType> types = {VarType::Integer, VarType::Integer, VarType::Integer};
    std::vector<Real> lb = {0, 0, 0};
    std::vector<Real> ub = {10, 10, 10};

    MostFractionalBranching rule;
    Index selected = rule.select(vals, types, lb, ub);
    REQUIRE(selected == 1);
}

TEST_CASE("FirstFractional selects first fractional variable", "[branching]") {
    // x0 integral, x1 fractional, x2 fractional
    std::vector<Real> vals = {2.0, 1.7, 3.3};
    std::vector<VarType> types = {VarType::Integer, VarType::Integer, VarType::Integer};
    std::vector<Real> lb = {0, 0, 0};
    std::vector<Real> ub = {10, 10, 10};

    FirstFractionalBranching rule;
    Index selected = rule.select(vals, types, lb, ub);
    REQUIRE(selected == 1);
}

TEST_CASE("All integral returns -1", "[branching]") {
    std::vector<Real> vals = {1.0, 2.0, 3.0};
    std::vector<VarType> types = {VarType::Integer, VarType::Integer, VarType::Integer};
    std::vector<Real> lb = {0, 0, 0};
    std::vector<Real> ub = {10, 10, 10};

    MostFractionalBranching mf;
    REQUIRE(mf.select(vals, types, lb, ub) == -1);

    FirstFractionalBranching ff;
    REQUIRE(ff.select(vals, types, lb, ub) == -1);
}

TEST_CASE("Continuous variables are skipped", "[branching]") {
    // x0 continuous fractional, x1 integer fractional
    std::vector<Real> vals = {1.5, 2.5};
    std::vector<VarType> types = {VarType::Continuous, VarType::Integer};
    std::vector<Real> lb = {0, 0};
    std::vector<Real> ub = {10, 10};

    FirstFractionalBranching rule;
    REQUIRE(rule.select(vals, types, lb, ub) == 1);
}

TEST_CASE("Binary variables handled correctly", "[branching]") {
    // x0 = 0.3 binary, x1 = 0.7 binary
    std::vector<Real> vals = {0.3, 0.7};
    std::vector<VarType> types = {VarType::Binary, VarType::Binary};
    std::vector<Real> lb = {0, 0};
    std::vector<Real> ub = {1, 1};

    MostFractionalBranching rule;
    Index selected = rule.select(vals, types, lb, ub);
    // Both are fractional binary variables; either is a valid selection.
    REQUIRE((selected == 0 || selected == 1));
}

TEST_CASE("Fixed variables are never selected", "[branching]") {
    // x0 fixed (lb==ub), x1 fractional
    std::vector<Real> vals = {2.5, 1.5};
    std::vector<VarType> types = {VarType::Integer, VarType::Integer};
    std::vector<Real> lb = {2.5, 0};
    std::vector<Real> ub = {2.5, 10};

    FirstFractionalBranching rule;
    REQUIRE(rule.select(vals, types, lb, ub) == 1);
}

TEST_CASE("createChildren produces correct child nodes", "[branching]") {
    BnbNode parent;
    parent.id = 5;
    parent.depth = 3;
    parent.basis = {BasisStatus::Basic, BasisStatus::AtLower};

    auto [left, right] = createChildren(parent, 0, 2.7);

    // Left child: x_0 <= 2 (upper bound).
    REQUIRE(left.parent_id == 5);
    REQUIRE(left.depth == 4);
    REQUIRE(left.branch.variable == 0);
    REQUIRE(left.branch.bound == 2.0);
    REQUIRE(left.branch.is_upper == true);
    REQUIRE(left.basis.size() == 2);
    REQUIRE(left.bound_changes.size() == 1);
    REQUIRE(left.bound_changes[0].level == left.depth);

    // Right child: x_0 >= 3 (lower bound).
    REQUIRE(right.parent_id == 5);
    REQUIRE(right.depth == 4);
    REQUIRE(right.branch.variable == 0);
    REQUIRE(right.branch.bound == 3.0);
    REQUIRE(right.branch.is_upper == false);
    REQUIRE(right.basis.size() == 2);
    REQUIRE(right.bound_changes.size() == 1);
    REQUIRE(right.bound_changes[0].level == right.depth);
}

TEST_CASE("createChildren accumulates bound changes", "[branching]") {
    BnbNode parent;
    parent.id = 2;
    parent.depth = 1;
    parent.bound_changes = {{0, 1.0, false, parent.depth}};

    auto [left, right] = createChildren(parent, 1, 3.5);

    REQUIRE(left.bound_changes.size() == 2);
    REQUIRE(left.bound_changes[0].variable == 0);
    REQUIRE(left.bound_changes[0].level == 1);
    REQUIRE(left.bound_changes[1].variable == 1);
    REQUIRE(left.bound_changes[1].level == 2);

    REQUIRE(right.bound_changes.size() == 2);
}

TEST_CASE("createChildren propagates local subtree cuts", "[branching]") {
    BnbNode parent;
    Cut local_cut;
    local_cut.indices = {0};
    local_cut.values = {1.0};
    local_cut.upper = 2.0;
    local_cut.local = true;
    parent.local_cuts.push_back(local_cut);

    auto [left, right] = createChildren(parent, 0, 1.4);
    REQUIRE(left.local_cuts.size() == 1);
    REQUIRE(right.local_cuts.size() == 1);
    CHECK(left.local_cuts[0].local);
    CHECK(right.local_cuts[0].local);
}

TEST_CASE("isIntegral helper", "[branching]") {
    REQUIRE(isIntegral(3.0));
    REQUIRE(isIntegral(3.0 + 1e-8));
    REQUIRE(isIntegral(3.0 - 1e-8));
    REQUIRE_FALSE(isIntegral(3.5));
    REQUIRE_FALSE(isIntegral(3.1));
    // Custom tolerance.
    REQUIRE(isIntegral(3.01, 0.02));
    REQUIRE_FALSE(isIntegral(3.01, 0.005));
}

TEST_CASE("fractionality helper", "[branching]") {
    REQUIRE(fractionality(3.0) < 1e-12);
    REQUIRE_THAT(fractionality(3.5), Catch::Matchers::WithinAbs(0.5, 1e-12));
    REQUIRE_THAT(fractionality(3.3), Catch::Matchers::WithinAbs(0.3, 1e-12));
    REQUIRE_THAT(fractionality(3.7), Catch::Matchers::WithinAbs(0.3, 1e-12));
}

TEST_CASE("ReliabilityBranching updates pseudocost reliability counters", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(3);
    branching.setReliabilityThreshold(2);

    branching.updatePseudoCost(1, false, 2.0);
    branching.updatePseudoCost(1, true, 6.0);
    CHECK_FALSE(branching.isReliable(1));
    CHECK(branching.downReliability(1) == 1);
    CHECK(branching.upReliability(1) == 1);

    branching.updatePseudoCost(1, false, 4.0);
    branching.updatePseudoCost(1, true, 2.0);
    CHECK(branching.isReliable(1));
    CHECK(branching.downReliability(1) == 2);
    CHECK(branching.upReliability(1) == 2);
    CHECK_THAT(branching.downPseudoCost(1), Catch::Matchers::WithinAbs(3.0, 1e-12));
    CHECK_THAT(branching.upPseudoCost(1), Catch::Matchers::WithinAbs(4.0, 1e-12));
}

namespace {

LpProblem vShapedSplitProblem() {
    // Independent V-shaped costs put the root at x=z=y=0.5. Branching on
    // x costs 4 and is initially preferred to y and z. The second split in
    // index order pairs x with z (5, 5), but y with x (4.25, 7). Max and
    // product prefer the latter, while the balanced score prefers x.
    LpProblem lp;
    lp.num_cols = 6;
    lp.num_rows = 8;
    lp.col_type = {VarType::Binary,     VarType::Binary,     VarType::Binary,
                   VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_lower.assign(6, 0.0);
    lp.col_upper = {1.0, 1.0, 1.0, kInf, kInf, kInf};
    lp.obj = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    lp.row_lower = {4.0, -4.0, 0.125, -1.0, 0.25, -3.0, 0.5, -0.5};
    lp.row_upper.assign(8, kInf);
    // z >= |x - 0.5| makes two grandchildren infeasible, with both
    // first-level directions still feasible for every candidate.
    lp.matrix = SparseMatrix(8, 6,
                             std::vector<Triplet>{{0, 0, 8.0},
                                                  {0, 3, 1.0},
                                                  {1, 0, -8.0},
                                                  {1, 3, 1.0},
                                                  {2, 1, 0.25},
                                                  {2, 4, 1.0},
                                                  {3, 1, -2.0},
                                                  {3, 4, 1.0},
                                                  {4, 2, 0.5},
                                                  {4, 5, 1.0},
                                                  {5, 2, -6.0},
                                                  {5, 5, 1.0},
                                                  {6, 0, 1.0},
                                                  {6, 1, 1.0},
                                                  {7, 0, -1.0},
                                                  {7, 1, 1.0}});
    return lp;
}

}  // namespace

TEST_CASE("Tree branch look-ahead compares two complete pairs within its probe cap",
          "[branching]") {
    const auto mode =
        GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced, BranchScoreMode::Product);
    const Int cap = GENERATE(0, 7, 8);
    const auto injected =
        GENERATE(std::optional<Status>{}, std::optional{Status::IterLimit},
                 std::optional{Status::TimeLimit}, std::optional{Status::Optimal});
    CAPTURE(cap, injected);

    const LpProblem lp = vShapedSplitProblem();
    struct ProbeSolver : DualSimplexSolver {
        std::optional<Status> injected;
        std::vector<Status> results;

        LpResult solve() override {
            // The simulated Optimal has no solver state that validates it.
            const auto result = injected && results.size() == 7 ? LpResult{*injected, 99.0}
                                                                : DualSimplexSolver::solve();
            results.push_back(result.status);
            return result;
        }
    };
    ProbeSolver simplex;
    simplex.load(lp);
    simplex.setIterationLimit(111);
    const auto parent = simplex.solve();
    REQUIRE(parent.status == Status::Optimal);
    REQUIRE(parent.objective == 0.0);
    const auto basis = simplex.getBasis();
    const auto point = simplex.getPrimalValues();
    simplex.results.clear();
    simplex.injected = injected;

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    branching.setStrongBranchMaxCandidates(3);
    branching.setStrongBranchProbeBudget(6);
    BranchingTelemetry telemetry;
    const auto selection = branching.selectWithHistories(
        simplex, lp, point, lp.col_lower, lp.col_upper, parent.objective, false, telemetry, {},
        {.tree_lookahead_probe_cap = cap});

    const bool comparison = cap == 8 && !injected;
    const bool change = comparison && mode != BranchScoreMode::Balanced;
    REQUIRE(selection.variable == (change ? 2 : 0));
    CHECK(telemetry.strong_branch_probes == 6);
    CHECK(telemetry.pseudocost_updates_strong == 6);
    CHECK(telemetry.tree_lookahead.lp_solves == (cap > 0 && injected ? 2 : cap));
    CHECK(telemetry.tree_lookahead.comparisons == (comparison ? 1 : 0));
    CHECK(telemetry.tree_lookahead.selection_changes == (change ? 1 : 0));
    if (comparison) {
        CHECK(std::ranges::count(simplex.results, Status::Infeasible) == 2);
    }
    CHECK(simplex.getIterationLimit() == 111);
    CHECK(simplex.getBasis() == basis);
    for (Index col = 0; col < lp.num_cols; ++col) {
        Real lower = 0.0;
        Real upper = 0.0;
        simplex.getColBounds(col, lower, upper);
        CHECK(lower == lp.col_lower[col]);
        CHECK(upper == lp.col_upper[col]);
    }
    simplex.injected.reset();
    const auto restored = simplex.solve();
    CHECK(restored.status == Status::Optimal);
    CHECK(restored.objective == parent.objective);

    // Enumerate the two halves of each chosen split in the original model.
    std::array<Real, 2> optimum{kInf, kInf};
    DualSimplexSolver enumerator;
    for (Int mask = 0; mask < 8; ++mask) {
        if ((mask & 2) == 0) {
            continue;  // Every integer x needs z=1.
        }
        enumerator.load(lp);
        for (Index col = 0; col < 3; ++col) {
            const Real value = (mask >> col) & 1;
            enumerator.setColBounds(col, value, value);
        }
        const auto result = enumerator.solve();
        REQUIRE(result.status == Status::Optimal);
        auto& half = optimum[(mask >> selection.variable) & 1];
        half = std::min(half, result.objective);
    }
    CHECK(optimum == std::array<Real, 2>{5.25, change ? 8.0 : 5.25});
}

TEST_CASE("Inference coverage only compares candidates on the winning pseudocost path",
          "[branching]") {
    LpProblem lp;
    lp.num_cols = 6;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    const std::vector<Real> primals(lp.num_cols, 0.5);
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setReliabilityThreshold(1);
    branching.setPseudocostFallback(200.0);
    const std::array<Real, 5> costs = {200.0, 200.0, 198.5, 192.0, 184.0};
    for (Index j = 0; j < static_cast<Index>(costs.size()); ++j) {
        branching.updatePseudoCost(j, false, costs[j]);
        branching.updatePseudoCost(j, true, costs[j]);
    }

    const std::array<Index, 6> mapping = {6, 2, 4, 1, 5, 3};
    std::vector<MipBranchInferenceStats> history(7);
    for (const Index original : mapping) {
        history[original] = {{.samples = 4, .tightened_columns = 8},
                             {.samples = 4, .tightened_columns = 40}};
    }
    history[mapping[1]].up.samples = 3;               // Exact tie without a ready challenger.
    history[mapping[2]].up.tightened_columns = 100;   // Weaker mean unchanged.
    history[mapping[3]].down.tightened_columns = 12;  // Better weaker mean at 4%.
    history[mapping[4]].down.tightened_columns = 36;  // Better but outside 5%.
    history[mapping[5]].down.tightened_columns = 24;  // Ready, but unreliable pseudocost.
    BranchingTelemetry telemetry;
    BranchInferenceCoverageStats stats;
    const BranchInferenceCoverage coverage{history, mapping, stats};

    const auto select = [&](const BranchInferenceCoverage* observation) {
        return branching.selectWithInferenceCoverage(solver, lp, primals, lp.col_lower,
                                                     lp.col_upper, 0.0, false, telemetry, {},
                                                     observation);
    };

    CHECK(select(nullptr).variable == 0);
    CHECK(stats.reliable.decisions == 0);
    CHECK(stats.fallback.decisions == 0);
    const auto chosen = select(&coverage);
    REQUIRE(chosen.variable == 0);
    CHECK(chosen.used_reliable_pseudocost);
    CHECK(stats.reliable.decisions == 1);
    CHECK(stats.fallback.decisions == 0);
    const auto& bands = stats.reliable.bands;
    CHECK(bands[0].close == 1);
    CHECK(bands[0].ready == 0);
    CHECK(bands[0].favored == 0);
    CHECK(bands[1].close == 1);
    CHECK(bands[1].ready == 1);
    CHECK(bands[1].favored == 0);
    CHECK(bands[2].close == 1);
    CHECK(bands[2].ready == 1);
    CHECK(bands[2].favored == 1);

    branching.setReliabilityThreshold(2);
    CHECK(select(&coverage).variable == 0);
    CHECK(stats.reliable.decisions == 1);
    CHECK(stats.fallback.decisions == 1);
    for (const auto& band : stats.fallback.bands) {
        CHECK(band.close == 1);
        CHECK(band.ready == 1);
        CHECK(band.favored == 1);
    }
    history[mapping[0]].down.samples = 3;  // Winner readiness is required too.
    CHECK(select(&coverage).variable == 0);
    CHECK(stats.fallback.decisions == 2);
    for (const auto& band : stats.fallback.bands) {
        CHECK(band.close == 2);
        CHECK(band.ready == 1);
        CHECK(band.favored == 1);
    }
}

TEST_CASE("Restart diversification ranks only competitive pseudocost candidates",
          "[branching][search]") {
    const auto mode =
        GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced, BranchScoreMode::Product);
    const Real challenger_cost = GENERATE(1.0, 0.995);
    const Real scale = mode == BranchScoreMode::Product ? 1e200 : 100.0;
    LpProblem lp;
    lp.num_cols = 4;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    const std::array<Real, 4> primals{0.5, 0.5, 0.5, 0.5};
    DualSimplexSolver simplex;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setReliabilityThreshold(1);
    branching.setScoreMode(mode);
    branching.setPseudocostFallback(scale);
    const std::array<Real, 3> relative_costs{1.0, challenger_cost, 0.94};
    for (Index col = 0; col < static_cast<Index>(relative_costs.size()); ++col) {
        branching.updatePseudoCost(col, false, scale * relative_costs[col]);
        branching.updatePseudoCost(col, true, scale * relative_costs[col]);
    }

    BranchingTelemetry telemetry;
    const auto select = [&](const BranchRestartDiversification* restart) {
        return branching.selectWithHistories(simplex, lp, primals, lp.col_lower, lp.col_upper, 0.0,
                                             false, telemetry, {},
                                             {.restart_diversification = restart});
    };

    CHECK(select(nullptr).variable == 0);
    BranchRestartDiversification restart{.seed = 2};
    const auto pre_restart = select(&restart);
    CHECK(pre_restart.variable == 0);
    CHECK(pre_restart.restart_baseline == -1);

    restart.restart_index = 1;
    const auto changed = select(&restart);
    REQUIRE(changed.variable == 1);
    CHECK(select(&restart).variable == changed.variable);
    CHECK(changed.restart_baseline == 0);
    restart.seed = 0;
    CHECK(select(&restart).variable == 0);
    restart.restart_index = 2;
    CHECK(select(&restart).variable == 1);
    restart.restart_index = 1;
    restart.seed = 3;
    CHECK(select(&restart).variable == 0);  // Unreliable column 3 would otherwise win.
    restart.restart_index = 2;
    restart.node_id = 17;
    restart.seed = 2;
    CHECK(select(&restart).variable == 0);  // Column 2 has the best hash but is outside the band.
    CHECK(branching.downReliability(0) == 1);
    CHECK(branching.upReliability(1) == 1);
    CHECK(branching.downReliability(3) == 0);
}

TEST_CASE("The restart diversification band includes its 95 percent boundary", "[branching]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    const std::array<Real, 2> primals{0.5, 0.5};
    DualSimplexSolver simplex;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setReliabilityThreshold(1);
    branching.updatePseudoCost(0, false, 2.0);
    branching.updatePseudoCost(0, true, 2.0);
    branching.updatePseudoCost(1, false, 1.9);
    branching.updatePseudoCost(1, true, 1.9);
    BranchingTelemetry telemetry;
    const BranchRestartDiversification phase{.restart_index = 1};
    const auto selected =
        branching.selectWithHistories(simplex, lp, primals, lp.col_lower, lp.col_upper, 0.0, false,
                                      telemetry, {}, {.restart_diversification = &phase});
    CHECK(selected.variable == 0);
    CHECK(selected.restart_baseline == 0);
}

TEST_CASE("Inference picks a ready near tie only when the weaker direction improves",
          "[branching]") {
    const Real scale = GENERATE(1e-8, 1.0, 1e150);
    const Index reliability_threshold = GENERATE(1, 2);
    LpProblem lp;
    lp.num_cols = 6;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    const std::array<Real, 6> primals{0.5, 0.5, 0.125, 0.25, 0.5, 0.5};
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setReliabilityThreshold(reliability_threshold);
    const std::array<Real, 6> costs{200.0, 199.0, 199.5, 199.5, 197.0, 200.0};
    for (Index j = 0; j < lp.num_cols; ++j) {
        // Columns 2 and 3 have the same predicted score. The prefilter visits 1, 3, 2.
        const Real down_multiplier = j == 2 ? 4.0 : (j == 3 ? 2.0 : 1.0);
        branching.updatePseudoCost(j, false, costs[j] * scale * down_multiplier);
        branching.updatePseudoCost(j, true, costs[j] * scale * (j == 2 || j == 3 ? 0.5 : 1.0));
    }

    std::array<MipBranchInferenceStats, 6> history{};
    for (auto& entry : history) {
        entry = {{.samples = 4, .tightened_columns = 12}, {.samples = 4, .tightened_columns = 40}};
    }
    history[0].down.tightened_columns = 8;
    history[4].down.tightened_columns = 36;  // Outside 1%.
    history[5].up.samples = 3;               // Incomplete challenger.
    BranchingTelemetry telemetry;
    BranchInferenceCoverageStats stats;
    const BranchInferenceCoverage coverage{history, {}, stats, true};
    const BranchRestartDiversification restart{.seed = 2, .restart_index = 1};
    const auto select = [&](const BranchInferenceCoverage* observation,
                            const BranchRestartDiversification* phase = nullptr) {
        return branching.selectWithHistories(
            solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry, {},
            {.inference = observation, .restart_diversification = phase});
    };
    auto& path = reliability_threshold == 1 ? stats.reliable : stats.fallback;
    REQUIRE(select(nullptr).variable == 0);
    const auto preferred = select(&coverage, &restart);
    REQUIRE(preferred.variable == 2);
    REQUIRE(preferred.inference_baseline == 0);
    CHECK(preferred.restart_baseline == -1);
    REQUIRE(path.selection_changes == 1);
    stats.recordArbitration(preferred, 1, 1);  // The override replaces the proposal.
    stats.recordArbitration(preferred, 2, 2);  // The baseline would choose it anyway.
    CHECK(path.surviving_changes == 0);
    stats.recordArbitration(preferred, 2, 0);
    CHECK(path.surviving_changes == 1);
    stats.recordArbitration(preferred, 1, 0);  // The override takes a third column.
    CHECK(path.surviving_changes == 2);

    history[2].down.samples = 3;
    CHECK(select(&coverage).variable == 3);
    history[0].down.tightened_columns = 12;
    CHECK(select(&coverage).variable == 0);  // No strictly better ready challenger.
    history[0].down.samples = 3;
    history[3].down.tightened_columns = 24;
    CHECK(select(&coverage).variable == 0);  // Incomplete baseline.
    CHECK(path.selection_changes == 2);
}

TEST_CASE("Smoothed weaker child cutoff rates rank ready pseudocost near ties", "[branching]") {
    const Index reliability_threshold = GENERATE(1, 2);
    const Real scale = GENERATE(0.01, 1.0);
    LpProblem lp;
    lp.num_cols = 6;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    const std::vector<Real> primals(lp.num_cols, 0.5);
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setReliabilityThreshold(reliability_threshold);
    // Activity puts column 1 ahead of columns 2 and 3, which sit at the 1% boundary.
    const std::array<Real, 6> costs{200.0, 133.2, 198.0, 198.0, 196.0, 200.0};
    const std::array<Real, 6> activity{0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    for (Index j = 0; j < lp.num_cols; ++j) {
        branching.updatePseudoCost(j, false, costs[j] * scale);
        branching.updatePseudoCost(j, true, costs[j] * scale);
    }

    const std::array<Index, 6> columns{4, 5, 0, 2, 1, 3};
    std::array<MipBranchCutoffStats, 6> history;
    history[columns[0]] = {{8, 0}, {8, 8}};     // Weaker rate 1/10.
    history[columns[1]] = {{4, 0}, {4, 4}};     // Weaker rate 1/6, equal raw rate.
    history[columns[2]] = {{20, 20}, {12, 0}};  // Better pooled rate, weaker rate 1/14.
    history[columns[3]] = {{4, 4}, {3, 3}};     // Insufficient up exposure.
    history[columns[4]] = {{4, 4}, {4, 4}};     // Outside 1%.
    history[columns[5]] = history[columns[0]];
    BranchingTelemetry telemetry;
    BranchCutoffComparisonStats stats;
    BranchCutoffComparison cutoff{history, columns, stats};
    const BranchRestartDiversification restart{.seed = 2, .restart_index = 1};
    const auto select = [&](const BranchRestartDiversification* phase = nullptr) {
        return branching.selectWithHistories(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0,
                                             false, telemetry, activity,
                                             {.cutoff = &cutoff, .restart_diversification = phase});
    };
    const auto& path = reliability_threshold == 1 ? stats.reliable : stats.fallback;
    CHECK(select().variable == 0);
    REQUIRE(path.ready_pairs == 3);
    REQUIRE(path.favored_decisions == 1);
    CHECK(path.selection_changes == 0);

    cutoff.select_by_cutoff = true;
    const auto preferred = select(&restart);
    REQUIRE(preferred.variable == 1);
    REQUIRE(preferred.cutoff_baseline == 0);
    CHECK(preferred.restart_baseline == -1);
    CHECK(path.selection_changes == 1);
    stats.recordArbitration(preferred, 1, 1);
    CHECK(path.surviving_changes == 0);
    stats.recordArbitration(preferred, 1, 0);
    CHECK(path.surviving_changes == 1);

    history[columns[2]] = history[columns[1]];
    history[columns[3]] = history[columns[1]];
    CHECK(select().variable == 2);  // Equal rate, then objective score and column index.
    history[columns[0]].up.qualified_attempts = 3;
    history[columns[0]].up.cutoffs = 3;
    CHECK(select().variable == 0);
    CHECK(path.selection_changes == 2);

    history[columns[0]].up = {8, 8};
    cutoff.original_columns = std::span(columns).first(1);
    CHECK(select().variable == 0);
    auto invalid_mapping = columns;
    invalid_mapping[0] = static_cast<Index>(history.size());
    cutoff.original_columns = invalid_mapping;
    CHECK(select().variable == 0);
    CHECK(path.selection_changes == 2);
}

TEST_CASE("ReliabilityBranching gives sibling probes the same reliability view", "[branching]") {
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj = {0.0, 0.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, kInf};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous};
    lp.num_rows = 4;
    // Both siblings have x = 0.5 at optimum. Fixing x costs 3 when z = 0,
    // and 1 when z = 1 because the steeper rows are then slack.
    lp.row_lower = {1.0, -1.0, 3.0, -3.0};
    lp.row_upper.assign(4, kInf);
    lp.matrix = SparseMatrix(4, 3,
                             std::vector<Triplet>{{0, 0, 2.0},
                                                  {0, 2, 1.0},
                                                  {1, 0, -2.0},
                                                  {1, 2, 1.0},
                                                  {2, 0, 6.0},
                                                  {2, 1, 3.0},
                                                  {2, 2, 1.0},
                                                  {3, 0, -6.0},
                                                  {3, 1, 3.0},
                                                  {3, 2, 1.0}});

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    for (Int n = 0; n < 3; ++n) {
        branching.updatePseudoCost(0, false, 1.0);
        branching.updatePseudoCost(0, true, 1.0);
    }
    REQUIRE_FALSE(branching.isReliable(0));

    std::vector<StrongBranchPseudocostSample> samples;
    for (const Real fixed : {0.0, 1.0}) {
        auto sibling = lp;
        sibling.col_lower[1] = sibling.col_upper[1] = fixed;
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(sibling);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        const auto primals = solver.getPrimalValues();
        REQUIRE_THAT(primals[0], Catch::Matchers::WithinAbs(0.5, 1e-12));
        BranchingTelemetry telemetry;
        const auto selection =
            branching.selectDeferred(solver, sibling, primals, sibling.col_lower, sibling.col_upper,
                                     result.objective, 2, telemetry, samples);
        CHECK(selection.variable == 0);
        CHECK(telemetry.strong_branch_probes == 2);
        CHECK(telemetry.pseudocost_updates_strong == 2);
        CHECK(telemetry.pseudocost_updates_tree == 0);
        CHECK_FALSE(branching.isReliable(0));
        CHECK(branching.upReliability(0) == 3);
        CHECK(branching.downReliability(0) == 3);
    }
    REQUIRE(samples.size() == 4);
    for (const auto& sample : samples) {
        REQUIRE(sample.variable == 0);
        branching.updatePseudoCost(sample.variable, sample.up_direction, sample.gain_per_unit);
    }
    CHECK(branching.isReliable(0));
    CHECK(branching.upReliability(0) == 5);
    CHECK(branching.downReliability(0) == 5);
    CHECK_THAT(branching.upPseudoCost(0), Catch::Matchers::WithinAbs(2.2, 1e-12));
    CHECK_THAT(branching.downPseudoCost(0), Catch::Matchers::WithinAbs(2.2, 1e-12));
}

TEST_CASE("Balanced and product scoring prefer gains in both pseudocost directions",
          "[branching]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    const std::vector<Real> primals = {0.5, 0.5};
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setReliabilityThreshold(1);
    branching.updatePseudoCost(0, false, 2.0);
    branching.updatePseudoCost(0, true, 28.0);
    branching.updatePseudoCost(1, false, 8.0);
    branching.updatePseudoCost(1, true, 8.0);

    BranchingTelemetry telemetry;
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 0);
    branching.setBalancedScore(true);
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 1);
    branching.setScoreMode(BranchScoreMode::Product);
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 1);
    CHECK(telemetry.pseudocost_hits == 3);
    CHECK(telemetry.strong_branch_probes == 0);
}

TEST_CASE("Product scoring retains extreme finite predicted products in the shortlist",
          "[branching]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    const std::vector<Real> primals = {0.5, 0.5};
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    branching.setStrongBranchMaxCandidates(GENERATE(1, 2));
    branching.setReliabilityThreshold(GENERATE(1, 2));
    const Real large = std::numeric_limits<Real>::max();
    branching.updatePseudoCost(0, false, large / 8.0);
    branching.updatePseudoCost(0, true, large);
    branching.updatePseudoCost(1, false, large / 2.0);
    branching.updatePseudoCost(1, true, large / 2.0);

    BranchingTelemetry telemetry;
    const auto select = [&] {
        return branching
            .select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
            .variable;
    };
    CHECK(select() == 0);
    branching.setScoreMode(BranchScoreMode::Product);
    CHECK(select() == 1);

    // Two finite samples overflow the legacy running sum. Do not use
    // product score for any candidate in this decision.
    branching.updatePseudoCost(0, true, large);
    CHECK(select() == 0);
}

TEST_CASE("Conflict activity changes pseudocost ranking without changing observations",
          "[branching][conflicts]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    const std::vector<Real> primals = {0.5, 0.5};
    DualSimplexSolver solver;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setStrongBranchProbeBudget(0);
    const Int reliability_threshold = GENERATE(1, 2);
    branching.setReliabilityThreshold(reliability_threshold);
    for (const bool up : {false, true}) {
        branching.updatePseudoCost(0, up, 4.0);
        branching.updatePseudoCost(1, up, 3.0);
    }

    BranchingTelemetry telemetry;
    const auto select = [&](std::span<const Real> activity) {
        return branching.selectWithConflictActivity(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                    0.0, false, telemetry, activity);
    };
    REQUIRE(select({}).variable == 0);
    const std::vector<Real> activity = {0.0, 1.0};
    const auto selected = select(activity);
    CHECK(selected.variable == 1);
    CHECK(selected.used_pseudocost);
    CHECK(selected.used_reliable_pseudocost == (reliability_threshold == 1));
    const std::vector<Real> low_activity = {0.0, 0.25};
    CHECK(select(low_activity).variable == 0);

    CHECK(branching.upPseudoCost(0) == 4.0);
    CHECK(branching.downPseudoCost(0) == 4.0);
    CHECK(branching.upPseudoCost(1) == 3.0);
    CHECK(branching.downPseudoCost(1) == 3.0);
    for (Index col = 0; col < lp.num_cols; ++col) {
        CHECK(branching.upReliability(col) == 1);
        CHECK(branching.downReliability(col) == 1);
    }
    CHECK(telemetry.pseudocost_updates_strong == 0);
    CHECK(telemetry.pseudocost_updates_tree == 0);
}

TEST_CASE("Balanced and product scoring prefer gains in both strong probes", "[branching]") {
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {0.0, 0.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous, VarType::Continuous};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, kInf, kInf};
    lp.num_rows = 4;
    // The two epigraph variables drive x and y to 0.5 at the root.
    // Fixing x costs 1 down and 14 up. Fixing y costs 4 in either direction.
    lp.row_lower = {1.0, -14.0, 4.0, -4.0};
    lp.row_upper.assign(4, kInf);
    lp.matrix = SparseMatrix(4, 4,
                             std::vector<Triplet>{{0, 0, 2.0},
                                                  {0, 2, 1.0},
                                                  {1, 0, -28.0},
                                                  {1, 2, 1.0},
                                                  {2, 1, 8.0},
                                                  {2, 3, 1.0},
                                                  {3, 1, -8.0},
                                                  {3, 3, 1.0}});

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto root = solver.solve();
    REQUIRE(root.status == Status::Optimal);
    const auto primals = solver.getPrimalValues();
    REQUIRE_THAT(primals[0], Catch::Matchers::WithinAbs(0.5, 1e-8));
    REQUIRE_THAT(primals[1], Catch::Matchers::WithinAbs(0.5, 1e-8));

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    BranchingTelemetry telemetry;
    CHECK(branching
              .select(solver, lp, primals, lp.col_lower, lp.col_upper, root.objective, true,
                      telemetry)
              .variable == 0);
    branching.reset(lp.num_cols);
    branching.setBalancedScore(true);
    CHECK(branching
              .select(solver, lp, primals, lp.col_lower, lp.col_upper, root.objective, true,
                      telemetry)
              .variable == 1);
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    CHECK(branching
              .select(solver, lp, primals, lp.col_lower, lp.col_upper, root.objective, true,
                      telemetry)
              .variable == 1);
    CHECK(telemetry.strong_branch_probes == 12);
}

namespace {

class ScriptedBranchProbes : public DualSimplexSolver {
public:
    explicit ScriptedBranchProbes(std::vector<LpResult> results) : results_(std::move(results)) {}
    LpResult solve() override { return results_.at(next_++); }

private:
    std::size_t next_ = 0;
    std::vector<LpResult> results_;
};

LpProblem twoBinaryProbeProblem() {
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});
    return lp;
}

}  // namespace

TEST_CASE("Product probe ranking keeps zero products and ordinary ties", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const Real large = std::numeric_limits<Real>::max() / 4.0;
    const Real tiny = std::numeric_limits<Real>::denorm_min();
    const auto [gains, expected] =
        GENERATE_COPY((std::pair{std::array<Real, 4>{0.0, 20.0, 1.0, 1.0}, 1}),
                      (std::pair{std::array<Real, 4>{0.0, 20.0, 1.0, 0.0}, 0}),
                      (std::pair{std::array<Real, 4>{2.0, 8.0, 4.0, 4.0}, 0}),
                      (std::pair{std::array<Real, 4>{large / 2.0, large, large, large}, 1}),
                      (std::pair{std::array<Real, 4>{tiny, tiny, tiny, 2.0 * tiny}, 1}));
    ScriptedBranchProbes solver({{Status::Optimal, gains[0]},
                                 {Status::Optimal, gains[1]},
                                 {Status::Optimal, gains[2]},
                                 {Status::Optimal, gains[3]}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == expected);
    CHECK(telemetry.strong_branch_probes == 4);
}

TEST_CASE("Nonfinite product probe restarts ranking on the larger-gain shortlist", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const bool reuse_probe = GENERATE(false, true);
    const Int probe_budget = GENERATE(2, 8);
    const Real bad = GENERATE(kInf, std::numeric_limits<Real>::quiet_NaN());
    // Candidate 1 wins the product prefilter. Candidate 0 wins the
    // larger-gain prefilter. Overlapping shortlists reuse the outcomes.
    std::vector<LpResult> results = {{Status::Optimal, bad}};
    if (reuse_probe) {
        if (probe_budget > 2) {
            results.push_back({Status::Optimal, 5.0});
            results.push_back({Status::Optimal, 5.0});
        }
        results.push_back({Status::Optimal, 2.0});
    }
    ScriptedBranchProbes solver(std::move(results));
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    branching.setStrongBranchProbeBudget(probe_budget);
    branching.setStrongBranchMaxCandidates(reuse_probe ? 2 : 1);
    branching.updatePseudoCost(0, false, 2.0);
    branching.updatePseudoCost(0, true, 28.0);
    branching.updatePseudoCost(1, false, 8.0);
    branching.updatePseudoCost(1, true, 8.0);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const Index expected = reuse_probe && (std::isinf(bad) || probe_budget == 2) ? 1 : 0;
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == expected);
    CHECK(telemetry.strong_branch_calls == 1);
    const Int expected_probes = reuse_probe ? (probe_budget == 2 ? 2 : 4) : 1;
    CHECK(telemetry.strong_branch_probes == expected_probes);
    CHECK(branching.downReliability(1) == 1);
    CHECK(branching.upReliability(1) == (reuse_probe ? 2 : 1));
}

TEST_CASE("Product probe ranking keeps limited gains without observing missing directions",
          "[branching]") {
    auto lp = twoBinaryProbeProblem();
    // The first pair wins on its partial down gain. The second contributes
    // a completed infeasible direction, followed by an interrupted probe.
    ScriptedBranchProbes solver(
        {{Status::IterLimit, 10.0}, {Status::Error}, {Status::Infeasible}, {Status::TimeLimit}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 0);
    CHECK(telemetry.strong_branch_probes == 4);
    CHECK(telemetry.pseudocost_updates_strong == 1);
    CHECK(branching.downReliability(0) == 0);
    CHECK(branching.upReliability(0) == 0);
    CHECK(branching.downReliability(1) == 1);
    CHECK(branching.upReliability(1) == 0);
}

TEST_CASE("Product fallback keeps completed directions from the discarded shortlist",
          "[branching]") {
    auto lp = twoBinaryProbeProblem();
    ScriptedBranchProbes solver({{Status::Optimal, 5.0}, {Status::Optimal, kInf}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    branching.setStrongBranchMaxCandidates(1);
    branching.setStrongBranchProbeBudget(2);
    branching.updatePseudoCost(0, false, 2.0);
    branching.updatePseudoCost(0, true, 28.0);
    branching.updatePseudoCost(1, false, 8.0);
    branching.updatePseudoCost(1, true, 8.0);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 0);
    CHECK(telemetry.strong_branch_probes == 2);
    CHECK(telemetry.pseudocost_updates_strong == 1);
    CHECK(branching.downReliability(0) == 1);
    CHECK(branching.downReliability(1) == 2);
    CHECK(branching.downPseudoCost(1) == 9.0);
    CHECK(branching.upReliability(1) == 1);
}

TEST_CASE("Balanced branch scoring retains a strong down gain when the up probe stops",
          "[branching][time_limit]") {
    class InterruptedProbes : public DualSimplexSolver {
    public:
        LpResult solve() override { return results_.at(next_++); }

    private:
        std::size_t next_ = 0;
        const std::vector<LpResult> results_ = {{Status::Optimal, 10.0},
                                                {Status::Optimal, 10.0},
                                                {Status::Infeasible},
                                                {Status::TimeLimit}};
    };

    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});

    InterruptedProbes solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.DualSimplexSolver::solve().status == Status::Optimal);

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setBalancedScore(true);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 1);
    CHECK(telemetry.strong_branch_probes == 4);
    CHECK(branching.downReliability(1) == 1);
    CHECK(branching.upReliability(1) == 0);
}

TEST_CASE("ReliabilityBranching learns pseudocosts from solved children", "[branching]") {
    // Issue #199: a child's LP gain over its parent is a pseudocost sample.
    // No strong branching happens here at all, so any change in the
    // pseudocosts comes from the tree update alone.
    ReliabilityBranching branching;
    branching.reset(3);
    BranchingTelemetry telemetry;

    BnbNode parent;
    parent.id = 7;
    parent.lp_bound = 10.0;
    auto [down, up] = createChildren(std::move(parent), 1, 2.25);
    REQUIRE(down.branch.is_upper);
    CHECK(down.parent_objective == 10.0);
    CHECK(down.branch_value == 2.25);

    // Down child: x1 <= 2, distance 0.25, gain 0.5 -> 2 per unit.
    CHECK(branching.updateFromChild(TreePseudocostSample::fromChild(down, Status::Optimal, 10.5),
                                    telemetry));
    // Up child: x1 >= 3, distance 0.75, gain 3 -> 4 per unit.
    CHECK(branching.updateFromChild(TreePseudocostSample::fromChild(up, Status::Optimal, 13.0),
                                    telemetry));

    CHECK(branching.downReliability(1) == 1);
    CHECK(branching.upReliability(1) == 1);
    CHECK_THAT(branching.downPseudoCost(1), Catch::Matchers::WithinAbs(2.0, 1e-12));
    CHECK_THAT(branching.upPseudoCost(1), Catch::Matchers::WithinAbs(4.0, 1e-12));
    CHECK(telemetry.pseudocost_updates_tree == 2);
    CHECK(telemetry.pseudocost_updates_strong == 0);
    CHECK(telemetry.pseudocost_tree_skipped == 0);
}

TEST_CASE("ReliabilityBranching records nothing from children without a gain", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(3);
    BranchingTelemetry telemetry;

    BnbNode parent;
    parent.lp_bound = 10.0;
    auto [down, up] = createChildren(std::move(parent), 1, 2.25);

    // An infeasible child and one whose LP stopped early carry no gain.
    CHECK_FALSE(branching.updateFromChild(
        TreePseudocostSample::fromChild(down, Status::Infeasible, 0.0), telemetry));
    CHECK_FALSE(branching.updateFromChild(
        TreePseudocostSample::fromChild(up, Status::IterLimit, 11.0), telemetry));
    // A child the incumbent cuts off measures the cutoff, not the branching.
    CHECK_FALSE(branching.updateFromChild(
        TreePseudocostSample::fromChild(up, Status::Optimal, 50.0, true), telemetry));
    // The root has no parent and no branching to credit.
    CHECK_FALSE(branching.updateFromChild(
        TreePseudocostSample::fromChild(BnbNode{}, Status::Optimal, 11.0), telemetry));

    CHECK(branching.downReliability(1) == 0);
    CHECK(branching.upReliability(1) == 0);
    CHECK(telemetry.pseudocost_updates_tree == 0);
    CHECK(telemetry.pseudocost_tree_skipped == 3);
}

TEST_CASE("SymmetryManager adds canonical symmetry cuts", "[symmetry]") {
    LpProblem lp;
    lp.name = "symmetry";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.row_names = {"sum"};
    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    REQUIRE(manager.hasSymmetry());
    REQUIRE(!manager.orbitalFixes().empty());

    LpProblem working = lp;
    const Index root_rows = working.num_rows;
    const Index cuts = manager.addSymmetryCuts(working);
    CHECK(cuts == static_cast<Index>(manager.orbitalFixes().size()));
    CHECK(working.num_rows == root_rows + cuts);

    const Index sym_row = working.num_rows - 1;
    CHECK(working.row_lower[sym_row] == -kInf);
    CHECK(working.row_upper[sym_row] == 0.0);
    CHECK(working.matrix.coeff(sym_row, 0) == -1.0);
    CHECK(working.matrix.coeff(sym_row, 1) == 1.0);
    CHECK(manager.detectWorkUnits() > 0.0);
    CHECK(manager.cutWorkUnits() > 0.0);
}

TEST_CASE("SymmetryManager orbit and cut order is deterministic", "[symmetry]") {
    LpProblem lp;
    lp.name = "symmetry_order";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {1.0, 1.0, 2.0, 2.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x0", "x1", "x2", "x3"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 1.0};
    lp.row_names = {"r0", "r1"};
    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 2, 1.0},
        {1, 3, 1.0},
    };
    lp.matrix = SparseMatrix(2, 4, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    REQUIRE(manager.hasSymmetry());
    REQUIRE(manager.orbits().size() == 2);
    CHECK(manager.orbits()[0].size() == 2);
    CHECK(manager.orbits()[0][0] == 0);
    CHECK(manager.orbits()[0][1] == 1);
    CHECK(manager.orbits()[1].size() == 2);
    CHECK(manager.orbits()[1][0] == 2);
    CHECK(manager.orbits()[1][1] == 3);

    LpProblem working = lp;
    working.row_names = {"r0"};
    const Index cuts = manager.addSymmetryCuts(working);
    CHECK(cuts == 2);
    CHECK(working.row_names.size() == static_cast<std::size_t>(working.num_rows));
    CHECK(working.row_names[2] == "sym_cut_0_1");
    CHECK(working.row_names[3] == "sym_cut_2_3");
    // A step each for 4 columns, their 4 entries and the orbits' 4 members,
    // and one for each entry of the cuts, at 1e-6 units a step (#955).
    CHECK_THAT(manager.detectWorkUnits(), Catch::Matchers::WithinAbs(12e-6, 1e-15));
    CHECK_THAT(manager.cutWorkUnits(), Catch::Matchers::WithinAbs(4e-6, 1e-15));
}

TEST_CASE("Symmetry detection enforces canonical branching", "[branching][symmetry]") {
    LpProblem lp;
    lp.name = "symmetry";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.row_names = {"sum"};
    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    REQUIRE(manager.hasSymmetry());
    CHECK(manager.canonical(0) == 0);
    CHECK(manager.canonical(1) == 0);

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setSymmetryManager(&manager);
    branching.setReliabilityThreshold(1);
    branching.updatePseudoCost(0, false, 1.0);
    branching.updatePseudoCost(0, true, 1.0);
    DualSimplexSolver solver;
    solver.load(lp);
    solver.setVerbose(false);
    solver.solve();

    std::vector<Real> primal = {0.5, 0.5};
    std::vector<Real> lb = lp.col_lower;
    std::vector<Real> ub = lp.col_upper;
    BranchingTelemetry telemetry;
    auto selection = branching.select(solver, lp, primal, lb, ub, 0.0, false, telemetry);
    CHECK(selection.variable == 0);
}

// #351: once the MIP's deadline has passed, the first strong-branching probe
// stops on TimeLimit; the rule probes no more, learns no pseudocost from the
// cut-short probe, and still picks a variable, by pseudocosts.
TEST_CASE("ReliabilityBranching stops strong branching at a passed deadline",
          "[branching][time_limit]") {
    LpProblem lp;
    lp.name = "deadline";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.col_names = {"x", "y"};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.row_names = {"sum"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    REQUIRE(solver.solve().status == Status::Optimal);
    auto opts = solver.getOptions();
    opts.deadline = Deadline::after(0.0);
    solver.setOptions(opts);

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    std::vector<Real> primal = {0.5, 0.5};
    std::vector<Real> lb = lp.col_lower;
    std::vector<Real> ub = lp.col_upper;
    BranchingTelemetry telemetry;
    const auto selection = branching.select(solver, lp, primal, lb, ub, -1.0, false, telemetry);

    CHECK(telemetry.strong_branch_calls == 1);
    CHECK(telemetry.strong_branch_probes == 1);
    CHECK(telemetry.pseudocost_updates_strong == 0);
    CHECK(branching.downReliability(0) == 0);
    CHECK(branching.upReliability(0) == 0);
    CHECK(selection.variable >= 0);
    CHECK(selection.used_pseudocost);
}

namespace {

// HiGHS's map of one term: the two sides' product over the squared average.
Real hybridTerm(Real ratio) {
    return 1.0 - 1.0 / (1.0 + ratio);
}

}  // namespace

TEST_CASE("Hybrid score adds each HiGHS term with its weight", "[branching]") {
    using Catch::Matchers::WithinAbs;
    ReliabilityBranching rule;
    rule.reset(2);
    rule.setScoreMode(BranchScoreMode::Hybrid);
    // A side without history enters at 1e-6, over an average of at least that.
    const Real empty = hybridTerm(1e-6);

    // With no sample anywhere the average cost is the fallback of 1.
    CHECK_THAT(rule.hybridScore(0, 0.5, 0.5), WithinAbs(0.2 + (1e-2 + 2e-4) * empty, 1e-14));

    rule.updatePseudoCost(0, false, 2.0);
    rule.updatePseudoCost(0, true, 6.0);
    CHECK(rule.averagePseudoCost() == 4.0);
    const Real cost = hybridTerm(1.0 * 3.0 / 16.0);
    CHECK_THAT(rule.hybridScore(0, 1.0, 3.0), WithinAbs(cost + (1e-2 + 2e-4) * empty, 1e-14));

    // One conflict with both of column 0's bounds: 1 per side, 1 per column.
    rule.beginConflict();
    rule.addConflictBound(0, true);
    rule.addConflictBound(0, false);
    const Real conflict = 1e-2 * hybridTerm(1.0);
    CHECK_THAT(rule.hybridScore(0, 1.0, 3.0), WithinAbs(cost + conflict + 2e-4 * empty, 1e-14));

    // Each side: one cutoff to one cost sample. Overall two to two.
    rule.addCutoff(0, false);
    rule.addCutoff(0, true);
    const Real cutoff = 1e-4 * hybridTerm(1.0);
    CHECK_THAT(rule.hybridScore(0, 1.0, 3.0),
               WithinAbs(cost + conflict + cutoff + 1e-4 * empty, 1e-14));

    rule.addInferences(0, false, 2);
    rule.addInferences(0, true, 8);
    const Real inference = 1e-4 * hybridTerm(16.0 / 25.0);
    CHECK_THAT(rule.hybridScore(0, 1.0, 3.0),
               WithinAbs(cost + conflict + cutoff + inference, 1e-14));

    rule.reset(2);
    CHECK_THAT(rule.hybridScore(0, 0.5, 0.5), WithinAbs(0.2 + (1e-2 + 2e-4) * empty, 1e-14));
}

TEST_CASE("Hybrid conflict scores are kept per direction", "[branching]") {
    ReliabilityBranching rule;
    rule.reset(2);
    rule.setScoreMode(BranchScoreMode::Hybrid);
    // Two conflicts on one side of column 0, one on each side of column 1.
    for (const bool is_upper : {false, true}) {
        rule.beginConflict();
        rule.addConflictBound(0, true);
        rule.addConflictBound(1, is_upper);
    }
    CHECK(rule.hybridScore(1, 0.5, 0.5) > rule.hybridScore(0, 0.5, 0.5));
}

TEST_CASE("Hybrid conflict scores weigh later conflicts more, through the rescale", "[branching]") {
    using Catch::Matchers::WithinRel;
    ReliabilityBranching rule;
    rule.reset(2);
    rule.setScoreMode(BranchScoreMode::Hybrid);
    // Column 0 is in the first conflict, up and down, and column 1 in the last.
    rule.beginConflict();
    rule.addConflictBound(0, false);
    rule.addConflictBound(0, true);
    // 1.02^349 > 1000 > 1.02^348, so the weight is rescaled once on the way.
    const Int later = GENERATE(1, 347, 348, 400);
    for (Int i = 0; i < later; ++i) {
        rule.beginConflict();
    }
    rule.addConflictBound(1, false);
    const Real old = std::pow(1.02, -later);
    CHECK_THAT(rule.conflictScore(0, true), WithinRel(old, 1e-9));
    CHECK_THAT(rule.conflictScore(0, false), WithinRel(old, 1e-9));
    CHECK_THAT(rule.conflictScore(1, true), WithinRel(1.0, 1e-12));
    CHECK(rule.conflictScore(1, false) == 0.0);

    // The average is over both columns: their three bounds, halved.
    const Real average = (2.0 * old + 1.0) / 2.0;
    const Real expected = hybridTerm(0.25) + 1e-2 * hybridTerm(old * old / (average * average)) +
                          2e-4 * hybridTerm(1e-6);
    CHECK_THAT(rule.hybridScore(0, 0.5, 0.5), WithinRel(expected, 1e-12));
}

TEST_CASE("Hybrid mode gives an unsampled side the average cost", "[branching]") {
    using Catch::Matchers::WithinAbs;
    ReliabilityBranching rule;
    rule.reset(3);
    rule.setScoreMode(BranchScoreMode::Hybrid);
    CHECK(rule.upPseudoCost(1) == 1.0);
    rule.updatePseudoCost(0, false, 100.0);
    rule.updatePseudoCost(0, true, 300.0);
    CHECK(rule.upPseudoCost(1) == 200.0);
    CHECK(rule.downPseudoCost(0) == 100.0);
    // One sample of the four that make a side reliable weighs 0.925.
    CHECK_THAT(rule.estimateCost(0, false), WithinAbs(0.925 * 100.0 + 0.075 * 200.0, 1e-9));
    CHECK(rule.estimateCost(1, true) == 200.0);
    for (Int i = 0; i < 3; ++i) {
        rule.updatePseudoCost(0, false, 100.0);
    }
    CHECK_THAT(rule.estimateCost(0, false), WithinAbs(100.0, 1e-9));

    rule.setScoreMode(BranchScoreMode::LargerGain);
    CHECK(rule.upPseudoCost(1) == 1.0);
    CHECK(rule.estimateCost(0, true) == 300.0);
}

TEST_CASE("Hybrid choice does not depend on the objective's scale", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const Real scale = GENERATE(1.0, 1e4);
    // Column 0 has the larger gain, column 1 the larger product.
    ScriptedBranchProbes solver({{Status::Optimal, scale * 1.0},
                                 {Status::Optimal, scale * 20.0},
                                 {Status::Optimal, scale * 6.0},
                                 {Status::Optimal, scale * 6.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 1);
    CHECK(telemetry.pseudocost_updates_strong == 4);
    // Without a probe the samples alone rank the two columns the same way.
    branching.setStrongBranchProbeBudget(0);
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 1);
}

TEST_CASE("Hybrid probes count a closed side as a cutoff and branch on it", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const Status closed = GENERATE(Status::Infeasible, Status::ObjectiveCutoff);
    const Real gain = GENERATE(50.0, 5e6);  // Also past kStrongInfeasibleGain.
    ScriptedBranchProbes solver(
        {{Status::Optimal, gain}, {Status::Optimal, gain}, {Status::Optimal, 0.0}, {closed, 1.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const auto selection =
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry);
    CHECK(selection.variable == 1);
    CHECK(selection.closed_sides.size() == (closed == Status::ObjectiveCutoff ? 1 : 0));
    CHECK(branching.cutoffs(1, true) == 1);
    CHECK(branching.cutoffs(1, false) == 0);
    CHECK(branching.upReliability(1) == 0);
    CHECK(branching.downReliability(1) == 1);
    CHECK_THAT(branching.averagePseudoCost(), Catch::Matchers::WithinRel(4.0 * gain / 3.0, 1e-12));
    CHECK(telemetry.pseudocost_updates_strong == 3);
}

TEST_CASE("Hybrid counts a probe's closed side toward reliability, not a child's", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(2);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    branching.setReliabilityThreshold(2);
    for (int i = 0; i < 2; ++i) {
        branching.recordProbe({.variable = 0, .up_direction = false, .gain_per_unit = 1.0});
        branching.recordProbe({.variable = 1, .up_direction = false, .gain_per_unit = 1.0});
    }
    for (int i = 0; i < 2; ++i) {
        CHECK_FALSE(branching.isReliable(0));
        branching.recordProbe({.variable = 0, .up_direction = true, .cutoff = true});
        branching.recordOutcome({.variable = 1, .up_direction = true, .cutoff = true});
    }
    // Else a column whose side always closes would be probed at every node.
    CHECK(branching.isReliable(0));
    CHECK(branching.upReliability(0) == 0);
    CHECK(branching.cutoffs(0, true) == 2);
    CHECK_FALSE(branching.isReliable(1));
    CHECK(branching.cutoffs(1, true) == 2);
}

TEST_CASE("Hybrid probes leave no sample without a verdict", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    ScriptedBranchProbes solver({{Status::IterLimit, 10.0},
                                 {Status::IterLimit, 10.0},
                                 {Status::Error},
                                 {Status::Optimal, kInf}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 0);
    CHECK(telemetry.pseudocost_updates_strong == 0);
    for (const Index col : {0, 1}) {
        for (const bool up : {false, true}) {
            CHECK(branching.cutoffs(col, up) == 0);
        }
        CHECK(branching.upReliability(col) + branching.downReliability(col) == 0);
    }
}

TEST_CASE("Strong-branch LP budget lowers the samples a reliable column needs", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(1);
    branching.setReliabilityThreshold(8);
    branching.setSpentLpIterations(0, 1'000'000);
    CHECK(branching.probeReliability() == 8);  // Off by default.

    branching.setStrongBranchLpBudgetEnabled(true);
    CHECK(branching.strongBranchLpBudget() == 25'000);
    CHECK(branching.probeReliability() == 0);
    const auto needed = [&](std::int64_t probes) {
        branching.setSpentLpIterations(80'000, probes);
        return branching.probeReliability();
    };
    CHECK(needed(0) == 8);
    CHECK(branching.strongBranchLpBudget() == 35'000);  // (100,000 + 80,000 / 2) / 4.
    CHECK(needed(17'500) == 8);
    CHECK(needed(26'250) == 4);  // Half way down: 8 - 0.5 * 7, rounded down.
    CHECK(needed(35'000) == 1);
    CHECK(needed(35'001) == 0);
    CHECK(branching.isReliable(0));
    branching.reset(1);
    CHECK(branching.probeReliability() == 8);
}

TEST_CASE("The strong-branch LP budget's share follows the yield", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(1);
    branching.setStrongBranchLpBudgetEnabled(true);
    const auto step = [&](std::int64_t probe_iterations, Int probed, Int paid) {
        branching.setSpentLpIterations(80'000, probe_iterations);
        BranchingTelemetry solve;
        solve.strong_branch_calls = probed;
        solve.strong_branch_paid = paid;
        branching.stepBudgetShare(solve);
        return branching.strongBranchLpBudget();
    };
    CHECK(step(5'000, 10, 10) == 35'000);  // Off by default.

    branching.setBudgetByYield(true);
    CHECK(step(4'999, 10, 10) == 35'000);
    CHECK(step(5'000, 10, 5) == 45'000);
    // Only what came since the last step counts: 5,000 iterations, 4 of 10.
    CHECK(step(9'999, 20, 9) == 45'000);
    CHECK(step(10'000, 20, 9) == 35'000);
    // From 1/32 to all of the search's iterations.
    CHECK(step(15'000, 30, 9) == 30'000);
    CHECK(step(20'000, 40, 9) == 27'500);
    CHECK(step(25'000, 50, 9) == 27'500);
    Int paid = 9;
    for (const std::int64_t budget : {30'000, 35'000, 45'000, 65'000, 105'000, 105'000}) {
        paid += 10;
        CHECK(step(25'000 + 500 * (paid - 9), 41 + paid, paid) == budget);
    }
    CHECK(branching.budgetShareDivisor() == 1);
    branching.reset(1);
    CHECK(branching.budgetShareDivisor() == 8);
    CHECK(step(5'000, 2, 2) == 45'000);
    CHECK(step(10'000, 102, 2) == 35'000);
    branching.reset(1);
    CHECK(step(5'000, 10, 0) == 30'000);
}

TEST_CASE("A selection pays when its probes change the choice or close a side", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode =
        GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Product, BranchScoreMode::Hybrid);
    CAPTURE(static_cast<int>(mode));
    const auto optimal = [](Real objective) { return LpResult{Status::Optimal, objective}; };
    const LpResult infeasible{Status::Infeasible};
    // Column 0 is predicted better by @p cost, column 1 at a cost of 4 a side.
    const auto paid = [&](Real cost, Int samples, const std::vector<LpResult>& results) {
        ReliabilityBranching branching;
        branching.reset(2);
        branching.setScoreMode(mode);
        branching.setReliabilityThreshold(2);
        branching.setStrongBranchLpBudgetEnabled(true);
        branching.setProbeUntilBestReliable(true);
        for (const bool up : {false, true}) {
            branching.updatePseudoCost(0, up, cost);
            for (Int i = 0; i < samples; ++i) {
                branching.updatePseudoCost(1, up, 4.0);
            }
        }
        ScriptedBranchProbes solver(results);
        solver.load(lp);
        BranchingTelemetry telemetry;
        const std::vector<Real> primals = {0.5, 0.5};
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry);
        CHECK(telemetry.strong_branch_calls == 1);
        return telemetry.strong_branch_paid;
    };
    // The predicted column holds, falls behind a probed one, or behind one
    // that needs no probe.
    CHECK(paid(10.0, 1, {optimal(5.0), optimal(5.0)}) == 0);
    CHECK(paid(10.0, 1, {optimal(1.0), optimal(1.0), optimal(1.0), optimal(1.0)}) == 0);
    CHECK(paid(10.0, 1, {optimal(1.0), optimal(1.0), optimal(3.0), optimal(3.0)}) == 1);
    CHECK(paid(10.0, 2, {optimal(1.0), optimal(1.0)}) == 1);
    // A closed side of the predicted column.
    CHECK(paid(10.0, 2, {infeasible, optimal(5.0)}) == 1);
    CHECK(paid(10.0, 2, {optimal(5.0), {Status::ObjectiveCutoff, 9.0}}) == 1);
    // No probe came to an end.
    CHECK(paid(10.0, 1, {{Status::TimeLimit}}) == 0);
}

TEST_CASE("A selection pays by the column that the look-ahead leaves", "[branching]") {
    // The probes prefer column 0, the look-ahead column 2.
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Product);
    const bool lookahead = GENERATE(false, true);
    const Index predicted = GENERATE(0, 2);
    CAPTURE(static_cast<int>(mode), lookahead, predicted);
    const LpProblem lp = vShapedSplitProblem();
    DualSimplexSolver solver;
    solver.load(lp);
    const auto root = solver.solve();
    REQUIRE(root.status == Status::Optimal);
    const auto point = solver.getPrimalValues();
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    branching.setStrongBranchMaxCandidates(3);
    branching.setStrongBranchProbeBudget(6);
    branching.updatePseudoCost(predicted, false, 100.0);
    branching.updatePseudoCost(predicted, true, 100.0);
    BranchingTelemetry telemetry;
    const auto selection = branching.selectWithHistories(
        solver, lp, point, lp.col_lower, lp.col_upper, root.objective, false, telemetry, {},
        {.tree_lookahead_probe_cap = lookahead ? 8 : 0});
    REQUIRE(selection.variable == (lookahead ? 2 : 0));
    CHECK(telemetry.strong_branch_paid == (selection.variable == predicted ? 0 : 1));
}

TEST_CASE("A look-ahead's change pays only above an unprobed prediction", "[branching]") {
    // Columns 0 and 2 are probed at 4 and 3, and look ahead to 5 and 7.
    // Column 1 is predicted best, but comes last as it is less fractional.
    const auto [prediction, lookahead, expected] =
        GENERATE(std::tuple{6.0, false, 0}, std::tuple{6.0, true, 1}, std::tuple{10.0, true, 0});
    CAPTURE(prediction, lookahead);
    const LpProblem lp = vShapedSplitProblem();
    DualSimplexSolver solver;
    solver.load(lp);
    const auto root = solver.solve();
    REQUIRE(root.status == Status::Optimal);
    auto point = solver.getPrimalValues();
    point[1] = 0.95;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::LargerGain);
    branching.setStrongBranchMaxCandidates(3);
    branching.setStrongBranchProbeBudget(4);
    branching.updatePseudoCost(1, false, prediction / 0.95);
    branching.updatePseudoCost(1, true, prediction / 0.95);
    BranchingTelemetry telemetry;
    const auto selection = branching.selectWithHistories(
        solver, lp, point, lp.col_lower, lp.col_upper, root.objective, false, telemetry, {},
        {.tree_lookahead_probe_cap = lookahead ? 8 : 0});
    REQUIRE(selection.variable == (lookahead ? 2 : 0));
    CHECK(telemetry.strong_branch_probes == 4);
    CHECK(telemetry.strong_branch_paid == expected);
}

TEST_CASE("A selection pays on one scale under conflict activity", "[branching]") {
    // Column 0 is predicted at 6, or 11.4 with its conflict weight, and is
    // left unprobed. Column 1 comes first, as it is more fractional.
    auto lp = twoBinaryProbeProblem();
    const auto [gain, expected] = GENERATE(std::pair{8.0, 1}, std::pair{5.0, 0});
    ScriptedBranchProbes solver({{Status::Optimal, gain}, {Status::Optimal, gain}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(2);
    branching.setScoreMode(BranchScoreMode::LargerGain);
    branching.setStrongBranchProbeBudget(2);
    branching.updatePseudoCost(0, false, 6.0 / 0.9);
    branching.updatePseudoCost(0, true, 6.0 / 0.9);
    branching.updatePseudoCost(1, false, 2.0);
    branching.updatePseudoCost(1, true, 2.0);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.9, 0.5};
    const std::vector<Real> activity = {9.0, 1.0};
    const auto selection =
        branching.selectWithBranchTrace(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false,
                                        telemetry, activity, {}, nullptr, nullptr);
    CHECK(selection.variable == 1);
    CHECK(telemetry.strong_branch_probes == 2);
    CHECK(telemetry.strong_branch_paid == expected);
}

TEST_CASE("A selection that ranks again in another score mode pays once", "[branching]") {
    // Column 1 comes first and has a closed side in both passes. The down
    // probe of column 0 ends the first.
    auto lp = twoBinaryProbeProblem();
    ScriptedBranchProbes solver({{Status::Infeasible},
                                 {Status::Optimal, 5.0},
                                 {Status::Optimal, kInf},
                                 {Status::Optimal, 1.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    branching.setStrongBranchProbeBudget(4);
    branching.updatePseudoCost(1, false, 8.0);
    branching.updatePseudoCost(1, true, 8.0);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const bool forced = GENERATE(false, true);
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, forced, telemetry)
              .variable >= 0);
    CHECK(telemetry.strong_branch_probes == 4);
    CHECK(telemetry.strong_branch_calls == 1);
    CHECK(telemetry.strong_branch_paid == 1);
}

TEST_CASE("A side refuted before the pair is probed pays once", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    ReliabilityBranching branching;
    branching.reset(2);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    ScriptedBranchProbes solver(std::vector<LpResult>(1, {Status::Infeasible}));
    solver.load(lp);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    // By propagation, before any probe, or by the first probe.
    const bool propagated = GENERATE(false, true);
    const BranchSideCheck refutes = [&](Index, bool, Real) { return propagated; };
    const auto selection =
        branching.selectWithBranchTrace(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false,
                                        telemetry, {}, {}, nullptr, &refutes);
    CHECK(selection.refuted.has_value());
    CHECK(telemetry.strong_branch_probes == (propagated ? 0 : 1));
    CHECK(telemetry.strong_branch_calls == 1);
    CHECK(telemetry.strong_branch_paid == 1);
}

TEST_CASE("A spent strong-branch LP budget stops all but forced probing", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Hybrid);
    ScriptedBranchProbes solver({{Status::Optimal, 5.0},
                                 {Status::Optimal, 5.0},
                                 {Status::Optimal, 1.0},
                                 {Status::Optimal, 1.0}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setSpentLpIterations(0, 25'001);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const auto select = [&](bool force) {
        return branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, force,
                                telemetry);
    };
    CHECK(select(false).variable >= 0);
    CHECK(telemetry.strong_branch_probes == 0);
    CHECK(telemetry.strong_branch_over_budget == 1);
    CHECK(select(true).variable == 0);
    CHECK(telemetry.strong_branch_probes == 4);
}

TEST_CASE("A deferred selection counts the node's earlier probes as spent", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const bool every = GENERATE(false, true);
    const std::int64_t earlier = GENERATE(0, 25'001);
    CAPTURE(every, earlier);
    ScriptedBranchProbes solver(std::vector<LpResult>(4, {Status::Optimal, 1.0}));
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeEveryUnreliable(every);
    BranchingTelemetry telemetry;
    telemetry.strong_branch_probe_iters = earlier;
    std::vector<StrongBranchPseudocostSample> samples;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching
              .selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, 8, telemetry,
                              samples)
              .variable >= 0);
    CHECK(telemetry.strong_branch_probes == (earlier == 0 ? 4 : 0));
    CHECK(telemetry.strong_branch_over_budget == (earlier == 0 ? 0 : 1));
}

namespace {

// Column 0 is reliable at a cost of 10 a side. Column 1 has one sample a side,
// of other_cost.
ReliabilityBranching untilBestRule(BranchScoreMode mode, Real other_cost) {
    ReliabilityBranching branching;
    branching.reset(2);
    branching.setScoreMode(mode);
    branching.setReliabilityThreshold(2);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeUntilBestReliable(true);
    for (const bool up : {false, true}) {
        branching.updatePseudoCost(0, up, 10.0);
        branching.updatePseudoCost(0, up, 10.0);
        branching.updatePseudoCost(1, up, other_cost);
    }
    return branching;
}

}  // namespace

TEST_CASE("Probing until the best is reliable probes past a reliable column", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced,
                               BranchScoreMode::Product, BranchScoreMode::Hybrid);
    const bool deferred = GENERATE(false, true);
    // What the probes find: more than the reliable column's 5 a side, or less.
    const Real gain = GENERATE(8.0, 1.0);
    CAPTURE(static_cast<int>(mode), deferred, gain);
    const std::vector<Real> primals = {0.5, 0.5};
    const auto select = [&](ReliabilityBranching& branching, BranchingTelemetry& telemetry) {
        ScriptedBranchProbes solver({{Status::Optimal, gain}, {Status::Optimal, gain}});
        solver.load(lp);
        std::vector<StrongBranchPseudocostSample> samples;
        return deferred ? branching.selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                   0.0, 8, telemetry, samples)
                        : branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0,
                                           false, telemetry);
    };

    auto branching = untilBestRule(mode, 20.0);
    BranchingTelemetry telemetry;
    const auto selection = select(branching, telemetry);
    CHECK(telemetry.strong_branch_probes == 2);
    CHECK(selection.variable == (gain > 5.0 ? 1 : 0));
    CHECK(selection.used_reliable_pseudocost == (gain < 5.0));
    CHECK(telemetry.pseudocost_hits == (gain < 5.0 ? 1 : 0));

    // Without the setting, or without the LP budget it needs, the one
    // reliable column ends the probing.
    for (const bool budget : {false, true}) {
        auto off = untilBestRule(mode, 20.0);
        off.setStrongBranchLpBudgetEnabled(budget);
        off.setProbeUntilBestReliable(!budget);
        BranchingTelemetry none;
        CHECK(select(off, none).variable == 0);
        CHECK(none.strong_branch_probes == 0);
    }
    // Nor is there anything to probe when the reliable column scores best.
    auto best = untilBestRule(mode, 5.0);
    BranchingTelemetry none;
    CHECK(select(best, none).variable == 0);
    CHECK(none.strong_branch_probes == 0);
    CHECK(none.strong_branch_calls == 0);
}

TEST_CASE("Probing until the best is reliable settles a column by its probes", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    // Stopped at the iteration limit, the probes leave Hybrid mode no sample.
    ScriptedBranchProbes solver({{Status::IterLimit, 8.0}, {Status::IterLimit, 8.0}});
    solver.load(lp);
    auto branching = untilBestRule(BranchScoreMode::Hybrid, 20.0);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 1);
    CHECK(telemetry.strong_branch_probes == 2);
    CHECK(branching.upReliability(1) == 1);
}

TEST_CASE("Probing until the best is reliable stops once a probed column leads", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Hybrid);
    const std::vector<Real> primals = {0.5, 0.5};
    const auto probes = [&](std::vector<LpResult> results) {
        ScriptedBranchProbes solver(std::move(results));
        solver.load(lp);
        ReliabilityBranching branching;
        branching.reset(lp.num_cols);
        branching.setScoreMode(mode);
        branching.setStrongBranchLpBudgetEnabled(true);
        branching.setProbeUntilBestReliable(true);
        // Column 0 is predicted at 10 a side and column 1 at 5, both unreliable.
        for (const bool up : {false, true}) {
            branching.updatePseudoCost(0, up, 20.0);
            branching.updatePseudoCost(1, up, 10.0);
        }
        BranchingTelemetry telemetry;
        const auto selection = branching.select(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                0.0, false, telemetry);
        return std::pair{selection.variable, telemetry.strong_branch_probes};
    };
    CHECK(probes({{Status::Optimal, 8.0}, {Status::Optimal, 8.0}}) == std::pair{0, 2});
    CHECK(probes({{Status::Optimal, 1.0},
                  {Status::Optimal, 1.0},
                  {Status::Optimal, 4.0},
                  {Status::Optimal, 4.0}}) == std::pair{1, 4});
    // The first pair spends the LP budget, so column 1 goes by its prediction.
    CHECK(probes({{Status::Optimal, 1.0, 20'000}, {Status::Optimal, 1.0, 5'001}}) ==
          std::pair{1, 2});
    // A closed side leads in both modes.
    CHECK(probes({{Status::Infeasible}, {Status::Optimal, 0.0}}) == std::pair{0, 2});
}

TEST_CASE("Probing every unreliable column goes below a reliable one", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced,
                               BranchScoreMode::Product, BranchScoreMode::Hybrid);
    const bool deferred = GENERATE(false, true);
    // What the probes of column 1 find: more than the reliable column's 5 a
    // side, or less.
    const Real gain = GENERATE(8.0, 1.0);
    CAPTURE(static_cast<int>(mode), deferred, gain);
    const std::vector<Real> primals = {0.5, 0.5};
    const auto select = [&](const ReliabilityBranching& rule, BranchingTelemetry& telemetry) {
        auto branching = rule;
        ScriptedBranchProbes solver({{Status::Optimal, gain}, {Status::Optimal, gain}});
        solver.load(lp);
        std::vector<StrongBranchPseudocostSample> samples;
        return deferred ? branching.selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                   0.0, 8, telemetry, samples)
                        : branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0,
                                           false, telemetry);
    };
    // Column 1 is predicted below column 0, so probing until the best is
    // reliable leaves it alone.
    auto branching = untilBestRule(mode, 5.0);
    BranchingTelemetry best;
    CHECK(select(branching, best).variable == 0);
    CHECK(best.strong_branch_probes == 0);

    branching.setProbeUntilBestReliable(false);
    branching.setProbeEveryUnreliable(true);
    BranchingTelemetry every;
    CHECK(select(branching, every).variable == (gain > 5.0 ? 1 : 0));
    CHECK(every.strong_branch_probes == 2);

    // Not without the LP budget, nor once it is spent.
    auto no_budget = branching;
    no_budget.setStrongBranchLpBudgetEnabled(false);
    branching.setSpentLpIterations(0, 25'001);
    for (const auto& rule : {no_budget, branching}) {
        BranchingTelemetry none;
        select(rule, none);
        CHECK(none.strong_branch_probes == 0);
    }
}

TEST_CASE("Probing every unreliable column counts probes at the iteration limit", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const std::vector<Real> primals = {0.5, 0.5};
    const bool every = GENERATE(false, true);
    CAPTURE(every);
    auto branching = untilBestRule(BranchScoreMode::Hybrid, 20.0);
    branching.setProbeEveryUnreliable(every);
    const Real average = branching.averagePseudoCost();
    const auto probes = [&] {
        ScriptedBranchProbes solver({{Status::IterLimit, 8.0}, {Status::IterLimit, 8.0}});
        solver.load(lp);
        BranchingTelemetry telemetry;
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry);
        CHECK(telemetry.pseudocost_updates_strong == 0);
        return telemetry.strong_branch_probes;
    };
    CHECK(probes() == 2);
    // Counted, the two probes complete column 1's two samples a side, without
    // a cost of their own.
    CHECK(branching.isReliable(1) == every);
    CHECK(branching.upReliability(1) == 1);
    CHECK(branching.averagePseudoCost() == average);
    CHECK(probes() == (every ? 0 : 2));
    branching.reset(2);
    CHECK_FALSE(branching.isReliable(1));
}

TEST_CASE("Probing every unreliable column goes past the default budget and shortlist",
          "[branching]") {
    constexpr Index kCols = 120;
    LpProblem lp;
    lp.num_cols = kCols;
    lp.obj.assign(kCols, 0.0);
    lp.col_lower.assign(kCols, 0.0);
    lp.col_upper.assign(kCols, 1.0);
    lp.col_type.assign(kCols, VarType::Binary);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, kCols, std::vector<Triplet>{{0, 0, 1.0}});
    const std::vector<Real> primals(kCols, 0.5);
    ScriptedBranchProbes solver(std::vector<LpResult>(2 * kCols, {Status::Optimal, 1.0}));
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(kCols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeEveryUnreliable(true);
    BranchingTelemetry telemetry;
    branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry);
    CHECK(telemetry.strong_branch_probes == ReliabilityBranching::kEveryProbeBudget);
}

TEST_CASE("Probing the rivals goes by the spread of the gains", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced,
                               BranchScoreMode::Product, BranchScoreMode::Hybrid);
    const bool deferred = GENERATE(false, true);
    CAPTURE(static_cast<int>(mode), deferred);
    const std::vector<Real> primals = {0.5, 0.5};
    // The probes of a selection on these costs, the same on both sides.
    const auto probes = [&](const std::vector<Real>& first, const std::vector<Real>& second,
                            Int threshold, bool budget = true, std::int64_t spent = 0) {
        ReliabilityBranching branching;
        branching.reset(2);
        branching.setScoreMode(mode);
        branching.setReliabilityThreshold(threshold);
        branching.setStrongBranchLpBudgetEnabled(budget);
        branching.setProbeRivals(true);
        branching.setSpentLpIterations(0, spent);
        for (const bool up : {false, true}) {
            for (const Real cost : first) {
                branching.updatePseudoCost(0, up, cost);
            }
            for (const Real cost : second) {
                branching.updatePseudoCost(1, up, cost);
            }
        }
        ScriptedBranchProbes solver(std::vector<LpResult>(4, {Status::Optimal, 6.0}));
        solver.load(lp);
        BranchingTelemetry telemetry;
        std::vector<StrongBranchPseudocostSample> samples;
        const auto selection =
            deferred ? branching.selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper,
                                                0.0, 8, telemetry, samples)
                     : branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false,
                                        telemetry);
        CHECK(selection.variable >= 0);
        return telemetry.strong_branch_probes;
    };
    const std::vector<Real> steady = {10.0, 10.0, 10.0, 10.0};
    const std::vector<Real> spread = {2.0, 18.0, 2.0, 18.0};
    const std::vector<Real> low = {5.0, 5.0, 5.0, 5.0};
    // Beaten for sure, column 1 leaves column 0 alone, at any count.
    CHECK(probes(steady, low, 8) == 0);
    // The same means are too close with this spread, and with equal gains.
    CHECK(probes(spread, low, 2) == 4);
    CHECK(probes(steady, steady, 2) == 4);
    // One sample has no spread, so the count decides.
    CHECK(probes(steady, {5.0}, 1) == 0);
    CHECK(probes(steady, {5.0}, 2) == 4);
    // So it does when the best column has no sample: it alone is probed.
    CHECK(probes({}, {0.1, 0.1, 0.1, 0.1}, 4) == 2);
    // Without the LP budget the count decides, and over it nothing is probed.
    CHECK(probes(spread, low, 2, false) == 0);
    CHECK(probes(spread, low, 2, true, 25'001) == 0);
    // T is 1.42 and 1.46, about the quantile of 1.440 at 6 degrees of freedom.
    CHECK(probes({6.0, 14.0, 6.0, 14.0}, std::vector<Real>(4, 6.72), 2) == 4);
    CHECK(probes({6.0, 14.0, 6.0, 14.0}, std::vector<Real>(4, 6.62), 2) == 0);
}

TEST_CASE("Probing the rivals tests the gains of each side", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    // The samples of column 1, by side, and its LP value.
    const auto probes = [&](const std::vector<Real>& down, const std::vector<Real>& up,
                            Real value) {
        ReliabilityBranching branching;
        branching.reset(2);
        branching.setScoreMode(BranchScoreMode::Hybrid);
        branching.setStrongBranchLpBudgetEnabled(true);
        branching.setProbeRivals(true);
        for (std::size_t i = 0; i < 4; ++i) {
            branching.updatePseudoCost(0, false, 10.0);
            branching.updatePseudoCost(0, true, 10.0);
            branching.updatePseudoCost(1, false, down[i]);
            branching.updatePseudoCost(1, true, up[i]);
        }
        ScriptedBranchProbes solver(std::vector<LpResult>(4, {Status::Optimal, 6.0}));
        solver.load(lp);
        BranchingTelemetry telemetry;
        const std::vector<Real> primals = {0.5, value};
        CHECK(
            branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
                .variable >= 0);
        return telemetry.strong_branch_probes;
    };
    const std::vector<Real> even(4, 9.0);
    const std::vector<Real> spread = {1.0, 17.0, 1.0, 17.0};
    // Beaten for sure on one side is beaten.
    CHECK(probes(spread, spread, 0.5) == 4);
    CHECK(probes(spread, even, 0.5) == 0);
    CHECK(probes(even, spread, 0.5) == 0);
    // At 0.8 costs of 6.25 down and 25 up are gains of 5 a side, as column 0's.
    CHECK(probes(std::vector<Real>(4, 6.25), std::vector<Real>(4, 25.0), 0.8) == 4);
    CHECK(probes(std::vector<Real>(4, 25.0), std::vector<Real>(4, 6.25), 0.8) == 0);
}

TEST_CASE("Probing the rivals ends where probes stop at the iteration limit", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    // The other modes take a cost sample from such a probe.
    const auto mode = GENERATE(BranchScoreMode::Product, BranchScoreMode::Hybrid);
    CAPTURE(static_cast<int>(mode));
    ReliabilityBranching branching;
    branching.reset(2);
    branching.setScoreMode(mode);
    branching.setReliabilityThreshold(2);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeRivals(true);
    for (const Real cost : {2.0, 18.0}) {
        for (const bool up : {false, true}) {
            branching.updatePseudoCost(0, up, cost);
            branching.updatePseudoCost(1, up, cost);
        }
    }
    const std::vector<Real> primals = {0.5, 0.5};
    const auto probes = [&] {
        ScriptedBranchProbes solver(std::vector<LpResult>(4, {Status::IterLimit, 8.0}));
        solver.load(lp);
        BranchingTelemetry telemetry;
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry);
        return telemetry.strong_branch_probes;
    };
    CHECK(probes() == 4);
    CHECK(probes() == 4);
    CHECK(probes() == 0);
    CHECK(branching.upReliability(0) == 2);
}

TEST_CASE("Without probes the rivals leave the choice to the counts", "[branching]") {
    LpProblem lp;
    lp.num_cols = 3;
    lp.obj.assign(3, 0.0);
    lp.col_lower.assign(3, 0.0);
    lp.col_upper.assign(3, 1.0);
    lp.col_type.assign(3, VarType::Binary);
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    lp.matrix = SparseMatrix(1, 3, std::vector<Triplet>{{0, 0, 1.0}});
    ReliabilityBranching branching;
    branching.reset(3);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    branching.setReliabilityThreshold(2);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeRivals(true);
    branching.setStrongBranchProbeBudget(0);
    // Column 1 is a rival of column 0, and only column 2 is beaten.
    const std::vector<std::vector<Real>> costs = {{6.0, 14.0}, {5.0, 13.0}, {0.5, 0.5}};
    for (Index col = 0; col < 3; ++col) {
        for (const Real cost : costs[static_cast<std::size_t>(col)]) {
            branching.updatePseudoCost(col, false, cost);
            branching.updatePseudoCost(col, true, cost);
        }
    }
    ScriptedBranchProbes solver(std::vector<LpResult>{});
    solver.load(lp);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry)
              .variable == 0);
    CHECK(telemetry.strong_branch_probes == 0);
}

TEST_CASE("Look-ahead leaves a pair alone that a reliable column outscores", "[branching]") {
    // Column 0 probes at (4, 4) and column 2 at (0.25, 3), which the look-ahead
    // prefers. Column 1 is reliable at half of its cost a side, between or below.
    const LpProblem lp = vShapedSplitProblem();
    const bool between = GENERATE(false, true);
    CAPTURE(between);
    DualSimplexSolver simplex;
    simplex.load(lp);
    const auto parent = simplex.solve();
    REQUIRE(parent.status == Status::Optimal);

    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setReliabilityThreshold(1);
    branching.setPseudocostFallback(100.0);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeUntilBestReliable(true);
    for (const bool up : {false, true}) {
        branching.updatePseudoCost(1, up, between ? 7.0 : 1.0);
    }
    BranchingTelemetry telemetry;
    const auto selection = branching.selectWithHistories(
        simplex, lp, simplex.getPrimalValues(), lp.col_lower, lp.col_upper, parent.objective, false,
        telemetry, {}, {.tree_lookahead_probe_cap = 8});
    CHECK(telemetry.strong_branch_probes == 4);
    CHECK(telemetry.tree_lookahead.comparisons == (between ? 0 : 1));
    CHECK(selection.variable == (between ? 0 : 2));
}

TEST_CASE("Probing until the best is reliable keeps a product pass's probes", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    // What column 1's probes find: more than column 0's 1 a side, or less, where
    // its prediction of 5, reliable once the budget is spent, must not count.
    const auto [down, up_gain, expected] =
        GENERATE(std::tuple{kInf, 4.0, 1}, std::tuple{-kInf, 0.5, 0});
    CAPTURE(down);
    // Column 0 is predicted best, and probed first. The non-finite gain of
    // column 1 ends the product pass, with the LP budget spent by then.
    ScriptedBranchProbes solver({{Status::Optimal, 1.0, 5'000},
                                 {Status::Optimal, 1.0, 5'000},
                                 {Status::Optimal, down, 20'000},
                                 {Status::Optimal, up_gain}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Product);
    branching.setStrongBranchLpBudgetEnabled(true);
    branching.setProbeUntilBestReliable(true);
    for (const bool up : {false, true}) {
        branching.updatePseudoCost(0, up, 20.0);
        branching.updatePseudoCost(1, up, 10.0);
    }
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    const auto selection =
        branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, false, telemetry);
    CHECK(selection.variable == expected);
    CHECK_FALSE(selection.used_reliable_pseudocost);
    CHECK(telemetry.strong_branch_probes == 4);
}

TEST_CASE("Hybrid keeps a closed down side when the up probe runs out of time", "[branching]") {
    auto lp = twoBinaryProbeProblem();
    ScriptedBranchProbes solver({{Status::Optimal, 5.0},
                                 {Status::Optimal, 5.0},
                                 {Status::Infeasible},
                                 {Status::TimeLimit}});
    solver.load(lp);
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    BranchingTelemetry telemetry;
    const std::vector<Real> primals = {0.5, 0.5};
    CHECK(branching.select(solver, lp, primals, lp.col_lower, lp.col_upper, 0.0, true, telemetry)
              .variable == 1);
    CHECK(branching.cutoffs(1, false) == 1);
}

TEST_CASE("Hybrid mode learns cutoffs and gains from children as HiGHS does", "[branching]") {
    ReliabilityBranching branching;
    branching.reset(3);
    branching.setScoreMode(BranchScoreMode::Hybrid);
    BranchingTelemetry telemetry;
    BnbNode parent;
    parent.lp_bound = 10.0;
    const auto [down, up] = createChildren(std::move(parent), 1, 2.5);

    for (const Status status : {Status::Infeasible, Status::ObjectiveCutoff}) {
        CHECK_FALSE(branching.updateFromChild(
            TreePseudocostSample::fromChild(down, status, 12.0, status != Status::Infeasible),
            telemetry));
    }
    CHECK(branching.cutoffs(1, false) == 2);
    CHECK(branching.downReliability(1) == 0);
    CHECK(telemetry.pseudocost_tree_skipped == 2);
    // An optimal LP past the cutoff is a gain, not a cutoff.
    CHECK(branching.updateFromChild(
        TreePseudocostSample::fromChild(up, Status::Optimal, 13.0, true), telemetry));
    CHECK(branching.cutoffs(1, true) == 0);
    CHECK(branching.upPseudoCost(1) == 6.0);
    // A child whose LP stopped early says nothing.
    CHECK_FALSE(branching.updateFromChild(
        TreePseudocostSample::fromChild(up, Status::IterLimit, 11.0), telemetry));
    CHECK(branching.cutoffs(1, true) == 0);

    branching.recordOutcome({1, true, true, 4});
    CHECK(branching.cutoffs(1, true) == 1);
}

TEST_CASE("pseudocostNodeEstimate matches the hand-computed sum", "[branching][search]") {
    LpProblem problem;
    problem.num_cols = 3;
    problem.col_type = {VarType::Integer, VarType::Binary, VarType::Continuous};
    problem.col_lower = {0.0, 0.0, 0.0};
    problem.col_upper = {10.0, 1.0, 10.0};

    ReliabilityBranching rule;
    rule.reset(problem.num_cols);
    rule.setPseudocostFallback(3.0);
    rule.updatePseudoCost(0, /*up_direction=*/false, 2.0);  // down cost of x0 = 2
    rule.updatePseudoCost(1, /*up_direction=*/true, 4.0);   // up cost of x1 = 4

    // x0 = 1.25: min(0.25 * 2.0, 0.75 * 3.0) = 0.5   (up unobserved -> fallback)
    // x1 = 0.50: min(0.50 * 3.0, 0.50 * 4.0) = 1.5   (down unobserved -> fallback)
    // x2 continuous -> skipped.
    const std::vector<Real> primals = {1.25, 0.5, 0.75};
    const Real estimate = pseudocostNodeEstimate(rule, problem, primals, 10.0);
    CHECK_THAT(estimate, Catch::Matchers::WithinAbs(12.0, 1e-12));
}

TEST_CASE("pseudocostNodeEstimate is the LP bound without fractional variables",
          "[branching][search]") {
    LpProblem problem;
    problem.num_cols = 2;
    problem.col_type = {VarType::Integer, VarType::Continuous};
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {10.0, 10.0};

    ReliabilityBranching rule;
    rule.reset(problem.num_cols);

    const std::vector<Real> primals = {3.0, 1.5};
    CHECK_THAT(pseudocostNodeEstimate(rule, problem, primals, -7.5),
               Catch::Matchers::WithinAbs(-7.5, 1e-12));

    // A non-finite LP bound is passed through untouched (no NaN arithmetic).
    const std::vector<Real> fractional = {3.5, 1.5};
    CHECK(pseudocostNodeEstimate(rule, problem, fractional, -kInf) == -kInf);
}

namespace {

// A multi-row knapsack whose LP relaxation leaves several binaries
// fractional, for strong branching over more than one candidate.
LpProblem plannedProbeKnapsack(Index rows = 5, Index cols = 12) {
    LpProblem lp;
    lp.num_cols = cols;
    lp.num_rows = rows;
    lp.col_lower.assign(cols, 0.0);
    lp.col_upper.assign(cols, 1.0);
    lp.col_type.assign(cols, VarType::Binary);
    std::uint32_t state = 12345;
    const auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<Real>((state >> 16) % 17 + 3);
    };
    lp.obj.resize(cols);
    for (auto& c : lp.obj) {
        c = -next();
    }
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        Real total = 0.0;
        for (Index j = 0; j < cols; ++j) {
            const Real a = next();
            total += a;
            entries.push_back({i, j, a});
        }
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(std::floor(total / 2.5));
    }
    lp.matrix = SparseMatrix(rows, cols, entries);
    return lp;
}

struct PlannedProbeRun {
    Index variable = -1;
    BranchingTelemetry telemetry;
    BranchingTelemetry deferred_telemetry;
    std::vector<StrongBranchPseudocostSample> deferred_samples;
    Index deferred_variable = -1;
    std::vector<Real> up_pseudocost;
    std::vector<Real> down_pseudocost;
};

// With replay_pass, the deferred call alone runs, against a node objective
// of minus infinity: every probe gain is then non-finite, so a product pass
// stops at its first probe and the larger-gain replay pass reads its cache.
PlannedProbeRun runPlannedProbes(BranchScoreMode mode, Int lookahead_cap, Int threads,
                                 bool replay_pass = false, ProbeStart start = ProbeStart::Basis,
                                 bool drop_factors = false, bool until_best = false) {
    const LpProblem lp = plannedProbeKnapsack();
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    const auto primals = solver.getPrimalValues();
    Int fractional = 0;
    for (const Real x : primals) {
        fractional += std::abs(x - std::round(x)) > 1e-6;
    }
    REQUIRE(fractional >= 3);

    PlannedProbeRun run;
    ReliabilityBranching branching;
    branching.reset(lp.num_cols);
    branching.setScoreMode(mode);
    branching.setStrongBranchProbeBudget(16);
    branching.setStrongBranchProbeThreads(threads);
    branching.setProbeStart(start);
    branching.setStrongBranchLpBudgetEnabled(until_best);
    branching.setProbeUntilBestReliable(until_best);
    if (until_best) {
        // Unprobed columns are predicted above what a probe finds, so that one
        // probed pair does not end the selection.
        branching.setPseudocostFallback(1e3);
    }

    const Real node_objective = replay_pass ? -kInf : result.objective;
    run.deferred_variable =
        branching
            .selectDeferred(solver, lp, primals, lp.col_lower, lp.col_upper, node_objective, 16,
                            run.deferred_telemetry, run.deferred_samples)
            .variable;
    if (replay_pass) {
        return run;
    }

    BranchSelectionHistories histories;
    histories.tree_lookahead_probe_cap = lookahead_cap;
    if (drop_factors) {
        const auto basis = solver.getBasis();
        std::vector<BasisStatus> slack(basis.size(), BasisStatus::AtLower);
        std::fill(slack.begin() + lp.num_cols, slack.end(), BasisStatus::Basic);
        solver.setBasis(slack);
        solver.setBasis(basis);
    }
    run.variable = branching
                       .selectWithHistories(solver, lp, primals, lp.col_lower, lp.col_upper,
                                            result.objective, false, run.telemetry, {}, histories)
                       .variable;
    for (Index j = 0; j < lp.num_cols; ++j) {
        run.up_pseudocost.push_back(branching.upPseudoCost(j));
        run.down_pseudocost.push_back(branching.downPseudoCost(j));
    }
    return run;
}

}  // namespace

TEST_CASE("The strong-branch budget's share steps during a solve", "[branching][mip]") {
    // Most of its selections pay. About 12,000 probe iterations.
    const LpProblem lp = plannedProbeKnapsack(20, 70);
    struct Run {
        MipResult result;
        BranchingTelemetry branching;
        std::string share;
    };
    const auto solve = [&](bool by_yield, Int threads) {
        MipSolver solver;
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setGapTolerance(0.0);
        solver.setNumThreads(threads);
        solver.setStrongBranchLpBudgetEnabled(true);
        solver.setProbeEveryUnreliable(true);
        solver.setStrongBranchReliability(50);
        solver.setStrongBranchBudgetByYield(by_yield);
        solver.load(lp);
        Run run;
        const auto log = mipx::test::loggedBy([&] { run.result = solver.solve(); });
        run.branching = solver.getBranchingStats();
        const std::string key = " share=";
        if (const auto at = log.find(key); at != std::string::npos) {
            const auto from = at + key.size();
            run.share = log.substr(from, log.find('\n', from) - from);
        }
        return run;
    };
    const auto off = solve(false, 1);
    REQUIRE(off.result.status == Status::Optimal);
    CHECK(off.share.empty());
    for (const Int threads : {1, 2}) {
        CAPTURE(threads);
        const auto run = solve(true, threads);
        REQUIRE(run.result.status == Status::Optimal);
        CHECK(std::abs(run.result.objective - off.result.objective) < 1e-6);
        CHECK(run.branching.strong_branch_probe_iters >= ReliabilityBranching::kYieldPeriod);
        CHECK(run.branching.strong_branch_paid <= run.branching.strong_branch_calls);
        CHECK_FALSE(run.share.empty());
        CHECK(run.share != "1/8");
        // The rounds of several threads repeat too.
        const auto again = solve(true, threads);
        CHECK(again.share == run.share);
        CHECK(again.result.nodes == run.result.nodes);
        CHECK(again.branching.strong_branch_paid == run.branching.strong_branch_paid);
        CHECK(again.branching.strong_branch_probe_iters == run.branching.strong_branch_probe_iters);
    }
}

TEST_CASE("Planned strong-branch probes select and record the same at 1 and 4 threads",
          "[branching]") {
    const auto mode = GENERATE(BranchScoreMode::LargerGain, BranchScoreMode::Balanced,
                               BranchScoreMode::Product, BranchScoreMode::Hybrid);
    const Int lookahead_cap = GENERATE(0, 6);
    const bool until_best = GENERATE(false, true);
    CAPTURE(static_cast<int>(mode), lookahead_cap, until_best);
    const auto run = [&](Int threads) {
        return runPlannedProbes(mode, lookahead_cap, threads, false, ProbeStart::Basis, false,
                                until_best);
    };
    const auto one = run(1);
    const auto four = run(4);
    if (until_best) {
        // A plan holds what the loop asks for next, so nothing is probed twice
        // or in vain, and the serial probes are the same ones.
        const auto serial = run(0);
        CHECK(serial.variable == one.variable);
        CHECK(serial.deferred_variable == one.deferred_variable);
        CHECK(serial.telemetry.strong_branch_probes == one.telemetry.strong_branch_probes);
        CHECK(serial.deferred_samples.size() == one.deferred_samples.size());
    }

    CHECK(one.variable >= 0);
    CHECK(one.telemetry.strong_branch_probes > 2);
    CHECK(four.variable == one.variable);
    CHECK(four.deferred_variable == one.deferred_variable);
    CHECK(four.telemetry.strong_branch_probes == one.telemetry.strong_branch_probes);
    CHECK(four.telemetry.strong_branch_probe_iters == one.telemetry.strong_branch_probe_iters);
    CHECK(four.telemetry.pseudocost_updates_strong == one.telemetry.pseudocost_updates_strong);
    CHECK(four.telemetry.strong_branch_paid == one.telemetry.strong_branch_paid);
    CHECK(four.deferred_telemetry.strong_branch_paid == one.deferred_telemetry.strong_branch_paid);
    CHECK(one.deferred_telemetry.strong_branch_paid <= 1);
    CHECK(four.telemetry.tree_lookahead.lp_solves == one.telemetry.tree_lookahead.lp_solves);
    CHECK((one.telemetry.tree_lookahead.lp_solves > 0) == (lookahead_cap > 0));
    CHECK(one.telemetry.strong_branch_unplanned_probes == 0);
    CHECK(one.deferred_telemetry.strong_branch_unplanned_probes == 0);
    CHECK(four.telemetry.strong_branch_unplanned_probes == 0);
    CHECK(four.deferred_telemetry.strong_branch_unplanned_probes == 0);
    REQUIRE(four.deferred_samples.size() == one.deferred_samples.size());
    CHECK_FALSE(one.deferred_samples.empty());
    for (std::size_t i = 0; i < one.deferred_samples.size(); ++i) {
        CHECK(four.deferred_samples[i].variable == one.deferred_samples[i].variable);
        CHECK(four.deferred_samples[i].up_direction == one.deferred_samples[i].up_direction);
        CHECK(four.deferred_samples[i].gain_per_unit == one.deferred_samples[i].gain_per_unit);
    }
    CHECK(four.up_pseudocost == one.up_pseudocost);
    CHECK(four.down_pseudocost == one.down_pseudocost);
}

TEST_CASE("Planned strong-branch probes plan the replay pass from its cache", "[branching]") {
    const auto one = runPlannedProbes(BranchScoreMode::Product, 0, 1, true);
    const auto four = runPlannedProbes(BranchScoreMode::Product, 0, 4, true);

    // The product pass plans every candidate's pair and consumes only its
    // first probe, which it caches; the replay pass plans every pair again
    // but that cached probe. An odd total shows the replay read the cache.
    // (Non-finite gains record no samples, so both lists stay empty.)
    CHECK(one.deferred_telemetry.strong_branch_probes > 2);
    CHECK(one.deferred_telemetry.strong_branch_probes % 2 == 1);
    CHECK(one.deferred_telemetry.strong_branch_unplanned_probes == 0);
    CHECK(four.deferred_telemetry.strong_branch_unplanned_probes == 0);
    CHECK(four.deferred_variable == one.deferred_variable);
    CHECK(four.deferred_telemetry.strong_branch_probes ==
          one.deferred_telemetry.strong_branch_probes);
    REQUIRE(four.deferred_samples.size() == one.deferred_samples.size());
    for (std::size_t i = 0; i < one.deferred_samples.size(); ++i) {
        CHECK(four.deferred_samples[i].variable == one.deferred_samples[i].variable);
        CHECK(four.deferred_samples[i].up_direction == one.deferred_samples[i].up_direction);
        CHECK(four.deferred_samples[i].gain_per_unit == one.deferred_samples[i].gain_per_unit);
    }
}

TEST_CASE("Probing until the best is reliable solves no probe of a product pass twice",
          "[branching]") {
    const Int threads = GENERATE(0, 1, 4);
    CAPTURE(threads);
    const auto run = runPlannedProbes(BranchScoreMode::Product, 0, threads, true, ProbeStart::Basis,
                                      false, true);
    // The first pair's gains are infinite, so nothing is predicted above it.
    CHECK(run.deferred_telemetry.strong_branch_probes == 2);
    CHECK(run.deferred_telemetry.strong_branch_unplanned_probes == 0);
    CHECK(run.deferred_variable >= 0);
}

TEST_CASE("Strong-branch probes from kept factors choose and record as from the basis",
          "[branching][kept_basis]") {
    const auto start = GENERATE(ProbeStart::Factors, ProbeStart::FactorsAndWeights);
    const Int threads = GENERATE(0, 1, 4);
    const Int lookahead_cap = GENERATE(0, 6);
    CAPTURE(static_cast<int>(start), threads, lookahead_cap);
    const auto basis = runPlannedProbes(BranchScoreMode::LargerGain, lookahead_cap, threads, false);
    const auto kept =
        runPlannedProbes(BranchScoreMode::LargerGain, lookahead_cap, threads, false, start);

    CHECK(kept.variable == basis.variable);
    CHECK(kept.deferred_variable == basis.deferred_variable);
    CHECK(kept.telemetry.strong_branch_probes == basis.telemetry.strong_branch_probes);
    for (std::size_t j = 0; j < basis.up_pseudocost.size(); ++j) {
        CHECK_THAT(kept.up_pseudocost[j], Catch::Matchers::WithinAbs(basis.up_pseudocost[j], 1e-7));
        CHECK_THAT(kept.down_pseudocost[j],
                   Catch::Matchers::WithinAbs(basis.down_pseudocost[j], 1e-7));
    }
    CHECK(basis.telemetry.strong_branch_kept_starts == 0);
    CHECK(basis.telemetry.strong_branch_refactors >= basis.telemetry.strong_branch_probes);
    CHECK(kept.telemetry.strong_branch_kept_starts == kept.telemetry.strong_branch_probes);
    CHECK(kept.telemetry.strong_branch_refactors < basis.telemetry.strong_branch_refactors);
}

TEST_CASE("Planned strong-branch probes count the factorization they share once",
          "[branching][kept_basis]") {
    const Int threads = GENERATE(1, 4);
    const auto run =
        runPlannedProbes(BranchScoreMode::LargerGain, 0, threads, false, ProbeStart::Factors, true);
    REQUIRE(run.telemetry.strong_branch_planned_probes > 2);
    CHECK(run.telemetry.strong_branch_kept_starts == run.telemetry.strong_branch_probes);
    CHECK(run.telemetry.strong_branch_refactors == 1);
}
