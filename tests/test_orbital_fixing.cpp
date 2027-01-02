#include "mipx/bound_conflict.h"
#include "mipx/bound_reasons.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/orbital_fixing_propagator.h"
#include "mipx/sparse_matrix.h"
#include "mipx/symmetry_detection.h"
#include "symmetric_models.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::symmetric_models;

namespace {

/// A propagator over `num_cols` columns of one type and bounds.
OrbitalFixingPropagator propagator(const std::vector<ColumnPermutation>& generators, Index num_cols,
                                   Real upper = 1.0, VarType type = VarType::Binary) {
    const std::vector<Real> lower(static_cast<std::size_t>(num_cols), 0.0);
    const std::vector<Real> uppers(static_cast<std::size_t>(num_cols), upper);
    const std::vector<VarType> types(static_cast<std::size_t>(num_cols), type);
    OrbitalFixingPropagator prop;
    prop.load(generators, lower, uppers, types);
    return prop;
}

/// The permutation of a product of disjoint cycles.
ColumnPermutation cycles(const std::vector<std::vector<Index>>& of) {
    ColumnPermutation gen;
    for (const auto& cycle : of) {
        for (std::size_t k = 0; k < cycle.size(); ++k) {
            gen.cols.push_back(cycle[k]);
            gen.images.push_back(cycle[(k + 1) % cycle.size()]);
        }
    }
    return gen;
}

BranchDecision atMost(Index col, Real bound) {
    return {col, bound, true, 1};
}
BranchDecision atLeast(Index col, Real bound) {
    return {col, bound, false, 1};
}

struct Applied {
    OrbitalFixingPropagator::Result result;
    std::vector<Real> upper;
    std::vector<Index> tightened;
};

/// Apply at a node whose bounds are the model's tightened by the path.
Applied applyAt(const OrbitalFixingPropagator& prop, const std::vector<BranchDecision>& path,
                Index num_cols, Real model_upper = 1.0,
                std::vector<std::pair<Index, Real>> raised_lower = {}) {
    std::vector<Real> lower(static_cast<std::size_t>(num_cols), 0.0);
    Applied out;
    out.upper.assign(static_cast<std::size_t>(num_cols), model_upper);
    for (const auto& d : path) {
        if (d.is_upper) {
            out.upper[d.variable] = std::min(out.upper[d.variable], d.bound);
        } else {
            lower[d.variable] = std::max(lower[d.variable], d.bound);
        }
    }
    for (const auto& [col, value] : raised_lower) {
        lower[col] = value;
    }
    OrbitalFixingPropagator::Scratch scratch;
    out.result = prop.apply(path, lower, out.upper, out.tightened, scratch);
    return out;
}

/// What one solve with fixing on did. No small model reaches the in-tree
/// cutoff: a path column cannot cause it (a kept generator maps B1 onto B1),
/// only a lower bound raised globally after detection can, so the propagator
/// test above covers it.
struct FixingCounts {
    std::int64_t nodes = 0;
    std::int64_t conflicts = 0;
    std::int64_t restarts = 0;
};

MipResult solveModel(const LpProblem& lp, bool orbital_fixing, const TreeSettings& settings,
                     FixingCounts* counts = nullptr, bool automatic = false) {
    MipSolver solver;
    solver.setAutoOrbitalFixing(automatic);
    solver.setVerbose(false);
    solver.setPresolve(settings.presolve);
    solver.setCutsEnabled(settings.presolve);
    solver.setNumThreads(settings.threads);
    solver.setParallelConflicts(settings.shared_conflicts);
    if (settings.conflict_options) {
        solver.setConflictRestartThreshold(1);
        // A restart needs more open nodes than it keeps: two, not 32.
        solver.setRestartControls(1 << 20, 2);
    }
    if (settings.conflict_options || settings.shared_conflicts) {
        solver.setBoundConflictLearningEnabled(true);
        solver.setConflictRayShorteningEnabled(true);
        solver.setConflictLpProofsEnabled(true);
    }
    solver.setOrbitalFixing(orbital_fixing);
    solver.load(lp);
    MipResult result = solver.solve();
    if (counts != nullptr) {
        counts->nodes = solver.getSymmetryStats().orbital_fixing_nodes;
        counts->conflicts = solver.getConflictStats().learned;
        counts->restarts = solver.getSearchStats().conflict_restarts;
    }
    return result;
}

}  // namespace

TEST_CASE("Orbital fixing: a column branched to zero fixes its orbit", "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}}), cycles({{1, 2}})}, 4);
    const auto out = applyAt(prop, {atMost(0, 0.0)}, 4);
    CHECK(out.result.feasible);
    CHECK(out.result.fixed == 2);
    CHECK(out.upper == std::vector<Real>{0.0, 0.0, 0.0, 1.0});
    CHECK(out.tightened.size() == 2);
}

TEST_CASE("Orbital fixing: a column branched to one fixes nothing", "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}})}, 2);
    const auto out = applyAt(prop, {atLeast(0, 1.0)}, 2);
    CHECK(out.result.feasible);
    CHECK(out.result.fixed == 0);
    CHECK(out.upper == std::vector<Real>{1.0, 1.0});
}

TEST_CASE("Orbital fixing: a generator mapping a column at one off the path is refused",
          "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}, {2, 3}})}, 4);
    // Column 2 is at one, its image 3 is not on the path.
    const auto refused = applyAt(prop, {atLeast(2, 1.0), atMost(0, 0.0)}, 4);
    CHECK(refused.result.fixed == 0);
    // With 3 also at one the generator maps that set onto itself.
    const auto kept = applyAt(prop, {atLeast(2, 1.0), atLeast(3, 1.0), atMost(0, 0.0)}, 4);
    CHECK(kept.result.fixed == 1);
    CHECK(kept.upper[1] == 0.0);
}

TEST_CASE("Orbital fixing: a generator moving a column neither at zero nor at one is refused",
          "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}, {2, 3}})}, 4, 3.0, VarType::Integer);
    const auto refused = applyAt(prop, {atMost(2, 1.0), atMost(0, 0.0)}, 4, 3.0);
    CHECK(refused.result.fixed == 0);
    // A generator that leaves the column alone is kept.
    const auto prop2 = propagator({cycles({{0, 1}}), cycles({{2, 3}})}, 4, 3.0, VarType::Integer);
    const auto kept = applyAt(prop2, {atMost(2, 1.0), atMost(0, 0.0)}, 4, 3.0);
    CHECK(kept.result.fixed == 1);
    CHECK(kept.upper[1] == 0.0);
}

TEST_CASE("Orbital fixing: a column above zero in the orbit cuts the node off",
          "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}})}, 2);
    const auto out = applyAt(prop, {atMost(0, 0.0)}, 2, 1.0, {{1, 1.0}});
    CHECK_FALSE(out.result.feasible);
}

TEST_CASE("Orbital fixing: continuous columns are never fixed", "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}})}, 2, 1.0, VarType::Continuous);
    const auto out = applyAt(prop, {atMost(0, 0.0)}, 2);
    CHECK(out.result.fixed == 0);
}

TEST_CASE("Orbital fixing: an empty path or group does nothing", "[orbital-fixing]") {
    const auto prop = propagator({cycles({{0, 1}})}, 2);
    CHECK(applyAt(prop, {}, 2).result.fixed == 0);
    const auto none = propagator({}, 2);
    CHECK(none.empty());
    CHECK(applyAt(none, {atMost(0, 0.0)}, 2).result.fixed == 0);
}

TEST_CASE("Orbital fixing: scratch reused across calls and models", "[orbital-fixing]") {
    const auto small = propagator({cycles({{0, 1}})}, 2);
    const auto large = propagator({cycles({{0, 1, 2, 3}})}, 4);
    OrbitalFixingPropagator::Scratch scratch;
    for (int round = 0; round < 3; ++round) {
        std::vector<Real> lower(2, 0.0);
        std::vector<Real> upper{0.0, 1.0};
        std::vector<Index> tightened;
        const std::vector<BranchDecision> path{atMost(0, 0.0)};
        CHECK(small.apply(path, lower, upper, tightened, scratch).fixed == 1);
        std::vector<Real> lower4(4, 0.0);
        std::vector<Real> upper4{1.0, 1.0, 0.0, 1.0};
        tightened.clear();
        const std::vector<BranchDecision> path4{atMost(2, 0.0)};
        CHECK(large.apply(path4, lower4, upper4, tightened, scratch).fixed == 3);
        CHECK(upper4 == std::vector<Real>{0.0, 0.0, 0.0, 0.0});
    }
}

TEST_CASE("Orbital fixing: symmetric models keep their optimum, by enumeration",
          "[orbital-fixing]") {
    std::vector<Model> models = symmetricModels();
    std::vector<Real> expected;
    for (const auto& model : models) {
        INFO(model.name);
        REQUIRE_FALSE(detectSymmetry(model.lp).generators.empty());
        expected.push_back(bruteForce(model.lp));
    }
    // Too large to enumerate. Two items to a bin: the root bound is 2, the
    // optimum 3, so the tree branches under every setting.
    models.push_back({"bin packing, five items", binPacking({4, 4, 4, 4, 4}, 4, 10)});
    expected.push_back(3.0);
    for (const auto& settings : treeSettings()) {
        FixingCounts total;
        for (std::size_t m = 0; m < models.size(); ++m) {
            INFO(models[m].name << ", " << settings.name);
            const MipResult off = solveModel(models[m].lp, false, settings);
            FixingCounts counts;
            const MipResult on = solveModel(models[m].lp, true, settings, &counts);
            total.nodes += counts.nodes;
            total.conflicts += counts.conflicts;
            total.restarts += counts.restarts;
            // With cuts on, odd-cycle cuts close their root gap.
            if (fixesGeneralIntegers(models[m].name) && !settings.presolve) {
                CHECK(counts.nodes > 0);
            }
            if (std::isinf(expected[m])) {
                CHECK(off.status == Status::Infeasible);
                CHECK(on.status == Status::Infeasible);
                continue;
            }
            REQUIRE(off.status == Status::Optimal);
            REQUIRE(on.status == Status::Optimal);
            CHECK(off.objective == Catch::Approx(expected[m]));
            CHECK(on.objective == Catch::Approx(expected[m]));
        }
        INFO(settings.name);
        // Fixing must have run in the trees of every setting, and the conflict
        // setting must have learned from them and restarted.
        CHECK(total.nodes > 0);
        if (settings.conflict_options || settings.shared_conflicts) {
            CHECK(total.conflicts > 0);
        }
        if (settings.conflict_options) {
            CHECK(total.restarts > 0);
        }
    }
}

TEST_CASE("Orbital fixing: a conflict that rests on a fixing teaches no bound clause",
          "[orbital-fixing][conflicts]") {
    // x0, x1, x2 and z, with x_i + x_j + z >= 1 for each pair. Branching z and
    // x0 to zero fixes x1 and x2 by symmetry, and the row of those two fails.
    // The fixing is needed for that: x0 = z = 0 and x1 = x2 = 1 is feasible.
    constexpr Index z = 3;
    const LpProblem lp = binaryModel(4, {1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}, {kInf, kInf, kInf},
                                     {{0, 0, 1.0},
                                      {0, 1, 1.0},
                                      {0, z, 1.0},
                                      {1, 0, 1.0},
                                      {1, 2, 1.0},
                                      {1, z, 1.0},
                                      {2, 1, 1.0},
                                      {2, 2, 1.0},
                                      {2, z, 1.0}});
    const std::vector<BranchDecision> path{{z, 0.0, true, 1}, {0, 0.0, true, 2}};
    const auto prop = propagator(detectSymmetry(lp).generators, 4);
    const Applied at_node = applyAt(prop, path, 4);
    REQUIRE(at_node.result.feasible);
    REQUIRE(at_node.upper == std::vector<Real>{0.0, 0.0, 0.0, 0.0});

    const auto learned = [&](const LpProblem& model, std::span<const BranchDecision> decisions,
                             std::span<const Index> fixed) {
        DomainPropagator dp;
        dp.load(model, true);
        // As a node hands its bounds over: its path explains what it can.
        for (const auto& d : decisions) {
            dp.setBranchBound(d.variable, d.is_upper, d.bound, d.level);
        }
        for (const Index j : fixed) {
            dp.setBound(j, 0.0, 0.0, decisions);
        }
        REQUIRE_FALSE(dp.propagate());
        return analyzeBoundConflict(*dp.boundReasons());
    };
    CHECK_FALSE(learned(lp, path, at_node.tightened));

    // Were the same bounds the model's own, the clause would be z >= 1 alone:
    // wrong for lp, and what the check above guards against.
    LpProblem fixed_model = lp;
    fixed_model.col_upper[1] = 0.0;
    fixed_model.col_upper[2] = 0.0;
    const auto clause = learned(fixed_model, std::span(path).first(1), {});
    REQUIRE(clause);
    REQUIRE(clause->literals.size() == 1);
    CHECK(clause->literals[0].variable == z);
}

TEST_CASE("Orbital fixing: off where portfolio arms share conflicts", "[orbital-fixing]") {
    enum class Fixing { Automatic, Orbital, Orbitopal };
    // All of the group is orbitopes in the first, none of it in the second.
    const LpProblem orbitopes = binPacking({5, 4, 3, 2}, 3, 7);
    const LpProblem general = binPacking({4, 4, 4, 4, 4}, 4, 10);
    // Two equal columns: one cut by the default handling.
    const LpProblem equal = binaryModel(2, {1.0, 1.0}, {1.0}, {kInf}, {{0, 0, 1.0}, {0, 1, 1.0}});
    const auto default_cuts = [&](Int arms) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setNumThreads(2);
        solver.setPortfolioArms(arms);
        solver.setParallelConflicts(true);
        solver.setOrbitalFixing(true);
        solver.load(equal);
        REQUIRE(solver.solve().status == Status::Optimal);
        return solver.getSymmetryStats().cuts_added;
    };
    // Where the fixing asked for is not loaded, the default handling stays.
    CHECK(default_cuts(2) > 0);
    CHECK(default_cuts(0) == 0);
    const auto loaded = [&](Fixing fixing, Int arms, bool share) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setNumThreads(2);
        solver.setPortfolioArms(arms);
        solver.setParallelConflicts(share);
        solver.setOrbitalFixing(fixing == Fixing::Orbital);
        solver.setOrbitopalFixing(fixing == Fixing::Orbitopal);
        solver.load(fixing == Fixing::Orbitopal ? orbitopes : general);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK(result.objective == Catch::Approx(fixing == Fixing::Orbitopal ? 2.0 : 3.0));
        const auto& stats = solver.getSymmetryStats();
        return fixing == Fixing::Orbitopal ? stats.orbitopal_fixing_orbitopes
                                           : stats.orbital_fixing_generators;
    };
    for (const Fixing fixing : {Fixing::Automatic, Fixing::Orbital, Fixing::Orbitopal}) {
        CAPTURE(static_cast<int>(fixing));
        CHECK(loaded(fixing, 2, true) == 0);
        // Arms that share none, and one tree that does, keep the fixing.
        CHECK(loaded(fixing, 2, false) > 0);
        CHECK(loaded(fixing, 0, true) > 0);
    }
}

TEST_CASE("Orbital fixing: the tree uses the group and reports it", "[orbital-fixing]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setOrbitalFixing(true);
    // Two items to a bin: the root bound is 2, the optimum 3.
    solver.load(binPacking({4, 4, 4, 4, 4}, 4, 10));
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == Catch::Approx(3.0));
    const auto& stats = solver.getSymmetryStats();
    CHECK(stats.orbital_fixing_generators > 0);
    CHECK(result.nodes > 1);
    CHECK(stats.orbital_fixing_nodes > 0);
    CHECK(stats.orbital_fixing_columns >= stats.orbital_fixing_nodes);
    // The legacy handling is off with orbital fixing on.
    CHECK(stats.cuts_added == 0);
}

TEST_CASE("Orbital fixing: on by itself where no symmetry cut is added", "[orbital-fixing]") {
    const LpProblem lp = binPacking({4, 4, 4, 4, 4}, 4, 10);
    const auto solve = [&](const LpProblem& model, auto&& configure) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        configure(solver);
        solver.load(model);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return std::pair{result, solver.getSymmetryStats()};
    };
    const auto [by_default, stats] = solve(lp, [](MipSolver&) {});
    CHECK(by_default.objective == Catch::Approx(3.0));
    CHECK(stats.cuts_added == 0);
    CHECK(stats.orbital_fixing_generators > 0);
    CHECK(stats.orbital_fixing_nodes > 0);

    // The rule gives the search of the switch.
    const auto [by_switch, switch_stats] =
        solve(lp, [](MipSolver& s) { s.setOrbitalFixing(true); });
    CHECK(by_default.nodes == by_switch.nodes);
    CHECK(by_default.lp_iterations == by_switch.lp_iterations);
    CHECK(stats.orbital_fixing_columns == switch_stats.orbital_fixing_columns);

    CHECK(solve(lp, [](MipSolver& s) {
              s.setAutoOrbitalFixing(false);
          }).second.orbital_fixing_generators == 0);
    CHECK(solve(lp, [](MipSolver& s) {
              s.setSymmetryEnabled(false);
          }).second.orbital_fixing_generators == 0);

    // Two equal columns beside it: the default cuts on them, so the rule stands down.
    LpProblem with_cut = lp;
    for (int k = 0; k < 2; ++k) {
        with_cut.obj.push_back(1.0);
        with_cut.col_lower.push_back(0.0);
        with_cut.col_upper.push_back(1.0);
        with_cut.col_type.push_back(VarType::Binary);
        ++with_cut.num_cols;
    }
    std::vector<Triplet> entries;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            entries.push_back({i, row.indices[k], row.values[k]});
        }
    }
    entries.push_back({lp.num_rows, lp.num_cols, 1.0});
    entries.push_back({lp.num_rows, lp.num_cols + 1, 1.0});
    with_cut.row_lower.push_back(1.0);
    with_cut.row_upper.push_back(kInf);
    ++with_cut.num_rows;
    with_cut.matrix = SparseMatrix(with_cut.num_rows, with_cut.num_cols, std::move(entries));
    with_cut.col_names.clear();
    with_cut.row_names.clear();
    const auto [cut_result, cut_stats] = solve(with_cut, [](MipSolver&) {});
    CHECK(cut_result.objective == Catch::Approx(4.0));
    CHECK(cut_stats.cuts_added > 0);
    CHECK(cut_stats.orbital_fixing_generators == 0);
}

TEST_CASE("Orbital fixing: the automatic rule leaves models of full orbitopes alone",
          "[orbital-fixing]") {
    const LpProblem lp = binPacking({5, 4, 3, 2}, 3, 7);
    const auto solve = [&](bool automatic) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.setCutsEnabled(false);
        solver.setAutoOrbitalFixing(automatic);
        solver.load(lp);
        const MipResult result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        return std::pair{result, solver.getSymmetryStats()};
    };
    const SymmetryDetectionResult found = detectSymmetry(lp);
    REQUIRE(found.orbitopes.size() == 1);
    REQUIRE(found.columns_moved == std::ssize(found.orbitopes[0].columns));
    const auto [off, off_stats] = solve(false);
    const auto [on, on_stats] = solve(true);
    CHECK(on_stats.cuts_added == 0);
    CHECK(on_stats.orbital_fixing_generators == 0);
    CHECK(on.objective == off.objective);
    CHECK(on.nodes == off.nodes);
    CHECK(on.lp_iterations == off.lp_iterations);
    // The detection is charged to the result, and only there.
    const double detect = on_stats.detect_work_units - off_stats.detect_work_units;
    CHECK(detect > 0.0);
    CHECK(on.work_units - off.work_units == Catch::Approx(detect));
}

TEST_CASE("Orbital fixing: the automatic rule keeps the optimum, by enumeration",
          "[orbital-fixing]") {
    std::int64_t nodes = 0;
    for (const auto& model : symmetricModels()) {
        const Real expected = bruteForce(model.lp);
        for (const auto& settings : treeSettings()) {
            INFO(model.name << ", " << settings.name);
            FixingCounts counts;
            const MipResult result = solveModel(model.lp, false, settings, &counts, true);
            nodes += counts.nodes;
            if (std::isinf(expected)) {
                CHECK(result.status == Status::Infeasible);
                continue;
            }
            REQUIRE(result.status == Status::Optimal);
            CHECK(result.objective == Catch::Approx(expected));
        }
    }
    CHECK(nodes > 0);
}
