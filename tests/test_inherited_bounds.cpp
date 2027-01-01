// Children start from the bounds their parent's propagation and reduced-cost
// fixing found (#928, MipSolver::setInheritBoundsEnabled).

#include "mip_solver_conflict_access.h"
#include "mipx/branching.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

namespace {

struct TreeMode {
    Int threads;
    ParallelMode parallel;
    bool batch_branching;
};

const std::vector<TreeMode> kTreeModes{{1, ParallelMode::Deterministic, false},
                                       {2, ParallelMode::Deterministic, false},
                                       {2, ParallelMode::Deterministic, true},
                                       {2, ParallelMode::Opportunistic, false}};

enum class Learning { Off, Path, Propagation, Rays, LpProofs, All };

void configure(MipSolver& solver, const TreeMode& mode, Learning learning, bool inherit) {
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setGapTolerance(0.0);
    solver.setNumThreads(mode.threads);
    solver.setParallelMode(mode.parallel);
    solver.setParallelConflicts(mode.threads > 1);
    solver.setDeterministicBatchBranching(mode.batch_branching);
    solver.setInheritBoundsEnabled(inherit);
    // Propagate at every node, so that there is something to inherit.
    solver.setTreePresolveAutoTuning(false);
    solver.setTreePresolveControls(100, 0, 1);
    solver.setConflictsEnabled(learning != Learning::Off);
    const bool all = learning == Learning::All;
    solver.setBoundConflictLearningEnabled(all || learning == Learning::Propagation);
    solver.setConflictRayShorteningEnabled(all || learning == Learning::Rays);
    solver.setConflictLpProofsEnabled(all || learning == Learning::LpProofs);
}

struct Point {
    std::uint32_t x;
    Real objective;
};

/// A binary model and all its feasible points. The last column may be continuous:
/// a point then has its best value.
struct Model {
    LpProblem lp;
    std::vector<Point> feasible;
    Real best = kInf;

    explicit Model(LpProblem problem) : lp(std::move(problem)) { enumerate(); }

    /// Set-partitioning and narrow knapsack rows: propagation fixes columns at
    /// most nodes, and many subtrees are infeasible. With `apart` there are also
    /// three columns that share no row with the others and are branched on too,
    /// so most conflicts do not need the whole branching path.
    explicit Model(std::uint32_t seed, bool apart = false) {
        constexpr Index kCols = 14;
        constexpr Index kPartitions = 3;
        constexpr Index kKnapsacks = 4;
        std::mt19937 rng(seed);
        lp.num_cols = kCols;
        lp.num_rows = kPartitions + kKnapsacks;
        lp.col_type.assign(kCols, VarType::Binary);
        lp.col_lower.assign(kCols, 0.0);
        lp.col_upper.assign(kCols, 1.0);
        for (Index j = 0; j < kCols; ++j) {
            lp.obj.push_back(-static_cast<Real>(5 + rng() % 30));
        }
        std::vector<std::vector<Real>> rows(lp.num_rows, std::vector<Real>(kCols, 0.0));
        for (Index i = 0; i < kPartitions; ++i) {
            for (Index k = 0; k < 4; ++k) {
                rows[i][rng() % kCols] = 1.0;
            }
            lp.row_lower.push_back(1.0);
            lp.row_upper.push_back(1.0);
        }
        for (Index i = kPartitions; i < lp.num_rows; ++i) {
            Real total = 0.0;
            for (auto& weight : rows[i]) {
                weight = static_cast<Real>(3 + rng() % 25);
                total += weight;
            }
            lp.row_upper.push_back(std::floor(total / 2.2));
            lp.row_lower.push_back(lp.row_upper.back() - 25.0);
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            for (Index j = 0; j < kCols; ++j) {
                if (rows[i][j] != 0.0) {
                    entries.push_back({i, j, rows[i][j]});
                }
            }
        }
        if (apart) {
            // Two of the three fit, two and a half in the LP.
            for (Index j = kCols; j < kCols + 3; ++j) {
                lp.obj.push_back(-1000.0);  // So they are branched on first.
                entries.push_back({lp.num_rows, j, 2.0});
            }
            lp.num_cols += 3;
            lp.col_type.resize(lp.num_cols, VarType::Binary);
            lp.col_lower.resize(lp.num_cols, 0.0);
            lp.col_upper.resize(lp.num_cols, 1.0);
            lp.row_lower.push_back(-kInf);
            lp.row_upper.push_back(5.0);
            ++lp.num_rows;
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
        enumerate();
    }

private:
    void enumerate() {
        const bool mixed = lp.col_type.back() == VarType::Continuous;
        const Index binaries = lp.num_cols - (mixed ? 1 : 0);
        for (std::uint32_t x = 0; x < (1U << binaries); ++x) {
            bool ok = true;
            Real lower = mixed ? lp.col_lower.back() : 0.0;
            Real upper = mixed ? lp.col_upper.back() : 0.0;
            for (Index i = 0; i < lp.num_rows && ok; ++i) {
                const auto row = lp.matrix.row(i);
                Real activity = 0.0;
                Real last = 0.0;  // The continuous column's coefficient.
                for (Index k = 0; k < row.size(); ++k) {
                    if (row.indices[k] == binaries) {
                        last = row.values[k];
                    } else {
                        activity += (x >> row.indices[k] & 1U) != 0 ? row.values[k] : 0.0;
                    }
                }
                if (last == 0.0) {
                    ok = activity >= lp.row_lower[i] && activity <= lp.row_upper[i];
                    continue;
                }
                const Real a = (lp.row_lower[i] - activity) / last;
                const Real b = (lp.row_upper[i] - activity) / last;
                lower = std::max(lower, std::min(a, b));
                upper = std::min(upper, std::max(a, b));
            }
            if (ok && lower <= upper) {
                Real objective = 0.0;
                if (mixed) {
                    objective = lp.obj.back() * (lp.obj.back() < 0.0 ? upper : lower);
                }
                for (Index j = 0; j < binaries; ++j) {
                    objective += (x >> j & 1U) != 0 ? lp.obj[j] : 0.0;
                }
                feasible.push_back({x, objective});
                best = std::min(best, objective);
            }
        }
    }
};

/// How many of the model's points better than `cutoff` the clause cuts off.
std::ptrdiff_t pointsCutOff(const Model& model, const auto& clause, Real cutoff) {
    return std::ranges::count_if(model.feasible, [&](const Point& p) {
        return p.objective < cutoff - 1e-6 &&
               std::ranges::all_of(
                   clause.literals,
                   [&](const auto& literal) {
                       const Real value = p.x >> literal.variable & 1U;
                       return literal.is_upper ? value <= literal.bound : value >= literal.bound;
                   });
    });
}

}  // namespace

TEST_CASE("Siblings share one list of their parent's integer bounds", "[branching][inherit]") {
    LpProblem lp;
    lp.num_cols = 4;
    lp.col_type = {VarType::Binary, VarType::Integer, VarType::Continuous, VarType::Integer};
    const std::vector<Real> entry_lower{0.0, 0.0, 0.0, 2.0};
    const std::vector<Real> entry_upper{1.0, 9.0, 9.0, 5.0};
    const std::vector<Real> lower{0.0, 3.0, 4.0, 2.0};
    const std::vector<Real> upper{0.0, 9.0, 5.0, 5.0};
    BnbNode parent;
    parent.inherited_bounds =
        boundsForChildren(lp, nullptr, entry_lower, entry_upper, lower, upper, /*cutoff=*/7.0);
    REQUIRE(parent.inherited_bounds);
    CHECK(parent.inherited_bounds->cutoff == 7.0);
    using Bounds = std::vector<std::pair<std::uint32_t, Real>>;
    const auto own = [](const InheritedBounds& list) {
        Bounds found;
        list.visitOwn([&](std::uint32_t code, Real value) { found.emplace_back(code, value); });
        return found;
    };
    // Only the sides that got tighter: column 0's upper one, column 1's lower one.
    CHECK(own(*parent.inherited_bounds) == Bounds{{1, 0.0}, {2, 3.0}});
    // Values that 32 bits cannot hold are kept in full.
    InheritedBounds mixed;
    mixed.add(4, -2147483648.0);
    mixed.add(5, 2147483647.0);
    mixed.add(6, -2147483649.0);
    mixed.add(7, 2147483648.0);
    mixed.add(8, 0.5);
    CHECK(mixed.bounds.size() == 2);
    CHECK(own(mixed) == Bounds{{4, -2147483648.0},
                               {5, 2147483647.0},
                               {6, -2147483649.0},
                               {7, 2147483648.0},
                               {8, 0.5}});

    const auto* list = parent.inherited_bounds.get();
    const auto [left, right] = createChildren(parent, 1, 4.5);
    CHECK(left.inherited_bounds.get() == list);
    CHECK(right.inherited_bounds.get() == list);
    const std::vector<Index> left_excluded{0};
    const std::vector<Index> right_excluded{1};
    for (const auto& child :
         createSosChildren(parent, left_excluded, right_excluded, lower, upper)) {
        CHECK(child.inherited_bounds.get() == list);
    }

    // Nothing but a continuous column is tighter: there is no list.
    CHECK_FALSE(boundsForChildren(lp, nullptr, lower, upper, lower, upper, 7.0));
    std::vector<Real> continuous_only = entry_lower;
    continuous_only[2] = 4.0;
    CHECK_FALSE(boundsForChildren(lp, nullptr, entry_lower, entry_upper, continuous_only,
                                  entry_upper, 7.0));
}

TEST_CASE("A list of inherited bounds holds only what its node added", "[branching][inherit]") {
    constexpr Index kCols = 3;
    constexpr Int kDepth = 3 * InheritedBounds::kMaxLinks;
    LpProblem lp;
    lp.num_cols = kCols;
    lp.col_type.assign(kCols, VarType::Integer);
    const std::vector<Real> root_lower(kCols, 0.0);
    const std::vector<Real> root_upper(kCols, 10000.0);
    auto lower = root_lower;
    auto upper = root_upper;
    std::shared_ptr<const InheritedBounds> list;
    Int full_lists = 0;
    for (Int depth = 1; depth <= kDepth; ++depth) {
        CAPTURE(depth);
        const auto entry_lower = lower;
        const auto entry_upper = upper;
        // A node that finds nothing passes its own list on.
        CHECK(boundsForChildren(lp, list, entry_lower, entry_upper, lower, upper, 5.0) == list);

        const Index col = depth % 2;  // Column 2 is never tightened.
        const bool is_upper = depth % 3 == 0;
        (is_upper ? upper[col] -= 1.0 : lower[col] += 1.0);
        const auto parent = list;
        const Real cutoff = depth == 1 ? 3.0 : 4.0;
        list = boundsForChildren(lp, parent, entry_lower, entry_upper, lower, upper, cutoff);
        REQUIRE(list);
        CHECK(list->cutoff == 3.0);  // The lowest one behind any of the bounds.
        REQUIRE(list->links <= InheritedBounds::kMaxLinks);
        if (list->parent != nullptr) {
            CHECK(list->parent == parent);
            REQUIRE(list->bounds.size() == 1);
            CHECK(list->bounds[0].code == 2 * static_cast<std::uint32_t>(col) + is_upper);
        } else {
            ++full_lists;
            CHECK(list->bounds.size() == (depth == 1 ? 1 : 4));
        }

        auto read_lower = root_lower;
        auto read_upper = root_upper;
        list->tighten(read_lower, read_upper);
        CHECK(read_lower == lower);
        CHECK(read_upper == upper);
    }
    CHECK(full_lists == 3);

    // Bounds tighter than the list's stay.
    auto tighter = lower;
    tighter[0] += 1.0;
    const auto expected = tighter;
    list->tighten(tighter, upper);
    CHECK(tighter == expected);
}

TEST_CASE("A node where SOS2 fixed a weight gives its children no reference objective",
          "[mip][inherit]") {
    // Each binary y of cost c earns c * min(2y, 2 - 2y): 1/2 is best in the LP
    // and worth nothing at 0 or 1. The set {y0, middle, z} fixes z once y0 = 1.
    constexpr Index kBinaries = 4;
    constexpr Index kMiddle = 2 * kBinaries;
    constexpr Index kZ = kMiddle + 1;
    LpProblem lp;
    lp.num_cols = kZ + 1;
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.col_upper[kMiddle] = 0.0;
    lp.col_type.assign(lp.num_cols, VarType::Continuous);
    lp.obj.assign(lp.num_cols, 0.0);
    std::vector<Triplet> entries;
    Real gain = 1000.0;
    for (Index j = 0; j < kBinaries; ++j) {
        lp.col_type[j] = VarType::Binary;
        const Index earned = kBinaries + j;
        lp.obj[earned] = -gain;
        gain /= 10.0;
        entries.insert(entries.end(), {{2 * j, earned, 1.0}, {2 * j, j, -2.0}});
        entries.insert(entries.end(), {{2 * j + 1, earned, 1.0}, {2 * j + 1, j, 2.0}});
        lp.row_upper.insert(lp.row_upper.end(), {0.0, 2.0});
    }
    lp.num_rows = 2 * kBinaries;
    lp.row_lower.assign(lp.num_rows, -kInf);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));
    lp.sos_constraints = {{LpProblem::SosConstraint::Type::Sos2, {0, kMiddle, kZ}, {}, "set"}};

    const auto samples = [&](bool propagate_sos2, bool inherit) {
        MipSolver solver;
        configure(solver, kTreeModes[0], Learning::Off, inherit);
        solver.setTreePresolveControls(0, 0, 0);
        solver.setStrongBranchingEnabled(false);
        solver.setRootHeuristicThresholds(0, 0);
        solver.setCutoffProbing(false);
        solver.setSos2NativeBranching(true);
        solver.setSos2Propagation(propagate_sos2);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(0.0, 1e-7));
        CHECK((solver.getLpStats().tree_sos2_propagation.fixings > 0) == propagate_sos2);
        return solver.getBranchingStats().pseudocost_updates_tree;
    };
    const Int without_fixings = samples(false, true);
    CHECK(without_fixings > 0);
    CHECK(without_fixings == samples(false, false));
    CHECK(samples(true, true) < samples(true, false));
}

TEST_CASE("No learned clause cuts off a point it should keep", "[mip][conflicts][inherit]") {
    const auto learning = GENERATE(Learning::Off, Learning::Path, Learning::Propagation,
                                   Learning::Rays, Learning::LpProofs, Learning::All);
    const auto mode = kTreeModes[GENERATE(0, 1, 2, 3)];
    // The bounds of the pass before the LP reach it, and later passes go on
    // from that pass's propagator and its reasons (#1121). The loop keeps them
    // itself, so each is on alone.
    const auto [keep, loop] =
        GENERATE(std::pair{false, false}, std::pair{true, false}, std::pair{false, true});
    CAPTURE(static_cast<int>(learning), mode.threads, static_cast<int>(mode.parallel),
            mode.batch_branching, keep, loop);
    std::int64_t inherited = 0;
    Int fallbacks = 0;
    Int loose = 0;
    std::size_t learned = 0;
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        const Model model(seed);
        for (const bool inherit : {false, true}) {
            // Without the LP cutoff more LPs end infeasible, with a ray.
            for (const bool lp_cutoff : {true, false}) {
                CAPTURE(seed, inherit, lp_cutoff);
                MipSolver solver;
                configure(solver, mode, learning, inherit);
                solver.setPreLpPropagationBoundsEnabled(keep);
                solver.setNodePropagationLoopEnabled(loop);
                solver.setLpObjectiveCutoffEnabled(lp_cutoff);
                solver.load(model.lp);
                const auto result = solver.solve();
                if (model.best == kInf) {
                    CHECK(result.status == Status::Infeasible);
                } else {
                    REQUIRE(result.status == Status::Optimal);
                    CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
                }
                const auto& stats = solver.getLpStats();
                if (inherit) {
                    inherited += stats.inherited_bound_columns;
                    fallbacks += solver.getConflictStats().bound_conflict_fallbacks;
                } else {
                    CHECK(stats.inherited_bound_nodes == 0);
                }
                for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
                    ++learned;
                    // A scoped clause holds for the points better than its cutoff,
                    // which is all of them without one (#930), and any other
                    // clause for those better than the final incumbent.
                    const Real cutoff =
                        clause.bound_scope ? clause.bound_scope->cutoff : model.best;
                    loose += std::isfinite(cutoff) && cutoff > model.best + 1e-6;
                    CHECK(pointsCutOff(model, clause, cutoff) == 0);
                }
            }
        }
    }
    INFO("inherited " << inherited << " learned " << learned << " loose " << loose << " fallbacks "
                      << fallbacks);
    CHECK(inherited > 0);
    CHECK((learned > 0) == (learning != Learning::Off));
    if (learning == Learning::Propagation || learning == Learning::All) {
        // A conflict that rests on an inherited bound has no reason for it: it
        // takes the whole path, under the cutoff behind the bound.
        CHECK(fallbacks > 0);
        CHECK(loose > 0);  // Else the points above could not have been cut off.
    }
}

TEST_CASE("A conflict on an inherited bound is learned from a replay of the node",
          "[mip][conflicts][inherit]") {
    const auto learning = GENERATE(Learning::Propagation, Learning::All);
    const auto mode = kTreeModes[GENERATE(0, 1, 2, 3)];
    const bool keep = GENERATE(false, true);
    CAPTURE(static_cast<int>(learning), mode.threads, static_cast<int>(mode.parallel),
            mode.batch_branching, keep);
    static const auto kModels = [] {
        std::vector<Model> models;
        for (std::uint32_t seed = 1; seed <= 20; ++seed) {
            models.emplace_back(seed, /*apart=*/true);
        }
        return models;
    }();
    MipConflictStats::Replays replays;
    Int fallbacks = 0;
    Int fallbacks_without = 0;
    for (std::size_t seed = 0; seed < kModels.size(); ++seed) {
        const Model& model = kModels[seed];
        for (const bool replay : {false, true}) {
            CAPTURE(seed, replay);
            MipSolver solver;
            configure(solver, mode, learning, true);
            solver.setPreLpPropagationBoundsEnabled(keep);
            solver.setConflictReplayEnabled(replay);
            solver.setNodePropagationLoopEnabled(false);  // It leaves no such conflict.
            solver.setConflictBenchStats(true);
            // Its rows order the three equal columns, and a clause that follows
            // from them cuts off points of the model as it was given.
            solver.setSymmetryEnabled(false);
            solver.load(model.lp);
            const auto result = solver.solve();
            if (model.best == kInf) {
                CHECK(result.status == Status::Infeasible);
            } else {
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
            }
            const auto& stats = solver.getConflictStats();
            if (!replay) {
                CHECK((stats.replays == MipConflictStats::Replays{}));
                fallbacks_without += stats.bound_conflict_fallbacks;
                continue;
            }
            fallbacks += stats.bound_conflict_fallbacks;
            replays += stats.replays;
            CHECK(stats.replays.learned <= stats.bound_conflicts_learned);
            // The back-off sees the replays' row visits, which no node needs.
            const auto& reasons = solver.getReasonWork();
            CHECK(test::MipSolverConflictAccess::conflictWork(solver) >=
                  reasons.bounds + reasons.scanned + stats.bound_literal_checks +
                      stats.replays.row_visits);
            for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
                const Real cutoff = clause.bound_scope ? clause.bound_scope->cutoff : model.best;
                CHECK(pointsCutOff(model, clause, cutoff) == 0);
            }
        }
    }
    INFO("tried " << replays.tried << " learned " << replays.learned << " not repeated "
                  << replays.not_repeated << " limited " << replays.limited
                  << " with reduced costs " << replays.with_reduced_costs << " fallbacks "
                  << fallbacks << " without " << fallbacks_without << " literals "
                  << replays.literals << " of the paths " << replays.path_literals);
    CHECK(replays.learned + replays.not_repeated <= replays.tried);
    CHECK(replays.limited + replays.with_reduced_costs <= replays.not_repeated);
    if (mode.parallel == ParallelMode::Opportunistic) {
        return;  // Which nodes fail, and how often, depends on the timing.
    }
    CHECK(replays.learned > 0);
    CHECK(replays.row_visits > 0);
    CHECK(replays.literals < replays.path_literals);
    CHECK(fallbacks < fallbacks_without);
}

TEST_CASE("Rows and clauses in turn before the LP keep the optimum and teach valid clauses",
          "[mip][conflicts][inherit]") {
    const auto learning = GENERATE(Learning::Propagation, Learning::All);
    const auto mode = kTreeModes[GENERATE(0, 1, 2, 3)];
    const bool inherit = GENERATE(false, true);
    CAPTURE(static_cast<int>(learning), mode.threads, static_cast<int>(mode.parallel),
            mode.batch_branching, inherit);
    static const auto kModels = [] {
        std::vector<Model> models;
        for (std::uint32_t seed = 1; seed <= 20; ++seed) {
            models.emplace_back(seed, /*apart=*/true);
        }
        return models;
    }();
    MipConflictStats::NodeLoops loops;
    Int fallbacks = 0;
    Int fallbacks_without = 0;
    Int clause_cutoffs = 0;
    Int new_tightenings = 0;
    for (std::size_t seed = 0; seed < kModels.size(); ++seed) {
        const Model& model = kModels[seed];
        for (const bool loop : {false, true}) {
            CAPTURE(seed, loop);
            MipSolver solver;
            configure(solver, mode, learning, inherit);
            solver.setNodePropagationLoopEnabled(loop);
            // Its rows order the three equal columns, and a clause that follows
            // from them cuts off points of the model as it was given.
            solver.setSymmetryEnabled(false);
            solver.load(model.lp);
            const auto result = solver.solve();
            if (model.best == kInf) {
                CHECK(result.status == Status::Infeasible);
            } else {
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
            }
            const auto& stats = solver.getConflictStats();
            if (!loop) {
                CHECK((stats.node_loops == MipConflictStats::NodeLoops{}));
                fallbacks_without += stats.bound_conflict_fallbacks;
                continue;
            }
            loops += stats.node_loops;
            fallbacks += stats.bound_conflict_fallbacks;
            clause_cutoffs += stats.bound_conflict_cutoffs;
            new_tightenings += stats.bound_conflict_tightenings;
            CHECK(stats.node_loops.learned <= stats.bound_conflicts_learned);
            CHECK(stats.bound_conflict_tightenings <= stats.node_loops.clause_tightenings);
            for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
                const Real cutoff = clause.bound_scope ? clause.bound_scope->cutoff : model.best;
                CHECK(pointsCutOff(model, clause, cutoff) == 0);
            }
        }
    }
    INFO("nodes " << loops.nodes << " second passes " << loops.second_passes << " failed "
                  << loops.failed << " learned " << loops.learned << " limited " << loops.limited
                  << " clause tightenings " << loops.clause_tightenings << " new "
                  << new_tightenings << " clause cutoffs " << clause_cutoffs << " fallbacks "
                  << fallbacks << " without " << fallbacks_without);
    CHECK(loops.learned <= loops.failed);
    CHECK(loops.failed <= loops.nodes);
    CHECK(loops.second_passes <= loops.nodes);
    if (mode.parallel == ParallelMode::Opportunistic) {
        return;  // Which nodes fail, and how often, depends on the timing.
    }
    CHECK(loops.learned > 0);
    CHECK(loops.clause_tightenings > 0);
    CHECK(loops.row_visits > 0);
    if (learning == Learning::All) {
        CHECK(clause_cutoffs > 0);  // Propagation conflicts alone give few.
    }
    if (inherit) {
        CHECK(loops.second_passes > 0);
        CHECK(fallbacks < fallbacks_without);
    }
}

TEST_CASE("Learned clauses kept without an age limit are used late and keep the optimum",
          "[mip][conflicts][inherit]") {
    const auto mode = kTreeModes[GENERATE(0, 1, 2, 3)];
    CAPTURE(mode.threads, static_cast<int>(mode.parallel), mode.batch_branching);
    struct Limits {
        Int age;
        Int pool;
    };
    constexpr Limits kDefaults{MipSolver::kDefaultConflictMaxAge,
                               MipSolver::kDefaultConflictPoolSize};
    std::int64_t late_uses = 0;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        const Model model(seed, /*apart=*/true);
        for (const auto& [age, pool] : {kDefaults, Limits{-1, 10000}, Limits{-1, 3}}) {
            CAPTURE(seed, age, pool);
            MipSolver solver;
            configure(solver, mode, Learning::All, /*inherit=*/true);
            solver.setSymmetryEnabled(false);  // Its clauses cut off points of the model.
            solver.setConflictMaxAge(age);
            solver.setConflictPoolSize(pool);
            solver.load(model.lp);
            const auto result = solver.solve();
            if (model.best == kInf) {
                CHECK(result.status == Status::Infeasible);
            } else {
                REQUIRE(result.status == Status::Optimal);
                CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
            }
            const auto& stats = solver.getConflictStats();
            const auto& clauses = test::MipSolverConflictAccess::clauses(solver);
            CHECK(static_cast<Int>(clauses.size()) <= pool);
            CHECK(stats.late_used <= stats.late_uses);
            if (age >= 0) {
                CHECK(stats.late_uses == 0);
            } else if (pool > 3) {
                CHECK(stats.purged == 0);
                late_uses += stats.late_uses;
            }
            for (const auto& clause : clauses) {
                const Real cutoff = clause.bound_scope ? clause.bound_scope->cutoff : model.best;
                CHECK(pointsCutOff(model, clause, cutoff) == 0);
            }
        }
    }
    if (mode.parallel != ParallelMode::Opportunistic) {
        CHECK(late_uses > 0);
    }
}

TEST_CASE("Reading only the watched clauses keeps the search of a full scan",
          "[mip][conflicts][inherit]") {
    const bool replay = GENERATE(false, true);
    // With 3, a solve goes from the one way of reading to the other and back.
    const std::size_t least = GENERATE(0, 3);
    CAPTURE(replay, least);
    std::uint64_t scanned = 0;
    std::uint64_t read = 0;
    std::int64_t tightenings = 0;
    Int cutoffs = 0;
    Int purged = 0;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        const Model model(seed, /*apart=*/true);
        for (const auto& [age, pool] :
             {std::pair{MipSolver::kDefaultConflictMaxAge, MipSolver::kDefaultConflictPoolSize},
              std::pair{-1, 10000}, std::pair{-1, 3}, std::pair{2, 10000}}) {
            CAPTURE(seed, age, pool);
            const auto run = [&](bool watches) {
                MipSolver solver;
                configure(solver, kTreeModes[0], Learning::All, /*inherit=*/true);
                solver.setConflictReplayEnabled(replay);
                // Without the loop every conflict on an inherited bound is replayed.
                solver.setNodePropagationLoopEnabled(!replay);
                solver.setConflictWatchesEnabled(watches);
                test::MipSolverConflictAccess::setMinWatchedPool(solver, least);
                solver.setConflictMaxAge(age);
                solver.setConflictPoolSize(pool);
                solver.load(model.lp);
                const auto result = solver.solve();
                const auto& stats = solver.getConflictStats();
                auto loops = stats.node_loops;
                auto replays = stats.replays;
                // The work limit counts what is read, so it must stop neither.
                CHECK(loops.limited + replays.limited == 0);
                (watches ? read : scanned) += std::exchange(loops.clause_literals, 0) +
                                              std::exchange(replays.clause_literals, 0);
                tightenings += loops.clause_tightenings;
                cutoffs += stats.bound_conflict_cutoffs;
                purged += stats.purged;
                std::vector<std::tuple<std::uint64_t, Int, Int, std::size_t>> clauses;
                for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
                    clauses.emplace_back(clause.id, clause.age, clause.hits,
                                         clause.literals.size());
                }
                return std::tuple{result.status,
                                  result.objective,
                                  result.nodes,
                                  result.lp_iterations,
                                  loops,
                                  replays,
                                  stats.learned,
                                  stats.reused,
                                  stats.purged,
                                  stats.bound_conflict_tightenings,
                                  stats.bound_conflict_cutoffs,
                                  clauses};
            };
            CHECK((run(true) == run(false)));
        }
    }
    CAPTURE(scanned, read, tightenings, cutoffs, purged);
    CHECK(read > 0);
    if (!replay) {
        CHECK(read < scanned);  // The replays here meet only a few clauses each.
    }
    CHECK(cutoffs > 0);
    CHECK(purged > 0);
    CHECK((tightenings > 0) == !replay);
}

TEST_CASE("The loop before the LP shares its domain with the other node passes",
          "[mip][conflicts][inherit]") {
    // With the back-off, nodes with and without the loop take turns in one
    // domain. A replay has a second one, with the same cliques.
    enum class With { BackOff, Replay, ReconvergenceCuts };
    const auto with = GENERATE(With::BackOff, With::Replay, With::ReconvergenceCuts);
    CAPTURE(static_cast<int>(with));
    Int looped = 0;
    Int nodes = 0;
    Int replayed = 0;
    std::int64_t quiet = 0;
    for (std::uint32_t seed = 1; seed <= 20; ++seed) {
        CAPTURE(seed);
        const Model model(seed, /*apart=*/true);
        MipSolver solver;
        configure(solver, kTreeModes[0], Learning::All, /*inherit=*/true);
        solver.setSymmetryEnabled(false);
        solver.setNodePropagationLoopEnabled(true);
        solver.setConflictReplayEnabled(with == With::Replay);
        if (with == With::ReconvergenceCuts) {
            solver.setReconvergenceCutsEnabled(true);
            solver.setCutsEnabled(true);  // They are cuts, and need no others.
            solver.setMaxCutRounds(0);
        }
        if (with == With::BackOff) {
            solver.setConflictBackOffEnabled(true);
            test::MipSolverConflictAccess::setBackOffWindow(solver, 1);
        }
        solver.load(model.lp);
        const auto result = solver.solve();
        if (model.best == kInf) {
            CHECK(result.status == Status::Infeasible);
        } else {
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
        }
        const auto& stats = solver.getConflictStats();
        looped += stats.node_loops.nodes;
        replayed += stats.replays.tried;
        quiet += stats.back_off_quiet;
        nodes += result.nodes;
        // The back-off sees the loop's row visits.
        const auto& reasons = solver.getReasonWork();
        CHECK(test::MipSolverConflictAccess::conflictWork(solver) >=
              reasons.bounds + reasons.scanned + stats.bound_literal_checks +
                  stats.node_loops.row_visits + stats.replays.row_visits);
        for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
            const Real cutoff = clause.bound_scope ? clause.bound_scope->cutoff : model.best;
            CHECK(pointsCutOff(model, clause, cutoff) == 0);
        }
    }
    CHECK(nodes > 0);
    CHECK((looped > 0) == (with != With::ReconvergenceCuts));
    CHECK((quiet > 0) == (with == With::BackOff));
    CHECK((replayed > 0) == (with == With::Replay));
}

TEST_CASE("A path learned after the loop before the LP holds under the cutoff only",
          "[mip][conflicts]") {
    // At one node the loop finds no bound for the LP, only one that stays in the
    // domain. The path that is learned later at this node needs the cutoff all
    // the same.
    LpProblem lp;
    lp.num_cols = 9;
    lp.num_rows = 3;
    lp.col_type.assign(8, VarType::Binary);
    lp.col_type.push_back(VarType::Continuous);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(8, 1.0);
    lp.col_upper.push_back(40.0);
    lp.obj = {-1.0, -19.0, -9.0, -14.0, -16.0, -18.0, -14.0, -1.0, 1.0};
    lp.row_lower = {16.0, -kInf, -kInf};
    lp.row_upper = {22.0, 15.0, 25.0};
    lp.matrix = SparseMatrix(
        3, 9, {{0, 0, 12.0}, {0, 1, 5.0},  {0, 2, 14.0}, {0, 3, 2.0},  {0, 6, 8.0},  {0, 7, 16.0},
               {0, 8, -1.0}, {1, 0, 3.0},  {1, 1, 6.0},  {1, 2, 11.0}, {1, 3, 7.0},  {1, 4, 4.0},
               {1, 6, 8.0},  {1, 8, -1.0}, {2, 0, 2.0},  {2, 1, 15.0}, {2, 2, 10.0}, {2, 4, 8.0},
               {2, 5, 8.0},  {2, 6, 13.0}, {2, 7, 7.0},  {2, 8, -1.0}});
    const Model model(lp);
    MipSolver solver;
    configure(solver, kTreeModes[0], Learning::Propagation, /*inherit=*/false);
    solver.setNodePropagationLoopEnabled(true);
    solver.setSymmetryEnabled(false);
    solver.load(model.lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(model.best, 1e-6));
    CHECK(solver.getConflictStats().node_loops.nodes > 0);
    Int need_cutoff = 0;
    for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
        REQUIRE(std::ranges::none_of(clause.literals,
                                     [&](const auto& literal) { return literal.variable == 8; }));
        const auto cut_off = pointsCutOff(model, clause, kInf);
        if (clause.bound_scope) {
            CHECK(std::isfinite(clause.bound_scope->cutoff));
            CHECK(pointsCutOff(model, clause, clause.bound_scope->cutoff) == 0);
            need_cutoff += cut_off > 0;
        } else {
            CHECK(cut_off == 0);
        }
    }
    CHECK(need_cutoff > 0);
}

TEST_CASE("A clause that rests on a root fixing holds under the incumbent's cutoff only",
          "[mip][conflicts]") {
    // The root's reduced costs fix columns against its incumbent. A conflict
    // resolved through such a fixing cuts off feasible points no better than it.
    LpProblem lp;
    lp.num_cols = 6;
    lp.num_rows = 1;
    lp.col_type.assign(lp.num_cols, VarType::Binary);
    lp.col_lower.assign(lp.num_cols, 0.0);
    lp.col_upper.assign(lp.num_cols, 1.0);
    lp.obj = {-14.0, -4.0, -17.0, -9.0, -17.0, -5.0};
    lp.row_lower = lp.row_upper = {19.0};
    lp.matrix = SparseMatrix(
        1, 6, {{0, 0, 9.0}, {0, 1, 8.0}, {0, 2, 1.0}, {0, 3, 3.0}, {0, 4, 8.0}, {0, 5, 10.0}});
    const Model model(lp);
    MipSolver solver;
    configure(solver, kTreeModes[0], Learning::Propagation, false);
    solver.load(model.lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(model.best, 1e-6));
    Int need_cutoff = 0;
    for (const auto& clause : test::MipSolverConflictAccess::clauses(solver)) {
        if (clause.bound_scope) {
            CHECK(pointsCutOff(model, clause, clause.bound_scope->cutoff) == 0);
            need_cutoff += pointsCutOff(model, clause, kInf) > 0;
        }
    }
    CHECK(need_cutoff > 0);
}

TEST_CASE("A node solved again after a refuted side counts its inherited bounds once",
          "[mip][inherit]") {
    Int inherited = 0;
    Int refuted = 0;
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        CAPTURE(seed);
        const Model model(seed);
        MipSolver solver;
        configure(solver, kTreeModes[0], Learning::Off, true);
        solver.setTightenRefutedSidesEnabled(true);
        solver.load(model.lp);
        const auto result = solver.solve();
        if (model.best < kInf) {
            CHECK_THAT(result.objective, WithinAbs(model.best, 1e-5));
        }
        const auto& stats = solver.getLpStats();
        // No list at the root, so at most every other node counts.
        CHECK(stats.inherited_bound_nodes <= std::max<Int>(result.nodes - 1, 0));
        inherited += stats.inherited_bound_nodes;
        refuted += stats.sides_refuted_by_propagation + stats.sides_refuted_by_lp +
                   stats.sides_refuted_by_cutoff;
    }
    CHECK(inherited > 0);
    CHECK(refuted > 0);
}

TEST_CASE("The deterministic tree repeats its search with inherited bounds", "[mip][inherit]") {
    const auto [replay, loop] =
        GENERATE(std::pair{false, false}, std::pair{true, false}, std::pair{false, true});
    CAPTURE(replay, loop);
    Int replayed = 0;
    Int looped = 0;
    const auto run = [&](const LpProblem& lp) {
        MipSolver solver;
        configure(solver, {4, ParallelMode::Deterministic, true},
                  replay || loop ? Learning::Propagation : Learning::Path, true);
        solver.setConflictReplayEnabled(replay);
        solver.setNodePropagationLoopEnabled(loop);
        solver.load(lp);
        const auto result = solver.solve();
        const auto& stats = solver.getLpStats();
        const auto& replays = solver.getConflictStats().replays;
        const auto& loops = solver.getConflictStats().node_loops;
        replayed += replays.tried;
        looped += loops.nodes;
        return std::tuple{result.status,
                          result.objective,
                          result.nodes,
                          result.lp_iterations,
                          result.work_units,
                          stats.inherited_bound_nodes,
                          stats.inherited_bound_columns,
                          replays.tried,
                          replays.learned,
                          replays.row_visits,
                          replays.clause_literals,
                          loops.nodes,
                          loops.learned,
                          loops.clause_tightenings,
                          loops.row_visits,
                          loops.clause_literals};
    };
    std::int64_t inherited = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed) {
        CAPTURE(seed);
        const Model model(seed);
        const auto expected = run(model.lp);
        inherited += std::get<6>(expected);
        for (Int repeat = 0; repeat < 3; ++repeat) {
            CHECK((run(model.lp) == expected));
        }
    }
    CHECK(inherited > 0);
    CHECK((replayed > 0) == replay);
    CHECK((looped > 0) == loop);
}
