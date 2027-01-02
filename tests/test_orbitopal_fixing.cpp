#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/mip_stats.h"
#include "mipx/orbitopal_fixing_propagator.h"
#include "mipx/sparse_matrix.h"
#include "mipx/symmetry_detection.h"
#include "symmetric_models.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mipx;
using namespace mipx::symmetric_models;

namespace {

/// A rows x cols orbitope on columns 0.. in row-major order.
Orbitope matrix(Index rows, Index cols, Index first = 0) {
    Orbitope orbitope{rows, cols, {}};
    orbitope.columns.resize(static_cast<std::size_t>(rows * cols));
    std::iota(orbitope.columns.begin(), orbitope.columns.end(), first);
    return orbitope;
}

/// A propagator over `num_cols` columns in [0, upper] of one type.
OrbitopalFixingPropagator propagator(const std::vector<Orbitope>& orbitopes, Index num_cols,
                                     Real upper = 1.0, VarType type = VarType::Binary) {
    const std::vector<Real> lower(static_cast<std::size_t>(num_cols), 0.0);
    const std::vector<Real> uppers(static_cast<std::size_t>(num_cols), upper);
    const std::vector<VarType> types(static_cast<std::size_t>(num_cols), type);
    OrbitopalFixingPropagator prop;
    prop.load(orbitopes, lower, uppers, types);
    return prop;
}

BranchDecision atMost(Index col, Real bound) {
    return {col, bound, true, 1};
}
BranchDecision atLeast(Index col, Real bound) {
    return {col, bound, false, 1};
}

struct Applied {
    OrbitopalFixingPropagator::Result result;
    std::vector<Real> lower;
    std::vector<Real> upper;
    std::vector<Index> tightened;
};

/// Apply at a node whose bounds are [0, model_upper] tightened by the path.
Applied applyAt(const OrbitopalFixingPropagator& prop, const std::vector<BranchDecision>& path,
                Index num_cols, Real model_upper = 1.0) {
    Applied out;
    out.lower.assign(static_cast<std::size_t>(num_cols), 0.0);
    out.upper.assign(static_cast<std::size_t>(num_cols), model_upper);
    for (const auto& d : path) {
        if (d.is_upper) {
            out.upper[d.variable] = std::min(out.upper[d.variable], d.bound);
        } else {
            out.lower[d.variable] = std::max(out.lower[d.variable], d.bound);
        }
    }
    OrbitopalFixingPropagator::Scratch scratch;
    out.result = prop.apply(path, out.lower, out.upper, out.tightened, scratch);
    return out;
}

// --- Models with full orbitopes. ---

/// Identical machines: x[t][m] in [0, 3] at t * machines + m units of type t on
/// machine m, then y[m] binary; every type's demand met, each machine's load
/// within its capacity if used; fewest machines.
LpProblem machines(const std::vector<Real>& weights, const std::vector<Real>& demands, Index count,
                   Real capacity) {
    const auto types = static_cast<Index>(weights.size());
    const Index n = types * count + count;
    LpProblem lp;
    lp.num_cols = n;
    lp.obj.assign(static_cast<std::size_t>(n), 0.0);
    lp.col_lower.assign(static_cast<std::size_t>(n), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(n), 3.0);
    lp.col_type.assign(static_cast<std::size_t>(n), VarType::Integer);
    std::vector<Triplet> trips;
    for (Index t = 0; t < types; ++t) {
        const auto r = static_cast<Index>(lp.row_lower.size());
        lp.row_lower.push_back(demands[t]);
        lp.row_upper.push_back(kInf);
        for (Index m = 0; m < count; ++m) {
            trips.push_back({r, t * count + m, 1.0});
        }
    }
    for (Index m = 0; m < count; ++m) {
        const Index y = types * count + m;
        lp.obj[y] = 1.0;
        lp.col_upper[y] = 1.0;
        lp.col_type[y] = VarType::Binary;
        const auto r = static_cast<Index>(lp.row_lower.size());
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(0.0);
        for (Index t = 0; t < types; ++t) {
            trips.push_back({r, t * count + m, weights[t]});
        }
        trips.push_back({r, y, -capacity});
    }
    lp.num_rows = static_cast<Index>(lp.row_lower.size());
    lp.matrix = SparseMatrix(lp.num_rows, n, std::move(trips));
    return lp;
}

/// The two models side by side, with no row in common.
LpProblem sideBySide(const LpProblem& a, const LpProblem& b) {
    LpProblem lp;
    lp.num_cols = a.num_cols + b.num_cols;
    lp.num_rows = a.num_rows + b.num_rows;
    for (const LpProblem* part : {&a, &b}) {
        lp.obj.insert(lp.obj.end(), part->obj.begin(), part->obj.end());
        lp.col_lower.insert(lp.col_lower.end(), part->col_lower.begin(), part->col_lower.end());
        lp.col_upper.insert(lp.col_upper.end(), part->col_upper.begin(), part->col_upper.end());
        lp.col_type.insert(lp.col_type.end(), part->col_type.begin(), part->col_type.end());
        lp.row_lower.insert(lp.row_lower.end(), part->row_lower.begin(), part->row_lower.end());
        lp.row_upper.insert(lp.row_upper.end(), part->row_upper.begin(), part->row_upper.end());
    }
    std::vector<Triplet> trips;
    for (Index i = 0; i < a.num_rows; ++i) {
        const auto row = a.matrix.row(i);
        for (std::size_t k = 0; k < row.indices.size(); ++k) {
            trips.push_back({i, row.indices[k], row.values[k]});
        }
    }
    for (Index i = 0; i < b.num_rows; ++i) {
        const auto row = b.matrix.row(i);
        for (std::size_t k = 0; k < row.indices.size(); ++k) {
            trips.push_back({a.num_rows + i, a.num_cols + row.indices[k], row.values[k]});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// Six odd weights in (25, 50) that sum to 200, in four bins of 100: a bin
/// holds at most three, and three odd weights never fill it, so two bins do
/// not do. The root bound is 2 and the optimum 3, and the tree branches even
/// with presolve and cuts on.
LpProblem oddWeights() {
    return binPacking({27, 29, 31, 35, 37, 41}, 4, 100);
}

/// Where a model's tree branches on its orbitope, so that fixing must fire:
/// with presolve and cuts off, or under every setting.
enum class Fires { Unchecked, Unpresolved, Always };

/// Models whose group has a full orbitope, and with `others` whether it also
/// has generators outside them.
struct OrbitopeModel {
    std::string name;
    LpProblem lp;
    bool others = false;
    Fires fires = Fires::Unchecked;
};

std::vector<OrbitopeModel> orbitopeModels() {
    return {
        // The weights differ: items of one weight are symmetric too, and then
        // the bins' group is not a component of its own.
        {"bin packing", binPacking({5, 4, 3, 2}, 3, 6)},
        {"bin packing, a tight fit", binPacking({4, 3, 2, 1}, 3, 5), false, Fires::Unpresolved},
        {"bin packing, infeasible", binPacking({6, 5, 4, 3.5}, 3, 6)},
        // One unit to a machine: the root bound is 1.9, the optimum 3, so the
        // tree branches on general integers.
        {"identical machines, general integers", machines({6, 7}, {2, 1}, 3, 10), false,
         Fires::Unpresolved},
        {"two bin packings", sideBySide(binPacking({3, 2, 1}, 2, 4), binPacking({4, 3}, 2, 6))},
        {"bin packing beside a circulant cover",
         sideBySide(binPacking({4, 3, 2}, 3, 6), circulantCover(7, 3)), true},
    };
}

enum class Handling { Off, Orbitopal, Both };

struct Counts {
    std::int64_t nodes = 0;
    std::int64_t conflicts = 0;
    std::int64_t restarts = 0;
    MipSymmetryStats stats;
};

MipResult solveModel(const LpProblem& lp, Handling handling, const TreeSettings& settings,
                     Counts* counts = nullptr) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(settings.presolve);
    solver.setCutsEnabled(settings.presolve);
    solver.setNumThreads(settings.threads);
    // No primal heuristics: the tree itself must reach the optimum, so a
    // fixing that cut off every optimum would show as a worse objective.
    solver.setPreRootFeasibilityJumpEnabled(false);
    solver.setPreRootLocalMipEnabled(false);
    solver.setRootFeasibilityJumpRestarts(0);
    solver.setRootLpRoundingIterLimit(0);
    solver.setRootCentralRoundingEnabled(false);
    solver.setRootHeuristicThresholds(1, 1);
    solver.setRootSubMipsEnabled(false);
    solver.setSubMipRensEnabled(false);
    solver.setSubMipRinsEnabled(false);
    solver.setIncumbentDive(0);
    if (settings.conflict_options) {
        solver.setConflictRestartThreshold(1);
        // A restart needs more open nodes than it keeps: two, not 32.
        solver.setRestartControls(1 << 20, 2);
        // With it the trees are too small to restart. The other settings have it.
        solver.setNodePropagationLoopEnabled(false);
    }
    solver.setParallelConflicts(settings.shared_conflicts);
    if (settings.conflict_options || settings.shared_conflicts) {
        solver.setBoundConflictLearningEnabled(true);
        solver.setConflictRayShorteningEnabled(true);
        solver.setConflictLpProofsEnabled(true);
    }
    solver.setOrbitopalFixing(handling != Handling::Off);
    solver.setOrbitalFixing(handling == Handling::Both);
    solver.load(lp);
    MipResult result = solver.solve();
    if (counts != nullptr) {
        counts->stats = solver.getSymmetryStats();
        counts->nodes = counts->stats.orbitopal_fixing_nodes;
        counts->conflicts = solver.getConflictStats().learned;
        counts->restarts = solver.getSearchStats().conflict_restarts;
    }
    return result;
}

/// Whether matrix column c is lexicographically no smaller than c + 1 on the
/// rows `rows`, for every c, at the point x.
bool sorted(const std::vector<Real>& x, const Orbitope& orbitope, const std::vector<Index>& rows) {
    for (Index c = 0; c + 1 < orbitope.cols; ++c) {
        for (const Index r : rows) {
            const Real left = x[orbitope.columns[r * orbitope.cols + c]];
            const Real right = x[orbitope.columns[r * orbitope.cols + c + 1]];
            if (left != right) {
                if (left < right) {
                    return false;
                }
                break;
            }
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Orbitopal fixing: a column branched to one fixes those left of it at one",
          "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(2, 3)}, 6);
    const auto out = applyAt(prop, {atLeast(1, 1.0)}, 6);
    CHECK(out.result.feasible);
    CHECK(out.result.fixed == 1);
    CHECK(out.lower == std::vector<Real>{1, 1, 0, 0, 0, 0});
    CHECK(out.upper == std::vector<Real>{1, 1, 1, 1, 1, 1});
    CHECK(out.tightened == std::vector<Index>{0});
}

TEST_CASE("Orbitopal fixing: a column branched to zero fixes those right of it at zero",
          "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(2, 3)}, 6);
    const auto out = applyAt(prop, {atMost(1, 0.0)}, 6);
    CHECK(out.result.feasible);
    CHECK(out.result.fixed == 1);
    CHECK(out.upper == std::vector<Real>{1, 0, 0, 1, 1, 1});
}

TEST_CASE("Orbitopal fixing: rows are read in the order the path reaches them",
          "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(2, 3)}, 6);
    // Row 1 alone: its first column at zero puts the whole row at zero, which
    // reading row 0 first would not.
    const auto row1_alone = applyAt(prop, {atMost(3, 0.0)}, 6);
    CHECK(row1_alone.upper == std::vector<Real>{1, 1, 1, 0, 0, 0});
    // The same bounds read in both orders: columns (x0, x3) = (?, 0),
    // (x1, x4) = (1, ?), (x2, x5) on rows 0, 1, or the other way round.
    const auto row0_first = applyAt(prop, {atLeast(1, 1.0), atMost(3, 0.0)}, 6);
    CHECK(row0_first.result.feasible);
    CHECK(row0_first.lower == std::vector<Real>{1, 1, 0, 0, 0, 0});
    CHECK(row0_first.upper == std::vector<Real>{1, 1, 1, 0, 0, 1});
    // Row 1 first: column 2 cannot exceed column 1's zero there.
    const auto row1_first = applyAt(prop, {atMost(3, 0.0), atLeast(1, 1.0)}, 6);
    CHECK(row1_first.result.feasible);
    CHECK(row1_first.lower == std::vector<Real>{1, 1, 0, 0, 0, 0});
    CHECK(row1_first.upper == std::vector<Real>{1, 1, 1, 0, 0, 0});
    // Row 1 alone with column 0 of row 0 at one off the path: row 0 is not
    // read, so nothing follows from it.
    const auto off_path = applyAt(prop, {atLeast(4, 1.0)}, 6);
    CHECK(off_path.lower == std::vector<Real>{0, 0, 0, 1, 1, 0});
}

TEST_CASE("Orbitopal fixing: a later row is fixed where the rows before tie",
          "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(2, 3)}, 6);
    // Columns (1, 0), (1, ?), (0, ?) on rows 0, 1: column 1 ties column 0 on
    // row 0, so it cannot exceed it on row 1.
    const auto out =
        applyAt(prop, {atLeast(0, 1.0), atLeast(1, 1.0), atMost(2, 0.0), atMost(3, 0.0)}, 6);
    CHECK(out.result.feasible);
    CHECK(out.upper == std::vector<Real>{1, 1, 0, 0, 0, 1});
}

TEST_CASE("Orbitopal fixing: unsorted bounds cut the node off", "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(1, 3)}, 3);
    const auto out = applyAt(prop, {atMost(0, 0.0), atLeast(2, 1.0)}, 3);
    CHECK_FALSE(out.result.feasible);
}

TEST_CASE("Orbitopal fixing: general integers take bounds, not only fixings",
          "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(1, 3)}, 3, 3.0, VarType::Integer);
    const auto up = applyAt(prop, {atLeast(1, 2.0)}, 3, 3.0);
    CHECK(up.result.feasible);
    CHECK(up.lower == std::vector<Real>{2, 2, 0});
    CHECK(up.upper == std::vector<Real>{3, 3, 3});
    const auto down = applyAt(prop, {atMost(1, 1.0)}, 3, 3.0);
    CHECK(down.lower == std::vector<Real>{0, 0, 0});
    CHECK(down.upper == std::vector<Real>{3, 1, 1});
}

TEST_CASE("Orbitopal fixing: a row it cannot read ends the order", "[orbitopal-fixing]") {
    // Row 1 has no upper bound.
    const std::vector<Real> lower(6, 0.0);
    const std::vector<Real> upper{1, 1, 1, kInf, kInf, kInf};
    const std::vector<VarType> types{VarType::Binary,  VarType::Binary,  VarType::Binary,
                                     VarType::Integer, VarType::Integer, VarType::Integer};
    OrbitopalFixingPropagator prop;
    const std::vector<Orbitope> orbitopes{matrix(2, 3)};
    prop.load(orbitopes, lower, upper, types);
    REQUIRE(prop.numOrbitopes() == 1);
    OrbitopalFixingPropagator::Scratch scratch;
    std::vector<Index> tightened;
    // Row 1 first: row 0 comes after it and is not read.
    std::vector<Real> lo = lower;
    std::vector<Real> up = upper;
    up[0] = 0.0;
    const std::vector<BranchDecision> after{atLeast(3, 2.0), atMost(0, 0.0)};
    CHECK(prop.apply(after, lo, up, tightened, scratch).fixed == 0);
    // Row 0 first: it is read.
    const std::vector<BranchDecision> before{atMost(0, 0.0), atLeast(3, 2.0)};
    CHECK(prop.apply(before, lo, up, tightened, scratch).fixed == 2);
    CHECK(up[1] == 0.0);
    CHECK(up[2] == 0.0);
}

TEST_CASE("Orbitopal fixing: orbitopes it cannot read are not kept", "[orbitopal-fixing]") {
    CHECK(propagator({matrix(2, 3)}, 6, 1.0, VarType::Continuous).empty());
    CHECK(propagator({matrix(2, 3)}, 6, kInf, VarType::Integer).empty());
    CHECK(propagator({}, 6).empty());
    const auto prop = propagator({matrix(2, 2), matrix(1, 2, 4)}, 7);
    CHECK(prop.numOrbitopes() == 2);
    CHECK(prop.handles(0));
    CHECK(prop.handles(5));
    CHECK_FALSE(prop.handles(6));
    CHECK(applyAt(prop, {}, 7).result.fixed == 0);
    // A path off the orbitopes does nothing.
    CHECK(applyAt(prop, {atMost(6, 0.0)}, 7).result.fixed == 0);
}

TEST_CASE("Orbitopal fixing: an orbitope whose first row it cannot read is kept",
          "[orbitopal-fixing]") {
    // Row 0 is continuous, row 1 binary: the tree branches on row 1 alone.
    const std::vector<Real> lower(6, 0.0);
    const std::vector<Real> upper(6, 1.0);
    const std::vector<VarType> types{VarType::Continuous, VarType::Continuous, VarType::Continuous,
                                     VarType::Binary,     VarType::Binary,     VarType::Binary};
    OrbitopalFixingPropagator prop;
    const std::vector<Orbitope> orbitopes{matrix(2, 3)};
    prop.load(orbitopes, lower, upper, types);
    REQUIRE(prop.numOrbitopes() == 1);
    const auto out = applyAt(prop, {atMost(3, 0.0)}, 6);
    CHECK(out.result.feasible);
    CHECK(out.result.fixed == 2);
    CHECK(out.upper == std::vector<Real>{1, 1, 1, 0, 0, 0});
}

TEST_CASE("Orbitopal fixing: two orbitopes are fixed on their own", "[orbitopal-fixing]") {
    const auto prop = propagator({matrix(1, 3), matrix(1, 3, 3)}, 6);
    const auto out = applyAt(prop, {atMost(4, 0.0), atLeast(1, 1.0)}, 6);
    CHECK(out.result.feasible);
    CHECK(out.lower == std::vector<Real>{1, 1, 0, 0, 0, 0});
    CHECK(out.upper == std::vector<Real>{1, 1, 1, 1, 0, 0});
}

TEST_CASE("Orbitopal fixing: keeps every sorted point and tightens to them, by enumeration",
          "[orbitopal-fixing]") {
    std::mt19937 rng(1053);
    OrbitopalFixingPropagator::Scratch scratch;
    for (const auto& [rows, cols, top] :
         {std::tuple{3, 3, 1}, std::tuple{2, 3, 2}, std::tuple{2, 4, 1}, std::tuple{3, 2, 3}}) {
        const Orbitope orbitope = matrix(rows, cols);
        const Index n = rows * cols;
        const auto prop = propagator({orbitope}, n, top, VarType::Integer);
        std::uniform_int_distribution<int> value(0, top);
        for (int trial = 0; trial < 300; ++trial) {
            std::vector<Real> lower(static_cast<std::size_t>(n));
            std::vector<Real> upper(static_cast<std::size_t>(n));
            for (Index j = 0; j < n; ++j) {
                const int a = value(rng);
                const int b = value(rng);
                lower[j] = std::min(a, b);
                upper[j] = std::max(a, b);
            }
            // The path reaches a random number of rows in a random order.
            std::vector<Index> order(static_cast<std::size_t>(rows));
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(std::uniform_int_distribution<std::size_t>(1, order.size())(rng));
            std::vector<BranchDecision> path;
            for (const Index r : order) {
                const Index col = orbitope.columns[r * cols + value(rng) % cols];
                path.push_back(atLeast(col, lower[col]));
            }
            // The sorted points of the box, on the rows read.
            std::vector<std::vector<Real>> kept;
            std::vector<Real> x(lower);
            std::uint64_t points = 1;
            for (Index j = 0; j < n; ++j) {
                points *= static_cast<std::uint64_t>(upper[j] - lower[j]) + 1;
            }
            for (std::uint64_t p = 0; p < points; ++p) {
                std::uint64_t rest = p;
                for (Index j = 0; j < n; ++j) {
                    const auto span = static_cast<std::uint64_t>(upper[j] - lower[j]) + 1;
                    x[j] = lower[j] + static_cast<Real>(rest % span);
                    rest /= span;
                }
                if (sorted(x, orbitope, order)) {
                    kept.push_back(x);
                }
            }
            std::vector<Real> lo = lower;
            std::vector<Real> up = upper;
            std::vector<Index> tightened;
            const auto result = prop.apply(path, lo, up, tightened, scratch);
            INFO(rows << "x" << cols << " in [0, " << top << "], trial " << trial);
            REQUIRE(result.feasible == !kept.empty());
            if (kept.empty()) {
                continue;
            }
            for (Index j = 0; j < n; ++j) {
                Real least = kInf;
                Real most = -kInf;
                for (const auto& point : kept) {
                    // Every sorted point stays.
                    REQUIRE(point[j] >= lo[j]);
                    REQUIRE(point[j] <= up[j]);
                    least = std::min(least, point[j]);
                    most = std::max(most, point[j]);
                }
                // A bound it moves is one some sorted point takes.
                if (lo[j] != lower[j]) {
                    CHECK(lo[j] == least);
                }
                if (up[j] != upper[j]) {
                    CHECK(up[j] == most);
                }
            }
        }
    }
}

TEST_CASE("Orbitopal fixing: models with orbitopes keep their optimum, by enumeration",
          "[orbitopal-fixing]") {
    std::vector<OrbitopeModel> models = orbitopeModels();
    std::vector<Real> expected;
    for (const auto& model : models) {
        INFO(model.name);
        const SymmetryDetectionResult found = detectSymmetry(model.lp);
        REQUIRE_FALSE(found.orbitopes.empty());
        std::size_t in_orbitopes = 0;
        for (const auto& orbitope : found.orbitopes) {
            in_orbitopes += orbitope.columns.size();
        }
        CHECK((in_orbitopes < static_cast<std::size_t>(found.columns_moved)) == model.others);
        expected.push_back(bruteForce(model.lp));
    }
    // Too large to enumerate, and the tree branches under every setting.
    models.push_back({"bin packing, odd weights", oddWeights(), false, Fires::Always});
    expected.push_back(3.0);
    for (const auto& settings : treeSettings()) {
        for (const Handling handling : {Handling::Orbitopal, Handling::Both}) {
            Counts total;
            for (std::size_t m = 0; m < models.size(); ++m) {
                INFO(models[m].name << ", " << settings.name
                                    << (handling == Handling::Both ? ", with orbital fixing" : ""));
                const MipResult off = solveModel(models[m].lp, Handling::Off, settings);
                Counts counts;
                const MipResult on = solveModel(models[m].lp, handling, settings, &counts);
                total.nodes += counts.nodes;
                total.conflicts += counts.conflicts;
                total.restarts += counts.restarts;
                // Fixing must have run in each tree that branches on the
                // orbitope, so that a lost optimum would show in its value.
                if (models[m].fires == Fires::Always ||
                    (models[m].fires == Fires::Unpresolved && !settings.presolve)) {
                    CHECK(counts.stats.orbitopal_fixing_nodes > 0);
                }
                if (!settings.presolve) {
                    CHECK(counts.stats.orbitopal_fixing_orbitopes > 0);
                    // Orbital fixing takes only the generators outside them.
                    CHECK((counts.stats.orbital_fixing_generators > 0) ==
                          (handling == Handling::Both && models[m].others));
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
            // Fixing must have run in the trees of every setting, and the
            // conflict setting must have learned from them and restarted.
            CHECK(total.nodes > 0);
            if (settings.conflict_options) {
                CHECK(total.conflicts > 0);
                CHECK(total.restarts > 0);
            }
        }
    }
}

TEST_CASE("Orbitopal fixing: symmetric models keep their optimum with both kinds of fixing",
          "[orbitopal-fixing]") {
    // The orbital fixing models, most without a full orbitope: orbitopal
    // fixing must leave them, and orbital fixing their groups, intact.
    const TreeSettings settings = treeSettings().front();
    for (const auto& model : symmetricModels()) {
        INFO(model.name);
        const Real expected = bruteForce(model.lp);
        const MipResult on = solveModel(model.lp, Handling::Both, settings);
        if (std::isinf(expected)) {
            CHECK(on.status == Status::Infeasible);
            continue;
        }
        REQUIRE(on.status == Status::Optimal);
        CHECK(on.objective == Catch::Approx(expected));
    }
}

TEST_CASE("Orbitopal fixing: the tree uses the orbitopes and reports them", "[orbitopal-fixing]") {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.setCutsEnabled(false);
    solver.setOrbitopalFixing(true);
    // The root bound is 2, the optimum 3.
    solver.load(oddWeights());
    const MipResult result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK(result.objective == Catch::Approx(3.0));
    const auto& stats = solver.getSymmetryStats();
    CHECK(stats.orbitopal_fixing_orbitopes == 1);
    CHECK(result.nodes > 1);
    CHECK(stats.orbitopal_fixing_nodes > 0);
    CHECK(stats.orbitopal_fixing_columns >= stats.orbitopal_fixing_nodes);
    // The legacy handling is off with orbitopal fixing on.
    CHECK(stats.cuts_added == 0);
    CHECK(stats.orbital_fixing_generators == 0);
}
