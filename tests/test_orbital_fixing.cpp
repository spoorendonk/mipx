#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"
#include "mipx/orbital_fixing_propagator.h"
#include "mipx/sparse_matrix.h"
#include "mipx/symmetry_detection.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace mipx;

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

// --- Small models with a known optimum, solved by enumeration. ---

struct Model {
    std::string name;
    LpProblem lp;
};

/// Columns in [0, upper], binary when upper is 1, else integer.
LpProblem binaryModel(Index num_cols, std::vector<Real> obj, std::vector<Real> row_lower,
                      std::vector<Real> row_upper, std::vector<Triplet> triplets,
                      Real upper = 1.0) {
    LpProblem lp;
    lp.num_cols = num_cols;
    lp.obj = std::move(obj);
    lp.col_lower.assign(static_cast<std::size_t>(num_cols), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(num_cols), upper);
    lp.col_type.assign(static_cast<std::size_t>(num_cols),
                       upper == 1.0 ? VarType::Binary : VarType::Integer);
    lp.num_rows = static_cast<Index>(row_lower.size());
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(lp.num_rows, num_cols, std::move(triplets));
    return lp;
}

/// Bin packing: x[item][bin] at item * bins + bin, then y[bin]; fewest bins.
LpProblem binPacking(const std::vector<Real>& weights, Index bins, Real capacity) {
    const auto items = static_cast<Index>(weights.size());
    const Index n = items * bins + bins;
    std::vector<Real> obj(static_cast<std::size_t>(n), 0.0);
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (Index b = 0; b < bins; ++b) {
        obj[items * bins + b] = 1.0;
    }
    for (Index i = 0; i < items; ++i) {
        const auto r = static_cast<Index>(lo.size());
        lo.push_back(1.0);
        up.push_back(1.0);
        for (Index b = 0; b < bins; ++b) {
            trips.push_back({r, i * bins + b, 1.0});
        }
    }
    for (Index b = 0; b < bins; ++b) {
        const auto r = static_cast<Index>(lo.size());
        lo.push_back(-kInf);
        up.push_back(0.0);
        for (Index i = 0; i < items; ++i) {
            trips.push_back({r, i * bins + b, weights[i]});
        }
        trips.push_back({r, items * bins + b, -capacity});
    }
    return binaryModel(n, std::move(obj), std::move(lo), std::move(up), std::move(trips));
}

/// Vertex colouring: x[v][c] at v * colours + c, then w[c]; fewest colours.
LpProblem colouring(Index vertices, const std::vector<std::pair<Index, Index>>& edges,
                    Index colours) {
    const Index n = vertices * colours + colours;
    std::vector<Real> obj(static_cast<std::size_t>(n), 0.0);
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (Index c = 0; c < colours; ++c) {
        obj[vertices * colours + c] = 1.0;
    }
    for (Index v = 0; v < vertices; ++v) {
        const auto r = static_cast<Index>(lo.size());
        lo.push_back(1.0);
        up.push_back(1.0);
        for (Index c = 0; c < colours; ++c) {
            trips.push_back({r, v * colours + c, 1.0});
        }
    }
    for (const auto& [u, v] : edges) {
        for (Index c = 0; c < colours; ++c) {
            const auto r = static_cast<Index>(lo.size());
            lo.push_back(-kInf);
            up.push_back(0.0);
            trips.push_back({r, u * colours + c, 1.0});
            trips.push_back({r, v * colours + c, 1.0});
            trips.push_back({r, vertices * colours + c, -1.0});
        }
    }
    return binaryModel(n, std::move(obj), std::move(lo), std::move(up), std::move(trips));
}

/// Cover every window of `width` consecutive columns on a cycle of `n` at
/// least `demand` times, with columns in [0, upper] of cost 1.
LpProblem circulantCover(Index n, Index width, Real demand = 1.0, Real upper = 1.0) {
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        lo.push_back(demand);
        up.push_back(kInf);
        for (Index k = 0; k < width; ++k) {
            trips.push_back({i, (i + k) % n, 1.0});
        }
    }
    return binaryModel(n, std::vector<Real>(static_cast<std::size_t>(n), 1.0), std::move(lo),
                       std::move(up), std::move(trips), upper);
}

/// Cover every edge at least once with columns in [0, upper] of cost 1.
LpProblem vertexCover(Index vertices, const std::vector<std::pair<Index, Index>>& edges,
                      Real upper) {
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (const auto& [u, v] : edges) {
        const auto r = static_cast<Index>(lo.size());
        lo.push_back(1.0);
        up.push_back(kInf);
        trips.push_back({r, u, 1.0});
        trips.push_back({r, v, 1.0});
    }
    return binaryModel(vertices, std::vector<Real>(static_cast<std::size_t>(vertices), 1.0),
                       std::move(lo), std::move(up), std::move(trips), upper);
}

/// The least objective over every integer point of the box [0, upper]^n, all
/// columns with one upper bound, or infinity when none is feasible.
Real bruteForce(const LpProblem& lp) {
    const auto values = static_cast<std::uint64_t>(lp.col_upper[0]) + 1;
    std::uint64_t points = 1;
    for (Index j = 0; j < lp.num_cols; ++j) {
        REQUIRE(lp.col_upper[j] == lp.col_upper[0]);
        points *= values;
        REQUIRE(points <= (std::uint64_t{1} << 22));
    }
    const auto& csr = lp.matrix;
    std::vector<Real> x(static_cast<std::size_t>(lp.num_cols), 0.0);
    Real best = std::numeric_limits<Real>::infinity();
    for (std::uint64_t point = 0; point < points; ++point) {
        Real value = 0.0;
        std::uint64_t rest = point;
        for (Index j = 0; j < lp.num_cols; ++j) {
            x[j] = static_cast<Real>(rest % values);
            rest /= values;
            value += lp.obj[j] * x[j];
        }
        if (value >= best) {
            continue;
        }
        bool feasible = true;
        for (Index i = 0; i < lp.num_rows && feasible; ++i) {
            Real activity = 0.0;
            const auto row = csr.row(i);
            for (std::size_t k = 0; k < row.indices.size(); ++k) {
                activity += row.values[k] * x[row.indices[k]];
            }
            feasible = activity >= lp.row_lower[i] - 1e-9 && activity <= lp.row_upper[i] + 1e-9;
        }
        if (feasible) {
            best = value;
        }
    }
    return best;
}

std::vector<Model> symmetricModels() {
    const std::vector<std::pair<Index, Index>> five_cycle = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}};
    const std::vector<std::pair<Index, Index>> wheel = {{0, 1}, {1, 2}, {2, 3}, {3, 0},
                                                        {4, 0}, {4, 1}, {4, 2}, {4, 3}};
    std::vector<std::pair<Index, Index>> two_cycles = five_cycle;
    for (const auto& [u, v] : five_cycle) {
        two_cycles.emplace_back(u + 5, v + 5);
    }
    return {
        {"bin packing, equal weights", binPacking({3, 3, 3, 3}, 3, 6)},
        {"bin packing, two weights", binPacking({4, 4, 2, 2}, 3, 6)},
        {"bin packing, infeasible", binPacking({4, 4, 4, 4}, 3, 6)},
        {"colouring a 5-cycle", colouring(5, five_cycle, 3)},
        {"colouring a wheel", colouring(5, wheel, 3)},
        {"circulant cover 10/3", circulantCover(10, 3)},
        {"circulant cover 13/4", circulantCover(13, 4)},
        {"circulant cover 12/5", circulantCover(12, 5)},
        // General integers: a branch inside [0, 3] leaves a column of the
        // third kind, neither at its lower nor its upper bound.
        {"integer circulant cover 9/2", circulantCover(9, 2, 3.0, 3.0)},
        {"integer circulant cover 8/3", circulantCover(8, 3, 4.0, 3.0)},
        // General integers whose LP point is a half on every column: bound 5,
        // optimum 6, so the tree branches a column of [0, 2] or [0, 3] to zero.
        {"integer cover of two 5-cycles, upper 2", vertexCover(10, two_cycles, 2.0)},
        {"integer cover of two 5-cycles, upper 3", vertexCover(10, two_cycles, 3.0)},
    };
}

/// The general-integer models of symmetricModels(), whose fixing is asserted
/// on its own.
bool fixesGeneralIntegers(const std::string& name) {
    return name.starts_with("integer cover of two 5-cycles");
}

/// A way to run the tree: presolve and cuts on or off, threads, and the
/// conflict options that read node bounds.
struct TreeSettings {
    std::string name;
    bool presolve = false;
    Int threads = 1;
    bool conflict_options = false;
};

std::vector<TreeSettings> treeSettings() {
    return {
        {"presolve and cuts off", false, 1, false},
        {"presolve and cuts on", true, 1, false},
        {"conflict restarts, bound learning, ray shortening, LP proofs", false, 1, true},
        {"two threads", false, 2, false},
    };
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
                     FixingCounts* counts = nullptr) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(settings.presolve);
    solver.setCutsEnabled(settings.presolve);
    solver.setNumThreads(settings.threads);
    if (settings.conflict_options) {
        solver.setConflictRestartThreshold(1);
        // A restart needs more open nodes than it keeps: two, not 32.
        solver.setRestartControls(1 << 20, 2);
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
        if (settings.conflict_options) {
            CHECK(total.conflicts > 0);
            CHECK(total.restarts > 0);
        }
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
