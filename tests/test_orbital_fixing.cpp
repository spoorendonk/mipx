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

LpProblem binaryModel(Index num_cols, std::vector<Real> obj, std::vector<Real> row_lower,
                      std::vector<Real> row_upper, std::vector<Triplet> triplets) {
    LpProblem lp;
    lp.num_cols = num_cols;
    lp.obj = std::move(obj);
    lp.col_lower.assign(static_cast<std::size_t>(num_cols), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(num_cols), 1.0);
    lp.col_type.assign(static_cast<std::size_t>(num_cols), VarType::Binary);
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

/// Cover every window of `width` consecutive columns on a cycle of `n`, with
/// `cost` the cost of each column.
LpProblem circulantCover(Index n, Index width, Real cost = 1.0) {
    std::vector<Real> lo;
    std::vector<Real> up;
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        lo.push_back(1.0);
        up.push_back(kInf);
        for (Index k = 0; k < width; ++k) {
            trips.push_back({i, (i + k) % n, 1.0});
        }
    }
    return binaryModel(n, std::vector<Real>(static_cast<std::size_t>(n), cost), std::move(lo),
                       std::move(up), std::move(trips));
}

/// The least objective over every 0/1 point, or infinity when none is
/// feasible.
Real bruteForce(const LpProblem& lp) {
    REQUIRE(lp.num_cols <= 22);
    const auto& csr = lp.matrix;
    std::vector<Real> x(static_cast<std::size_t>(lp.num_cols), 0.0);
    Real best = std::numeric_limits<Real>::infinity();
    const std::uint32_t points = 1u << lp.num_cols;
    for (std::uint32_t mask = 0; mask < points; ++mask) {
        Real value = 0.0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            x[j] = ((mask >> j) & 1u) != 0 ? 1.0 : 0.0;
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
    return {
        {"bin packing, equal weights", binPacking({3, 3, 3, 3}, 3, 6)},
        {"bin packing, two weights", binPacking({4, 4, 2, 2}, 3, 6)},
        {"bin packing, infeasible", binPacking({4, 4, 4, 4}, 3, 6)},
        {"colouring a 5-cycle", colouring(5, five_cycle, 3)},
        {"colouring a wheel", colouring(5, wheel, 3)},
        {"circulant cover 10/3", circulantCover(10, 3)},
        {"circulant cover 13/4", circulantCover(13, 4)},
        {"circulant cover 12/5", circulantCover(12, 5)},
    };
}

MipResult solveModel(const LpProblem& lp, bool orbital_fixing, bool presolve,
                     std::int64_t* fixing_nodes = nullptr) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(presolve);
    solver.setCutsEnabled(presolve);
    solver.setOrbitalFixing(orbital_fixing);
    solver.load(lp);
    MipResult result = solver.solve();
    if (fixing_nodes != nullptr) {
        *fixing_nodes += solver.getSymmetryStats().orbital_fixing_nodes;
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
    std::int64_t fixing_nodes = 0;
    for (const auto& model : symmetricModels()) {
        for (const bool presolve : {false, true}) {
            INFO(model.name << (presolve ? ", presolve and cuts on" : ", presolve and cuts off"));
            REQUIRE_FALSE(detectSymmetry(model.lp).generators.empty());
            const Real expected = bruteForce(model.lp);
            const MipResult off = solveModel(model.lp, false, presolve);
            const MipResult on = solveModel(model.lp, true, presolve, &fixing_nodes);
            if (std::isinf(expected)) {
                CHECK(off.status == Status::Infeasible);
                CHECK(on.status == Status::Infeasible);
                continue;
            }
            REQUIRE(off.status == Status::Optimal);
            REQUIRE(on.status == Status::Optimal);
            CHECK(off.objective == Catch::Approx(expected));
            CHECK(on.objective == Catch::Approx(expected));
        }
    }
    // Some of these trees branch, and fixing must have run in them.
    CHECK(fixing_nodes > 0);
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
