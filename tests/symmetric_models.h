#pragma once

// Small symmetric models with a known optimum, solved by enumeration, and the
// tree settings the symmetry tests solve them under.

#include "mipx/lp_problem.h"
#include "mipx/sparse_matrix.h"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace mipx::symmetric_models {

struct Model {
    std::string name;
    LpProblem lp;
};

/// Columns in [0, upper], binary when upper is 1, else integer.
inline LpProblem binaryModel(Index num_cols, std::vector<Real> obj, std::vector<Real> row_lower,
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
inline LpProblem binPacking(const std::vector<Real>& weights, Index bins, Real capacity) {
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
inline LpProblem colouring(Index vertices, const std::vector<std::pair<Index, Index>>& edges,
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
inline LpProblem circulantCover(Index n, Index width, Real demand = 1.0, Real upper = 1.0) {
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
inline LpProblem vertexCover(Index vertices, const std::vector<std::pair<Index, Index>>& edges,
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

/// The least objective over every integer point of the box of the columns'
/// bounds, all of them integer with a lower bound of zero, or infinity when
/// none is feasible.
inline Real bruteForce(const LpProblem& lp) {
    std::vector<std::uint64_t> values(static_cast<std::size_t>(lp.num_cols));
    std::uint64_t points = 1;
    for (Index j = 0; j < lp.num_cols; ++j) {
        REQUIRE(lp.col_lower[j] == 0.0);
        values[j] = static_cast<std::uint64_t>(lp.col_upper[j]) + 1;
        points *= values[j];
        REQUIRE(points <= (std::uint64_t{1} << 22));
    }
    const auto& csr = lp.matrix;
    std::vector<Real> x(static_cast<std::size_t>(lp.num_cols), 0.0);
    Real best = std::numeric_limits<Real>::infinity();
    for (std::uint64_t point = 0; point < points; ++point) {
        Real value = 0.0;
        std::uint64_t rest = point;
        for (Index j = 0; j < lp.num_cols; ++j) {
            x[j] = static_cast<Real>(rest % values[j]);
            rest /= values[j];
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

inline std::vector<Model> symmetricModels() {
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
inline bool fixesGeneralIntegers(const std::string& name) {
    return name.starts_with("integer cover of two 5-cycles");
}

/// A way to run the tree: presolve and cuts on or off, threads, the conflict
/// options that read node bounds, and conflicts shared between the threads.
struct TreeSettings {
    std::string name;
    bool presolve = false;
    Int threads = 1;
    bool conflict_options = false;
    bool shared_conflicts = false;
};

inline std::vector<TreeSettings> treeSettings() {
    return {
        {"presolve and cuts off", false, 1, false},
        {"presolve and cuts on", true, 1, false},
        {"conflict restarts, bound learning, ray shortening, LP proofs", false, 1, true},
        {"two threads", false, 2, false},
        {"two threads, shared conflicts, bound learning, ray shortening, LP proofs", false, 2,
         false, true},
    };
}

}  // namespace mipx::symmetric_models
