#include "lp/nd_ordering.h"
#include "mipx/sparse_cholesky.h"

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;
using mipx::detail::NdInfo;
using mipx::detail::ndMaxDepth;
using mipx::detail::ndOrder;

namespace {

// Lower-triangle compressed columns of a symmetric pattern, diagonal included.
struct Graph {
    Index n = 0;
    std::vector<Index> col_starts;
    std::vector<Index> rows;
};

Graph fromEdges(Index n, const std::vector<std::pair<Index, Index>>& edges) {
    std::vector<std::vector<Index>> cols(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        cols[i].push_back(i);
    }
    for (const auto& [a, b] : edges) {
        cols[std::min(a, b)].push_back(std::max(a, b));
    }
    Graph g;
    g.n = n;
    g.col_starts.push_back(0);
    for (auto& col : cols) {
        std::sort(col.begin(), col.end());
        g.rows.insert(g.rows.end(), col.begin(), col.end());
        g.col_starts.push_back(static_cast<Index>(g.rows.size()));
    }
    return g;
}

std::vector<Index> order(const Graph& g, NdInfo& info) {
    std::vector<Index> perm;
    std::vector<Index> iperm;
    REQUIRE(ndOrder(g.n, g.col_starts, g.rows, perm, iperm, {}, &info));
    REQUIRE(perm.size() == static_cast<std::size_t>(g.n));
    REQUIRE(iperm.size() == static_cast<std::size_t>(g.n));
    std::vector<Index> sorted = perm;
    std::sort(sorted.begin(), sorted.end());
    bool valid = true;
    for (Index k = 0; k < g.n; ++k) {
        valid = valid && sorted[k] == k && iperm[perm[k]] == k;
    }
    REQUIRE(valid);
    return perm;
}

std::size_t nnzL(const Graph& g, const std::vector<Index>& perm) {
    SparseCholesky chol;
    REQUIRE(chol.analyze(g.n, g.col_starts, g.rows, perm));
    return chol.stats().nnz_l;
}

// `count` paths of `length` nodes, the first node of each joined to a hub.
Graph pathsOnHub(Index count, Index length) {
    std::vector<std::pair<Index, Index>> edges;
    for (Index c = 0; c < count; ++c) {
        const Index first = 1 + c * length;
        edges.emplace_back(0, first);
        for (Index k = 1; k < length; ++k) {
            edges.emplace_back(first + k - 1, first + k);
        }
    }
    return fromEdges(1 + count * length, edges);
}

}  // namespace

TEST_CASE("ND returns a valid permutation on random patterns", "[nd]") {
    for (unsigned seed = 1; seed <= 30; ++seed) {
        std::mt19937 rng(seed);
        const Index n = std::uniform_int_distribution<Index>(1, 600)(rng);
        std::uniform_int_distribution<Index> node(0, n - 1);
        std::vector<std::pair<Index, Index>> edges;
        // From mostly isolated nodes to about four neighbours each; the
        // duplicates and self-loops stay in.
        const Index m = std::uniform_int_distribution<Index>(0, 2 * n)(rng);
        for (Index e = 0; e < m; ++e) {
            edges.emplace_back(node(rng), node(rng));
        }
        NdInfo info;
        order(fromEdges(n, edges), info);
        CHECK(info.max_depth <= ndMaxDepth(n));
    }
    NdInfo info;
    CHECK(order(fromEdges(0, {}), info).empty());
}

TEST_CASE("ND splits a subgraph of many components before it bisects it (#629)", "[nd]") {
    // Once the hub is the separator, 20,000 components are left. Bisecting
    // them together peels one off per level, 20,000 levels deep.
    for (const Index length : {1, 3}) {
        INFO("length " << length);
        const Graph g = pathsOnHub(20000, length);
        NdInfo info;
        const auto perm = order(g, info);
        CHECK(info.max_depth <= 2);
        CHECK(info.depth_limited == 0);
        // Each path is eliminated towards the hub: no fill but the hub's row.
        CHECK(nnzL(g, perm) <= g.rows.size() + static_cast<std::size_t>(g.n));
    }
}

TEST_CASE("ND bounds its depth on a connected graph that splits unevenly (#629)", "[nd]") {
    // Pairs (s_i, v_i), s_i adjacent to its v_i and to every later pair: a
    // search from v_i has levels {v_i}, {s_i and earlier}, all the rest, and
    // the rest is connected, so each bisection peels a few nodes off.
    constexpr Index kPairs = 400;
    const auto s = [](Index i) { return 2 * (kPairs - 1 - i); };
    std::vector<std::pair<Index, Index>> edges;
    for (Index i = 0; i < kPairs; ++i) {
        edges.emplace_back(s(i), s(i) + 1);
        for (Index j = i + 1; j < kPairs; ++j) {
            edges.emplace_back(s(i), s(j));
            edges.emplace_back(s(i), s(j) + 1);
        }
    }
    const Graph g = fromEdges(2 * kPairs, edges);
    NdInfo info;
    const auto perm = order(g, info);
    CHECK(info.max_depth == ndMaxDepth(g.n));
    CHECK(info.depth_limited == 1);
    // The graph is chordal, so a perfect order has no fill; this one has little.
    CHECK(nnzL(g, perm) <= g.rows.size() + g.rows.size() / 50);
}

TEST_CASE("ND stops on a raised flag", "[nd]") {
    const Graph g = pathsOnHub(100, 3);
    const std::atomic<bool> stop{true};
    std::vector<Index> perm;
    std::vector<Index> iperm;
    CHECK_FALSE(ndOrder(g.n, g.col_starts, g.rows, perm, iperm, Deadline{}.orStop(&stop)));
}
