#include "lp/nd_ordering.h"
#include "lp/nd_separator.h"
#include "mipx/amd_ordering.h"
#include "mipx/sparse_cholesky.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <random>
#include <utility>
#include <vector>

using namespace mipx;
using mipx::detail::NdInfo;
using mipx::detail::ndMaxDepth;
using mipx::detail::ndOrder;
using mipx::detail::ndSeparator;
using mipx::detail::NdSide;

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

// The edges of a k1 x k2 x k3 grid graph.
std::vector<std::pair<Index, Index>> gridEdges(Index k1, Index k2, Index k3) {
    std::vector<std::pair<Index, Index>> edges;
    const auto id = [&](Index a, Index b, Index c) { return (a * k2 + b) * k3 + c; };
    for (Index a = 0; a < k1; ++a) {
        for (Index b = 0; b < k2; ++b) {
            for (Index c = 0; c < k3; ++c) {
                if (a + 1 < k1) {
                    edges.emplace_back(id(a, b, c), id(a + 1, b, c));
                }
                if (b + 1 < k2) {
                    edges.emplace_back(id(a, b, c), id(a, b + 1, c));
                }
                if (c + 1 < k3) {
                    edges.emplace_back(id(a, b, c), id(a, b, c + 1));
                }
            }
        }
    }
    return edges;
}

// Both directions of every edge, in compressed form, as ndSeparator takes them.
struct Adjacency {
    std::vector<Index> starts;
    std::vector<Index> neighbours;
};

Adjacency adjacency(Index n, const std::vector<std::pair<Index, Index>>& edges) {
    std::vector<std::vector<Index>> adj(static_cast<std::size_t>(n));
    for (const auto& [a, b] : edges) {
        adj[a].push_back(b);
        adj[b].push_back(a);
    }
    Adjacency g;
    g.starts.push_back(0);
    for (const auto& a : adj) {
        g.neighbours.insert(g.neighbours.end(), a.begin(), a.end());
        g.starts.push_back(static_cast<Index>(g.neighbours.size()));
    }
    return g;
}

std::size_t amdFill(const Graph& g) {
    std::vector<Index> perm;
    std::vector<Index> iperm;
    REQUIRE(amdOrder(g.n, g.col_starts, g.rows, perm, iperm));
    return nnzL(g, perm);
}

}  // namespace

TEST_CASE("ndSeparator separates a grid into balanced parts (#633)", "[nd]") {
    constexpr Index k = 40;
    const auto edges = gridEdges(k, k, 1);
    const Index n = k * k;
    const Adjacency g = adjacency(n, edges);
    for (const std::uint64_t seed : {1U, 2U, 3U}) {
        INFO("seed " << seed);
        const auto where = ndSeparator(n, g.starts, g.neighbours, seed);
        REQUIRE(where.size() == static_cast<std::size_t>(n));
        bool separated = true;
        for (const auto& [a, b] : edges) {
            const bool across = (where[a] == NdSide::Part0 && where[b] == NdSide::Part1) ||
                                (where[a] == NdSide::Part1 && where[b] == NdSide::Part0);
            separated = separated && !across;
        }
        CHECK(separated);
        std::array<Index, 3> count{};
        for (const NdSide side : where) {
            ++count[static_cast<std::size_t>(side)];
        }
        CHECK(count[0] * 10 <= n * 6);
        CHECK(count[1] * 10 <= n * 6);
        // A straight cut has k nodes; allow some ragging.
        CHECK(count[2] <= 3 * k / 2);
        CHECK(ndSeparator(n, g.starts, g.neighbours, seed) == where);
    }
}

TEST_CASE("ND fills a 3D grid less than AMD (#633)", "[nd]") {
    constexpr Index k = 15;
    const Graph g = fromEdges(k * k * k, gridEdges(k, k, k));
    NdInfo info;
    const auto perm = order(g, info);
    CHECK(nnzL(g, perm) < amdFill(g));
}

TEST_CASE("ND fills a banded augmented system no more than AMD (#671)", "[nd]") {
    // The augmented system [D A'; A D] of a staircase A, as maros-r7's: each
    // column touches a few consecutive rows near its own place. Separators
    // there take column nodes, and the dissection filled up to 1.5 times
    // AMD's; the fill test leaves such subgraphs whole for minimum degree.
    Index undone = 0;
    for (unsigned seed = 1; seed <= 5; ++seed) {
        INFO("seed " << seed);
        std::mt19937 rng(seed);
        constexpr Index kRows = 300;
        constexpr Index kCols = 3 * kRows;
        std::uniform_int_distribution<Index> width(2, 12);
        std::vector<std::pair<Index, Index>> edges;
        for (Index j = 0; j < kCols; ++j) {
            const Index first = std::min(j / 3, kRows - 2);
            const Index last = std::min(first + width(rng), kRows);
            for (Index i = first; i < last; ++i) {
                edges.emplace_back(j, kCols + i);
            }
        }
        const Graph g = fromEdges(kCols + kRows, edges);
        NdInfo info;
        const auto perm = order(g, info);
        CHECK(nnzL(g, perm) <= amdFill(g));
        undone += info.filled_more;
    }
    CHECK(undone > 0);
}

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
    // Once the hub is in a separator, 1,500 components are left. Bisecting
    // them together peels one off per level, 1,500 levels deep. The hub's
    // degree stays under the dense threshold (10 * sqrt(30,001) ~ 1,732), so
    // it is dissected, not taken out first.
    const Graph g = pathsOnHub(1500, 20);
    NdInfo info;
    const auto perm = order(g, info);
    CHECK(info.max_depth >= 1);
    CHECK(info.max_depth <= 8);
    CHECK(info.depth_limited == 0);
    // Each path is eliminated towards the hub: little fill but the hub's row.
    CHECK(nnzL(g, perm) <= g.rows.size() + static_cast<std::size_t>(g.n));
}

TEST_CASE("ND leaves whole a graph no separator splits (#633)", "[nd]") {
    constexpr Index kNodes = 100;  // degree 99, under the dense threshold of 100
    std::vector<std::pair<Index, Index>> edges;
    for (Index i = 0; i < kNodes; ++i) {
        for (Index j = i + 1; j < kNodes; ++j) {
            edges.emplace_back(i, j);
        }
    }
    const Graph g = fromEdges(kNodes, edges);
    NdInfo info;
    order(g, info);
    CHECK(info.unsplit == 1);
    CHECK(info.max_depth == 0);
}

TEST_CASE("ND orders a graph that is mostly dense nodes with little fill (#629)", "[nd]") {
    // Pairs (s_i, v_i), s_i adjacent to its v_i and to every later pair: a
    // search from v_i has levels {v_i}, {s_i and earlier}, all the rest, and
    // the rest is connected, so a breadth-first bisection peeled a few nodes
    // off per level, down to the depth bound. Now most s_i are dense (more
    // than 10 * sqrt(800) neighbours) and numbered last, and what is left
    // falls apart into small components.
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
    CHECK(info.max_depth == 0);
    CHECK(info.depth_limited == 0);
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
