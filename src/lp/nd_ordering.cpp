#include "nd_ordering.h"

#include "mipx/amd_ordering.h"
#include "nd_separator.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

// Recursive bisection: split the graph at a small separator, order each half,
// then number the separator last. The separator is multilevel (#633,
// nd_separator.h); the breadth-first level sets it replaced were large on
// low-diameter graphs, which is why the barrier's Auto ordering took AMD
// (#632).

namespace mipx::detail {

namespace {

constexpr std::size_t kLeafNodes = 64;
constexpr double kDenseAlpha = 10.0;  // AmdOptions::dense_alpha's default

// Tuned on the Netlib set of #632 (#633): a subgraph whose separator holds
// more than this share of its nodes, or more nodes than its smaller part, is
// left whole for minimum degree. Without these limits ND's NE fill summed to
// 1.034 of AMD's; with them 1.000.
constexpr double kMaxSeparatorShare = 0.2;
// Separators tried on a subgraph of more than kTrialNodes nodes, keeping the
// smallest relative to its smaller part: summed NE fill 1.000 -> 0.987 of
// AMD's, augmented 1.132 -> 1.126 (geometric mean 1.043 -> 1.015), and the
// 10x10x10 grid's factor below AMD's again, for about five times the
// separator time.
constexpr int kSeparatorTrials = 5;
constexpr Index kTrialNodes = 100;

// A subgraph in compressed columns, both triangles, in local node numbers.
struct LocalGraph {
    Index n = 0;
    std::vector<Index> starts;  // ndSeparator() takes Index offsets
    std::vector<Index> neighbours;

    [[nodiscard]] std::span<const Index> adjacent(Index u) const {
        return std::span(neighbours)
            .subspan(static_cast<std::size_t>(starts[u]),
                     static_cast<std::size_t>(starts[u + 1] - starts[u]));
    }
};

struct Bisection {
    std::vector<Index> part0;
    std::vector<Index> part1;
    std::vector<Index> separator;
};

// Breadth-first from `start`: appends the nodes reached to `queue`, in order,
// and sets their dist. Nodes with dist >= 0 count as reached already.
void breadthFirst(const LocalGraph& g, Index start, std::vector<Index>& dist,
                  std::vector<Index>& queue) {
    std::size_t head = queue.size();
    dist[start] = 0;
    queue.push_back(start);
    for (; head < queue.size(); ++head) {
        const Index u = queue[head];
        for (const Index v : g.adjacent(u)) {
            if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }
}

// A separator's size over its smaller part's: lower is better, and an empty
// part is worst.
double separatorCost(const std::vector<NdSide>& where) {
    std::array<std::size_t, 3> count{};
    for (const NdSide side : where) {
        ++count[static_cast<std::size_t>(side)];
    }
    const std::size_t smaller = std::min(count[0], count[1]);
    return smaller == 0 ? std::numeric_limits<double>::infinity()
                        : static_cast<double>(count[2]) / static_cast<double>(smaller);
}

// Elimination tree of g under the order perm (Liu's algorithm with path
// compression; Davis 2006, cs_etree).
std::vector<Index> eliminationTree(const LocalGraph& g, std::span<const Index> perm,
                                   std::span<const Index> iperm) {
    std::vector<Index> parent(static_cast<std::size_t>(g.n), -1);
    std::vector<Index> ancestor(static_cast<std::size_t>(g.n), -1);
    for (Index k = 0; k < g.n; ++k) {
        for (const Index v : g.adjacent(perm[k])) {
            for (Index i = iperm[v]; i != -1 && i < k;) {
                const Index next = ancestor[i];
                ancestor[i] = k;
                if (next == -1) {
                    parent[i] = k;
                }
                i = next;
            }
        }
    }
    return parent;
}

// nnz(L), diagonal included, in the first `lead` columns of g's factor under
// the order perm, from the row subtrees (Davis 2006, cs_ereach); a walk
// stops at the first column past them, as its ancestors all are.
std::size_t leadingFill(const LocalGraph& g, Index lead, std::span<const Index> perm,
                        std::span<const Index> iperm) {
    const std::vector<Index> parent = eliminationTree(g, perm, iperm);
    auto fill = static_cast<std::size_t>(lead);
    std::vector<Index> mark(static_cast<std::size_t>(g.n), -1);
    for (Index k = 0; k < g.n; ++k) {
        mark[k] = k;
        for (const Index v : g.adjacent(perm[k])) {
            for (Index j = iperm[v]; j >= 0 && j < std::min(k, lead) && mark[j] != k;
                 j = parent[j]) {
                mark[j] = k;
                ++fill;
            }
        }
    }
    return fill;
}

// Bisects a connected subgraph at a multilevel vertex separator, the best of
// several on a large subgraph. `seed` is distinct for every bisection.
Bisection bisect(const LocalGraph& g, std::span<const Index> nodes, std::uint64_t seed) {
    const int trials = g.n > kTrialNodes ? kSeparatorTrials : 1;
    std::vector<NdSide> where;
    double best = std::numeric_limits<double>::infinity();
    for (int t = 0; t < trials; ++t) {
        auto trial = ndSeparator(g.n, g.starts, g.neighbours,
                                 seed * kSeparatorTrials + static_cast<std::uint64_t>(t));
        const double cost = separatorCost(trial);
        if (where.empty() || cost < best) {
            best = cost;
            where = std::move(trial);
        }
    }
    Bisection split;
    for (Index u = 0; u < g.n; ++u) {
        auto& part = where[u] == NdSide::Part0   ? split.part0
                     : where[u] == NdSide::Part1 ? split.part1
                                                 : split.separator;
        part.push_back(nodes[u]);
    }
    return split;
}

class Dissection {
public:
    Dissection(std::vector<std::vector<Index>> adj, const Deadline& deadline)
        : adj_(std::move(adj)),
          deadline_(deadline),
          max_depth_(ndMaxDepth(static_cast<Index>(adj_.size()))),
          local_(adj_.size(), -1),
          block_(adj_.size(), 0) {}

    // Assigns every node its constraint block, the `last` nodes (left out of
    // adj) in the final one; false when the deadline passed.
    bool run(std::span<const Index> last) {
        // Each component's nodes in breadth-first order.
        std::vector<bool> visited(adj_.size(), false);
        for (const Index i : last) {
            visited[i] = true;
        }
        for (Index i = 0; i < static_cast<Index>(adj_.size()); ++i) {
            if (visited[i]) {
                continue;
            }
            std::vector<Index> comp{i};
            visited[i] = true;
            for (std::size_t head = 0; head < comp.size(); ++head) {
                for (const Index v : adj_[comp[head]]) {
                    if (!visited[v]) {
                        visited[v] = true;
                        comp.push_back(v);
                    }
                }
            }
            if (!orderSubgraph(std::move(comp), 0)) {
                return false;
            }
        }
        block(last);
        return true;
    }

    // Each node's block: AMD eliminates block 0 first, then block 1, and so
    // on. Blocks come in postorder: both parts of a bisection before its
    // separator.
    [[nodiscard]] std::vector<Index>& blocks() { return block_; }
    [[nodiscard]] const NdInfo& info() const { return info_; }

private:
    // Numbers `nodes`, reached through `depth` bisections. Two frames per
    // bisection at most: a disconnected subgraph, then its component.
    bool orderSubgraph(std::vector<Index> nodes, Index depth) {
        if (deadline_.passed()) {
            return false;
        }
        info_.max_depth = std::max(info_.max_depth, depth);
        if (nodes.size() <= kLeafNodes) {
            block(nodes);
            return true;
        }
        // The subgraph is released before recursing, so the frames do not
        // hold one copy of the graph per level; a bisection keeps `nodes`
        // for its fill test, one list of the nodes per level.
        Bisection split;
        std::vector<std::vector<Index>> comps;
        {
            const LocalGraph g = localGraph(nodes);
            comps = components(g, nodes);
            if (comps.size() == 1) {
                comps.clear();
                if (depth >= max_depth_) {
                    ++info_.depth_limited;
                    block(nodes);
                    return true;
                }
                split = bisect(g, nodes, ++bisections_);
                // No separator splits it well (a clique, say): minimum degree
                // orders it as well as anything.
                const std::size_t sep = split.separator.size();
                if (std::min(split.part0.size(), split.part1.size()) <
                        std::max<std::size_t>(sep, 1) ||
                    static_cast<double>(sep) >
                        kMaxSeparatorShare * static_cast<double>(nodes.size())) {
                    ++info_.unsplit;
                    block(nodes);
                    return true;
                }
            }
        }
        if (!comps.empty()) {
            std::vector<Index>().swap(nodes);
            for (auto& comp : comps) {
                if (!orderSubgraph(std::move(comp), depth)) {
                    return false;
                }
            }
            return true;
        }
        // The subgraph's blocks are the last ones made, from first_block on.
        const Index first_block = blocks_;
        if (!orderSubgraph(std::move(split.part0), depth + 1) ||
            !orderSubgraph(std::move(split.part1), depth + 1)) {
            return false;
        }
        // Separator is numbered last.
        block(split.separator);
        // Keep the dissection only if it fills less than minimum degree on
        // the whole subgraph (#671): on banded and staircase models, maros-r7
        // most of all, separators that take column nodes of the augmented
        // system filled far more than AMD. Netlib (#632 set) augmented fill
        // 1.126 -> 0.951 of AMD's, NE 0.987 -> 0.976.
        const auto dissected = subgraphFill(nodes, first_block);
        const auto whole = subgraphFill(nodes, -1);
        if (!dissected || !whole) {
            return false;
        }
        if (*whole <= *dissected) {
            ++info_.filled_more;
            blocks_ = first_block;
            block(nodes);
        }
        return true;
    }

    // nnz(L) in the columns of `nodes` (diagonal included) when constrained
    // AMD orders them before their other neighbours (the halo: separators
    // above, numbered later), in the blocks they have from first_block on, or
    // in one block when first_block < 0. No order of `nodes` changes the fill
    // among the halo, and no node outside `nodes` and its halo changes AMD's
    // choices within `nodes`, so this compares the two as the final
    // constrained AMD orders them, up to its tie-breaking. Empty when the
    // deadline passed.
    std::optional<std::size_t> subgraphFill(std::span<const Index> unsorted, Index first_block) {
        // In the graph's order, so that at the root, without a halo, one
        // block is exactly AMD's order.
        std::vector<Index> nodes(unsorted.begin(), unsorted.end());
        std::sort(nodes.begin(), nodes.end());
        const auto inner = static_cast<Index>(nodes.size());
        const LocalGraph g = haloGraph(nodes);
        std::vector<Index> sets(static_cast<std::size_t>(g.n), 0);
        Index halo_set = 1;
        if (first_block >= 0) {
            halo_set = blocks_ - first_block;
            for (Index u = 0; u < inner; ++u) {
                sets[u] = block_[nodes[u]] - first_block;
            }
        }
        std::fill(sets.begin() + inner, sets.end(), halo_set);
        AmdOptions opts;
        opts.dense_alpha = -1.0;
        opts.constraint = sets;
        std::vector<Index> perm;
        std::vector<Index> iperm;
        if (!amdOrder(g.n, g.starts, g.neighbours, perm, iperm, opts, nullptr, deadline_)) {
            return std::nullopt;
        }
        return leadingFill(g, inner, perm, iperm);
    }

    // `nodes` (sorted) and their halo, numbered locally in that order, the
    // halo as met; edges within the halo are left out, as they change
    // nothing in the columns of `nodes`.
    LocalGraph haloGraph(std::span<const Index> nodes) {
        const auto inner = static_cast<Index>(nodes.size());
        for (Index u = 0; u < inner; ++u) {
            local_[nodes[u]] = u;
        }
        LocalGraph g;
        std::vector<Index> halo;
        std::vector<std::vector<Index>> halo_adj;
        g.starts.push_back(0);
        for (Index u = 0; u < inner; ++u) {
            for (const Index other : adj_[nodes[u]]) {
                if (local_[other] < 0) {
                    local_[other] = inner + static_cast<Index>(halo.size());
                    halo.push_back(other);
                    halo_adj.emplace_back();
                }
                const Index v = local_[other];
                g.neighbours.push_back(v);
                if (v >= inner) {
                    halo_adj[v - inner].push_back(u);
                }
            }
            g.starts.push_back(static_cast<Index>(g.neighbours.size()));
        }
        for (const auto& a : halo_adj) {
            g.neighbours.insert(g.neighbours.end(), a.begin(), a.end());
            g.starts.push_back(static_cast<Index>(g.neighbours.size()));
        }
        for (const Index v : nodes) {
            local_[v] = -1;
        }
        for (const Index v : halo) {
            local_[v] = -1;
        }
        g.n = inner + static_cast<Index>(halo.size());
        return g;
    }

    // Makes `nodes` the next constraint block.
    void block(std::span<const Index> nodes) {
        for (const Index v : nodes) {
            block_[v] = blocks_;
        }
        ++blocks_;
    }

    LocalGraph localGraph(std::span<const Index> nodes) {
        LocalGraph g;
        g.n = static_cast<Index>(nodes.size());
        g.starts.reserve(nodes.size() + 1);
        g.starts.push_back(0);
        for (Index u = 0; u < g.n; ++u) {
            local_[nodes[u]] = u;
        }
        for (const Index node : nodes) {
            for (const Index other : adj_[node]) {
                if (local_[other] >= 0) {
                    g.neighbours.push_back(local_[other]);
                }
            }
            // Both triangles: twice the input's off-diagonal entries.
            assert(g.neighbours.size() <=
                   static_cast<std::size_t>(std::numeric_limits<Index>::max()));
            g.starts.push_back(static_cast<Index>(g.neighbours.size()));
        }
        for (const Index node : nodes) {
            local_[node] = -1;
        }
        return g;
    }

    // The subgraph's connected components, each with its nodes in the order
    // `nodes` has them.
    static std::vector<std::vector<Index>> components(const LocalGraph& g,
                                                      std::span<const Index> nodes) {
        std::vector<Index> dist(nodes.size(), -1);
        std::vector<Index> queue;
        queue.reserve(nodes.size());
        std::vector<std::vector<Index>> comps;
        for (Index u = 0; u < g.n; ++u) {
            if (dist[u] >= 0) {
                continue;
            }
            const std::size_t first = queue.size();
            breadthFirst(g, u, dist, queue);
            auto& comp =
                comps.emplace_back(queue.begin() + static_cast<std::ptrdiff_t>(first), queue.end());
            std::sort(comp.begin(), comp.end());
            for (Index& v : comp) {
                v = nodes[v];
            }
        }
        return comps;
    }

    std::vector<std::vector<Index>> adj_;
    Deadline deadline_;
    Index max_depth_;
    std::vector<Index> local_;  // a node's number in localGraph(), else -1
    std::vector<Index> block_;
    Index blocks_ = 0;
    std::uint64_t bisections_ = 0;  // seeds each bisection's random choices
    NdInfo info_;
};

}  // namespace

Index ndMaxDepth(Index n) {
    return 4 * static_cast<Index>(std::bit_width(static_cast<unsigned>(std::max<Index>(n, 0))));
}

bool ndOrder(Index n, std::span<const Index> col_starts, std::span<const Index> row_indices,
             std::vector<Index>& perm, std::vector<Index>& iperm, const Deadline& deadline,
             NdInfo* info) {
    // Symmetric adjacency lists, without the diagonal or duplicates.
    std::vector<std::vector<Index>> adj(static_cast<std::size_t>(n));
    for (Index j = 0; j < n; ++j) {
        for (Index p = col_starts[j]; p < col_starts[j + 1]; ++p) {
            const Index i = row_indices[p];
            if (i != j) {
                adj[j].push_back(i);
                adj[i].push_back(j);
            }
        }
    }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

    // Dense nodes leave the graph and are numbered last, by AMD's rule.
    const auto dense_degree =
        static_cast<std::size_t>(std::max(16.0, kDenseAlpha * std::sqrt(static_cast<double>(n))));
    std::vector<Index> dense;
    std::vector<char> is_dense(static_cast<std::size_t>(n), 0);
    for (Index i = 0; i < n; ++i) {
        if (adj[i].size() > dense_degree) {
            dense.push_back(i);
            is_dense[i] = 1;
        }
    }
    if (!dense.empty()) {
        for (auto& a : adj) {
            std::erase_if(a, [&](Index v) { return is_dense[v] != 0; });
        }
        for (const Index i : dense) {
            std::vector<Index>().swap(adj[i]);
        }
    }

    Dissection dissection(std::move(adj), deadline);
    const bool done = dissection.run(dense);
    if (info != nullptr) {
        *info = dissection.info();
    }
    if (!done) {
        perm.clear();
        iperm.clear();
        return false;
    }
    // One constrained minimum degree over the whole graph orders within the
    // blocks (as NESDIS + CAMD do in SuiteSparse), so a leaf's order sees the
    // separators around it, which ordering each leaf on its own did not:
    // Netlib augmented fill 1.217 -> 1.132 of AMD's.
    AmdOptions opts;
    opts.constraint = dissection.blocks();
    return amdOrder(n, col_starts, row_indices, perm, iperm, opts, nullptr, deadline);
}

}  // namespace mipx::detail
