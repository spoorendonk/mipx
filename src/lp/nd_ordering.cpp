#include "nd_ordering.h"

#include "mipx/amd_ordering.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <limits>
#include <utility>

// Recursive bisection: split the graph at a small separator, order each half,
// then number the separator last. The separator is the median level of a
// breadth-first search, with no refinement; on low-diameter graphs it is
// large, and AMD's fill was smaller on Netlib and far smaller on fast0507,
// so the barrier's Auto ordering takes AMD (#632).

namespace mipx::detail {

namespace {

constexpr std::size_t kLeafNodes = 64;

// A subgraph in compressed columns, both triangles, in local node numbers.
struct LocalGraph {
    Index n = 0;
    std::vector<Index> starts;  // amdOrder() takes Index offsets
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

// Bisects a connected subgraph at the median level of a breadth-first search
// from a pseudo-peripheral node; the separator is that level.
Bisection bisect(const LocalGraph& g, std::span<const Index> nodes) {
    std::vector<Index> dist;
    std::vector<Index> queue;
    queue.reserve(nodes.size());
    const auto search = [&](Index start) {
        dist.assign(nodes.size(), -1);
        queue.clear();
        breadthFirst(g, start, dist, queue);
        return queue.back();  // a farthest node
    };
    search(search(search(0)));
    assert(queue.size() == nodes.size());

    Bisection split;
    const Index median = dist[queue.back()] / 2;
    for (Index u = 0; u < g.n; ++u) {
        auto& side = dist[u] < median    ? split.part0
                     : dist[u] == median ? split.separator
                                         : split.part1;
        side.push_back(nodes[u]);
    }

    // With a part empty (two levels at most), fall back to a simple split.
    if (split.part0.empty() || split.part1.empty()) {
        const auto half = nodes.begin() + static_cast<std::ptrdiff_t>(nodes.size() / 2);
        split.part0.assign(nodes.begin(), half);
        split.part1.assign(half, nodes.end());
        split.separator.clear();
    }
    return split;
}

class Dissection {
public:
    Dissection(std::vector<std::vector<Index>> adj, const Deadline& deadline)
        : adj_(std::move(adj)),
          deadline_(deadline),
          max_depth_(ndMaxDepth(static_cast<Index>(adj_.size()))),
          local_(adj_.size(), -1) {
        perm_.reserve(adj_.size());
    }

    // Orders the whole graph; false when the deadline passed.
    bool run() {
        // Each component's nodes in breadth-first order.
        std::vector<bool> visited(adj_.size(), false);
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
        return true;
    }

    [[nodiscard]] std::vector<Index>& perm() { return perm_; }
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
            return orderByAmd(nodes, localGraph(nodes));
        }
        // The subgraph and `nodes` are released before recursing, so the
        // frames do not hold one copy of the graph per level.
        Bisection split;
        std::vector<std::vector<Index>> comps;
        {
            const LocalGraph g = localGraph(nodes);
            comps = components(g, nodes);
            if (comps.size() == 1) {
                comps.clear();
                if (depth >= max_depth_) {
                    ++info_.depth_limited;
                    return orderByAmd(nodes, g);
                }
                split = bisect(g, nodes);
            }
        }
        std::vector<Index>().swap(nodes);
        if (!comps.empty()) {
            for (auto& comp : comps) {
                if (!orderSubgraph(std::move(comp), depth)) {
                    return false;
                }
            }
            return true;
        }
        if (!orderSubgraph(std::move(split.part0), depth + 1) ||
            !orderSubgraph(std::move(split.part1), depth + 1)) {
            return false;
        }
        // Separator is numbered last.
        perm_.insert(perm_.end(), split.separator.begin(), split.separator.end());
        return true;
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

    bool orderByAmd(std::span<const Index> nodes, const LocalGraph& g) {
        std::vector<Index> order;
        std::vector<Index> inverse;
        if (!amdOrder(g.n, g.starts, g.neighbours, order, inverse, {}, nullptr, deadline_)) {
            return false;
        }
        for (const Index u : order) {
            perm_.push_back(nodes[u]);
        }
        return true;
    }

    std::vector<std::vector<Index>> adj_;
    Deadline deadline_;
    Index max_depth_;
    std::vector<Index> local_;  // a node's number in localGraph(), else -1
    std::vector<Index> perm_;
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

    Dissection dissection(std::move(adj), deadline);
    const bool done = dissection.run();
    if (info != nullptr) {
        *info = dissection.info();
    }
    perm = std::move(dissection.perm());
    iperm.assign(static_cast<std::size_t>(n), 0);
    if (!done) {
        return false;
    }
    for (Index k = 0; k < n; ++k) {
        iperm[perm[k]] = k;
    }
    return true;
}

}  // namespace mipx::detail
