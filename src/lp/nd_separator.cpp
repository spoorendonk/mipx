#include "nd_separator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <utility>

// Multilevel vertex separators (#633). The pieces follow METIS 5's node
// bisection: heavy-edge matching with a two-hop pass for what it leaves
// unmatched, a coarsest-level separator taken from grown bisections, and the
// two-sided vertex FM refinement at every level on the way back. Node weights
// count the fine nodes a coarse node stands for, so the balance and the
// separator's size are measured in fine nodes at every level.

namespace mipx::detail {

namespace {

constexpr Index kCoarsestNodes = 100;      // coarsen until at most this many nodes,
constexpr double kCoarsenFraction = 0.85;  // or until a level keeps more than this share
constexpr double kMaxPartFraction = 0.6;   // METIS's node-bisection balance for ND
constexpr int kInitialTrials = 7;          // grown bisections at the coarsest level
constexpr int kRefinePasses = 10;          // FM passes per level, while they gain
constexpr Index kMovesPastBest = 100;      // FM moves without a better state before a pass ends

constexpr std::size_t side(NdSide s) {
    return static_cast<std::size_t>(s);
}

// splitmix64: the same sequence on every platform, unlike std::
// distributions.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }

    // Uniform enough in [0, n) for n far below 2^64.
    Index below(Index n) { return static_cast<Index>(next() % static_cast<std::uint64_t>(n)); }

private:
    std::uint64_t state_;
};

std::vector<Index> randomOrder(Index n, Rng& rng) {
    std::vector<Index> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), Index{0});
    for (Index i = n - 1; i > 0; --i) {
        std::swap(order[i], order[rng.below(i + 1)]);
    }
    return order;
}

struct WeightedGraph {
    Index n = 0;
    std::vector<Index> starts;
    std::vector<Index> adj;
    std::vector<Index> edge_weight;  // parallel to adj
    std::vector<Index> node_weight;  // fine nodes merged into the node
    Index total_weight = 0;
};

// Pairs each node with the unmatched neighbour joined by the heaviest edge
// (heavy-edge matching), visiting nodes in random order, while the pair
// weighs at most max_weight. When over a tenth of the nodes are left
// unmatched, as around a hub whose leaves all reach for it, unmatched nodes
// sharing a neighbour are paired as well (METIS's two-hop matching). match[u]
// is u's partner, u itself if it has none.
std::vector<Index> matchNodes(const WeightedGraph& g, Index max_weight, Rng& rng) {
    std::vector<Index> match(static_cast<std::size_t>(g.n), -1);
    const auto order = randomOrder(g.n, rng);
    for (const Index u : order) {
        if (match[u] >= 0) {
            continue;
        }
        Index best = -1;
        Index best_edge = -1;
        for (Index p = g.starts[u]; p < g.starts[u + 1]; ++p) {
            const Index v = g.adj[p];
            if (match[v] >= 0 || g.node_weight[u] + g.node_weight[v] > max_weight) {
                continue;
            }
            if (g.edge_weight[p] > best_edge ||
                (g.edge_weight[p] == best_edge && g.node_weight[v] < g.node_weight[best])) {
                best = v;
                best_edge = g.edge_weight[p];
            }
        }
        if (best >= 0) {
            match[u] = best;
            match[best] = u;
        }
    }
    const auto unmatched = std::count(match.begin(), match.end(), Index{-1});
    if (unmatched > g.n / 10) {
        for (const Index hub : order) {
            Index pending = -1;
            for (Index p = g.starts[hub]; p < g.starts[hub + 1]; ++p) {
                const Index v = g.adj[p];
                if (match[v] >= 0) {
                    continue;
                }
                if (pending >= 0 && g.node_weight[pending] + g.node_weight[v] <= max_weight) {
                    match[pending] = v;
                    match[v] = pending;
                    pending = -1;
                } else if (pending < 0 || g.node_weight[v] < g.node_weight[pending]) {
                    pending = v;
                }
            }
        }
    }
    for (Index u = 0; u < g.n; ++u) {
        if (match[u] < 0) {
            match[u] = u;
        }
    }
    return match;
}

// The graph with each matched pair merged into one node, its weight and its
// edges' weights the sums of the pair's; cmap[u] is u's node in it.
WeightedGraph contract(const WeightedGraph& g, std::span<const Index> match,
                       std::vector<Index>& cmap) {
    cmap.assign(static_cast<std::size_t>(g.n), -1);
    std::vector<Index> first;  // the pair's lower-numbered node, per coarse node
    for (Index u = 0; u < g.n; ++u) {
        if (cmap[u] < 0) {
            cmap[u] = static_cast<Index>(first.size());
            cmap[match[u]] = cmap[u];
            first.push_back(u);
        }
    }
    WeightedGraph c;
    c.n = static_cast<Index>(first.size());
    c.total_weight = g.total_weight;
    c.node_weight.resize(first.size());
    c.starts.reserve(first.size() + 1);
    c.starts.push_back(0);
    c.adj.reserve(g.adj.size());
    c.edge_weight.reserve(g.adj.size());
    std::vector<Index> slot(first.size(), -1);  // a neighbour's entry in the row being built
    for (Index k = 0; k < c.n; ++k) {
        const Index row = static_cast<Index>(c.adj.size());
        const Index u = first[k];
        const Index v = match[u];
        c.node_weight[k] = g.node_weight[u] + (v != u ? g.node_weight[v] : 0);
        for (const Index x : {u, v}) {
            for (Index p = g.starts[x]; p < g.starts[x + 1]; ++p) {
                const Index ck = cmap[g.adj[p]];
                if (ck == k) {
                    continue;
                }
                if (slot[ck] < 0) {
                    slot[ck] = static_cast<Index>(c.adj.size());
                    c.adj.push_back(ck);
                    c.edge_weight.push_back(g.edge_weight[p]);
                } else {
                    c.edge_weight[slot[ck]] += g.edge_weight[p];
                }
            }
            if (v == u) {
                break;
            }
        }
        for (auto q = static_cast<std::size_t>(row); q < c.adj.size(); ++q) {
            slot[c.adj[q]] = -1;
        }
        c.starts.push_back(static_cast<Index>(c.adj.size()));
    }
    return c;
}

// A max-heap of nodes keyed by an outside gain array, with each node's place
// kept so a changed gain is restored in O(log n). Equal gains go to the
// lower node, so the order does not depend on the heap's history.
class GainHeap {
public:
    explicit GainHeap(const std::vector<Index>& gain) : gain_(gain) {}

    void reset(Index n) {
        heap_.clear();
        pos_.assign(static_cast<std::size_t>(n), -1);
    }
    [[nodiscard]] bool empty() const { return heap_.empty(); }
    [[nodiscard]] Index top() const { return heap_.front(); }
    [[nodiscard]] bool contains(Index v) const { return pos_[v] >= 0; }

    void insert(Index v) {
        pos_[v] = static_cast<Index>(heap_.size());
        heap_.push_back(v);
        up(pos_[v]);
    }

    void remove(Index v) {
        const Index i = pos_[v];
        const Index last = heap_.back();
        heap_.pop_back();
        pos_[v] = -1;
        if (last != v) {
            heap_[i] = last;
            pos_[last] = i;
            up(i);
            down(pos_[last]);
        }
    }

    void update(Index v) {
        up(pos_[v]);
        down(pos_[v]);
    }

private:
    [[nodiscard]] bool before(Index a, Index b) const {
        return gain_[a] > gain_[b] || (gain_[a] == gain_[b] && a < b);
    }
    void place(Index i, Index v) {
        heap_[i] = v;
        pos_[v] = i;
    }
    void up(Index i) {
        const Index v = heap_[i];
        while (i > 0) {
            const Index parent = (i - 1) / 2;
            if (!before(v, heap_[parent])) {
                break;
            }
            place(i, heap_[parent]);
            i = parent;
        }
        place(i, v);
    }
    void down(Index i) {
        const Index v = heap_[i];
        const auto size = static_cast<Index>(heap_.size());
        while (true) {
            Index child = 2 * i + 1;
            if (child >= size) {
                break;
            }
            if (child + 1 < size && before(heap_[child + 1], heap_[child])) {
                ++child;
            }
            if (!before(heap_[child], v)) {
                break;
            }
            place(i, heap_[child]);
            i = child;
        }
        place(i, v);
    }

    const std::vector<Index>& gain_;
    std::vector<Index> heap_;
    std::vector<Index> pos_;  // a node's index in heap_, -1 when absent
};

// How good a labelling is: balanced beats unbalanced, then a lighter
// separator, then parts closer in weight; an unbalanced one is ranked by how
// far its heavier part is over the bound first.
struct Score {
    bool balanced = false;
    Index excess = 0;  // heavier part's weight over the bound, if unbalanced
    Index separator = 0;
    Index difference = 0;  // |part 0 - part 1|

    [[nodiscard]] bool betterThan(const Score& o) const {
        if (balanced != o.balanced) {
            return balanced;
        }
        if (!balanced && excess != o.excess) {
            return excess < o.excess;
        }
        if (separator != o.separator) {
            return separator < o.separator;
        }
        return difference < o.difference;
    }
};

// Two-sided vertex-separator Fiduccia-Mattheyses refinement (METIS's
// FM_2WayNodeRefine2Sided). Moving a separator node to one side pulls its
// neighbours on the other side into the separator, so its gain there is its
// weight less theirs. Each pass moves nodes, best gain first, on past its
// best state (to climb out of local minima), then undoes the moves made
// after it; a node moves once per pass.
class SeparatorRefiner {
public:
    SeparatorRefiner(const WeightedGraph& g, std::vector<NdSide>& where)
        : g_(g),
          where_(where),
          max_part_(static_cast<Index>(kMaxPartFraction * static_cast<double>(g.total_weight))),
          gain_{std::vector<Index>(static_cast<std::size_t>(g.n)),
                std::vector<Index>(static_cast<std::size_t>(g.n))},
          heap_{GainHeap(gain_[0]), GainHeap(gain_[1])} {
        countWeights();
    }

    void refine(int passes) {
        for (int pass = 0; pass < passes && runPass(); ++pass) {
        }
    }

    [[nodiscard]] Score score() const {
        const Index heavier = std::max(weight_[0], weight_[1]);
        return {heavier <= max_part_, std::max<Index>(heavier - max_part_, 0), weight_[2],
                std::abs(weight_[0] - weight_[1])};
    }

private:
    void countWeights() {
        weight_ = {0, 0, 0};
        for (Index u = 0; u < g_.n; ++u) {
            weight_[side(where_[u])] += g_.node_weight[u];
        }
    }

    // The gain of moving separator node u to `to`: its weight less that of
    // its neighbours on the other side.
    [[nodiscard]] Index gainOf(Index u, std::size_t to) const {
        const auto other = static_cast<NdSide>(1 - to);
        Index gain = g_.node_weight[u];
        for (Index p = g_.starts[u]; p < g_.starts[u + 1]; ++p) {
            if (where_[g_.adj[p]] == other) {
                gain -= g_.node_weight[g_.adj[p]];
            }
        }
        return gain;
    }

    void enqueue(Index u) {
        for (std::size_t k = 0; k < 2; ++k) {
            gain_[k][u] = gainOf(u, k);
            heap_[k].insert(u);
        }
    }

    // The separator node to move next and its side, or -1: the better gain
    // of the two heaps' tops, among moves that leave the side within the
    // bound or no heavier than the other; ties go to the lighter side.
    std::pair<Index, std::size_t> pick() const {
        Index best = -1;
        std::size_t best_side = 0;
        for (std::size_t k = 0; k < 2; ++k) {
            if (heap_[k].empty()) {
                continue;
            }
            const Index v = heap_[k].top();
            const Index after = weight_[k] + g_.node_weight[v];
            if (after > max_part_ && after > weight_[1 - k]) {
                continue;
            }
            if (best < 0 || gain_[k][v] > gain_[best_side][best] ||
                (gain_[k][v] == gain_[best_side][best] && weight_[k] < weight_[best_side])) {
                best = v;
                best_side = k;
            }
        }
        return {best, best_side};
    }

    void move(Index v, std::size_t to) {
        const std::size_t other = 1 - to;
        const auto other_side = static_cast<NdSide>(other);
        for (auto& heap : heap_) {
            if (heap.contains(v)) {
                heap.remove(v);
            }
        }
        moved_[v] = 1;
        where_[v] = static_cast<NdSide>(to);
        weight_[2] -= g_.node_weight[v];
        weight_[to] += g_.node_weight[v];
        moves_.emplace_back(v, to);
        // v now counts against moving its separator neighbours to `other`.
        for (Index p = g_.starts[v]; p < g_.starts[v + 1]; ++p) {
            const Index s = g_.adj[p];
            if (where_[s] == NdSide::Separator) {
                gain_[other][s] -= g_.node_weight[v];
                if (heap_[other].contains(s)) {
                    heap_[other].update(s);
                }
            }
        }
        // Its neighbours on the other side join the separator.
        for (Index p = g_.starts[v]; p < g_.starts[v + 1]; ++p) {
            const Index u = g_.adj[p];
            if (where_[u] != other_side) {
                continue;
            }
            where_[u] = NdSide::Separator;
            weight_[other] -= g_.node_weight[u];
            weight_[2] += g_.node_weight[u];
            pulled_.push_back(u);
            for (Index q = g_.starts[u]; q < g_.starts[u + 1]; ++q) {
                const Index s = g_.adj[q];
                if (where_[s] == NdSide::Separator) {
                    gain_[to][s] += g_.node_weight[u];
                    if (heap_[to].contains(s)) {
                        heap_[to].update(s);
                    }
                }
            }
            if (moved_[u] == 0) {
                enqueue(u);
            }
        }
        pulled_starts_.push_back(pulled_.size());
    }

    // One pass; true when it ended in a better state than it began.
    bool runPass() {
        moved_.assign(static_cast<std::size_t>(g_.n), 0);
        moves_.clear();
        pulled_.clear();
        pulled_starts_.assign(1, 0);
        for (auto& heap : heap_) {
            heap.reset(g_.n);
        }
        for (Index u = 0; u < g_.n; ++u) {
            if (where_[u] == NdSide::Separator) {
                enqueue(u);
            }
        }
        Score best = score();
        std::size_t best_moves = 0;
        Index since_best = 0;
        while (true) {
            const auto [v, to] = pick();
            if (v < 0) {
                break;
            }
            move(v, to);
            const Score now = score();
            if (now.betterThan(best)) {
                best = now;
                best_moves = moves_.size();
                since_best = 0;
            } else if (++since_best > kMovesPastBest) {
                break;
            }
        }
        // Undo the moves after the best state, last first.
        for (std::size_t i = moves_.size(); i > best_moves; --i) {
            const auto [v, to] = moves_[i - 1];
            const auto other_side = static_cast<NdSide>(1 - to);
            for (std::size_t q = pulled_starts_[i - 1]; q < pulled_starts_[i]; ++q) {
                where_[pulled_[q]] = other_side;
            }
            where_[v] = NdSide::Separator;
        }
        countWeights();
        return best_moves > 0;
    }

    const WeightedGraph& g_;
    std::vector<NdSide>& where_;
    Index max_part_;
    std::array<Index, 3> weight_{};
    std::array<std::vector<Index>, 2> gain_;  // gain_[k][u]: of moving u to side k
    std::array<GainHeap, 2> heap_;
    std::vector<char> moved_;
    std::vector<std::pair<Index, std::size_t>> moves_;  // (node, side), in order
    std::vector<Index> pulled_;                         // nodes each move pulled in
    std::vector<std::size_t> pulled_starts_;            // move i's in [i], [i + 1])
};

// Part 0 grown breadth-first from `seed` to half the weight, then the lighter
// of the two boundaries made the separator.
std::vector<NdSide> grownSeparator(const WeightedGraph& g, Index seed) {
    std::vector<NdSide> where(static_cast<std::size_t>(g.n), NdSide::Part1);
    std::vector<char> queued(static_cast<std::size_t>(g.n), 0);
    std::vector<Index> queue{seed};
    queued[seed] = 1;
    Index grown = 0;
    for (std::size_t head = 0; head < queue.size() && 2 * grown < g.total_weight; ++head) {
        const Index u = queue[head];
        where[u] = NdSide::Part0;
        grown += g.node_weight[u];
        for (Index p = g.starts[u]; p < g.starts[u + 1]; ++p) {
            if (queued[g.adj[p]] == 0) {
                queued[g.adj[p]] = 1;
                queue.push_back(g.adj[p]);
            }
        }
    }
    std::array<Index, 2> boundary{0, 0};
    const auto onBoundary = [&](Index u) {
        for (Index p = g.starts[u]; p < g.starts[u + 1]; ++p) {
            if (where[g.adj[p]] != where[u]) {
                return true;
            }
        }
        return false;
    };
    for (Index u = 0; u < g.n; ++u) {
        if (onBoundary(u)) {
            boundary[side(where[u])] += g.node_weight[u];
        }
    }
    const NdSide cut = boundary[0] <= boundary[1] ? NdSide::Part0 : NdSide::Part1;
    std::vector<Index> separator;
    for (Index u = 0; u < g.n; ++u) {
        if (where[u] == cut && onBoundary(u)) {
            separator.push_back(u);
        }
    }
    for (const Index u : separator) {
        where[u] = NdSide::Separator;
    }
    return where;
}

std::vector<NdSide> coarsestSeparator(const WeightedGraph& g, Rng& rng) {
    std::vector<NdSide> best;
    Score best_score;
    for (int trial = 0; trial < kInitialTrials; ++trial) {
        auto where = grownSeparator(g, rng.below(g.n));
        SeparatorRefiner refiner(g, where);
        refiner.refine(kRefinePasses);
        const Score s = refiner.score();
        if (best.empty() || s.betterThan(best_score)) {
            best = std::move(where);
            best_score = s;
        }
    }
    return best;
}

}  // namespace

std::vector<NdSide> ndSeparator(Index n, std::span<const Index> starts,
                                std::span<const Index> neighbours, std::uint64_t seed) {
    if (n == 0) {
        return {};
    }
    Rng rng(seed);
    std::vector<WeightedGraph> levels(1);
    {
        WeightedGraph& g = levels.front();
        g.n = n;
        g.starts.assign(starts.begin(), starts.begin() + n + 1);
        g.adj.assign(neighbours.begin(), neighbours.begin() + starts[n]);
        g.edge_weight.assign(g.adj.size(), 1);
        g.node_weight.assign(static_cast<std::size_t>(n), 1);
        g.total_weight = n;
    }
    std::vector<std::vector<Index>> cmaps;
    while (levels.back().n > kCoarsestNodes) {
        const WeightedGraph& g = levels.back();
        const auto max_weight = std::max<Index>(
            1, static_cast<Index>(1.5 * static_cast<double>(g.total_weight) / kCoarsestNodes));
        const auto match = matchNodes(g, max_weight, rng);
        std::vector<Index> cmap;
        WeightedGraph coarse = contract(g, match, cmap);
        if (static_cast<double>(coarse.n) > kCoarsenFraction * static_cast<double>(g.n)) {
            break;
        }
        cmaps.push_back(std::move(cmap));
        levels.push_back(std::move(coarse));
    }

    std::vector<NdSide> where = coarsestSeparator(levels.back(), rng);
    while (levels.size() > 1) {
        levels.pop_back();
        const auto& cmap = cmaps.back();
        std::vector<NdSide> finer(cmap.size());
        for (std::size_t u = 0; u < cmap.size(); ++u) {
            finer[u] = where[cmap[u]];
        }
        where = std::move(finer);
        cmaps.pop_back();
        SeparatorRefiner(levels.back(), where).refine(kRefinePasses);
    }
    return where;
}

}  // namespace mipx::detail
