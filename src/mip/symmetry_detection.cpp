#include "mipx/symmetry_detection.h"

#include "mipx/lp_problem.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace mipx {

namespace {

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/// The bits of a value, with -0 as 0, so that equal values compare equal.
std::uint64_t realBits(Real v) {
    if (v == 0.0) {
        v = 0.0;
    }
    return std::bit_cast<std::uint64_t>(v);
}

/// Columns are vertices 0..num_cols-1, rows num_cols..num_cols+num_rows-1.
/// Every edge joins a column and a row, so no cell holds both.
struct Graph {
    Index n = 0;
    Index num_cols = 0;
    std::vector<Index> start;
    std::vector<Index> nbr;
    std::vector<Index> edge_colour;
    std::vector<Index> colour;
    Index num_edge_colours = 0;
};

Graph buildGraph(const LpProblem& problem) {
    Graph g;
    const Index nc = problem.num_cols;
    const Index nr = problem.num_rows;
    g.n = nc + nr;
    g.num_cols = nc;

    // Vertex colours: the order of the keys, which compare exactly.
    using Key = std::array<std::uint64_t, 6>;
    std::vector<Key> keys(static_cast<std::size_t>(g.n));
    for (Index j = 0; j < nc; ++j) {
        const VarType type = problem.col_type[j];
        const bool semi = type == VarType::SemiContinuous || type == VarType::SemiInteger;
        const Real semi_lower = semi && j < static_cast<Index>(problem.col_semi_lower.size())
                                    ? problem.col_semi_lower[j]
                                    : 0.0;
        keys[j] = {0,
                   static_cast<std::uint64_t>(type),
                   realBits(problem.col_lower[j]),
                   realBits(problem.col_upper[j]),
                   realBits(problem.obj[j]),
                   realBits(semi_lower)};
    }
    for (Index i = 0; i < nr; ++i) {
        keys[nc + i] = {1, 0, realBits(problem.row_lower[i]), realBits(problem.row_upper[i]), 0, 0};
    }
    std::vector<Index> order(static_cast<std::size_t>(g.n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](Index a, Index b) { return keys[a] != keys[b] ? keys[a] < keys[b] : a < b; });
    g.colour.assign(static_cast<std::size_t>(g.n), 0);
    Index next = -1;
    for (std::size_t k = 0; k < order.size(); ++k) {
        if (k == 0 || keys[order[k]] != keys[order[k - 1]]) {
            ++next;
        }
        g.colour[order[k]] = next;
    }

    // Edge colours: the order of the coefficients.
    const auto values = problem.matrix.csr_values();
    const auto cols = problem.matrix.csr_col_indices();
    const auto starts = problem.matrix.csr_row_starts();
    std::vector<std::uint64_t> coefs;
    coefs.reserve(values.size());
    for (const Real v : values) {
        if (v != 0.0) {
            coefs.push_back(realBits(v));
        }
    }
    std::sort(coefs.begin(), coefs.end());
    coefs.erase(std::unique(coefs.begin(), coefs.end()), coefs.end());
    g.num_edge_colours = static_cast<Index>(coefs.size());
    auto colourOf = [&](Real v) {
        return static_cast<Index>(std::lower_bound(coefs.begin(), coefs.end(), realBits(v)) -
                                  coefs.begin());
    };

    std::vector<Index> degree(static_cast<std::size_t>(g.n), 0);
    for (Index i = 0; i < nr; ++i) {
        for (Index k = starts[i]; k < starts[i + 1]; ++k) {
            if (values[k] != 0.0) {
                ++degree[cols[k]];
                ++degree[nc + i];
            }
        }
    }
    g.start.assign(static_cast<std::size_t>(g.n) + 1, 0);
    for (Index v = 0; v < g.n; ++v) {
        g.start[v + 1] = g.start[v] + degree[v];
    }
    g.nbr.resize(static_cast<std::size_t>(g.start[g.n]));
    g.edge_colour.resize(g.nbr.size());
    std::vector<Index> fill(g.start.begin(), g.start.end() - 1);
    for (Index i = 0; i < nr; ++i) {
        for (Index k = starts[i]; k < starts[i + 1]; ++k) {
            if (values[k] == 0.0) {
                continue;
            }
            const Index j = cols[k];
            const Index c = colourOf(values[k]);
            g.nbr[fill[j]] = nc + i;
            g.edge_colour[fill[j]++] = c;
            g.nbr[fill[nc + i]] = j;
            g.edge_colour[fill[nc + i]++] = c;
        }
    }
    return g;
}

class UnionFind {
public:
    explicit UnionFind(Index n) : parent_(static_cast<std::size_t>(n)) {
        std::iota(parent_.begin(), parent_.end(), 0);
    }
    Index find(Index v) {
        Index root = v;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[v] != root) {
            const Index up = parent_[v];
            parent_[v] = root;
            v = up;
        }
        return root;
    }
    /// The new root: the smaller of the two, so that the result does not
    /// depend on the order of the unions.
    Index unite(Index a, Index b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return a;
        }
        if (b < a) {
            std::swap(a, b);
        }
        parent_[b] = a;
        return a;
    }

private:
    std::vector<Index> parent_;
};

/// One generator on all vertices: support[k] goes to image[k].
struct SparsePermutation {
    std::vector<Index> support;
    std::vector<Index> image;
};

/// The search. The partition is an ordered list of cells, each a range of
/// elem_; a cell is named by its first position. Splits only append cells,
/// so undoing them in reverse order, merging each into the cell before it,
/// restores every earlier partition (as sets, not as element order).
class Detector {
public:
    Detector(const Graph& g, const SymmetryDetectionOptions& options)
        : g_(g),
          n_(g.n),
          limit_(options.work_limit),
          dead_end_limit_(std::max<Int>(1, options.candidate_dead_ends)),
          elem_(static_cast<std::size_t>(n_)),
          pos_(static_cast<std::size_t>(n_)),
          cell_(static_cast<std::size_t>(n_)),
          cell_end_(static_cast<std::size_t>(n_)),
          cell_hash_(static_cast<std::size_t>(n_)),
          in_queue_(static_cast<std::size_t>(n_), 0),
          key_(static_cast<std::size_t>(n_), 0),
          is_touched_(static_cast<std::size_t>(n_), 0),
          vertex_hash_(static_cast<std::size_t>(n_)),
          diff_index_(static_cast<std::size_t>(n_), -1),
          image_(static_cast<std::size_t>(n_)),
          mark_(static_cast<std::size_t>(n_), 0),
          mark_colour_(static_cast<std::size_t>(n_), 0),
          failed_(static_cast<std::size_t>(n_), 0),
          orbits_(n_) {
        edge_weight_.resize(static_cast<std::size_t>(g.num_edge_colours));
        for (Index c = 0; c < g.num_edge_colours; ++c) {
            edge_weight_[c] = mix64(static_cast<std::uint64_t>(c) + 0x51ed27ULL);
        }
        for (Index v = 0; v < n_; ++v) {
            vertex_hash_[v] = mix64(static_cast<std::uint64_t>(v) ^ 0x2545f4914f6cdd1dULL);
        }
        std::iota(image_.begin(), image_.end(), 0);
    }

    void run() {
        if (n_ == 0) {
            return;
        }
        initialPartition();
        if (!refine()) {
            return;
        }
        if (!firstPath()) {
            return;
        }
        searchGenerators();
    }

    [[nodiscard]] bool outOfWork() const { return out_of_work_; }
    [[nodiscard]] std::uint64_t work() const { return work_; }
    [[nodiscard]] Index givenUp() const { return given_up_; }
    [[nodiscard]] const std::vector<SparsePermutation>& generators() const { return generators_; }
    UnionFind& orbits() { return orbits_; }

private:
    struct Level {
        Index cell = 0;
        Index vertex = 0;
        std::size_t mark = 0;
        std::size_t trace_begin = 0;
        std::size_t trace_end = 0;
    };

    /// One level of the search below a candidate image. Its cell is listed
    /// only once its first vertex fails, as most descents end on the first.
    struct Frame {
        Index level = 0;
        std::size_t mark = 0;
        Index first = -1;
        bool first_tried = false;
        bool listed = false;
        std::vector<Index> candidates;
        std::size_t next = 0;
    };

    void charge(std::uint64_t steps) {
        work_ += steps;
        if (work_ > limit_) {
            out_of_work_ = true;
        }
    }

    [[nodiscard]] Index cellSize(Index s) const { return cell_end_[s] - s; }

    // ---- Tracking the right path against the first path's leaf ----------

    void addDiff(Index p) {
        diff_index_[p] = static_cast<Index>(diffs_.size());
        diffs_.push_back(p);
    }

    void removeDiff(Index p) {
        const Index k = diff_index_[p];
        const Index last = diffs_.back();
        diffs_[k] = last;
        diff_index_[last] = k;
        diffs_.pop_back();
        diff_index_[p] = -1;
    }

    [[nodiscard]] bool cellMatchesLeaf(Index s) const {
        const Index e = cell_end_[s];
        return cell_hash_[s] == leaf_prefix_[e] - leaf_prefix_[s];
    }

    void addContribution(Index s) {
        if (!tracking_) {
            return;
        }
        if (cellSize(s) == 1) {
            if (elem_[s] != leaf_[s]) {
                addDiff(s);
            }
        } else if (!cellMatchesLeaf(s)) {
            ++bad_cells_;
        }
    }

    void removeContribution(Index s) {
        if (!tracking_) {
            return;
        }
        if (cellSize(s) == 1) {
            if (diff_index_[s] >= 0) {
                removeDiff(s);
            }
        } else if (!cellMatchesLeaf(s)) {
            --bad_cells_;
        }
    }

    // ---- The partition ---------------------------------------------------

    void initialPartition() {
        std::iota(elem_.begin(), elem_.end(), 0);
        std::sort(elem_.begin(), elem_.end(), [&](Index a, Index b) {
            return g_.colour[a] != g_.colour[b] ? g_.colour[a] < g_.colour[b] : a < b;
        });
        Index s = 0;
        for (Index p = 0; p < n_; ++p) {
            pos_[elem_[p]] = p;
            if (p > 0 && g_.colour[elem_[p]] != g_.colour[elem_[p - 1]]) {
                cell_end_[s] = p;
                enqueue(s);
                ++num_cells_;
                s = p;
            }
            cell_[elem_[p]] = s;
            cell_hash_[s] += vertex_hash_[elem_[p]];
        }
        cell_end_[s] = n_;
        enqueue(s);
        ++num_cells_;
        charge(static_cast<std::uint64_t>(n_));
    }

    void enqueue(Index s) {
        if (in_queue_[s] == 0) {
            in_queue_[s] = 1;
            queue_.push_back(s);
        }
    }

    void clearQueue() {
        for (std::size_t k = queue_head_; k < queue_.size(); ++k) {
            in_queue_[queue_[k]] = 0;
        }
        queue_.clear();
        queue_head_ = 0;
    }

    void swapPositions(Index p, Index q) {
        const Index a = elem_[p];
        const Index b = elem_[q];
        elem_[p] = b;
        elem_[q] = a;
        pos_[b] = p;
        pos_[a] = q;
    }

    /// Record or compare one event of the refinement's trace.
    bool traceEvent(std::uint64_t h) {
        if (recording_) {
            trace_.push_back(h);
            return true;
        }
        if (trace_cursor_ >= trace_end_ || trace_[trace_cursor_] != h) {
            return false;
        }
        ++trace_cursor_;
        return true;
    }

    /// Split cell s into its untouched vertices, then the touched ones in the
    /// order of their keys, one cell per key. touched_[lo, hi) are the touched
    /// vertices of the cell, sorted by key. False on a trace mismatch.
    bool splitCell(Index s, std::size_t lo, std::size_t hi) {
        const Index e = cell_end_[s];
        const Index size = e - s;
        const auto t = static_cast<Index>(hi - lo);
        if (t == size && key_[touched_[lo]] == key_[touched_[hi - 1]]) {
            return true;
        }
        charge(static_cast<std::uint64_t>(t));
        // Move the touched vertices to the end of the cell, in key order.
        for (Index k = 0; k < t; ++k) {
            const Index v = touched_[lo + static_cast<std::size_t>(k)];
            swapPositions(pos_[v], e - t + k);
        }
        removeContribution(s);
        const bool was_queued = in_queue_[s] != 0;
        piece_starts_.clear();
        if (t < size) {
            piece_starts_.push_back(s);
        }
        for (Index k = 0; k < t; ++k) {
            const Index p = e - t + k;
            if (k == 0 || key_[elem_[p]] != key_[elem_[p - 1]]) {
                piece_starts_.push_back(p);
            }
        }
        // The event: the cell, then each piece's size and key.
        std::uint64_t event = mix64(static_cast<std::uint64_t>(s) * 0x100000001b3ULL +
                                    static_cast<std::uint64_t>(piece_starts_.size()));
        std::uint64_t moved_hash = 0;
        for (std::size_t k = 0; k < piece_starts_.size(); ++k) {
            const Index ps = piece_starts_[k];
            const Index pe = k + 1 < piece_starts_.size() ? piece_starts_[k + 1] : e;
            const bool touched = ps >= e - t;
            const std::uint64_t key = touched ? key_[elem_[ps]] : 0;
            event = mix64(event ^ static_cast<std::uint64_t>(pe - ps));
            event = mix64(event ^ key ^ (touched ? 0x8000000000000000ULL : 0));
            if (k > 0) {
                std::uint64_t h = 0;
                for (Index p = ps; p < pe; ++p) {
                    cell_[elem_[p]] = ps;
                    h += vertex_hash_[elem_[p]];
                }
                cell_end_[ps] = pe;
                cell_hash_[ps] = h;
                moved_hash += h;
                split_log_.push_back(ps);
                ++num_cells_;
            }
        }
        cell_end_[s] = piece_starts_.size() > 1 ? piece_starts_[1] : e;
        cell_hash_[s] -= moved_hash;
        for (const Index ps : piece_starts_) {
            addContribution(ps);
        }
        // Queue every piece, or all but the first largest if s was not queued.
        if (was_queued) {
            for (std::size_t k = 1; k < piece_starts_.size(); ++k) {
                enqueue(piece_starts_[k]);
            }
        } else {
            std::size_t largest = 0;
            Index largest_size = -1;
            for (std::size_t k = 0; k < piece_starts_.size(); ++k) {
                const Index ps = piece_starts_[k];
                if (cellSize(ps) > largest_size) {
                    largest_size = cellSize(ps);
                    largest = k;
                }
            }
            for (std::size_t k = 0; k < piece_starts_.size(); ++k) {
                if (k != largest) {
                    enqueue(piece_starts_[k]);
                }
            }
        }
        return traceEvent(event);
    }

    /// Refine to an equitable partition. False on a trace mismatch on the
    /// right path, or when the work runs out.
    bool refine() {
        bool ok = true;
        while (ok && queue_head_ < queue_.size()) {
            const Index w = queue_[queue_head_++];
            in_queue_[w] = 0;
            const Index we = cell_end_[w];
            std::uint64_t scanned = 0;
            for (Index p = w; p < we; ++p) {
                const Index v = elem_[p];
                for (Index k = g_.start[v]; k < g_.start[v + 1]; ++k) {
                    const Index u = g_.nbr[k];
                    const Index cu = cell_[u];
                    if (cell_end_[cu] - cu == 1) {
                        continue;
                    }
                    if (is_touched_[u] == 0) {
                        is_touched_[u] = 1;
                        key_[u] = 0;
                        touched_.push_back(u);
                    }
                    key_[u] += edge_weight_[g_.edge_colour[k]];
                }
                scanned += static_cast<std::uint64_t>(g_.start[v + 1] - g_.start[v]) + 1;
            }
            charge(scanned);
            if (!touched_.empty()) {
                std::sort(touched_.begin(), touched_.end(), [&](Index a, Index b) {
                    if (cell_[a] != cell_[b]) {
                        return cell_[a] < cell_[b];
                    }
                    return key_[a] < key_[b];
                });
                charge(static_cast<std::uint64_t>(touched_.size()));
                std::size_t lo = 0;
                while (ok && lo < touched_.size()) {
                    std::size_t hi = lo + 1;
                    const Index c = cell_[touched_[lo]];
                    while (hi < touched_.size() && cell_[touched_[hi]] == c) {
                        ++hi;
                    }
                    ok = splitCell(c, lo, hi);
                    lo = hi;
                }
                for (const Index u : touched_) {
                    is_touched_[u] = 0;
                }
                touched_.clear();
            }
            if (out_of_work_) {
                ok = false;
            }
        }
        clearQueue();
        return ok;
    }

    /// Split v off cell s as a singleton at the cell's end, and queue it.
    void individualize(Index s, Index v) {
        const Index e = cell_end_[s];
        swapPositions(pos_[v], e - 1);
        removeContribution(s);
        cell_[v] = e - 1;
        cell_end_[e - 1] = e;
        cell_end_[s] = e - 1;
        cell_hash_[e - 1] = vertex_hash_[v];
        cell_hash_[s] -= vertex_hash_[v];
        split_log_.push_back(e - 1);
        ++num_cells_;
        addContribution(s);
        addContribution(e - 1);
        enqueue(e - 1);
        charge(1);
    }

    void undoTo(std::size_t mark) {
        std::uint64_t moved = 0;
        while (split_log_.size() > mark) {
            const Index s = split_log_.back();
            split_log_.pop_back();
            const Index p = cell_[elem_[s - 1]];
            removeContribution(s);
            removeContribution(p);
            const Index e = cell_end_[s];
            for (Index q = s; q < e; ++q) {
                cell_[elem_[q]] = p;
            }
            moved += static_cast<std::uint64_t>(e - s);
            cell_end_[p] = e;
            cell_hash_[p] += cell_hash_[s];
            --num_cells_;
            addContribution(p);
        }
        charge(moved);
    }

    // ---- The first path ----------------------------------------------------

    bool firstPath() {
        Index p = 0;
        while (num_cells_ < n_) {
            while (cellSize(cell_[elem_[p]]) == 1) {
                ++p;
            }
            const Index s = cell_[elem_[p]];
            Level level;
            level.cell = s;
            level.vertex = elem_[s];
            level.mark = split_log_.size();
            level.trace_begin = trace_.size();
            individualize(s, level.vertex);
            if (!refine()) {
                return false;
            }
            level.trace_end = trace_.size();
            levels_.push_back(level);
        }
        leaf_ = elem_;
        leaf_prefix_.assign(static_cast<std::size_t>(n_) + 1, 0);
        for (Index q = 0; q < n_; ++q) {
            leaf_prefix_[q + 1] = leaf_prefix_[q] + vertex_hash_[leaf_[q]];
        }
        // At the leaf every cell is a singleton that matches it.
        tracking_ = true;
        recording_ = false;
        bad_cells_ = 0;
        return true;
    }

    // ---- Generators ---------------------------------------------------------

    /// Whether the singletons that differ from the leaf map the leaf onto
    /// this partition as an automorphism; if so, keep it.
    bool tryCandidate() {
        ++stamp_;
        for (const Index p : diffs_) {
            mark_[leaf_[p]] = stamp_;
        }
        for (const Index p : diffs_) {
            if (mark_[elem_[p]] != stamp_) {
                return false;
            }
        }
        for (const Index p : diffs_) {
            image_[leaf_[p]] = elem_[p];
        }
        bool ok = true;
        std::uint64_t steps = 0;
        for (std::size_t k = 0; ok && k < diffs_.size(); ++k) {
            const Index v = leaf_[diffs_[k]];
            const Index w = image_[v];
            const Index deg = g_.start[v + 1] - g_.start[v];
            if (g_.colour[v] != g_.colour[w] || deg != g_.start[w + 1] - g_.start[w]) {
                ok = false;
                break;
            }
            ++stamp_;
            for (Index e = g_.start[w]; e < g_.start[w + 1]; ++e) {
                mark_[g_.nbr[e]] = stamp_;
                mark_colour_[g_.nbr[e]] = g_.edge_colour[e];
            }
            for (Index e = g_.start[v]; e < g_.start[v + 1]; ++e) {
                const Index u = image_[g_.nbr[e]];
                if (mark_[u] != stamp_ || mark_colour_[u] != g_.edge_colour[e]) {
                    ok = false;
                    break;
                }
            }
            steps += 2 * static_cast<std::uint64_t>(deg) + 1;
        }
        charge(steps);
        if (ok) {
            SparsePermutation gen;
            gen.support.reserve(diffs_.size());
            gen.image.reserve(diffs_.size());
            for (const Index p : diffs_) {
                gen.support.push_back(leaf_[p]);
                gen.image.push_back(elem_[p]);
            }
            generators_.push_back(std::move(gen));
        }
        for (const Index p : diffs_) {
            image_[leaf_[p]] = leaf_[p];
        }
        return ok;
    }

    /// Fill a frame's candidates: the vertices of its level's cell but the
    /// one already tried.
    void listCandidates(Frame& frame) {
        const Index s = levels_[frame.level].cell;
        const Index e = cell_end_[s];
        frame.candidates.clear();
        for (Index p = s; p < e; ++p) {
            if (elem_[p] != frame.first) {
                frame.candidates.push_back(elem_[p]);
            }
        }
        frame.listed = true;
        charge(static_cast<std::uint64_t>(e - s));
    }

    /// Search for an automorphism fixing the first path's vertices above
    /// level d that maps its vertex at d to y. Leaves the partition as it
    /// found it.
    bool searchImage(Index d, Index y) {
        const std::size_t base = split_log_.size();
        const auto depth = static_cast<Index>(levels_.size());
        frames_.clear();
        Frame root;
        root.level = d;
        root.mark = base;
        root.first = y;
        frames_.push_back(std::move(root));
        Int dead_ends = 0;
        bool found = false;
        while (!frames_.empty() && !found && !out_of_work_ && dead_ends <= dead_end_limit_) {
            Frame& frame = frames_.back();
            undoTo(frame.mark);
            Index z = -1;
            if (frame.first >= 0 && !frame.first_tried) {
                z = frame.first;
                frame.first_tried = true;
            } else {
                // The root frame tries y only.
                if (frame.level != d && !frame.listed) {
                    listCandidates(frame);
                }
                if (frame.next >= frame.candidates.size()) {
                    frames_.pop_back();
                    ++dead_ends;
                    continue;
                }
                z = frame.candidates[frame.next++];
            }
            const Index k = frame.level;
            const Level& level = levels_[k];
            individualize(level.cell, z);
            trace_cursor_ = level.trace_begin;
            trace_end_ = level.trace_end;
            if (!refine() || trace_cursor_ != trace_end_) {
                ++dead_ends;
                continue;
            }
            if (bad_cells_ == 0 && tryCandidate()) {
                found = true;
                break;
            }
            if (k + 1 >= depth) {
                ++dead_ends;
                continue;
            }
            // Descend, trying the first path's own vertex first when it is in
            // the cell.
            const Level& below = levels_[k + 1];
            Frame child;
            child.level = k + 1;
            child.mark = split_log_.size();
            child.first = cell_[below.vertex] == below.cell ? below.vertex : -1;
            frames_.push_back(std::move(child));
        }
        // Given up only when the limit left a vertex untried. Frames left may
        // all be exhausted: the root tries y only, and the dead end or pop
        // that crossed the limit may have ended the last frame's list. An
        // unlisted frame below the root has one: its cell has two or more.
        const bool untried = std::any_of(frames_.begin(), frames_.end(), [d](const Frame& f) {
            return (f.first >= 0 && !f.first_tried) ||
                   (f.level != d && (!f.listed || f.next < f.candidates.size()));
        });
        if (!found && !out_of_work_ && untried) {
            ++given_up_;
        }
        frames_.clear();
        undoTo(base);
        return found;
    }

    void addGeneratorOrbits(const SparsePermutation& gen, Index stamp) {
        for (std::size_t k = 0; k < gen.support.size(); ++k) {
            const Index ra = orbits_.find(gen.support[k]);
            const Index rb = orbits_.find(gen.image[k]);
            if (ra == rb) {
                continue;
            }
            const bool failed = failed_[ra] == stamp || failed_[rb] == stamp;
            const Index r = orbits_.unite(ra, rb);
            if (failed) {
                failed_[r] = stamp;
            }
        }
        charge(static_cast<std::uint64_t>(gen.support.size()));
    }

    void searchGenerators() {
        std::vector<Index> candidates;
        for (auto d = static_cast<Index>(levels_.size()) - 1; d >= 0 && !out_of_work_; --d) {
            const Level level = levels_[d];
            undoTo(level.mark);
            const Index s = level.cell;
            const Index e = cell_end_[s];
            candidates.assign(elem_.begin() + s, elem_.begin() + e);
            charge(static_cast<std::uint64_t>(e - s));
            const Index stamp = d + 1;
            for (const Index y : candidates) {
                if (out_of_work_) {
                    break;
                }
                const Index ry = orbits_.find(y);
                if (ry == orbits_.find(level.vertex) || failed_[ry] == stamp) {
                    continue;
                }
                const std::size_t before = generators_.size();
                if (searchImage(d, y)) {
                    for (std::size_t k = before; k < generators_.size(); ++k) {
                        addGeneratorOrbits(generators_[k], stamp);
                    }
                } else if (!out_of_work_) {
                    failed_[orbits_.find(y)] = stamp;
                }
            }
        }
    }

    const Graph& g_;
    Index n_;
    std::uint64_t limit_;
    Int dead_end_limit_;
    std::uint64_t work_ = 0;
    bool out_of_work_ = false;
    Index given_up_ = 0;

    std::vector<Index> elem_;
    std::vector<Index> pos_;
    std::vector<Index> cell_;
    std::vector<Index> cell_end_;
    std::vector<std::uint64_t> cell_hash_;
    Index num_cells_ = 0;
    std::vector<Index> split_log_;
    std::vector<Index> piece_starts_;

    std::vector<Index> queue_;
    std::size_t queue_head_ = 0;
    std::vector<char> in_queue_;
    std::vector<std::uint64_t> key_;
    std::vector<char> is_touched_;
    std::vector<Index> touched_;
    std::vector<std::uint64_t> edge_weight_;

    bool recording_ = true;
    std::vector<std::uint64_t> trace_;
    std::size_t trace_cursor_ = 0;
    std::size_t trace_end_ = 0;
    std::vector<Level> levels_;

    bool tracking_ = false;
    std::vector<std::uint64_t> vertex_hash_;
    std::vector<Index> leaf_;
    std::vector<std::uint64_t> leaf_prefix_;
    Index bad_cells_ = 0;
    std::vector<Index> diffs_;
    std::vector<Index> diff_index_;

    std::vector<Index> image_;
    std::vector<std::uint64_t> mark_;
    std::vector<Index> mark_colour_;
    std::uint64_t stamp_ = 0;
    std::vector<Frame> frames_;

    std::vector<Index> failed_;
    std::vector<SparsePermutation> generators_;
    UnionFind orbits_;
};

/// The full orbitope of one component of the generators, or one without
/// columns when the component is not one. A component is one when its p orbits all have q columns
/// and every generator swaps two matrix columns: one 2-cycle in each orbit,
/// matched row to row. Transpositions that connect the q matrix columns
/// generate every permutation of them.
Orbitope orbitopeOf(const std::vector<const ColumnPermutation*>& gens,
                    const std::vector<std::vector<Index>>& comp_orbits,
                    const std::vector<Index>& orbit_of, std::vector<Index>& row_of) {
    Orbitope none;
    const auto p = static_cast<Index>(comp_orbits.size());
    const auto q = static_cast<Index>(comp_orbits.front().size());
    for (const auto& orbit : comp_orbits) {
        if (static_cast<Index>(orbit.size()) != q) {
            return none;
        }
    }
    for (Index r = 0; r < p; ++r) {
        row_of[orbit_of[comp_orbits[r].front()]] = r;
    }
    // Every generator must move 2p columns. Checked before pairs is sized,
    // which is then at most the generators' total support: otherwise it is
    // generators times orbits, which can be far more than the model.
    for (const ColumnPermutation* g : gens) {
        if (static_cast<Index>(g->cols.size()) != 2 * p) {
            return none;
        }
    }
    // pairs[g * p + r]: generator g's 2-cycle in row r.
    std::vector<std::pair<Index, Index>> pairs(gens.size() * static_cast<std::size_t>(p), {-1, -1});
    for (std::size_t gi = 0; gi < gens.size(); ++gi) {
        const ColumnPermutation& g = *gens[gi];
        for (std::size_t k = 0; k < g.cols.size(); ++k) {
            const Index a = g.cols[k];
            const Index b = g.images[k];
            const Index r = row_of[orbit_of[a]];
            auto& pr = pairs[gi * static_cast<std::size_t>(p) + static_cast<std::size_t>(r)];
            const std::pair<Index, Index> cycle{std::min(a, b), std::max(a, b)};
            if (pr.first < 0) {
                pr = cycle;
            } else if (pr != cycle) {
                return none;
            }
        }
    }
    // The matrix columns are named by row 0's columns; sigma[r][c] is the
    // column of row r in the matrix column of row 0's column comp_orbits[0][c].
    const std::vector<Index>& row0 = comp_orbits.front();
    auto indexIn = [](const std::vector<Index>& orbit, Index v) {
        return static_cast<Index>(std::lower_bound(orbit.begin(), orbit.end(), v) - orbit.begin());
    };
    // The distinct partners of each row-0 column, with a generator for each.
    std::vector<std::vector<std::pair<Index, std::size_t>>> partners(static_cast<std::size_t>(q));
    for (std::size_t gi = 0; gi < gens.size(); ++gi) {
        const auto [a, b] = pairs[gi * static_cast<std::size_t>(p)];
        for (const auto& [x, y] : {std::pair{a, b}, std::pair{b, a}}) {
            auto& list = partners[indexIn(row0, x)];
            if (std::none_of(list.begin(), list.end(),
                             [&](const auto& entry) { return entry.first == y; })) {
                list.emplace_back(y, gi);
            }
        }
    }
    Orbitope result;
    result.rows = p;
    result.cols = q;
    result.columns.assign(static_cast<std::size_t>(p) * static_cast<std::size_t>(q), -1);
    for (Index c = 0; c < q; ++c) {
        result.columns[c] = row0[c];
    }
    for (Index r = 1; r < p; ++r) {
        Index* sigma = result.columns.data() + static_cast<std::ptrdiff_t>(r) * q;
        if (q == 2) {
            // Every generator swaps the two matrix columns, either way round.
            const auto [a, b] = pairs[static_cast<std::size_t>(r)];
            sigma[0] = a;
            sigma[1] = b;
        } else {
            // A column with two partners is in both their pairs.
            for (Index c = 0; c < q; ++c) {
                const auto& list = partners[c];
                if (list.size() < 2) {
                    continue;
                }
                const auto pa = pairs[list[0].second * static_cast<std::size_t>(p) +
                                      static_cast<std::size_t>(r)];
                const auto pb = pairs[list[1].second * static_cast<std::size_t>(p) +
                                      static_cast<std::size_t>(r)];
                Index common = -1;
                for (const Index x : {pa.first, pa.second}) {
                    if (x == pb.first || x == pb.second) {
                        if (common >= 0) {
                            return none;
                        }
                        common = x;
                    }
                }
                if (common < 0) {
                    return none;
                }
                sigma[c] = common;
            }
            // A column with one partner takes the other end of their pair.
            for (Index c = 0; c < q; ++c) {
                const auto& list = partners[c];
                if (list.size() != 1) {
                    continue;
                }
                const Index other = sigma[indexIn(row0, list[0].first)];
                const auto pr = pairs[list[0].second * static_cast<std::size_t>(p) +
                                      static_cast<std::size_t>(r)];
                if (other == pr.first) {
                    sigma[c] = pr.second;
                } else if (other == pr.second) {
                    sigma[c] = pr.first;
                } else {
                    return none;
                }
            }
        }
        // sigma must be a bijection onto row r, and every generator a swap of
        // two matrix columns.
        const std::vector<Index>& orbit = comp_orbits[r];
        std::vector<char> seen(static_cast<std::size_t>(q), 0);
        for (Index c = 0; c < q; ++c) {
            if (sigma[c] < 0 || row_of[orbit_of[sigma[c]]] != r) {
                return none;
            }
            auto& s = seen[indexIn(orbit, sigma[c])];
            if (s != 0) {
                return none;
            }
            s = 1;
        }
        for (std::size_t gi = 0; gi < gens.size(); ++gi) {
            const auto [a, b] = pairs[gi * static_cast<std::size_t>(p)];
            const Index sa = sigma[indexIn(row0, a)];
            const Index sb = sigma[indexIn(row0, b)];
            const auto pr = pairs[gi * static_cast<std::size_t>(p) + static_cast<std::size_t>(r)];
            if (std::pair{std::min(sa, sb), std::max(sa, sb)} != pr) {
                return none;
            }
        }
    }
    return result;
}

std::vector<Orbitope> findOrbitopes(const SymmetryDetectionResult& result, Index num_cols) {
    std::vector<Index> orbit_of(static_cast<std::size_t>(num_cols), -1);
    for (std::size_t k = 0; k < result.orbits.size(); ++k) {
        for (const Index j : result.orbits[k]) {
            orbit_of[j] = static_cast<Index>(k);
        }
    }
    const auto num_orbits = static_cast<Index>(result.orbits.size());
    UnionFind components(num_orbits);
    for (const auto& gen : result.generators) {
        for (const Index j : gen.cols) {
            components.unite(orbit_of[gen.cols.front()], orbit_of[j]);
        }
    }
    std::vector<std::vector<Index>> members(static_cast<std::size_t>(num_orbits));
    for (Index k = 0; k < num_orbits; ++k) {
        members[components.find(k)].push_back(k);
    }
    std::vector<std::vector<const ColumnPermutation*>> gens(static_cast<std::size_t>(num_orbits));
    for (const auto& gen : result.generators) {
        gens[components.find(orbit_of[gen.cols.front()])].push_back(&gen);
    }
    std::vector<Index> row_of(static_cast<std::size_t>(num_orbits), -1);
    std::vector<Orbitope> orbitopes;
    for (Index k = 0; k < num_orbits; ++k) {
        if (members[k].empty() || gens[k].empty()) {
            continue;
        }
        std::vector<std::vector<Index>> comp_orbits;
        comp_orbits.reserve(members[k].size());
        for (const Index o : members[k]) {
            comp_orbits.push_back(result.orbits[o]);
        }
        Orbitope orbitope = orbitopeOf(gens[k], comp_orbits, orbit_of, row_of);
        if (!orbitope.columns.empty()) {
            orbitopes.push_back(std::move(orbitope));
        }
    }
    return orbitopes;
}

}  // namespace

SymmetryDetectionResult detectSymmetry(const LpProblem& problem,
                                       const SymmetryDetectionOptions& options) {
    SymmetryDetectionResult result;
    if (problem.hasNativeSos() || !problem.sos_constraints.empty() ||
        !problem.indicator_constraints.empty()) {
        result.skipped = true;
        return result;
    }
    const Graph graph = buildGraph(problem);
    Detector detector(graph, options);
    detector.run();
    result.work = detector.work();
    result.work_limit_reached = detector.outOfWork();
    result.candidates_given_up = detector.givenUp();

    const Index nc = problem.num_cols;
    for (const auto& gen : detector.generators()) {
        ColumnPermutation cols;
        for (std::size_t k = 0; k < gen.support.size(); ++k) {
            if (gen.support[k] < nc) {
                cols.cols.push_back(gen.support[k]);
                cols.images.push_back(gen.image[k]);
            }
        }
        if (!cols.cols.empty()) {
            result.generators.push_back(std::move(cols));
        }
    }
    UnionFind& orbits = detector.orbits();
    std::vector<std::vector<Index>> by_root(static_cast<std::size_t>(nc));
    for (Index j = 0; j < nc; ++j) {
        by_root[orbits.find(j)].push_back(j);
    }
    for (auto& orbit : by_root) {
        if (orbit.size() >= 2) {
            result.columns_moved += static_cast<Index>(orbit.size());
            result.orbits.push_back(std::move(orbit));
        }
    }
    result.orbitopes = findOrbitopes(result, nc);
    return result;
}

}  // namespace mipx
