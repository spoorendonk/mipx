#include "mipx/lu.h"

#include "mipx/deadline.h"
#include "mipx/sparse_matrix.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__AVX2__) && !defined(MIPX_FP_CONTRACT_OFF)
#include <immintrin.h>
#endif

namespace mipx {

namespace {

// A row of the Markowitz kernel's active submatrix: its segment of column
// indices, slots [start, end) with room for cap, and its live entries.
struct KernelRow {
    Index start = 0;
    Index end = 0;
    Index cap = 0;
    Index count = 0;
};

// A column of it: its segment of rows and values, slots [start, start + count)
// with room for cap, and its largest |a| (colMax in factorizeUntil). A linked
// column (linkColumn there) has tombstones: its entries are in the first used
// slots, the last of them live.
constexpr Real kColMaxStale = -1.0;
constexpr Index kColLinked = -1;
constexpr Index kLinkMinCount = 64;   // a shorter column is never linked
constexpr Index kLinkMeanFactor = 8;  // times the mean count: linked at the load
constexpr Index kMaxWaste = Index{1} << 30;
struct KernelCol {
    Index start = 0;
    Index cap = 0;
    Index count = 0;
    Index max_row = -1;
    Real max_abs = kColMaxStale;
    Index used = 0;   // set in a linked column only
    Index waste = 0;  // entries its eliminations passed in vain, or kColLinked
};

// What a column's elimination reads and leaves per row: the row's multiplier
// in the step under way, 0 if the step does not update it, and the number of
// the last column elimination that met an entry of it.
struct KernelRowUpdate {
    Real mult = 0.0;
    uint64_t last_col = 0;
};

// A row the step under way updates, and its count before the step.
struct KernelUpdatedRow {
    Index row;
    Index old_count;
    Real mult;
};

// HFactor-style count buckets: the active rows or columns in a doubly linked
// list per count, the newest first. With track_nonempty, bit c of a bitmap is
// set exactly while count c's bucket is not empty.
class CountBuckets {
public:
    void reset(Index n, bool track_nonempty) {
        head_.assign(static_cast<std::size_t>(n) + 1, -1);
        links_.assign(static_cast<std::size_t>(n), Link{});
        bits_.assign(track_nonempty ? (head_.size() + 63) / 64 : 0, uint64_t{0});
    }
    [[nodiscard]] Index first(Index count) const { return head_[static_cast<std::size_t>(count)]; }
    [[nodiscard]] Index next(Index id) const { return links_[static_cast<std::size_t>(id)].next; }
    // The smallest nonempty count at or above from, or the number of buckets
    // if there is none. Needs track_nonempty.
    [[nodiscard]] Index nextNonempty(Index from) const {
        auto w = static_cast<std::size_t>(from) / 64;
        if (w >= bits_.size()) {
            return static_cast<Index>(head_.size());
        }
        uint64_t word = bits_[w] & (~uint64_t{0} << (static_cast<unsigned>(from) % 64));
        while (word == 0) {
            if (++w == bits_.size()) {
                return static_cast<Index>(head_.size());
            }
            word = bits_[w];
        }
        return static_cast<Index>(w * 64 + static_cast<std::size_t>(std::countr_zero(word)));
    }
    // Put id at the head of count's bucket; a count of 0 has none.
    void add(Index count, Index id) {
        if (count <= 0) {
            return;
        }
        const auto cs = static_cast<std::size_t>(count);
        const Index first = head_[cs];
        links_[static_cast<std::size_t>(id)] = {.prev = -1, .next = first};
        if (first >= 0) {
            links_[static_cast<std::size_t>(first)].prev = id;
        }
        head_[cs] = id;
        if (!bits_.empty()) {
            bits_[cs / 64] |= uint64_t{1} << (cs % 64);
        }
    }
    // Take id out of count's bucket, where it is unless count is 0.
    void remove(Index count, Index id) {
        if (count <= 0) {
            return;
        }
        const auto cs = static_cast<std::size_t>(count);
        const Link link = links_[static_cast<std::size_t>(id)];
        if (link.prev >= 0) {
            links_[static_cast<std::size_t>(link.prev)].next = link.next;
        } else {
            assert(head_[cs] == id);
            head_[cs] = link.next;
            if (link.next < 0 && !bits_.empty()) {
                bits_[cs / 64] &= ~(uint64_t{1} << (cs % 64));
            }
        }
        if (link.next >= 0) {
            links_[static_cast<std::size_t>(link.next)].prev = link.prev;
        }
    }
    // To the head of its new count's bucket, also if the count is the same.
    void move(Index old_count, Index new_count, Index id) {
        remove(old_count, id);
        add(new_count, id);
    }

private:
    struct Link {
        Index prev = -1;
        Index next = -1;
    };
    std::vector<Index> head_;
    std::vector<Link> links_;
    std::vector<uint64_t> bits_;
};

// Hint that the cache line at p is read soon; p need not be readable.
inline void prefetchRead([[maybe_unused]] const void* p) {
#if defined(__GNUC__)
    __builtin_prefetch(p);
#endif
}

inline void denseAxpySubtract(std::span<Real> x, const Real* d, Real alpha) {
    const Index n = static_cast<Index>(x.size());
#if defined(__AVX2__) && !defined(MIPX_FP_CONTRACT_OFF)
    const __m256d a = _mm256_set1_pd(alpha);
    Index i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d xv = _mm256_loadu_pd(x.data() + i);
        __m256d dv = _mm256_loadu_pd(d + i);
#if defined(__FMA__)
        xv = _mm256_fnmadd_pd(dv, a, xv);
#else
        xv = _mm256_sub_pd(xv, _mm256_mul_pd(dv, a));
#endif
        _mm256_storeu_pd(x.data() + i, xv);
    }
    for (; i < n; ++i) {
        x[static_cast<std::size_t>(i)] -= d[i] * alpha;
    }
#else
    for (Index i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i)] -= d[i] * alpha;
    }
#endif
}

inline Real denseDot(const Real* a, std::span<const Real> x) {
    const Index n = static_cast<Index>(x.size());
    // The four-lane reduction changes summation order even without FMA.
#if defined(__AVX2__) && !defined(MIPX_FP_CONTRACT_OFF)
    __m256d acc = _mm256_setzero_pd();
    Index i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d av = _mm256_loadu_pd(a + i);
        __m256d xv = _mm256_loadu_pd(x.data() + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_pd(av, xv, acc);
#else
        acc = _mm256_add_pd(acc, _mm256_mul_pd(av, xv));
#endif
    }
    alignas(32) Real lanes[4];
    _mm256_store_pd(lanes, acc);
    Real sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) {
        sum += a[i] * x[static_cast<std::size_t>(i)];
    }
    return sum;
#else
    Real sum = 0.0;
    for (Index i = 0; i < n; ++i) {
        sum += a[i] * x[static_cast<std::size_t>(i)];
    }
    return sum;
#endif
}

// Returns x unchanged, but as a rounded value the compiler cannot contract
// into a following add/sub. Emits no instructions. Keeps the update's
// rounding as it was before #532 (GCC would otherwise fuse it into an FMA,
// and the changed rounding changes the pivots). Do not remove.
[[gnu::always_inline]] inline Real noContract(Real x) {
#if defined(__GNUC__) && defined(__x86_64__)
    asm("" : "+x"(x));
#elif defined(__GNUC__) && defined(__aarch64__)
    asm("" : "+w"(x));
#elif defined(__GNUC__)
    asm("" : "+m"(x));  // other targets: a store/reload, still exact
#endif
    return x;
}

}  // namespace

// --------------------------------------------------------------------------
//  BTF detection via maximum matching + Tarjan's SCC
// --------------------------------------------------------------------------

Index SparseLU::detectBTF(Index dim, const SparseMatrix& matrix, std::span<const Index> basis_cols,
                          std::vector<Index>& btf_row_perm, std::vector<Index>& btf_col_perm,
                          std::vector<Index>& btf_block_start, const Deadline& deadline) {
    // kBtfMinDim is the minimum dimension at which BTF detection is attempted.
    // BTF builds a matching + Tarjan SCC over the basis pattern; for small
    // bases the fixed cost (allocations + scans) outweighs any savings, since
    // a single-block LU factorization is already cheap on small matrices.
    if (dim < kBtfMinDim) {
        return 0;
    }

    const auto n = static_cast<std::size_t>(dim);

    // Step 1: Build column-to-row adjacency for the basis submatrix.
    // col_adj_start[j]..col_adj_start[j+1] gives the row indices in column j.
    std::vector<Index> col_adj_start(n + 1, 0);
    std::vector<Index> col_adj_rows;
    col_adj_rows.reserve(n * 4);  // heuristic

    for (Index j = 0; j < dim; ++j) {
        if (j % 256 == 0 && deadline.passed()) {
            return 0;
        }
        auto colview = matrix.col(basis_cols[j]);
        for (Index k = 0; k < colview.size(); ++k) {
            Index row = colview.indices[k];
            if (row < dim && std::abs(colview.values[k]) > kZeroTol) {
                col_adj_rows.push_back(row);
            }
        }
        col_adj_start[static_cast<std::size_t>(j + 1)] = static_cast<Index>(col_adj_rows.size());
    }

    // Skip BTF for matrices where the matching work would be excessive.
    // The augmenting-path matching is O(V*E) worst case, and for general LP
    // bases (which are typically not block-structured), it adds overhead
    // without benefit.
    const auto total_nnz = static_cast<Index>(col_adj_rows.size());
    if (static_cast<long long>(dim) * static_cast<long long>(total_nnz) > kBtfMaxWork) {
        return 0;
    }

    // Step 2: Maximum matching using augmenting paths (Koenig's algorithm).
    // match_row[i] = column matched to row i (-1 if unmatched).
    std::vector<Index> match_row(n, -1);
    std::vector<Index> visited(n, -1);  // epoch-based visited marking

    // Try to find an augmenting path from column j.
    // Returns true if an augmenting path was found.
    auto try_augment = [&](Index j, Index epoch, auto& self) -> bool {
        for (Index k = col_adj_start[j]; k < col_adj_start[j + 1]; ++k) {
            Index row = col_adj_rows[static_cast<std::size_t>(k)];
            if (visited[static_cast<std::size_t>(row)] == epoch) {
                continue;
            }
            visited[static_cast<std::size_t>(row)] = epoch;
            if (match_row[static_cast<std::size_t>(row)] < 0 ||
                self(match_row[static_cast<std::size_t>(row)], epoch, self)) {
                match_row[static_cast<std::size_t>(row)] = j;
                return true;
            }
        }
        return false;
    };

    Index matching_size = 0;
    for (Index j = 0; j < dim; ++j) {
        if (try_augment(j, j, try_augment)) {
            ++matching_size;
        }
    }

    // If we don't have a perfect matching, BTF is not applicable.
    if (matching_size < dim) {
        return 0;
    }

    // Step 3: Build the directed graph for Tarjan's SCC.
    // After matching, the directed graph has an edge from SCC node i to SCC node j
    // if column match_row^{-1}[i] has a nonzero in row j (and j != i).
    // Here "SCC node i" corresponds to the matched pair (row i, col match_row[i]).
    // The directed edges are: for each column j = match_row[i], for each row r in
    // column j where r != i, we have edge i -> r.

    // Tarjan's SCC algorithm.
    std::vector<Index> scc_index(n, -1);
    std::vector<Index> scc_lowlink(n, -1);
    std::vector<bool> scc_on_stack(n, false);
    std::vector<Index> scc_stack;
    scc_stack.reserve(n);
    Index scc_counter = 0;
    Index num_sccs = 0;
    std::vector<Index> scc_id(n, -1);  // which SCC each node belongs to

    auto tarjan_visit = [&](Index node, auto& self) -> void {
        scc_index[static_cast<std::size_t>(node)] = scc_counter;
        scc_lowlink[static_cast<std::size_t>(node)] = scc_counter;
        ++scc_counter;
        scc_stack.push_back(node);
        scc_on_stack[static_cast<std::size_t>(node)] = true;

        // Edges from node: match_row[i] = column j means row i is matched to column j.
        // For each row r (r != node) that appears in column match_row[node],
        // we have an edge node -> r.
        Index col = match_row[static_cast<std::size_t>(node)];
        for (Index k = col_adj_start[col]; k < col_adj_start[col + 1]; ++k) {
            Index target = col_adj_rows[static_cast<std::size_t>(k)];
            if (target == node) {
                continue;
            }
            if (scc_index[static_cast<std::size_t>(target)] < 0) {
                self(target, self);
                scc_lowlink[static_cast<std::size_t>(node)] =
                    std::min(scc_lowlink[static_cast<std::size_t>(node)],
                             scc_lowlink[static_cast<std::size_t>(target)]);
            } else if (scc_on_stack[static_cast<std::size_t>(target)]) {
                scc_lowlink[static_cast<std::size_t>(node)] =
                    std::min(scc_lowlink[static_cast<std::size_t>(node)],
                             scc_index[static_cast<std::size_t>(target)]);
            }
        }

        // If node is a root of an SCC, pop the SCC from the stack.
        if (scc_lowlink[static_cast<std::size_t>(node)] ==
            scc_index[static_cast<std::size_t>(node)]) {
            Index scc = num_sccs++;
            while (true) {
                Index w = scc_stack.back();
                scc_stack.pop_back();
                scc_on_stack[static_cast<std::size_t>(w)] = false;
                scc_id[static_cast<std::size_t>(w)] = scc;
                if (w == node) {
                    break;
                }
            }
        }
    };

    // For large matrices, use an iterative Tarjan to avoid stack overflow.
    // Recursive lambda frames are ~100+ bytes; keep limit conservative.
    if (dim < 2000) {
        for (Index i = 0; i < dim; ++i) {
            if (scc_index[static_cast<std::size_t>(i)] < 0) {
                tarjan_visit(i, tarjan_visit);
            }
        }
    } else {
        // Iterative Tarjan's algorithm for large matrices.
        struct Frame {
            Index node;
            Index k;  // current edge index in col adjacency
            Index k_end;
        };
        std::vector<Frame> call_stack;
        call_stack.reserve(n);

        for (Index start = 0; start < dim; ++start) {
            if (scc_index[static_cast<std::size_t>(start)] >= 0) {
                continue;
            }

            Index col = match_row[static_cast<std::size_t>(start)];
            scc_index[static_cast<std::size_t>(start)] = scc_counter;
            scc_lowlink[static_cast<std::size_t>(start)] = scc_counter;
            ++scc_counter;
            scc_stack.push_back(start);
            scc_on_stack[static_cast<std::size_t>(start)] = true;

            call_stack.push_back({start, col_adj_start[col], col_adj_start[col + 1]});

            while (!call_stack.empty()) {
                auto& frame = call_stack.back();
                bool pushed_child = false;

                while (frame.k < frame.k_end) {
                    Index target = col_adj_rows[static_cast<std::size_t>(frame.k)];
                    ++frame.k;

                    if (target == frame.node) {
                        continue;
                    }

                    if (scc_index[static_cast<std::size_t>(target)] < 0) {
                        // Push new frame for unvisited target.
                        scc_index[static_cast<std::size_t>(target)] = scc_counter;
                        scc_lowlink[static_cast<std::size_t>(target)] = scc_counter;
                        ++scc_counter;
                        scc_stack.push_back(target);
                        scc_on_stack[static_cast<std::size_t>(target)] = true;

                        Index tcol = match_row[static_cast<std::size_t>(target)];
                        call_stack.push_back(
                            {target, col_adj_start[tcol], col_adj_start[tcol + 1]});
                        pushed_child = true;
                        break;
                    } else if (scc_on_stack[static_cast<std::size_t>(target)]) {
                        scc_lowlink[static_cast<std::size_t>(frame.node)] =
                            std::min(scc_lowlink[static_cast<std::size_t>(frame.node)],
                                     scc_index[static_cast<std::size_t>(target)]);
                    }
                }

                if (pushed_child) {
                    continue;
                }

                // All edges processed for this node.
                if (scc_lowlink[static_cast<std::size_t>(frame.node)] ==
                    scc_index[static_cast<std::size_t>(frame.node)]) {
                    Index scc = num_sccs++;
                    while (true) {
                        Index w = scc_stack.back();
                        scc_stack.pop_back();
                        scc_on_stack[static_cast<std::size_t>(w)] = false;
                        scc_id[static_cast<std::size_t>(w)] = scc;
                        if (w == frame.node) {
                            break;
                        }
                    }
                }

                Index finished_node = frame.node;
                call_stack.pop_back();

                // Update parent's lowlink.
                if (!call_stack.empty()) {
                    auto& parent = call_stack.back();
                    scc_lowlink[static_cast<std::size_t>(parent.node)] =
                        std::min(scc_lowlink[static_cast<std::size_t>(parent.node)],
                                 scc_lowlink[static_cast<std::size_t>(finished_node)]);
                }
            }
        }
    }

    // If there's only one SCC, BTF gives no benefit.
    if (num_sccs <= 1) {
        return 0;
    }

    // Step 4: Build the BTF ordering.
    // Tarjan's algorithm yields SCCs in reverse topological order.
    // We want blocks ordered so that block 0 comes first (earliest in elimination).
    // SCC id `num_sccs - 1` is the first in topological order.

    // Count nodes per SCC and build block starts.
    std::vector<Index> scc_size(static_cast<std::size_t>(num_sccs), 0);
    for (Index i = 0; i < dim; ++i) {
        ++scc_size[static_cast<std::size_t>(scc_id[i])];
    }

    // Reverse the SCC ordering so block 0 is topologically first.
    // Tarjan gives SCCs in reverse topological order: scc_id 0 is the LAST SCC found,
    // which is topologically LAST. We want it reversed.
    btf_block_start.resize(static_cast<std::size_t>(num_sccs + 1));
    btf_block_start[0] = 0;
    for (Index b = 0; b < num_sccs; ++b) {
        // Block b in our ordering = SCC (num_sccs - 1 - b) in Tarjan's ordering.
        btf_block_start[static_cast<std::size_t>(b + 1)] =
            btf_block_start[static_cast<std::size_t>(b)] +
            scc_size[static_cast<std::size_t>(num_sccs - 1 - b)];
    }

    // Place each row into its block position.
    // Remap SCC ids: new_scc = num_sccs - 1 - old_scc.
    std::vector<Index> block_cursor = btf_block_start;

    btf_row_perm.resize(n);
    btf_col_perm.resize(n);

    for (Index i = 0; i < dim; ++i) {
        Index block = num_sccs - 1 - scc_id[static_cast<std::size_t>(i)];
        Index pos = block_cursor[static_cast<std::size_t>(block)]++;
        btf_row_perm[static_cast<std::size_t>(pos)] = i;
        // Column matched to row i goes to the same position.
        btf_col_perm[static_cast<std::size_t>(pos)] = match_row[static_cast<std::size_t>(i)];
    }

    return num_sccs;
}

// --------------------------------------------------------------------------
//  Markowitz LU factorization
// --------------------------------------------------------------------------

void SparseLU::factorize(const SparseMatrix& matrix, std::span<const Index> basis_cols) {
    static_cast<void>(factorizeUntil(matrix, basis_cols, {}));
}

bool SparseLU::factorizeUntil(const SparseMatrix& matrix, std::span<const Index> basis_cols,
                              const Deadline& deadline) {
    if (observer_ != nullptr) {
        observer_->onFactorize(matrix, basis_cols);
    }
    static constexpr Index kFastPivotMinDim = 500;
    // Maximum columns to inspect per nnz bucket in the general Markowitz search.
    static constexpr Index kMaxColsPerBucket = 8;
    // How many columns or queued rows ahead the singleton passes prefetch:
    // their reads jump over the basis and miss the cache on a large one.
    static constexpr Index kPrefetchAhead = 8;
    // Accept a pivot early if its Markowitz cost is at or below this fraction of dim.
    const Real early_accept_fraction = low_fill_pivot_search_ ? 0.005 : 0.05;

    // Bench-only stage times (setFactorProfiling): lap() adds the time since
    // the last lap to `bin`.
    using ProfileClock = std::chrono::steady_clock;
    const bool profiling = factor_profiling_;
    ProfileClock::time_point profile_last{};
    if (profiling) {
        profile_last = ProfileClock::now();
        ++factor_profile_.factorizations;
    }
    auto lap = [&](double& bin) {
        if (profiling) {
            const auto now = ProfileClock::now();
            bin += std::chrono::duration<double>(now - profile_last).count();
            profile_last = now;
        }
    };

    prepass_views_ = false;
    unit_steps_ = 0;
    if (deadline.passed()) {
        return false;
    }
    if (!basis_cols.empty() && !matrix.ensureCSC(deadline)) {
        return false;
    }
    // The elimination's deadline, read about every kPollStride entries
    // touched (a step counts kPollStepWork more): a clock read per step was
    // 17 % of app1-1's cycles, whose steps are mostly singletons (#907).
    static constexpr long long kPollStride = 4096;
    static constexpr long long kPollStepWork = 16;
    DeadlinePoll poll(deadline, kPollStride);
    // Basis position p's column. The CSC is built, so the fast setup reads
    // it without col()'s per-call check (#576).
    auto basisCol = [&](Index p) {
        const Index c = basis_cols[static_cast<std::size_t>(p)];
        return fast_setup_ ? matrix.colBuilt(c) : matrix.col(c);
    };
    dim_ = static_cast<Index>(basis_cols.size());
    kernel_dim_ = dim_;
    num_updates_ = 0;
    update_solve_work_ = 0;
    last_refactor_work_ = 0;
    max_u_entry_ = 0.0;
    // finishUStorage() rebuilds the pivot order; until then (or after a
    // deadline stop) the dense U solves must not walk a stale one.
    u_order_.clear();
    u_order_identity_ = true;

    // Clear Forrest-Tomlin update data.
    ft_start_.clear();
    ft_start_.push_back(0);
    ft_index_.clear();
    ft_value_.clear();
    ft_pivot_pos_.clear();
    ft_pivot_val_.clear();
    ft_pivot_inv_.clear();
    ft_is_dense_.clear();
    ft_dense_offset_.clear();
    ft_dense_value_.clear();
    ft_dense_nnz_ = 0;
    ft_row_head_.assign(static_cast<std::size_t>(dim_), -1);
    ft_row_next_.clear();
    ft_entry_eta_.clear();
    ft_last_pivot_.assign(static_cast<std::size_t>(dim_), -1);
    ft_prev_pivot_.clear();
    ft_pivot_head_.clear();
    forrest_tomlin_ = forrest_tomlin_enabled_;
    fr_start_.assign(1, 0);
    fr_index_.clear();
    fr_value_.clear();
    fr_pivot_.clear();
    ft_unstable_ = false;
    ++factor_gen_;
    ft_scratch_.assign(static_cast<std::size_t>(dim_), 0.0);
    update_touched_.clear();
    // Reset update workspace so the first update after a refactorization
    // cannot read stale values when using sparse touch clearing.
    update_work_.clear();
    // The solves rely on an all-zero scratch (they zero what they read out).
    solve_work_.assign(static_cast<std::size_t>(dim_), 0.0);
    lap(factor_profile_.setup_seconds);

    // --- BTF pre-ordering ---
    // Detect block upper-triangular form to improve pivot selection.
    // When BTF detects multiple blocks, we reorder rows and columns so the
    // Markowitz code processes diagonal blocks first with less fill-in.
    std::vector<Index> btf_row_perm;
    std::vector<Index> btf_col_perm;
    std::vector<Index> btf_block_start;
    // detectBTF returns 0 whenever dim * dim > kBtfMaxWork: with nnz >= dim
    // entries dim * nnz trips that cap, and with fewer some column is empty
    // and the matching is not perfect. The fast setup skips building its
    // column adjacency to find that out (#576).
    const bool btf_cannot_apply =
        fast_setup_ && static_cast<long long>(dim_) * static_cast<long long>(dim_) > kBtfMaxWork;
    Index num_blocks = btf_cannot_apply ? 0
                                        : detectBTF(dim_, matrix, basis_cols, btf_row_perm,
                                                    btf_col_perm, btf_block_start, deadline);
    lap(factor_profile_.btf_seconds);
    if (deadline.passed()) {
        return false;
    }
    // detectBTF returns 0 when BTF is not applicable (too small, no perfect
    // matching, or a single SCC); in that case the whole basis is one block.
    // Block-wise elimination is opt-in (see setBtfBlockElimination): without it
    // the BTF permutation is still applied, but the pivot search is not confined.
    const bool use_btf = btf_block_elimination_ && num_blocks > 1;
    num_btf_blocks_ = use_btf ? num_blocks : 1;

    // Build the effective row and column mapping.
    // If BTF detected blocks, we use the BTF permutation to reorder the
    // active submatrix. btf_row_perm[p] = original row at position p,
    // btf_col_perm[p] = which basis column index goes to position p.
    //
    // row_map[original_row] = internal row index in the active submatrix
    // col_order[internal_col] = basis_cols index for that column
    // row_to_orig[internal_row] = original row index
    // col_to_orig[internal_col] = original basis position index
    static thread_local std::vector<Index> tl_row_map;
    static thread_local std::vector<Index> tl_col_order;
    static thread_local std::vector<Index> tl_row_to_orig;
    static thread_local std::vector<Index> tl_col_to_orig;
    auto& row_map = tl_row_map;
    auto& col_order = tl_col_order;
    auto& row_to_orig = tl_row_to_orig;
    auto& col_to_orig = tl_col_to_orig;
    row_map.resize(static_cast<std::size_t>(dim_));
    col_order.resize(static_cast<std::size_t>(dim_));
    row_to_orig.resize(static_cast<std::size_t>(dim_));
    col_to_orig.resize(static_cast<std::size_t>(dim_));

    if (num_blocks > 1) {
        // Build inverse row mapping: row_map[orig_row] = BTF position.
        for (Index p = 0; p < dim_; ++p) {
            row_map[static_cast<std::size_t>(btf_row_perm[p])] = p;
            row_to_orig[static_cast<std::size_t>(p)] = btf_row_perm[p];
        }
        // Column order: internal col p uses basis column btf_col_perm[p].
        for (Index p = 0; p < dim_; ++p) {
            col_order[static_cast<std::size_t>(p)] = btf_col_perm[p];
            col_to_orig[static_cast<std::size_t>(p)] = btf_col_perm[p];
        }
    } else {
        // Identity mapping: no BTF reordering.
        for (auto* map : {&row_map, &col_order, &row_to_orig, &col_to_orig}) {
            std::iota(map->begin(), map->end(), 0);
        }
    }

    // Permutation arrays.
    row_perm_.resize(dim_);
    col_perm_.resize(dim_);
    row_perm_inv_.resize(dim_);
    col_perm_inv_.resize(dim_);
    std::fill(row_perm_.begin(), row_perm_.end(), -1);
    std::fill(col_perm_.begin(), col_perm_.end(), -1);

    // L eta vectors.
    eta_start_.clear();
    eta_start_.reserve(dim_ + 1);
    eta_start_.push_back(0);
    eta_index_.clear();
    eta_value_.clear();

    // U row-wise. The steps' rows are packed into u_rows; finishUStorage
    // lays them out in u_col_/u_val_. pp_u_base entries of earlier rows, the
    // unit steps' (below), are counted in u_start_ but are not in u_rows.
    static thread_local PackedURows tl_u_rows;
    auto& u_rows = tl_u_rows;
    u_rows.col.clear();
    u_rows.val.clear();
    Index pp_u_base = 0;
    u_start_.clear();
    u_start_.reserve(dim_ + 1);
    u_start_.push_back(0);
    auto endURow = [&] { u_start_.push_back(pp_u_base + static_cast<Index>(u_rows.col.size())); };
    u_diag_.resize(dim_);
    u_diag_inv_.resize(dim_);

    // --- Singleton pre-pass (setSingletonPrepass, opt-in, #556) ---
    // A column singleton's step has no L eta and a row singleton's no U row
    // beyond its pivot, so neither updates the active submatrix: peeling
    // them needs only counts over a compact copy of the basis, not the
    // Markowitz loop's buckets, packed segments and per-entry removals,
    // nearly all of a slack-heavy basis's factorization (fit2p: 2977 of
    // 3000 steps). Column singletons go first, to exhaustion, then row
    // singletons: removing a row singleton's row and column lowers only the
    // counts of other rows, so no new column singleton appears, which is the
    // order the loop's singleton scans take too. Each step emits its U row,
    // L eta and permutation entries as the loop's step does, from the
    // basis's own values. Only the remaining kernel goes into the Markowitz
    // structures; its steps start at step prepass_steps_.
    const bool prepass = singleton_prepass_ && !use_btf;
    // The fast setup's kernel-local index space (#579, below) and its U rows
    // from the row-wise copy (#580): without a BTF permutation, internal
    // rows and columns are the original ones.
    const bool kernel_local = fast_setup_ && prepass && num_blocks <= 1;
    // Logical-first (setLogicalFirst, #582): the unit columns are pivoted
    // before the copies are built, and the copies leave them out.
    const bool logical_first = logical_first_ && kernel_local;
    // Row singletons first needs no row-wise copy for them (#847): a row with
    // one active entry left has its column in the XOR of its active columns.
    // Only what they leave is copied row-wise, for the column singletons, and
    // the unit steps' U rows go from the columns straight into U's storage.
    const bool columns_only = kernel_local && row_singletons_first_;
    prepass_steps_ = 0;
    static thread_local std::vector<Index> tl_pp_col_start;
    static thread_local std::vector<Index> tl_pp_col_row;
    static thread_local std::vector<Real> tl_pp_col_val;
    static thread_local std::vector<Index> tl_pp_row_start;
    static thread_local std::vector<Index> tl_pp_row_col;
    static thread_local std::vector<Real> tl_pp_row_val;
    static thread_local std::vector<Index> tl_pp_col_count;
    static thread_local std::vector<Index> tl_pp_row_count;
    static thread_local std::vector<uint8_t> tl_pp_row_out;
    static thread_local std::vector<uint8_t> tl_pp_col_out;
    static thread_local std::vector<Index> tl_pp_queue;
    auto& pp_col_start = tl_pp_col_start;
    // The column-singleton steps whose U rows stay in the row-wise copy
    // (kernel_local), and their U entries.
    Index pp_u_steps = 0;
    Index pp_u_nnz = 0;
    auto& pp_col_row = tl_pp_col_row;
    auto& pp_col_val = tl_pp_col_val;
    auto& pp_row_out = tl_pp_row_out;
    auto& pp_col_out = tl_pp_col_out;
    std::size_t pp_basis_nnz = 0;  // the basis columns' stored entries
    // The pre-pass's basis, column-wise: column j's internal rows and values
    // are pc_row/pc_val[pc_beg[j] .. pc_end[j]). They point into the compact
    // copy, or, in the kernel-local space when no entry is filtered, straight
    // into the matrix's CSC (#581).
    static thread_local std::vector<Index> tl_pp_col_end;
    // columns_only: the columns that are no unit step's, ascending, and per
    // row the number and the XOR of its entries' columns among them that are
    // still active (a unit step's row keeps both, as it takes no part).
    struct RowLink {
        Index count;
        Index cols;
    };
    static thread_local std::vector<Index> tl_pp_cols;
    static thread_local std::vector<RowLink> tl_pp_row_link;
    auto& pp_cols = tl_pp_cols;
    auto& row_link = tl_pp_row_link;
    Index num_pp_cols = 0;
    const Index* pc_row = nullptr;
    const Real* pc_val = nullptr;
    const Index* pc_beg = nullptr;
    const Index* pc_end = nullptr;
    if (prepass) {
        auto& row_start_pp = tl_pp_row_start;
        auto& row_col_pp = tl_pp_row_col;
        auto& row_val_pp = tl_pp_row_val;
        auto& ccount = tl_pp_col_count;
        auto& rcount = tl_pp_row_count;
        auto& queue = tl_pp_queue;
        const auto dims = static_cast<std::size_t>(dim_);
        pp_row_out.assign(dims, uint8_t{0});
        pp_col_out.assign(dims, uint8_t{0});
        // Inlined: GCC otherwise calls it once per peeled step (#581).
        auto recordPivot = [&] [[gnu::always_inline]] (Index row, Index col, Real val) {
            const Index step = prepass_steps_++;
            const Index orig_row = row_to_orig[static_cast<std::size_t>(row)];
            const Index orig_col = col_to_orig[static_cast<std::size_t>(col)];
            row_perm_[step] = orig_row;
            col_perm_[step] = orig_col;
            row_perm_inv_[orig_row] = step;
            col_perm_inv_[orig_col] = step;
            u_diag_[step] = val;
            u_diag_inv_[step] = 1.0 / val;
            max_u_entry_ = std::max(max_u_entry_, std::abs(val));
            pp_row_out[static_cast<std::size_t>(row)] = uint8_t{1};
            pp_col_out[static_cast<std::size_t>(col)] = uint8_t{1};
        };
        // Unit columns first (logical-first, #582): a column of one stored
        // entry, which the build's filter keeps and the peel below would
        // take as a pivot, in a row no earlier one took. Each is a column
        // singleton step whose U row is its row's entries in the other
        // columns, all of them pivoted later, so it is the row of the copies
        // below, which leave the unit columns out. A unit column whose row
        // was taken goes to the copies, with no active entry. Internal rows
        // and columns are the original ones here (kernel-local space).
        // recordPivot's stores, through local pointers: its uint8_t stores
        // may alias anything, which would reload every vector's data per step.
        if (columns_only) {
            pp_cols.resize(dims);
        }
        Index* const other_cols = columns_only ? pp_cols.data() : nullptr;
        if (logical_first) {
            const Index* csc_start = matrix.csc_col_starts_.data();
            const Index* csc_row = matrix.csc_row_indices_.data();
            const Real* csc_val = matrix.csc_values_.data();
            const Index* bcols = basis_cols.data();
            Index* const rperm = row_perm_.data();
            Index* const cperm = col_perm_.data();
            Index* const rperm_inv = row_perm_inv_.data();
            Index* const cperm_inv = col_perm_inv_.data();
            Real* const diag = u_diag_.data();
            Real* const diag_inv = u_diag_inv_.data();
            uint8_t* const row_out = pp_row_out.data();
            uint8_t* const col_out = pp_col_out.data();
            const Index n = dim_;
            Index step = 0;
            Real max_u = max_u_entry_;
            auto notUnit = [&] [[gnu::always_inline]] (Index j) {
                if (other_cols != nullptr) {
                    other_cols[num_pp_cols++] = j;
                }
            };
            for (Index j = 0; j < n; ++j) {
                if (j % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                if (j + kPrefetchAhead < n) {
                    prefetchRead(csc_start + bcols[j + kPrefetchAhead]);
                }
                const Index c = bcols[j];
                const Index b = csc_start[c];
                if (csc_start[c + 1] - b != 1) {
                    notUnit(j);
                    continue;
                }
                const Index r = csc_row[b];
                const Real v = csc_val[b];
                if (!(std::abs(v) > kZeroTol) || r >= n || row_out[r] != 0) {
                    notUnit(j);
                    continue;
                }
                rperm[step] = r;
                cperm[step] = j;
                rperm_inv[r] = step;
                cperm_inv[j] = step;
                diag[step] = v;
                diag_inv[step] = 1.0 / v;
                max_u = std::max(max_u, std::abs(v));
                row_out[r] = uint8_t{1};
                col_out[j] = uint8_t{1};
                ++step;
            }
            prepass_steps_ = step;
            max_u_entry_ = max_u;
            unit_steps_ = step;
            pp_basis_nnz += static_cast<std::size_t>(step);
        } else if (columns_only) {
            std::iota(pp_cols.begin(), pp_cols.end(), 0);
            num_pp_cols = dim_;
        }
        if (columns_only) {
            row_link.assign(dims, RowLink{.count = 0, .cols = 0});
        } else {
            rcount.assign(dims, 0);
        }
        ccount.resize(dims);
        Index pp_nnz = 0;
        bool views = false;
        if (columns_only) {
            // As the pass below, over the columns that are no unit step's
            // alone: views of them, unless the filter drops an entry.
            const Index* csc_start = matrix.csc_col_starts_.data();
            const Index* csc_row = matrix.csc_row_indices_.data();
            const Real* csc_val = matrix.csc_values_.data();
            pp_col_start.resize(dims);
            tl_pp_col_end.resize(dims);
            Index* beg = pp_col_start.data();
            Index* end = tl_pp_col_end.data();
            RowLink* link = row_link.data();
            const Index* bcols = basis_cols.data();
            const Index n = dim_;
            views = true;
            for (Index p = 0; views && p < num_pp_cols; ++p) {
                if (p % 256 == 0 && deadline.passed()) {
                    return false;
                }
                if (p + kPrefetchAhead < num_pp_cols) {
                    const Index next = csc_start[bcols[other_cols[p + kPrefetchAhead]]];
                    prefetchRead(csc_row + next);
                    prefetchRead(csc_val + next);
                }
                const Index j = other_cols[p];
                const Index c = bcols[j];
                const Index b = csc_start[c];
                const Index e = csc_start[c + 1];
                for (Index k = b; k < e; ++k) {
                    const Index row = csc_row[k];
                    if (std::abs(csc_val[k]) < kZeroTol || row >= n) {
                        views = false;
                        break;
                    }
                    ++link[row].count;
                    link[row].cols ^= j;
                }
                beg[j] = b;
                end[j] = e;
                pp_nnz += e - b;
            }
            prepass_views_ = views;
            if (views) {
                pp_basis_nnz += static_cast<std::size_t>(pp_nnz);
                pc_row = csc_row;
                pc_val = csc_val;
                pc_beg = beg;
                pc_end = end;
            } else {
                rcount.assign(dims, 0);
                pp_nnz = 0;
            }
        } else if (kernel_local) {
            // In the kernel-local space internal rows and columns are the
            // original ones, so a basis column needs copying only for the
            // entries the filter drops. This pass counts the rows and checks
            // for one; if it finds one, the whole basis goes to the copy below.
            const Index* csc_start = matrix.csc_col_starts_.data();
            const Index* csc_row = matrix.csc_row_indices_.data();
            const Real* csc_val = matrix.csc_values_.data();
            pp_col_start.resize(dims);  // the columns' begins
            tl_pp_col_end.resize(dims);
            Index* beg = pp_col_start.data();
            Index* end = tl_pp_col_end.data();
            Index* rc = rcount.data();
            Index* cc = ccount.data();
            const uint8_t* row_out = pp_row_out.data();
            const uint8_t* col_out = pp_col_out.data();
            Index unit_row_nnz = 0;  // entries in the unit steps' rows
            views = true;
            for (Index j = 0; views && j < dim_; ++j) {
                if (j % 256 == 0 && deadline.passed()) {
                    return false;
                }
                const Index c = basis_cols[static_cast<std::size_t>(j)];
                const Index b = csc_start[c];
                if (logical_first && col_out[j] != 0) {
                    // A unit column (logical-first): an empty view, never queued.
                    beg[j] = b;
                    end[j] = b;
                    cc[j] = 0;
                    continue;
                }
                const Index e = csc_start[c + 1];
                Index in_unit_rows = 0;
                for (Index k = b; k < e; ++k) {
                    const Index row = csc_row[k];
                    if (std::abs(csc_val[k]) < kZeroTol || row >= dim_) {
                        views = false;
                        break;
                    }
                    ++rc[row];
                    if (logical_first) {
                        in_unit_rows += row_out[row];
                    }
                }
                beg[j] = b;
                end[j] = e;
                // The column's active entries: the unit steps' rows are out.
                cc[j] = e - b - in_unit_rows;
                unit_row_nnz += in_unit_rows;
                pp_nnz += e - b;
            }
            prepass_views_ = views;
            if (views) {
                pp_u_nnz += unit_row_nnz;  // those rows' U entries
                pp_basis_nnz += static_cast<std::size_t>(pp_nnz);
                pc_row = csc_row;
                pc_val = csc_val;
                pc_beg = beg;
                pc_end = end;
            } else {
                rcount.assign(dims, 0);
                pp_nnz = 0;
            }
        }
        // Otherwise the basis column-wise, in internal indices, with the
        // build's filter.
        if (!views) {
            pp_col_start.assign(dims + 1, 0);
        }
        if (!views && fast_setup_) {
            // One pass (#580): the copy grows as it goes, and is not cut back
            // to its entries, so a later call grows it no more; the counts of
            // the basis's stored entries and of each column's ride along.
            for (Index j = 0; j < dim_; ++j) {
                if (j % 256 == 0 && deadline.passed()) {
                    return false;
                }
                if (logical_first && pp_col_out[static_cast<std::size_t>(j)] != 0) {
                    ccount[static_cast<std::size_t>(j)] = 0;  // never queued
                    pp_col_start[static_cast<std::size_t>(j) + 1] = pp_nnz;
                    continue;
                }
                auto colview = basisCol(col_order[j]);
                const Index len = colview.size();
                pp_basis_nnz += static_cast<std::size_t>(len);
                const auto need = static_cast<std::size_t>(pp_nnz) + static_cast<std::size_t>(len);
                if (pp_col_row.size() < need) {
                    pp_col_row.resize(std::max(need, 2 * pp_col_row.size()));
                    pp_col_val.resize(pp_col_row.size());
                }
                Index* out_row = pp_col_row.data();
                Real* out_val = pp_col_val.data();
                const Index col_begin = pp_nnz;
                Index in_unit_rows = 0;  // entries in the unit steps' rows
                for (Index k = 0; k < len; ++k) {
                    const Index orig_row = colview.indices[k];
                    const Real val = colview.values[k];
                    if (std::abs(val) < kZeroTol || orig_row >= dim_) {
                        continue;
                    }
                    const Index row = row_map[static_cast<std::size_t>(orig_row)];
                    out_row[pp_nnz] = row;
                    out_val[pp_nnz] = val;
                    ++pp_nnz;
                    ++rcount[static_cast<std::size_t>(row)];
                    if (logical_first) {
                        in_unit_rows += pp_row_out[static_cast<std::size_t>(row)];
                    }
                }
                // The column's active entries: the unit steps' rows are out.
                ccount[static_cast<std::size_t>(j)] = pp_nnz - col_begin - in_unit_rows;
                pp_u_nnz += in_unit_rows;  // those rows' U entries
                pp_col_start[static_cast<std::size_t>(j) + 1] = pp_nnz;
            }
        } else if (!views) {
            std::size_t nnz_bound = 0;
            for (Index j = 0; j < dim_; ++j) {
                nnz_bound += static_cast<std::size_t>(basisCol(j).size());
            }
            pp_basis_nnz = nnz_bound;
            pp_col_row.resize(nnz_bound);
            pp_col_val.resize(nnz_bound);
            for (Index j = 0; j < dim_; ++j) {
                if (j % 256 == 0 && deadline.passed()) {
                    return false;
                }
                auto colview = basisCol(col_order[j]);
                for (Index k = 0; k < colview.size(); ++k) {
                    const Index orig_row = colview.indices[k];
                    const Real val = colview.values[k];
                    if (std::abs(val) < kZeroTol || orig_row >= dim_) {
                        continue;
                    }
                    const Index row = row_map[static_cast<std::size_t>(orig_row)];
                    pp_col_row[static_cast<std::size_t>(pp_nnz)] = row;
                    pp_col_val[static_cast<std::size_t>(pp_nnz)] = val;
                    ++pp_nnz;
                    ++rcount[static_cast<std::size_t>(row)];
                }
                pp_col_start[static_cast<std::size_t>(j) + 1] = pp_nnz;
            }
            pp_col_row.resize(static_cast<std::size_t>(pp_nnz));
            pp_col_val.resize(static_cast<std::size_t>(pp_nnz));
            for (Index j = 0; j < dim_; ++j) {
                const auto js = static_cast<std::size_t>(j);
                ccount[js] = pp_col_start[js + 1] - pp_col_start[js];
            }
        }
        if (!views) {
            pc_row = pp_col_row.data();
            pc_val = pp_col_val.data();
            pc_beg = pp_col_start.data();
            pc_end = pp_col_start.data() + 1;
            if (columns_only) {
                row_link.assign(dims, RowLink{.count = 0, .cols = 0});
                for (Index p = 0; p < num_pp_cols; ++p) {
                    const Index j = pp_cols[static_cast<std::size_t>(p)];
                    for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
                        RowLink& link = row_link[static_cast<std::size_t>(pc_row[k])];
                        ++link.count;
                        link.cols ^= j;
                    }
                }
            }
        }
        // And row-wise: row i's entries are row_col_pp/row_val_pp[pr_beg[i] ..
        // pr_end[i]).
        static thread_local std::vector<Index> tl_pp_row_end;
        auto& row_end_pp = tl_pp_row_end;
        const Index* pr_beg = nullptr;
        const Index* pr_end = nullptr;
        if (!columns_only) {
            row_start_pp.assign(dims + 1, 0);
            for (Index i = 0; i < dim_; ++i) {
                const auto is = static_cast<std::size_t>(i);
                row_start_pp[is + 1] = row_start_pp[is] + rcount[is];
            }
            pr_beg = row_start_pp.data();
            pr_end = row_start_pp.data() + 1;
            row_col_pp.resize(static_cast<std::size_t>(pp_nnz));
            row_val_pp.resize(static_cast<std::size_t>(pp_nnz));
            auto& fill = queue;  // the next free slot of each row, for now
            fill.assign(row_start_pp.begin(), row_start_pp.end() - 1);
            for (Index j = 0; j < dim_; ++j) {
                for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
                    const auto slot =
                        static_cast<std::size_t>(fill[static_cast<std::size_t>(pc_row[k])]++);
                    row_col_pp[slot] = j;
                    row_val_pp[slot] = pc_val[k];
                }
            }
        }
        lap(factor_profile_.build_seconds);

        // Column singletons: U row = the pivot row's other active entries.
        // Peeled first, that is the whole row but the pivot: a column c
        // pivoted before at row r' had its one active entry there, with this
        // row still active, so it has none here, and the skip below fires only
        // at c == j. In the kernel-local space the U row therefore stays in
        // the row-wise copy, for finishUStorage to take as it spreads U
        // (#580); the walk only lowers the column counts. After the row
        // singletons (setRowSingletonsFirst) the row may also hold entries of
        // their columns, which are L's, so its U row is copied out.
        const bool rows_first = row_singletons_first_;
        const bool u_in_place = kernel_local && !rows_first;
        auto peelColumns = [&]() -> bool {
            queue.clear();
            const Index scanned = columns_only ? num_pp_cols : dim_;
            for (Index p = 0; p < scanned; ++p) {
                const Index j = columns_only ? pp_cols[static_cast<std::size_t>(p)] : p;
                const auto js = static_cast<std::size_t>(j);
                if (pp_col_out[js] == 0 && ccount[js] == 1) {
                    queue.push_back(j);
                }
            }
            for (std::size_t q = 0; q < queue.size(); ++q) {
                if (q % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                const Index j = queue[q];
                const auto js = static_cast<std::size_t>(j);
                if (pp_col_out[js] != 0 || ccount[js] != 1) {
                    continue;
                }
                Index r = -1;
                Real v = 0.0;
                for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
                    const Index row = pc_row[k];
                    if (pp_row_out[static_cast<std::size_t>(row)] == 0) {
                        r = row;
                        v = pc_val[k];
                        break;
                    }
                }
                if (r < 0 || std::abs(v) <= kZeroTol) {
                    continue;  // left to the kernel, as the loop's scan skips it
                }
                const auto rs = static_cast<std::size_t>(r);
                if (u_in_place) {
                    // j's own count drops to 0, so it is not queued again, and
                    // nothing reads an out column's count. The step's U and L
                    // starts are all 0, set after the loop.
                    const Index* row_col = row_col_pp.data();
                    Index* cc = ccount.data();
                    for (Index s = pr_beg[rs]; s < pr_end[rs]; ++s) {
                        const Index c = row_col[s];
                        assert(c == j || pp_col_out[static_cast<std::size_t>(c)] == 0);
                        if (--cc[c] == 1) {
                            queue.push_back(c);
                        }
                    }
                    pp_u_nnz += pr_end[rs] - pr_beg[rs] - 1;
                    recordPivot(r, j, v);
                    continue;
                }
                for (Index s = pr_beg[rs]; s < pr_end[rs]; ++s) {
                    const Index c = row_col_pp[static_cast<std::size_t>(s)];
                    if (c == j || pp_col_out[static_cast<std::size_t>(c)] != 0) {
                        continue;
                    }
                    const Real uv = row_val_pp[static_cast<std::size_t>(s)];
                    u_rows.col.push_back(c);  // remapped to elimination order later
                    u_rows.val.push_back(uv);
                    max_u_entry_ = std::max(max_u_entry_, std::abs(uv));
                    if (--ccount[static_cast<std::size_t>(c)] == 1) {
                        queue.push_back(c);
                    }
                }
                endURow();
                eta_start_.push_back(static_cast<Index>(eta_index_.size()));
                recordPivot(r, j, v);
            }
            return true;
        };

        // Row singletons: L eta = the pivot column's other active entries.
        auto peelRows = [&]() -> bool {
            queue.clear();
            for (Index i = 0; i < dim_; ++i) {
                const auto is = static_cast<std::size_t>(i);
                if (pp_row_out[is] == 0 && rcount[is] == 1) {
                    queue.push_back(i);
                }
            }
            for (std::size_t q = 0; q < queue.size(); ++q) {
                if (q % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                const Index r = queue[q];
                const auto rs = static_cast<std::size_t>(r);
                if (pp_row_out[rs] != 0 || rcount[rs] != 1) {
                    continue;
                }
                Index j = -1;
                Real v = 0.0;
                for (Index s = pr_beg[rs]; s < pr_end[rs]; ++s) {
                    const Index c = row_col_pp[static_cast<std::size_t>(s)];
                    if (pp_col_out[static_cast<std::size_t>(c)] == 0) {
                        j = c;
                        v = row_val_pp[static_cast<std::size_t>(s)];
                        break;
                    }
                }
                if (j < 0 || std::abs(v) <= kZeroTol) {
                    continue;
                }
                for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
                    const Index row = pc_row[k];
                    if (row == r || pp_row_out[static_cast<std::size_t>(row)] != 0) {
                        continue;
                    }
                    eta_index_.push_back(row_to_orig[static_cast<std::size_t>(row)]);
                    eta_value_.push_back(pc_val[k] / v);
                    if (--rcount[static_cast<std::size_t>(row)] == 1) {
                        queue.push_back(row);
                    }
                }
                endURow();
                eta_start_.push_back(static_cast<Index>(eta_index_.size()));
                recordPivot(r, j, v);
            }
            return true;
        };

        // The same from row_link, with no row-wise copy (columns_only).
        auto peelRowsByLink = [&]() -> bool {
            RowLink* const link = row_link.data();
            uint8_t* const row_out = pp_row_out.data();
            uint8_t* const col_out = pp_col_out.data();
            // recordPivot's stores through locals, as the unit steps' are.
            Index* const rperm = row_perm_.data();
            Index* const cperm = col_perm_.data();
            Index* const rperm_inv = row_perm_inv_.data();
            Index* const cperm_inv = col_perm_inv_.data();
            Real* const diag = u_diag_.data();
            Real* const diag_inv = u_diag_inv_.data();
            // Each column goes into L once at most, and all the steps fit.
            eta_index_.resize(static_cast<std::size_t>(pp_nnz));
            eta_value_.resize(static_cast<std::size_t>(pp_nnz));
            eta_start_.resize(dims + 1);
            Index* const eta_row = eta_index_.data();
            Real* const eta_val = eta_value_.data();
            Index* const eta_end = eta_start_.data();
            Index eta_nnz = 0;
            Index step = prepass_steps_;
            Real max_u = max_u_entry_;
            queue.clear();
            for (Index i = 0; i < dim_; ++i) {
                const auto is = static_cast<std::size_t>(i);
                if (link[is].count == 1 && row_out[is] == 0) {
                    queue.push_back(i);
                }
            }
            for (std::size_t q = 0; q < queue.size(); ++q) {
                if (q % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                // A queued row's only column, while the row still has one.
                if (q + kPrefetchAhead < queue.size()) {
                    const RowLink& ahead = link[queue[q + kPrefetchAhead]];
                    if (ahead.count == 1) {
                        prefetchRead(pc_row + pc_beg[ahead.cols]);
                        prefetchRead(pc_val + pc_beg[ahead.cols]);
                    }
                    if (q + std::size_t{2} * kPrefetchAhead < queue.size()) {
                        prefetchRead(link + queue[q + std::size_t{2} * kPrefetchAhead]);
                    }
                }
                const Index r = queue[q];
                if (link[r].count != 1) {
                    continue;
                }
                const Index j = link[r].cols;
                const Index b = pc_beg[j];
                const Index e = pc_end[j];
                Index at = b;
                while (pc_row[at] != r) {
                    ++at;
                }
                const Real v = pc_val[at];
                if (std::abs(v) <= kZeroTol) {
                    continue;
                }
                for (Index k = b; k < e; ++k) {
                    const Index row = pc_row[k];
                    if (row == r || row_out[row] != 0) {
                        continue;
                    }
                    eta_row[eta_nnz] = row;
                    eta_val[eta_nnz] = pc_val[k] / v;
                    ++eta_nnz;
                    link[row].cols ^= j;
                    if (--link[row].count == 1) {
                        queue.push_back(row);
                    }
                }
                rperm[step] = r;
                cperm[step] = j;
                rperm_inv[r] = step;
                cperm_inv[j] = step;
                diag[step] = v;
                diag_inv[step] = 1.0 / v;
                max_u = std::max(max_u, std::abs(v));
                row_out[r] = uint8_t{1};
                col_out[j] = uint8_t{1};
                ++step;
                eta_end[step] = eta_nnz;
            }
            max_u_entry_ = max_u;
            eta_index_.resize(static_cast<std::size_t>(eta_nnz));
            eta_value_.resize(static_cast<std::size_t>(eta_nnz));
            eta_start_.resize(static_cast<std::size_t>(step) + 1);
            u_start_.resize(static_cast<std::size_t>(step) + 1, pp_u_base);
            prepass_steps_ = step;
            return true;
        };

        // columns_only: the entries the row singletons leave, row-wise, and
        // their counts per column, for peelColumns. Its steps' U rows are the
        // same as from the copy of every entry, which it skips the others of.
        // Often little is left of a large basis, so only its rows are set.
        auto copyActiveRows = [&] {
            row_start_pp.resize(dims);
            row_end_pp.resize(dims);
            Index total = 0;
            for (const bool counting : {true, false}) {
                if (!counting) {
                    row_col_pp.resize(static_cast<std::size_t>(total));
                    row_val_pp.resize(static_cast<std::size_t>(total));
                    total = 0;
                }
                for (Index p = 0; p < num_pp_cols; ++p) {
                    const Index j = pp_cols[static_cast<std::size_t>(p)];
                    if (pp_col_out[static_cast<std::size_t>(j)] != 0) {
                        continue;
                    }
                    Index count = 0;
                    for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
                        const auto row = static_cast<std::size_t>(pc_row[k]);
                        if (pp_row_out[row] != 0) {
                            continue;
                        }
                        ++count;
                        if (counting) {
                            row_end_pp[row] = -1;  // no slots yet
                            continue;
                        }
                        if (row_end_pp[row] < 0) {
                            row_start_pp[row] = total;
                            row_end_pp[row] = total;
                            total += row_link[row].count;
                        }
                        const auto slot = static_cast<std::size_t>(row_end_pp[row]++);
                        row_col_pp[slot] = j;
                        row_val_pp[slot] = pc_val[k];
                    }
                    if (counting) {
                        ccount[static_cast<std::size_t>(j)] = count;
                        total += count;
                    }
                }
            }
            pr_beg = row_start_pp.data();
            pr_end = row_end_pp.data();
        };

        // The steps so far have their U rows in the row-wise copy and no eta.
        auto endInPlaceSteps = [&] {
            pp_u_steps = prepass_steps_;
            u_start_.assign(static_cast<std::size_t>(prepass_steps_) + 1, 0);
            eta_start_.assign(static_cast<std::size_t>(prepass_steps_) + 1, 0);
        };

        Index row_steps = 0;
        if (columns_only) {
            // The unit steps' U rows, each its row's entries in the columns
            // of pp_cols: their lengths now, the entries in finishUStorage.
            u_start_.resize(static_cast<std::size_t>(unit_steps_) + 1);
            for (Index step = 0; step < unit_steps_; ++step) {
                pp_u_base += row_link[static_cast<std::size_t>(row_perm_[step])].count;
                u_start_[step + 1] = pp_u_base;
            }
            eta_start_.resize(static_cast<std::size_t>(unit_steps_) + 1, 0);
            if (!peelRowsByLink()) {
                return false;
            }
            row_steps = prepass_steps_ - unit_steps_;
            lap(factor_profile_.row_singleton_seconds);
            if (prepass_steps_ < dim_) {
                copyActiveRows();
            }
        } else if (rows_first) {
            const Index before = prepass_steps_;
            if (!peelRows()) {
                return false;
            }
            row_steps = prepass_steps_ - before;
            lap(factor_profile_.row_singleton_seconds);
        }
        if (!(columns_only && prepass_steps_ == dim_) && !peelColumns()) {
            return false;
        }
        if (u_in_place) {
            endInPlaceSteps();
        }
        lap(factor_profile_.col_singleton_seconds);
        if (!rows_first) {
            const Index before = prepass_steps_;
            if (!peelRows()) {
                return false;
            }
            row_steps = prepass_steps_ - before;
            lap(factor_profile_.row_singleton_seconds);
        }
        if (profiling) {
            factor_profile_.col_singleton_steps += prepass_steps_ - row_steps;
            factor_profile_.row_singleton_steps += row_steps;
        }
    }

    // Kernel-local index space (fast setup, #579). After the pre-pass the
    // kernel can be a few rows of a large basis (stocfor3: 18 of 16675), yet
    // every kernel structure below would be sized and walked to dim. Instead
    // the kernel's rows and columns are renumbered 0..kdim-1 in internal
    // order. The renumbering is monotone, so every walk and tie-break sees
    // the same order and the pivots do not change. Without a BTF
    // permutation row_to_orig and col_to_orig are the identity, so their
    // first kdim entries become the kernel's maps (local to internal =
    // original), and row_map the full row's local index. A kernel step's
    // U entries are emitted as original basis positions, as the pre-pass's
    // are, for finishUStorage's identity remap. dim_ itself stays the full
    // dim wherever its value is a decision: the large-dim pivot rule, the
    // steps and the remaining count. The compaction thresholds keep it too,
    // though compactions come at other times than in the full space (whose
    // peeled rows and columns take room there): a compaction keeps every
    // segment's live entries in order, so no pivot depends on its timing.
    Index kdim = dim_;
    if (kernel_local) {
        Index nr = 0;
        Index nc = 0;
        for (Index p = 0; prepass_steps_ < dim_ && p < dim_; ++p) {
            const auto ps = static_cast<std::size_t>(p);
            if (pp_row_out[ps] == 0) {
                row_map[ps] = nr;
                row_to_orig[static_cast<std::size_t>(nr++)] = p;
            }
            if (pp_col_out[ps] == 0) {
                col_to_orig[static_cast<std::size_t>(nc++)] = p;
            }
        }
        assert(nr == nc && nr == dim_ - prepass_steps_);
        kdim = nr;
    }
    kernel_dim_ = kdim;
    // A kernel column's index in u_rows (see above).
    auto uColumn = [&](Index c) {
        return kernel_local ? col_to_orig[static_cast<std::size_t>(c)] : c;
    };

    // The active submatrix (#864), stored as HiGHS's HFactor does: a column's
    // entries inline, row index and value, in a packed segment, and a row's
    // as column indices alone. Eliminating column by column then reads and
    // writes each touched column once, in order. The other end of an entry
    // is found by scanning a short segment: a pivot row entry's value in its
    // column, a removed entry's slot in its row.
    const auto kdim_s = static_cast<std::size_t>(kdim);
    // The pre-pass has summed it already; the fast setup reuses that sum.
    std::size_t basis_nnz_hint = fast_setup_ && prepass ? pp_basis_nnz : 0;
    for (Index j = 0; !(fast_setup_ && prepass) && j < dim_; ++j) {
        basis_nnz_hint += static_cast<std::size_t>(basisCol(j).size());
    }

    // The number of live entries, for the compaction decisions.
    Index alive_count = 0;

    // Row i's column indices sit in slots [start, end) of r_col, room for
    // cap, the newest last. A removed entry leaves a tombstone (kDeadCol)
    // until the segment is compacted, in order, and end drops past trailing
    // ones, so a nonempty row's last slot is live. A walk from end down to
    // start meets the live entries newest first: the walk orders fix the
    // pivot sequence (#532). Column j's entries sit in slots
    // [start, start + count) of c_row / c_val, the newest last, no
    // tombstones: a removal closes the gap, in order. The exception is a
    // linked column (linkColumn).
    const Index kDeadCol = kdim;
    static thread_local std::vector<KernelRow> tl_kernel_rows;
    static thread_local std::vector<KernelCol> tl_kernel_cols;
    tl_kernel_rows.assign(kdim_s, KernelRow{});
    tl_kernel_cols.assign(kdim_s, KernelCol{});
    KernelRow* const krow = tl_kernel_rows.data();
    KernelCol* const kcol = tl_kernel_cols.data();

    // The segments' storage. Only the slots below r_used / c_used are given
    // to a segment; none is read before it is written.
    static thread_local std::vector<Index> tl_r_col;
    static thread_local std::vector<Index> tl_r_slot;
    static thread_local std::vector<Index> tl_c_row;
    static thread_local std::vector<Real> tl_c_val;
    Index r_used = 0;
    Index c_used = 0;
    Index* r_col = tl_r_col.data();
    // Beside r_col, once has_links: an entry's slot in its column, counted
    // from the column's start. Set for the entries of linked columns only.
    Index* r_slot = nullptr;
    bool has_links = false;
    auto startLinks = [&] {
        has_links = true;
        tl_r_slot.resize(std::max(tl_r_slot.size(), tl_r_col.size()));
        r_slot = tl_r_slot.data();
    };
    Index* c_row = tl_c_row.data();
    Real* c_val = tl_c_val.data();
    auto growRowStorage = [&](Index slots) {
        const auto need = static_cast<std::size_t>(r_used) + static_cast<std::size_t>(slots);
        if (tl_r_col.size() < need) {
            tl_r_col.resize(std::max(need, 2 * tl_r_col.size()));
            r_col = tl_r_col.data();
        }
        if (has_links) {
            startLinks();
        }
    };
    auto growColStorage = [&](Index slots) {
        const auto need = static_cast<std::size_t>(c_used) + static_cast<std::size_t>(slots);
        if (tl_c_row.size() < need) {
            tl_c_row.resize(std::max(need, 2 * tl_c_row.size()));
            c_row = tl_c_row.data();
        }
        if (tl_c_val.size() < tl_c_row.size()) {
            tl_c_val.resize(tl_c_row.size());
            c_val = tl_c_val.data();
        }
    };

    static thread_local std::vector<uint8_t> tl_row_active;
    static thread_local std::vector<uint8_t> tl_col_active;
    tl_row_active.assign(kdim_s, uint8_t{1});
    tl_col_active.assign(kdim_s, uint8_t{1});
    uint8_t* const row_active = tl_row_active.data();
    uint8_t* const col_active = tl_col_active.data();

    // HFactor-style count buckets: intrusive lists keyed by count. The
    // columns' keep a bitmap of the nonempty ones (setSkipEmptyBuckets, #578),
    // so the general pivot search can jump to the next nonempty bucket
    // instead of testing each count up to kdim.
    const bool skip_empty = skip_empty_buckets_;
    static thread_local CountBuckets tl_row_buckets;
    static thread_local CountBuckets tl_col_buckets;
    auto& row_buckets = tl_row_buckets;
    auto& col_buckets = tl_col_buckets;
    row_buckets.reset(kdim, false);
    col_buckets.reset(kdim, skip_empty);

    // Populate from matrix columns using BTF-reordered indices.
    // Internal column j corresponds to basis_cols[col_order[j]].
    // Internal row index = row_map[original_row].
    // After the pre-pass, only the kernel's entries, from its compact copy
    // (already filtered), in the same order; in kernel-local indices with
    // the fast setup. Each segment gets as much spare room as entries, for
    // the fill-in; a peeled row or column takes no entries: no room.
    auto closeColumn = [&](Index j, Index count) {
        KernelCol& col = kcol[j];
        col.start = c_used;
        col.count = count;
        col.cap = 2 * count + 4;
        c_used += col.cap;
        alive_count += count;
    };
    for (Index jl = 0; kernel_local && jl < kdim; ++jl) {
        const Index j = col_to_orig[static_cast<std::size_t>(jl)];
        growColStorage(2 * (pc_end[j] - pc_beg[j]) + 4);
        Index w = c_used;
        for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
            const auto row = static_cast<std::size_t>(pc_row[k]);
            if (pp_row_out[row] != 0) {
                continue;
            }
            const Index rl = row_map[row];
            c_row[w] = rl;
            c_val[w++] = pc_val[k];
            ++krow[rl].count;
        }
        closeColumn(jl, w - c_used);
    }
    for (Index j = 0; prepass && !kernel_local && j < dim_; ++j) {
        if (pp_col_out[static_cast<std::size_t>(j)] != 0) {
            continue;
        }
        growColStorage(2 * (pc_end[j] - pc_beg[j]) + 4);
        Index w = c_used;
        for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
            const Index row = pc_row[k];
            if (pp_row_out[static_cast<std::size_t>(row)] != 0) {
                continue;
            }
            c_row[w] = row;
            c_val[w++] = pc_val[k];
            ++krow[row].count;
        }
        closeColumn(j, w - c_used);
    }
    for (Index j = 0; !prepass && j < dim_; ++j) {
        if (j % 256 == 0 && deadline.passed()) {
            return false;
        }
        auto colview = basisCol(col_order[j]);
        growColStorage(2 * static_cast<Index>(colview.size()) + 4);
        Index w = c_used;
        for (Index k = 0; k < colview.size(); ++k) {
            const Index orig_row = colview.indices[k];
            const Real val = colview.values[k];
            // Rows outside the basis dimension are skipped.
            if (std::abs(val) < kZeroTol || orig_row >= dim_) {
                continue;
            }
            const Index row = row_map[static_cast<std::size_t>(orig_row)];
            c_row[w] = row;
            c_val[w++] = val;
            ++krow[row].count;
        }
        closeColumn(j, w - c_used);
    }
    // The singleton prefix: the steps before the first general pivot search,
    // without a pre-pass to take them. Every column starts out linked: each
    // step pivots on a singleton and takes its row out of the other columns,
    // and finding the entries by a scan is quadratic on a slack-heavy basis
    // with a dense column.
    bool singleton_prefix = !prepass;
    // A column much longer than the average starts out linked as well, and
    // stays so after the prefix: here a link costs O(1) an entry.
    const long long mean_count = alive_count / std::max<Index>(kdim, 1);
    auto isLong = [&](Index count) {
        return count > kLinkMinCount && count > kLinkMeanFactor * mean_count;
    };
    // The row segments, filled column by column, oldest entry first.
    {
        // A kernel-local kernel has no peeled rows or columns.
        const bool peeled = prepass && !kernel_local;
        for (Index i = 0; i < kdim; ++i) {
            KernelRow& row = krow[i];
            row.start = r_used;
            row.end = r_used;
            const bool out = peeled && pp_row_out[static_cast<std::size_t>(i)] != 0;
            row.cap = out ? 0 : 2 * row.count + 4;
            r_used += row.cap;
        }
        growRowStorage(0);
        for (Index j = 0; j < kdim; ++j) {
            KernelCol& col = kcol[j];
            const bool link = singleton_prefix || isLong(col.count);
            if (link && !has_links) {
                startLinks();
            }
            for (Index k = 0; k < col.count; ++k) {
                const Index at = krow[c_row[col.start + k]].end++;
                r_col[at] = j;
                if (link) {
                    r_slot[at] = k;
                }
            }
            if (link) {
                col.used = col.count;
                col.waste = kColLinked;
            }
        }
    }
    // A long column that the steps pass through for an entry or two, such as a
    // dense one beside a chain of rows, is linked: each of its entries keeps
    // its slot in r_slot, beside its row's r_col, so a step meets only the
    // entries it changes, and a removal leaves a tombstone (row -1).
    auto linkColumn = [&](Index c) {
        if (!has_links) {
            startLinks();
        }
        KernelCol& col = kcol[c];
        for (Index k = 0; k < col.count; ++k) {
            Index at = krow[c_row[col.start + k]].start;
            while (r_col[at] != c) {
                ++at;
            }
            r_slot[at] = k;
        }
        col.used = col.count;
        col.waste = kColLinked;
    };
    // Close a linked column's gaps, in order, and let go of the links.
    auto unlinkColumn = [&](Index c) {
        KernelCol& col = kcol[c];
        if (col.waste != kColLinked) {
            return;
        }
        col.waste = 0;
        if (col.used == col.count) {
            return;
        }
        Index w = col.start;
        for (Index s = col.start; s < col.start + col.used; ++s) {
            if (c_row[s] >= 0) {
                c_row[w] = c_row[s];
                c_val[w++] = c_val[s];
            }
        }
        assert(w == col.start + col.count);
    };
    auto endSingletonPrefix = [&] {
        singleton_prefix = false;
        has_links = false;
        for (Index j = 0; j < kdim; ++j) {
            if (isLong(kcol[j].count)) {
                has_links = true;
            } else {
                unlinkColumn(j);
            }
        }
    };
    // The slots a column takes when it moves: a linked one keeps its links,
    // and so its tombstones, unless they are too many.
    auto slotsToMove = [&](Index c) -> Index {
        KernelCol& col = kcol[c];
        if (col.waste == kColLinked && col.used - col.count > col.count / 4) {
            unlinkColumn(c);
        }
        return col.waste == kColLinked ? col.used : col.count;
    };

    // --- Block-wise elimination setup ---
    // Under the BTF permutation the basis is block *lower* triangular: an entry
    // at (row position p, column position q) exists only when block(p) >=
    // block(q), because every directed edge of the matched graph runs forward in
    // the topological order the blocks were numbered in. Consequently the pivot
    // row of a step in block b has active entries only in block b's columns, so
    // eliminating block b creates no fill in any other diagonal block and the
    // blocks can be factorized independently (U comes out block diagonal, L
    // block lower triangular -- exactly the block back-substitution structure).
    //
    // We enforce that by only ever exposing the current block's rows and columns
    // to the Markowitz search: rows/columns of later blocks are held inactive,
    // which keeps them out of the count buckets while the eliminations still
    // maintain their counts, and they are admitted when their block starts.
    //
    // Caveat, and why this is opt-in (setBtfBlockElimination, default off):
    // the strictly-lower off-diagonal blocks are still eliminated into L, where
    // they become A_{b'b} * U_b^{-1}. That densening is inherent to holding a
    // single monolithic L*U -- avoiding it means leaving the off-diagonal blocks
    // alone and doing block forward/back substitution in FTRAN/BTRAN, i.e. a new
    // solve engine, not a change to pivot selection. Confining the pivot search
    // without that gives up global Markowitz freedom over the off-diagonal
    // region and buys only a cheaper search: measured on the Netlib bases that
    // reach kBtfMinDim it costs 0.7-14% more L+U nonzeros, which is per-iteration
    // solve cost. See issue #179.
    Index btf_block = 0;
    Index block_end = use_btf ? btf_block_start[1] : kdim;

    auto activateBlockRange = [&](Index from, Index to) {
        for (Index p = from; p < to; ++p) {
            row_active[p] = uint8_t{1};
            col_active[p] = uint8_t{1};
            row_buckets.add(krow[p].count, p);
            col_buckets.add(kcol[p].count, p);
        }
    };

    if (use_btf) {
        for (Index p = block_end; p < dim_; ++p) {
            row_active[p] = uint8_t{0};
            col_active[p] = uint8_t{0};
        }
    }
    activateBlockRange(0, block_end);
    if (prepass && !kernel_local) {
        // The peeled rows and columns are eliminated: inactive, count 0.
        for (Index p = 0; p < dim_; ++p) {
            const auto ps = static_cast<std::size_t>(p);
            if (pp_row_out[ps] != 0) {
                row_active[p] = uint8_t{0};
            }
            if (pp_col_out[ps] != 0) {
                col_active[p] = uint8_t{0};
            }
        }
    }

    // The largest |a| of a column's entries in active rows, 0 if there is none,
    // and the row of the newest entry of that size.
    auto walkColMax = [&](Index c) -> std::pair<Real, Index> {
        const KernelCol& col = kcol[c];
        Real max_abs = 0.0;
        Index max_row = -1;
        const Index slots = col.waste == kColLinked ? col.used : col.count;
        for (Index s = col.start; s < col.start + slots; ++s) {
            const Index i = c_row[s];
            if (i < 0 || row_active[i] == 0) {
                continue;
            }
            const Real absval = std::abs(c_val[s]);
            if (absval >= max_abs) {  // skips a NaN
                max_abs = absval;
                max_row = i;
            }
        }
        return {max_abs, max_row};
    };
    // A column's largest |a| among its entries in active rows, 0 if there is
    // none. Each step rescans the heads of the low-count buckets, mostly
    // columns the last step left alone, so it is kept (#531): the elimination
    // of a column sets it as it goes, and whatever else may change it marks
    // it stale (negative). Every live entry's row is active, except the rows
    // of later BTF blocks.
    auto colMax = [&](Index c) -> Real {
        KernelCol& col = kcol[c];
        if (col.max_abs < 0.0) {
            if (col.waste == kColLinked && col.used / 2 > col.count) {
                unlinkColumn(c);  // mostly tombstones
            }
            std::tie(col.max_abs, col.max_row) = walkColMax(c);
        }
        assert(walkColMax(c).first == col.max_abs);
        assert(col.max_row < 0 || walkColMax(c).second == col.max_row);
        return col.max_abs;
    };
    // The row of the newest entry of that size, after colMax(c) > 0, in a
    // column that is not linked.
    auto colMaxRow = [&](Index c) -> Index {
        KernelCol& col = kcol[c];
        if (col.max_row < 0) {
            Index s = col.start + col.count - 1;
            while (std::abs(c_val[s]) != col.max_abs || row_active[c_row[s]] == 0) {
                --s;
            }
            assert(s >= col.start);
            col.max_row = c_row[s];
        }
        return col.max_row;
    };
    // The slot of a live entry in its column, which is not linked.
    auto slotInCol = [&](Index row, Index c) -> Index {
        assert(kcol[c].waste != kColLinked);
        Index s = kcol[c].start;
        while (c_row[s] != row) {
            ++s;
        }
        assert(s < kcol[c].start + kcol[c].count);
        return s;
    };
    // Link a long column once the entries its passes met in vain outnumber
    // eight passes and about what linking it costs.
    Index cur_step = prepass_steps_;
    auto addWaste = [&](Index c, long long vain) {
        KernelCol& col = kcol[c];
        if (col.count <= kLinkMinCount || vain <= 0) {
            return;
        }
        col.waste = static_cast<Index>(std::min<long long>(col.waste + vain, kMaxWaste));
        if (col.waste / 8 <= col.count) {
            return;
        }
        // Linking scans the column's rows: estimated at the mean length.
        const long long rows_left = std::max<Index>(dim_ - cur_step, 1);
        const long long cost = static_cast<long long>(alive_count) * col.count / rows_left;
        if (col.waste == kMaxWaste || col.waste > cost) {
            linkColumn(c);
        }
    };
    // The same for the entry in this slot of the row, in any column.
    auto slotFromRow = [&](Index row, Index row_slot) -> Index {
        const Index c = r_col[row_slot];
        if (kcol[c].waste == kColLinked) {
            return kcol[c].start + r_slot[row_slot];
        }
        const Index slot = slotInCol(row, c);
        addWaste(c, slot - kcol[c].start);
        return slot;
    };

    // Column c's entry of this size in this row goes or shrinks: the kept
    // largest is stale, unless it is known to be another row's.
    auto shrinkInCol = [&](Index row, Index c, Real old_abs) {
        KernelCol& col = kcol[c];
        if (!(old_abs < col.max_abs) && (col.max_row < 0 || col.max_row == row)) {
            col.max_abs = kColMaxStale;
        }
    };

    // Take a live entry out of its row: a tombstone.
    auto dropFromRow = [&](Index row, Index c) {
        KernelRow& seg = krow[row];
        Index s = seg.start;
        while (r_col[s] != c) {
            ++s;
        }
        assert(s < seg.end);
        r_col[s] = kDeadCol;
        while (seg.end > seg.start && r_col[seg.end - 1] == kDeadCol) {
            --seg.end;
        }
        --seg.count;
    };

    // Lay every row segment out again, live entries only and in order, each
    // with as much spare room as entries. Run when the segments moved to the
    // end of the storage have left too much of it unused.
    static thread_local std::vector<Index> tl_r_col_new;
    static thread_local std::vector<Index> tl_r_slot_new;
    auto compactAllRows = [&]() {
        std::size_t need = 0;
        for (Index i = 0; i < kdim; ++i) {
            need += 2 * static_cast<std::size_t>(krow[i].count) + 4;
        }
        tl_r_col_new.resize(std::max(need, tl_r_col.size()));
        Index* const to = tl_r_col_new.data();
        if (has_links) {
            tl_r_slot_new.resize(std::max(tl_r_slot.size(), tl_r_col_new.size()));
        }
        Index* const slot_to = tl_r_slot_new.data();
        Index next = 0;
        for (Index i = 0; i < kdim; ++i) {
            KernelRow& seg = krow[i];
            Index w = next;
            for (Index s = seg.start; s < seg.end; ++s) {
                if (r_col[s] != kDeadCol) {
                    if (has_links) {
                        slot_to[w] = r_slot[s];
                    }
                    to[w++] = r_col[s];
                }
            }
            seg.start = next;
            seg.end = w;
            seg.cap = 2 * (w - next) + 4;
            next += seg.cap;
        }
        tl_r_col.swap(tl_r_col_new);
        r_col = tl_r_col.data();
        if (has_links) {
            tl_r_slot.swap(tl_r_slot_new);
            r_slot = tl_r_slot.data();
        }
        r_used = next;
    };

    // Make room for one more slot at the end of row's segment. Tombstones are
    // dropped first, in order; a segment with none moves to the end of the
    // storage with twice the room.
    auto rowMakeRoom = [&](Index row) {
        KernelRow& seg = krow[row];
        Index w = seg.start;
        for (Index s = seg.start; s < seg.end; ++s) {
            if (r_col[s] != kDeadCol) {
                if (has_links) {
                    r_slot[w] = r_slot[s];
                }
                r_col[w++] = r_col[s];
            }
        }
        seg.end = w;
        if (w < seg.start + seg.cap) {
            return;
        }
        // A fresh layout takes about 2 * alive + 4 * dim slots; lay it out
        // again once the storage is half as large again.
        if (static_cast<long long>(r_used) >
            3LL * (static_cast<long long>(alive_count) + 2LL * dim_)) {
            compactAllRows();
            return;
        }
        const Index live = seg.end - seg.start;
        const Index new_cap = 2 * live + 4;
        growRowStorage(new_cap);
        std::copy_n(r_col + seg.start, live, r_col + r_used);
        if (has_links) {
            std::copy_n(r_slot + seg.start, live, r_slot + r_used);
        }
        seg.start = r_used;
        seg.end = r_used + live;
        seg.cap = new_cap;
        r_used += new_cap;
    };

    // The same two for the column segments.
    static thread_local std::vector<Index> tl_c_row_new;
    static thread_local std::vector<Real> tl_c_val_new;
    auto compactAllCols = [&]() {
        std::size_t need = 0;
        for (Index j = 0; j < kdim; ++j) {
            need += static_cast<std::size_t>(slotsToMove(j)) +
                    static_cast<std::size_t>(kcol[j].count) + 4;
        }
        tl_c_row_new.resize(std::max(need, tl_c_row.size()));
        tl_c_val_new.resize(tl_c_row_new.size());
        Index next = 0;
        for (Index j = 0; j < kdim; ++j) {
            KernelCol& col = kcol[j];
            const Index slots = slotsToMove(j);
            std::copy_n(c_row + col.start, slots, tl_c_row_new.data() + next);
            std::copy_n(c_val + col.start, slots, tl_c_val_new.data() + next);
            col.start = next;
            col.cap = slots + col.count + 4;
            next += col.cap;
        }
        tl_c_row.swap(tl_c_row_new);
        tl_c_val.swap(tl_c_val_new);
        c_row = tl_c_row.data();
        c_val = tl_c_val.data();
        c_used = next;
    };
    auto colMakeRoom = [&](Index c) {
        if (static_cast<long long>(c_used) >
            3LL * (static_cast<long long>(alive_count) + 2LL * dim_)) {
            compactAllCols();
            return;
        }
        KernelCol& col = kcol[c];
        const Index slots = slotsToMove(c);
        if (slots < col.cap) {
            return;  // closing the gaps made room, a fifth of the segment
        }
        const Index new_cap = slots + col.count + 4;
        growColStorage(new_cap);
        std::copy_n(c_row + col.start, slots, c_row + c_used);
        std::copy_n(c_val + col.start, slots, c_val + c_used);
        col.start = c_used;
        col.cap = new_cap;
        c_used += new_cap;
    };

    // Work vectors reused across reinversions to reduce allocator traffic.
    static thread_local std::vector<KernelRowUpdate> tl_row_update;
    tl_row_update.assign(kdim_s, KernelRowUpdate{});
    KernelRowUpdate* const row_update = tl_row_update.data();
    uint64_t col_eliminations = 0;
    // The rows a step updates, in the pivot column's order, newest first.
    static thread_local std::vector<KernelUpdatedRow> tl_rows_to_update;
    auto& rows_to_update = tl_rows_to_update;
    // The pivot row's other columns, newest first.
    static thread_local std::vector<Index> tl_pivot_row_cols;
    auto& pivot_row_cols = tl_pivot_row_cols;
    // The slots the step needs in its linked columns, as r_slot has them: per
    // column, the pivot row's and then each updated row's, in
    // rows_to_update's order, -1 where a row has no entry. link_at[c] is where
    // column c's begin until it is eliminated, or -1.
    static thread_local std::vector<Index> tl_step_slots;
    auto& step_slots = tl_step_slots;
    static thread_local std::vector<Index> tl_link_at;
    tl_link_at.assign(kdim_s + 1, -1);  // kDeadCol's too
    Index* const link_at = tl_link_at.data();
    auto gatherStepSlots = [&](Index pivot_row, Index pivot_col) {
        step_slots.clear();
        const std::size_t per_col = rows_to_update.size() + 1;
        for (Index s = krow[pivot_row].start; s < krow[pivot_row].end; ++s) {
            const Index c = r_col[s];
            if (c != kDeadCol && c != pivot_col && kcol[c].waste == kColLinked) {
                link_at[c] = static_cast<Index>(step_slots.size());
                step_slots.resize(step_slots.size() + per_col, -1);
                step_slots[static_cast<std::size_t>(link_at[c])] = r_slot[s];
            }
        }
        if (step_slots.empty()) {
            return;
        }
        for (std::size_t k = 0; k < rows_to_update.size(); ++k) {
            const KernelRow& seg = krow[rows_to_update[k].row];
            for (Index s = seg.start; s < seg.end; ++s) {
                if (link_at[r_col[s]] >= 0) {
                    step_slots[static_cast<std::size_t>(link_at[r_col[s]]) + 1 + k] = r_slot[s];
                }
            }
        }
    };

    // Append column c's fill-ins, -multiplier * u for each updated row that
    // had no entry in it (last_col is not stamp), in rows_to_update's order.
    // max_abs and max_row follow the largest |a|, the newest of a tie.
    auto appendFills = [&] [[gnu::always_inline]] (Index c, Real u, uint64_t stamp, Real& max_abs,
                                                   Index& max_row) {
        KernelCol& col = kcol[c];
        bool linked = false;
        Index len = 0;
        Index holes = 0;
        auto readEnd = [&] {
            linked = col.waste == kColLinked;
            len = linked ? col.used : col.count;
            holes = len - col.count;
        };
        readEnd();
        for (const KernelUpdatedRow& t : rows_to_update) {
            if (row_update[t.row].last_col == stamp) {
                continue;
            }
            const Real fill = -(t.mult * u);
            if (!(std::abs(fill) >= kZeroTol)) {
                continue;
            }
            if (len == col.cap) {
                col.count = len - holes;
                col.used = len;
                colMakeRoom(c);
                readEnd();
            }
            c_row[col.start + len] = t.row;
            c_val[col.start + len] = fill;
            max_row = std::abs(fill) >= max_abs ? t.row : max_row;
            max_abs = std::max(max_abs, std::abs(fill));
            KernelRow& seg = krow[t.row];
            if (seg.end == seg.start + seg.cap) {
                rowMakeRoom(t.row);
            }
            if (linked) {
                r_slot[seg.end] = len;
            }
            r_col[seg.end++] = c;
            ++seg.count;
            ++len;
        }
        col.count = len - holes;
        col.used = len;
    };

    // eliminateColumn for a linked column, whose slots for the step start at
    // slots: the same result from the step's own entries alone.
    auto eliminateLinked = [&](Index pivot_row, const Index* slots, Index c) -> Real {
        KernelCol& col = kcol[c];
        const Index old_count = col.count;
        Index* const row = c_row + col.start;
        Real* const val = c_val + col.start;
        const Real u = val[*slots];
        row[*slots] = -1;
        --col.count;
        // The entries the step leaves alone are at most the kept largest, so
        // it, or a larger one, holds if the step makes such an entry, even if
        // the one it named goes or shrinks.
        const bool known = col.max_abs >= 0.0;
        bool lost = false;
        bool held = false;
        auto shrinks = [&](Index r, Real old_abs) {
            lost |= !(old_abs < col.max_abs) && (col.max_row < 0 || col.max_row == r);
        };
        shrinks(pivot_row, std::abs(u));
        const uint64_t stamp = ++col_eliminations;
        for (const KernelUpdatedRow& t : rows_to_update) {
            const Index k = *++slots;
            if (k < 0) {
                continue;
            }
            row_update[t.row].last_col = stamp;
            const Real old_abs = std::abs(val[k]);
            const Real v = val[k] - noContract(t.mult * u);
            const Real absval = std::abs(v);
            if (absval < kZeroTol) {
                dropFromRow(t.row, c);
                row[k] = -1;
                --col.count;
                shrinks(t.row, old_abs);
                continue;
            }
            val[k] = v;
            if (known && absval >= col.max_abs) {
                // Of a tie with another row, the newest entry is not known.
                if (absval > col.max_abs) {
                    col.max_row = t.row;
                } else if (col.max_row != t.row) {
                    col.max_row = -1;
                }
                col.max_abs = absval;
                held = true;
            } else {
                shrinks(t.row, old_abs);
            }
        }
        while (col.used > 0 && row[col.used - 1] < 0) {
            --col.used;
        }
        if (!rows_to_update.empty()) {
            Real fill_max = 0.0;
            Index fill_row = -1;
            appendFills(c, u, stamp, fill_max, fill_row);
            if (known && fill_row >= 0 && fill_max >= col.max_abs) {
                col.max_abs = fill_max;
                col.max_row = fill_row;
                held = true;
            }
        }
        // Under BTF an entry may be in a row that is not active yet.
        if ((lost && !held) || (use_btf && !rows_to_update.empty())) {
            col.max_abs = kColMaxStale;
        }
        alive_count += col.count - old_count;
        if (col_active[c] != 0) {
            col_buckets.move(old_count, col.count, c);
        }
        return u;
    };

    // Eliminate the pivot from column c of the pivot row: take the pivot row's
    // entry u, returned, out of it, subtract u times each updated row's
    // multiplier, drop what cancels and append the fill-ins, in
    // rows_to_update's order. The column's elimination meets every entry, so
    // it also finds the new largest one. A row's fill-ins go to its segment
    // as the columns are eliminated, in the pivot row's order.
    auto eliminateColumn = [&](Index pivot_row, Index c) -> Real {
        KernelCol& col = kcol[c];
        const Index old_count = col.count;
        const Index at = slotInCol(pivot_row, c) - col.start;
        Index* const row = c_row + col.start;
        Real* const val = c_val + col.start;
        const Real u = val[at];
        Index len = old_count - 1;
        if (rows_to_update.empty()) {
            std::copy(row + at + 1, row + old_count, row + at);
            std::copy(val + at + 1, val + old_count, val + at);
            col.count = len;
            shrinkInCol(pivot_row, c, std::abs(u));
        } else {
            const uint64_t stamp = ++col_eliminations;
            Real max_abs = 0.0;
            bool cancelled = false;
            auto subtract = [&] [[gnu::always_inline]] (Index from, Index to) {
                const Index r = row[from];
                KernelRowUpdate& upd = row_update[r];
                // A row the step leaves alone has multiplier 0.
                const Real v = val[from] - noContract(upd.mult * u);
                const Real absval = std::abs(v);
                upd.last_col = stamp;
                row[to] = r;
                val[to] = v;
                max_abs = std::max(max_abs, absval);
                cancelled |= absval < kZeroTol;
            };
            for (Index k = 0; k < at; ++k) {
                subtract(k, k);
            }
            for (Index k = at; k < len; ++k) {
                subtract(k + 1, k);
            }
            if (cancelled) {
                Index w = 0;
                max_abs = 0.0;
                for (Index k = 0; k < len; ++k) {
                    const Real absval = std::abs(val[k]);
                    if (absval < kZeroTol) {
                        dropFromRow(row[k], c);
                        continue;
                    }
                    row[w] = row[k];
                    val[w++] = val[k];
                    max_abs = std::max(max_abs, absval);
                }
                len = w;
            }
            col.count = len;
            Index max_row = -1;
            appendFills(c, u, stamp, max_abs, max_row);
            len = col.count;
            // Under BTF an entry may be in a row that is not active yet.
            col.max_abs = use_btf ? kColMaxStale : max_abs;
            col.max_row = max_row;
        }
        alive_count += len - old_count;
        if (col_active[c] != 0) {
            col_buckets.move(old_count, len, c);
        }
        addWaste(c, old_count - 4 * (static_cast<long long>(rows_to_update.size()) + 1));
        return u;
    };

    // The dense tail (setDenseSwitchDensity, opt-in): once the active
    // submatrix is dense enough, the sparse steps spend their time on slot
    // scans, column-max upkeep and fill bookkeeping for a block that is
    // nearly full: on pilot87 the eliminations from 50% density on, ~210 of
    // ~2030, took over half of each factorization (#551). Past the switch the
    // rest is eliminated as one dense column-major block, right-looking with
    // partial pivoting, the columns in increasing count order. Each step
    // emits its U row, L eta and permutation entries as a sparse step does,
    // so all that follows the elimination loop is unchanged. An entry below
    // kZeroTol counts as zero, as the sparse steps drop one. The pivot rule
    // differs from Markowitz's, so the factors do too. Not under BTF
    // block-wise elimination, whose later blocks' rows are inactive.
    const bool dense_tail = dense_switch_density_ > 0.0 && !use_btf;
    static constexpr Index kDenseTailMaxDim = 2048;  // a 32 MB block
    static thread_local std::vector<Real> tl_dense;
    static thread_local std::vector<Index> tl_dense_rows;
    static thread_local std::vector<Index> tl_dense_cols;
    static thread_local std::vector<Index> tl_dense_row_local;
    dense_tail_steps_ = 0;
    // The entries the eliminations touch, for the work trigger
    // (setWorkRefactorRatio): each updated row's segment and the pivot row.
    uint64_t schur_ops = 0;
    auto finishDense = [&](Index step0) -> bool {
        for (Index j = 0; has_links && j < kdim; ++j) {
            unlinkColumn(j);
        }
        dense_tail_steps_ = dim_ - step0;
        const auto n = static_cast<std::size_t>(dim_ - step0);
        // Right-looking LU of an n x n block: ~n^3 / 3 multiply-adds.
        schur_ops += static_cast<uint64_t>(n) * n * n / 3 + static_cast<uint64_t>(n) * n;
        auto& rows = tl_dense_rows;
        auto& cols = tl_dense_cols;
        auto& row_local = tl_dense_row_local;
        auto& a = tl_dense;
        rows.clear();
        cols.clear();
        for (Index i = 0; i < kdim; ++i) {
            if (row_active[i] != 0) {
                rows.push_back(i);
            }
            if (col_active[i] != 0) {
                cols.push_back(i);
            }
        }
        assert(rows.size() == n && cols.size() == n);
        // Sparser columns first, ties by index: less fill in the tail.
        std::stable_sort(cols.begin(), cols.end(),
                         [&](Index x, Index y) { return kcol[x].count < kcol[y].count; });
        row_local.assign(kdim_s, -1);
        for (std::size_t k = 0; k < n; ++k) {
            row_local[static_cast<std::size_t>(rows[k])] = static_cast<Index>(k);
        }
        // a(i, j) is a[j * n + i].
        a.assign(n * n, 0.0);
        for (std::size_t lj = 0; lj < n; ++lj) {
            const KernelCol& col = kcol[cols[lj]];
            for (Index s = col.start; s < col.start + col.count; ++s) {
                const Index li = row_local[static_cast<std::size_t>(c_row[s])];
                assert(li >= 0);
                a[lj * n + static_cast<std::size_t>(li)] = c_val[s];
            }
        }
        for (std::size_t k = 0; k < n; ++k) {
            if (poll.passed(static_cast<long long>((n - k) * (n - k)))) {
                return false;
            }
            Real* ak = a.data() + k * n;  // column k
            std::size_t p = k;
            Real pmax = std::abs(ak[k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const Real v = std::abs(ak[i]);
                if (v > pmax) {
                    pmax = v;
                    p = i;
                }
            }
            if (pmax < kZeroTol) {
                throw std::runtime_error("SparseLU::factorize: singular basis matrix");
            }
            if (p != k) {
                for (std::size_t j = k; j < n; ++j) {
                    std::swap(a[j * n + k], a[j * n + p]);
                }
                std::swap(rows[k], rows[p]);
            }
            const Index step = step0 + static_cast<Index>(k);
            const Real pivot_val = ak[k];
            const Index orig_pivot_row = row_to_orig[static_cast<std::size_t>(rows[k])];
            const Index orig_pivot_col = col_to_orig[static_cast<std::size_t>(cols[k])];
            row_perm_[step] = orig_pivot_row;
            col_perm_[step] = orig_pivot_col;
            row_perm_inv_[orig_pivot_row] = step;
            col_perm_inv_[orig_pivot_col] = step;
            for (std::size_t j = k + 1; j < n; ++j) {
                Real& v = a[j * n + k];
                if (std::abs(v) < kZeroTol) {
                    v = 0.0;
                    continue;
                }
                u_rows.col.push_back(uColumn(cols[j]));  // remapped to elimination order later
                u_rows.val.push_back(v);
                max_u_entry_ = std::max(max_u_entry_, std::abs(v));
            }
            u_diag_[step] = pivot_val;
            u_diag_inv_[step] = 1.0 / pivot_val;
            max_u_entry_ = std::max(max_u_entry_, std::abs(pivot_val));
            endURow();
            for (std::size_t i = k + 1; i < n; ++i) {
                Real& m = ak[i];
                if (std::abs(m) < kZeroTol) {
                    m = 0.0;
                    continue;
                }
                m /= pivot_val;
                eta_index_.push_back(row_to_orig[static_cast<std::size_t>(rows[i])]);
                eta_value_.push_back(m);
            }
            eta_start_.push_back(static_cast<Index>(eta_index_.size()));
            const std::span<const Real> mults(ak + k + 1, n - k - 1);
            for (std::size_t j = k + 1; j < n; ++j) {
                const Real u = a[j * n + k];
                if (u != 0.0) {
                    denseAxpySubtract(std::span<Real>(a.data() + j * n + k + 1, n - k - 1),
                                      mults.data(), u);
                }
            }
        }
        return true;
    };

    lap(factor_profile_.build_seconds);
    // The profile bin of the open run of elimination steps (nullptr when none
    // is open). A run is closed only when a step takes another kind of pivot,
    // so a long run of singletons reads the clock once, not once per step.
    double* step_bin = nullptr;
    auto enterBin = [&](double& bin) {
        if (step_bin != &bin) {
            if (step_bin != nullptr) {
                lap(*step_bin);
            }
            step_bin = &bin;
        }
    };
    // A step counts kPollStepWork plus the entries the last one's updated
    // rows hold (schur_ops), which its L eta and row drops walk.
    uint64_t schur_polled = schur_ops;
    for (Index step = prepass_steps_; step < dim_; ++step) {
        if (poll.passed(kPollStepWork + static_cast<long long>(schur_ops - schur_polled))) {
            return false;
        }
        schur_polled = schur_ops;
        cur_step = step;
        // Advance to the next BTF diagonal block once the current one is fully
        // eliminated. Block b spans exactly the elimination steps
        // [btf_block_start[b], btf_block_start[b+1]) because every step consumes
        // one row and one column of the active block.
        while (use_btf && step == block_end && btf_block + 1 < num_blocks) {
            ++btf_block;
            const Index next_end = btf_block_start[static_cast<std::size_t>(btf_block + 1)];
            // The block's rows become active: a column with an entry in one
            // of them may have a new largest admissible entry.
            for (Index p = block_end; p < next_end; ++p) {
                for (Index s = krow[p].start; s < krow[p].end; ++s) {
                    if (r_col[s] != kDeadCol) {
                        kcol[r_col[s]].max_abs = kColMaxStale;
                    }
                }
            }
            activateBlockRange(block_end, next_end);
            block_end = next_end;
        }

        if (dense_tail) {
            const Index rem = dim_ - step;
            if (rem <= kDenseTailMaxDim &&
                static_cast<Real>(alive_count) >=
                    dense_switch_density_ * static_cast<Real>(rem) * static_cast<Real>(rem)) {
                if (step_bin != nullptr) {
                    lap(*step_bin);
                    step_bin = nullptr;
                }
                const bool finished = finishDense(step);
                lap(factor_profile_.dense_tail_seconds);
                if (!finished) {
                    return false;
                }
                if (profiling) {
                    factor_profile_.dense_tail_steps += dim_ - step;
                }
                break;
            }
        }

        // ---- Markowitz pivot selection ----
        // Find pivot minimizing (row_nnz - 1) * (col_nnz - 1)
        // among entries with |a_ij| >= kPivotTol * max|a_*j|.

        Index pivot_row = -1;
        Index pivot_col = -1;
        Real pivot_val = 0.0;
        Real best_abs = 0.0;
        long long best_markowitz = static_cast<long long>(dim_) * dim_;
        auto choose = [&](long long markowitz, Index slot, Index c) {
            best_markowitz = markowitz;
            pivot_row = c_row[slot];
            pivot_col = c;
            pivot_val = c_val[slot];
            best_abs = std::abs(pivot_val);
        };

        // First check singleton columns from count buckets (Markowitz = 0).
        // The first admissible one is taken: eliminating a column singleton
        // does no arithmetic (its column has no other entry, so no L eta), and
        // the set of columns that singleton peeling reaches does not depend on
        // the order. So the singleton prefix of the factors has the same
        // values in any order. The bucket lists' order after it does depend
        // on the removal order, so the later row-singleton pick, the general
        // search's ties and its per-bucket cap can choose differently: equally
        // valid factors, not identical ones. Scanning the whole bucket for the
        // largest |a| instead made every step O(#singletons), O(dim^2) on a
        // slack-heavy basis: 97% of the time on pds-100, ~17 s per
        // factorization (#281).
        for (Index j = col_buckets.first(1); j >= 0; j = col_buckets.next(j)) {
            assert(col_active[j] != 0 && kcol[j].count == 1);
            unlinkColumn(j);
            const Index s = kcol[j].start;
            // Under block-wise elimination the singleton may sit in a row of a
            // later block; such a row is not an admissible pivot for this block.
            if (row_active[c_row[s]] == 0 || std::abs(c_val[s]) <= kZeroTol) {
                continue;
            }
            choose(0, s, j);
            break;
        }
        if (profiling && best_markowitz == 0) {
            enterBin(factor_profile_.col_singleton_seconds);
            ++factor_profile_.col_singleton_steps;
        }

        // Check singleton rows from count buckets.
        if (best_markowitz > 0) {
            for (Index i = row_buckets.first(1); i >= 0; i = row_buckets.next(i)) {
                assert(row_active[i] != 0 && krow[i].count == 1);
                // A nonempty row's last slot is live.
                const Index last = krow[i].end - 1;
                const Index c = r_col[last];
                const Index s = slotFromRow(i, last);
                if (std::abs(c_val[s]) > kZeroTol) {
                    choose(0, s, c);
                    break;
                }
            }
            if (profiling && best_markowitz == 0) {
                enterBin(factor_profile_.row_singleton_seconds);
                ++factor_profile_.row_singleton_steps;
            }
        }

        // General search over increasing column-nnz buckets. Its cost is
        // not counted (it walks columns and empty counts up to kdim), so a
        // step that takes it asks the deadline, as every step did before.
        if (best_markowitz > 0 && poll.passed(kPollStride)) {
            return false;
        }
        if (best_markowitz > 0 && singleton_prefix) {
            endSingletonPrefix();
        }
        if (best_markowitz > 0 && profiling) {
            enterBin(factor_profile_.kernel_seconds);
            ++factor_profile_.kernel_steps;
        }
        // Threshold search (#577), in place of the fast path on large bases:
        // HiGHS's buildKernel search. Count by count, the columns and then
        // the rows of that count, every entry at or above kPivotTol of its
        // column's largest is a candidate, the first of least Markowitz cost
        // kept; the search stops after 9 columns and rows in all (HiGHS's
        // searchCount++ >= 8) once it has one, or on a candidate no later
        // count can beat. As in HiGHS, a column search that stops still lets
        // the first row of its count be searched, and the column counts are
        // walked one by one, without the empty-bucket jump.
        const bool threshold_search =
            threshold_pivot_search_ && dim_ >= kFastPivotMinDim && !low_fill_pivot_search_;
        if (best_markowitz > 0 && threshold_search) {
            // HiGHS's min(nwork, 8), taken after its loop's nwork-- .
            const Index search_limit = std::min<Index>(dim_ - step - 1, 8);
            Index search_count = 0;
            bool found = false;
            for (Index count = 2; !found && count <= kdim; ++count) {
                const long long count_factor = static_cast<long long>(count - 1);
                for (Index j = col_buckets.first(count); j >= 0; j = col_buckets.next(j)) {
                    assert(col_active[j] != 0 && kcol[j].count == count);
                    const Real threshold = kPivotTol * colMax(j);
                    unlinkColumn(j);
                    const Index start = kcol[j].start;
                    for (Index s = start + count - 1; s >= start; --s) {
                        const Index ri = c_row[s];
                        const long long m = count_factor * (krow[ri].count - 1);
                        const Real absval = std::abs(c_val[s]);
                        // Written so that a NaN is no candidate.
                        if (m >= best_markowitz || !(absval >= threshold) || absval <= kZeroTol ||
                            row_active[ri] == 0) {
                            continue;
                        }
                        choose(m, s, j);
                        found = found || krow[ri].count < count;
                    }
                    if (search_count++ >= search_limit && pivot_row >= 0) {
                        found = true;
                    }
                    if (found) {
                        break;
                    }
                }
                for (Index i = row_buckets.first(count); i >= 0; i = row_buckets.next(i)) {
                    assert(row_active[i] != 0 && krow[i].count == count);
                    for (Index s = krow[i].end - 1; s >= krow[i].start; --s) {
                        const Index c = r_col[s];
                        if (c == kDeadCol || col_active[c] == 0) {
                            continue;
                        }
                        const long long m = count_factor * (kcol[c].count - 1);
                        if (m >= best_markowitz) {
                            continue;
                        }
                        const Real col_max = colMax(c);  // may move the entry
                        const Index slot = slotFromRow(i, s);
                        const Real absval = std::abs(c_val[slot]);
                        if (!(absval >= kPivotTol * col_max) || absval <= kZeroTol) {
                            continue;
                        }
                        choose(m, slot, c);
                        found = found || kcol[c].count <= count;
                    }
                    if (search_count++ >= search_limit && pivot_row >= 0) {
                        found = true;
                    }
                    if (found) {
                        break;
                    }
                }
            }
        }
        if (best_markowitz > 0 && !threshold_search) {
            const bool use_fast_large_pivot = dim_ >= kFastPivotMinDim && !low_fill_pivot_search_;
            // Dynamic early-accept: accept a pivot whose Markowitz cost is
            // small relative to the remaining active dimension.
            const Index remaining = dim_ - step;
            const long long early_accept = std::max(
                static_cast<long long>(1),
                static_cast<long long>(early_accept_fraction * static_cast<Real>(remaining)));

            for (Index nnz = 2; nnz <= kdim; ++nnz) {
                if (skip_empty) {
                    // The counts this jumps over are the empty buckets the
                    // test below would skip one by one.
                    nnz = col_buckets.nextNonempty(nnz);
                    if (nnz > kdim) {
                        break;
                    }
                    assert(col_buckets.first(nnz) >= 0);
                } else if (col_buckets.first(nnz) < 0) {
                    continue;
                }

                const long long col_factor = static_cast<long long>(nnz - 1);
                // If even the best possible row-factor (=1) is already worse, stop.
                if (col_factor > best_markowitz) {
                    break;
                }

                Index cols_inspected = 0;
                for (Index j = col_buckets.first(nnz); j >= 0; j = col_buckets.next(j)) {
                    assert(col_active[j] != 0 && kcol[j].count == nnz);
                    // Limit columns inspected per bucket to control search time.
                    if (++cols_inspected > kMaxColsPerBucket && pivot_row >= 0) {
                        break;
                    }

                    const Real col_max = colMax(j);
                    unlinkColumn(j);
                    if (use_fast_large_pivot) {
                        // Large-dimension fast path: evaluate one strongest candidate per column.
                        if (col_max > kZeroTol) {
                            const Index ri = colMaxRow(j);
                            const long long m =
                                static_cast<long long>(krow[ri].count - 1) * col_factor;
                            if (m < best_markowitz || (m == best_markowitz && col_max > best_abs)) {
                                choose(m, slotInCol(ri, j), j);
                            }
                        }
                        continue;
                    }

                    // Thresholded Markowitz scan of this column. Rows of later
                    // BTF blocks are skipped, here and in colMax: they are not
                    // admissible pivots here, and letting them set col_max could
                    // threshold away every admissible candidate and make a
                    // nonsingular block look singular.
                    const Real threshold = kPivotTol * col_max;
                    const Index start = kcol[j].start;
                    for (Index s = start + nnz - 1; s >= start; --s) {
                        const Index ri = c_row[s];
                        const Real absval = std::abs(c_val[s]);
                        if (row_active[ri] == 0 || absval < threshold) {
                            continue;
                        }
                        const long long row_factor = static_cast<long long>(krow[ri].count - 1);
                        if (row_factor > (best_markowitz / col_factor)) {
                            continue;
                        }
                        const long long m = row_factor * col_factor;
                        if (m < best_markowitz || (m == best_markowitz && absval > best_abs)) {
                            choose(m, s, j);
                        }
                    }
                }

                // Early exit if we found a pivot with low enough Markowitz cost.
                if (best_markowitz <= early_accept) {
                    break;
                }
            }
        }

        if (pivot_row < 0 || best_abs < kZeroTol) {
            throw std::runtime_error("SparseLU::factorize: singular basis matrix");
        }

        // Record permutations in original index space.
        // pivot_row/pivot_col are in internal (BTF-reordered) space.
        const Index orig_pivot_row = row_to_orig[static_cast<std::size_t>(pivot_row)];
        const Index orig_pivot_col = col_to_orig[static_cast<std::size_t>(pivot_col)];
        row_perm_[step] = orig_pivot_row;
        col_perm_[step] = orig_pivot_col;
        row_perm_inv_[orig_pivot_row] = step;
        col_perm_inv_[orig_pivot_col] = step;

        // The pivot row and column leave the buckets first. A column of the
        // pivot row then moves once, when it is eliminated, and an updated
        // row once, when all of them are (#570): each to the head of its new
        // count's bucket, in the pivot row's and column's order. Those orders
        // fix the later pivot choices (#532).
        row_buckets.remove(krow[pivot_row].count, pivot_row);
        col_buckets.remove(kcol[pivot_col].count, pivot_col);
        row_active[pivot_row] = uint8_t{0};
        col_active[pivot_col] = uint8_t{0};

        // ---- L eta vector: the pivot column's multipliers ----
        // For each row i with a nonzero in pivot_col: multiplier = a(i, pivot_col) / pivot_val
        const Index pivot_row_others = krow[pivot_row].count - 1;
        rows_to_update.clear();
        {
            unlinkColumn(pivot_col);
            const KernelCol& col = kcol[pivot_col];
            for (Index s = col.start + col.count - 1; s >= col.start; --s) {
                const Index ri = c_row[s];
                if (ri == pivot_row) {
                    continue;
                }
                const KernelRow& seg = krow[ri];
                const Real mult = c_val[s] / pivot_val;
                rows_to_update.push_back({.row = ri, .old_count = seg.count, .mult = mult});
                row_update[ri].mult = mult;
                eta_index_.push_back(row_to_orig[static_cast<std::size_t>(ri)]);
                eta_value_.push_back(mult);
                schur_ops += static_cast<uint64_t>(seg.end - seg.start) +
                             static_cast<uint64_t>(pivot_row_others);
            }
        }
        eta_start_.push_back(static_cast<Index>(eta_index_.size()));

        // ---- The pivot row into U, and the active submatrix's update ----
        // Column by column in the pivot row's order, newest first:
        // a(i, j) -= multiplier(i) * a(pivot_row, j) for each updated row i.
        // The row is copied out first, as a fill-in may move its segment.
        pivot_row_cols.clear();
        for (Index s = krow[pivot_row].end - 1; s >= krow[pivot_row].start; --s) {
            if (r_col[s] != kDeadCol && r_col[s] != pivot_col) {
                pivot_row_cols.push_back(r_col[s]);
            }
        }
        if (has_links) {
            gatherStepSlots(pivot_row, pivot_col);
        }
        // A column's elimination touches the updated rows' entries in it, and
        // walks the column unless it is linked (the long ones).
        const auto column_work = static_cast<long long>(1 + rows_to_update.size());
        for (std::size_t k = 0; k < pivot_row_cols.size(); ++k) {
            const Index c = pivot_row_cols[k];
            const bool linked = kcol[c].waste == kColLinked;
            if (poll.passed(column_work + (linked ? 0 : kcol[c].count))) {
                return false;
            }
            const Real v = linked ? eliminateLinked(pivot_row, step_slots.data() + link_at[c], c)
                                  : eliminateColumn(pivot_row, c);
            link_at[c] = -1;
            u_rows.col.push_back(uColumn(c));  // will remap to elimination order later
            u_rows.val.push_back(v);
            max_u_entry_ = std::max(max_u_entry_, std::abs(v));
        }
        u_diag_[step] = pivot_val;
        u_diag_inv_[step] = 1.0 / pivot_val;
        max_u_entry_ = std::max(max_u_entry_, std::abs(pivot_val));
        endURow();

        // Take the pivot column out of the updated rows, and both out of the
        // active submatrix.
        for (const KernelUpdatedRow& t : rows_to_update) {
            dropFromRow(t.row, pivot_col);
            row_update[t.row].mult = 0.0;
            if (row_active[t.row] != 0) {
                row_buckets.move(t.old_count, krow[t.row].count, t.row);
            }
        }
        alive_count -= kcol[pivot_col].count;
        krow[pivot_row].end = krow[pivot_row].start;
        krow[pivot_row].count = 0;
        kcol[pivot_col].count = 0;
    }
    if (step_bin != nullptr) {
        lap(*step_bin);
    }

    // Remap U column indices from internal to elimination order.
    // u_rows contains internal (BTF-reordered) column indices; convert to
    // original basis positions first, then to elimination order. The fast
    // setup does it in finishUStorage's spread instead.
    for (std::size_t k = 0; !fast_setup_ && k < u_rows.col.size(); ++k) {
        if (k % 1024 == 0 && deadline.passed()) {
            return false;
        }
        auto& col = u_rows.col[k];
        col = col_perm_inv_[col_to_orig[static_cast<std::size_t>(col)]];
    }

    SparseLU::URowSource pp_rows;
    SparseLU::UColSource pp_unit_cols;
    if (columns_only) {
        pp_unit_cols.cols =
            std::span<const Index>(pp_cols).first(static_cast<std::size_t>(num_pp_cols));
        pp_unit_cols.beg = pc_beg;
        pp_unit_cols.end = pc_end;
        pp_unit_cols.row = pc_row;
        pp_unit_cols.val = pc_val;
        pp_unit_cols.steps = unit_steps_;
    } else if (kernel_local) {
        pp_rows.row_start = tl_pp_row_start.data();
        pp_rows.row_col = tl_pp_row_col.data();
        pp_rows.row_val = tl_pp_row_val.data();
        pp_rows.steps = pp_u_steps;
        pp_rows.whole_steps = unit_steps_;
        pp_rows.nnz = pp_u_nnz;
    }
    const bool u_finished = finishUStorage(
        deadline, u_rows, fast_setup_, num_blocks > 1 ? col_to_orig.data() : nullptr,
        kernel_local && !columns_only ? &pp_rows : nullptr, columns_only ? &pp_unit_cols : nullptr);
    lap(factor_profile_.finish_u_seconds);
    if (!u_finished) {
        return false;
    }

    // The first step at or after `step` whose L eta is not empty, or dim_:
    // a binary search over the run of empty ones (eta_start_ is sorted).
    auto nextEtaStep = [&](Index step) -> Index {
        if (step >= dim_ || eta_start_[step + 1] > eta_start_[step]) {
            return step;
        }
        const auto first = eta_start_.begin() + step + 1;
        const auto last = eta_start_.begin() + dim_ + 1;
        return static_cast<Index>(std::upper_bound(first, last, eta_start_[step]) -
                                  eta_start_.begin()) -
               1;
    };

    // Build elimination-order eta adjacency for hyper-sparse solves.
    eta_target_.resize(eta_index_.size());
    eta_rev_start_.assign(static_cast<std::size_t>(dim_ + 1), 0);
    ltranspose_rows_ = ltranspose_by_row_;
    eta_rev_value_.resize(ltranspose_rows_ ? eta_index_.size() : 0);
    if (fast_setup_) {
        // The same adjacency without a visit to each step (#581): a
        // column-singleton step has an empty eta, and the pre-pass peels
        // thousands of them on a slack-heavy basis. Targets and counts in one
        // flat pass over the entries; sources by step, jumping each run of
        // empty etas.
        const auto eta_nnz = static_cast<Index>(eta_index_.size());
        for (Index k = 0; k < eta_nnz; ++k) {
            if (k % 1024 == 0 && deadline.passed()) {
                return false;
            }
            const Index target = row_perm_inv_[eta_index_[k]];
            eta_target_[k] = target;
            ++eta_rev_start_[static_cast<std::size_t>(target + 1)];
        }
        for (Index i = 0; i < dim_; ++i) {
            eta_rev_start_[static_cast<std::size_t>(i + 1)] +=
                eta_rev_start_[static_cast<std::size_t>(i)];
        }
        eta_rev_src_.resize(eta_index_.size());
        static thread_local std::vector<Index> tl_rev_cursor;
        auto& rev_cursor = tl_rev_cursor;
        rev_cursor.assign(eta_rev_start_.begin(), eta_rev_start_.end());
        Index visited = 0;
        for (Index step = nextEtaStep(0); step < dim_; step = nextEtaStep(step + 1)) {
            if (++visited % 32 == 0 && deadline.passed()) {
                return false;
            }
            for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
                const Index pos = rev_cursor[static_cast<std::size_t>(eta_target_[k])]++;
                eta_rev_src_[static_cast<std::size_t>(pos)] = step;
                if (ltranspose_rows_) {
                    eta_rev_value_[static_cast<std::size_t>(pos)] = eta_value_[k];
                }
            }
        }
    } else {
        for (Index step = 0; step < dim_; ++step) {
            if (step % 32 == 0 && deadline.passed()) {
                return false;
            }
            for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
                Index target = row_perm_inv_[eta_index_[k]];
                eta_target_[k] = target;
                ++eta_rev_start_[static_cast<std::size_t>(target + 1)];
            }
        }
        for (Index i = 0; i < dim_; ++i) {
            eta_rev_start_[static_cast<std::size_t>(i + 1)] +=
                eta_rev_start_[static_cast<std::size_t>(i)];
        }
        eta_rev_src_.assign(eta_index_.size(), 0);
        std::vector<Index> rev_cursor = eta_rev_start_;
        for (Index step = 0; step < dim_; ++step) {
            if (step % 32 == 0 && deadline.passed()) {
                return false;
            }
            for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
                Index target = eta_target_[k];
                Index pos = rev_cursor[static_cast<std::size_t>(target)]++;
                eta_rev_src_[static_cast<std::size_t>(pos)] = step;
                if (ltranspose_rows_) {
                    eta_rev_value_[static_cast<std::size_t>(pos)] = eta_value_[k];
                }
            }
        }
    }
    lap(factor_profile_.eta_adjacency_seconds);

    // --- Supernodal detection ---
    // Identify groups of consecutive elimination steps whose eta patterns
    // form nested subsets (fundamental supernodes). For groups >= kSupernodeMinWidth,
    // build dense column-major panels for efficient L-solve.
    supernodes_.clear();
    snode_panel_values_.clear();
    snode_panel_row_indices_.clear();

    // Lower guard (kSupernodeDetectMinDim): supernode detection performs a
    // linear scan with sorted target-set comparisons and panel allocations.
    // For small bases the cost of detection itself dominates the savings,
    // since the L-solve is already cheap. Only run on bases where a
    // dense-panel L-solve can amortize the detection cost.
    if (supernodal_enabled_ && dim_ >= kSupernodeDetectMinDim) {
        // Detect fundamental supernodes: consecutive steps where each step's
        // eta target set is a subset of the next step's. Use a rolling
        // comparison of sorted target sets to keep cost linear.
        static thread_local std::vector<Index> tl_sorted_targets;
        static thread_local std::vector<Index> tl_union_targets;
        auto& sorted_targets = tl_sorted_targets;  // eta_target_, each step's sorted
        auto& union_targets = tl_union_targets;
        sorted_targets.assign(eta_target_.begin(), eta_target_.end());
        std::span<const Index> prev_targets;
        std::span<const Index> curr_targets;

        Index snode_start = 0;

        for (Index step = 0; step <= dim_; ++step) {
            // A step sorts and compares its eta's targets.
            if (poll.passed(kPollStepWork +
                            (step < dim_ ? eta_start_[step + 1] - eta_start_[step] : 0))) {
                return false;
            }
            bool extend_snode = false;

            if (step < dim_) {
                // This step's sorted target set.
                const auto curr =
                    std::span<Index>(sorted_targets)
                        .subspan(static_cast<std::size_t>(eta_start_[step]),
                                 static_cast<std::size_t>(eta_start_[step + 1] - eta_start_[step]));
                if (curr.size() > 1) {
                    std::sort(curr.begin(), curr.end());
                }
                curr_targets = curr;

                // A larger set is no subset.
                if (step > snode_start && !prev_targets.empty() &&
                    prev_targets.size() <= curr_targets.size()) {
                    // Check if prev_targets is a subset of curr_targets.
                    // This is the fundamental supernode condition.
                    std::size_t pi = 0;
                    std::size_t ci = 0;
                    bool is_subset = true;
                    while (pi < prev_targets.size() && ci < curr_targets.size()) {
                        if (prev_targets[pi] == curr_targets[ci]) {
                            ++pi;
                            ++ci;
                        } else if (prev_targets[pi] > curr_targets[ci]) {
                            ++ci;
                        } else {
                            is_subset = false;
                            break;
                        }
                    }
                    if (pi < prev_targets.size()) {
                        is_subset = false;
                    }
                    extend_snode = is_subset;
                }
            }

            if (!extend_snode) {
                // Finalize the current supernode [snode_start, step).
                Index snode_width = step - snode_start;
                if (snode_width >= kSupernodeMinWidth) {
                    // Build the union of all target rows in this supernode.
                    union_targets.clear();
                    for (Index s = snode_start; s < step; ++s) {
                        if (poll.passed(1 + eta_start_[s + 1] - eta_start_[s])) {
                            return false;
                        }
                        for (Index k = eta_start_[s]; k < eta_start_[s + 1]; ++k) {
                            union_targets.push_back(eta_target_[k]);
                        }
                    }
                    std::sort(union_targets.begin(), union_targets.end());
                    union_targets.erase(std::unique(union_targets.begin(), union_targets.end()),
                                        union_targets.end());

                    Index panel_rows = static_cast<Index>(union_targets.size());
                    if (panel_rows > 0) {
                        // Build row index -> panel row mapping.
                        // We'll store the panel in column-major order: panel[r][c]
                        // at offset panel_offset + c * panel_rows + r.
                        Index panel_offset = static_cast<Index>(snode_panel_values_.size());
                        Index row_offset = static_cast<Index>(snode_panel_row_indices_.size());

                        snode_panel_values_.resize(
                            static_cast<std::size_t>(panel_offset + panel_rows * snode_width), 0.0);

                        // Store row indices.
                        for (Index t : union_targets) {
                            snode_panel_row_indices_.push_back(t);
                        }

                        // Build target -> panel_row map using the sorted union.
                        // Since union_targets is sorted, use binary search.
                        for (Index c = 0; c < snode_width; ++c) {
                            const Index s = snode_start + c;
                            if (poll.passed(1 + eta_start_[s + 1] - eta_start_[s])) {
                                return false;
                            }
                            for (Index k = eta_start_[s]; k < eta_start_[s + 1]; ++k) {
                                Index target = eta_target_[k];
                                // Binary search in union_targets.
                                auto it = std::lower_bound(union_targets.begin(),
                                                           union_targets.end(), target);
                                Index r = static_cast<Index>(it - union_targets.begin());
                                snode_panel_values_[static_cast<std::size_t>(
                                    panel_offset + c * panel_rows + r)] = eta_value_[k];
                            }
                        }

                        supernodes_.push_back(
                            {snode_start, snode_width, panel_rows, panel_offset, row_offset});
                    }
                }
                snode_start = step;
            }

            prev_targets = curr_targets;
            // An empty eta extends no group (only an empty set is a subset of
            // it, and an empty previous set never extends), so it closes the
            // current one and leaves no previous targets, as this step just
            // did. The fast setup (#581) jumps the empty steps that follow,
            // each of which would close a group one step wide, below
            // kSupernodeMinWidth, to the last of them, in the state that
            // step would leave.
            static_assert(kSupernodeMinWidth > 1);
            if (fast_setup_ && step < dim_ && eta_start_[step + 1] == eta_start_[step]) {
                step = nextEtaStep(step + 1) - 1;
                snode_start = step;
            }
        }
    }
    lap(factor_profile_.supernodal_seconds);

    // Reset EMA density predictions (fresh factorization).
    for (int s = 0; s < kNumSolveStages; ++s) {
        ema_density_[s] = 0.0;
    }

    // Count work: total nonzeros stored in L and U.
    work_.count(static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(u_nnz_));
    // The work trigger's measure of this factorization: the basis it read
    // and the factors it stored, U's diagonal (outside u_nnz_) included,
    // plus what the eliminations touched.
    last_refactor_work_ = static_cast<uint64_t>(basis_nnz_hint) +
                          static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(u_nnz_) +
                          static_cast<uint64_t>(dim_) + schur_ops;
    total_refactor_work_ += last_refactor_work_ + refactor_overhead_work_;

    // Build FP32 copies of L and U factors if mixed-precision is enabled.
    // Mixed precision's refinement residual is built from the product-form
    // etas, so it stays off under the Forrest-Tomlin update.
    if (mixed_precision_enabled_ && !forrest_tomlin_) {
        mixed_precision_active_ = buildFp32Factors(deadline);
        if (mixed_precision_active_) {
            ir_matrix_ = &matrix;
            ir_basis_cols_.assign(basis_cols.begin(), basis_cols.end());
        }
    } else {
        mixed_precision_active_ = false;
    }
    ir_step_ema_count_ = 0;
    ir_solves_count_ = 0;
    lap(factor_profile_.rest_seconds);
    if (profiling) {
        factor_profile_.deadline_asks += poll.asks();
    }
    return !deadline.passed();
}

// --------------------------------------------------------------------------
//  Solve kernels
// --------------------------------------------------------------------------
//
// Every solve runs by pattern (ftranSparse / btranSparse); the dense entry
// points build the input pattern by a scan. Each triangular stage either
// walks the reach of its input pattern (Gilbert-Peierls: a depth-first search
// over the factor's graph gives the result pattern and a topological order,
// so the stage costs the entries it touches) or runs the dense kernel and
// rescans, chosen per stage on the predicted result density (Hall and
// McKinnon, "Hyper-sparsity in the revised simplex method and how to exploit
// it", Comput. Optim. Appl. 32, 2005).

void SparseLU::applyFT(std::span<Real> x) const {
    // Product-form update: E^{-1} * x where E has column pivot_pos replaced by d.
    // E^{-1} * x: x'[p] = x[p] / d[p], x'[i] = x[i] - d[i] * x'[p] for i != p.
    for (Index u = 0; u < num_updates_; ++u) {
        Index pos = ft_pivot_pos_[u];
        x[pos] *= ft_pivot_inv_[u];
        Real xp = x[pos];
        if (xp == 0.0) {
            continue;
        }
        if (ft_is_dense_[u] != 0) {
            Index dense_off = ft_dense_offset_[u];
            const Real* dense = ft_dense_value_.data() + dense_off;
            denseAxpySubtract(x, dense, xp);
            continue;
        }
        const Index start = ft_start_[u];
        const Index end = ft_start_[u + 1];
        for (Index k = start; k < end; ++k) {
            x[ft_index_[k]] -= ft_value_[k] * xp;
        }
    }
}

void SparseLU::applyFTTranspose(std::span<Real> x) const {
    // (E^{-1})^T * x in reverse order.
    // (E^{-1})^T: x'[i] stays for i != p, x'[p] = (x[p] - sum d[i]*x[i]) / d[p].
    if (num_updates_ == 0) {
        return;
    }

    for (Index u = num_updates_ - 1; u >= 0; --u) {
        Index pos = ft_pivot_pos_[u];
        Real sum = 0.0;
        if (ft_is_dense_[u] != 0) {
            // Dense-stored eta: use SIMD-accelerated dense dot product.
            Index dense_off = ft_dense_offset_[u];
            const Real* dense = ft_dense_value_.data() + dense_off;
            sum = denseDot(dense, x);
        } else {
            // Sparse-stored eta: use indexed dot product (only touches eta's
            // nonzero positions, efficient regardless of input density).
            const Index start = ft_start_[u];
            const Index end = ft_start_[u + 1];
            for (Index k = start; k < end; ++k) {
                sum += ft_value_[k] * x[ft_index_[k]];
            }
        }
        x[pos] = (x[pos] - sum) * ft_pivot_inv_[u];
    }
}

void SparseLU::applyFTSparse(std::span<Real> x, std::vector<Index>& pattern) const {
    if (num_updates_ == 0) {
        return;
    }
    newMarkEpoch();
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    for (Index i : pattern) {
        mark[i] = id;
    }
    // A dense eta fills x; the pattern is then rebuilt by a scan at the end.
    bool rescan = false;
    uint64_t touched = static_cast<uint64_t>(num_updates_);
    for (Index u = 0; u < num_updates_; ++u) {
        const Index pos = ft_pivot_pos_[u];
        // x[pos] == 0 off the pattern, so scaling it needs no pattern entry.
        x[pos] *= ft_pivot_inv_[u];
        const Real xp = x[pos];
        if (xp == 0.0) {
            continue;
        }
        if (ft_is_dense_[u] != 0) {
            denseAxpySubtract(x, ft_dense_value_.data() + ft_dense_offset_[u], xp);
            touched += static_cast<uint64_t>(dim_);
            rescan = true;
            continue;
        }
        const Index start = ft_start_[u];
        const Index end = ft_start_[u + 1];
        touched += static_cast<uint64_t>(end - start);
        for (Index k = start; k < end; ++k) {
            const Index i = ft_index_[k];
            x[i] -= ft_value_[k] * xp;
            if (mark[i] != id) {
                mark[i] = id;
                pattern.push_back(i);
            }
        }
    }
    if (rescan) {
        pattern.clear();
        for (Index i = 0; i < dim_; ++i) {
            if (x[i] != 0.0) {
                pattern.push_back(i);
            }
        }
        touched += static_cast<uint64_t>(dim_);
    }
    work_.count(touched);
    update_solve_work_ += touched;
}

void SparseLU::applyFTTransposeSparse(std::span<Real> x, std::vector<Index>& pattern) const {
    if (num_updates_ == 0) {
        return;
    }
    newMarkEpoch();
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    // Each eta reads its own entries and writes only its pivot position, so
    // the pattern grows by at most one position per eta. On a sparse input
    // the etas go by their row-wise copy, which reads only the rows of
    // positions that are nonzero; on a dense one, or a small basis, by their
    // columns, which read every entry once.
    const bool by_row =
        solve_kernel_ == SolveKernel::AlwaysHyperSparse ||
        (solve_kernel_ == SolveKernel::Auto && dim_ >= kHyperSparseMinDim &&
         static_cast<Real>(pattern.size()) <= kHyperSparseMaxDensity * static_cast<Real>(dim_));
    if (by_row) {
        applyFTTransposeByRow(x, pattern, mark, id);
        return;
    }
    for (Index i : pattern) {
        mark[i] = id;
    }
    const uint64_t touched = static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_ +
                             static_cast<uint64_t>(num_updates_);
    work_.count(touched);
    update_solve_work_ += touched;
    applyFTTranspose(x);
    for (Index u = 0; u < num_updates_; ++u) {
        const Index pos = ft_pivot_pos_[u];
        if (mark[pos] != id && x[pos] != 0.0) {
            mark[pos] = id;
            pattern.push_back(pos);
        }
    }
}

void SparseLU::applyFTTransposeByRow(std::span<Real> x, std::vector<Index>& pattern,
                                     MarkEpoch* mark, MarkEpoch id) const {
    // Going through the etas from the newest u down, eta u sets
    //     x[p_u] = (x[p_u] - sum_i d_u[i] * x[i]) / d_u[p_u],
    // reading x as the newer etas left it. Instead of a dot product per eta,
    // each value x takes is scattered, by the row-wise copy, into the
    // accumulators of the etas that read it: a position's value from the
    // input is read by the etas newer than the newest one pivoting there
    // (ft_last_pivot_), and the value eta u writes by the etas between u and
    // the previous one pivoting at p_u (ft_prev_pivot_). Each row list runs
    // newest first, so a range is a prefix walk from its head. Only rows of
    // nonzero values are walked; an eta stored dense takes its dot product.
    ft_acc_.assign(static_cast<std::size_t>(num_updates_), 0.0);
    Real* acc = ft_acc_.data();
    const Index* next = ft_row_next_.data();
    const Index* entry_eta = ft_entry_eta_.data();
    const Real* value = ft_value_.data();
    uint64_t touched = 2 * static_cast<uint64_t>(num_updates_) + pattern.size();
    for (Index i : pattern) {
        // A repeated input position scatters once.
        if (mark[i] == id) {
            continue;
        }
        mark[i] = id;
        const Real xi = x[i];
        if (xi == 0.0) {
            continue;
        }
        const Index stop = ft_last_pivot_[static_cast<std::size_t>(i)];
        for (Index k = ft_row_head_[static_cast<std::size_t>(i)]; k >= 0 && entry_eta[k] > stop;
             k = next[k]) {
            acc[entry_eta[k]] += value[k] * xi;
            ++touched;
        }
    }
    for (Index u = num_updates_ - 1; u >= 0; --u) {
        const Index pos = ft_pivot_pos_[u];
        Real sum = acc[u];
        if (ft_is_dense_[u] != 0) {
            // x holds every position's current value, so the dot reads them.
            sum = denseDot(ft_dense_value_.data() + ft_dense_offset_[u], x);
            touched += static_cast<uint64_t>(dim_);
        }
        const Real old = x[pos];
        if (old == 0.0 && sum == 0.0) {
            continue;
        }
        const Real xp = (old - sum) * ft_pivot_inv_[u];
        x[pos] = xp;
        if (xp == 0.0) {
            continue;
        }
        if (mark[pos] != id) {
            mark[pos] = id;
            pattern.push_back(pos);
        }
        const Index stop = ft_prev_pivot_[static_cast<std::size_t>(u)];
        for (Index k = ft_pivot_head_[static_cast<std::size_t>(u)]; k >= 0 && entry_eta[k] > stop;
             k = next[k]) {
            acc[entry_eta[k]] += value[k] * xp;
            ++touched;
        }
    }
    work_.count(touched);
    update_solve_work_ += touched;
}

void SparseLU::solveLDense(std::span<Real> work) const {
    work_.count(static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(dim_));
    if (!supernodes_.empty()) {
        // Dense L-solve with supernodal acceleration.
        // Process steps sequentially, but use dense panel operations for supernodes.
        std::size_t snode_idx = 0;
        for (Index step = 0; step < dim_;) {
            // Check if this step starts a supernode.
            if (snode_idx < supernodes_.size() && supernodes_[snode_idx].start == step) {
                const auto& sn = supernodes_[snode_idx];
                // Apply dense panel: for each column c in the supernode,
                // subtract panel[:,c] * work[step+c] from the target rows.
                const Real* panel = snode_panel_values_.data() + sn.panel_offset;
                const Index* row_idx = snode_panel_row_indices_.data() + sn.row_offset;
                for (Index c = 0; c < sn.width; ++c) {
                    Real wk = work[step + c];
                    if (std::abs(wk) <= solve_drop_tol_) {
                        work[step + c] = 0.0;
                        continue;
                    }
                    const Real* col_panel = panel + c * sn.panel_rows;
                    for (Index r = 0; r < sn.panel_rows; ++r) {
                        work[row_idx[r]] -= col_panel[r] * wk;
                    }
                }
                step += sn.width;
                ++snode_idx;
            } else {
                // Scalar path for steps not in a supernode.
                Real wk = work[step];
                if (std::abs(wk) <= solve_drop_tol_) {
                    work[step] = 0.0;
                } else {
                    for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
                        work[eta_target_[k]] -= eta_value_[k] * wk;
                    }
                }
                ++step;
            }
        }
        return;
    }
    // Standard dense L-solve (no supernodes).
    for (Index step = 0; step < dim_; ++step) {
        Real wk = work[step];
        if (std::abs(wk) <= solve_drop_tol_) {
            work[step] = 0.0;
            continue;
        }
        for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
            work[eta_target_[k]] -= eta_value_[k] * wk;
        }
    }
}

void SparseLU::solveLTransposeDense(std::span<Real> work) const {
    work_.count(static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(dim_));
    if (!supernodes_.empty()) {
        // Dense L^T-solve with supernodal acceleration (reverse order).
        auto snode_idx = static_cast<std::ptrdiff_t>(supernodes_.size()) - 1;
        for (Index step = dim_ - 1; step >= 0;) {
            // Check if this step ends a supernode.
            if (snode_idx >= 0 && supernodes_[static_cast<std::size_t>(snode_idx)].start +
                                          supernodes_[static_cast<std::size_t>(snode_idx)].width -
                                          1 ==
                                      step) {
                const auto& sn = supernodes_[static_cast<std::size_t>(snode_idx)];
                // L^T-solve for the supernode: process columns in reverse.
                // For column c: work[sn.start+c] -= dot(panel[:,c], work[targets])
                const Real* panel = snode_panel_values_.data() + sn.panel_offset;
                const Index* row_idx = snode_panel_row_indices_.data() + sn.row_offset;
                for (Index c = sn.width - 1; c >= 0; --c) {
                    const Real* col_panel = panel + c * sn.panel_rows;
                    Real sum = 0.0;
                    for (Index r = 0; r < sn.panel_rows; ++r) {
                        sum += col_panel[r] * work[row_idx[r]];
                    }
                    const Real v = work[sn.start + c] - sum;
                    work[sn.start + c] = std::abs(v) <= solve_drop_tol_ ? 0.0 : v;
                }
                step = sn.start - 1;
                --snode_idx;
            } else {
                // Scalar path.
                Real sum = 0.0;
                for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
                    sum += eta_value_[k] * work[eta_target_[k]];
                }
                const Real v = work[step] - sum;
                work[step] = std::abs(v) <= solve_drop_tol_ ? 0.0 : v;
                --step;
            }
        }
        return;
    }
    // Standard dense L^T-solve (no supernodes).
    for (Index step = dim_ - 1; step >= 0; --step) {
        Real sum = 0.0;
        for (Index k = eta_start_[step]; k < eta_start_[step + 1]; ++k) {
            sum += eta_value_[k] * work[eta_target_[k]];
        }
        const Real v = work[step] - sum;
        work[step] = std::abs(v) <= solve_drop_tol_ ? 0.0 : v;
    }
}

void SparseLU::solveLTransposeRowsDense(std::span<Real> work, std::vector<Index>& pattern) const {
    pattern.clear();
    uint64_t edges = 0;
    const Index* start = eta_rev_start_.data();
    const Index* src = eta_rev_src_.data();
    const Real* value = eta_rev_value_.data();
    for (Index step = dim_ - 1; step >= 0; --step) {
        const Real v = work[step];
        if (std::abs(v) <= solve_drop_tol_) {
            work[step] = 0.0;
            continue;
        }
        pattern.push_back(step);
        const Index end = start[step + 1];
        edges += static_cast<uint64_t>(end - start[step]);
        for (Index k = start[step]; k < end; ++k) {
            work[src[k]] -= value[k] * v;
        }
    }
    work_.count(edges + static_cast<uint64_t>(dim_));
}

bool SparseLU::finishUStorage(const Deadline& deadline, PackedURows& packed, bool remap_cols,
                              const Index* col_to_orig, const URowSource* rows,
                              const UColSource* unit_cols) {
    const auto n = static_cast<std::size_t>(dim_);
    assert((rows == nullptr && unit_cols == nullptr) || (remap_cols && col_to_orig == nullptr));
    assert(rows == nullptr || unit_cols == nullptr);
    // Entries of the copy's rows, which u_start_ does not count, and of the
    // unit steps' rows, which it does.
    const Index src_steps = rows != nullptr ? rows->steps : 0;
    const Index src_nnz = rows != nullptr ? rows->nnz : 0;
    const Index unit_steps = unit_cols != nullptr ? unit_cols->steps : 0;
    const Index unit_nnz = u_start_[static_cast<std::size_t>(unit_steps)];
    u_nnz_ = u_start_[n] + src_nnz;

    // Row-wise, with `spare` unused slots after each row. Nothing reads an
    // unused slot, so they keep what they held: the arrays are not cleared
    // first, and a growth alone fills.
    const Index spare = forrest_tomlin_ ? std::max(u_row_spare_, kFtURowSpare) : u_row_spare_;
    const std::size_t total = static_cast<std::size_t>(u_nnz_) + n * spare;
    u_end_.resize(n);
    u_space_.assign(n, spare);
    ucol_start_.assign(n + 1, 0);
    Index* const ucol_count = ucol_start_.data() + 1;
    const Index* const inv = col_perm_inv_.data();
    if (!remap_cols && spare == 0) {
        // The packed rows are the storage.
        u_col_.swap(packed.col);
        u_val_.swap(packed.val);
        for (std::size_t k = 0; k < total; ++k) {
            if (k % 1024 == 0 && deadline.passed()) {
                return false;
            }
            ++ucol_count[u_col_[k]];
        }
        std::copy(u_start_.begin() + 1, u_start_.end(), u_end_.begin());
    } else {
        // The copy's rows take one slot more, for a moment (below).
        u_col_.resize(total + (src_steps > 0 ? 1 : 0), -1);
        u_val_.resize(total + (src_steps > 0 ? 1 : 0), 0.0);
        Index* const out_col = u_col_.data();
        Real* const out_val = u_val_.data();
        if (src_steps > 0) {
            // The copy's rows, all but the pivot, in their order; its row is
            // the step's original pivot row. Each row writes its pivot entry
            // too and steps past it only after any other entry, so where the
            // pivot comes last it lands one slot past the row, in its spare
            // slots, in a later row's, filled later, or in the extra one.
            // The pivot's value is in max_u_entry_ already.
            Index put = 0;
            Real src_max = 0.0;
            for (Index step = 0; step < src_steps; ++step) {
                if (step % 32 == 0 && deadline.passed()) {
                    return false;
                }
                const auto r = static_cast<std::size_t>(row_perm_[step]);
                // A whole row has no pivot entry to skip.
                const Index pivot_col = step < rows->whole_steps ? -1 : col_perm_[step];
                const Index begin = rows->row_start[r];
                const Index end = rows->row_start[r + 1];
                const Index to = put;
                for (Index s = begin; s < end; ++s) {
                    const Index c = rows->row_col[s];
                    const Index col = inv[c];
                    const Real v = rows->row_val[s];
                    const Index other = c != pivot_col ? 1 : 0;
                    out_col[put] = col;
                    out_val[put] = v;
                    src_max = std::max(src_max, std::abs(v));
                    ucol_count[col] += other;
                    put += other;
                }
                assert(put == to + (end - begin) - (pivot_col >= 0 ? 1 : 0));
                u_start_[step] = to;
                u_end_[step] = put;
                put += spare;
            }
            assert(put == src_nnz + src_steps * spare);
            max_u_entry_ = std::max(max_u_entry_, src_max);
        }
        if (unit_steps > 0) {
            // The unit steps' rows, filled column by column, ascending, so
            // each is in the order of the row-wise copy.
            for (Index step = 0; step < unit_steps; ++step) {
                u_start_[step] += step * spare;
                u_end_[step] = u_start_[step];
            }
            const Index* const step_of = row_perm_inv_.data();
            Index* const row_end = u_end_.data();
            Real unit_max = 0.0;
            for (std::size_t p = 0; p < unit_cols->cols.size(); ++p) {
                if (p % 256 == 0 && deadline.passed()) {
                    return false;
                }
                const Index j = unit_cols->cols[p];
                const Index col = inv[j];
                Index count = 0;
                for (Index k = unit_cols->beg[j]; k < unit_cols->end[j]; ++k) {
                    const Index step = step_of[unit_cols->row[k]];
                    if (step >= unit_steps) {
                        continue;
                    }
                    const Index put = row_end[step]++;
                    const Real v = unit_cols->val[k];
                    out_col[put] = col;
                    out_val[put] = v;
                    unit_max = std::max(unit_max, std::abs(v));
                    ++count;
                }
                ucol_count[col] = count;
            }
            max_u_entry_ = std::max(max_u_entry_, unit_max);
        }
        // The packed rows, the later steps', their columns remapped here
        // under the fast setup (#576).
        const Index first = std::max(src_steps, unit_steps);
        Index from = unit_nnz;
        for (Index step = first; step < dim_; ++step) {
            if (step % 32 == 0 && deadline.passed()) {
                return false;
            }
            const Index count = u_start_[step + 1] - from;
            const Index* const in_col = packed.col.data() + (from - unit_nnz);
            const Real* const in_val = packed.val.data() + (from - unit_nnz);
            const Index to = src_nnz + from + step * spare;
            for (Index k = 0; k < count; ++k) {
                const Index c = in_col[k];
                const Index col =
                    !remap_cols ? c : inv[col_to_orig != nullptr ? col_to_orig[c] : c];
                out_col[to + k] = col;
                out_val[to + k] = in_val[k];
                ++ucol_count[col];
            }
            from += count;
            u_start_[step] = to;
            u_end_[step] = to + count;
        }
        u_col_.resize(total);
        u_val_.resize(total);
    }
    u_start_.resize(n);

    // Column-wise copy, packed; ucol_start_ holds its counts.
    for (Index j = 0; j < dim_; ++j) {
        ucol_start_[static_cast<std::size_t>(j + 1)] += ucol_start_[static_cast<std::size_t>(j)];
    }
    ucol_row_.resize(static_cast<std::size_t>(u_nnz_));
    ucol_val_.resize(static_cast<std::size_t>(u_nnz_));
    ucol_end_.assign(ucol_start_.begin(), ucol_start_.end() - 1);
    for (Index step = 0; step < dim_; ++step) {
        if (step % 32 == 0 && deadline.passed()) {
            return false;
        }
        for (Index k = u_start_[step]; k < u_end_[step]; ++k) {
            const Index pos = ucol_end_[static_cast<std::size_t>(u_col_[k])]++;
            ucol_row_[static_cast<std::size_t>(pos)] = step;
            ucol_val_[static_cast<std::size_t>(pos)] = u_val_[k];
        }
    }
    ucol_start_.resize(n);

    u_order_.resize(n);
    u_slot_.resize(n);
    std::iota(u_order_.begin(), u_order_.end(), 0);
    std::iota(u_slot_.begin(), u_slot_.end(), 0);
    u_order_identity_ = true;
    u_nnz_base_ = u_nnz_;
    return true;
}

void SparseLU::solveU(std::span<Real> x) const {
    // Backward substitution: U is upper triangular in pivot order (u_order_).
    // x is indexed by position.
    work_.count(static_cast<uint64_t>(u_nnz_) + static_cast<uint64_t>(dim_));
    const auto row = [&](Index step) {
        Real rhs = x[step];
        const Index end = u_end_[step];
        for (Index k = u_start_[step]; k < end; ++k) {
            rhs -= u_val_[k] * x[u_col_[k]];
        }
        x[step] = std::abs(rhs) <= solve_drop_tol_ ? 0.0 : rhs * u_diag_inv_[step];
    };
    forEachUPivotBackward(row);
}

void SparseLU::solveUColumnsDense(std::span<Real> x, std::vector<Index>& pattern) const {
    // Column-oriented: x_j is final once every later pivot is done, then
    // scattered into the earlier rows of column j. A zero x_j skips its
    // column, so the cost is the columns the result touches, not all of U:
    // an FTRAN result is often a third dense, where the row-oriented solveU
    // still pays every row's dot product (stocfor3 under FT, #547).
    pattern.clear();
    uint64_t edges = 0;
    const auto col = [&](Index step) {
        if (std::abs(x[step]) <= solve_drop_tol_) {
            x[step] = 0.0;
            return;
        }
        x[step] *= u_diag_inv_[step];
        const Real xj = x[step];
        if (xj == 0.0) {
            return;
        }
        pattern.push_back(step);
        const Index end = ucol_end_[step];
        edges += static_cast<uint64_t>(end - ucol_start_[step]);
        for (Index k = ucol_start_[step]; k < end; ++k) {
            x[ucol_row_[k]] -= ucol_val_[k] * xj;
        }
    };
    forEachUPivotBackward(col);
    work_.count(edges + static_cast<uint64_t>(dim_));
}

void SparseLU::solveUTranspose(std::span<Real> x) const {
    // Forward substitution with U^T, in pivot order.
    work_.count(static_cast<uint64_t>(u_nnz_) + static_cast<uint64_t>(dim_));
    const auto row = [&](Index step) {
        if (std::abs(x[step]) <= solve_drop_tol_) {
            x[step] = 0.0;
            return;
        }
        x[step] *= u_diag_inv_[step];
        const Real val = x[step];
        if (val == 0.0) {
            return;
        }
        const Index end = u_end_[step];
        for (Index k = u_start_[step]; k < end; ++k) {
            x[u_col_[k]] -= u_val_[k] * val;
        }
    };
    forEachUPivotForward(row);
}

void SparseLU::newMarkEpoch() const {
    if (static_cast<Index>(sparse_epoch_.size()) < dim_) {
        sparse_epoch_.resize(static_cast<std::size_t>(dim_), MarkEpoch{0});
    }
    ++sparse_epoch_id_;
    if (sparse_epoch_id_ == 0) {
        std::fill(sparse_epoch_.begin(), sparse_epoch_.end(), MarkEpoch{0});
        sparse_epoch_id_ = 1;
    }
}

Index SparseLU::reachLimit() const {
    if (solve_kernel_ == SolveKernel::AlwaysHyperSparse) {
        return dim_;
    }
    // Twice the density the stage was predicted under: past it the dense
    // kernel, which does not pay the search, is the cheaper one.
    return std::max<Index>(
        1, static_cast<Index>(2.0 * kHyperSparseMaxDensity * static_cast<Real>(dim_)));
}

void SparseLU::pruneSeeds(std::span<Real> x, std::vector<Index>& pattern) const {
    if (solve_drop_tol_ == 0.0) {
        return;
    }
    work_.count(static_cast<uint64_t>(pattern.size()));
    std::erase_if(pattern, [&](Index step) {
        if (std::abs(x[step]) > solve_drop_tol_) {
            return false;
        }
        x[step] = 0.0;
        return true;
    });
}

bool SparseLU::useHyperSparse(SolveStage stage, std::size_t nnz) const {
    if (solve_kernel_ != SolveKernel::Auto) {
        return solve_kernel_ == SolveKernel::AlwaysHyperSparse;
    }
    if (dim_ < kHyperSparseMinDim) {
        return false;
    }
    const Real dim = static_cast<Real>(dim_);
    if (static_cast<Real>(nnz) > kHyperSparseMaxDensity * dim) {
        return false;
    }
    // A fresh factorization has no prediction yet: the input's size decided.
    const Real predicted = ema_density_[stage];
    return predicted <= 0.0 || predicted < kHyperSparseMaxDensity;
}

void SparseLU::recordDensity(SolveStage stage, std::size_t nnz) const {
    const Real density = static_cast<Real>(nnz) / static_cast<Real>(std::max<Index>(dim_, 1));
    ema_density_[stage] = kEmaAlpha * density + (1.0 - kEmaAlpha) * ema_density_[stage];
}

void SparseLU::countStage(SolveStage stage, bool hyper, std::span<const Real> work,
                          std::span<const Index> pattern) const {
    SolveStats::Stage& st = solve_stats_->stages[stage];
    ++st.solves;
    st.hyper += hyper ? 1 : 0;
    st.result += pattern.size();
    const bool in_l = stage == kStageFtranL || stage == kStageBtranLTranspose;
    const bool l_dots = stage == kStageBtranLTranspose && !ltranspose_rows_;
    for (const Index s : pattern) {
        const Real v = std::abs(work[s]);
        st.tiny += v != 0.0 && v <= 1e-14 ? 1 : 0;
        uint64_t len = 0;
        if (stage == kStageBtranLTranspose && ltranspose_rows_) {
            len = static_cast<uint64_t>(eta_rev_start_[s + 1] - eta_rev_start_[s]);
        } else if (in_l) {
            len = static_cast<uint64_t>(eta_start_[s + 1] - eta_start_[s]);
        } else if (stage == kStageFtranU) {
            len = static_cast<uint64_t>(ucol_end_[s] - ucol_start_[s]);
        } else {
            len = static_cast<uint64_t>(u_end_[s] - u_start_[s]);
        }
        // By column the L^-T stage takes dot products, over every step it
        // reaches.
        if (l_dots ? hyper : v != 0.0) {
            st.entries += len;
        }
        if (hyper) {
            st.reach_edges += stage == kStageBtranLTranspose
                                  ? static_cast<uint64_t>(eta_rev_start_[s + 1] - eta_rev_start_[s])
                                  : len;
        }
    }
    if (l_dots && !hyper) {
        st.entries += static_cast<uint64_t>(eta_start_[dim_]);
    }
}

bool SparseLU::reach(std::span<const Index> seeds, const Index* adj_start, const Index* adj_end,
                     const Index* adj, Index limit) const {
    newMarkEpoch();
    if (static_cast<Index>(reach_order_.size()) < dim_) {
        reach_order_.resize(static_cast<std::size_t>(dim_));
        reach_stack_.resize(static_cast<std::size_t>(dim_));
    }
    // A node is finished, and is on the stack, at most once, so neither array
    // outgrows dim_. The node being scanned stays in locals, off the stack.
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    Index* order = reach_order_.data();
    ReachFrame* stack = reach_stack_.data();
    Index finished = 0;
    Index reached = 0;
    Index depth = 0;
    Index p = 0;
    Index end = 0;
    // Successors of the nodes entered; all of them scanned unless it gives up.
    uint64_t edges = 0;
    bool complete = true;
    for (Index seed : seeds) {
        if (mark[seed] == id) {
            continue;
        }
        mark[seed] = id;
        if (++reached > limit) {
            complete = false;
            break;
        }
        Index node = seed;
        p = adj_start[node];
        end = adj_end[node];
        edges += static_cast<uint64_t>(end - p);
        while (true) {
            Index next = -1;
            while (p < end) {
                const Index cand = adj[p++];
                if (mark[cand] != id) {
                    next = cand;
                    break;
                }
            }
            if (next < 0) {
                // Every successor is done: node finishes (postorder).
                order[finished++] = node;
                if (depth == 0) {
                    break;
                }
                --depth;
                node = stack[depth].node;
                p = stack[depth].pos;
                end = adj_end[node];
                continue;
            }
            mark[next] = id;
            if (++reached > limit) {
                complete = false;
                break;
            }
            const Index next_start = adj_start[next];
            const Index next_end = adj_end[next];
            if (next_start == next_end) {
                // No successors (most of L's nodes on pds-20): finished
                // already, without a trip over the stack.
                order[finished++] = next;
                continue;
            }
            edges += static_cast<uint64_t>(next_end - next_start);
            stack[depth++] = {node, p};
            node = next;
            p = next_start;
            end = next_end;
        }
        if (!complete) {
            // Given up inside node: what it and the stacked nodes have left
            // was not scanned, so it is not work done.
            edges -= static_cast<uint64_t>(end - p);
            while (depth > 0) {
                --depth;
                edges -= static_cast<uint64_t>(adj_end[stack[depth].node] - stack[depth].pos);
            }
            break;
        }
    }
    reach_count_ = finished;
    work_.count(static_cast<uint64_t>(reached) + edges);
    return complete;
}

namespace {

// pattern := the positions where x is nonzero.
void scanPattern(std::span<const Real> x, std::vector<Index>& pattern) {
    pattern.clear();
    const auto n = static_cast<Index>(x.size());
    for (Index i = 0; i < n; ++i) {
        if (x[i] != 0.0) {
            pattern.push_back(i);
        }
    }
}

}  // namespace

void SparseLU::solveLStage(std::span<Real> work, std::vector<Index>& pattern) const {
    const bool hyper =
        useHyperSparse(kStageFtranL, pattern.size()) &&
        reach(pattern, eta_start_.data(), eta_start_.data() + 1, eta_target_.data(), reachLimit());
    if (hyper) {
        // Reverse postorder: each step before the later steps its eta feeds.
        const Index* order = reach_order_.data();
        uint64_t edges = 0;
        for (Index i = reach_count_ - 1; i >= 0; --i) {
            const Index step = order[i];
            const Real wk = work[step];
            if (std::abs(wk) <= solve_drop_tol_) {
                work[step] = 0.0;
                continue;
            }
            const Index end = eta_start_[step + 1];
            edges += static_cast<uint64_t>(end - eta_start_[step]);
            for (Index k = eta_start_[step]; k < end; ++k) {
                work[eta_target_[k]] -= eta_value_[k] * wk;
            }
        }
        work_.count(edges + static_cast<uint64_t>(reach_count_));
        pattern.assign(order, order + reach_count_);
    } else {
        solveLDense(work);
        scanPattern(work, pattern);
    }
    recordDensity(kStageFtranL, pattern.size());
    if (solve_stats_ != nullptr) {
        countStage(kStageFtranL, hyper, work, pattern);
    }
}

void SparseLU::solveUStage(std::span<Real> work, std::vector<Index>& pattern) const {
    const bool hyper =
        useHyperSparse(kStageFtranU, pattern.size()) &&
        reach(pattern, ucol_start_.data(), ucol_end_.data(), ucol_row_.data(), reachLimit());
    if (hyper) {
        // Column-oriented back substitution: x_j final, then scattered into
        // the earlier rows of column j. Reverse postorder puts j before them.
        const Index* order = reach_order_.data();
        uint64_t edges = 0;
        for (Index i = reach_count_ - 1; i >= 0; --i) {
            const Index col = order[i];
            if (std::abs(work[col]) <= solve_drop_tol_) {
                work[col] = 0.0;
                continue;
            }
            work[col] *= u_diag_inv_[col];
            const Real xj = work[col];
            if (xj == 0.0) {
                continue;
            }
            const Index end = ucol_end_[col];
            edges += static_cast<uint64_t>(end - ucol_start_[col]);
            for (Index k = ucol_start_[col]; k < end; ++k) {
                work[ucol_row_[k]] -= ucol_val_[k] * xj;
            }
        }
        work_.count(edges + static_cast<uint64_t>(reach_count_));
        pattern.assign(order, order + reach_count_);
    } else if (forrest_tomlin_) {
        // Under FT the U stage carries the fill PF leaves to its etas, so its
        // dense case is common and skipping zero columns pays (#547). PF keeps
        // the row-oriented kernel and its summation order.
        solveUColumnsDense(work, pattern);
    } else {
        solveU(work);
        scanPattern(work, pattern);
    }
    recordDensity(kStageFtranU, pattern.size());
    if (solve_stats_ != nullptr) {
        countStage(kStageFtranU, hyper, work, pattern);
    }
}

void SparseLU::solveUTransposeStage(std::span<Real> work, std::vector<Index>& pattern) const {
    const bool hyper = useHyperSparse(kStageBtranUTranspose, pattern.size()) &&
                       reach(pattern, u_start_.data(), u_end_.data(), u_col_.data(), reachLimit());
    if (hyper) {
        // Forward substitution with U^T by rows: z_s final, then scattered
        // into the later columns of row s.
        const Index* order = reach_order_.data();
        uint64_t edges = 0;
        for (Index i = reach_count_ - 1; i >= 0; --i) {
            const Index step = order[i];
            if (std::abs(work[step]) <= solve_drop_tol_) {
                work[step] = 0.0;
                continue;
            }
            work[step] *= u_diag_inv_[step];
            const Real val = work[step];
            if (val == 0.0) {
                continue;
            }
            const Index end = u_end_[step];
            edges += static_cast<uint64_t>(end - u_start_[step]);
            for (Index k = u_start_[step]; k < end; ++k) {
                work[u_col_[k]] -= u_val_[k] * val;
            }
        }
        work_.count(edges + static_cast<uint64_t>(reach_count_));
        pattern.assign(order, order + reach_count_);
    } else {
        solveUTranspose(work);
        scanPattern(work, pattern);
    }
    recordDensity(kStageBtranUTranspose, pattern.size());
    if (solve_stats_ != nullptr) {
        countStage(kStageBtranUTranspose, hyper, work, pattern);
    }
}

void SparseLU::solveLTransposeStage(std::span<Real> work, std::vector<Index>& pattern) const {
    const bool hyper = useHyperSparse(kStageBtranLTranspose, pattern.size()) &&
                       reach(pattern, eta_rev_start_.data(), eta_rev_start_.data() + 1,
                             eta_rev_src_.data(), reachLimit());
    if (hyper && ltranspose_rows_) {
        // Each step's value is final once the later steps that reach it are
        // done, then scattered along its row of L.
        const Index* order = reach_order_.data();
        const Index* start = eta_rev_start_.data();
        const Index* src = eta_rev_src_.data();
        const Real* value = eta_rev_value_.data();
        uint64_t edges = 0;
        for (Index i = reach_count_ - 1; i >= 0; --i) {
            const Index step = order[i];
            const Real v = work[step];
            if (std::abs(v) <= solve_drop_tol_) {
                work[step] = 0.0;
                continue;
            }
            const Index end = start[step + 1];
            edges += static_cast<uint64_t>(end - start[step]);
            for (Index k = start[step]; k < end; ++k) {
                work[src[k]] -= value[k] * v;
            }
        }
        work_.count(edges + static_cast<uint64_t>(reach_count_));
        pattern.assign(order, order + reach_count_);
    } else if (hyper) {
        // Step s takes the dot of its eta with its (later) targets, so every
        // target comes first: the reach runs over the reverse eta graph.
        const Index* order = reach_order_.data();
        uint64_t edges = 0;
        for (Index i = reach_count_ - 1; i >= 0; --i) {
            const Index step = order[i];
            const Index end = eta_start_[step + 1];
            edges += static_cast<uint64_t>(end - eta_start_[step]);
            Real sum = 0.0;
            for (Index k = eta_start_[step]; k < end; ++k) {
                sum += eta_value_[k] * work[eta_target_[k]];
            }
            const Real v = work[step] - sum;
            work[step] = std::abs(v) <= solve_drop_tol_ ? 0.0 : v;
        }
        work_.count(edges + static_cast<uint64_t>(reach_count_));
        pattern.assign(order, order + reach_count_);
    } else if (ltranspose_rows_) {
        solveLTransposeRowsDense(work, pattern);
    } else {
        solveLTransposeDense(work);
        scanPattern(work, pattern);
    }
    recordDensity(kStageBtranLTranspose, pattern.size());
    if (solve_stats_ != nullptr) {
        countStage(kStageBtranLTranspose, hyper, work, pattern);
    }
}

// --------------------------------------------------------------------------
//  FTRAN: solve B*x = b
// --------------------------------------------------------------------------

void SparseLU::ftran(std::span<Real> rhs) const {
    assert(static_cast<Index>(rhs.size()) == dim_);
    scanPattern(rhs, api_pattern_);
    work_.count(static_cast<uint64_t>(dim_));
    ftranSparse(rhs, api_pattern_);
}

void SparseLU::ftranSparse(std::span<Real> rhs, std::vector<Index>& pattern) const {
    ftranSparse(rhs, pattern, Spike::Discard);
}

void SparseLU::ftranSparse(std::span<Real> rhs, std::vector<Index>& pattern, Spike spike) const {
    assert(static_cast<Index>(rhs.size()) == dim_);
    if (observer_ != nullptr) {
        observer_->onFtran(rhs, pattern, spike == Spike::Keep);
    }

    if (mixed_precision_active_ && ir_matrix_ != nullptr) {
        ftranMixed(rhs);
        scanPattern(rhs, pattern);
        return;
    }

    // B = P^T * L * U * Q^T, so B^{-1} = Q * U^{-1} * L^{-1} * P.
    // With product-form updates: B'^{-1} = E_n^{-1} * ... * E_1^{-1} * B^{-1}.
    // So x = E_n^{-1} * ... * E_1^{-1} * Q * U^{-1} * L^{-1} * P * b.
    if (static_cast<Index>(solve_work_.size()) < dim_) {
        solve_work_.resize(static_cast<std::size_t>(dim_), 0.0);
    }
    std::span<Real> work(solve_work_.data(), static_cast<std::size_t>(dim_));
    std::vector<Index>& steps = stage_pattern_;

    // Step 1: w = P * b, moving b out of rhs (a listed zero is dropped).
    steps.clear();
    for (Index row : pattern) {
        const Real v = rhs[row];
        if (v != 0.0) {
            rhs[row] = 0.0;
            const Index step = row_perm_inv_[row];
            work[step] = v;
            steps.push_back(step);
        }
    }

    // Steps 2-3: L^{-1}, then U^{-1}. Under the Forrest-Tomlin update,
    // B = P^T L R_1^{-1} ... R_k^{-1} U Q^T, so the row etas come between,
    // and what they leave is the spike an update of this column puts in U.
    solveLStage(work, steps);
    if (forrest_tomlin_) {
        applyRowEtas(work, steps);
        if (spike == Spike::Keep) {
            spike_idx_.clear();
            spike_val_.clear();
            for (Index step : steps) {
                if (std::abs(work[step]) > solve_drop_tol_) {
                    spike_idx_.push_back(step);
                    spike_val_.push_back(work[step]);
                }
            }
            spike_gen_ = factor_gen_;
            work_.count(static_cast<uint64_t>(steps.size()));
        }
    }
    pruneSeeds(work, steps);
    solveUStage(work, steps);

    // Step 4: x = Q * y, leaving the scratch all zero again.
    pattern.clear();
    for (Index step : steps) {
        const Real v = work[step];
        if (v != 0.0) {
            work[step] = 0.0;
            const Index pos = col_perm_[step];
            rhs[pos] = v;
            pattern.push_back(pos);
        }
    }
    work_.count(2 * static_cast<uint64_t>(steps.size()));

    // Step 5: Apply product-form update etas (in basis-position space).
    if (!forrest_tomlin_) {
        applyFTSparse(rhs, pattern);
    }
}

void SparseLU::ftranMixed(std::span<Real> rhs) const {
    // Mixed-precision path: solve in FP32 with FP64 iterative refinement.
    // Factorization is in FP32 (half memory). Solves use FP32 factors, then
    // compute residual r = b - B'*x using the original FP64 matrix and FT etas,
    // and iterate: x <- x + solve32(r).
    //
    // B' = B * E_1 * ... * E_n, so B' * x = B * (E_1 * ... * E_n * x).
    // We compute z = E_1 * ... * E_n * x, then B * z from the original matrix.

    // Count work: FP32 solve + IR residual computation.
    work_.count(static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(u_nnz_) +
                static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_ +
                static_cast<uint64_t>(dim_) * 2);

    // Save original RHS for residual computation (reuse persistent buffer).
    if (static_cast<Index>(ir_rhs_save_.size()) < dim_) {
        ir_rhs_save_.resize(dim_);
    }
    std::copy(rhs.begin(), rhs.end(), ir_rhs_save_.begin());
    std::span<const Real> b_save(ir_rhs_save_.data(), static_cast<std::size_t>(dim_));

    // Initial solve in FP32.
    ftranFp32(rhs);

    // Iterative refinement loop.
    int steps_used = 0;
    if (static_cast<Index>(ir_residual_.size()) < dim_) {
        ir_residual_.resize(dim_);
    }
    if (static_cast<Index>(ir_z_.size()) < dim_) {
        ir_z_.resize(dim_);
    }
    std::span<Real> residual(ir_residual_.data(), static_cast<std::size_t>(dim_));
    std::span<Real> z(ir_z_.data(), static_cast<std::size_t>(dim_));
    for (int ir = 0; ir < kMaxRefinementSteps; ++ir) {
        // Compute z = E_1 * ... * E_n * x (undo FT updates to get original-basis coords).
        // Process from u = n-1 down to 0 (innermost E_n first, then E_{n-1}, etc.)
        // E_u * y: y[i] += d_u[i] * y[p_u] for i != p, then y[p] *= d_u[p].
        std::copy(rhs.begin(), rhs.end(), z.begin());
        for (Index u = num_updates_ - 1; u >= 0; --u) {
            Index pos = ft_pivot_pos_[u];
            Real yp = z[pos];
            if (ft_is_dense_[u] != 0) {
                Index dense_off = ft_dense_offset_[u];
                for (Index i = 0; i < dim_; ++i) {
                    if (i != pos) {
                        z[i] += ft_dense_value_[static_cast<std::size_t>(dense_off + i)] * yp;
                    }
                }
            } else {
                const Index start = ft_start_[u];
                const Index end = ft_start_[u + 1];
                for (Index k = start; k < end; ++k) {
                    z[ft_index_[k]] += ft_value_[k] * yp;
                }
            }
            z[pos] = yp * ft_pivot_val_[u];
        }

        // Compute B * z using original matrix columns.
        std::fill(residual.begin(), residual.end(), 0.0);
        for (Index j = 0; j < dim_; ++j) {
            Real zj = z[j];
            if (zj == 0.0) {
                continue;
            }
            auto colview = ir_matrix_->col(ir_basis_cols_[j]);
            for (Index k = 0; k < colview.size(); ++k) {
                Index row = colview.indices[k];
                if (row < dim_) {
                    residual[row] += colview.values[k] * zj;
                }
            }
        }

        // Residual r = b - B' * x.
        Real max_residual = 0.0;
        for (Index i = 0; i < dim_; ++i) {
            residual[i] = b_save[i] - residual[i];
            max_residual = std::max(max_residual, std::abs(residual[i]));
        }

        if (max_residual < kRefinementTol) {
            break;
        }
        ++steps_used;

        // Solve correction in FP32.
        ftranFp32(residual);

        // Update solution in FP64.
        for (Index i = 0; i < dim_; ++i) {
            rhs[i] += residual[i];
        }
    }

    // Track refinement effort for automatic fallback.
    ++ir_solves_count_;
    if (ir_solves_count_ <= 1) {
        ir_step_ema_count_ = steps_used;
    } else {
        ir_step_ema_count_ = static_cast<int>(0.3 * steps_used + 0.7 * ir_step_ema_count_ + 0.5);
    }
    if (ir_solves_count_ >= 10 && ir_step_ema_count_ >= kFallbackRefinementCount) {
        mixed_precision_active_ = false;
    }
}

// --------------------------------------------------------------------------
//  BTRAN: solve B^T*y = c
// --------------------------------------------------------------------------

void SparseLU::btran(std::span<Real> rhs) const {
    assert(static_cast<Index>(rhs.size()) == dim_);
    scanPattern(rhs, api_pattern_);
    work_.count(static_cast<uint64_t>(dim_));
    btranSparse(rhs, api_pattern_);
}

void SparseLU::btran(std::span<Real> rhs, std::vector<Index>& nonzero_rows) const {
    btran(rhs);
    nonzero_rows.clear();
    for (Index row : api_pattern_) {
        if (std::abs(rhs[row]) > kZeroTol) {
            nonzero_rows.push_back(row);
        }
    }
}

void SparseLU::btranSparse(std::span<Real> rhs, std::vector<Index>& pattern) const {
    assert(static_cast<Index>(rhs.size()) == dim_);
    if (observer_ != nullptr) {
        observer_->onBtran(rhs, pattern);
    }

    if (mixed_precision_active_ && ir_matrix_ != nullptr) {
        btranMixed(rhs);
        scanPattern(rhs, pattern);
        return;
    }

    // B'^{-T} = B^{-T} * E_1^{-T} * ... * E_n^{-T}, and
    // B^{-T} = (Q U^{-1} L^{-1} P)^T = P^T L^{-T} U^{-T} Q^T, so
    // y = P^T * L^{-T} * U^{-T} * Q^T * (E_1^{-T} * ... * E_n^{-T} * c).

    // Step 1: Apply FT etas transpose in reverse (in basis-position space).
    if (!forrest_tomlin_) {
        applyFTTransposeSparse(rhs, pattern);
    }

    // Step 2: w = Q^T * rhs, moving it out of rhs. w[step] = rhs[col_perm[step]].
    if (static_cast<Index>(solve_work_.size()) < dim_) {
        solve_work_.resize(static_cast<std::size_t>(dim_), 0.0);
    }
    std::span<Real> work(solve_work_.data(), static_cast<std::size_t>(dim_));
    std::vector<Index>& steps = stage_pattern_;
    steps.clear();
    Real unit_val = 0.0;
    for (Index pos : pattern) {
        const Real v = rhs[pos];
        if (v != 0.0) {
            rhs[pos] = 0.0;
            const Index step = col_perm_inv_[pos];
            work[step] = v;
            steps.push_back(step);
            unit_val = v;
        }
    }

    // Steps 3-4: U^{-T}, then L^{-T}. Under the Forrest-Tomlin update the
    // row etas come between, newest first. A unit rhs e_p keeps U^-T e_p,
    // which the update of position p stores as its row eta.
    const Index unit_step = steps.size() == 1 ? steps[0] : -1;
    solveUTransposeStage(work, steps);
    if (forrest_tomlin_) {
        // The drop tolerance is absolute: under a right-hand side below 1 it
        // would take more out of U^-T e_p than that, so such a row is not
        // kept and the update computes its own.
        if (unit_step >= 0 && (solve_drop_tol_ == 0.0 || std::abs(unit_val) >= 1.0)) {
            const Real scale = 1.0 / unit_val;
            ep_idx_.clear();
            ep_val_.clear();
            for (Index step : steps) {
                if (work[step] != 0.0) {
                    ep_idx_.push_back(step);
                    ep_val_.push_back(work[step] * scale);
                }
            }
            ep_step_ = unit_step;
            ep_gen_ = factor_gen_;
            work_.count(static_cast<uint64_t>(steps.size()));
        }
        applyRowEtasTranspose(work, steps);
    }
    pruneSeeds(work, steps);
    solveLTransposeStage(work, steps);

    // Step 5: y = P^T * work: rhs[row_perm[step]] = work[step], leaving the
    // scratch all zero again.
    pattern.clear();
    for (Index step : steps) {
        const Real v = work[step];
        if (v != 0.0) {
            work[step] = 0.0;
            const Index row = row_perm_[step];
            rhs[row] = v;
            pattern.push_back(row);
        }
    }
    work_.count(2 * static_cast<uint64_t>(steps.size()));
    if (observer_ != nullptr) {
        observer_->onBtranResult(rhs, pattern);
    }
}

void SparseLU::btranMixed(std::span<Real> rhs) const {
    // Mixed-precision path: solve B'^T y = c in FP32 with FP64 iterative refinement.
    // B'^T = E_n^T * ... * E_1^T * B^T.
    // Residual: r = c - B'^T * y = c - E_n^T * ... * E_1^T * B^T * y.
    // First compute w = B^T * y using original matrix, then apply E^T etas.

    // Count work: FP32 solve + IR residual computation.
    work_.count(static_cast<uint64_t>(eta_index_.size()) + static_cast<uint64_t>(u_nnz_) +
                static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_ +
                static_cast<uint64_t>(dim_) * 2);

    // Save original RHS (reuse persistent buffer).
    if (static_cast<Index>(ir_rhs_save_.size()) < dim_) {
        ir_rhs_save_.resize(dim_);
    }
    std::copy(rhs.begin(), rhs.end(), ir_rhs_save_.begin());
    std::span<const Real> c_save(ir_rhs_save_.data(), static_cast<std::size_t>(dim_));

    // Initial solve in FP32.
    btranFp32(rhs);

    // Iterative refinement loop.
    int steps_used = 0;
    if (static_cast<Index>(ir_residual_.size()) < dim_) {
        ir_residual_.resize(dim_);
    }
    std::span<Real> residual(ir_residual_.data(), static_cast<std::size_t>(dim_));
    for (int ir = 0; ir < kMaxRefinementSteps; ++ir) {
        // Compute w = B^T * y using original matrix.
        // (B^T * y)[j] = col(basis_cols[j])^T * y.
        for (Index j = 0; j < dim_; ++j) {
            Real dot = 0.0;
            auto colview = ir_matrix_->col(ir_basis_cols_[j]);
            for (Index k = 0; k < colview.size(); ++k) {
                Index row = colview.indices[k];
                if (row < dim_) {
                    dot += colview.values[k] * rhs[row];
                }
            }
            residual[j] = dot;
        }

        // Apply E_n^T * ... * E_1^T to w.
        // E_u^T * z: z[p] = d[p] * z[p] + sum_{i!=p} d[i] * z[i]; other z[i] unchanged.
        // Process from u = num_updates_-1 down to 0.
        for (Index u = num_updates_ - 1; u >= 0; --u) {
            Index pos = ft_pivot_pos_[u];
            Real sum = 0.0;
            if (ft_is_dense_[u] != 0) {
                Index dense_off = ft_dense_offset_[u];
                for (Index i = 0; i < dim_; ++i) {
                    if (i != pos) {
                        sum +=
                            ft_dense_value_[static_cast<std::size_t>(dense_off + i)] * residual[i];
                    }
                }
            } else {
                const Index start = ft_start_[u];
                const Index end = ft_start_[u + 1];
                for (Index k = start; k < end; ++k) {
                    sum += ft_value_[k] * residual[ft_index_[k]];
                }
            }
            residual[pos] = ft_pivot_val_[u] * residual[pos] + sum;
        }

        // Residual r = c - B'^T * y.
        Real max_residual = 0.0;
        for (Index i = 0; i < dim_; ++i) {
            residual[i] = c_save[i] - residual[i];
            max_residual = std::max(max_residual, std::abs(residual[i]));
        }

        if (max_residual < kRefinementTol) {
            break;
        }
        ++steps_used;

        // Solve correction in FP32.
        btranFp32(residual);

        // Update solution in FP64.
        for (Index i = 0; i < dim_; ++i) {
            rhs[i] += residual[i];
        }
    }

    // Track refinement effort.
    ++ir_solves_count_;
    if (ir_solves_count_ <= 1) {
        ir_step_ema_count_ = steps_used;
    } else {
        ir_step_ema_count_ = static_cast<int>(0.3 * steps_used + 0.7 * ir_step_ema_count_ + 0.5);
    }
    if (ir_solves_count_ >= 10 && ir_step_ema_count_ >= kFallbackRefinementCount) {
        mixed_precision_active_ = false;
    }
}

// --------------------------------------------------------------------------
//  Forrest-Tomlin update
// --------------------------------------------------------------------------

void SparseLU::update(Index pivot_pos, std::span<const Index> indices,
                      std::span<const Real> values) {
    assert(pivot_pos >= 0 && pivot_pos < dim_);

    // Product-form update: compute d = B^{-1} * a_q (FTRAN the new column).
    // Then store eta vector: E such that E * d = e_{pivot_pos}.
    // E^{-1} * x: x[pivot_pos] = (x[pivot_pos] - sum_{i!=p} d[i]*x[i]) / d[p]

    // Build the new column in the update workspace, which is zero outside
    // update_touched_ (the last update's column).
    if (static_cast<Index>(update_work_.size()) < dim_) {
        update_work_.resize(static_cast<std::size_t>(dim_), 0.0);
    }
    for (Index idx : update_touched_) {
        update_work_[static_cast<std::size_t>(idx)] = 0.0;
    }
    update_touched_.clear();
    std::span<Real> d(update_work_.data(), static_cast<std::size_t>(dim_));
    for (Index k = 0; k < static_cast<Index>(indices.size()); ++k) {
        const Index row = indices[k];
        if (row >= 0 && row < dim_ && values[k] != 0.0) {
            if (d[row] == 0.0) {
                update_touched_.push_back(row);
            }
            d[row] = values[k];
        }
    }

    // FTRAN through current factorization (including existing updates).
    ftranSparse(d, update_touched_, Spike::Keep);

    updateFromFtranColumn(pivot_pos, d, update_touched_, Spike::Keep);
}

void SparseLU::updateFromFtranColumn(Index pivot_pos, std::span<const Real> transformed_col) {
    assert(static_cast<Index>(transformed_col.size()) == dim_);
    scanPattern(transformed_col, api_pattern_);
    work_.count(static_cast<uint64_t>(dim_));
    updateFromFtranColumn(pivot_pos, transformed_col, api_pattern_);
}

void SparseLU::updateFromFtranColumn(Index pivot_pos, std::span<const Real> transformed_col,
                                     std::span<const Index> pattern, Spike spike) {
    assert(pivot_pos >= 0 && pivot_pos < dim_);
    assert(static_cast<Index>(transformed_col.size()) == dim_);
    if (observer_ != nullptr) {
        observer_->onUpdate(pivot_pos);
    }
#ifndef NDEBUG
    // A repeated position would store its eta entry twice.
    newMarkEpoch();
    for (Index i : pattern) {
        assert(sparse_epoch_[static_cast<std::size_t>(i)] != sparse_epoch_id_);
        sparse_epoch_[static_cast<std::size_t>(i)] = sparse_epoch_id_;
    }
#endif
    if (forrest_tomlin_) {
        updateForrestTomlin(pivot_pos, transformed_col, pattern, spike);
        return;
    }

    // d[pivot_pos] is the pivot element.
    Real pivot_val = transformed_col[pivot_pos];
    if (std::abs(pivot_val) < kZeroTol) {
        pivot_val = (pivot_val >= 0.0) ? kZeroTol : -kZeroTol;
    }
    const Real drop_tol = ft_drop_tol_;

    Index update_nnz = 0;
    for (Index i : pattern) {
        if (i != pivot_pos && std::abs(transformed_col[i]) > drop_tol) {
            ++update_nnz;
        }
    }

    const bool use_dense_store =
        dim_ >= kFtDenseMinDim &&
        update_nnz >= static_cast<Index>(kFtDenseThreshold * static_cast<Real>(dim_));

    // Row-wise bookkeeping (see ft_row_head_). The eta holds no entry at its
    // own pivot position, so the pivot's row head is the same before and
    // after its entries are added.
    const Index eta = num_updates_;
    const auto pivot_sz = static_cast<std::size_t>(pivot_pos);
    ft_prev_pivot_.push_back(ft_last_pivot_[pivot_sz]);
    ft_pivot_head_.push_back(ft_row_head_[pivot_sz]);
    ft_last_pivot_[pivot_sz] = eta;

    if (use_dense_store) {
        Index dense_off = static_cast<Index>(ft_dense_value_.size());
        ft_dense_offset_.push_back(dense_off);
        ft_is_dense_.push_back(1);
        ft_dense_value_.resize(static_cast<std::size_t>(dense_off + dim_), 0.0);
        for (Index i : pattern) {
            if (i == pivot_pos) {
                continue;
            }
            const Real v = transformed_col[i];
            if (std::abs(v) > drop_tol) {
                ft_dense_value_[static_cast<std::size_t>(dense_off + i)] = v;
                max_u_entry_ = std::max(max_u_entry_, std::abs(v));
            }
        }
        ft_dense_nnz_ += static_cast<uint64_t>(update_nnz);
    } else {
        ft_dense_offset_.push_back(-1);
        ft_is_dense_.push_back(0);
        // Store eta: non-pivot entries of d.
        for (Index i : pattern) {
            if (i == pivot_pos) {
                continue;
            }
            const Real v = transformed_col[i];
            if (std::abs(v) > drop_tol) {
                const auto i_sz = static_cast<std::size_t>(i);
                ft_row_next_.push_back(ft_row_head_[i_sz]);
                ft_row_head_[i_sz] = static_cast<Index>(ft_index_.size());
                ft_entry_eta_.push_back(eta);
                ft_index_.push_back(i);
                ft_value_.push_back(v);
                max_u_entry_ = std::max(max_u_entry_, std::abs(v));
            }
        }
    }

    ft_start_.push_back(static_cast<Index>(ft_index_.size()));
    ft_pivot_pos_.push_back(pivot_pos);
    ft_pivot_val_.push_back(pivot_val);
    ft_pivot_inv_.push_back(1.0 / pivot_val);

    // Maintain FP32 copies for mixed-precision solves.
    if (mixed_precision_active_) {
        // Extend FP32 sparse FT values to match FP64 ft_value_.
        while (ft_value_f32_.size() < ft_value_.size()) {
            ft_value_f32_.push_back(static_cast<float>(ft_value_[ft_value_f32_.size()]));
        }
        ft_pivot_val_f32_.push_back(static_cast<float>(pivot_val));
        ft_pivot_inv_f32_.push_back(static_cast<float>(1.0 / pivot_val));
        // Extend FP32 dense FT values to match FP64 ft_dense_value_.
        while (ft_dense_value_f32_.size() < ft_dense_value_.size()) {
            ft_dense_value_f32_.push_back(
                static_cast<float>(ft_dense_value_[ft_dense_value_f32_.size()]));
        }
    }

    max_u_entry_ = std::max(max_u_entry_, std::abs(pivot_val));

    // Count work: reading the column's pattern for eta storage.
    work_.count(static_cast<uint64_t>(pattern.size()));

    ++num_updates_;
}

bool SparseLU::rollBackUpdates(const UpdateMark& mark) {
    // A Forrest-Tomlin update moves factor_gen_ too.
    if (mark.factor_gen != factor_gen_ || mark.num_updates > num_updates_) {
        return false;
    }
    work_.count(static_cast<uint64_t>(num_updates_ - mark.num_updates));
    while (num_updates_ > mark.num_updates) {
        const auto u = static_cast<std::size_t>(--num_updates_);
        const auto first = static_cast<std::size_t>(ft_start_[u]);
        work_.count(static_cast<uint64_t>(ft_index_.size() - first));
        // Newest entry first, so each is its row's head when it goes.
        for (std::size_t k = ft_index_.size(); k-- > first;) {
            ft_row_head_[static_cast<std::size_t>(ft_index_[k])] = ft_row_next_[k];
        }
        ft_index_.resize(first);
        ft_value_.resize(first);
        ft_row_next_.resize(first);
        ft_entry_eta_.resize(first);
        ft_start_.pop_back();

        if (ft_is_dense_[u] != 0) {
            const auto dense_first = static_cast<std::size_t>(ft_dense_offset_[u]);
            ft_dense_nnz_ -= static_cast<uint64_t>(
                std::count_if(ft_dense_value_.begin() + static_cast<std::ptrdiff_t>(dense_first),
                              ft_dense_value_.end(), [](Real v) { return v != 0.0; }));
            ft_dense_value_.resize(dense_first);
        }
        ft_is_dense_.pop_back();
        ft_dense_offset_.pop_back();

        ft_last_pivot_[static_cast<std::size_t>(ft_pivot_pos_[u])] = ft_prev_pivot_[u];
        ft_prev_pivot_.pop_back();
        ft_pivot_head_.pop_back();
        ft_pivot_pos_.pop_back();
        ft_pivot_val_.pop_back();
        ft_pivot_inv_.pop_back();
    }
    if (mixed_precision_active_) {
        ft_value_f32_.resize(ft_value_.size());
        ft_pivot_val_f32_.resize(ft_pivot_val_.size());
        ft_pivot_inv_f32_.resize(ft_pivot_inv_.size());
        ft_dense_value_f32_.resize(ft_dense_value_.size());
    }
    update_solve_work_ = mark.update_solve_work;
    max_u_entry_ = mark.max_u_entry;
    return true;
}

// --------------------------------------------------------------------------
//  Forrest-Tomlin update (#543), after HiGHS 1.16's HFactor::updateFT,
//  ftranFT and btranFT.
// --------------------------------------------------------------------------
//
// After k updates the factors are B = P^T L R_1^{-1} ... R_k^{-1} U Q^T,
// with U upper triangular in its pivot order (u_order_). Replacing basis position p (step
// s = col_perm_inv_[p]) by a_q replaces column s of U by the spike
// sigma = R_k ... R_1 L^-1 P a_q. Moving s last in U's pivot order leaves
// one row out of place: row s, whose old off-diagonals now sit left of the
// diagonal. The row eta R_{k+1} = I - e_s r^T with r_i = -pivot * ep_i
// (ep = U^-T e_s, pivot = U(s,s), i != s) cancels them, since
// pivot * ep^T U = e_s^T * pivot, and leaves the new diagonal
// pivot * ep^T sigma = pivot * alpha_q, alpha_q = (B^-1 a_q)_p.

void SparseLU::applyRowEtas(std::span<Real> x, std::vector<Index>& pattern) const {
    const auto count = static_cast<Index>(fr_pivot_.size());
    if (count == 0) {
        return;
    }
    newMarkEpoch();
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    for (Index i : pattern) {
        mark[i] = id;
    }
    // Each eta's sum is one dependent add per entry, so this runs at the
    // add's latency (~3 cycles an entry on pilot87). Four partial sums halve
    // that but round differently, and moved the panel's paths for no net
    // gain (#552).
    for (Index r = 0; r < count; ++r) {
        Real sum = 0.0;
        const Index end = fr_start_[r + 1];
        for (Index k = fr_start_[r]; k < end; ++k) {
            sum += fr_value_[k] * x[fr_index_[k]];
        }
        if (sum == 0.0) {
            continue;
        }
        const Index s = fr_pivot_[r];
        x[s] -= sum;
        if (mark[s] != id) {
            mark[s] = id;
            pattern.push_back(s);
        }
    }
    const uint64_t touched =
        static_cast<uint64_t>(fr_index_.size()) + static_cast<uint64_t>(count) + pattern.size();
    work_.count(touched);
    if (solve_stats_ != nullptr) {
        solve_stats_->row_eta_entries += fr_index_.size();
    }
    // U's growth since factorize() stands in for what the spikes add to this
    // solve's U pass.
    update_solve_work_ += touched + static_cast<uint64_t>(std::max<Index>(0, u_nnz_ - u_nnz_base_));
}

void SparseLU::applyRowEtasTranspose(std::span<Real> x, std::vector<Index>& pattern) const {
    const auto count = static_cast<Index>(fr_pivot_.size());
    if (count == 0) {
        return;
    }
    newMarkEpoch();
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    for (Index i : pattern) {
        mark[i] = id;
    }
    uint64_t touched = static_cast<uint64_t>(count) + pattern.size();
    // Locals, not members: the pattern's push_back could alias them, and the
    // loop would reload both arrays' data pointers for every entry.
    const Index* start = fr_start_.data();
    const Index* index = fr_index_.data();
    const Real* value = fr_value_.data();
    const Index* pivot = fr_pivot_.data();
    Real* xs = x.data();
    for (Index r = count - 1; r >= 0; --r) {
        const Real m = xs[pivot[r]];
        if (m == 0.0) {
            continue;
        }
        const Index end = start[r + 1];
        touched += static_cast<uint64_t>(end - start[r]);
        for (Index k = start[r]; k < end; ++k) {
            const Index i = index[k];
            xs[i] -= m * value[k];
            if (mark[i] != id) {
                mark[i] = id;
                pattern.push_back(i);
            }
        }
        if (solve_stats_ != nullptr) {
            solve_stats_->row_eta_entries += static_cast<uint64_t>(end - start[r]);
        }
    }
    work_.count(touched);
    update_solve_work_ += touched + static_cast<uint64_t>(std::max<Index>(0, u_nnz_ - u_nnz_base_));
}

void SparseLU::computeSpikeFromColumn(std::span<const Real> d, std::span<const Index> pattern) {
    // sigma = U y with y = Q^T d: d is B^-1 a_q, so U^-1 sigma = y.
    newMarkEpoch();
    const MarkEpoch id = sparse_epoch_id_;
    MarkEpoch* mark = sparse_epoch_.data();
    Real* sc = ft_scratch_.data();
    ft_pattern_.clear();
    const auto add = [&](Index i, Real v) {
        if (mark[i] != id) {
            mark[i] = id;
            ft_pattern_.push_back(i);
        }
        sc[i] += v;
    };
    uint64_t touched = pattern.size();
    for (Index pos : pattern) {
        const Real y = d[pos];
        if (y == 0.0) {
            continue;
        }
        const Index j = col_perm_inv_[pos];
        add(j, u_diag_[j] * y);
        const Index end = ucol_end_[j];
        touched += static_cast<uint64_t>(end - ucol_start_[j]);
        for (Index k = ucol_start_[j]; k < end; ++k) {
            add(ucol_row_[k], ucol_val_[k] * y);
        }
    }
    spike_idx_.clear();
    spike_val_.clear();
    for (Index i : ft_pattern_) {
        if (sc[i] != 0.0) {
            spike_idx_.push_back(i);
            spike_val_.push_back(sc[i]);
        }
        sc[i] = 0.0;
    }
    spike_gen_ = factor_gen_;
    work_.count(touched + 2 * ft_pattern_.size());
}

void SparseLU::computeRowEp(Index step) {
    std::span<Real> work(solve_work_.data(), static_cast<std::size_t>(dim_));
    work[step] = 1.0;
    ft_pattern_.assign(1, step);
    // A unit solve inside the update is no BTRAN: keep it out of the density
    // that picks the kernel for the next real one.
    const Real density = ema_density_[kStageBtranUTranspose];
    solveUTransposeStage(work, ft_pattern_);
    ema_density_[kStageBtranUTranspose] = density;
    ep_idx_.clear();
    ep_val_.clear();
    for (Index i : ft_pattern_) {
        if (work[i] != 0.0) {
            ep_idx_.push_back(i);
            ep_val_.push_back(work[i]);
        }
        work[i] = 0.0;
    }
    ep_step_ = step;
    ep_gen_ = factor_gen_;
    work_.count(2 * ft_pattern_.size());
}

void SparseLU::insertURowEntry(Index row, Index col, Real val) {
    if (u_space_[row] == 0) {
        // HiGHS's growth: the row moves to the end with room for 10% more
        // entries plus 5; its old slots go dead.
        const Index start = u_start_[row];
        const Index count = u_end_[row] - start;
        const auto new_start = static_cast<Index>(u_col_.size());
        const auto new_space = static_cast<Index>(static_cast<Real>(count) * 1.1) + 5;
        const auto new_size = static_cast<std::size_t>(new_start + new_space);
        u_col_.resize(new_size, -1);
        u_val_.resize(new_size, 0.0);
        std::copy_n(u_col_.begin() + start, count, u_col_.begin() + new_start);
        std::copy_n(u_val_.begin() + start, count, u_val_.begin() + new_start);
        std::fill_n(u_col_.begin() + start, count, -1);
        u_start_[row] = new_start;
        u_end_[row] = new_start + count;
        u_space_[row] = new_space - count;
        work_.count(static_cast<uint64_t>(count));
    }
    --u_space_[row];
    const Index put = u_end_[row]++;
    u_col_[put] = col;
    u_val_[put] = val;
}

void SparseLU::updateForrestTomlin(Index pivot_pos, std::span<const Real> d,
                                   std::span<const Index> pattern, Spike spike) {
    const Index s = col_perm_inv_[pivot_pos];
    if (spike != Spike::Keep || spike_gen_ != factor_gen_) {
        computeSpikeFromColumn(d, pattern);
    }
    if (ep_step_ != s || ep_gen_ != factor_gen_) {
        computeRowEp(s);
    }
    // No drop tolerance here (see setFtDropTolerance): on greenbea a 1e-12
    // drop took B^-1 B - I to 4e4 at a 300-update window and the iteration
    // count from 26k to 93k (#544).
    const Real pivot = u_diag_[s];
    Real alpha = d[pivot_pos];
    bool unstable = ft_force_unstable_;
    ft_force_unstable_ = false;
    if (std::abs(alpha) < kZeroTol) {
        alpha = (alpha >= 0.0) ? kZeroTol : -kZeroTol;
        unstable = true;
    }

    // Stability: the new diagonal from the FTRAN pivot, pivot * alpha_q,
    // against the one the spike and ep give, pivot * ep^T sigma. Both come
    // from the same L, row etas and U, so this is a self-consistency check:
    // it catches round-off between the U^-1 and U^-T solves (and a spike or
    // ep that does not belong to this column), not factors that have drifted
    // from B. That is the dual simplex's column-against-row pivot check
    // (pivot_mismatch), as in HiGHS, whose updateFT has no check of its own.
    Real* sc = ft_scratch_.data();
    for (std::size_t k = 0; k < ep_idx_.size(); ++k) {
        sc[ep_idx_[k]] = ep_val_[k];
    }
    Real dot = 0.0;
    for (std::size_t k = 0; k < spike_idx_.size(); ++k) {
        dot += sc[spike_idx_[k]] * spike_val_[k];
    }
    for (Index i : ep_idx_) {
        sc[i] = 0.0;
    }
    const Real new_diag = pivot * alpha;
    const Real direct = pivot * dot;
    const Real scale = std::max(std::abs(new_diag), std::abs(direct));
    if (!(std::abs(new_diag - direct) <= kFtStabilityTol * scale)) {
        unstable = true;
    }
    ft_unstable_ = ft_unstable_ || unstable;
    uint64_t touched = ep_idx_.size() + spike_idx_.size();

    // Delete row s from the column-wise copy and column s from the row-wise
    // one: each entry is swapped with the last of its line.
    const Index row_begin = u_start_[s];
    const Index row_end = u_end_[s];
    for (Index k = row_begin; k < row_end; ++k) {
        const Index j = u_col_[k];
        Index find = ucol_start_[j];
        const Index last = --ucol_end_[j];
        while (ucol_row_[find] != s) {
            ++find;
        }
        assert(find <= last);
        touched += static_cast<uint64_t>(find - ucol_start_[j] + 1);
        ucol_row_[find] = ucol_row_[last];
        ucol_val_[find] = ucol_val_[last];
    }
    const Index col_begin = ucol_start_[s];
    const Index col_end = ucol_end_[s];
    for (Index k = col_begin; k < col_end; ++k) {
        const Index i = ucol_row_[k];
        Index find = u_start_[i];
        const Index last = --u_end_[i];
        ++u_space_[i];
        while (u_col_[find] != s) {
            ++find;
        }
        assert(find <= last);
        touched += static_cast<uint64_t>(find - u_start_[i] + 1);
        u_col_[find] = u_col_[last];
        u_val_[find] = u_val_[last];
        u_col_[last] = -1;
    }
    u_nnz_ -= (row_end - row_begin) + (col_end - col_begin);
    for (Index k = row_begin; k < row_end; ++k) {
        u_col_[k] = -1;
    }
    u_space_[s] += row_end - row_begin;
    u_end_[s] = row_begin;

    // Column s becomes the spike, appended at the end of the column-wise
    // copy, and goes into the rows it touches.
    ucol_start_[s] = static_cast<Index>(ucol_row_.size());
    for (std::size_t k = 0; k < spike_idx_.size(); ++k) {
        const Index i = spike_idx_[k];
        const Real v = spike_val_[k];
        if (i == s || v == 0.0) {
            continue;
        }
        ucol_row_.push_back(i);
        ucol_val_.push_back(v);
        insertURowEntry(i, s, v);
        max_u_entry_ = std::max(max_u_entry_, std::abs(v));
        ++u_nnz_;
    }
    ucol_end_[s] = static_cast<Index>(ucol_row_.size());

    // s pivots last, with the new diagonal.
    u_order_[static_cast<std::size_t>(u_slot_[s])] = -1;
    u_slot_[s] = static_cast<Index>(u_order_.size());
    u_order_.push_back(s);
    u_order_identity_ = false;
    u_diag_[s] = new_diag;
    u_diag_inv_[s] = 1.0 / new_diag;
    max_u_entry_ = std::max(max_u_entry_, std::abs(new_diag));

    // The row eta R_{k+1}.
    for (std::size_t k = 0; k < ep_idx_.size(); ++k) {
        const Index i = ep_idx_[k];
        const Real v = -ep_val_[k] * pivot;
        if (i == s || v == 0.0) {
            continue;
        }
        // A row-eta multiplier is no U entry: as in HiGHS, it does not feed
        // the growth trigger.
        fr_index_.push_back(i);
        fr_value_.push_back(v);
    }
    fr_pivot_.push_back(s);
    fr_start_.push_back(static_cast<Index>(fr_index_.size()));

    work_.count(touched + 2 * spike_idx_.size());
    ++num_updates_;
    ++factor_gen_;
}

bool SparseLU::sameFactorsForTesting(const SparseLU& other) const {
    auto sameReals = [](std::span<const Real> a, std::span<const Real> b) {
        return std::ranges::equal(a, b, [](Real x, Real y) {
            return std::bit_cast<uint64_t>(x) == std::bit_cast<uint64_t>(y);
        });
    };
    auto sameSupernode = [](const Supernode& a, const Supernode& b) {
        return a.start == b.start && a.width == b.width && a.panel_rows == b.panel_rows &&
               a.panel_offset == b.panel_offset && a.row_offset == b.row_offset;
    };
    if (dim_ != other.dim_ || row_perm_ != other.row_perm_ || col_perm_ != other.col_perm_ ||
        row_perm_inv_ != other.row_perm_inv_ || col_perm_inv_ != other.col_perm_inv_ ||
        eta_start_ != other.eta_start_ || eta_index_ != other.eta_index_ ||
        !sameReals(eta_value_, other.eta_value_) || eta_target_ != other.eta_target_ ||
        eta_rev_start_ != other.eta_rev_start_ || eta_rev_src_ != other.eta_rev_src_ ||
        !std::ranges::equal(supernodes_, other.supernodes_, sameSupernode) ||
        !sameReals(snode_panel_values_, other.snode_panel_values_) ||
        snode_panel_row_indices_ != other.snode_panel_row_indices_ ||
        !sameReals(u_diag_, other.u_diag_) || !sameReals(u_diag_inv_, other.u_diag_inv_) ||
        u_nnz_ != other.u_nnz_ || u_order_ != other.u_order_) {
        return false;
    }
    // Entries [start[k], end[k]) of v: row or column k of U.
    auto seg = []<typename T>(const std::vector<T>& v, const std::vector<Index>& start,
                              const std::vector<Index>& end, std::size_t k) {
        return std::span<const T>(v).subspan(static_cast<std::size_t>(start[k]),
                                             static_cast<std::size_t>(end[k] - start[k]));
    };
    for (std::size_t k = 0; k < static_cast<std::size_t>(dim_); ++k) {
        const SparseLU& o = other;
        if (u_space_[k] != o.u_space_[k] ||
            !std::ranges::equal(seg(u_col_, u_start_, u_end_, k),
                                seg(o.u_col_, o.u_start_, o.u_end_, k)) ||
            !sameReals(seg(u_val_, u_start_, u_end_, k), seg(o.u_val_, o.u_start_, o.u_end_, k)) ||
            !std::ranges::equal(seg(ucol_row_, ucol_start_, ucol_end_, k),
                                seg(o.ucol_row_, o.ucol_start_, o.ucol_end_, k)) ||
            !sameReals(seg(ucol_val_, ucol_start_, ucol_end_, k),
                       seg(o.ucol_val_, o.ucol_start_, o.ucol_end_, k))) {
            return false;
        }
    }
    return true;
}

Real SparseLU::identityResidualForTesting(const SparseMatrix& matrix,
                                          std::span<const Index> basis_cols, Index samples) const {
    const Index n = dim_;
    if (n <= 0 || samples <= 0) {
        return 0.0;
    }
    const WorkUnits saved_work = work_;
    const uint64_t saved_update_work = update_solve_work_;
    const auto saved_ema = std::to_array(ema_density_);
    std::vector<Real> x(static_cast<std::size_t>(n));
    Real worst = 0.0;
    const Index stride = std::max<Index>(1, n / samples);
    for (Index k = 0; k < n; k += stride) {
        std::fill(x.begin(), x.end(), 0.0);
        const SparseVectorView c = matrix.col(basis_cols[static_cast<std::size_t>(k)]);
        for (Index t = 0; t < c.size(); ++t) {
            // factorize leaves out entries in rows past the basis's dimension.
            const Index row = c.indices[static_cast<std::size_t>(t)];
            if (row < n) {
                x[static_cast<std::size_t>(row)] = c.values[static_cast<std::size_t>(t)];
            }
        }
        ftran(x);
        for (Index i = 0; i < n; ++i) {
            const Real target = (i == k) ? 1.0 : 0.0;
            worst = std::max(worst, std::abs(x[static_cast<std::size_t>(i)] - target));
        }
    }
    work_ = saved_work;
    update_solve_work_ = saved_update_work;
    std::ranges::copy(saved_ema, std::begin(ema_density_));
    return worst;
}

SparseLU::RefactorReason SparseLU::refactorReason() const {
    if (ft_unstable_) {
        return RefactorReason::Unstable;
    }
    if (num_updates_ >= max_updates_) {
        return RefactorReason::UpdateLimit;
    }
    if (max_u_entry_ > kGrowthLimit) {
        return RefactorReason::Growth;
    }
    // Work-based trigger (setWorkRefactorRatio, #556); the dual simplex turns
    // it on under the Forrest-Tomlin update (#839).
    if (work_refactor_ratio_ > 0.0 && num_updates_ >= kMinUpdatesForWorkRefactor &&
        static_cast<Real>(update_solve_work_) >=
            work_refactor_ratio_ *
                static_cast<Real>(last_refactor_work_ + refactor_overhead_work_)) {
        return RefactorReason::UpdateWork;
    }
    // Cost-based trigger: refactor when accumulated FT update overhead
    // dominates the base FTRAN/BTRAN cost. Each pivot adds roughly one
    // eta to ft_index_, so for a long sequence of updates (especially on
    // small bases) the per-solve cost balloons relative to the eta+U
    // base. The crossover at 2x base cost is empirically near the point
    // where amortizing one O(nnz) refactor pays off.
    //
    // Only applied to small bases (dim < kCostRefactorMaxDim): on larger
    // bases a refactorization is expensive and the 2x-base ratio is easy to
    // reach when L/U are sparse, so firing speculatively triggers a refactor
    // storm that is a net slowdown (see kCostRefactorMaxDim docs).
    //
    // Under the Forrest-Tomlin update the cost is the row etas plus what U
    // grew by since factorize(), and the trigger acts at every dim (#544).
    // An FT update adds a spike and a row eta, not a whole column, so the
    // 2x ratio is not reached as easily. The base also counts U's diagonal,
    // dim_: without it, a near-slack basis, whose L and off-diagonal U are
    // almost empty, would reach the ratio every few updates. That would be
    // the storm above, each refactorization costing the dual an O(nnz(A))
    // recompute. With a 300-update window, the trigger without the dim
    // gate (and without the diagonal) took pilot87 from 4.06s to 3.63s and
    // greenbea from 2.16s to 1.93s, and changed pilot and maros-r7 by under
    // 2%. Adding the diagonal moved those by -4% to +6%, paired.
    if ((dim_ < kCostRefactorMaxDim || forrest_tomlin_) &&
        num_updates_ >= kMinUpdatesForCostRefactor) {
        const uint64_t base_cost = static_cast<uint64_t>(eta_index_.size()) +
                                   static_cast<uint64_t>(u_nnz_base_) +
                                   (forrest_tomlin_ ? static_cast<uint64_t>(dim_) : 0);
        const uint64_t ft_cost =
            forrest_tomlin_ ? static_cast<uint64_t>(fr_index_.size()) +
                                  static_cast<uint64_t>(std::max<Index>(0, u_nnz_ - u_nnz_base_))
                            : static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_;
        if (base_cost > 0 && ft_cost > 2 * base_cost) {
            return RefactorReason::UpdateCost;
        }
    }
    return RefactorReason::None;
}

// --------------------------------------------------------------------------
//  Mixed-precision FP32 support
// --------------------------------------------------------------------------

bool SparseLU::buildFp32Factors(const Deadline& deadline) {
    // Check element growth: if any factor entry exceeds FP32 safe range, bail out.
    if (deadline.passed() || max_u_entry_ > kFp32GrowthLimit) {
        return false;
    }

    // Build FP32 copies of L eta values.
    eta_value_f32_.resize(eta_value_.size());
    for (std::size_t i = 0; i < eta_value_.size(); ++i) {
        if (i % 1024 == 0 && deadline.passed()) {
            return false;
        }
        eta_value_f32_[i] = static_cast<float>(eta_value_[i]);
    }

    // Build FP32 copies of U values.
    u_val_f32_.resize(u_val_.size());
    for (std::size_t step = 0; step < u_start_.size(); ++step) {
        if (step % 32 == 0 && deadline.passed()) {
            return false;
        }
        // A row's live entries only: its spare slots hold anything.
        for (Index k = u_start_[step]; k < u_end_[step]; ++k) {
            u_val_f32_[k] = static_cast<float>(u_val_[k]);
        }
    }
    u_diag_f32_.resize(u_diag_.size());
    u_diag_inv_f32_.resize(u_diag_inv_.size());
    for (std::size_t i = 0; i < u_diag_.size(); ++i) {
        if (i % 1024 == 0 && deadline.passed()) {
            return false;
        }
        u_diag_f32_[i] = static_cast<float>(u_diag_[i]);
        u_diag_inv_f32_[i] = static_cast<float>(u_diag_inv_[i]);
    }

    // Initialize empty FT FP32 arrays (will be populated by updateFromFtranColumn).
    ft_value_f32_.clear();
    ft_pivot_val_f32_.clear();
    ft_pivot_inv_f32_.clear();
    ft_dense_value_f32_.clear();

    return true;
}

void SparseLU::applyL32(std::span<float> x) const {
    // Apply L^{-1} in FP32, operating in elimination order.
    // x is indexed by elimination step.
    for (Index step = 0; step < dim_; ++step) {
        float wk = x[step];
        if (wk == 0.0f) {
            continue;
        }
        Index start = eta_start_[step];
        Index end = eta_start_[step + 1];
        for (Index k = start; k < end; ++k) {
            x[eta_target_[k]] -= eta_value_f32_[k] * wk;
        }
    }
}

void SparseLU::applyLTranspose32(std::span<float> x) const {
    // Apply L^{-T} in FP32, operating in elimination order.
    for (Index step = dim_ - 1; step >= 0; --step) {
        float sum = 0.0f;
        Index start = eta_start_[step];
        Index end = eta_start_[step + 1];
        for (Index k = start; k < end; ++k) {
            sum += eta_value_f32_[k] * x[eta_target_[k]];
        }
        x[step] -= sum;
    }
}

void SparseLU::solveU32(std::span<float> x) const {
    const auto row = [&](Index step) {
        float rhs = x[step];
        const Index end = u_end_[step];
        for (Index k = u_start_[step]; k < end; ++k) {
            rhs -= u_val_f32_[k] * x[u_col_[k]];
        }
        x[step] = rhs * u_diag_inv_f32_[step];
    };
    forEachUPivotBackward(row);
}

void SparseLU::solveUTranspose32(std::span<float> x) const {
    const auto row = [&](Index step) {
        x[step] *= u_diag_inv_f32_[step];
        const float val = x[step];
        if (val == 0.0f) {
            return;
        }
        const Index end = u_end_[step];
        for (Index k = u_start_[step]; k < end; ++k) {
            x[u_col_[k]] -= u_val_f32_[k] * val;
        }
    };
    forEachUPivotForward(row);
}

void SparseLU::applyFT32(std::span<float> x) const {
    update_solve_work_ += static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_ +
                          static_cast<uint64_t>(num_updates_);
    for (Index u = 0; u < num_updates_; ++u) {
        Index pos = ft_pivot_pos_[u];
        x[pos] *= ft_pivot_inv_f32_[u];
        float xp = x[pos];
        if (xp == 0.0f) {
            continue;
        }
        if (ft_is_dense_[u] != 0) {
            Index dense_off = ft_dense_offset_[u];
            for (Index i = 0; i < dim_; ++i) {
                x[i] -= ft_dense_value_f32_[static_cast<std::size_t>(dense_off + i)] * xp;
            }
            continue;
        }
        const Index start = ft_start_[u];
        const Index end = ft_start_[u + 1];
        for (Index k = start; k < end; ++k) {
            x[ft_index_[k]] -= ft_value_f32_[k] * xp;
        }
    }
}

void SparseLU::applyFTTranspose32(std::span<float> x) const {
    update_solve_work_ += static_cast<uint64_t>(ft_index_.size()) + ft_dense_nnz_ +
                          static_cast<uint64_t>(num_updates_);
    for (Index u = num_updates_ - 1; u >= 0; --u) {
        Index pos = ft_pivot_pos_[u];
        float sum = 0.0f;
        if (ft_is_dense_[u] != 0) {
            Index dense_off = ft_dense_offset_[u];
            for (Index i = 0; i < dim_; ++i) {
                sum += ft_dense_value_f32_[static_cast<std::size_t>(dense_off + i)] * x[i];
            }
        } else {
            const Index start = ft_start_[u];
            const Index end = ft_start_[u + 1];
            for (Index k = start; k < end; ++k) {
                sum += ft_value_f32_[k] * x[ft_index_[k]];
            }
        }
        x[pos] = (x[pos] - sum) * ft_pivot_inv_f32_[u];
    }
}

void SparseLU::ftranFp32(std::span<Real> rhs) const {
    // Allocate FP32 scratch.
    const auto dim_sz = static_cast<std::size_t>(dim_);
    if (solve_work_f32_.size() < dim_sz) {
        solve_work_f32_.resize(dim_sz);
    }
    std::span<float> work(solve_work_f32_.data(), dim_sz);

    // Step 1: w = P * b, cast to FP32.
    for (Index step = 0; step < dim_; ++step) {
        work[step] = static_cast<float>(rhs[row_perm_[step]]);
    }

    // Step 2: Apply L^{-1} in FP32.
    applyL32(work);

    // Step 3: Solve U in FP32.
    solveU32(work);

    // Step 4: x = Q * y, cast back to FP64.
    for (Index step = 0; step < dim_; ++step) {
        rhs[col_perm_[step]] = static_cast<Real>(work[step]);
    }

    // Step 5: Apply FT etas in FP32 (reuse solve_work_f32_ scratch).
    if (num_updates_ > 0) {
        for (Index i = 0; i < dim_; ++i) {
            solve_work_f32_[i] = static_cast<float>(rhs[i]);
        }
        applyFT32(std::span<float>(solve_work_f32_.data(), dim_sz));
        for (Index i = 0; i < dim_; ++i) {
            rhs[i] = static_cast<Real>(solve_work_f32_[i]);
        }
    }
}

void SparseLU::btranFp32(std::span<Real> rhs) const {
    const auto dim_sz = static_cast<std::size_t>(dim_);

    // Step 1: Apply FT transpose in FP32 (reuse solve_work_f32_ scratch).
    if (num_updates_ > 0) {
        if (solve_work_f32_.size() < dim_sz) {
            solve_work_f32_.resize(dim_sz);
        }
        for (Index i = 0; i < dim_; ++i) {
            solve_work_f32_[i] = static_cast<float>(rhs[i]);
        }
        applyFTTranspose32(std::span<float>(solve_work_f32_.data(), dim_sz));
        for (Index i = 0; i < dim_; ++i) {
            rhs[i] = static_cast<Real>(solve_work_f32_[i]);
        }
    }

    // Step 2: w = Q^T * rhs in FP32.
    if (solve_work_f32_.size() < dim_sz) {
        solve_work_f32_.resize(dim_sz);
    }
    std::span<float> work(solve_work_f32_.data(), dim_sz);
    for (Index step = 0; step < dim_; ++step) {
        work[step] = static_cast<float>(rhs[col_perm_[step]]);
    }

    // Step 3: Solve U^T in FP32.
    solveUTranspose32(work);

    // Step 4: Apply L^{-T} in FP32.
    applyLTranspose32(work);

    // Step 5: y = P^T * work, cast back to FP64.
    for (Index step = 0; step < dim_; ++step) {
        rhs[row_perm_[step]] = static_cast<Real>(work[step]);
    }
}

}  // namespace mipx
