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

    // Build dense-ish active submatrix from selected columns.
    // active[i][j] = value at (original_row i, basis_position j).
    // Entries live in flat vectors; each row and each column is a packed
    // segment of slots.

    // Collect nonzeros into column-oriented lists.
    // For the active submatrix we track: row indices, column indices,
    // values, and counts for Markowitz.

    const std::size_t dim_hint = static_cast<std::size_t>(std::max<Index>(0, dim_));
    // The pre-pass has summed it already; the fast setup reuses that sum.
    std::size_t basis_nnz_hint = fast_setup_ && prepass ? pp_basis_nnz : 0;
    for (Index j = 0; !(fast_setup_ && prepass) && j < dim_; ++j) {
        basis_nnz_hint += static_cast<std::size_t>(basisCol(j).size());
    }
    // Estimate fill-in: use a multiplier based on average column density.
    // Denser matrices produce more fill; scale reservation accordingly.
    const Real avg_col_nnz =
        dim_hint > 0 ? static_cast<Real>(basis_nnz_hint) / static_cast<Real>(dim_hint) : 1.0;
    // Fill multiplier: 2x for very sparse, up to 5x for denser matrices.
    const std::size_t fill_mult = static_cast<std::size_t>(std::clamp(avg_col_nnz, 2.0, 5.0));
    const std::size_t reserve_nnz = std::max(dim_hint * fill_mult, basis_nnz_hint * std::size_t{2});
    static thread_local std::vector<Index> tl_e_row;
    static thread_local std::vector<Index> tl_e_col;
    static thread_local std::vector<Real> tl_e_val;
    static thread_local std::vector<Index> tl_e_slot;
    static thread_local std::vector<Index> tl_e_cslot;
    static thread_local std::vector<uint8_t> tl_e_alive;
    auto& e_row = tl_e_row;
    auto& e_col = tl_e_col;
    auto& e_val = tl_e_val;
    auto& e_slot = tl_e_slot;    // the entry's slot in its row's segment
    auto& e_cslot = tl_e_cslot;  // the entry's slot in its column's segment
    auto& e_alive = tl_e_alive;
    e_row.clear();
    e_col.clear();
    e_val.clear();
    e_slot.clear();
    e_cslot.clear();
    e_alive.clear();
    e_row.reserve(reserve_nnz);
    e_col.reserve(reserve_nnz);
    e_val.reserve(reserve_nnz);
    e_slot.reserve(reserve_nnz);
    e_cslot.reserve(reserve_nnz);
    e_alive.reserve(reserve_nnz);

    // Track alive entry count for compaction decisions.
    Index alive_count = 0;

    // Rows are packed segments (#550): row i's entries sit in slots
    // [row_start[i], row_end[i]) of r_col / r_eidx, room for row_cap[i], the
    // newest last. A removed entry leaves a tombstone (column kDeadCol) until
    // the segment is compacted, in order. So a walk from row_end down to
    // row_start meets the live entries newest first, as the linked lists'
    // head insertion did: the walk orders that fix the pivot sequence (#532)
    // are unchanged, and the Schur update's row walk reads contiguous slots
    // instead of chasing a next link per entry, its time on pilot87.
    // Columns are packed segments the same way: c_eidx holds column j's
    // entries in [col_start[j], col_end[j]), the newest last, a tombstone
    // -1, and walks go from col_end down, newest first, as the lists did.
    const Index kDeadCol = kdim;
    static thread_local std::vector<Index> tl_r_col;
    static thread_local std::vector<Index> tl_r_eidx;
    static thread_local std::vector<Index> tl_row_start;
    static thread_local std::vector<Index> tl_row_end;
    static thread_local std::vector<Index> tl_row_cap;
    auto& r_col = tl_r_col;
    auto& r_eidx = tl_r_eidx;
    auto& row_start = tl_row_start;
    auto& row_end = tl_row_end;
    auto& row_cap = tl_row_cap;
    r_col.clear();
    r_eidx.clear();
    row_start.assign(static_cast<std::size_t>(kdim), 0);
    row_end.assign(static_cast<std::size_t>(kdim), 0);
    row_cap.assign(static_cast<std::size_t>(kdim), 0);

    static thread_local std::vector<Index> tl_c_eidx;
    static thread_local std::vector<Index> tl_col_start;
    static thread_local std::vector<Index> tl_col_end;
    static thread_local std::vector<Index> tl_col_cap;
    auto& c_eidx = tl_c_eidx;
    auto& col_start = tl_col_start;
    auto& col_end = tl_col_end;
    auto& col_cap = tl_col_cap;
    c_eidx.clear();
    col_start.assign(static_cast<std::size_t>(kdim), 0);
    col_end.assign(static_cast<std::size_t>(kdim), 0);
    col_cap.assign(static_cast<std::size_t>(kdim), 0);

    static thread_local std::vector<Index> tl_row_count;
    static thread_local std::vector<Index> tl_col_count;
    static thread_local std::vector<uint8_t> tl_row_active;
    static thread_local std::vector<uint8_t> tl_col_active;
    auto& row_count = tl_row_count;
    auto& col_count = tl_col_count;
    auto& row_active = tl_row_active;
    auto& col_active = tl_col_active;
    row_count.assign(static_cast<std::size_t>(kdim), 0);
    col_count.assign(static_cast<std::size_t>(kdim), 0);
    row_active.assign(static_cast<std::size_t>(kdim), uint8_t{1});
    col_active.assign(static_cast<std::size_t>(kdim), uint8_t{1});

    // The large-dimension pivot search's per-column result: the first entry
    // of largest |a| among the column's entries in active rows, and that |a|
    // (-1 if there is none). Each step rescans the heads of the low-count
    // buckets, mostly columns the last step left alone, and walking their
    // lists was most of the factorization (#531). Adds, removals and value
    // changes keep the result by the walk's own rule (first strictly larger
    // wins, list heads first); where that cannot tell (the largest shrinks or
    // goes, a tie, rows of a BTF block becoming active) the column is marked
    // stale and walked again. So a cached result is the one a walk would give.
    constexpr Index kColMaxStale = -2;
    static thread_local std::vector<Index> tl_col_max_entry;
    static thread_local std::vector<Real> tl_col_max_abs;
    auto& col_max_entry = tl_col_max_entry;
    auto& col_max_abs = tl_col_max_abs;
    col_max_entry.assign(static_cast<std::size_t>(kdim), kColMaxStale);
    col_max_abs.assign(static_cast<std::size_t>(kdim), 0.0);

    // HFactor-style count buckets: intrusive lists keyed by count.
    static thread_local std::vector<Index> tl_row_bucket_head;
    static thread_local std::vector<Index> tl_col_bucket_head;
    static thread_local std::vector<Index> tl_row_bucket_prev;
    static thread_local std::vector<Index> tl_row_bucket_next;
    static thread_local std::vector<Index> tl_col_bucket_prev;
    static thread_local std::vector<Index> tl_col_bucket_next;
    auto& row_bucket_head = tl_row_bucket_head;
    auto& col_bucket_head = tl_col_bucket_head;
    auto& row_bucket_prev = tl_row_bucket_prev;
    auto& row_bucket_next = tl_row_bucket_next;
    auto& col_bucket_prev = tl_col_bucket_prev;
    auto& col_bucket_next = tl_col_bucket_next;
    row_bucket_head.assign(static_cast<std::size_t>(kdim + 1), -1);
    col_bucket_head.assign(static_cast<std::size_t>(kdim + 1), -1);
    row_bucket_prev.assign(static_cast<std::size_t>(kdim), -1);
    row_bucket_next.assign(static_cast<std::size_t>(kdim), -1);
    col_bucket_prev.assign(static_cast<std::size_t>(kdim), -1);
    col_bucket_next.assign(static_cast<std::size_t>(kdim), -1);

    // Nonempty column count buckets (setSkipEmptyBuckets, #578): bit c is set
    // exactly while col_bucket_head[c] >= 0, so the general pivot search can
    // jump to the next nonempty bucket instead of testing each count up to
    // kdim. Only bucketAdd and bucketRemove change a head, and they keep it.
    const bool skip_empty = skip_empty_buckets_;
    static thread_local std::vector<uint64_t> tl_col_bucket_bits;
    auto& col_bucket_bits = tl_col_bucket_bits;
    if (skip_empty) {
        col_bucket_bits.assign((col_bucket_head.size() + 63) / 64, uint64_t{0});
    }
    // The bitmap of head's buckets, or null: row buckets, or the flag off.
    auto bucketBits = [&](const std::vector<Index>& head) -> uint64_t* {
        return skip_empty && &head == &col_bucket_head ? col_bucket_bits.data() : nullptr;
    };
    // The smallest nonempty column count bucket at or above from, or
    // col_bucket_head.size() if there is none.
    auto nextNonemptyColBucket = [&](Index from) -> Index {
        const std::size_t nwords = col_bucket_bits.size();
        auto w = static_cast<std::size_t>(from) / 64;
        if (w >= nwords) {
            return static_cast<Index>(col_bucket_head.size());
        }
        uint64_t word = col_bucket_bits[w] & (~uint64_t{0} << (static_cast<unsigned>(from) % 64));
        while (word == 0) {
            if (++w == nwords) {
                return static_cast<Index>(col_bucket_head.size());
            }
            word = col_bucket_bits[w];
        }
        return static_cast<Index>(w * 64 + static_cast<std::size_t>(std::countr_zero(word)));
    };

    auto bucketAdd = [&](std::vector<Index>& head, std::vector<Index>& prev,
                         std::vector<Index>& next, Index count, Index id) {
        if (count <= 0) {
            return;
        }
        const std::size_t cs = static_cast<std::size_t>(count);
        const std::size_t ids = static_cast<std::size_t>(id);
        const Index first = head[cs];
        prev[ids] = -1;
        next[ids] = first;
        if (first >= 0) {
            prev[static_cast<std::size_t>(first)] = id;
        }
        head[cs] = id;
        if (uint64_t* bits = bucketBits(head)) {
            bits[cs / 64] |= uint64_t{1} << (cs % 64);
        }
    };

    auto bucketRemove = [&](std::vector<Index>& head, std::vector<Index>& prev,
                            std::vector<Index>& next, Index count, Index id) {
        if (count <= 0) {
            return;
        }
        const std::size_t cs = static_cast<std::size_t>(count);
        const std::size_t ids = static_cast<std::size_t>(id);
        const Index p = prev[ids];
        const Index n = next[ids];
        if (p < 0 && n < 0 && head[cs] != id) {
            return;
        }
        if (p >= 0) {
            next[static_cast<std::size_t>(p)] = n;
        } else {
            head[cs] = n;
            uint64_t* bits = bucketBits(head);
            if (bits != nullptr && n < 0) {
                bits[cs / 64] &= ~(uint64_t{1} << (cs % 64));
            }
        }
        if (n >= 0) {
            prev[static_cast<std::size_t>(n)] = p;
        }
        prev[ids] = -1;
        next[ids] = -1;
    };

    // Batched bucket moves (setBatchedBucketMoves, #570). While a step's Schur
    // update runs (defer_buckets), fills and cancellations change counts and
    // move no node. A row or column the update touches keeps its pivot entry,
    // so it stays in a bucket, linked under the count it had before the
    // update: row_linked[i] / col_linked[j] (-1: linked under its count, as
    // usual). The step's removal of its pivot row and column then moves each
    // touched node once, from there, to the head of its bucket, in the order
    // the per-entry moves leave it: those also end at those removals, and a
    // move changes no other node's place in its list. The pivot row and
    // column leave the buckets before those removals, not count by count.
    const bool batched = batched_bucket_moves_;
    bool defer_buckets = false;
    static thread_local std::vector<Index> tl_row_linked;
    static thread_local std::vector<Index> tl_col_linked;
    auto& row_linked = tl_row_linked;
    auto& col_linked = tl_col_linked;
    if (batched) {
        row_linked.assign(static_cast<std::size_t>(kdim), -1);
        col_linked.assign(static_cast<std::size_t>(kdim), -1);
    }
    // The count bucket node id is linked under, and its linking cleared.
    auto takeLinked = [](std::vector<Index>& linked, Index count, Index id) {
        const auto ids = static_cast<std::size_t>(id);
        const Index at = linked[ids];
        if (at < 0) {
            return count;
        }
        linked[ids] = -1;
        return at;
    };

    auto deactivate = [](std::vector<uint8_t>& active, Index idx) {
        active[static_cast<std::size_t>(idx)] = uint8_t{0};
    };

    // Populate from matrix columns using BTF-reordered indices.
    // Internal column j corresponds to basis_cols[col_order[j]].
    // Internal row index = row_map[original_row].
    // After the pre-pass, only the kernel's entries, from its compact copy
    // (already filtered), in the same order; in kernel-local indices with
    // the fast setup.
    for (Index jl = 0; kernel_local && jl < kdim; ++jl) {
        const Index j = col_to_orig[static_cast<std::size_t>(jl)];
        for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
            const auto row = static_cast<std::size_t>(pc_row[k]);
            if (pp_row_out[row] != 0) {
                continue;
            }
            const Index rl = row_map[row];
            e_row.push_back(rl);
            e_col.push_back(jl);
            e_val.push_back(pc_val[k]);
            e_slot.push_back(-1);
            e_cslot.push_back(-1);
            e_alive.push_back(uint8_t{1});
            ++alive_count;
            ++row_count[rl];
            ++col_count[jl];
        }
    }
    for (Index j = 0; prepass && !kernel_local && j < dim_; ++j) {
        const auto js = static_cast<std::size_t>(j);
        if (pp_col_out[js] != 0) {
            continue;
        }
        for (Index k = pc_beg[j]; k < pc_end[j]; ++k) {
            const Index row = pc_row[k];
            if (pp_row_out[static_cast<std::size_t>(row)] != 0) {
                continue;
            }
            e_row.push_back(row);
            e_col.push_back(j);
            e_val.push_back(pc_val[k]);
            e_slot.push_back(-1);
            e_cslot.push_back(-1);
            e_alive.push_back(uint8_t{1});
            ++alive_count;
            ++row_count[row];
            ++col_count[j];
        }
    }
    for (Index j = 0; !prepass && j < dim_; ++j) {
        if (j % 256 == 0 && deadline.passed()) {
            return false;
        }
        auto colview = basisCol(col_order[j]);
        for (Index k = 0; k < colview.size(); ++k) {
            Index orig_row = colview.indices[k];
            Real val = colview.values[k];
            if (std::abs(val) < kZeroTol) {
                continue;
            }
            if (orig_row >= dim_) {
                continue;  // skip rows outside basis dimension
            }

            Index row = row_map[static_cast<std::size_t>(orig_row)];

            e_row.push_back(row);
            e_col.push_back(j);
            e_val.push_back(val);
            e_slot.push_back(-1);   // set when the row segments are laid out
            e_cslot.push_back(-1);  // and the column segments
            e_alive.push_back(uint8_t{1});
            ++alive_count;
            ++row_count[row];
            ++col_count[j];
        }
    }

    // Lay the row segments out with as much spare room as entries, for the
    // fill-in, and fill them in entry order, oldest first.
    {
        Index next_start = 0;
        // A kernel-local kernel has no peeled rows or columns.
        const bool peeled = prepass && !kernel_local;
        for (Index i = 0; i < kdim; ++i) {
            const auto is = static_cast<std::size_t>(i);
            row_start[is] = next_start;
            row_end[is] = next_start;
            // A peeled row takes no entries: no room.
            row_cap[is] = peeled && pp_row_out[is] != 0 ? 0 : 2 * row_count[i] + 4;
            next_start += row_cap[is];
        }
        r_col.assign(static_cast<std::size_t>(next_start), kDeadCol);
        r_eidx.assign(static_cast<std::size_t>(next_start), -1);
        const auto num_entries = static_cast<Index>(e_row.size());
        for (Index e = 0; e < num_entries; ++e) {
            const auto es = static_cast<std::size_t>(e);
            const Index slot = row_end[static_cast<std::size_t>(e_row[es])]++;
            r_col[static_cast<std::size_t>(slot)] = e_col[es];
            r_eidx[static_cast<std::size_t>(slot)] = e;
            e_slot[es] = slot;
        }
        // Columns likewise; column j's entries are the j-th run of entries.
        next_start = 0;
        for (Index j = 0; j < kdim; ++j) {
            const auto js = static_cast<std::size_t>(j);
            col_start[js] = next_start;
            col_end[js] = next_start;
            col_cap[js] = peeled && pp_col_out[js] != 0 ? 0 : 2 * col_count[j] + 4;
            next_start += col_cap[js];
        }
        c_eidx.assign(static_cast<std::size_t>(next_start), -1);
        for (Index e = 0; e < num_entries; ++e) {
            const auto es = static_cast<std::size_t>(e);
            const Index slot = col_end[static_cast<std::size_t>(e_col[es])]++;
            c_eidx[static_cast<std::size_t>(slot)] = e;
            e_cslot[es] = slot;
        }
    }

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
    // which keeps them out of the count buckets while addEntry/removeEntry still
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
            row_active[static_cast<std::size_t>(p)] = uint8_t{1};
            col_active[static_cast<std::size_t>(p)] = uint8_t{1};
            bucketAdd(row_bucket_head, row_bucket_prev, row_bucket_next, row_count[p], p);
            bucketAdd(col_bucket_head, col_bucket_prev, col_bucket_next, col_count[p], p);
        }
    };

    if (use_btf) {
        for (Index p = block_end; p < dim_; ++p) {
            row_active[static_cast<std::size_t>(p)] = uint8_t{0};
            col_active[static_cast<std::size_t>(p)] = uint8_t{0};
        }
    }
    activateBlockRange(0, block_end);
    if (prepass && !kernel_local) {
        // The peeled rows and columns are eliminated: inactive, count 0.
        for (Index p = 0; p < dim_; ++p) {
            const auto ps = static_cast<std::size_t>(p);
            if (pp_row_out[ps] != 0) {
                row_active[ps] = uint8_t{0};
            }
            if (pp_col_out[ps] != 0) {
                col_active[ps] = uint8_t{0};
            }
        }
    }

    // Helper: remove entry from its row and column segments.
    auto removeEntry = [&](Index eidx) {
        if (e_alive[static_cast<std::size_t>(eidx)] == 0) {
            return;
        }
        e_alive[static_cast<std::size_t>(eidx)] = uint8_t{0};
        --alive_count;
        const Index row = e_row[static_cast<std::size_t>(eidx)];
        const Index col = e_col[static_cast<std::size_t>(eidx)];
        // Removing any other entry leaves the first largest one where it is.
        if (col_max_entry[static_cast<std::size_t>(col)] == eidx) {
            col_max_entry[static_cast<std::size_t>(col)] = kColMaxStale;
        }

        // Remove from the row segment: a tombstone, and the segment's end
        // drops past trailing ones, so a nonempty row's last slot is live.
        {
            const auto rs = static_cast<std::size_t>(row);
            r_col[static_cast<std::size_t>(e_slot[static_cast<std::size_t>(eidx)])] = kDeadCol;
            while (row_end[rs] > row_start[rs] &&
                   r_col[static_cast<std::size_t>(row_end[rs] - 1)] == kDeadCol) {
                --row_end[rs];
            }
        }
        if (row_active[static_cast<std::size_t>(row)] != 0 && !defer_buckets) {
            const Index old_count =
                batched ? takeLinked(row_linked, row_count[row], row) : row_count[row];
            bucketRemove(row_bucket_head, row_bucket_prev, row_bucket_next, old_count, row);
            --row_count[row];
            bucketAdd(row_bucket_head, row_bucket_prev, row_bucket_next, row_count[row], row);
        } else {
            --row_count[row];
        }

        // Remove from the column segment the same way.
        {
            const auto cs = static_cast<std::size_t>(col);
            c_eidx[static_cast<std::size_t>(e_cslot[static_cast<std::size_t>(eidx)])] = -1;
            while (col_end[cs] > col_start[cs] &&
                   c_eidx[static_cast<std::size_t>(col_end[cs] - 1)] < 0) {
                --col_end[cs];
            }
        }
        if (col_active[static_cast<std::size_t>(col)] != 0 && !defer_buckets) {
            const Index old_count =
                batched ? takeLinked(col_linked, col_count[col], col) : col_count[col];
            bucketRemove(col_bucket_head, col_bucket_prev, col_bucket_next, old_count, col);
            --col_count[col];
            bucketAdd(col_bucket_head, col_bucket_prev, col_bucket_next, col_count[col], col);
        } else {
            --col_count[col];
        }
    };

    // Helper: the first entry of largest |a| in col, newest first, among active rows,
    // and that |a|; (-1, 0) if there is none.
    auto walkColMax = [&](Index col) -> std::pair<Index, Real> {
        Index best = -1;
        Real best_abs = 0.0;
        const auto cs = static_cast<std::size_t>(col);
        for (Index s = col_end[cs] - 1; s >= col_start[cs]; --s) {
            const Index eidx = c_eidx[static_cast<std::size_t>(s)];
            if (eidx < 0 ||
                row_active[static_cast<std::size_t>(e_row[static_cast<std::size_t>(eidx)])] == 0) {
                continue;
            }
            const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
            if (absval > best_abs) {
                best_abs = absval;
                best = eidx;
            }
        }
        return {best, best_abs};
    };

    // Helper: keep col's cached largest entry after entry eidx of row takes
    // the value of magnitude absval.
    auto updateColMax = [&](Index col, Index row, Index eidx, Real absval) {
        const auto cs = static_cast<std::size_t>(col);
        if (col_max_entry[cs] == kColMaxStale || row_active[static_cast<std::size_t>(row)] == 0) {
            return;
        }
        if (col_max_entry[cs] == eidx) {
            // Written so that a NaN also marks it stale: the walk skips NaN.
            if (!(absval >= col_max_abs[cs])) {
                col_max_entry[cs] = kColMaxStale;  // another entry may now be largest
            } else {
                col_max_abs[cs] = absval;
            }
        } else if (absval > col_max_abs[cs]) {
            col_max_entry[cs] = eidx;
            col_max_abs[cs] = absval;
        } else if (absval == col_max_abs[cs]) {
            col_max_entry[cs] = kColMaxStale;  // a tie: walk order decides
        }
    };

    // Helper: lay every row segment out again, live entries only and in
    // order, each with as much spare room as entries. Run when the segments
    // moved to the end of the storage have left too much of it unused.
    static thread_local std::vector<Index> tl_r_col_new;
    static thread_local std::vector<Index> tl_r_eidx_new;
    auto compactAllRows = [&]() {
        auto& col_new = tl_r_col_new;
        auto& eidx_new = tl_r_eidx_new;
        col_new.clear();
        eidx_new.clear();
        for (Index i = 0; i < kdim; ++i) {
            const auto is = static_cast<std::size_t>(i);
            const auto new_start = static_cast<Index>(col_new.size());
            for (Index s = row_start[is]; s < row_end[is]; ++s) {
                const auto ss = static_cast<std::size_t>(s);
                if (r_col[ss] == kDeadCol) {
                    continue;
                }
                e_slot[static_cast<std::size_t>(r_eidx[ss])] = static_cast<Index>(col_new.size());
                col_new.push_back(r_col[ss]);
                eidx_new.push_back(r_eidx[ss]);
            }
            const Index live = static_cast<Index>(col_new.size()) - new_start;
            row_start[is] = new_start;
            row_end[is] = new_start + live;
            row_cap[is] = 2 * live + 4;
            col_new.resize(static_cast<std::size_t>(new_start + row_cap[is]), kDeadCol);
            eidx_new.resize(static_cast<std::size_t>(new_start + row_cap[is]), -1);
        }
        r_col.swap(col_new);
        r_eidx.swap(eidx_new);
    };

    // Helper: make room for one more slot at the end of row's segment.
    // Tombstones are dropped first, in order; a segment with none moves to
    // the end of the storage with twice the room.
    auto rowMakeRoom = [&](Index row) {
        const auto rs = static_cast<std::size_t>(row);
        const Index start = row_start[rs];
        Index w = start;
        for (Index s = start; s < row_end[rs]; ++s) {
            const auto ss = static_cast<std::size_t>(s);
            if (r_col[ss] == kDeadCol) {
                continue;
            }
            const auto ws = static_cast<std::size_t>(w);
            r_col[ws] = r_col[ss];
            r_eidx[ws] = r_eidx[ss];
            e_slot[static_cast<std::size_t>(r_eidx[ws])] = w;
            ++w;
        }
        for (Index s = w; s < row_end[rs]; ++s) {
            r_col[static_cast<std::size_t>(s)] = kDeadCol;
        }
        row_end[rs] = w;
        if (w < start + row_cap[rs]) {
            return;
        }
        const Index live = w - start;
        // A fresh layout takes about 2 * alive + 4 * dim slots; lay it out
        // again once the storage is half as large again.
        const auto used = static_cast<long long>(r_col.size());
        if (used > 3LL * (static_cast<long long>(alive_count) + 2LL * dim_)) {
            compactAllRows();
            if (row_end[rs] < row_start[rs] + row_cap[rs]) {
                return;
            }
        }
        const auto new_start = static_cast<Index>(r_col.size());
        const Index new_cap = 2 * live + 4;
        r_col.resize(static_cast<std::size_t>(new_start + new_cap), kDeadCol);
        r_eidx.resize(static_cast<std::size_t>(new_start + new_cap), -1);
        for (Index k = 0; k < live; ++k) {
            const auto from = static_cast<std::size_t>(row_start[rs] + k);
            const auto to = static_cast<std::size_t>(new_start + k);
            r_col[to] = r_col[from];
            r_eidx[to] = r_eidx[from];
            e_slot[static_cast<std::size_t>(r_eidx[to])] = new_start + k;
            r_col[from] = kDeadCol;
        }
        row_start[rs] = new_start;
        row_end[rs] = new_start + live;
        row_cap[rs] = new_cap;
    };

    // The same two helpers for the column segments.
    static thread_local std::vector<Index> tl_c_eidx_new;
    auto compactAllCols = [&]() {
        auto& eidx_new = tl_c_eidx_new;
        eidx_new.clear();
        for (Index j = 0; j < kdim; ++j) {
            const auto js = static_cast<std::size_t>(j);
            const auto new_start = static_cast<Index>(eidx_new.size());
            for (Index s = col_start[js]; s < col_end[js]; ++s) {
                const Index e = c_eidx[static_cast<std::size_t>(s)];
                if (e < 0) {
                    continue;
                }
                e_cslot[static_cast<std::size_t>(e)] = static_cast<Index>(eidx_new.size());
                eidx_new.push_back(e);
            }
            const Index live = static_cast<Index>(eidx_new.size()) - new_start;
            col_start[js] = new_start;
            col_end[js] = new_start + live;
            col_cap[js] = 2 * live + 4;
            eidx_new.resize(static_cast<std::size_t>(new_start + col_cap[js]), -1);
        }
        c_eidx.swap(eidx_new);
    };
    auto colMakeRoom = [&](Index col) {
        const auto cs = static_cast<std::size_t>(col);
        const Index start = col_start[cs];
        Index w = start;
        for (Index s = start; s < col_end[cs]; ++s) {
            const Index e = c_eidx[static_cast<std::size_t>(s)];
            if (e < 0) {
                continue;
            }
            c_eidx[static_cast<std::size_t>(w)] = e;
            e_cslot[static_cast<std::size_t>(e)] = w;
            ++w;
        }
        for (Index s = w; s < col_end[cs]; ++s) {
            c_eidx[static_cast<std::size_t>(s)] = -1;
        }
        col_end[cs] = w;
        if (w < start + col_cap[cs]) {
            return;
        }
        const Index live = w - start;
        const auto used = static_cast<long long>(c_eidx.size());
        if (used > 3LL * (static_cast<long long>(alive_count) + 2LL * dim_)) {
            compactAllCols();
            if (col_end[cs] < col_start[cs] + col_cap[cs]) {
                return;
            }
        }
        const auto new_start = static_cast<Index>(c_eidx.size());
        const Index new_cap = 2 * live + 4;
        c_eidx.resize(static_cast<std::size_t>(new_start + new_cap), -1);
        for (Index k = 0; k < live; ++k) {
            const auto from = static_cast<std::size_t>(col_start[cs] + k);
            const Index e = c_eidx[from];
            c_eidx[static_cast<std::size_t>(new_start + k)] = e;
            e_cslot[static_cast<std::size_t>(e)] = new_start + k;
            c_eidx[from] = -1;
        }
        col_start[cs] = new_start;
        col_end[cs] = new_start + live;
        col_cap[cs] = new_cap;
    };

    // Helper: add entry to its row and column segments.
    auto addEntry = [&](Index row, Index col, Real val) -> Index {
        Index eidx = static_cast<Index>(e_row.size());
        e_row.push_back(row);
        e_col.push_back(col);
        e_val.push_back(val);
        e_slot.push_back(-1);
        e_cslot.push_back(-1);
        e_alive.push_back(uint8_t{1});
        ++alive_count;
        // The entry goes to the end of the column segment, so a walk meets
        // it first: it is the first largest unless a later entry is larger.
        if (col_max_entry[static_cast<std::size_t>(col)] != kColMaxStale &&
            row_active[static_cast<std::size_t>(row)] != 0) {
            const Real absval = std::abs(val);
            if (absval > 0.0 && absval >= col_max_abs[static_cast<std::size_t>(col)]) {
                col_max_entry[static_cast<std::size_t>(col)] = eidx;
                col_max_abs[static_cast<std::size_t>(col)] = absval;
            }
        }
        {
            const auto rs = static_cast<std::size_t>(row);
            if (row_end[rs] == row_start[rs] + row_cap[rs]) {
                rowMakeRoom(row);
            }
            const Index slot = row_end[rs]++;
            r_col[static_cast<std::size_t>(slot)] = col;
            r_eidx[static_cast<std::size_t>(slot)] = eidx;
            e_slot[static_cast<std::size_t>(eidx)] = slot;
        }
        if (row_active[static_cast<std::size_t>(row)] != 0 && !defer_buckets) {
            const Index old_count = row_count[row];
            bucketRemove(row_bucket_head, row_bucket_prev, row_bucket_next, old_count, row);
            ++row_count[row];
            bucketAdd(row_bucket_head, row_bucket_prev, row_bucket_next, row_count[row], row);
        } else {
            ++row_count[row];
        }

        {
            const auto cs = static_cast<std::size_t>(col);
            if (col_end[cs] == col_start[cs] + col_cap[cs]) {
                colMakeRoom(col);
            }
            const Index slot = col_end[cs]++;
            c_eidx[static_cast<std::size_t>(slot)] = eidx;
            e_cslot[static_cast<std::size_t>(eidx)] = slot;
        }
        if (col_active[static_cast<std::size_t>(col)] != 0 && !defer_buckets) {
            const Index old_count = col_count[col];
            bucketRemove(col_bucket_head, col_bucket_prev, col_bucket_next, old_count, col);
            ++col_count[col];
            bucketAdd(col_bucket_head, col_bucket_prev, col_bucket_next, col_count[col], col);
        } else {
            ++col_count[col];
        }
        return eidx;
    };

    // Work vectors reused across reinversions to reduce allocator traffic.
    static thread_local std::vector<Real> tl_work;
    static thread_local std::vector<Index> tl_work_indices;
    static thread_local std::vector<Index> tl_row_entry_for_col;
    static thread_local std::vector<uint8_t> tl_in_pivot_row;
    static thread_local std::vector<std::pair<Index, Real>> tl_rows_to_update;
    auto& work = tl_work;
    auto& work_indices = tl_work_indices;
    // Per row update: -1, or the row's entry in that pivot-row column to
    // remove, or kUpdatedInPlace. Reset to -1 as the update finishes.
    auto& row_entry_for_col = tl_row_entry_for_col;
    constexpr Index kUpdatedInPlace = -2;
    // Per step: 1 for the pivot row's columns (work_indices), else 0. Its
    // last element, for kDeadCol, stays 0, so the row update skips a
    // tombstone without a test of its own.
    auto& in_pivot_row = tl_in_pivot_row;
    auto& rows_to_update = tl_rows_to_update;
    // Per updated row: its slots in pivot-row columns, in slot order.
    static thread_local std::vector<Index> tl_hit_slots;
    auto& hit_slots = tl_hit_slots;
    work.assign(static_cast<std::size_t>(kdim), 0.0);
    work_indices.clear();
    work_indices.reserve(static_cast<std::size_t>(kdim));
    row_entry_for_col.assign(static_cast<std::size_t>(kdim), -1);
    in_pivot_row.assign(static_cast<std::size_t>(kdim) + 1, uint8_t{0});
    rows_to_update.clear();
    rows_to_update.reserve(static_cast<std::size_t>(kdim));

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
    static thread_local std::vector<Index> tl_dense_col_local;
    dense_tail_steps_ = 0;
    // The entries the eliminations touch, for the work trigger
    // (setWorkRefactorRatio): each updated row's segment and the pivot row.
    uint64_t schur_ops = 0;
    auto finishDense = [&](Index step0) -> bool {
        dense_tail_steps_ = dim_ - step0;
        const auto n = static_cast<std::size_t>(dim_ - step0);
        // Right-looking LU of an n x n block: ~n^3 / 3 multiply-adds.
        schur_ops += static_cast<uint64_t>(n) * n * n / 3 + static_cast<uint64_t>(n) * n;
        auto& rows = tl_dense_rows;
        auto& cols = tl_dense_cols;
        auto& col_local = tl_dense_col_local;
        auto& a = tl_dense;
        rows.clear();
        cols.clear();
        for (Index i = 0; i < kdim; ++i) {
            if (row_active[static_cast<std::size_t>(i)] != 0) {
                rows.push_back(i);
            }
            if (col_active[static_cast<std::size_t>(i)] != 0) {
                cols.push_back(i);
            }
        }
        assert(rows.size() == n && cols.size() == n);
        // Sparser columns first, ties by index: less fill in the tail.
        std::stable_sort(cols.begin(), cols.end(),
                         [&](Index x, Index y) { return col_count[x] < col_count[y]; });
        col_local.assign(static_cast<std::size_t>(kdim), -1);
        for (std::size_t k = 0; k < n; ++k) {
            col_local[static_cast<std::size_t>(cols[k])] = static_cast<Index>(k);
        }
        // a(i, j) is a[j * n + i].
        a.assign(n * n, 0.0);
        for (std::size_t li = 0; li < n; ++li) {
            const auto is = static_cast<std::size_t>(rows[li]);
            for (Index s = row_start[is]; s < row_end[is]; ++s) {
                const Index c = r_col[static_cast<std::size_t>(s)];
                if (c == kDeadCol) {
                    continue;
                }
                const Index lj = col_local[static_cast<std::size_t>(c)];
                assert(lj >= 0);
                a[static_cast<std::size_t>(lj) * n + li] =
                    e_val[static_cast<std::size_t>(r_eidx[static_cast<std::size_t>(s)])];
            }
        }
        for (std::size_t k = 0; k < n; ++k) {
            if (deadline.passed()) {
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
    for (Index step = prepass_steps_; step < dim_; ++step) {
        if (deadline.passed()) {
            return false;
        }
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
                const auto ps = static_cast<std::size_t>(p);
                for (Index s = row_start[ps]; s < row_end[ps]; ++s) {
                    const Index c = r_col[static_cast<std::size_t>(s)];
                    if (c != kDeadCol) {
                        col_max_entry[static_cast<std::size_t>(c)] = kColMaxStale;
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

        Index best_entry = -1;
        long long best_markowitz = static_cast<long long>(dim_) * dim_;
        Real best_abs = 0.0;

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
        for (Index j = col_bucket_head[1]; j >= 0;
             j = col_bucket_next[static_cast<std::size_t>(j)]) {
            if (col_active[static_cast<std::size_t>(j)] == 0 || col_count[j] != 1) {
                continue;
            }
            // A nonempty segment's last slot is live.
            const auto js = static_cast<std::size_t>(j);
            if (col_end[js] == col_start[js]) {
                continue;
            }
            const Index eidx = c_eidx[static_cast<std::size_t>(col_end[js] - 1)];
            // Under block-wise elimination the singleton may sit in a row of a
            // later block; such a row is not an admissible pivot for this block.
            if (row_active[static_cast<std::size_t>(e_row[static_cast<std::size_t>(eidx)])] == 0) {
                continue;
            }
            const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
            if (absval <= kZeroTol) {
                continue;
            }
            best_markowitz = 0;
            best_entry = eidx;
            best_abs = absval;
            break;
        }
        if (profiling && best_markowitz == 0) {
            enterBin(factor_profile_.col_singleton_seconds);
            ++factor_profile_.col_singleton_steps;
        }

        // Check singleton rows from count buckets.
        if (best_markowitz > 0) {
            for (Index i = row_bucket_head[1]; i >= 0;
                 i = row_bucket_next[static_cast<std::size_t>(i)]) {
                if (row_active[static_cast<std::size_t>(i)] == 0 || row_count[i] != 1) {
                    continue;
                }
                // A nonempty row's last slot is live (removeEntry), its newest entry.
                const auto is = static_cast<std::size_t>(i);
                const Index eidx = row_end[is] > row_start[is]
                                       ? r_eidx[static_cast<std::size_t>(row_end[is] - 1)]
                                       : -1;
                if (eidx < 0 || e_alive[static_cast<std::size_t>(eidx)] == 0) {
                    continue;
                }
                const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
                if (absval > kZeroTol) {
                    best_markowitz = 0;
                    best_entry = eidx;
                    best_abs = absval;
                    break;
                }
            }
            if (profiling && best_markowitz == 0) {
                enterBin(factor_profile_.row_singleton_seconds);
                ++factor_profile_.row_singleton_steps;
            }
        }

        // General search over increasing column-nnz buckets.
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
            auto colMax = [&](Index c) -> Real {
                const auto cs = static_cast<std::size_t>(c);
                if (col_max_entry[cs] == kColMaxStale) {
                    std::tie(col_max_entry[cs], col_max_abs[cs]) = walkColMax(c);
                }
                assert(walkColMax(c) == std::pair(col_max_entry[cs], col_max_abs[cs]));
                return col_max_abs[cs];
            };
            // HiGHS's min(nwork, 8), taken after its loop's nwork-- .
            const Index search_limit = std::min<Index>(dim_ - step - 1, 8);
            Index search_count = 0;
            bool found = false;
            for (Index count = 2; !found && count <= kdim; ++count) {
                const long long count_factor = static_cast<long long>(count - 1);
                for (Index j = col_bucket_head[static_cast<std::size_t>(count)]; j >= 0;
                     j = col_bucket_next[static_cast<std::size_t>(j)]) {
                    if (col_active[static_cast<std::size_t>(j)] == 0 || col_count[j] != count) {
                        continue;
                    }
                    const Real threshold = kPivotTol * colMax(j);
                    const auto js = static_cast<std::size_t>(j);
                    for (Index s = col_end[js] - 1; s >= col_start[js]; --s) {
                        const Index eidx = c_eidx[static_cast<std::size_t>(s)];
                        if (eidx < 0) {
                            continue;
                        }
                        const Index ri = e_row[static_cast<std::size_t>(eidx)];
                        if (row_active[static_cast<std::size_t>(ri)] == 0) {
                            continue;
                        }
                        const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
                        // Written so that a NaN is no candidate.
                        if (!(absval >= threshold) || absval <= kZeroTol) {
                            continue;
                        }
                        const long long m = count_factor * (row_count[ri] - 1);
                        if (m < best_markowitz) {
                            best_markowitz = m;
                            best_entry = eidx;
                            best_abs = absval;
                            found = found || row_count[ri] < count;
                        }
                    }
                    if (search_count++ >= search_limit && best_entry >= 0) {
                        found = true;
                    }
                    if (found) {
                        break;
                    }
                }
                for (Index i = row_bucket_head[static_cast<std::size_t>(count)]; i >= 0;
                     i = row_bucket_next[static_cast<std::size_t>(i)]) {
                    if (row_active[static_cast<std::size_t>(i)] == 0 || row_count[i] != count) {
                        continue;
                    }
                    const auto is = static_cast<std::size_t>(i);
                    for (Index s = row_end[is] - 1; s >= row_start[is]; --s) {
                        const Index c = r_col[static_cast<std::size_t>(s)];
                        if (c == kDeadCol || col_active[static_cast<std::size_t>(c)] == 0) {
                            continue;
                        }
                        const long long m = count_factor * (col_count[c] - 1);
                        if (m >= best_markowitz) {
                            continue;
                        }
                        const Index eidx = r_eidx[static_cast<std::size_t>(s)];
                        const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
                        if (!(absval >= kPivotTol * colMax(c)) || absval <= kZeroTol) {
                            continue;
                        }
                        best_markowitz = m;
                        best_entry = eidx;
                        best_abs = absval;
                        found = found || col_count[c] <= count;
                    }
                    if (search_count++ >= search_limit && best_entry >= 0) {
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
                    nnz = nextNonemptyColBucket(nnz);
                    if (nnz > kdim) {
                        break;
                    }
                    assert(col_bucket_head[static_cast<std::size_t>(nnz)] >= 0);
                } else if (col_bucket_head[static_cast<std::size_t>(nnz)] < 0) {
                    continue;
                }

                const long long col_factor = static_cast<long long>(nnz - 1);
                // If even the best possible row-factor (=1) is already worse, stop.
                if (col_factor > best_markowitz) {
                    break;
                }

                Index cols_inspected = 0;
                for (Index j = col_bucket_head[static_cast<std::size_t>(nnz)]; j >= 0;
                     j = col_bucket_next[static_cast<std::size_t>(j)]) {
                    if (col_active[static_cast<std::size_t>(j)] == 0 || col_count[j] != nnz) {
                        continue;
                    }
                    // Limit columns inspected per bucket to control search time.
                    if (++cols_inspected > kMaxColsPerBucket && best_entry >= 0) {
                        break;
                    }

                    if (use_fast_large_pivot) {
                        // Large-dimension fast path: evaluate one strongest candidate per column.
                        const auto js = static_cast<std::size_t>(j);
                        if (col_max_entry[js] == kColMaxStale) {
                            std::tie(col_max_entry[js], col_max_abs[js]) = walkColMax(j);
                        }
                        assert(walkColMax(j) == std::pair(col_max_entry[js], col_max_abs[js]));
                        const Index best_col_entry = col_max_entry[js];
                        const Real col_max = col_max_abs[js];
                        if (best_col_entry >= 0 && col_max > kZeroTol) {
                            const Index ri = e_row[static_cast<std::size_t>(best_col_entry)];
                            const long long m =
                                static_cast<long long>(row_count[ri] - 1) * col_factor;
                            if (m < best_markowitz || (m == best_markowitz && col_max > best_abs)) {
                                best_markowitz = m;
                                best_entry = best_col_entry;
                                best_abs = col_max;
                            }
                        }
                        continue;
                    }

                    // Two-pass thresholded Markowitz scan for this column.
                    // Both passes skip rows of later BTF blocks: they are not
                    // admissible pivots here, and letting them set col_max could
                    // threshold away every admissible candidate and make a
                    // nonsingular block look singular.
                    Real col_max = 0.0;
                    const Index seg_first = col_start[static_cast<std::size_t>(j)];
                    const Index seg_last = col_end[static_cast<std::size_t>(j)] - 1;
                    for (Index s = seg_last; s >= seg_first; --s) {
                        const Index eidx = c_eidx[static_cast<std::size_t>(s)];
                        if (eidx >= 0 && row_active[static_cast<std::size_t>(
                                             e_row[static_cast<std::size_t>(eidx)])] != 0) {
                            col_max =
                                std::max(col_max, std::abs(e_val[static_cast<std::size_t>(eidx)]));
                        }
                    }
                    const Real threshold = kPivotTol * col_max;
                    for (Index s = seg_last; s >= seg_first; --s) {
                        const Index eidx = c_eidx[static_cast<std::size_t>(s)];
                        if (eidx < 0 || row_active[static_cast<std::size_t>(
                                            e_row[static_cast<std::size_t>(eidx)])] == 0) {
                            continue;
                        }
                        const Real absval = std::abs(e_val[static_cast<std::size_t>(eidx)]);
                        if (absval < threshold) {
                            continue;
                        }

                        const Index ri = e_row[static_cast<std::size_t>(eidx)];
                        const long long row_factor = static_cast<long long>(row_count[ri] - 1);
                        if (row_factor > (best_markowitz / col_factor)) {
                            continue;
                        }
                        const long long m = row_factor * col_factor;
                        if (m < best_markowitz || (m == best_markowitz && absval > best_abs)) {
                            best_markowitz = m;
                            best_entry = eidx;
                            best_abs = absval;
                        }
                    }
                }

                // Early exit if we found a pivot with low enough Markowitz cost.
                if (best_markowitz <= early_accept) {
                    break;
                }
            }
        }

        if (best_entry < 0 || best_abs < kZeroTol) {
            throw std::runtime_error("SparseLU::factorize: singular basis matrix");
        }

        Index pivot_row = e_row[static_cast<std::size_t>(best_entry)];
        Index pivot_col = e_col[static_cast<std::size_t>(best_entry)];
        Real pivot_val = e_val[static_cast<std::size_t>(best_entry)];

        // Record permutations in original index space.
        // pivot_row/pivot_col are in internal (BTF-reordered) space.
        Index orig_pivot_row = row_to_orig[static_cast<std::size_t>(pivot_row)];
        Index orig_pivot_col = col_to_orig[static_cast<std::size_t>(pivot_col)];
        row_perm_[step] = orig_pivot_row;
        col_perm_[step] = orig_pivot_col;
        row_perm_inv_[orig_pivot_row] = step;
        col_perm_inv_[orig_pivot_col] = step;

        // ---- Extract pivot row into U ----
        // Gather all entries in the pivot row, newest first.
        const auto prs = static_cast<std::size_t>(pivot_row);
        for (Index s = row_end[prs] - 1; s >= row_start[prs]; --s) {
            const Index c = r_col[static_cast<std::size_t>(s)];
            if (c == kDeadCol) {
                continue;
            }
            const Index eidx = r_eidx[static_cast<std::size_t>(s)];
            if (c != pivot_col) {
                u_rows.col.push_back(uColumn(c));  // will remap to elimination order later
                const Real v = e_val[static_cast<std::size_t>(eidx)];
                u_rows.val.push_back(v);
                max_u_entry_ = std::max(max_u_entry_, std::abs(v));
            }
        }
        u_diag_[step] = pivot_val;
        u_diag_inv_[step] = 1.0 / pivot_val;
        max_u_entry_ = std::max(max_u_entry_, std::abs(pivot_val));
        endURow();

        // ---- Compute L eta vector (multipliers) and update active submatrix ----
        // For each row i with a nonzero in pivot_col: multiplier = a(i, pivot_col) / pivot_val
        // Then for each entry in the pivot row: a(i, j) -= multiplier * a(pivot_row, j)

        // Gather pivot row values into work vector.
        work_indices.clear();
        for (Index s = row_end[prs] - 1; s >= row_start[prs]; --s) {
            const Index c = r_col[static_cast<std::size_t>(s)];
            if (c == kDeadCol) {
                continue;
            }
            if (c != pivot_col) {
                work[c] = e_val[static_cast<std::size_t>(r_eidx[static_cast<std::size_t>(s)])];
                work_indices.push_back(c);
                in_pivot_row[static_cast<std::size_t>(c)] = uint8_t{1};
            }
        }

        // Collect rows to update (from pivot column, excluding pivot row).
        rows_to_update.clear();
        const auto pcs = static_cast<std::size_t>(pivot_col);
        for (Index s = col_end[pcs] - 1; s >= col_start[pcs]; --s) {
            const Index eidx = c_eidx[static_cast<std::size_t>(s)];
            if (eidx < 0) {
                continue;
            }
            const Index row = e_row[static_cast<std::size_t>(eidx)];
            if (row == pivot_row) {
                continue;
            }
            rows_to_update.emplace_back(row, e_val[static_cast<std::size_t>(eidx)] / pivot_val);
        }

        // Store L eta vector (using original row indices).
        for (auto& [ri, mult] : rows_to_update) {
            eta_index_.push_back(row_to_orig[static_cast<std::size_t>(ri)]);
            eta_value_.push_back(mult);
        }
        eta_start_.push_back(static_cast<Index>(eta_index_.size()));

        if (batched) {
            for (const auto& [ri, mult] : rows_to_update) {
                if (row_active[static_cast<std::size_t>(ri)] != 0) {
                    row_linked[static_cast<std::size_t>(ri)] = row_count[ri];
                }
            }
            for (const Index c : work_indices) {
                if (col_active[static_cast<std::size_t>(c)] != 0) {
                    col_linked[static_cast<std::size_t>(c)] = col_count[c];
                }
            }
            defer_buckets = true;
        }

        // Update rows.
        for (std::size_t r = 0; r < rows_to_update.size(); ++r) {
            if (r % 32 == 0 && deadline.passed()) {
                return false;
            }
            const auto [ri, mult] = rows_to_update[r];
            // One pass over the row's segment: an entry in a pivot-row column
            // takes its new value in place, or is marked for removal. Every
            // other entry is left alone, unread past its column, and so is a
            // tombstone (kDeadCol is never in the pivot row). Removals and
            // fill-ins then go in pivot-row order, the order that fixes the
            // count buckets' order and so the later pivot choices (#532), so
            // this pass may go in slot order: each column is met once.
            // The slots in pivot-row columns are found first without a
            // branch, every slot stored and the count advanced by its mark:
            // the mark is data, and a branch on it mispredicted most of what
            // remained of this walk's time once rows were packed.
            const auto ris = static_cast<std::size_t>(ri);
            const Index seg_start = row_start[ris];
            const Index seg_len = row_end[ris] - seg_start;
            schur_ops += static_cast<uint64_t>(seg_len) + work_indices.size();
            if (hit_slots.size() < static_cast<std::size_t>(seg_len)) {
                hit_slots.resize(static_cast<std::size_t>(seg_len));
            }
            Index num_hits = 0;
            {
                const Index* seg_col = r_col.data() + seg_start;
                const uint8_t* mark = in_pivot_row.data();
                Index* hits = hit_slots.data();
                for (Index k = 0; k < seg_len; ++k) {
                    hits[num_hits] = seg_start + k;
                    num_hits += mark[seg_col[k]];
                }
            }
            for (Index h = 0; h < num_hits; ++h) {
                const auto s = static_cast<std::size_t>(hit_slots[static_cast<std::size_t>(h)]);
                const Index c = r_col[s];
                const Index eidx = r_eidx[s];
                const Real update_val = noContract(mult * work[c]);
                const Real new_val = e_val[static_cast<std::size_t>(eidx)] - update_val;
                if (std::abs(new_val) < kZeroTol) {
                    row_entry_for_col[c] = eidx;  // removed below
                } else {
                    e_val[static_cast<std::size_t>(eidx)] = new_val;
                    updateColMax(c, ri, eidx, std::abs(new_val));
                    row_entry_for_col[c] = kUpdatedInPlace;
                }
            }

            for (Index c : work_indices) {
                const Index row_entry = row_entry_for_col[c];
                row_entry_for_col[c] = -1;
                if (row_entry >= 0) {
                    removeEntry(row_entry);
                } else if (row_entry == -1) {
                    const Real update_val = mult * work[c];
                    const Real new_val = -update_val;
                    if (std::abs(new_val) >= kZeroTol) {
                        addEntry(ri, c, new_val);
                    }
                }
            }
        }
        defer_buckets = false;
        if (batched) {
            // The pivot row and column leave the buckets now, not one count
            // at a time as their entries go: inactive, their removals below
            // move only the other end of each entry. Neither move changes
            // another node's place in its list.
            bucketRemove(row_bucket_head, row_bucket_prev, row_bucket_next, row_count[pivot_row],
                         pivot_row);
            bucketRemove(col_bucket_head, col_bucket_prev, col_bucket_next, col_count[pivot_col],
                         pivot_col);
            deactivate(row_active, pivot_row);
            deactivate(col_active, pivot_col);
        }

        // Remove pivot row and pivot column from active submatrix.
        // Remove all entries in pivot row, newest first. A removal only
        // tombstones slots and lowers the segment's end past this one.
        for (Index s = row_end[prs] - 1; s >= row_start[prs]; --s) {
            if (r_col[static_cast<std::size_t>(s)] != kDeadCol) {
                removeEntry(r_eidx[static_cast<std::size_t>(s)]);
            }
        }
        // Remove all entries in pivot column, newest first, likewise.
        for (Index s = col_end[pcs] - 1; s >= col_start[pcs]; --s) {
            const Index eidx = c_eidx[static_cast<std::size_t>(s)];
            if (eidx >= 0) {
                removeEntry(eidx);
            }
        }

        if (row_count[pivot_row] > 0) {
            bucketRemove(row_bucket_head, row_bucket_prev, row_bucket_next, row_count[pivot_row],
                         pivot_row);
        }
        if (col_count[pivot_col] > 0) {
            bucketRemove(col_bucket_head, col_bucket_prev, col_bucket_next, col_count[pivot_col],
                         pivot_col);
        }
        deactivate(row_active, pivot_row);
        deactivate(col_active, pivot_col);
#ifndef NDEBUG
        // Every node the update left linked under an old count was moved.
        for (const auto& [ri, mult] : rows_to_update) {
            assert(!batched || row_linked[static_cast<std::size_t>(ri)] < 0);
        }
        for (const Index c : work_indices) {
            assert(!batched || col_linked[static_cast<std::size_t>(c)] < 0);
        }
#endif

        // Compact fill-in storage when alive ratio drops too low.
        // This reclaims dead entries and improves cache locality.
        const auto total_entries = static_cast<Index>(e_row.size());
        if (alive_count > 0 &&
            static_cast<long long>(total_entries) > 4LL * static_cast<long long>(alive_count) &&
            total_entries > static_cast<Index>(reserve_nnz)) {
            // Build a compacted copy: remap alive entries to contiguous storage.
            // First, build an old-to-new index map.
            static thread_local std::vector<Index> tl_old_to_new;
            auto& old_to_new = tl_old_to_new;
            old_to_new.assign(static_cast<std::size_t>(total_entries), -1);
            Index new_count = 0;
            for (Index e = 0; e < total_entries; ++e) {
                if (e % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                if (e_alive[static_cast<std::size_t>(e)] != 0) {
                    old_to_new[static_cast<std::size_t>(e)] = new_count++;
                }
            }
            // Compact arrays in-place.
            for (Index e = 0; e < total_entries; ++e) {
                if (e % 1024 == 0 && deadline.passed()) {
                    return false;
                }
                const Index ne = old_to_new[static_cast<std::size_t>(e)];
                if (ne < 0) {
                    continue;
                }
                const auto es = static_cast<std::size_t>(e);
                const auto nes = static_cast<std::size_t>(ne);
                e_row[nes] = e_row[es];
                e_col[nes] = e_col[es];
                e_val[nes] = e_val[es];
                e_slot[nes] = e_slot[es];
                e_cslot[nes] = e_cslot[es];
                e_alive[nes] = uint8_t{1};
            }
            // Truncate to new size.
            const auto ns = static_cast<std::size_t>(new_count);
            e_row.resize(ns);
            e_col.resize(ns);
            e_val.resize(ns);
            e_slot.resize(ns);
            e_cslot.resize(ns);
            e_alive.resize(ns);
            // Update the row and column segments' live slots.
            for (Index i = 0; i < kdim; ++i) {
                const auto is = static_cast<std::size_t>(i);
                for (Index s = row_start[is]; s < row_end[is]; ++s) {
                    const auto ss = static_cast<std::size_t>(s);
                    if (r_col[ss] != kDeadCol) {
                        r_eidx[ss] = old_to_new[static_cast<std::size_t>(r_eidx[ss])];
                    }
                }
                for (Index s = col_start[is]; s < col_end[is]; ++s) {
                    Index& e = c_eidx[static_cast<std::size_t>(s)];
                    if (e >= 0) {
                        e = old_to_new[static_cast<std::size_t>(e)];
                    }
                }
                // A cached entry is alive, so it has a new index.
                Index& cached = col_max_entry[static_cast<std::size_t>(i)];
                if (cached >= 0) {
                    cached = old_to_new[static_cast<std::size_t>(cached)];
                }
            }
        }

        // Clean up work vector.
        for (Index c : work_indices) {
            work[c] = 0.0;
            in_pivot_row[static_cast<std::size_t>(c)] = uint8_t{0};
        }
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
            if (deadline.passed()) {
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
                        if (deadline.passed()) {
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
                            if (deadline.passed()) {
                                return false;
                            }
                            Index s = snode_start + c;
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
            x[static_cast<std::size_t>(c.indices[static_cast<std::size_t>(t)])] =
                c.values[static_cast<std::size_t>(t)];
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
