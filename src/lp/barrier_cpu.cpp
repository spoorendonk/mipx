// CPU Newton-step backends for the barrier solver:
//   CpuCholeskySolver       — Normal Equations + dense LL'
//   CpuSparseCholeskySolver — Normal Equations + sparse supernodal LL' (MOSEK style)
//   CpuAugmentedSolver      — Augmented system + sparse LDL' (HiPO/Zanetti-Gondzio)

#include "mipx/amd_ordering.h"
#include "mipx/solve_clock.h"
#include "mipx/sparse_cholesky.h"
#include "nd_ordering.h"
#include "newton_solver.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace mipx {

namespace {

// Auto-select ordering based on problem size.
BarrierOrdering autoSelectOrdering() {
    // AMD's fill is no larger than the BFS level-set ND's on Netlib but for
    // two NE instances (<0.5%), often 2-10x smaller, and 598k against 1.45e9
    // on fast0507's augmented system (#632). One function keeps the callers
    // in step for when a better ND is weighed again.
    return BarrierOrdering::Amd;
}

const char* cpuOrderingName(BarrierOrdering ordering) {
    return ordering == BarrierOrdering::Nd ? "ND" : "AMD";
}

// ============================================================================
// Symbolic factorization
// ============================================================================

struct SymbolicFact {
    Index n = 0;
    std::vector<Index> perm;   // perm[new] = old
    std::vector<Index> iperm;  // iperm[old] = new

    // L in CSC, below-diagonal only. The arrays as long as L are left
    // uninitialized, so that their memory is first touched where they are
    // filled, inside the deadline checks (as the dense NE's, #347).
    std::vector<Index> l_col_ptr;
    std::unique_ptr<Index[]> l_row_idx;
    Index l_nnz = 0;
    double factor_work = 0.0;  // Squared column counts of L, summed.

    // Left-looking helper: row i's columns k < i with L[i,k] != 0 are
    // l_row_cols[l_row_ptr[i]] up to l_row_ptr[i + 1].
    std::vector<Index> l_row_ptr;
    std::unique_ptr<Index[]> l_row_cols;
};

// Memory of one entry of L: its value and its index in both patterns.
constexpr std::size_t kLdlEntryBytes = sizeof(Real) + 2 * sizeof(Index);

// Entries of L between two looks at the deadline: a few milliseconds.
constexpr long long kLdlPollEntries = 1LL << 20;

enum class SymbolicStatus { Ready, Interrupted, OverWork, OverMemory };

// Permute a CSC lower-triangle pattern using iperm.
static void permutePattern(Index n, const std::vector<Index>& orig_cptr,
                           const std::vector<Index>& orig_ridx, const std::vector<Index>& iperm,
                           std::vector<Index>& perm_cptr, std::vector<Index>& perm_ridx) {
    std::vector<std::vector<Index>> cols(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        for (Index p = orig_cptr[j]; p < orig_cptr[j + 1]; ++p) {
            Index i = orig_ridx[p];
            Index ni = iperm[i];
            Index nj = iperm[j];
            if (ni < nj) {
                std::swap(ni, nj);
            }
            cols[nj].push_back(ni);
        }
    }
    perm_cptr.resize(static_cast<size_t>(n + 1));
    perm_ridx.clear();
    perm_cptr[0] = 0;
    for (Index j = 0; j < n; ++j) {
        auto& c = cols[j];
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        // Remove self-loop (diagonal) — we store below-diagonal only.
        c.erase(std::remove(c.begin(), c.end(), j), c.end());
        for (Index i : c) {
            perm_ridx.push_back(i);
        }
        perm_cptr[j + 1] = static_cast<Index>(perm_ridx.size());
    }
}

// Run ordering + symbolic Cholesky on a CSC lower-triangle pattern. OverWork
// once the factor's work passes max_work and OverMemory once the factor takes
// more than max_bytes (0: no limit) or has more entries than an Index counts,
// both before L's pattern is allocated.
static SymbolicStatus symbolicAnalyze(Index n, const std::vector<Index>& col_starts,
                                      const std::vector<Index>& row_indices, SymbolicFact& sym,
                                      BarrierOrdering ordering = BarrierOrdering::Auto,
                                      bool verbose = false, double max_work = 0.0,
                                      std::size_t max_bytes = 0, const Deadline& deadline = {}) {
    sym.n = n;
    sym.factor_work = 0.0;
    if (n == 0) {
        sym.perm.clear();
        sym.iperm.clear();
        sym.l_col_ptr.assign(1, 0);
        sym.l_row_idx.reset();
        sym.l_nnz = 0;
        sym.l_row_ptr.assign(1, 0);
        sym.l_row_cols.reset();
        return SymbolicStatus::Ready;
    }

    // Select ordering.
    BarrierOrdering effective = ordering;
    if (effective != BarrierOrdering::Amd && effective != BarrierOrdering::Nd) {
        effective = autoSelectOrdering();
    }

    const bool ordered =
        effective == BarrierOrdering::Nd
            ? detail::ndOrder(n, col_starts, row_indices, sym.perm, sym.iperm, deadline)
            : amdOrder(n, col_starts, row_indices, sym.perm, sym.iperm, {}, nullptr, deadline);
    if (!ordered) {
        return SymbolicStatus::Interrupted;
    }

    // Permute pattern.
    std::vector<Index> pcptr, pridx;
    permutePattern(n, col_starts, row_indices, sym.iperm, pcptr, pridx);

    // Build row→column adjacency for etree computation.
    std::vector<std::vector<Index>> row_adj(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        for (Index p = pcptr[j]; p < pcptr[j + 1]; ++p) {
            Index i = pridx[p];
            if (i > j) {
                row_adj[i].push_back(j);
            }
        }
    }

    // Elimination tree.
    std::vector<Index> parent(static_cast<size_t>(n), -1);
    {
        std::vector<Index> ancestor(static_cast<size_t>(n), -1);
        for (Index k = 0; k < n; ++k) {
            for (Index j : row_adj[k]) {
                Index i = j;
                while (i != -1 && i != k) {
                    Index inext = ancestor[i];
                    ancestor[i] = k;
                    if (inext == -1) {
                        parent[i] = k;
                    }
                    i = inext;
                }
            }
        }
    }

    // Symbolic factorization, one row at a time: row k of L is the union of
    // the etree paths from each j with A(k,j) != 0, j < k, up towards k (the
    // row subtree; Liu 1986, cs_ereach). Walking up from a column's own
    // entries instead misses the fill a column inherits from its children,
    // and the numeric LDL' then drops it (#270).
    // Walked twice: once to count, so that a factor over a limit is refused
    // before any of it is allocated, and once to fill.
    std::vector<Index> flag(static_cast<size_t>(n), -1);
    const auto walkRow = [&](Index k, auto&& visit) {
        flag[k] = k;
        for (Index j : row_adj[k]) {
            for (Index c = j; c != -1 && flag[c] != k; c = parent[c]) {
                flag[c] = k;
                visit(c);
            }
        }
    };
    DeadlinePoll poll(deadline, kLdlPollEntries);
    const std::size_t max_entries =
        std::min(max_bytes != 0 ? max_bytes / kLdlEntryBytes : std::numeric_limits<size_t>::max(),
                 static_cast<std::size_t>(std::numeric_limits<Index>::max()));
    std::size_t entries = 0;
    std::vector<Index> col_count(static_cast<size_t>(n), 0);
    sym.l_row_ptr.assign(static_cast<size_t>(n + 1), 0);
    for (Index k = 0; k < n; ++k) {
        const std::size_t before = entries;
        walkRow(k, [&](Index c) {
            sym.factor_work += 2.0 * col_count[c] + 1.0;
            ++col_count[c];
            ++entries;
        });
        if (max_work > 0.0 && sym.factor_work > max_work) {
            return SymbolicStatus::OverWork;
        }
        if (entries > max_entries) {
            return SymbolicStatus::OverMemory;
        }
        if (poll.passed(static_cast<long long>(entries - before) + 1)) {
            return SymbolicStatus::Interrupted;
        }
        sym.l_row_ptr[k + 1] = static_cast<Index>(entries);
    }

    // Columns in CSC; rows k come in increasing order, so each is sorted.
    sym.l_col_ptr.assign(static_cast<size_t>(n + 1), 0);
    for (Index c = 0; c < n; ++c) {
        sym.l_col_ptr[c + 1] = sym.l_col_ptr[c] + col_count[c];
    }
    sym.l_nnz = sym.l_col_ptr[n];
    sym.l_row_idx = std::make_unique_for_overwrite<Index[]>(entries);
    sym.l_row_cols = std::make_unique_for_overwrite<Index[]>(entries);
    std::vector<Index> next(sym.l_col_ptr.begin(), sym.l_col_ptr.end() - 1);
    std::ranges::fill(flag, -1);
    for (Index k = 0; k < n; ++k) {
        Index q = sym.l_row_ptr[k];
        walkRow(k, [&](Index c) {
            sym.l_row_cols[q++] = c;
            sym.l_row_idx[next[c]++] = k;
        });
        if (poll.passed(static_cast<long long>(q - sym.l_row_ptr[k]) + 1)) {
            return SymbolicStatus::Interrupted;
        }
    }

    // Report fill-in quality.
    if (verbose) {
        Index nnz_a = static_cast<Index>(row_indices.size());
        const char* ordering_name = cpuOrderingName(effective);
        std::fprintf(stdout, "  Ordering: %s, n=%d, nnz(A)=%d, nnz(L)=%d, fill-in=%.2f\n",
                     ordering_name, n, nnz_a, sym.l_nnz,
                     nnz_a > 0 ? static_cast<double>(sym.l_nnz) / nnz_a : 0.0);
    }
    return SymbolicStatus::Ready;
}

// ============================================================================
// Augmented sparsity pattern
// ============================================================================

// Lower-triangle CSC of K = [[-Theta^{-1}, A']; [A, delta*I]]
// Dimension: (n + m) × (n + m).
static void computeAugPattern(const SparseMatrix& A, Index m, Index n,
                              std::vector<Index>& col_starts, std::vector<Index>& row_indices) {
    const Index dim = n + m;
    std::vector<std::vector<Index>> cols(static_cast<size_t>(dim));

    // Block (1,1): diagonal only, rows 0..n-1.
    for (Index j = 0; j < n; ++j) {
        cols[j].push_back(j);
    }

    // Block (2,1): A entries → row n+i, column j (lower triangle since n+i > j).
    for (Index i = 0; i < m; ++i) {
        auto rv = A.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            if (std::abs(rv.values[k]) > 0.0) {
                cols[rv.indices[k]].push_back(n + i);
            }
        }
    }

    // Block (2,2): diagonal only, rows n..n+m-1.
    for (Index i = 0; i < m; ++i) {
        cols[n + i].push_back(n + i);
    }

    // Convert to CSC.
    col_starts.resize(static_cast<size_t>(dim + 1));
    row_indices.clear();
    col_starts[0] = 0;
    for (Index j = 0; j < dim; ++j) {
        auto& c = cols[j];
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        for (Index i : c) {
            row_indices.push_back(i);
        }
        col_starts[j + 1] = static_cast<Index>(row_indices.size());
    }
}

std::vector<Index> selectDenseNeColumns(const SparseMatrix& matrix, const BarrierOptions& opts) {
    std::vector<Index> dense;
    if (opts.ne_max_dense_cols <= 0) {
        return dense;
    }
    const auto threshold = std::max<Index>(
        16, static_cast<Index>(opts.dense_col_fraction * static_cast<Real>(matrix.numRows())));
    for (Index j = 0; j < matrix.numCols(); ++j) {
        if (matrix.col(j).size() > threshold) {
            dense.push_back(j);
        }
    }
    std::stable_sort(dense.begin(), dense.end(),
                     [&](Index a, Index b) { return matrix.col(a).size() > matrix.col(b).size(); });
    if (dense.size() > static_cast<size_t>(opts.ne_max_dense_cols)) {
        dense.resize(static_cast<size_t>(opts.ne_max_dense_cols));
    }
    std::sort(dense.begin(), dense.end());
    return dense;
}

enum class NePatternStatus { Ready, Interrupted, TooLarge };

// Column k of the lower-triangular pattern lists k and the later rows that
// share a retained column of A with it.
NePatternStatus computeNePattern(const SparseMatrix& matrix, std::span<const char> dense,
                                 std::vector<Index>& starts, std::vector<Index>& indices,
                                 const Deadline& deadline = {}) {
    const Index m = matrix.numRows();
    starts.assign(static_cast<size_t>(m) + 1, 0);
    indices.clear();
    std::vector<Index> mark(static_cast<size_t>(m), -1);
    // Check by work done: a single row may touch many long columns.
    constexpr std::size_t kCheckEvery = std::size_t{1} << 20;
    std::size_t work = 0;
    for (Index k = 0; k < m; ++k) {
        if (work >= kCheckEvery) {
            work = 0;
            if (deadline.passed()) {
                return NePatternStatus::Interrupted;
            }
        }
        mark[k] = k;
        indices.push_back(k);
        const auto row = matrix.row(k);
        work += static_cast<std::size_t>(row.size()) + 1;
        for (const Index j : row.indices) {
            if (dense[j] != 0) {
                continue;
            }
            const auto column = matrix.col(j);
            work += static_cast<std::size_t>(column.size());
            for (const Index i : column.indices) {
                if (i > k && mark[i] != k) {
                    mark[i] = k;
                    indices.push_back(i);
                }
            }
        }
        if (indices.size() > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
            return NePatternStatus::TooLarge;
        }
        starts[k + 1] = static_cast<Index>(indices.size());
    }
    return NePatternStatus::Ready;
}

std::size_t sparseNeMatrixBytes(std::size_t entries, Index rows) {
    return (entries + static_cast<std::size_t>(rows)) * (sizeof(Index) + sizeof(Real));
}

// ============================================================================
// Forward / backward solves
// ============================================================================

// LDL' forward solve: L * x = b  (L unit lower triangular).
static void forwardSolveLDL(const SymbolicFact& sym, const Real* l_val, std::span<Real> b) {
    const Index n = sym.n;
    for (Index j = 0; j < n; ++j) {
        Real bj = b[j];
        for (Index p = sym.l_col_ptr[j]; p < sym.l_col_ptr[j + 1]; ++p) {
            b[sym.l_row_idx[p]] -= l_val[p] * bj;
        }
    }
}

// LDL' backward solve: L' * x = b  (L' unit upper triangular).
static void backwardSolveLDL(const SymbolicFact& sym, const Real* l_val, std::span<Real> b) {
    const Index n = sym.n;
    for (Index j = n - 1; j >= 0; --j) {
        for (Index p = sym.l_col_ptr[j]; p < sym.l_col_ptr[j + 1]; ++p) {
            b[j] -= l_val[p] * b[sym.l_row_idx[p]];
        }
    }
}

// LDL' diagonal scale: x = D^{-1} * b.
static void diagScaleLDL(const std::vector<Real>& d, std::span<Real> b) {
    for (Index j = 0; j < static_cast<Index>(d.size()); ++j) {
        b[j] /= d[j];
    }
}

// Binary search for L[j,k] in a sorted column of the symbolic factorization.
// Returns index into l_row_idx/l_val, or -1 if not found.
static Index findInColumn(const SymbolicFact& sym, Index k, Index j) {
    const Index* beg = sym.l_row_idx.get() + sym.l_col_ptr[k];
    const Index* end = sym.l_row_idx.get() + sym.l_col_ptr[k + 1];
    const Index* it = std::lower_bound(beg, end, j);
    if (it != end && *it == j) {
        return static_cast<Index>(sym.l_col_ptr[k] + (it - beg));
    }
    return -1;
}

// First unsigned number in a one-line file, or nullopt (missing, or "max").
std::optional<unsigned long long> readNumberFile(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) {
        return std::nullopt;
    }
    unsigned long long v = 0;
    const bool ok = std::fscanf(f, "%llu", &v) == 1;
    std::fclose(f);
    return ok ? std::optional{v} : std::nullopt;
}

// Headroom left under this process's cgroup v2 memory limit, or nullopt
// without one: in a container or systemd slice the cgroup's OOM killer, not
// the machine's free memory, is what ends an oversized factor.
std::optional<std::size_t> cgroupHeadroom() {
    std::FILE* f = std::fopen("/proc/self/cgroup", "r");
    if (f == nullptr) {
        return std::nullopt;
    }
    char line[4096];
    std::string path;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        // cgroup v2: the single line "0::/path".
        if (std::strncmp(line, "0::", 3) == 0) {
            path = line + 3;
            while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) {
                path.pop_back();
            }
            break;
        }
    }
    std::fclose(f);
    if (path.empty()) {
        return std::nullopt;
    }
    // The limit may sit on any ancestor (a slice above the process's scope):
    // the least headroom on the way up to the root binds.
    std::optional<std::size_t> least;
    while (!path.empty() && path != "/") {
        const std::string dir = "/sys/fs/cgroup" + path;
        const auto max = readNumberFile(dir + "/memory.max");
        const auto current = readNumberFile(dir + "/memory.current");
        if (max && current) {
            const auto h = static_cast<std::size_t>(*max > *current ? *max - *current : 0);
            least = least ? std::min(*least, h) : h;
        }
        path.resize(path.rfind('/'));
    }
    return least;
}

// The cap on a factor: `max_bytes`, a BarrierOptions cap, where set, else the
// memory available now: Linux MemAvailable (which counts reclaimable
// page cache), or free physical pages, bounded by the cgroup's headroom. A
// factor above it ends with a solver error rather than a failed allocation
// or, under overcommit, the OOM killer (#280). 0 when the platform does not
// say.
std::size_t factorMemoryCap(std::size_t max_bytes) {
    if (max_bytes != 0) {
        return max_bytes;
    }
    std::size_t cap = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                cap = static_cast<std::size_t>(kb) * 1024;
                break;
            }
        }
        std::fclose(f);
    }
#ifdef _SC_AVPHYS_PAGES
    if (cap == 0) {
        const long pages = sysconf(_SC_AVPHYS_PAGES);
        const long page_size = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_size > 0) {
            cap = static_cast<std::size_t>(pages) * static_cast<std::size_t>(page_size);
        }
    }
#endif
    if (const auto headroom = cgroupHeadroom()) {
        // At least 1 byte: 0 would read as "no cap".
        const std::size_t h = std::max<std::size_t>(*headroom, 1);
        cap = cap == 0 ? h : std::min(cap, h);
    }
    return cap;
}

std::string megabytes(std::size_t bytes) {
    return std::to_string(bytes >> 20) + " MB";
}

}  // anonymous namespace

// ============================================================================
// Normal equations: M = A*Theta*A' + reg*I, Theta = Z S^{-1}
// ============================================================================
//
// The Newton system shared by both normal-equations backends; they differ in
// how M is formed and factored (factorM) and solved (solveM).

class NormalEquationsSolver : public NewtonSolver {
public:
    bool setup(const SparseMatrix& A, Index m, Index n, const BarrierOptions& opts) override {
        a_ = &A;
        m_ = m;
        n_ = n;
        ir_steps_ = opts.ir_steps;
        newton_refine_steps_ =
            opts.newton_refine_steps >= 0 ? opts.newton_refine_steps : defaultNewtonRefineSteps();
        theta_.assign(static_cast<size_t>(n), 0.0);
        s_copy_.assign(static_cast<size_t>(n), 0.0);
        z_copy_.assign(static_cast<size_t>(n), 0.0);
        // M = sum_k theta_k a_k a_k' costs nnz(a_k)^2 per column k.
        col_nnz_.assign(static_cast<size_t>(n), 0.0);
        a_nnz_ = 0.0;
        for (Index i = 0; i < m; ++i) {
            const auto row = A.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                col_nnz_[row.indices[k]] += 1.0;
            }
            a_nnz_ += static_cast<double>(row.size());
        }
        form_flops_ = 0.0;
        for (const double c : col_nnz_) {
            form_flops_ += c * c;
        }
        return setupFactor(opts);
    }

    bool factorize(std::span<const Real> z, std::span<const Real> s, Real reg) override {
        reg_ = std::max(reg, 1e-12);
        for (Index j = 0; j < n_; ++j) {
            theta_[j] = z[j] / std::max(s[j], 1e-20);
            s_copy_[j] = s[j];
            z_copy_[j] = z[j];
        }
        return factorM();
    }

    bool solveNewton(std::span<const Real> rp, std::span<const Real> rd, std::span<const Real> rc,
                     std::span<Real> dz, std::span<Real> dy, std::span<Real> ds) override {
        solveOnce(rp, rd, rc, dz, dy, ds);
        if (newton_refine_steps_ > 0) {
            refineNewton(rp, rd, rc, dz, dy, ds);
        }
        return true;
    }

protected:
    virtual bool setupFactor(const BarrierOptions& opts) = 0;
    // Form M from theta_ and reg_ and factor it.
    virtual bool factorM() = 0;
    // Overwrite b with M^{-1} b.
    virtual void solveM(std::span<Real> b) const = 0;
    // Flops of factoring M once formed, and of one solveM.
    [[nodiscard]] virtual double factorMFlops() const = 0;
    [[nodiscard]] virtual double solveMFlops() const = 0;
    // The refinement steps on the whole Newton system that
    // BarrierOptions::newton_refine_steps = -1 asks for.
    [[nodiscard]] virtual Int defaultNewtonRefineSteps() const = 0;

    // The cost estimates of FactorStats: forming and factoring M; and one
    // solveNewton, i.e. 1 + ir_steps solves with M and 2 + 2 ir_steps
    // products with A or A' (2 nnz(A) flops each). The refinement on the
    // whole Newton system is left out: it runs only on an inaccurate solve,
    // and its residual check is two more products.
    // Columns in `left_out` are not formed into M (the sparse backend's dense
    // columns).
    void addCostEstimates(FactorStats& st, std::span<const Index> left_out = {}) const {
        const double ir = static_cast<double>(std::max<Int>(ir_steps_, 0));
        double form = form_flops_;
        for (const Index j : left_out) {
            form -= col_nnz_[static_cast<size_t>(j)] * col_nnz_[static_cast<size_t>(j)];
        }
        st.factor_flops = std::max(form, 0.0) + factorMFlops();
        st.solve_flops = (1.0 + ir) * solveMFlops() + (2.0 + 2.0 * ir) * 2.0 * a_nnz_;
    }

    // A pivot that cancels to (near) zero relative to its diagonal marks a
    // row linearly dependent on the earlier ones (or a row whose columns all
    // sit at their bounds). Perturbing it to a tiny positive value makes dy
    // blow up along that row, so it is set huge instead: the solve then leaves
    // that component of dy at zero, which drops the dependent row from the
    // step (the "Cholesky-infinity" rule of PCx and Wright's primal-dual
    // book). M carries reg on its diagonal, so the test is net of reg.
    static constexpr Real kDependentPivotTol = 1e-13;
    static constexpr Real kInfinitePivot = 1e128;

    // The scaled Newton residual below which refineNewton() leaves a
    // direction alone. It catches a solve that misses by a real share of its
    // right-hand side (greenbea: 20% of rp) and leaves the rest untouched: at
    // 1e-10 refinement ran on nearly every solve and cost ~10% on the sparse
    // backend's Netlib panel; at 1e-6, 75 of 90 instances keep their
    // trajectory and their time (#740).
    static constexpr Real kNewtonRefineTol = 1e-6;

    const SparseMatrix* a_ = nullptr;
    Index m_ = 0, n_ = 0;
    Int ir_steps_ = 2;
    Int newton_refine_steps_ = 0;
    Real reg_ = 1e-8;
    double a_nnz_ = 0.0;
    double form_flops_ = 0.0;
    std::vector<double> col_nnz_;
    std::vector<Real> theta_;
    std::vector<Real> s_copy_;
    std::vector<Real> z_copy_;

private:
    static Real maxAbs(std::span<const Real> v) {
        Real r = 0.0;
        for (const Real x : v) {
            r = std::max(r, std::abs(x));
        }
        return r;
    }

    // The residual of (dz, dy, ds) in A dz = rp, A'dy + ds = rd,
    // S dz + Z ds = rc, into e1, e2, e3; returns the largest of the three
    // infinity norms, each relative to 1 + its right-hand side's.
    Real newtonResidual(std::span<const Real> rp, std::span<const Real> rd,
                        std::span<const Real> rc, std::span<const Real> dz,
                        std::span<const Real> dy, std::span<const Real> ds, std::vector<Real>& e1,
                        std::vector<Real>& e2, std::vector<Real>& e3) const {
        e1.assign(static_cast<size_t>(m_), 0.0);
        a_->multiply(dz, e1);
        for (Index i = 0; i < m_; ++i) {
            e1[i] = rp[i] - e1[i];
        }
        e2.assign(static_cast<size_t>(n_), 0.0);
        a_->multiplyTranspose(dy, e2);
        e3.resize(static_cast<size_t>(n_));
        for (Index j = 0; j < n_; ++j) {
            e2[j] = rd[j] - e2[j] - ds[j];
            e3[j] = rc[j] - s_copy_[j] * dz[j] - z_copy_[j] * ds[j];
        }
        return std::max({maxAbs(e1) / (1.0 + maxAbs(rp)), maxAbs(e2) / (1.0 + maxAbs(rd)),
                         maxAbs(e3) / (1.0 + maxAbs(rc))});
    }

    // Iterative refinement on the whole Newton system (#740): solve again for
    // the residual and add the correction, while that shrinks the residual.
    // The refinement on M inside solveOnce() makes M dy = rhs hold to
    // rounding relative to rhs, but rhs = rp - A h, and once some z_j / s_j
    // is huge, |A h| is far above |rp| (greenbea: 1e9 against 0.3) and
    // dz = h + Theta A'dy cancels two such terms. A dz then misses rp by a
    // good share of rp itself, and the primal infeasibility climbs as mu
    // falls. A correction that does not shrink the residual (or is not
    // finite) is dropped, and refinement stops there: near the end, with s
    // at its floor, a correction can blow up instead of converging.
    void refineNewton(std::span<const Real> rp, std::span<const Real> rd, std::span<const Real> rc,
                      std::span<Real> dz, std::span<Real> dy, std::span<Real> ds) {
        Real err = newtonResidual(rp, rd, rc, dz, dy, ds, e1_, e2_, e3_);
        cz_.resize(static_cast<size_t>(n_));
        cy_.resize(static_cast<size_t>(m_));
        cs_.resize(static_cast<size_t>(n_));
        for (Int k = 0; k < newton_refine_steps_ && err > kNewtonRefineTol; ++k) {
            solveOnce(e1_, e2_, e3_, cz_, cy_, cs_);
            for (Index j = 0; j < n_; ++j) {
                cz_[j] += dz[j];
                cs_[j] += ds[j];
            }
            for (Index i = 0; i < m_; ++i) {
                cy_[i] += dy[i];
            }
            const Real next = newtonResidual(rp, rd, rc, cz_, cy_, cs_, f1_, f2_, f3_);
            if (!(next < err)) {
                break;
            }
            std::ranges::copy(cz_, dz.begin());
            std::ranges::copy(cy_, dy.begin());
            std::ranges::copy(cs_, ds.begin());
            e1_.swap(f1_);
            e2_.swap(f2_);
            e3_.swap(f3_);
            err = next;
        }
    }

    // One solve through M, refined on M ir_steps_ times.
    void solveOnce(std::span<const Real> rp, std::span<const Real> rd, std::span<const Real> rc,
                   std::span<Real> dz, std::span<Real> dy, std::span<Real> ds) const {
        // h[j] = rc[j]/s[j] - theta[j]*rd[j]
        std::vector<Real> h(static_cast<size_t>(n_));
        for (Index j = 0; j < n_; ++j) {
            Real sj = std::max(s_copy_[j], 1e-20);
            h[j] = rc[j] / sj - theta_[j] * rd[j];
        }

        // rhs = rp - A*h
        std::vector<Real> ah(static_cast<size_t>(m_), 0.0);
        a_->multiply(h, ah);
        std::vector<Real> rhs(static_cast<size_t>(m_));
        for (Index i = 0; i < m_; ++i) {
            rhs[i] = rp[i] - ah[i];
        }

        std::vector<Real> dy_vec(rhs.begin(), rhs.end());
        solveM(dy_vec);

        // Iterative refinement.
        for (Int ir = 0; ir < ir_steps_; ++ir) {
            std::vector<Real> at_dy_ir(static_cast<size_t>(n_), 0.0);
            a_->multiplyTranspose(dy_vec, at_dy_ir);
            for (Index j = 0; j < n_; ++j) {
                at_dy_ir[j] *= theta_[j];
            }
            std::vector<Real> m_dy(static_cast<size_t>(m_), 0.0);
            a_->multiply(at_dy_ir, m_dy);
            for (Index i = 0; i < m_; ++i) {
                m_dy[i] += reg_ * dy_vec[i];
            }

            std::vector<Real> corr(static_cast<size_t>(m_));
            for (Index i = 0; i < m_; ++i) {
                corr[i] = rhs[i] - m_dy[i];
            }
            solveM(corr);

            for (Index i = 0; i < m_; ++i) {
                dy_vec[i] += corr[i];
            }
        }

        for (Index i = 0; i < m_; ++i) {
            dy[i] = dy_vec[i];
        }

        // dz[j] = h[j] + theta[j] * (A'*dy)[j]
        std::vector<Real> at_dy(static_cast<size_t>(n_), 0.0);
        a_->multiplyTranspose(dy, at_dy);
        for (Index j = 0; j < n_; ++j) {
            dz[j] = h[j] + theta_[j] * at_dy[j];
        }

        // ds = rd - A'*dy
        for (Index j = 0; j < n_; ++j) {
            ds[j] = rd[j] - at_dy[j];
        }
    }

    // refineNewton()'s residuals (e for the kept direction, f for a
    // candidate) and its candidate direction.
    std::vector<Real> e1_, e2_, e3_, f1_, f2_, f3_;
    std::vector<Real> cz_, cy_, cs_;
};

// ============================================================================
// CpuCholeskySolver: Normal Equations + dense LL'
// ============================================================================
//
// Forms M densely each iteration and factors it with a dense Cholesky: m^2
// memory and m^3 time per iteration however sparse A is. The fill-reducing
// orderings selected by BarrierOptions::ordering do not apply here.

class CpuCholeskySolver final : public NormalEquationsSolver {
public:
    [[nodiscard]] FactorStats factorStats() const override {
        FactorStats st;
        addCostEstimates(st);
        return st;
    }

private:
    // Off: in a paired Netlib smoke it fixed nothing on this backend and cost
    // perold 22% (#740).
    [[nodiscard]] Int defaultNewtonRefineSteps() const override { return 0; }
    [[nodiscard]] double factorMFlops() const override {
        const auto m = static_cast<double>(m_);
        return m * m * m / 3.0;
    }
    [[nodiscard]] double solveMFlops() const override {
        const auto m = static_cast<double>(m_);
        return 2.0 * m * m;
    }

    bool setupFactor(const BarrierOptions& opts) override {
        const std::size_t bytes =
            static_cast<std::size_t>(m_) * static_cast<std::size_t>(m_) * sizeof(Real);
        const std::size_t cap = factorMemoryCap(opts.ne_max_bytes);
        if (cap != 0 && bytes > cap) {
            error_ = "dense normal equations need " + megabytes(bytes) + ", above the cap of " +
                     megabytes(cap) + "; the sparse normal-equations backend fits large LPs";
            return false;
        }
        return true;
    }

    // Reference implementation for Netlib-scale problems: forms M densely
    // and computes its Cholesky factor L stored densely (column-major, lower
    // triangle).
    bool factorM() override {
        const Index m = m_;
        const auto ld = static_cast<std::ptrdiff_t>(m);  // m^2 overflows an Index (#629)
        // Not zero-filled: the loop below writes every entry, column by
        // column, so the m^2 memory is first touched inside its deadline
        // checks rather than in one unbroken fill before them, seconds on a
        // large m (#347).
        const std::size_t entries = static_cast<std::size_t>(m) * static_cast<std::size_t>(m);
        if (ne_dense_size_ != entries) {
            ne_dense_.reset();
            ne_dense_size_ = 0;
            ne_dense_ = std::make_unique_for_overwrite<Real[]>(entries);
            ne_dense_size_ = entries;
        }

        // Build dense NE matrix M = A * Theta * A' + reg * I.
        // Column-major storage: M[i,j] = ne_dense_[i + j*m].
        std::vector<Real> tmp(static_cast<size_t>(n_), 0.0);
        std::vector<Real> ne_col(static_cast<size_t>(m_), 0.0);

        for (Index j = 0; j < m; ++j) {
            // Forming M is m products with A, O(m nnz(A)).
            if (deadline_.passed()) {
                return false;
            }
            auto rj = a_->row(j);
            for (Index k = 0; k < rj.size(); ++k) {
                tmp[rj.indices[k]] = theta_[rj.indices[k]] * rj.values[k];
            }
            std::fill(ne_col.begin(), ne_col.end(), 0.0);
            a_->multiply(tmp, ne_col);
            for (Index k = 0; k < rj.size(); ++k) {
                tmp[rj.indices[k]] = 0.0;
            }

            for (Index i = 0; i < m; ++i) {
                ne_dense_[i + j * ld] = ne_col[i];
            }
            ne_dense_[j + j * ld] += reg_;
        }

        // Dense Cholesky LL' factorization (in-place, lower triangle).
        // L is stored in the lower triangle of ne_dense_.
        std::vector<Real> diag_orig(static_cast<size_t>(m));
        for (Index j = 0; j < m; ++j) {
            diag_orig[j] = ne_dense_[j + j * ld];
        }
        for (Index j = 0; j < m; ++j) {
            // Once per column: the factor is O(m^3), minutes at large m
            // (#275).
            if (deadline_.passed()) {
                return false;
            }
            // Diagonal: L[j,j] = sqrt(M[j,j] - sum_{k<j} L[j,k]^2)
            Real sum = 0.0;
            for (Index k = 0; k < j; ++k) {
                Real ljk = ne_dense_[j + k * ld];
                sum += ljk * ljk;
            }
            Real diag = ne_dense_[j + j * ld] - sum;

            if (diag - reg_ <= kDependentPivotTol * (diag_orig[j] - reg_) || diag < 1e-30) {
                diag = kInfinitePivot;
            }

            ne_dense_[j + j * ld] = std::sqrt(diag);
            if (!std::isfinite(ne_dense_[j + j * ld]) || ne_dense_[j + j * ld] < 1e-30) {
                return false;
            }

            Real inv_diag = 1.0 / ne_dense_[j + j * ld];

            // Off-diagonal: L[i,j] = (M[i,j] - sum_{k<j} L[i,k]*L[j,k]) / L[j,j]
            for (Index i = j + 1; i < m; ++i) {
                Real s = 0.0;
                for (Index k = 0; k < j; ++k) {
                    s += ne_dense_[i + k * ld] * ne_dense_[j + k * ld];
                }
                ne_dense_[i + j * ld] = (ne_dense_[i + j * ld] - s) * inv_diag;
            }
        }

        return true;
    }

    void solveM(std::span<Real> b) const override {
        const Index m = m_;
        const auto ld = static_cast<std::ptrdiff_t>(m);
        // L * x = b
        for (Index j = 0; j < m; ++j) {
            b[j] /= ne_dense_[j + j * ld];
            for (Index i = j + 1; i < m; ++i) {
                b[i] -= ne_dense_[i + j * ld] * b[j];
            }
        }
        // L' * x = b
        for (Index j = m - 1; j >= 0; --j) {
            for (Index i = j + 1; i < m; ++i) {
                b[j] -= ne_dense_[i + j * ld] * b[i];
            }
            b[j] /= ne_dense_[j + j * ld];
        }
    }

    // Dense NE matrix / Cholesky factor (col-major, m x m), allocated
    // uninitialized (see factorM).
    std::unique_ptr<Real[]> ne_dense_;
    std::size_t ne_dense_size_ = 0;
};

// ============================================================================
// CpuSparseCholeskySolver: Normal Equations + sparse supernodal LL'
// ============================================================================
//
// The pattern of M (lower triangle, by row of A) is found once in setup,
// ordered with BarrierOptions::ordering and analyzed by SparseCholesky; each
// iteration forms M's entries on that pattern and refactors (#290).
//
// Dense columns (#314; Andersen 1996, Andersen & Andersen 2000 sec. 4.2): a
// column with k nonzeros puts a k x k dense block into M. The densest columns
// A_d are left out of the factor, which is then of M_s = A_s Theta_s A_s' +
// reg I, and M = M_s + A_d Theta_d A_d' is solved by the Woodbury identity.
// M_s can be singular where M is not (a row only dense columns cover, or one
// whose sparse part depends on other rows): such a pivot of M_s is not set
// infinite, which would drop the row from M too, but shifted by the row's
// diagonal in M, and the shift is taken back out exactly by a column
// sqrt(added) e_i with sign -1 (the modified Schur complement). With
// U = [A_d Theta_d^{1/2} | sqrt(added_i) e_i] and C =
// diag(I, -I), M = M_s' + U C U' and
//   M^{-1} b = M_s'^{-1} (b - U S^{-1} U' M_s'^{-1} b),  S = C + U' M_s'^{-1} U,
// S factored densely, symmetric and without pivoting, dense columns first.
// Its dense block I + U_d' M_s'^{-1} U_d is SPD with pivots >= 1; once that
// is eliminated, the compensation block is -(I + E' M^{-1} E)^{-1} (E the
// sqrt(added_i) e_i, by Woodbury on M + E E'), negative definite, and its
// pivot on row i is -mu_i / (mu_i + added_i), mu_i row i's pivot in M (plus
// the later shifts) with i eliminated last. So a row dependent in M as well
// shows up as a compensation pivot near 0 and is dropped by the
// dependent-pivot rule's own bar, on mu_i. Forming S takes one solve with
// M_s' per column of U, one column at a time, so no m x k block is stored.
// If S would be larger than max_schur_order (many shifted pivots), the dense
// columns go back into the factor, as without this handling; if that factor
// does not fit, they stay out and S may grow to twice the cap.

bool analyzeNeOrdering(Index m, std::span<const Index> starts, std::span<const Index> indices,
                       BarrierOrdering ordering, std::size_t cap, const Deadline& deadline,
                       SparseCholesky& factor, double& ordering_seconds) {
    const auto t0 = SolveClock::now();
    std::vector<Index> perm;
    std::vector<Index> iperm;
    const bool ordered = ordering == BarrierOrdering::Nd
                             ? detail::ndOrder(m, starts, indices, perm, iperm, deadline)
                             : amdOrder(m, starts, indices, perm, iperm, {}, nullptr, deadline);
    ordering_seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();
    return ordered && factor.analyzeSymbolic(m, starts, indices, perm, cap, deadline);
}

bool screenNeOrderings(Index m, std::span<const Index> starts, std::span<const Index> indices,
                       std::size_t cap, const Deadline& deadline, bool verbose,
                       BarrierOrdering& ordering, double& ordering_seconds, SparseCholesky& factor,
                       std::string& error) {
    // The heuristic goes first and wins exact ties. Only symbolic state is
    // held while comparing the candidates. Both trials share the deadline.
    // The cap covers M and one resident factor. During setup we keep the
    // first fitting layout while analyzing the other ordering.
    ordering = autoSelectOrdering();
    const BarrierOrdering alternate =
        ordering == BarrierOrdering::Amd ? BarrierOrdering::Nd : BarrierOrdering::Amd;
    const auto t0 = SolveClock::now();
    factor = SparseCholesky{};
    SparseCholesky other;
    double alternate_seconds = 0.0;
    std::string first_error;
    std::string alternate_error;
    const auto trial = [&](BarrierOrdering choice, SparseCholesky& candidate, double& seconds,
                           std::string& failure) {
        bool fits = false;
        try {
            fits = analyzeNeOrdering(m, starts, indices, choice, cap, deadline, candidate, seconds);
            if (!fits) {
                failure = candidate.error();
            }
        } catch (const std::bad_alloc&) {
            failure = "out of memory in sparse normal-equations ordering";
        }
        if (verbose && !deadline.passed()) {
            const auto& st = candidate.stats();
            const auto bytes =
                st.stored == 0 ? "unavailable" : std::to_string(candidate.factorBytes());
            std::printf(
                "  NE ordering trial: ordering=%s nnz(L)=%zu bytes=%s flops=%.6e "
                "ordering_time=%.4fs symbolic_time=%.4fs %s\n",
                cpuOrderingName(choice), st.nnz_l, bytes.c_str(), st.factor_flops, seconds,
                st.analyze_seconds, fits ? "fits" : failure.c_str());
        }
        return fits;
    };
    const bool fits = trial(ordering, factor, ordering_seconds, first_error);
    if (deadline.passed()) {
        return false;
    }
    const bool alternate_fits = trial(alternate, other, alternate_seconds, alternate_error);
    if (deadline.passed()) {
        return false;
    }
    if (!fits && !alternate_fits) {
        error = std::string("no screened normal-equations factor fits: ") +
                cpuOrderingName(ordering) + ": " + first_error + "; " + cpuOrderingName(alternate) +
                ": " + alternate_error;
        return false;
    }
    const auto score = [](const SparseCholesky& candidate) {
        return std::pair{candidate.stats().factor_flops, candidate.factorBytes()};
    };
    if (alternate_fits && (!fits || score(other) < score(factor))) {
        factor = std::move(other);
        ordering = alternate;
        ordering_seconds = alternate_seconds;
    }
    if (verbose) {
        const double elapsed = std::chrono::duration<double>(SolveClock::now() - t0).count();
        std::printf("  NE ordering selection: %s screening_time=%.4fs\n", cpuOrderingName(ordering),
                    elapsed);
    }
    return true;
}

class CpuSparseCholeskySolver final : public NormalEquationsSolver {
public:
    explicit CpuSparseCholeskySolver(Index max_schur_order) : max_schur_order_(max_schur_order) {}

    [[nodiscard]] FactorStats factorStats() const override {
        FactorStats st{chol_.stats().nnz_l, static_cast<Index>(dense_cols_.size()), schur_order_,
                       schur_dropped_};
        addCostEstimates(st, dense_cols_);
        return st;
    }

private:
    // On: in a paired Netlib smoke it solved greenbea (an Error without it)
    // and left the rest's time unchanged (#740).
    [[nodiscard]] Int defaultNewtonRefineSteps() const override { return 2; }
    // The Cholesky factor of M_s; the dense columns' Schur complement adds to
    // both, and is left out of the estimate.
    [[nodiscard]] double factorMFlops() const override { return chol_.stats().factor_flops; }
    [[nodiscard]] double solveMFlops() const override {
        return 4.0 * static_cast<double>(chol_.stats().nnz_l);
    }

    // With dense columns out, a pivot of M_s at or below this fraction of the
    // row's diagonal in M (net of reg) is shifted too: a near-dependent row
    // (its pivot left at about reg) would otherwise make M_s' as
    // ill-conditioned as reg is small, and the Woodbury solve would lose those
    // digits. The bar is on M's diagonal, not M_s's: on a row the dense
    // columns carry almost alone, M_s's pivot is tiny next to M's and makes
    // S lose its digits just the same (Netlib brandy, #315).
    static constexpr Real kShiftTol = 1e-6;

    void findDenseColumns(const BarrierOptions& opts) {
        dense_cols_ = selectDenseNeColumns(*a_, opts);
        is_dense_.assign(static_cast<size_t>(n_), 0);
        for (const Index j : dense_cols_) {
            is_dense_[j] = 1;
        }
    }

    bool setupFactor(const BarrierOptions& opts) override {
        opts_ = opts;
        findDenseColumns(opts);
        return analyzePattern();
    }

    // Pattern of M_s (without the columns in dense_cols_), ordered and
    // analyzed.
    bool analyzePattern() {
        analyzed_ = false;
        const BarrierOptions& opts = opts_;
        const Index m = m_;
        // The pattern, the ordering and the analysis all check the deadline
        // (#347): on a large LP each takes seconds.
        auto timedOut = [&] {
            if (!deadline_.passed()) {
                return false;
            }
            error_ = deadline_.stopped() ? "stopped in the normal-equations analysis"
                                         : "time limit reached in the normal-equations analysis";
            return true;
        };
        switch (computeNePattern(*a_, is_dense_, ne_ptr_, ne_idx_, deadline_)) {
            case NePatternStatus::Interrupted:
                timedOut();
                return false;
            case NePatternStatus::TooLarge:
                error_ = "normal-equations pattern has more than 2^31 entries";
                return false;
            case NePatternStatus::Ready:
                break;
        }

        BarrierOrdering ordering = opts.ordering;
        if (ordering == BarrierOrdering::Auto || ordering == BarrierOrdering::CuDSS) {
            ordering = autoSelectOrdering();
        }
        SparseCholesky::setBlasThreads(opts.threads);

        // The factor shares the cap with M's pattern and its values (an Index
        // and a Real per entry, held for the solve); 1 byte left when they
        // alone fill it, so analyze refuses rather than reading 0 as no cap.
        std::size_t cap = factorMemoryCap(opts.ne_max_bytes);
        if (cap != 0) {
            const std::size_t ne_bytes = sparseNeMatrixBytes(ne_idx_.size(), m);
            cap = cap > ne_bytes ? cap - ne_bytes : 1;
        }
        double order_seconds = 0.0;
        const bool screened = ordering == BarrierOrdering::Screened;
        const bool symbolic =
            screened ? screenNeOrderings(m, ne_ptr_, ne_idx_, cap, deadline_, opts.verbose,
                                         ordering, order_seconds, chol_, error_)
                     : analyzeNeOrdering(m, ne_ptr_, ne_idx_, ordering, cap, deadline_, chol_,
                                         order_seconds);
        if (!symbolic && (timedOut() || screened)) {
            return false;
        }
        chol_.setLowerTriangleUpdates(opts.ne_lower_updates);
        const bool analyzed = symbolic && chol_.prepareNumeric(ne_ptr_, ne_idx_, deadline_);
        // Printed also when the factor is refused: its size is the finding.
        if (opts.verbose) {
            const auto& st = chol_.stats();
            std::printf(
                "  NE Cholesky: m=%d dense_cols=%zu nnz(M)=%zu nnz(L)=%zu supernodes=%d "
                "(widest %d) factor=%s ordering=%s %.2fs analysis=%.2fs blas=%s "
                "bytes=%zu flops=%.6e\n",
                m, dense_cols_.size(), st.nnz_input, st.nnz_l, st.num_supernodes,
                st.max_supernode_cols, megabytes(chol_.factorBytes()).c_str(),
                cpuOrderingName(ordering), order_seconds, st.analyze_seconds,
                SparseCholesky::blasAvailable() ? "yes" : "no", chol_.factorBytes(),
                st.factor_flops);
        }
        if (!analyzed) {
            error_ = chol_.error();
            return false;
        }
        ne_val_.assign(ne_idx_.size(), 0.0);
        work_.assign(static_cast<size_t>(m), 0.0);
        if (!dense_cols_.empty()) {
            dense_share_.assign(static_cast<size_t>(m), 0.0);
            shift_.assign(static_cast<size_t>(m), 0.0);
            full_diag_.assign(static_cast<size_t>(m), 0.0);
            ucol_.assign(static_cast<size_t>(m), 0.0);
        }
        analyzed_ = true;
        return true;
    }

    // S would be too large: put the dense columns back into the factor for
    // the rest of the solve. If that factor does not fit, keep them out and
    // let S grow past the cap instead.
    bool keepDenseColumnsIn() {
        std::vector<Index> saved;
        saved.swap(dense_cols_);
        std::fill(is_dense_.begin(), is_dense_.end(), 0);
        schur_order_ = 0;
        if (opts_.verbose) {
            std::printf(
                "  NE Cholesky: dense-column Schur complement of order > %d, %zu dense "
                "columns back into the factor\n",
                max_schur_order_, saved.size());
        }
        if (analyzePattern()) {
            return true;
        }
        if (deadline_.passed()) {
            return false;  // cut short, not refused: nothing to fall back to
        }
        if (opts_.verbose) {
            std::printf("  NE Cholesky: that factor does not fit (%s); dense columns kept out\n",
                        error_.c_str());
        }
        dense_cols_ = std::move(saved);
        for (const Index j : dense_cols_) {
            is_dense_[j] = 1;
        }
        schur_uncapped_ = true;
        if (!analyzePattern()) {
            return false;
        }
        error_.clear();
        return true;
    }

    bool factorM() override {
        const Index m = m_;
        if (!analyzed_) {
            return false;  // a failed re-analysis left the arrays out of step
        }
        error_.clear();
        // Column k of M_s: sum over the sparse columns j of row k of
        // theta_j a_kj a_j, gathered on the pattern's rows i >= k.
        for (Index k = 0; k < m; ++k) {
            const auto rk = a_->row(k);
            for (Index q = 0; q < rk.size(); ++q) {
                const Index j = rk.indices[q];
                if (is_dense_[j] != 0) {
                    continue;
                }
                const Real t = theta_[j] * rk.values[q];
                const auto cj = a_->col(j);
                for (Index p = 0; p < cj.size(); ++p) {
                    const Index i = cj.indices[p];
                    if (i >= k) {
                        work_[i] += t * cj.values[p];
                    }
                }
            }
            for (Index p = ne_ptr_[k]; p < ne_ptr_[k + 1]; ++p) {
                const Index i = ne_idx_[p];
                ne_val_[p] = work_[i];
                work_[i] = 0.0;
            }
            ne_val_[ne_ptr_[k]] += reg_;  // the diagonal comes first
        }
        SparseCholesky::PivotRule rule;
        rule.dependent_tol = kDependentPivotTol;
        rule.diag_offset = reg_;
        rule.infinite_pivot = kInfinitePivot;
        schur_order_ = 0;
        schur_dropped_ = 0;
        if (dense_cols_.empty()) {
            return chol_.factorize(ne_val_, rule, deadline_);
        }
        std::fill(dense_share_.begin(), dense_share_.end(), 0.0);
        for (const Index j : dense_cols_) {
            const auto cj = a_->col(j);
            for (Index p = 0; p < cj.size(); ++p) {
                dense_share_[cj.indices[p]] += theta_[j] * cj.values[p] * cj.values[p];
            }
        }
        // Every dependent pivot of M_s is shifted by its row's diagonal in M
        // (net of reg), not only on rows the dense columns reach: a row whose
        // sparse part repeats a reached row's is dependent in M_s alone too.
        // The compensation pivot then tells whether M drops it. Only a row
        // empty in A keeps the infinite rule here.
        for (Index i = 0; i < m; ++i) {
            full_diag_[i] = ne_val_[ne_ptr_[i]] - reg_ + dense_share_[i];
            shift_[i] = std::max(full_diag_[i], 0.0);
        }
        rule.dependent_shift = shift_;
        rule.shift_reference = shift_;  // M's diagonal, net of reg
        rule.shift_tol = kShiftTol;
        if (!chol_.factorize(ne_val_, rule, deadline_)) {
            return false;
        }
        const auto t = static_cast<Index>(dense_cols_.size() + chol_.shiftedPivots().size());
        if (schur_uncapped_ && t > 2 * max_schur_order_) {
            // Past twice the cap S is too large to form (t^2 reals, t^3 work).
            error_ = "dense-column Schur complement of order " + std::to_string(t) +
                     " and a full factor that does not fit";
            return false;
        }
        if (!schur_uncapped_ && t > max_schur_order_) {
            if (!keepDenseColumnsIn()) {
                return false;
            }
            return factorM();
        }
        return factorSchur();
    }

    // Column q of U, into ucol_ (all zero on entry).
    void scatterU(Index q) const {
        const auto k = static_cast<Index>(dense_cols_.size());
        if (q < k) {
            const Index j = dense_cols_[q];
            const Real s = std::sqrt(theta_[j]);
            const auto cj = a_->col(j);
            for (Index p = 0; p < cj.size(); ++p) {
                ucol_[cj.indices[p]] = s * cj.values[p];
            }
        } else {
            const auto& sp = chol_.shiftedPivots()[q - k];
            ucol_[sp.row] = std::sqrt(sp.added);
        }
    }

    // out = U' x.
    void applyUt(std::span<const Real> x, std::span<Real> out) const {
        const auto k = static_cast<Index>(dense_cols_.size());
        for (Index q = 0; q < k; ++q) {
            const Index j = dense_cols_[q];
            const auto cj = a_->col(j);
            Real s = 0.0;
            for (Index p = 0; p < cj.size(); ++p) {
                s += cj.values[p] * x[cj.indices[p]];
            }
            out[q] = std::sqrt(theta_[j]) * s;
        }
        const auto& shifted = chol_.shiftedPivots();
        for (size_t r = 0; r < shifted.size(); ++r) {
            out[k + static_cast<Index>(r)] = std::sqrt(shifted[r].added) * x[shifted[r].row];
        }
    }

    // Form S = C + U' M_s'^{-1} U and factor it.
    bool factorSchur() {
        const auto k = static_cast<Index>(dense_cols_.size());
        const auto& shifted = chol_.shiftedPivots();
        const auto t = k + static_cast<Index>(shifted.size());
        schur_order_ = t;
        const auto tt = static_cast<size_t>(t);
        schur_.assign(tt * tt, 0.0);  // column-major
        schur_rhs_.assign(tt, 0.0);
        // work_ is all zero outside factorM's gather: the solve's vector.
        for (Index q = 0; q < t; ++q) {
            scatterU(q);
            std::swap(ucol_, work_);
            chol_.solve(work_);
            applyUt(work_, std::span<Real>(schur_).subspan(static_cast<size_t>(q) * tt, tt));
            std::fill(work_.begin(), work_.end(), 0.0);
            schur_[static_cast<size_t>(q) * tt + static_cast<size_t>(q)] += q < k ? 1.0 : -1.0;
        }
        // Elimination in place without pivoting (see the class comment for
        // the pivots' signs). A dense pivot is >= 1 in exact arithmetic; one
        // under 1/2 means S lost all its digits to rounding, and the factor
        // fails (the caller retries with more reg). A compensation pivot
        // -mu / (mu + added) at or above the bar where mu, net of reg, is
        // dependent by kDependentPivotTol of M's diagonal drops row i as the
        // full factor's infinite pivot does: an infinite shift there is C's
        // entry -1 made infinite, so C^{-1}'s entry 0 and S's diagonal one
        // larger, which changes this pivot alone, by +1.
        auto at = [&](Index r, Index c) -> Real& {
            return schur_[static_cast<size_t>(c) * tt + static_cast<size_t>(r)];
        };
        schur_dropped_ = 0;
        for (Index c = 0; c < t; ++c) {
            Real& p = at(c, c);
            if (!std::isfinite(p) || (c < k && p < 0.5)) {
                error_ = "dense-column Schur complement lost its accuracy";
                return false;
            }
            if (c >= k) {
                const auto& sp = shifted[static_cast<size_t>(c - k)];
                const Real dep =
                    kDependentPivotTol * full_diag_[static_cast<size_t>(sp.row)] + reg_;
                if (p >= -dep / (dep + sp.added)) {
                    p += 1.0;
                    ++schur_dropped_;
                }
            }
            const Real inv = 1.0 / p;
            for (Index r = c + 1; r < t; ++r) {
                at(r, c) *= inv;
            }
            for (Index cc = c + 1; cc < t; ++cc) {
                const Real u = at(c, cc);
                if (u == 0.0) {
                    continue;
                }
                for (Index r = c + 1; r < t; ++r) {
                    at(r, cc) -= at(r, c) * u;
                }
            }
        }
        return true;
    }

    // schur_rhs_ = S^{-1} schur_rhs_.
    void solveSchur() const {
        const auto t = schur_order_;
        const auto tt = static_cast<size_t>(t);
        auto at = [&](Index r, Index c) {
            return schur_[static_cast<size_t>(c) * tt + static_cast<size_t>(r)];
        };
        auto& w = schur_rhs_;
        for (Index c = 0; c < t; ++c) {
            for (Index r = c + 1; r < t; ++r) {
                w[r] -= at(r, c) * w[c];
            }
        }
        for (Index c = t - 1; c >= 0; --c) {
            w[c] /= at(c, c);
            for (Index r = 0; r < c; ++r) {
                w[r] -= at(r, c) * w[c];
            }
        }
    }

    void solveM(std::span<Real> b) const override {
        chol_.solve(b);
        if (schur_order_ == 0) {
            return;
        }
        applyUt(b, schur_rhs_);
        solveSchur();
        // ucol_ = U w, then b -= M_s'^{-1} U w.
        const auto k = static_cast<Index>(dense_cols_.size());
        for (Index q = 0; q < schur_order_; ++q) {
            const Real w = schur_rhs_[q];
            if (q < k) {
                const Index j = dense_cols_[q];
                const Real s = std::sqrt(theta_[j]) * w;
                const auto cj = a_->col(j);
                for (Index p = 0; p < cj.size(); ++p) {
                    ucol_[cj.indices[p]] += s * cj.values[p];
                }
            } else {
                const auto& sp = chol_.shiftedPivots()[q - k];
                ucol_[sp.row] += std::sqrt(sp.added) * w;
            }
        }
        chol_.solve(ucol_);
        for (Index i = 0; i < m_; ++i) {
            b[i] -= ucol_[i];
        }
        std::fill(ucol_.begin(), ucol_.end(), 0.0);
    }

    std::vector<Index> ne_ptr_;
    std::vector<Index> ne_idx_;
    std::vector<Real> ne_val_;
    std::vector<Real> work_;
    SparseCholesky chol_;

    std::vector<Index> dense_cols_;  // the columns left out of the factor, ascending
    std::vector<char> is_dense_;
    std::vector<Real> dense_share_;  // D_i = sum over dense j of theta_j a_ij^2
    std::vector<Real> shift_;        // the dependent-pivot shift per row
    std::vector<Real> full_diag_;    // M's diagonal net of reg, per row
    BarrierOptions opts_;
    Index max_schur_order_;
    bool schur_uncapped_ = false;  // the full factor did not fit: S may pass the cap
    bool analyzed_ = false;        // pattern, ne_val_ and chol_ agree
    Index schur_order_ = 0;        // k + shifted pivots; 0: no Schur step
    Index schur_dropped_ = 0;      // compensation pivots dropped (rows dependent in M)
    std::vector<Real> schur_;      // LU of S (unit L), column-major
    mutable std::vector<Real> schur_rhs_;
    mutable std::vector<Real> ucol_;  // m-vector scratch, all zero between uses
};

// ============================================================================
// CpuAugmentedSolver: Augmented system + sparse LDL'
// ============================================================================

class CpuAugmentedSolver final : public NewtonSolver {
public:
    bool setup(const SparseMatrix& A, Index m, Index n, const BarrierOptions& opts) override {
        a_ = &A;
        m_ = m;
        n_ = n;
        ir_steps_ = opts.ir_steps;
        dim_ = n + m;

        // Augmented sparsity pattern.
        std::vector<Index> aug_cptr, aug_ridx;
        computeAugPattern(A, m, n, aug_cptr, aug_ridx);

        // Symbolic analysis with selected ordering.
        max_work_ = opts.max_factor_work;
        work_ = 0.0;
        const std::size_t cap = factorMemoryCap(opts.augmented_max_bytes);
        switch (symbolicAnalyze(dim_, aug_cptr, aug_ridx, sym_, opts.ordering, opts.verbose,
                                max_work_, cap, deadline_)) {
            case SymbolicStatus::Ready:
                break;
            case SymbolicStatus::Interrupted:
                error_ = "stopped in the augmented system's analysis";
                return false;
            case SymbolicStatus::OverWork:
                error_ = kOverWork;
                return false;
            case SymbolicStatus::OverMemory:
                // The count stops at the lower of its two limits, so the size is
                // not known.
                error_ = "augmented system's factor is above the cap of " +
                         (cap != 0 && cap / kLdlEntryBytes <= static_cast<std::size_t>(
                                                                  std::numeric_limits<Index>::max())
                              ? megabytes(cap)
                              : std::string("2^31 - 1 entries"));
                return false;
        }

        // Written in full by every factorization before it is read.
        l_val_ = std::make_unique_for_overwrite<Real[]>(static_cast<size_t>(sym_.l_nnz));
        d_.resize(static_cast<size_t>(dim_), 0.0);

        return true;
    }

    bool factorize(std::span<const Real> z, std::span<const Real> s, Real reg) override {
        if (max_work_ > 0.0 && work_ + sym_.factor_work > max_work_) {
            error_ = kOverWork;
            return false;
        }
        work_ += sym_.factor_work;
        reg_ = std::max(reg, 1e-12);

        z_copy_.assign(z.begin(), z.end());
        s_copy_.assign(s.begin(), s.end());

        return numericLDL();
    }

    bool solveNewton(std::span<const Real> rp, std::span<const Real> rd, std::span<const Real> rc,
                     std::span<Real> dz, std::span<Real> dy, std::span<Real> ds) override {
        // Form augmented RHS:
        //   rhs_x[j] = rd[j] - rc[j]/z[j]   for j = 0..n-1
        //   rhs_y[i] = rp[i]                  for i = 0..m-1
        std::vector<Real> rhs(static_cast<size_t>(dim_));
        for (Index j = 0; j < n_; ++j) {
            rhs[j] = rd[j] - rc[j] / std::max(z_copy_[j], 1e-20);
        }
        for (Index i = 0; i < m_; ++i) {
            rhs[n_ + i] = rp[i];
        }

        // Permute RHS.
        std::vector<Real> rhs_perm(static_cast<size_t>(dim_));
        for (Index i = 0; i < dim_; ++i) {
            rhs_perm[sym_.iperm[i]] = rhs[i];
        }

        // Solve K * sol = rhs  via  L * D * L' * sol = rhs.
        forwardSolveLDL(sym_, l_val_.get(), rhs_perm);
        diagScaleLDL(d_, rhs_perm);
        backwardSolveLDL(sym_, l_val_.get(), rhs_perm);

        // Iterative refinement.
        for (Int ir = 0; ir < ir_steps_; ++ir) {
            // Unpermute current solution: the inverse of the permute above,
            // so iperm, not perm (perm read a different entry unless the
            // ordering was its own inverse, #270).
            std::vector<Real> sol(static_cast<size_t>(dim_));
            for (Index i = 0; i < dim_; ++i) {
                sol[i] = rhs_perm[sym_.iperm[i]];
            }

            // Compute K * sol.
            std::vector<Real> ksol(static_cast<size_t>(dim_), 0.0);
            // Block (1,1): -Theta^{-1} * sol_x
            for (Index j = 0; j < n_; ++j) {
                ksol[j] = -(s_copy_[j] / std::max(z_copy_[j], 1e-20)) * sol[j];
            }
            // Block (1,2): A' * sol_y
            std::span<const Real> sol_y(sol.data() + n_, static_cast<size_t>(m_));
            std::vector<Real> at_sol_y(static_cast<size_t>(n_), 0.0);
            a_->multiplyTranspose(sol_y, at_sol_y);
            for (Index j = 0; j < n_; ++j) {
                ksol[j] += at_sol_y[j];
            }

            // Block (2,1): A * sol_x
            std::span<const Real> sol_x(sol.data(), static_cast<size_t>(n_));
            std::vector<Real> a_sol_x(static_cast<size_t>(m_), 0.0);
            a_->multiply(sol_x, a_sol_x);
            for (Index i = 0; i < m_; ++i) {
                ksol[n_ + i] = a_sol_x[i] + reg_ * sol[n_ + i];
            }

            // Residual = rhs - K*sol.
            std::vector<Real> resid(static_cast<size_t>(dim_));
            for (Index i = 0; i < dim_; ++i) {
                resid[i] = rhs[i] - ksol[i];
            }

            // Solve correction.
            std::vector<Real> corr(static_cast<size_t>(dim_));
            for (Index i = 0; i < dim_; ++i) {
                corr[sym_.iperm[i]] = resid[i];
            }
            forwardSolveLDL(sym_, l_val_.get(), corr);
            diagScaleLDL(d_, corr);
            backwardSolveLDL(sym_, l_val_.get(), corr);

            for (Index i = 0; i < dim_; ++i) {
                rhs_perm[i] += corr[i];
            }
        }

        // Unpermute and recover.
        std::vector<Real> sol(static_cast<size_t>(dim_));
        for (Index i = 0; i < dim_; ++i) {
            sol[i] = rhs_perm[sym_.iperm[i]];
        }

        // dz = sol[0..n-1], dy = sol[n..n+m-1]
        for (Index j = 0; j < n_; ++j) {
            dz[j] = sol[j];
        }
        for (Index i = 0; i < m_; ++i) {
            dy[i] = sol[n_ + i];
        }

        // ds = (rc - s*dz) / z
        for (Index j = 0; j < n_; ++j) {
            ds[j] = (rc[j] - s_copy_[j] * dz[j]) / std::max(z_copy_[j], 1e-20);
        }

        return true;
    }

private:
    static constexpr const char* kOverWork = "the augmented factorizations pass max_factor_work";

    // Left-looking numeric LDL' (unit diagonal L, diagonal D can be negative).
    bool numericLDL() {
        std::fill(d_.begin(), d_.end(), 0.0);

        std::vector<Real> w(static_cast<size_t>(dim_), 0.0);

        // Within a column too, by the entries passed over: one can take
        // seconds (#1184).
        DeadlinePoll poll(deadline_, kLdlPollEntries);
        for (Index j = 0; j < dim_; ++j) {
            // Once per column: fill-in can make this minutes long (#275).
            if (deadline_.passed()) {
                return false;
            }
            // Scatter augmented matrix column j into w.
            scatterAugColumn(j, w);

            // Column modifications: for each k < j with L[j,k] != 0.
            for (Index q = sym_.l_row_ptr[j]; q < sym_.l_row_ptr[j + 1]; ++q) {
                const Index k = sym_.l_row_cols[q];
                if (poll.passed(sym_.l_col_ptr[k + 1] - sym_.l_col_ptr[k])) {
                    return false;
                }
                // Find L[j,k] via binary search (l_row_idx is sorted).
                Index pk = findInColumn(sym_, k, j);
                Real ljk = (pk >= 0) ? l_val_[pk] : 0.0;

                Real ljk_dk = ljk * d_[k];

                // Diagonal: w[j] -= ljk * D[k] * ljk
                w[j] -= ljk_dk * ljk;

                // Off-diagonal: w[i] -= L[i,k] * D[k] * ljk
                for (Index p = sym_.l_col_ptr[k]; p < sym_.l_col_ptr[k + 1]; ++p) {
                    if (sym_.l_row_idx[p] > j) {
                        w[sym_.l_row_idx[p]] -= l_val_[p] * ljk_dk;
                    }
                }
            }

            // Pivot (D[j] = w[j], can be negative for indefinite systems).
            d_[j] = w[j];

            // Per-pivot regularization (HiPO-style).
            constexpr Real eps_s = 1e-12;  // static
            constexpr Real eps_d = 1e-7;   // dynamic boost
            if (std::abs(d_[j]) < eps_d) {
                // Determine sign: variables should be negative, constraints positive.
                Index orig = sym_.perm[j];
                Real sign = (orig < n_) ? -1.0 : 1.0;
                d_[j] = sign * std::max(std::abs(d_[j]) + eps_d, eps_d);
            }
            d_[j] += (d_[j] >= 0 ? eps_s : -eps_s);

            // The boost keeps |d| >= eps_d, so only a pivot that is not
            // finite (a NaN slips past the boost) fails here: Auto's cue to
            // try the normal equations (#140).
            if (!std::isfinite(d_[j])) {
                return false;
            }

            // Scale off-diagonal.
            Real inv_d = 1.0 / d_[j];
            for (Index p = sym_.l_col_ptr[j]; p < sym_.l_col_ptr[j + 1]; ++p) {
                Index i = sym_.l_row_idx[p];
                l_val_[p] = w[i] * inv_d;
                w[i] = 0.0;
            }
            w[j] = 0.0;
        }

        return true;
    }

    // Scatter one column of the augmented matrix into dense workspace.
    void scatterAugColumn(Index j, std::vector<Real>& w) const {
        Index orig_j = sym_.perm[j];

        if (orig_j < n_) {
            // Variable column: diagonal = -s/z  (i.e., -Theta^{-1}).
            w[j] = -(s_copy_[orig_j] / std::max(z_copy_[orig_j], 1e-20));

            // A entries: for each row i with A[i, orig_j] != 0,
            // augmented row = n_ + i, permuted row = iperm[n_ + i].
            auto cv = a_->col(orig_j);
            for (Index k = 0; k < cv.size(); ++k) {
                Index aug_row = n_ + cv.indices[k];
                Index perm_row = sym_.iperm[aug_row];
                if (perm_row > j) {
                    w[perm_row] = cv.values[k];
                }
                // If perm_row < j, this entry was already handled as an
                // above-diagonal entry in column perm_row.
            }
        } else {
            // Constraint column orig_j = n_ + i: diagonal = reg (δI block),
            // plus A-coupling entries whose variable column was permuted *after*
            // this constraint (perm_row > j). The variable-column branch only
            // scatters couplings with the constraint permuted after the variable
            // (perm_row > j there); the opposite orientation belongs here, and
            // without it the entry is silently dropped from the factorization.
            Index i = orig_j - n_;
            w[j] = reg_;
            auto rv = a_->row(i);
            for (Index k = 0; k < rv.size(); ++k) {
                Index perm_row = sym_.iperm[rv.indices[k]];
                if (perm_row > j) {
                    w[perm_row] = rv.values[k];
                }
            }
        }
    }

    const SparseMatrix* a_ = nullptr;
    Index m_ = 0, n_ = 0, dim_ = 0;
    Int ir_steps_ = 2;
    Real reg_ = 1e-8;

    double max_work_ = 0.0;  // BarrierOptions::max_factor_work.
    double work_ = 0.0;      // Of the factorizations so far.
    SymbolicFact sym_;
    std::unique_ptr<Real[]> l_val_;  // sym_.l_nnz of them
    std::vector<Real> d_;

    std::vector<Real> z_copy_;
    std::vector<Real> s_copy_;
};

// ============================================================================
// Factory functions
// ============================================================================

double estimateSparseNewtonWork(const SparseMatrix& matrix, const BarrierOptions& options,
                                bool augmented, bool peel_dense_columns) {
    const Index m = matrix.numRows();
    const Index n = matrix.numCols();
    const auto dim = static_cast<std::size_t>(m) + (augmented ? n : 0);
    const auto dense =
        peel_dense_columns ? selectDenseNeColumns(matrix, options) : std::vector<Index>{};
    std::vector<char> peeled(static_cast<size_t>(n), 0);
    for (const Index col : dense) {
        peeled[col] = 1;
    }

    const auto square = [](double value) { return value * value; };
    double formation = 0.0;
    if (!augmented) {
        for (Index j = 0; j < n; ++j) {
            if (peeled[j] == 0) {
                formation += square(matrix.col(j).size());
            }
        }
    }

    double factor_work = 0.0;
    double factor_entries = 0.0;
    const auto countColumn = [&](double length) {
        factor_entries += length;
        factor_work += square(length);
    };
    // Bound the extra setup before solve(): no dense symbolic trial on a
    // large formulation or quadratic traversal of long columns.
    if (dim <= 512 && formation <= 1e6) {
        std::vector<Index> starts;
        std::vector<Index> indices;
        if (augmented) {
            computeAugPattern(matrix, m, n, starts, indices);
        } else {
            computeNePattern(matrix, peeled, starts, indices);
        }
        if (peel_dense_columns &&
            (options.ne_max_bytes != 0 || options.ordering == BarrierOrdering::Screened)) {
            const auto matrix_bytes = sparseNeMatrixBytes(indices.size(), m);
            const auto cap = options.ne_max_bytes;
            if (cap != 0 && matrix_bytes >= cap) {
                return kInf;
            }
            // In a bounded-size trial, use the backend's actual supernode
            // layout to count the factor and its storage against the cap.
            const auto factor_cap = cap == 0 ? 0 : cap - matrix_bytes;
            BarrierOrdering ordering = options.ordering;
            if (ordering == BarrierOrdering::Auto || ordering == BarrierOrdering::CuDSS) {
                ordering = autoSelectOrdering();
            }
            SparseCholesky factor;
            double order_seconds = 0.0;
            std::string error;
            const bool analyzed = ordering == BarrierOrdering::Screened
                                      ? screenNeOrderings(m, starts, indices, factor_cap, {}, false,
                                                          ordering, order_seconds, factor, error)
                                      : analyzeNeOrdering(m, starts, indices, ordering, factor_cap,
                                                          {}, factor, order_seconds);
            if (!analyzed) {
                return kInf;
            }
            factor_entries = static_cast<double>(factor.stats().nnz_l);
            factor_work = factor.stats().factor_flops;
        } else {
            SymbolicFact symbolic;
            symbolicAnalyze(static_cast<Index>(dim), starts, indices, symbolic, options.ordering);
            for (std::size_t j = 0; j < dim; ++j) {
                countColumn(1.0 + symbolic.l_col_ptr[j + 1] - symbolic.l_col_ptr[j]);
            }
        }
    } else if (augmented) {
        for (Index i = 0; i < m; ++i) {
            countColumn(1.0 + matrix.row(i).size());
        }
        for (Index j = 0; j < n; ++j) {
            countColumn(1.0 + matrix.col(j).size());
        }
    } else {
        // Each retained column can contribute at most d-1 neighbors to a
        // row it touches. Count them without materializing the intersection.
        std::vector<double> degree(static_cast<size_t>(m), 1.0);
        for (Index j = 0; j < n; ++j) {
            if (peeled[j] == 0) {
                const auto column = matrix.col(j);
                for (const Index i : column.indices) {
                    degree[i] += column.size() - 1;
                }
            }
        }
        for (const double length : degree) {
            countColumn(std::min(length, static_cast<double>(m)));
        }
    }

    // Forming and factoring the Schur complement takes one sparse solve
    // per peeled column, their pairwise products and a dense LU.
    const double k = static_cast<double>(dense.size());
    const double schur_work = 4.0 * k * factor_entries + m * k * k + (2.0 / 3.0) * k * k * k;
    return matrix.numNonzeros() + formation + factor_work + schur_work;
}

std::unique_ptr<NewtonSolver> createCpuCholeskySolver() {
    return std::make_unique<CpuCholeskySolver>();
}

std::unique_ptr<NewtonSolver> createCpuSparseCholeskySolver(Index max_schur_order) {
    return std::make_unique<CpuSparseCholeskySolver>(max_schur_order);
}

std::unique_ptr<NewtonSolver> createCpuAugmentedSolver() {
    return std::make_unique<CpuAugmentedSolver>();
}

}  // namespace mipx
