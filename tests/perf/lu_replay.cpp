// mipx-lu-replay: the dual simplex's own LU solves, replayed alone (#842).
//
// Recording: the dual simplex solves MODEL cold with its defaults (presolve
// and folding off, one thread), and each factorization window named in
// --windows (ordinals of the solve's factorizations, from 0) is kept: its
// basis, then every solve's right-hand side and every update, in order, to the
// window's end. --save writes the recording to a file, --load replays one
// instead of solving. The dual's and the replayed SparseLU's settings are the
// dual's defaults in the build at hand, with every --dual-option set on them;
// with --load only the lu_* ones setUp() passes on matter.
//
// Replay: per window, factorize its basis and run its solves and updates
// through a fresh SparseLU set up as the dual sets up its own.
// mipx-lu-replay-highs (MIPX_BENCH_HIGHS) runs the same ones through HiGHS's
// HFactor: the same right-hand sides, the basic logicals as HiGHS's own, and
// the running averages HiGHS's dual predicts each solve's density with. The
// two take turns, window by window and repeat by repeat, and a solve's time is
// its fastest over --repeats. Loading the right-hand side is not timed, nor
// are the factorizations and the updates.
//
// One untimed pass counts the work: per stage (L and U, the row etas apart)
// the factor entries the numeric pass multiplies and those the symbolic search
// walks, the same definitions for both codes (SparseLU::SolveStats). It also
// compares the two codes' results, `max_diff` being the largest difference in
// a solve over that solve's largest entry.
//
// One CSV row per solver, solve type and update-count bucket, and one per
// solver and type over all buckets ("all"): solves, their mean time in us,
// mean right-hand side and result densities (% of the rows), and per solve the
// counts above. Types: btran (unit right-hand side), ftran (the entering
// column, its spike kept), dse (the BTRAN's result) and flip (any other FTRAN
// between pivots). Solves of the rebuild after a factorization are skipped.
// `rows` is the dimension, `factor_nnz` the mean L + U + diagonal entries of
// the windows' fresh factors, `l_nnz` and `u_nnz` L's and U's without the
// diagonal, and `row_eta_len` the mean entries of an update's row eta.
//
// Exit 0; 1 when a result differs by more than --check-tol (1e-5); 2 on a
// usage or read error, or an empty recording.

#include "mipx/dual_simplex.h"
#include "mipx/dual_simplex_option_names.h"
#include "mipx/lu.h"
#include "presolve_bench_common.h"

#if defined(MIPX_LU_REPLAY_USE_HIGHS)
#include <util/HFactor.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using namespace mipx;
namespace pb = mipx::presolve_bench;

namespace {

const std::string kUsage =
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
    "Usage: mipx-lu-replay-highs"
#else
    "Usage: mipx-lu-replay"
#endif
    " <model> --windows W1,W2,... [--save FILE] [--iterations K]\n"
    "       | --load FILE\n"
    "       [--name NAME] [--format auto|mps|lp] [--repeats N] [--csv FILE]\n"
    "       [--check-tol T (1e-5)] [--dual-option NAME=VALUE]...\n";

enum Kind : std::uint8_t { kBtran = 0, kFtran = 1, kDse = 2, kFlip = 3 };
constexpr int kNumKinds = 4;
constexpr std::array<const char*, kNumKinds> kKindNames = {"btran", "ftran", "dse", "flip"};

/// Update-count buckets: [kBucketStart[b], kBucketStart[b + 1]).
constexpr int kNumBuckets = 4;
constexpr std::array<Index, kNumBuckets> kBucketStart = {0, 50, 100, 200};
constexpr std::array<const char*, kNumBuckets + 1> kBucketNames = {"0-49", "50-99", "100-199",
                                                                   "200+", "all"};

int bucketOf(Index updates) {
    int b = 0;
    while (b + 1 < kNumBuckets && updates >= kBucketStart[static_cast<std::size_t>(b) + 1]) {
        ++b;
    }
    return b;
}

/// One solve, or an update (`update_pos` >= 0, no right-hand side).
struct Event {
    std::uint8_t kind = kBtran;
    Index update_pos = -1;
    std::size_t start = 0;  ///< Into Window::index and value.
    std::size_t end = 0;
};

struct Window {
    Index ordinal = 0;
    std::vector<Index> basis;
    std::vector<Event> events;
    std::vector<Index> index;
    std::vector<Real> value;
};

struct Recording {
    Index num_rows = 0;
    Index num_cols = 0;  ///< Structural columns; column num_cols + i is row i's logical.
    Index total_cols = 0;
    std::vector<Triplet> entries;  ///< The matrix the dual factorizes, [A | -I] scaled.
    std::vector<Window> windows;
};

class Recorder final : public LuObserver {
public:
    Recorder(std::vector<Index> windows, Recording& out) : wanted_(std::move(windows)), out_(out) {}

    void onFactorize(const SparseMatrix& matrix, std::span<const Index> basis_cols) override {
        ++ordinal_;
        on_ = std::find(wanted_.begin(), wanted_.end(), ordinal_) != wanted_.end();
        rebuilding_ = true;
        spike_kept_ = false;
        btran_index_.clear();
        btran_value_.clear();
        if (!on_) {
            return;
        }
        if (out_.entries.empty()) {
            out_.num_rows = matrix.numRows();
            out_.total_cols = matrix.numCols();
            for (Index j = 0; j < matrix.numCols(); ++j) {
                const SparseVectorView col = matrix.col(j);
                for (Index k = 0; k < col.size(); ++k) {
                    out_.entries.push_back({col.indices[static_cast<std::size_t>(k)], j,
                                            col.values[static_cast<std::size_t>(k)]});
                }
            }
        }
        out_.windows.emplace_back();
        out_.windows.back().ordinal = ordinal_;
        out_.windows.back().basis.assign(basis_cols.begin(), basis_cols.end());
    }

    void onBtran(std::span<const Real> rhs, std::span<const Index> pattern) override {
        if (!on_) {
            return;
        }
        std::size_t nonzeros = 0;
        for (const Index i : pattern) {
            nonzeros += rhs[static_cast<std::size_t>(i)] != 0.0 ? 1 : 0;
        }
        // The rebuild's BTRAN (the duals) has the basic costs on its right;
        // the first unit one starts the pivots.
        unit_btran_ = nonzeros == 1;
        if (unit_btran_) {
            rebuilding_ = false;
            add(kBtran, rhs, pattern);
        }
    }

    void onBtranResult(std::span<const Real> result, std::span<const Index> pattern) override {
        if (!on_ || !unit_btran_) {
            return;
        }
        btran_index_.clear();
        btran_value_.clear();
        for (const Index i : pattern) {
            const Real v = result[static_cast<std::size_t>(i)];
            if (v != 0.0) {
                btran_index_.push_back(i);
                btran_value_.push_back(v);
            }
        }
    }

    void onFtran(std::span<const Real> rhs, std::span<const Index> pattern,
                 bool keep_spike) override {
        if (!on_ || rebuilding_) {
            return;
        }
        spike_kept_ = spike_kept_ || keep_spike;
        add(keep_spike ? kFtran : (isBtranResult(rhs, pattern) ? kDse : kFlip), rhs, pattern);
    }

    void onUpdate(Index pivot_pos) override {
        if (!on_) {
            return;
        }
        if (!spike_kept_) {
            // A pivot whose entering column was not recorded (a primal one
            // before the first unit BTRAN, say): end the window before it.
            on_ = false;
            return;
        }
        spike_kept_ = false;
        out_.windows.back().events.push_back({kBtran, pivot_pos, 0, 0});
    }

private:
    void add(Kind kind, std::span<const Real> rhs, std::span<const Index> pattern) {
        Window& w = out_.windows.back();
        Event e;
        e.kind = kind;
        e.start = w.index.size();
        for (const Index i : pattern) {
            const Real v = rhs[static_cast<std::size_t>(i)];
            if (v != 0.0) {
                w.index.push_back(i);
                w.value.push_back(v);
            }
        }
        e.end = w.index.size();
        w.events.push_back(e);
    }

    [[nodiscard]] bool isBtranResult(std::span<const Real> rhs,
                                     std::span<const Index> pattern) const {
        if (btran_index_.empty() || pattern.size() != btran_index_.size()) {
            return false;
        }
        for (std::size_t k = 0; k < btran_index_.size(); ++k) {
            if (rhs[static_cast<std::size_t>(btran_index_[k])] != btran_value_[k]) {
                return false;
            }
        }
        return true;
    }

    std::vector<Index> wanted_;
    Recording& out_;
    Index ordinal_ = -1;
    bool on_ = false;
    bool rebuilding_ = true;
    bool unit_btran_ = false;
    bool spike_kept_ = false;         ///< An entering column recorded since the last update.
    std::vector<Index> btran_index_;  ///< The last unit BTRAN's result.
    std::vector<Real> btran_value_;
};

// --- The recording's file: raw arrays, for the machine that wrote it. ---

constexpr std::uint64_t kMagic = 0x6d697078'4c555231ULL;

template <typename T>
void put(std::ofstream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
void put(std::ofstream& out, const std::vector<T>& v) {
    put(out, static_cast<std::uint64_t>(v.size()));
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(T)));
}
template <typename T>
void get(std::ifstream& in, T& v) {
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
}
template <typename T>
void get(std::ifstream& in, std::vector<T>& v) {
    std::uint64_t n = 0;
    get(in, n);
    if (in) {
        v.resize(n);
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    }
}

void save(const std::string& path, const Recording& r) {
    std::ofstream out(path, std::ios::binary);
    put(out, kMagic);
    put(out, r.num_rows);
    put(out, r.num_cols);
    put(out, r.total_cols);
    put(out, r.entries);
    put(out, static_cast<std::uint64_t>(r.windows.size()));
    for (const Window& w : r.windows) {
        put(out, w.ordinal);
        put(out, w.basis);
        put(out, w.events);
        put(out, w.index);
        put(out, w.value);
    }
    if (!out) {
        std::fprintf(stderr, "Error: cannot write %s\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
}

Recording load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    Recording r;
    std::uint64_t magic = 0;
    get(in, magic);
    std::uint64_t windows = 0;
    if (in && magic == kMagic) {
        get(in, r.num_rows);
        get(in, r.num_cols);
        get(in, r.total_cols);
        get(in, r.entries);
        get(in, windows);
        for (std::uint64_t k = 0; in && k < windows; ++k) {
            Window& w = r.windows.emplace_back();
            get(in, w.ordinal);
            get(in, w.basis);
            get(in, w.events);
            get(in, w.index);
            get(in, w.value);
        }
    }
    if (!in || magic != kMagic) {
        std::fprintf(stderr, "Error: %s is no recording of this tool\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
    return r;
}

// --- Work counts, per solve type and update bucket. ---

struct StageWork {
    std::uint64_t hyper = 0;
    std::uint64_t entries = 0;
    std::uint64_t reach_edges = 0;
};

struct Cell {
    std::uint64_t solves = 0;
    double seconds = 0.0;
    std::uint64_t rhs = 0;
    std::uint64_t result = 0;
    std::uint64_t tiny = 0;  ///< Of the result, at most 1e-14 in magnitude.
    StageWork l;
    StageWork u;
    std::uint64_t row_eta_entries = 0;
};

using Table = std::array<std::array<Cell, kNumBuckets + 1>, kNumKinds>;

/// A replayed solve's result: values at its nonzeros.
struct Result {
    std::vector<Index> index;
    std::vector<Real> value;
};

/// The solves of one window in one code: fastest time per event, and the
/// work of the counting pass.
struct WindowRun {
    std::vector<double> best;
    std::vector<Cell> work;  ///< One cell per event, seconds unused.
};

void setUp(SparseLU& lu, const DualSimplexOptions& o) {
    // As the dual's auto limit under the Forrest-Tomlin update; a window's
    // updates are replayed whatever it says.
    lu.setMaxUpdates(std::numeric_limits<Index>::max());
    lu.setForrestTomlin(o.lu_forrest_tomlin);
    lu.setDenseSwitchDensity(o.lu_dense_switch_density);
    lu.setSingletonPrepass(o.lu_singleton_prepass);
    lu.setRowSingletonsFirst(o.lu_row_singletons_first);
    lu.setBatchedBucketMoves(o.lu_batched_bucket_moves);
    lu.setFastSetup(o.lu_fast_setup);
    lu.setSkipEmptyBuckets(o.lu_skip_empty_buckets);
    lu.setThresholdPivotSearch(o.lu_threshold_pivot_search);
    lu.setLogicalFirst(o.lu_logical_first);
    lu.setLTransposeByRow(o.lu_ltranspose_by_row);
    lu.setSolveDropTolerance(o.lu_solve_drop_tolerance);
}

class MipxReplay {
public:
    MipxReplay(const SparseMatrix& matrix, const DualSimplexOptions& options) : matrix_(matrix) {
        setUp(lu_, options);
        const auto m = static_cast<std::size_t>(matrix.numRows());
        for (auto& x : x_) {
            x.assign(m, 0.0);
        }
    }

    void start(const Window& w) {
        lu_.factorize(matrix_, w.basis);
        fresh_nnz_ = lu_.factorNnz();
        fresh_l_nnz_ = lu_.lNnz();
    }
    [[nodiscard]] std::size_t freshNnz() const { return fresh_nnz_; }
    [[nodiscard]] std::size_t freshLNnz() const { return fresh_l_nnz_; }
    [[nodiscard]] std::size_t rowEtaNnz() const { return lu_.rowEtaNnz(); }

    double solve(const Window& w, const Event& e, Cell* work, Result* result) {
        std::vector<Real>& x = x_[e.kind];
        std::vector<Index>& pattern = pattern_[e.kind];
        for (const Index i : pattern) {
            x[static_cast<std::size_t>(i)] = 0.0;
        }
        pattern.clear();
        for (std::size_t k = e.start; k < e.end; ++k) {
            x[static_cast<std::size_t>(w.index[k])] = w.value[k];
            pattern.push_back(w.index[k]);
        }
        SparseLU::SolveStats stats;
        if (work != nullptr) {
            lu_.setSolveStats(&stats);
        }
        double seconds = 0.0;
        if (e.kind == kBtran) {
            seconds = pb::secondsOf([&] { lu_.btranSparse(x, pattern); });
        } else {
            const auto spike = e.kind == kFtran ? SparseLU::Spike::Keep : SparseLU::Spike::Discard;
            seconds = pb::secondsOf([&] { lu_.ftranSparse(x, pattern, spike); });
        }
        if (work != nullptr) {
            lu_.setSolveStats(nullptr);
            const bool b = e.kind == kBtran;
            take(stats.stages[b ? 1 : 0], work->l);
            take(stats.stages[b ? 2 : 3], work->u);
            work->row_eta_entries = stats.row_eta_entries;
            work->result = pattern.size();
            for (const Index i : pattern) {
                work->tiny += std::abs(x[static_cast<std::size_t>(i)]) <= 1e-14 ? 1 : 0;
            }
        }
        if (result != nullptr) {
            result->index = pattern;
            result->value.clear();
            for (const Index i : pattern) {
                result->value.push_back(x[static_cast<std::size_t>(i)]);
            }
        }
        return seconds;
    }

    void update(const Event& e) {
        lu_.updateFromFtranColumn(e.update_pos, x_[kFtran], pattern_[kFtran],
                                  SparseLU::Spike::Keep);
    }

private:
    static void take(const SparseLU::SolveStats::Stage& s, StageWork& w) {
        w.hyper = s.hyper;
        w.entries = s.entries;
        w.reach_edges = s.reach_edges;
    }

    const SparseMatrix& matrix_;
    SparseLU lu_;
    std::array<std::vector<Real>, kNumKinds> x_;
    std::array<std::vector<Index>, kNumKinds> pattern_;
    std::size_t fresh_nnz_ = 0;
    std::size_t fresh_l_nnz_ = 0;
};

#if defined(MIPX_LU_REPLAY_USE_HIGHS)

// HFactor keeps its factors and stage solves private, and the counting pass
// needs both. An explicit instantiation may name private members, and the
// friend it defines hands them out.
template <typename Tag, typename Tag::type Member>
struct Expose {
    friend constexpr typename Tag::type member(Tag /*tag*/) { return Member; }
};
#define MIPX_EXPOSE(Name, Type, Member)     \
    struct Name {                           \
        using type = Type;                  \
        friend constexpr type member(Name); \
    };                                      \
    template struct Expose<Name, &HFactor::Member>;
using IntVector = std::vector<HighsInt> HFactor::*;
using StageSolve = void (HFactor::*)(HVector&, double, HighsTimerClock*) const;
MIPX_EXPOSE(LPivotLookup, IntVector, l_pivot_lookup)
MIPX_EXPOSE(LStart, IntVector, l_start)
MIPX_EXPOSE(LIndex, IntVector, l_index)
MIPX_EXPOSE(LrStart, IntVector, lr_start)
MIPX_EXPOSE(LrIndex, IntVector, lr_index)
MIPX_EXPOSE(UPivotLookup, IntVector, u_pivot_lookup)
MIPX_EXPOSE(UStart, IntVector, u_start)
MIPX_EXPOSE(ULastP, IntVector, u_last_p)
MIPX_EXPOSE(UIndex, IntVector, u_index)
MIPX_EXPOSE(UrStart, IntVector, ur_start)
MIPX_EXPOSE(UrLastP, IntVector, ur_lastp)
MIPX_EXPOSE(UrIndex, IntVector, ur_index)
MIPX_EXPOSE(PfStart, IntVector, pf_start)
MIPX_EXPOSE(PfPivotIndex, IntVector, pf_pivot_index)
MIPX_EXPOSE(FtranL, StageSolve, ftranL)
MIPX_EXPOSE(FtranU, StageSolve, ftranU)
MIPX_EXPOSE(BtranL, StageSolve, btranL)
MIPX_EXPOSE(BtranU, StageSolve, btranU)
#undef MIPX_EXPOSE

class HighsReplay {
public:
    HighsReplay(const SparseMatrix& matrix, Index num_cols)
        : num_rows_(matrix.numRows()), num_cols_(num_cols) {
        start_.push_back(0);
        for (Index j = 0; j < num_cols; ++j) {
            const SparseVectorView col = matrix.col(j);
            for (Index k = 0; k < col.size(); ++k) {
                index_.push_back(col.indices[static_cast<std::size_t>(k)]);
                value_.push_back(col.values[static_cast<std::size_t>(k)]);
            }
            start_.push_back(static_cast<HighsInt>(index_.size()));
        }
        for (auto& v : vec_) {
            v.setup(num_rows_);
        }
        mark_.assign(static_cast<std::size_t>(num_rows_) * 2 + 100000, 0);
    }

    void start(const Window& w) {
        basic_.assign(w.basis.begin(), w.basis.end());
        factor_.setup(num_cols_, num_rows_, start_.data(), index_.data(), value_.data(),
                      basic_.data());
        if (factor_.build() != 0) {
            std::fprintf(stderr, "Error: HFactor::build: rank deficiency in window %d\n",
                         static_cast<int>(w.ordinal));
            std::exit(pb::kExitUsage);
        }
        fresh_nnz_ = static_cast<std::size_t>(factor_.invert_num_el);
        fresh_l_nnz_ = (factor_.*member(LIndex{})).size();
        // HFactor solves by row and has put the basic variables in pivot-row
        // order: mipx's position p is HiGHS's row row_of_[p]. A basic logical
        // is +e_i there and -e_i in mipx, so its position's values differ in
        // sign until it leaves the basis.
        std::vector<HighsInt> row_of_var(static_cast<std::size_t>(num_cols_ + num_rows_), -1);
        for (HighsInt r = 0; r < num_rows_; ++r) {
            row_of_var[static_cast<std::size_t>(basic_[static_cast<std::size_t>(r)])] = r;
        }
        const auto m = static_cast<std::size_t>(num_rows_);
        row_of_.resize(m);
        pos_of_.resize(m);
        sign_.resize(m);
        for (std::size_t p = 0; p < m; ++p) {
            row_of_[p] = row_of_var[static_cast<std::size_t>(w.basis[p])];
            pos_of_[static_cast<std::size_t>(row_of_[p])] = static_cast<Index>(p);
            sign_[p] = w.basis[p] >= num_cols_ ? -1.0 : 1.0;
        }
    }
    [[nodiscard]] std::size_t freshNnz() const { return fresh_nnz_; }
    [[nodiscard]] std::size_t freshLNnz() const { return fresh_l_nnz_; }
    [[nodiscard]] std::size_t rowEtaNnz() const {
        return static_cast<std::size_t>((factor_.*member(PfStart{})).back());
    }

    double solve(const Window& w, const Event& e, Cell* work, Result* result) {
        HVector& v = vec_[e.kind];
        v.clear();
        for (std::size_t k = e.start; k < e.end; ++k) {
            const auto i = static_cast<std::size_t>(w.index[k]);
            const HighsInt row = e.kind == kBtran ? row_of_[i] : w.index[k];
            v.array[static_cast<std::size_t>(row)] =
                e.kind == kBtran ? w.value[k] * sign_[i] : w.value[k];
            v.index[static_cast<std::size_t>(v.count++)] = row;
        }
        // As HiGHS's dual: what an update reads is packed.
        v.packFlag = e.kind == kBtran || e.kind == kFtran;
        double& density = density_[e.kind];
        double seconds = 0.0;
        if (work != nullptr) {
            countedSolve(v, e.kind, density, *work);
        } else if (e.kind == kBtran) {
            seconds = pb::secondsOf([&] { factor_.btranCall(v, density); });
        } else {
            seconds = pb::secondsOf([&] { factor_.ftranCall(v, density); });
        }
        density = 0.95 * density + 0.05 * static_cast<double>(v.count) / num_rows_;
        if (work != nullptr) {
            work->result = static_cast<std::uint64_t>(v.count);
        }
        if (result != nullptr) {
            result->index.clear();
            result->value.clear();
            for (HighsInt k = 0; k < v.count; ++k) {
                const HighsInt row = v.index[static_cast<std::size_t>(k)];
                const double x = v.array[static_cast<std::size_t>(row)];
                if (e.kind == kBtran) {
                    result->index.push_back(row);
                    result->value.push_back(x);
                } else {
                    const Index p = pos_of_[static_cast<std::size_t>(row)];
                    result->index.push_back(p);
                    result->value.push_back(x * sign_[static_cast<std::size_t>(p)]);
                }
            }
        }
        return seconds;
    }

    void update(const Event& e) {
        const auto p = static_cast<std::size_t>(e.update_pos);
        HighsInt row = row_of_[p];
        HighsInt hint = 0;
        // The BTRAN's right-hand side was sign * e_row; updateFT wants e_row's.
        if (sign_[p] < 0.0) {
            HVector& ep = vec_[kBtran];
            for (HighsInt k = 0; k < ep.packCount; ++k) {
                ep.packValue[static_cast<std::size_t>(k)] *= -1.0;
            }
        }
        factor_.update(&vec_[kFtran], &vec_[kBtran], &row, &hint);
        sign_[p] = 1.0;
    }

private:
    using Ints = std::vector<HighsInt>;

    /// One stage as HFactor chose it: entries multiplied, from the result's
    /// pivots, and, where it went hyper-sparse, the edges its search walked,
    /// from a search of our own over the same graph.
    void countStage(const HVector& v, const std::vector<HighsInt>& seeds, bool hyper,
                    const Ints& lookup, const HighsInt* start, const HighsInt* end,
                    const Ints& index, StageWork& out) {
        out.hyper = hyper ? 1 : 0;
        out.entries = 0;
        out.reach_edges = 0;
        for (HighsInt k = 0; k < v.count; ++k) {
            const HighsInt i =
                lookup[static_cast<std::size_t>(v.index[static_cast<std::size_t>(k)])];
            out.entries += static_cast<std::uint64_t>(end[i] - start[i]);
        }
        if (!hyper) {
            return;
        }
        ++epoch_;
        queue_.clear();
        const auto visit = [&](HighsInt row) {
            const HighsInt i = lookup[static_cast<std::size_t>(row)];
            if (mark_[static_cast<std::size_t>(i)] != epoch_) {
                mark_[static_cast<std::size_t>(i)] = epoch_;
                queue_.push_back(i);
            }
        };
        for (const HighsInt row : seeds) {
            visit(row);
        }
        for (std::size_t q = 0; q < queue_.size(); ++q) {
            const HighsInt i = queue_[q];
            out.reach_edges += static_cast<std::uint64_t>(end[i] - start[i]);
            for (HighsInt k = start[i]; k < end[i]; ++k) {
                visit(index[static_cast<std::size_t>(k)]);
            }
        }
    }

    [[nodiscard]] std::vector<HighsInt> pattern(const HVector& v) const {
        return {v.index.begin(), v.index.begin() + v.count};
    }

    /// btranCall and ftranCall, stage by stage, with the counts between. The
    /// row etas sit inside btranU and ftranU; their entries are derived from
    /// the factor: an FTRAN takes a dot with every one, a BTRAN scatters those
    /// whose pivot is nonzero (read after the pass, so an estimate).
    void countedSolve(HVector& v, int kind, double density, Cell& work) {
        constexpr double kCancel = 0.05;
        const auto hyper = [&](double max_density) {
            return static_cast<double>(v.count) / num_rows_ <= kCancel && density <= max_density;
        };
        const Ints& pf_start = factor_.*member(PfStart{});
        if (kind == kBtran) {
            std::vector<HighsInt> seeds = pattern(v);
            bool is_hyper = hyper(0.15);
            // btranU runs the row etas after U^-T, so count U's stage by the
            // pack it takes between the two (v is packed here).
            (factor_.*member(BtranU{}))(v, density, nullptr);
            const Ints& pf_pivot = factor_.*member(PfPivotIndex{});
            for (std::size_t r = 0; r < pf_pivot.size(); ++r) {
                if (v.array[static_cast<std::size_t>(pf_pivot[r])] != 0.0) {
                    work.row_eta_entries +=
                        static_cast<std::uint64_t>(pf_start[r + 1] - pf_start[r]);
                }
            }
            HVector mid;
            mid.setup(num_rows_);
            mid.count = v.packCount;
            std::copy_n(v.packIndex.begin(), v.packCount, mid.index.begin());
            countStage(mid, seeds, is_hyper, factor_.*member(UPivotLookup{}),
                       (factor_.*member(UrStart{})).data(), (factor_.*member(UrLastP{})).data(),
                       factor_.*member(UrIndex{}), work.u);
            seeds = pattern(v);
            is_hyper = hyper(0.10);
            (factor_.*member(BtranL{}))(v, density, nullptr);
            const Ints& start = factor_.*member(LrStart{});
            countStage(v, seeds, is_hyper, factor_.*member(LPivotLookup{}), start.data(),
                       start.data() + 1, factor_.*member(LrIndex{}), work.l);
        } else {
            work.row_eta_entries = static_cast<std::uint64_t>(pf_start.back());
            std::vector<HighsInt> seeds = pattern(v);
            bool is_hyper = hyper(0.15);
            (factor_.*member(FtranL{}))(v, density, nullptr);
            const Ints& start = factor_.*member(LStart{});
            countStage(v, seeds, is_hyper, factor_.*member(LPivotLookup{}), start.data(),
                       start.data() + 1, factor_.*member(LIndex{}), work.l);
            // The U stage's input is after the row etas, where it is packed.
            v.packFlag = true;
            (factor_.*member(FtranU{}))(v, density, nullptr);
            seeds.assign(v.packIndex.begin(), v.packIndex.begin() + v.packCount);
            is_hyper = static_cast<double>(v.packCount) / num_rows_ <= kCancel && density <= 0.10;
            countStage(v, seeds, is_hyper, factor_.*member(UPivotLookup{}),
                       (factor_.*member(UStart{})).data(), (factor_.*member(ULastP{})).data(),
                       factor_.*member(UIndex{}), work.u);
        }
        v.reIndex();
    }

    HighsInt num_rows_;
    HighsInt num_cols_;
    std::vector<HighsInt> start_;
    std::vector<HighsInt> index_;
    std::vector<double> value_;
    std::vector<HighsInt> basic_;
    HFactor factor_;
    std::array<HVector, kNumKinds> vec_;
    std::array<double, kNumKinds> density_{};
    std::vector<HighsInt> row_of_;
    std::vector<Index> pos_of_;
    std::vector<double> sign_;
    std::vector<std::uint32_t> mark_;
    std::uint32_t epoch_ = 0;
    std::vector<HighsInt> queue_;
    std::size_t fresh_nnz_ = 0;
    std::size_t fresh_l_nnz_ = 0;
};

#endif

/// The windows' fresh factors and row etas in one code, summed.
struct Fill {
    double factor = 0.0;
    double l = 0.0;
    double row_eta = 0.0;
    double updates = 0.0;
};

/// Replay `w` once. `run.best` takes the faster of its time and this one's;
/// with `results` the pass counts instead, and keeps each solve's result.
template <typename Replay>
void replayOnce(Replay& code, const Window& w, WindowRun& run, std::vector<Result>* results) {
    code.start(w);
    if (run.best.empty()) {
        run.best.assign(w.events.size(), std::numeric_limits<double>::infinity());
    }
    if (results != nullptr) {
        run.work.assign(w.events.size(), {});
        results->assign(w.events.size(), {});
    }
    for (std::size_t k = 0; k < w.events.size(); ++k) {
        const Event& e = w.events[k];
        if (e.update_pos >= 0) {
            code.update(e);
        } else if (results != nullptr) {
            code.solve(w, e, &run.work[k], &(*results)[k]);
        } else {
            run.best[k] = std::min(run.best[k], code.solve(w, e, nullptr, nullptr));
        }
    }
}

/// `code` has just replayed `w`.
template <typename Replay>
void addTo(Fill& fill, const Replay& code, const Window& w) {
    fill.factor += static_cast<double>(code.freshNnz());
    fill.l += static_cast<double>(code.freshLNnz());
    fill.row_eta += static_cast<double>(code.rowEtaNnz());
    fill.updates += static_cast<double>(std::count_if(
        w.events.begin(), w.events.end(), [](const Event& e) { return e.update_pos >= 0; }));
}

void addTo(Cell& cell, const Event& e, double seconds, const Cell& work) {
    ++cell.solves;
    cell.seconds += seconds;
    cell.rhs += e.end - e.start;
    cell.result += work.result;
    cell.tiny += work.tiny;
    for (const auto& [to, from] : {std::pair{&cell.l, &work.l}, std::pair{&cell.u, &work.u}}) {
        to->hyper += from->hyper;
        to->entries += from->entries;
        to->reach_edges += from->reach_edges;
    }
    cell.row_eta_entries += work.row_eta_entries;
}

void tally(const Window& w, const WindowRun& run, Table& table) {
    Index updates = 0;
    for (std::size_t k = 0; k < w.events.size(); ++k) {
        const Event& e = w.events[k];
        if (e.update_pos >= 0) {
            ++updates;
            continue;
        }
        auto& row = table[e.kind];
        addTo(row[static_cast<std::size_t>(bucketOf(updates))], e, run.best[k], run.work[k]);
        addTo(row[kNumBuckets], e, run.best[k], run.work[k]);
    }
}

#if defined(MIPX_LU_REPLAY_USE_HIGHS)
/// Largest |a - b| of one solve over its largest entry.
double difference(const Result& a, const Result& b, std::vector<Real>& scratch) {
    double largest = 0.0;
    double diff = 0.0;
    for (std::size_t k = 0; k < a.index.size(); ++k) {
        scratch[static_cast<std::size_t>(a.index[k])] = a.value[k];
        largest = std::max(largest, std::abs(a.value[k]));
    }
    for (std::size_t k = 0; k < b.index.size(); ++k) {
        Real& x = scratch[static_cast<std::size_t>(b.index[k])];
        largest = std::max(largest, std::abs(b.value[k]));
        diff = std::max(diff, std::abs(x - b.value[k]));
        x = 0.0;
    }
    for (const Index i : a.index) {  // where b has none
        Real& x = scratch[static_cast<std::size_t>(i)];
        diff = std::max(diff, std::abs(x));
        x = 0.0;
    }
    return largest > 0.0 ? diff / largest : 0.0;
}
#endif

struct Options {
    pb::CommonOptions common;
    std::vector<Index> windows;
    std::string save;
    std::string load;
    Int iterations = 0;
    double check_tol = 1e-5;
    DualSimplexOptions dual;
};

Options parse(int argc, char** argv) {
    Options opt;
    opt.common.repeats = 3;
    for (int i = 1; i < argc; ++i) {
        if (pb::parseCommon(argc, argv, i, opt.common, kUsage)) {
            continue;
        }
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                pb::usageError(kUsage, arg + " needs a value");
            }
            return argv[++i];
        };
        if (arg == "--windows") {
            std::istringstream list(value());
            for (std::string item; std::getline(list, item, ',');) {
                opt.windows.push_back(static_cast<Index>(std::atoi(item.c_str())));
            }
        } else if (arg == "--save") {
            opt.save = value();
        } else if (arg == "--load") {
            opt.load = value();
        } else if (arg == "--iterations") {
            opt.iterations = static_cast<Int>(std::atoll(value().c_str()));
        } else if (arg == "--check-tol") {
            opt.check_tol = std::atof(value().c_str());
        } else if (arg == "--dual-option") {
            const auto set = setDualSimplexOption(opt.dual, value());
            if (!set) {
                pb::usageError(kUsage, set.error());
            }
        } else {
            pb::usageError(kUsage, "unknown argument " + arg);
        }
    }
    if (opt.load.empty() && (opt.common.path.empty() || opt.windows.empty())) {
        pb::usageError(kUsage, "give a model and --windows, or --load");
    }
    return opt;
}

Recording record(const Options& opt) {
    const LpProblem lp = pb::readOrExit(opt.common);
    Recording rec;
    Recorder recorder(opt.windows, rec);
    DualSimplexSolver dual;
    dual.setOptions(opt.dual);
    dual.setVerbose(false);
    if (opt.iterations > 0) {
        dual.setIterationLimit(opt.iterations);
    }
    dual.load(lp);
    dual.setLuObserverForBench(&recorder);
    const LpResult res = dual.solve();
    dual.setLuObserverForBench(nullptr);
    rec.num_cols = dual.numCols();
    std::fprintf(stderr, "recorded %zu windows: %lld iterations, %s, objective %.12g\n",
                 rec.windows.size(), static_cast<long long>(res.iterations),
                 res.status == Status::Optimal ? "optimal" : "not optimal", res.objective);
    return rec;
}

void emit(const std::string& csv, const std::string& instance, const char* solver,
          const Table& table, Index rows, std::size_t windows, const Fill& fill, double max_diff) {
    const double factor_nnz = fill.factor / static_cast<double>(windows);
    const double l_nnz = fill.l / static_cast<double>(windows);
    const std::string header =
        "instance,solver,kind,updates,solves,us_per_solve,rhs_density_pct,result_density_pct,"
        "tiny_pct_of_result,l_hyper_pct,u_hyper_pct,l_entries,l_reach_edges,u_entries,"
        "u_reach_edges,row_eta_entries,rows,factor_nnz,l_nnz,u_nnz,row_eta_len,max_diff";
    std::FILE* file = nullptr;
    bool fresh = true;
    if (!csv.empty()) {
        fresh = !std::ifstream(csv).good();
        file = std::fopen(csv.c_str(), "a");
        if (file == nullptr) {
            std::fprintf(stderr, "Error: cannot write %s\n", csv.c_str());
            std::exit(pb::kExitUsage);
        }
        if (fresh) {
            std::fprintf(file, "%s\n", header.c_str());
        }
    }
    std::printf("%s\n", header.c_str());
    for (int kind = 0; kind < kNumKinds; ++kind) {
        for (int b = 0; b <= kNumBuckets; ++b) {
            const Cell& c = table[static_cast<std::size_t>(kind)][static_cast<std::size_t>(b)];
            if (c.solves == 0) {
                continue;
            }
            const double per = 1.0 / static_cast<double>(c.solves);
            const double pct = 100.0 * per / static_cast<double>(rows);
            char line[512];
            std::snprintf(
                line, sizeof(line),
                "%s,%s,%s,%s,%llu,%.3f,%.4f,%.4f,%.2f,%.1f,%.1f,%.0f,%.0f,%.0f,%.0f,%.0f,%d,"
                "%.0f,%.0f,%.0f,%.1f,%.2g",
                instance.c_str(), solver, kKindNames[static_cast<std::size_t>(kind)],
                kBucketNames[static_cast<std::size_t>(b)],
                static_cast<unsigned long long>(c.solves), 1e6 * c.seconds * per,
                pct * static_cast<double>(c.rhs), pct * static_cast<double>(c.result),
                100.0 * static_cast<double>(c.tiny) /
                    static_cast<double>(std::max<std::uint64_t>(c.result, 1)),
                100.0 * per * static_cast<double>(c.l.hyper),
                100.0 * per * static_cast<double>(c.u.hyper),
                per * static_cast<double>(c.l.entries), per * static_cast<double>(c.l.reach_edges),
                per * static_cast<double>(c.u.entries), per * static_cast<double>(c.u.reach_edges),
                per * static_cast<double>(c.row_eta_entries), static_cast<int>(rows), factor_nnz,
                l_nnz, factor_nnz - l_nnz - static_cast<double>(rows),
                fill.row_eta / std::max(fill.updates, 1.0), max_diff);
            std::printf("%s\n", line);
            if (file != nullptr) {
                std::fprintf(file, "%s\n", line);
            }
        }
    }
    if (file != nullptr) {
        std::fclose(file);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const Recording rec = opt.load.empty() ? record(opt) : load(opt.load);
    if (!opt.save.empty()) {
        save(opt.save, rec);
    }
    if (rec.windows.empty()) {
        std::fprintf(stderr, "Error: no window recorded\n");
        return pb::kExitUsage;
    }
    const std::string instance =
        !opt.common.name.empty() ? opt.common.name
                                 : pb::instanceName(opt.load.empty() ? opt.common.path : opt.load);
    const SparseMatrix matrix(rec.num_rows, rec.total_cols, rec.entries);

    MipxReplay mipx_code(matrix, opt.dual);
    Table mipx_table{};
    Fill mipx_fill;
    double max_diff = 0.0;
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
    HighsReplay highs_code(matrix, rec.num_cols);
    Table highs_table{};
    Fill highs_fill;
    std::vector<Real> scratch(static_cast<std::size_t>(rec.num_rows), 0.0);
#endif
    for (const Window& w : rec.windows) {
        WindowRun mipx_run;
        std::vector<Result> mipx_results;
        replayOnce(mipx_code, w, mipx_run, &mipx_results);
        addTo(mipx_fill, mipx_code, w);
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
        WindowRun highs_run;
        std::vector<Result> highs_results;
        replayOnce(highs_code, w, highs_run, &highs_results);
        addTo(highs_fill, highs_code, w);
        for (std::size_t k = 0; k < w.events.size(); ++k) {
            max_diff = std::max(max_diff, difference(mipx_results[k], highs_results[k], scratch));
        }
#endif
        for (int r = 0; r < opt.common.repeats; ++r) {
            replayOnce(mipx_code, w, mipx_run, nullptr);
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
            replayOnce(highs_code, w, highs_run, nullptr);
#endif
        }
        tally(w, mipx_run, mipx_table);
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
        tally(w, highs_run, highs_table);
#endif
    }
    emit(opt.common.csv, instance, "mipx", mipx_table, rec.num_rows, rec.windows.size(), mipx_fill,
         max_diff);
#if defined(MIPX_LU_REPLAY_USE_HIGHS)
    emit(opt.common.csv, instance, "highs", highs_table, rec.num_rows, rec.windows.size(),
         highs_fill, max_diff);
#endif
    if (!(max_diff <= opt.check_tol)) {
        std::fprintf(stderr, "Error: the codes' results differ by %.3g\n", max_diff);
        return pb::kExitCheckFailed;
    }
    return pb::kExitOk;
}
