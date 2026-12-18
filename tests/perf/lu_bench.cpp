// mipx-lu-bench: the basis factorization alone, on a fixed basis of one LP
// (#556). The dual simplex runs --iterations pivots from its cold start (a
// limit, so the basis is the one that pivot left, not an optimal one), and
// the bench then factorizes that basis --repeats times on a fresh SparseLU set
// up as the dual sets up its own. The matrix is the one the dual factorizes:
// [A | -I] of the model as the solver holds it, scaled
// (DualSimplexSolver::basisMatrixForBench).
//
// `seconds` is the fastest unprofiled factorization and `seconds_median` the
// median. Then --repeats more run with SparseLU::setFactorProfiling on:
// `profiled_seconds` is their mean, so the profile's own cost shows against
// `seconds`, and the <stage>_seconds columns are its parts (stages in
// SparseLU::FactorProfile). The <kind>_steps columns count one
// factorization's elimination steps by the pivot each took.
//
// --dual-pricing defaults to dse (#556 profiles the DSE arm), not
// mipx-solve's auto; --dual-lu-update and --dual-lu-dense-switch default to
// pf and off, mipx-solve's before #609 (--legacy-lp-defaults), not its
// defaults now, which are ft and 0.7. --dual-lu-prepass (off) sets
// SparseLU::setSingletonPrepass on the bench's SparseLU only, not on the
// solve, so on and off factorize the same basis. --dual-lu-batched-buckets
// (off) sets SparseLU::setBatchedBucketMoves the same way (#570),
// --dual-lu-fast-setup (off) SparseLU::setFastSetup (#576),
// --dual-lu-skip-empty-buckets (off) SparseLU::setSkipEmptyBuckets (#578),
// --dual-lu-low-fill (off) SparseLU::setLowFillPivotSearch,
// --dual-lu-threshold-search (off) SparseLU::setThresholdPivotSearch (#577),
// --dual-lu-logical-first (off) SparseLU::setLogicalFirst (#582), and
// --dual-lu-row-singletons-first (off) SparseLU::setRowSingletonsFirst (#852).
//
// --save-basis FILE writes the basis the solve stopped at, and --load-basis
// FILE factorizes a saved one without running a pivot (#847), so that two
// builds time the same basis whatever their pivots do.
//
// mipx-lu-bench-highs (MIPX_BENCH_HIGHS) also factorizes the same basis with
// HiGHS's HFactor::build, the structural columns as given and each basic
// logical as HiGHS's own, --repeats times, and adds highs_seconds,
// highs_seconds_median and HFactor's kernel_dim, the rows left after its
// singleton pass (buildSimple).
//
// factor_nnz is L + U + diagonal entries of the last factorization
// (SparseLU::factorNnz), highs_factor_nnz HFactor's invert_num_el, the same
// count, so the two fills compare (#570).
//
// Exit 0; 2 on a usage or read error, when the solve leaves no basis, or when
// either factorization fails (mipx throws, HFactor reports a rank
// deficiency).

#include "mipx/dual_simplex.h"
#include "mipx/lu.h"
#include "presolve_bench_common.h"

#if defined(MIPX_LU_BENCH_USE_HIGHS)
#include <util/HFactor.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <span>
#include <string>
#include <vector>

using namespace mipx;
namespace pb = mipx::presolve_bench;

namespace {

const std::string kUsage =
#if defined(MIPX_LU_BENCH_USE_HIGHS)
    "Usage: mipx-lu-bench-highs"
#else
    "Usage: mipx-lu-bench"
#endif
    " <model> [--name NAME] [--format auto|mps|lp] [--repeats N] [--csv FILE]\n"
    "       [--iterations K (1000)] [--dual-pricing auto|dse|devex (dse)]\n"
    "       [--dual-lu-update pf|ft (pf)] [--dual-lu-dense-switch D (0, off)]\n"
    "       [--dual-lu-prepass on|off (off)] [--dual-lu-batched-buckets on|off (off)]\n"
    "       [--dual-lu-fast-setup on|off (off)] [--dual-lu-skip-empty-buckets on|off (off)]\n"
    "       [--dual-lu-low-fill on|off (off)] [--dual-lu-threshold-search on|off (off)]\n"
    "       [--dual-lu-logical-first on|off (off)]\n"
    "       [--dual-lu-row-singletons-first on|off (off)]\n"
    "       [--save-basis FILE] [--load-basis FILE]\n";

struct Options {
    pb::CommonOptions common;
    Int iterations = 1000;
    PricingStrategy pricing = PricingStrategy::SteepestEdge;
    bool forrest_tomlin = false;
    Real dense_switch = 0.0;
    bool prepass = false;        // the timed factorizations only, not the solve
    bool batched = false;        // likewise
    bool fast_setup = false;     // likewise
    bool skip_empty = false;     // likewise
    bool low_fill = false;       // likewise
    bool threshold = false;      // likewise
    bool logical_first = false;  // likewise
    bool rows_first = false;     // likewise
    std::string save_basis;
    std::string load_basis;
};

Options parse(int argc, char** argv) {
    Options opt;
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
        if (arg == "--iterations") {
            opt.iterations = static_cast<Int>(std::atoll(value().c_str()));
            if (opt.iterations < 0) {
                pb::usageError(kUsage, "--iterations takes a count of at least 0");
            }
        } else if (arg == "--dual-pricing") {
            const std::string mode = value();
            if (mode == "auto") {
                opt.pricing = PricingStrategy::Auto;
            } else if (mode == "dse") {
                opt.pricing = PricingStrategy::SteepestEdge;
            } else if (mode == "devex") {
                opt.pricing = PricingStrategy::Devex;
            } else {
                pb::usageError(kUsage, "--dual-pricing takes auto, dse or devex");
            }
        } else if (arg == "--dual-lu-update") {
            const std::string kind = value();
            if (kind == "pf") {
                opt.forrest_tomlin = false;
            } else if (kind == "ft") {
                opt.forrest_tomlin = true;
            } else {
                pb::usageError(kUsage, "--dual-lu-update takes pf or ft");
            }
        } else if (arg == "--dual-lu-dense-switch") {
            opt.dense_switch = std::atof(value().c_str());
        } else if (arg == "--dual-lu-prepass") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.prepass = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-prepass takes on or off");
            }
        } else if (arg == "--dual-lu-batched-buckets") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.batched = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-batched-buckets takes on or off");
            }
        } else if (arg == "--dual-lu-fast-setup") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.fast_setup = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-fast-setup takes on or off");
            }
        } else if (arg == "--dual-lu-skip-empty-buckets") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.skip_empty = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-skip-empty-buckets takes on or off");
            }
        } else if (arg == "--dual-lu-low-fill") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.low_fill = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-low-fill takes on or off");
            }
        } else if (arg == "--dual-lu-threshold-search") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.threshold = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-threshold-search takes on or off");
            }
        } else if (arg == "--dual-lu-logical-first") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.logical_first = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-logical-first takes on or off");
            }
        } else if (arg == "--dual-lu-row-singletons-first") {
            const std::string mode = value();
            if (mode == "on" || mode == "off") {
                opt.rows_first = mode == "on";
            } else {
                pb::usageError(kUsage, "--dual-lu-row-singletons-first takes on or off");
            }
        } else if (arg == "--save-basis") {
            opt.save_basis = value();
        } else if (arg == "--load-basis") {
            opt.load_basis = value();
        } else {
            pb::usageError(kUsage, "unknown argument " + arg);
        }
    }
    if (opt.common.path.empty()) {
        pb::usageError(kUsage, "no model file given");
    }
    return opt;
}

/// The basis file: the matrix's rows and columns, then the basic columns.
void saveBasis(const std::string& path, const SparseMatrix& matrix, std::span<const Index> basis) {
    std::ofstream out(path);
    out << matrix.numRows() << ' ' << matrix.numCols() << '\n';
    for (Index c : basis) {
        out << c << '\n';
    }
    if (!out.flush()) {
        std::fprintf(stderr, "Error: cannot write %s\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
}

std::vector<Index> loadBasis(const std::string& path, const SparseMatrix& matrix) {
    std::ifstream in(path);
    Index rows = -1;
    Index cols = -1;
    in >> rows >> cols;
    std::vector<Index> basis;
    for (Index c = 0; in >> c;) {
        if (c < 0 || c >= matrix.numCols()) {
            break;  // too short a basis, refused below
        }
        basis.push_back(c);
    }
    if (rows != matrix.numRows() || cols != matrix.numCols() ||
        static_cast<Index>(basis.size()) != rows) {
        std::fprintf(stderr, "Error: %s holds no basis of this model\n", path.c_str());
        std::exit(pb::kExitUsage);
    }
    return basis;
}

const char* statusName(Status s) {
    switch (s) {
        case Status::Optimal:
            return "optimal";
        case Status::IterLimit:
            return "iter_limit";
        case Status::Infeasible:
            return "infeasible";
        case Status::Unbounded:
            return "unbounded";
        default:
            return "other";
    }
}

#if defined(MIPX_LU_BENCH_USE_HIGHS)
struct HighsTimes {
    std::vector<double> times;
    HighsInt kernel_dim = 0;
    HighsInt invert_num_el = 0;
};

/// HFactor::build on the basis: `matrix`'s first num_cols columns are the
/// structurals, column num_cols + i row i's logical.
HighsTimes highsFactor(const SparseMatrix& matrix, std::span<const Index> basis_cols,
                       Index num_cols, int repeats) {
    const Index num_rows = matrix.numRows();
    std::vector<HighsInt> start{0};
    std::vector<HighsInt> index;
    std::vector<double> value;
    for (Index j = 0; j < num_cols; ++j) {
        const SparseVectorView col = matrix.col(j);
        for (Index k = 0; k < col.size(); ++k) {
            index.push_back(col.indices[static_cast<std::size_t>(k)]);
            value.push_back(col.values[static_cast<std::size_t>(k)]);
        }
        start.push_back(static_cast<HighsInt>(index.size()));
    }
    const std::vector<HighsInt> basic(basis_cols.begin(), basis_cols.end());
    std::vector<HighsInt> basic_index = basic;
    HFactor factor;
    factor.setup(num_cols, num_rows, start.data(), index.data(), value.data(), basic_index.data());
    HighsTimes out;
    for (int r = 0; r <= repeats; ++r) {
        basic_index = basic;  // build may permute it on a rank deficiency
        HighsInt deficiency = 0;
        const double t = pb::secondsOf([&] { deficiency = factor.build(); });
        if (deficiency != 0) {
            std::fprintf(stderr, "Error: HFactor::build: rank deficiency %d\n",
                         static_cast<int>(deficiency));
            std::exit(pb::kExitUsage);
        }
        if (r > 0) {  // the first one warms up
            out.times.push_back(t);
        }
    }
    out.kernel_dim = factor.kernel_dim;
    out.invert_num_el = factor.invert_num_el;
    return out;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const LpProblem lp = pb::readOrExit(opt.common);
    const std::string instance =
        opt.common.name.empty() ? pb::instanceName(opt.common.path) : opt.common.name;

    DualSimplexSolver dual;
    // The path that reached the recorded bases, so the solver's defaults
    // (#609) do not move them, nor the logical jitter pure DSE now gets by
    // default (#642).
    DualSimplexOptions dopts = DualSimplexOptions::legacy();
    dopts.pricing = opt.pricing;
    dopts.cost_perturbation_logical_jitter = false;
    dopts.lu_forrest_tomlin = opt.forrest_tomlin;
    dopts.lu_dense_switch_density = opt.dense_switch;
    dual.setOptions(dopts);
    dual.setVerbose(false);
    dual.setIterationLimit(opt.load_basis.empty() ? opt.iterations : 0);
    dual.load(lp);
    const LpResult res = dual.solve();

    const SparseMatrix& matrix = dual.basisMatrixForBench();
    std::vector<Index> basis_cols(dual.basisColumnsForBench().begin(),
                                  dual.basisColumnsForBench().end());
    if (!opt.load_basis.empty()) {
        basis_cols = loadBasis(opt.load_basis, matrix);
    }
    const Index num_cols = dual.numCols();
    if (basis_cols.empty() || static_cast<Index>(basis_cols.size()) != matrix.numRows()) {
        std::fprintf(stderr, "Error: the solve (%s) left no basis\n", statusName(res.status));
        return pb::kExitUsage;
    }
    if (!opt.save_basis.empty()) {
        saveBasis(opt.save_basis, matrix, basis_cols);
    }
    Index logicals = 0;
    for (Index c : basis_cols) {
        logicals += c >= num_cols ? 1 : 0;
    }

    SparseLU lu;
    lu.setForrestTomlin(opt.forrest_tomlin);
    lu.setDenseSwitchDensity(opt.dense_switch);
    lu.setSingletonPrepass(opt.prepass);
    lu.setBatchedBucketMoves(opt.batched);
    lu.setFastSetup(opt.fast_setup);
    lu.setSkipEmptyBuckets(opt.skip_empty);
    lu.setLowFillPivotSearch(opt.low_fill);
    lu.setThresholdPivotSearch(opt.threshold);
    lu.setLogicalFirst(opt.logical_first);
    lu.setRowSingletonsFirst(opt.rows_first);
    const int repeats = opt.common.repeats;
    std::vector<double> times;
    double profiled_total = 0.0;
    try {
        lu.factorize(matrix, basis_cols);  // warm-up
        for (int r = 0; r < repeats; ++r) {
            times.push_back(pb::secondsOf([&] { lu.factorize(matrix, basis_cols); }));
        }
        lu.setFactorProfiling(true);
        for (int r = 0; r < repeats; ++r) {
            profiled_total += pb::secondsOf([&] { lu.factorize(matrix, basis_cols); });
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return pb::kExitUsage;
    }
    const SparseLU::FactorProfile& p = lu.factorProfile();
    const auto [best, median] = pb::minAndMedian(times);
    const double per = 1.0 / static_cast<double>(p.factorizations);

    pb::Row row;
    row.add("instance", instance);
    row.add("solver", "mipx");
    row.add("status", statusName(res.status));
    row.addReal("seconds", best);
    row.addReal("seconds_median", median);
    row.addReal("profiled_seconds", profiled_total * per);
    row.addInt("repeats", repeats);
    row.add("iterations", static_cast<long long>(res.iterations));
    row.add("dim", static_cast<long long>(basis_cols.size()));
    row.add("basic_logicals", static_cast<long long>(logicals));
    row.addReal("setup_seconds", p.setup_seconds * per);
    row.addReal("btf_seconds", p.btf_seconds * per);
    row.addReal("build_seconds", p.build_seconds * per);
    row.addReal("col_singleton_seconds", p.col_singleton_seconds * per);
    row.addReal("row_singleton_seconds", p.row_singleton_seconds * per);
    row.addReal("kernel_seconds", p.kernel_seconds * per);
    row.addReal("dense_tail_seconds", p.dense_tail_seconds * per);
    row.addReal("finish_u_seconds", p.finish_u_seconds * per);
    row.addReal("eta_adjacency_seconds", p.eta_adjacency_seconds * per);
    row.addReal("supernodal_seconds", p.supernodal_seconds * per);
    row.addReal("rest_seconds", p.rest_seconds * per);
    row.add("col_singleton_steps",
            static_cast<long long>(p.col_singleton_steps / p.factorizations));
    row.add("row_singleton_steps",
            static_cast<long long>(p.row_singleton_steps / p.factorizations));
    row.add("kernel_steps", static_cast<long long>(p.kernel_steps / p.factorizations));
    row.add("dense_tail_steps", static_cast<long long>(p.dense_tail_steps / p.factorizations));
    row.add("factor_nnz", static_cast<long long>(lu.factorNnz()));
    row.add("unit_steps", static_cast<long long>(lu.unitStepsForTesting()));
#if defined(MIPX_LU_BENCH_USE_HIGHS)
    const HighsTimes h = highsFactor(matrix, basis_cols, num_cols, repeats);
    const auto [h_best, h_median] = pb::minAndMedian(h.times);
    row.addReal("highs_seconds", h_best);
    row.addReal("highs_seconds_median", h_median);
    row.add("highs_kernel_dim", static_cast<long long>(h.kernel_dim));
    row.add("highs_factor_nnz", static_cast<long long>(h.invert_num_el));
#endif
    row.emit(opt.common.csv);
    return pb::kExitOk;
}
