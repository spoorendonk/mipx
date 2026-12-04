// Fill of the barrier's fill-reducing orderings, AMD against nested
// dissection, without a solve (#633).
//
//   mipx-ordering-bench MODEL...
//
// For each model, the sparse normal equations A A' (no dense columns left
// out, as with --barrier-dense-cols 0) and the augmented system
// [D A'; A D] of its constraint matrix as read, are ordered by both and
// analyzed symbolically; one line per model gives nnz(L), the factor's flops
// and the ordering's seconds, and the last line their sums. The matrix is
// the model's, not the barrier's standard form (no bound rows, no presolve),
// so the numbers track mipx-solve's but are not its.

#include "lp/nd_ordering.h"
#include "mipx/amd_ordering.h"
#include "mipx/io.h"
#include "mipx/lp_problem.h"
#include "mipx/sparse_cholesky.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

using mipx::Index;

struct Pattern {
    Index n = 0;
    std::vector<Index> starts;
    std::vector<Index> rows;
};

// Lower triangle of A A', diagonal included.
Pattern normalEquations(const mipx::SparseMatrix& a) {
    Pattern p;
    p.n = a.numRows();
    p.starts.push_back(0);
    std::vector<Index> mark(static_cast<std::size_t>(p.n), -1);
    for (Index k = 0; k < p.n; ++k) {
        mark[k] = k;
        p.rows.push_back(k);
        for (const Index j : a.row(k).indices) {
            for (const Index i : a.col(j).indices) {
                if (i > k && mark[i] != k) {
                    mark[i] = k;
                    p.rows.push_back(i);
                }
            }
        }
        p.starts.push_back(static_cast<Index>(p.rows.size()));
    }
    return p;
}

// Lower triangle of [D A'; A D]: columns first, then rows.
Pattern augmented(const mipx::SparseMatrix& a) {
    const Index n = a.numCols();
    Pattern p;
    p.n = a.numRows() + n;
    p.starts.push_back(0);
    for (Index j = 0; j < n; ++j) {
        p.rows.push_back(j);
        for (const Index i : a.col(j).indices) {
            p.rows.push_back(n + i);
        }
        std::sort(p.rows.begin() + p.starts.back() + 1, p.rows.end());
        p.starts.push_back(static_cast<Index>(p.rows.size()));
    }
    for (Index i = 0; i < a.numRows(); ++i) {
        p.rows.push_back(n + i);
        p.starts.push_back(static_cast<Index>(p.rows.size()));
    }
    return p;
}

struct Result {
    double nnz_l = 0.0;
    double flops = 0.0;
    double seconds = 0.0;
};

Result measure(const Pattern& p, bool nd) {
    std::vector<Index> perm;
    std::vector<Index> iperm;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = nd ? mipx::detail::ndOrder(p.n, p.starts, p.rows, perm, iperm)
                       : mipx::amdOrder(p.n, p.starts, p.rows, perm, iperm);
    Result r;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    mipx::SparseCholesky chol;
    if (!ok || !chol.analyzeSymbolic(p.n, p.starts, p.rows, perm, 0, {})) {
        std::fprintf(stderr, "Error: ordering or analysis failed\n");
        std::exit(1);
    }
    r.nnz_l = static_cast<double>(chol.stats().nnz_l);
    r.flops = chol.stats().factor_flops;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s MODEL...\n", argv[0]);
        return 2;
    }
    std::printf("%-12s %8s %8s | %10s %10s %8s %8s | %10s %10s %8s %8s\n", "instance", "m", "n",
                "ne_amd_L", "ne_nd_L", "amd_s", "nd_s", "aug_amd_L", "aug_nd_L", "amd_s", "nd_s");
    std::array<Result, 4> total{};
    for (int k = 1; k < argc; ++k) {
        const std::string path = argv[k];
        mipx::LpProblem lp;
        try {
            lp = mipx::readModel(path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s: %s\n", path.c_str(), e.what());
            return 2;
        }
        const auto& a = lp.matrix;
        const Pattern ne = normalEquations(a);
        const Pattern aug = augmented(a);
        const std::array<Result, 4> r{measure(ne, false), measure(ne, true), measure(aug, false),
                                      measure(aug, true)};
        for (std::size_t i = 0; i < r.size(); ++i) {
            total[i].nnz_l += r[i].nnz_l;
            total[i].flops += r[i].flops;
            total[i].seconds += r[i].seconds;
        }
        std::string name = path.substr(path.find_last_of('/') + 1);
        name = name.substr(0, name.find('.'));
        std::printf("%-12s %8d %8d | %10.0f %10.0f %8.3f %8.3f | %10.0f %10.0f %8.3f %8.3f\n",
                    name.c_str(), a.numRows(), a.numCols(), r[0].nnz_l, r[1].nnz_l, r[0].seconds,
                    r[1].seconds, r[2].nnz_l, r[3].nnz_l, r[2].seconds, r[3].seconds);
        std::fflush(stdout);
    }
    std::printf("%-12s %8s %8s | %10.0f %10.0f %8.3f %8.3f | %10.0f %10.0f %8.3f %8.3f\n", "TOTAL",
                "", "", total[0].nnz_l, total[1].nnz_l, total[0].seconds, total[1].seconds,
                total[2].nnz_l, total[3].nnz_l, total[2].seconds, total[3].seconds);
    std::printf("%-12s %8s %8s | %10.4g %10.4g %17s | %10.4g %10.4g\n", "TOTAL_FLOPS", "", "",
                total[0].flops, total[1].flops, "", total[2].flops, total[3].flops);
    return 0;
}
