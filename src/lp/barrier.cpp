#include "mipx/barrier.h"

#include "lp_crossover.h"
#include "mipx/dual_simplex.h"
#include "newton_solver.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

namespace mipx {

namespace {

inline bool isFinite(Real v) {
    return std::isfinite(v);
}

inline Real infNorm(std::span<const Real> v) {
    Real n = 0.0;
    for (Real x : v) {
        n = std::max(n, std::abs(x));
    }
    return n;
}

inline Real dot(std::span<const Real> a, std::span<const Real> b) {
    Real s = 0.0;
    for (Index i = 0; i < static_cast<Index>(a.size()); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline Real computeOriginalObjective(const LpProblem& problem, std::span<const Real> x) {
    Real obj = problem.obj_offset;
    for (Index j = 0; j < problem.num_cols; ++j) {
        obj += problem.obj[j] * x[j];
    }
    return obj;
}

inline Real maxStepToBoundary(std::span<const Real> x, std::span<const Real> dx, Real fraction) {
    Real alpha = 1.0;
    for (Index i = 0; i < static_cast<Index>(x.size()); ++i) {
        if (dx[i] < 0.0) {
            alpha = std::min(alpha, -fraction * x[i] / dx[i]);
        }
    }
    return std::clamp(alpha, 0.0, 1.0);
}

// ============================================================================
// Ruiz equilibration scaling
// ============================================================================

void computeRuizScaling(SparseMatrix& A, std::vector<Real>& b, std::vector<Real>& c,
                        std::vector<Real>& row_scale, std::vector<Real>& col_scale,
                        Int iterations) {
    const Index m = A.numRows();
    const Index n = A.numCols();
    row_scale.assign(static_cast<size_t>(m), 1.0);
    col_scale.assign(static_cast<size_t>(n), 1.0);

    if (iterations <= 0 || m == 0 || n == 0) {
        return;
    }

    // Work on CSR data directly.  After scaling we rebuild the matrix.
    auto vals = A.csr_values();
    auto cols = A.csr_col_indices();
    auto rows = A.csr_row_starts();
    std::vector<Real> values(vals.begin(), vals.end());
    std::vector<Index> col_indices(cols.begin(), cols.end());
    std::vector<Index> row_starts(rows.begin(), rows.end());

    for (Int iter = 0; iter < iterations; ++iter) {
        // Row scaling: r_i = 1 / sqrt(max_j |A[i,j]|)
        std::vector<Real> r(static_cast<size_t>(m), 0.0);
        for (Index i = 0; i < m; ++i) {
            Real mx = 0.0;
            for (Index p = row_starts[i]; p < row_starts[i + 1]; ++p) {
                mx = std::max(mx, std::abs(values[p]));
            }
            r[i] = (mx > 1e-30) ? 1.0 / std::sqrt(mx) : 1.0;
        }

        // Column scaling: c_j = 1 / sqrt(max_i |A[i,j]|)
        std::vector<Real> cs(static_cast<size_t>(n), 0.0);
        for (Index i = 0; i < m; ++i) {
            for (Index p = row_starts[i]; p < row_starts[i + 1]; ++p) {
                Index j = col_indices[p];
                cs[j] = std::max(cs[j], std::abs(values[p]) * r[i]);
            }
        }
        for (Index j = 0; j < n; ++j) {
            cs[j] = (cs[j] > 1e-30) ? 1.0 / std::sqrt(cs[j]) : 1.0;
        }

        // Apply: A[i,j] *= r[i] * cs[j]
        for (Index i = 0; i < m; ++i) {
            for (Index p = row_starts[i]; p < row_starts[i + 1]; ++p) {
                values[p] *= r[i] * cs[col_indices[p]];
            }
        }

        // Accumulate into overall scale factors.
        for (Index i = 0; i < m; ++i) {
            row_scale[i] *= r[i];
        }
        for (Index j = 0; j < n; ++j) {
            col_scale[j] *= cs[j];
        }
    }

    // Rebuild matrix.
    A = SparseMatrix(m, n, std::move(values), std::move(col_indices), std::move(row_starts));

    // Scale b and c.
    for (Index i = 0; i < m; ++i) {
        b[i] *= row_scale[i];
    }
    for (Index j = 0; j < n; ++j) {
        c[j] *= col_scale[j];
    }
}

// ============================================================================
// Density detection for backend auto-selection
// ============================================================================

struct DensityInfo {
    Index dense_cols = 0;
    Index dense_rows = 0;
    Real avg_ne_row_density = 0.0;
};

DensityInfo detectDensity(const SparseMatrix& A, Real dense_fraction) {
    const Index m = A.numRows();
    const Index n = A.numCols();
    DensityInfo info;

    Index thresh = std::max<Index>(1, static_cast<Index>(dense_fraction * m));
    for (Index j = 0; j < n; ++j) {
        auto cv = A.col(j);
        if (cv.size() > thresh) {
            ++info.dense_cols;
        }
    }

    Index col_thresh = std::max<Index>(1, static_cast<Index>(dense_fraction * n));
    for (Index i = 0; i < m; ++i) {
        auto rv = A.row(i);
        if (rv.size() > col_thresh) {
            ++info.dense_rows;
        }
    }

    // Estimate NE row density.
    if (m > 0 && n > 0) {
        double total_nnz = 0.0;
        // Quick estimate: for each row, NE row nnz ≈ sum of intersections.
        // Approximate: nnz(NE) ≈ nnz(A)^2 / n for random structure.
        double a_nnz = static_cast<double>(A.numNonzeros());
        double a_density = a_nnz / (static_cast<double>(m) * n);
        total_nnz = a_density * a_nnz;
        info.avg_ne_row_density = total_nnz / m;
    }

    return info;
}

// Dense rows or an NE dense throughout favour the augmented system whatever
// is done with the dense columns.
bool denseBeyondColumns(const DensityInfo& density) {
    return density.dense_rows > 10 || density.avg_ne_row_density > 20.0;
}

// The density proxy the GPU path still dispatches on under Auto. Its
// thresholds are not validated against measurements; CPU Auto starts on the
// sparse normal equations (#295).
bool densityPrefersAugmented(const SparseMatrix& matrix, const BarrierOptions& options) {
    const auto density = detectDensity(matrix, options.dense_col_fraction);
    return density.dense_cols > 50 || denseBeyondColumns(density);
}

// Work of the dense normal equations: m^3/3 for LL' and one matrix product
// per row to form M; +inf when M is over ne_max_bytes.
double denseNeWork(const SparseMatrix& matrix, const BarrierOptions& options) {
    const Index m = matrix.numRows();
    const auto dim = static_cast<std::size_t>(m);
    if (options.ne_max_bytes != 0 && dim > 0 && dim > options.ne_max_bytes / sizeof(Real) / dim) {
        return kInf;
    }
    const double rows = m;
    return rows * rows * rows / 3.0 + (rows + 1.0) * matrix.numNonzeros();
}

bool gpuAlgorithm(BarrierAlgorithm algorithm) {
    return algorithm == BarrierAlgorithm::GpuCholesky ||
           algorithm == BarrierAlgorithm::GpuAugmented;
}

// The GPU loop's start is Mehrotra's own; any other is the CPU loop's (#144).
bool defaultInitialPoint(const BarrierOptions& options) {
    return options.initial_point == BarrierInitialPoint::Auto ||
           options.initial_point == BarrierInitialPoint::Mehrotra;
}

// CPU Auto starts on the sparse normal equations (#295): on the #272/#273
// cold panels they solved 85 of 90 Netlib LPs against the dense NE's 76, at a
// twentieth of its time on the common ones, with memory that follows the
// factor's fill rather than m^2. The augmented system takes over when they
// fail (otherNewtonSystem). This replaced #140's choice between the dense NE
// and the augmented system by flops, whose reason was the dense NE's m^3/3.
constexpr BarrierAlgorithm kCpuAutoAlgorithm = BarrierAlgorithm::CpuSparseCholesky;

// The backend a solve of `matrix` starts on. Auto, and a GPU backend the
// build or the options rule out, take kCpuAutoAlgorithm; under Auto the GPU
// takes the density proxy.
BarrierAlgorithm barrierAlgorithm([[maybe_unused]] const SparseMatrix& matrix,
                                  const BarrierOptions& options, [[maybe_unused]] bool has_upper) {
    auto algorithm = options.algorithm;
#ifdef MIPX_HAS_CUDSS
    if (algorithm == BarrierAlgorithm::Auto) {
        algorithm = densityPrefersAugmented(matrix, options) ? BarrierAlgorithm::GpuAugmented
                                                             : BarrierAlgorithm::GpuCholesky;
    }
    if (gpuAlgorithm(algorithm) && (has_upper || !barrierMayUseGpu(options))) {
        return kCpuAutoAlgorithm;
    }
#else
    if (algorithm == BarrierAlgorithm::Auto || gpuAlgorithm(algorithm)) {
        return kCpuAutoAlgorithm;
    }
#endif
    return algorithm;
}

const char* newtonSystemName(BarrierAlgorithm algorithm) {
    switch (algorithm) {
        case BarrierAlgorithm::CpuCholesky:
            return "dense normal equations";
        case BarrierAlgorithm::CpuSparseCholesky:
            return "sparse normal equations";
        case BarrierAlgorithm::CpuAugmented:
            return "augmented system";
        default:
            return "GPU";
    }
}

std::unique_ptr<NewtonSolver> createCpuNewtonSolver(BarrierAlgorithm algorithm) {
    switch (algorithm) {
        case BarrierAlgorithm::CpuAugmented:
            return createCpuAugmentedSolver();
        case BarrierAlgorithm::CpuSparseCholesky:
            return createCpuSparseCholeskySolver();
        default:
            return createCpuCholeskySolver();
    }
}

// The CPU backend Auto falls back to when `algorithm` fails (#140): the
// normal equations and the augmented system fail on different LPs.
BarrierAlgorithm otherNewtonSystem(BarrierAlgorithm algorithm) {
    return algorithm == BarrierAlgorithm::CpuAugmented ? kCpuAutoAlgorithm
                                                       : BarrierAlgorithm::CpuAugmented;
}

double estimatedFactorWork(const SparseMatrix& matrix, const BarrierOptions& options,
                           bool has_upper) {
    const Index m = matrix.numRows();
    const Index n = matrix.numCols();
    if (m == 0 || n == 0) {
        return 0.0;
    }
    const auto algorithm = barrierAlgorithm(matrix, options, has_upper);
    const bool augmented =
        algorithm == BarrierAlgorithm::CpuAugmented ||
        algorithm == BarrierAlgorithm::GpuAugmented ||
        (algorithm == BarrierAlgorithm::GpuCholesky && densityPrefersAugmented(matrix, options));
    if (algorithm == BarrierAlgorithm::CpuCholesky) {
        return denseNeWork(matrix, options);
    }
    return estimateSparseNewtonWork(matrix, options, augmented,
                                    algorithm == BarrierAlgorithm::CpuSparseCholesky);
}

// ============================================================================
// Shared Mehrotra predictor-corrector IPM loop
// ============================================================================

// z = s = 1, y = 0, and v = w = 1 on the bounded columns, whatever u is: the
// loop carries u - z - v as a residual.
void unitStartingPoint(size_t m, size_t n, std::span<const Index> upper_cols, std::vector<Real>& z,
                       std::vector<Real>& y, std::vector<Real>& s, std::vector<Real>& v,
                       std::vector<Real>& w) {
    z.assign(n, 1.0);
    s.assign(n, 1.0);
    y.assign(m, 0.0);
    v.assign(n, 0.0);
    w.assign(n, 0.0);
    for (const Index j : upper_cols) {
        v[j] = 1.0;
        w[j] = 1.0;
    }
}

// Mehrotra's starting point (Mehrotra 1992, sec. 7; Wright, "Primal-Dual
// Interior-Point Methods", ch. 10): the least-squares solutions of A z = b and
// A'y + s = c, shifted to be positive and then centred. A start at z = s = 1
// ignores b and c, so on badly scaled models the first steps are tiny and mu
// grows instead of shrinking (#204).
//
// With upper bounds (#299), each bounded column j also gets its slack
// v_j = u_j - z_j and the dual w_j of z_j <= u_j, with s_j - w_j the
// least-squares reduced cost split into its positive and negative parts. The
// shifts and centring then run over (z, v) and (s, w) together, which keeps
// s - w and so the dual residual.
//
// BarrierInitialPoint::Hipo (#144) is the variant of HiGHS's HiPO IPM
// (Solver::startingPoint in highs/ipm/hipo/ipm/Solver.cpp, ERGO-Code/HiGHS,
// MIT): b and c each get 1e-3 added to every entry when their 2-norm is
// below 1e-6; a bounded column splits its reduced cost r as s = r/2,
// w = -r/2; each shift is 1 + max(0, -1.5 min), so it is at least 1; and the
// centring sums start at 1, not 0. Its fallback to the unguarded c, for a
// guarded c much larger than the shifted point, cannot fire on an LP: the
// shifted point is at least 1. HiPO keeps x apart from its bound slack
// and shifts only the slack; here z is both, so the shift moves z, as
// Mehrotra's does. On Netlib it is no better than Mehrotra's on the whole,
// better on some LPs and worse on others (#144), so Auto keeps Mehrotra's.
bool mehrotraStartingPoint(NewtonSolver& solver, bool hipo, std::span<const Real> b_in,
                           std::span<const Real> c_in, std::span<const Real> u,
                           std::span<const Index> upper_cols, Real reg, std::vector<Real>& z,
                           std::vector<Real>& y, std::vector<Real>& s, std::vector<Real>& v,
                           std::vector<Real>& w) {
    const auto m = b_in.size();
    const auto n = c_in.size();
    const std::vector<Real> ones(n, 1.0);
    const std::vector<Real> zero_m(m, 0.0);
    const std::vector<Real> zero_n(n, 0.0);
    std::vector<Real> dz(n);
    std::vector<Real> dy(m);
    std::vector<Real> ds(n);

    // HiPO's guard on a zero right-hand side or objective.
    auto guarded = [hipo](std::span<const Real> x) {
        std::vector<Real> out(x.begin(), x.end());
        if (hipo) {
            Real sq = 0.0;
            for (const Real xi : out) {
                sq += xi * xi;
            }
            if (std::sqrt(sq) < 1e-6) {
                for (Real& xi : out) {
                    xi += 1e-3;
                }
            }
        }
        return out;
    };
    const std::vector<Real> b = guarded(b_in);
    const std::vector<Real> c = guarded(c_in);

    // With z = s = 1 the Newton matrix is A A' (+ reg I). Retry with boosted
    // regularization, as the main loop does.
    if (!solver.factorize(ones, ones, reg) && !solver.factorize(ones, ones, reg * 100.0)) {
        return false;
    }
    // rp = b, rd = rc = 0 gives dz = A'(AA')^{-1} b, the least-norm z.
    if (!solver.solveNewton(b, zero_n, zero_n, dz, dy, ds)) {
        return false;
    }
    z = dz;
    // rp = rc = 0, rd = c gives dy = (AA')^{-1} A c and ds = c - A'dy.
    if (!solver.solveNewton(zero_m, c, zero_n, dz, dy, ds)) {
        return false;
    }
    y = dy;
    s = ds;
    v.assign(n, 0.0);
    w.assign(n, 0.0);
    for (const Index j : upper_cols) {
        v[j] = u[j] - z[j];
        if (hipo) {
            w[j] = -0.5 * s[j];
            s[j] *= 0.5;
        } else {
            w[j] = std::max(-s[j], 0.0);
            s[j] = std::max(s[j], 0.0);
        }
    }

    Real min_z = 0.0;
    Real min_s = 0.0;
    for (size_t j = 0; j < n; ++j) {
        min_z = std::min(min_z, z[j]);
        min_s = std::min(min_s, s[j]);
    }
    for (const Index j : upper_cols) {
        min_z = std::min(min_z, v[j]);
        min_s = std::min(min_s, w[j]);
    }
    const Real floor = hipo ? 1.0 : 0.0;
    const Real shift_z = floor - 1.5 * min_z;
    const Real shift_s = floor - 1.5 * min_s;
    Real sum_z = floor;
    Real sum_s = floor;
    Real zs = floor;
    for (size_t j = 0; j < n; ++j) {
        z[j] += shift_z;
        s[j] += shift_s;
        sum_z += z[j];
        sum_s += s[j];
        zs += z[j] * s[j];
    }
    for (const Index j : upper_cols) {
        v[j] += shift_z;
        w[j] += shift_s;
        sum_z += v[j];
        sum_s += w[j];
        zs += v[j] * w[j];
    }
    // The centring shifts are undefined when z or s is zero everywhere
    // (b = 0 or c in the row space of A); fall back to a unit start then.
    // HiPO's floor keeps all three positive.
    if (!(sum_z > 0.0) || !(sum_s > 0.0) || !(zs > 0.0) || !std::isfinite(zs)) {
        unitStartingPoint(m, n, upper_cols, z, y, s, v, w);
        return true;
    }
    const Real centre_z = 0.5 * zs / sum_s;
    const Real centre_s = 0.5 * zs / sum_z;
    for (size_t j = 0; j < n; ++j) {
        z[j] += centre_z;
        s[j] += centre_s;
    }
    for (const Index j : upper_cols) {
        v[j] += centre_z;
        w[j] += centre_s;
    }
    return true;
}

// The bounded columns' part of a Newton step (#299). With upper slack v and
// its dual w, the step solves
//   A dz = rp,  dz + dv = ru,  A'dy + ds - dw = rd,
//   S dz + Z ds = rc,  W dv + V dw = rw.
// Eliminating ds = (rc - S dz)/Z, dv = ru - dz and dw = (rw - W dv)/V leaves
//   A'dy - (S/Z + W/V) dz = rd - rc/Z + (rw - W ru)/V,
// which the backend's system with z = 1, s = S/Z + W/V and rc = 0 has, so
// every NewtonSolver serves unchanged. Columns without an upper bound pass
// through as they are.
struct UpperBoundStep {
    std::vector<Real> z_eff;
    std::vector<Real> s_eff;
    std::vector<Real> rd_eff;
    std::vector<Real> rc_eff;

    void scaling(std::span<const Index> cols, std::span<const Real> z, std::span<const Real> s,
                 std::span<const Real> v, std::span<const Real> w) {
        z_eff.assign(z.begin(), z.end());
        s_eff.assign(s.begin(), s.end());
        for (const Index j : cols) {
            z_eff[j] = 1.0;
            s_eff[j] = s[j] / z[j] + w[j] / v[j];
        }
    }

    // rd_eff, rc_eff for residuals rd, rc and the bound rows' ru, rw.
    void fold(std::span<const Index> cols, std::span<const Real> z, std::span<const Real> v,
              std::span<const Real> w, std::span<const Real> rd, std::span<const Real> rc,
              std::span<const Real> ru, std::span<const Real> rw) {
        rd_eff.assign(rd.begin(), rd.end());
        rc_eff.assign(rc.begin(), rc.end());
        for (const Index j : cols) {
            rd_eff[j] = rd[j] - rc[j] / z[j] + (rw[j] - w[j] * ru[j]) / v[j];
            rc_eff[j] = 0.0;
        }
    }

    // ds, dv, dw of the bounded columns once the backend has given dz.
    static void recover(std::span<const Index> cols, std::span<const Real> z,
                        std::span<const Real> s, std::span<const Real> v, std::span<const Real> w,
                        std::span<const Real> rc, std::span<const Real> ru,
                        std::span<const Real> rw, std::span<const Real> dz, std::span<Real> ds,
                        std::span<Real> dv, std::span<Real> dw) {
        for (const Index j : cols) {
            ds[j] = (rc[j] - s[j] * dz[j]) / z[j];
            dv[j] = ru[j] - dz[j];
            dw[j] = (rw[j] - w[j] * dv[j]) / v[j];
        }
    }

    bool solve(NewtonSolver& solver, std::span<const Index> cols, std::span<const Real> z,
               std::span<const Real> s, std::span<const Real> v, std::span<const Real> w,
               std::span<const Real> rp, std::span<const Real> rd, std::span<const Real> rc,
               std::span<const Real> ru, std::span<const Real> rw, std::span<Real> dz,
               std::span<Real> dy, std::span<Real> ds, std::span<Real> dv, std::span<Real> dw) {
        if (cols.empty()) {
            return solver.solveNewton(rp, rd, rc, dz, dy, ds);
        }
        fold(cols, z, v, w, rd, rc, ru, rw);
        if (!solver.solveNewton(rp, rd_eff, rc_eff, dz, dy, ds)) {
            return false;
        }
        recover(cols, z, s, v, w, rc, ru, rw, dz, ds, dv, dw);
        return true;
    }
};

inline Real maxStepOn(std::span<const Index> cols, std::span<const Real> x,
                      std::span<const Real> dx, Real fraction, Real alpha) {
    for (const Index j : cols) {
        if (dx[j] < 0.0) {
            alpha = std::min(alpha, -fraction * x[j] / dx[j]);
        }
    }
    return std::clamp(alpha, 0.0, 1.0);
}

// Gondzio's multiple centrality correctors (J. Gondzio, "Multiple centrality
// corrections in a primal-dual method for linear programming", COAP 6, 1996;
// as restated in M. Colombo and J. Gondzio, "Further development of multiple
// centrality correctors for interior point methods", COAP 41, 2008, sec. 2.2).
//
// Given the predictor-corrector direction d with feasible steps a_p, a_d,
// aim at the enlarged steps a~ = min(a + delta, 1) in each space, form the
// trial products v~ = (z + a~_p dz)(s + a~_d ds), and move only the outliers
// into [beta_min, beta_max] * sigma mu (CG08 eq. 7, gamma = 0.1 there):
//   t = beta_min sigma mu - v~  where v~ <= beta_min sigma mu,
//   t = beta_max sigma mu - v~  where v~ >= beta_max sigma mu,  0 otherwise.
// The corrector d_m solves the Newton system for (0, 0, t) with the current
// factorization. In each space short of a full step, d + d_m replaces d when
// that space's step grows by at least a fraction of the increase aimed at;
// correcting goes on, at most k times, while either space takes it. t has no
// lower cap: CG08 eq. 7 states none. The bound pairs (v, w) of #299 are
// complementarity pairs like (z, s) and take part the same way.
struct GondzioCorrectors {
    static constexpr Real kAspiration = 0.1;  // delta, Gondzio 1996
    static constexpr Real kBetaMin = 0.1;     // gamma of CG08's neighbourhood
    static constexpr Real kBetaMax = 10.0;    // 1 / gamma
    static constexpr Real kAcceptFraction = 0.1;

    std::span<const Index> cols;  // bounded columns
    std::span<const Real> z, s, v, w;
    std::span<Real> dz, dy, ds, dv, dw;

    std::vector<Real> zero_m{}, zero_n{}, t_c{}, t_w{};
    std::vector<Real> mz{}, my{}, ms{}, mv{}, mw{};  // corrector
    std::vector<Real> tz{}, ts{}, tv{}, tw{};        // d + d_m

    void steps(std::span<const Real> ddz, std::span<const Real> dds, std::span<const Real> ddv,
               std::span<const Real> ddw, Real& a_p, Real& a_d) const {
        a_p = maxStepToBoundary(z, ddz, 1.0);
        a_d = maxStepToBoundary(s, dds, 1.0);
        if (!cols.empty()) {
            a_p = maxStepOn(cols, v, ddv, 1.0, a_p);
            a_d = maxStepOn(cols, w, ddw, 1.0, a_d);
        }
    }

    static Real target(Real product, Real lo, Real hi) {
        if (product <= lo) {
            return lo - product;
        }
        return product >= hi ? hi - product : 0.0;
    }

    // Correctors accepted into d. solve(rp, rd, rc, ru, rw, dz, dy, ds, dv, dw)
    // is the Newton solve with the current factorization.
    template <class Solve>
    Int correct(Int k_max, Real sigma_mu, const Solve& solve) {
        const auto n = dz.size();
        const auto m = dy.size();
        if (zero_n.size() != n || zero_m.size() != m) {
            zero_m.assign(m, 0.0);
            zero_n.assign(n, 0.0);
            for (auto* vec : {&t_c, &t_w, &mz, &ms, &mv, &mw, &tz, &ts, &tv, &tw}) {
                vec->assign(n, 0.0);
            }
            my.assign(m, 0.0);
        }
        // sigma mu = 0 (sigma clamped to 0) has no neighbourhood to aim at:
        // every target would be -v~, a second affine step, not a centring one.
        if (!(sigma_mu > 0.0)) {
            return 0;
        }
        const Real lo = kBetaMin * sigma_mu;
        const Real hi = kBetaMax * sigma_mu;
        Real a_p = 0.0;
        Real a_d = 0.0;
        steps(dz, ds, dv, dw, a_p, a_d);
        Int used = 0;
        while (used < k_max && (a_p < 1.0 || a_d < 1.0)) {
            const Real aim_p = std::min(a_p + kAspiration, 1.0);
            const Real aim_d = std::min(a_d + kAspiration, 1.0);
            for (std::size_t j = 0; j < n; ++j) {
                t_c[j] = target((z[j] + aim_p * dz[j]) * (s[j] + aim_d * ds[j]), lo, hi);
            }
            for (const Index j : cols) {
                t_w[j] = target((v[j] + aim_p * dv[j]) * (w[j] + aim_d * dw[j]), lo, hi);
            }
            if (!solve(zero_m, zero_n, t_c, zero_n, t_w, mz, my, ms, mv, mw)) {
                break;
            }
            for (std::size_t j = 0; j < n; ++j) {
                tz[j] = dz[j] + mz[j];
                ts[j] = ds[j] + ms[j];
            }
            for (const Index j : cols) {
                tv[j] = dv[j] + mv[j];
                tw[j] = dw[j] + mw[j];
            }
            Real new_p = 0.0;
            Real new_d = 0.0;
            steps(tz, ts, tv, tw, new_p, new_d);
            // Each space takes the corrector on its own, as in CG08 sec. 5,
            // when its step grows by a fraction of the aspiration (sec. 2.2's
            // test; sec. 5's 1.01 a goes with its weighted correctors, not
            // used here). A dz_m = 0 (up to the primal regularization, reg
            // dy_m), dz_m + dv_m = 0 and A' dy_m + ds_m - dw_m = 0, so either
            // half keeps its feasibility equations whatever the other does. A
            // space already at a full step keeps its direction.
            const bool take_p = a_p < 1.0 && new_p >= a_p + kAcceptFraction * (aim_p - a_p);
            const bool take_d = a_d < 1.0 && new_d >= a_d + kAcceptFraction * (aim_d - a_d);
            if (!take_p && !take_d) {
                break;
            }
            if (take_p) {
                std::copy(tz.begin(), tz.end(), dz.begin());
                for (const Index j : cols) {
                    dv[j] = tv[j];
                }
                a_p = new_p;
            }
            if (take_d) {
                for (std::size_t i = 0; i < m; ++i) {
                    dy[i] += my[i];
                }
                std::copy(ts.begin(), ts.end(), ds.begin());
                for (const Index j : cols) {
                    dw[j] = tw[j];
                }
                a_d = new_d;
            }
            ++used;
        }
        return used;
    }
};

// Correctors per iteration: k with (1 + k) solves costing about one
// factorization, at least 1 (the first corrector is always worth its solve),
// capped by BarrierOptions::gondzio_correctors. Gondzio 1996 (sec. 3.3) sets
// it from this ratio of factorization to solve effort; the estimate
// (1 + k) E_s ~ E_f is the one of arXiv:2508.04370 without its refinement
// terms. The cap alone where the backend gives no cost estimate. The caller
// counts once, at the first factorization: a Schur complement that grows
// later does not change it. The homogeneous loop takes one more solve per
// factorization (u), which this count leaves out: there k can be one more
// than the estimate pays for, within the same cap (#335).
Int gondzioCorrectorCount(Int cap, const NewtonSolver::FactorStats& st) {
    if (cap <= 0) {
        return 0;
    }
    if (st.factor_flops <= 0.0 || st.solve_flops <= 0.0) {
        return cap;
    }
    const double k = std::floor(st.factor_flops / st.solve_flops) - 1.0;
    return static_cast<Int>(std::clamp(k, 1.0, static_cast<double>(cap)));
}

// Gondzio's correctors in the homogeneous self-dual loop (#335): those of
// GondzioCorrectors, with the same constants and targets, on the HSD
// model's pairs (z, s), (v, w), and (tau, kappa) and its one step length for every
// variable. A corrector is the HSD direction for the residuals
// complementarity targets t_c, t_w, t_k, eta = 0: its solve reuses the iteration's
// factorization and u, d_m = p_m + dtau_m u. d + d_m is then the Newton
// direction for the same eta and complementarity residuals rc + t_c,
// rw + t_w, rk + t_k, so it keeps the feasibility residual reduction of d, and is
// taken when its step grows by kAcceptFraction of the increase aimed at.
struct HsdGondzioCorrectors {
    std::span<const Index> cols;
    std::span<const Real> z, s, v, w;
    std::vector<Real> t_c{}, mz{}, my{}, ms{}, tz{}, ts{};
    std::vector<Real> t_w{}, mv{}, mw{}, tv{}, tw{};

    // Updates the direction in place using the corrector's solve and the
    // largest step in [0, 1] that keeps all pairs nonnegative.
    template <class Solve, class Step>
    Int correct(Int k_max, Real sigma_mu, Real tau, Real kappa, std::span<Real> dz,
                std::span<Real> dy, std::span<Real> ds, std::span<Real> dv, std::span<Real> dw,
                Real& dtau, Real& dkappa, const Solve& solve, const Step& step) {
        // As in GondzioCorrectors: no neighbourhood to aim at.
        if (!(sigma_mu > 0.0)) {
            return 0;
        }
        const auto n = dz.size();
        const auto m = dy.size();
        if (t_c.size() != n || my.size() != m) {
            for (auto* vec : {&t_c, &mz, &ms, &tz, &ts}) {
                vec->assign(n, 0.0);
            }
            if (!cols.empty()) {
                for (auto* vec : {&t_w, &mv, &mw, &tv, &tw}) {
                    vec->assign(n, 0.0);
                }
            }
            my.assign(m, 0.0);
        }
        const Real lo = GondzioCorrectors::kBetaMin * sigma_mu;
        const Real hi = GondzioCorrectors::kBetaMax * sigma_mu;
        Real a = step(dz, ds, dv, dw, dtau, dkappa);
        Int used = 0;
        while (used < k_max && a < 1.0) {
            const Real aim = std::min(a + GondzioCorrectors::kAspiration, 1.0);
            for (std::size_t j = 0; j < n; ++j) {
                t_c[j] =
                    GondzioCorrectors::target((z[j] + aim * dz[j]) * (s[j] + aim * ds[j]), lo, hi);
            }
            for (const Index j : cols) {
                t_w[j] =
                    GondzioCorrectors::target((v[j] + aim * dv[j]) * (w[j] + aim * dw[j]), lo, hi);
            }
            const Real t_k =
                GondzioCorrectors::target((tau + aim * dtau) * (kappa + aim * dkappa), lo, hi);
            Real dtau_m = 0.0;
            Real dkappa_m = 0.0;
            if (!solve(t_c, t_w, t_k, mz, my, ms, mv, mw, dtau_m, dkappa_m)) {
                break;
            }
            for (std::size_t j = 0; j < n; ++j) {
                tz[j] = dz[j] + mz[j];
                ts[j] = ds[j] + ms[j];
            }
            for (const Index j : cols) {
                tv[j] = dv[j] + mv[j];
                tw[j] = dw[j] + mw[j];
            }
            const Real ttau = dtau + dtau_m;
            const Real tkappa = dkappa + dkappa_m;
            const Real new_a = step(tz, ts, tv, tw, ttau, tkappa);
            if (!(new_a >= a + GondzioCorrectors::kAcceptFraction * (aim - a))) {
                break;
            }
            std::copy(tz.begin(), tz.end(), dz.begin());
            std::copy(ts.begin(), ts.end(), ds.begin());
            for (const Index j : cols) {
                dv[j] = tv[j];
                dw[j] = tw[j];
            }
            for (std::size_t i = 0; i < m; ++i) {
                dy[i] += my[i];
            }
            dtau = ttau;
            dkappa = tkappa;
            a = new_a;
            ++used;
        }
        return used;
    }
};

// A run that stops short of primal_dual_tol (stall, iteration limit, failed
// factorization) still hands its best iterate on when every measure is within
// this tolerance. Such a point is only ever used as a crossover start, which
// proves optimality by simplex, so it need not meet primal_dual_tol itself.
// Its gap measure is mu / (1 + |pobj|), not the stop's relative gap (#253).
constexpr Real kNearOptimalTol = 1e-6;

// The floor of recenterSplitPairs() in runMehrotraIpm. On pilot-ja after the
// aggregator 1 still stalls, and 10, 100 and 1000 all converge (#865).
constexpr Real kSplitPairFloor = 10.0;

// `split_pairs` are the halves of the split free columns: see
// recenterSplitPairs().
BarrierIpmOutcome runMehrotraIpm(NewtonSolver& solver, const SparseMatrix& A,
                                 std::span<const Real> b, std::span<const Real> c,
                                 std::span<const Real> u,
                                 std::span<const std::pair<Index, Index>> split_pairs,
                                 const BarrierOptions& opts, Real obj_offset,
                                 Real dualized_obj_sign, std::vector<Real>& z, std::vector<Real>& y,
                                 std::vector<Real>& s, Int& iters, Int& corrections) {
    const Index m = A.numRows();
    const Index n = A.numCols();
    const Real reg = std::max(opts.regularization, 1e-12);
    corrections = 0;

    // Columns with an upper bound (#299); empty unless implicit_upper_bounds,
    // and then the loop below is the plain standard-form one.
    std::vector<Index> upper_cols;
    for (Index j = 0; j < n; ++j) {
        if (isFinite(u[j])) {
            upper_cols.push_back(j);
        }
    }
    const bool bounded = !upper_cols.empty();
    const Index n_compl = n + static_cast<Index>(upper_cols.size());
    std::vector<Real> v;  // upper slack u - z
    std::vector<Real> w;  // dual of z <= u
    std::vector<Real> ru(static_cast<size_t>(n), 0.0);
    std::vector<Real> rw(static_cast<size_t>(n), 0.0);
    std::vector<Real> dv(static_cast<size_t>(n), 0.0);
    std::vector<Real> dw(static_cast<size_t>(n), 0.0);
    std::vector<Real> dv_aff(static_cast<size_t>(n), 0.0);
    std::vector<Real> dw_aff(static_cast<size_t>(n), 0.0);
    UpperBoundStep ub_step;

    std::vector<Real> az(static_cast<size_t>(m));
    std::vector<Real> at_y(static_cast<size_t>(n));
    std::vector<Real> rp(static_cast<size_t>(m));
    std::vector<Real> rd(static_cast<size_t>(n));
    std::vector<Real> rc(static_cast<size_t>(n));

    std::vector<Real> dz(static_cast<size_t>(n));
    std::vector<Real> dy(static_cast<size_t>(m));
    std::vector<Real> ds(static_cast<size_t>(n));
    std::vector<Real> dz_aff(static_cast<size_t>(n));
    std::vector<Real> dy_aff(static_cast<size_t>(m));
    std::vector<Real> ds_aff(static_cast<size_t>(n));

    // The time limit (#275) and the caller's stop flag: the backend's
    // factorize() fails once either is reached. A stop ends as Failed, which
    // solve() reads as a stop (IterLimit), a passed time as TimeLimit.
    const Deadline& deadline = solver.deadline();
    auto interrupted = [&] {
        return deadline.stopped() ? BarrierIpmOutcome::Failed : BarrierIpmOutcome::TimeLimit;
    };
    if (!mehrotraStartingPoint(solver, opts.initial_point == BarrierInitialPoint::Hipo, b, c, u,
                               upper_cols, reg, z, y, s, v, w)) {
        iters = 0;
        return deadline.passed() ? interrupted() : BarrierIpmOutcome::Failed;
    }
    // After the starting point, which sizes v and w.
    GondzioCorrectors gondzio{upper_cols, z, s, v, w, dz, dy, ds, dv, dw};
    Int gondzio_k = -1;  // set once the backend has factorized

    // The caller reads s as the reduced cost c - A'y, which is s - w on a
    // bounded column (negative at an upper bound).
    auto reducedCosts = [&](std::vector<Real>& s_out, const std::vector<Real>& w_in) {
        for (const Index j : upper_cols) {
            s_out[j] -= w_in[j];
        }
    };

    // Best iterate seen, by the largest of the three termination measures.
    Real best_err = std::numeric_limits<Real>::infinity();
    std::vector<Real> best_z;
    std::vector<Real> best_y;
    std::vector<Real> best_s;
    std::vector<Real> best_w;
    auto stopShort = [&](Int iter) {
        iters = iter;
        if (best_err > kNearOptimalTol) {
            return BarrierIpmOutcome::Failed;
        }
        z = std::move(best_z);
        y = std::move(best_y);
        s = std::move(best_s);
        reducedCosts(s, best_w);
        return BarrierIpmOutcome::NearOptimal;
    };

    // Stall detection: the smallest of each measure so far.
    Real low_gap = 1e30;
    Real low_pinf = 1e30;
    Real low_dinf = 1e30;
    Int stall_count = 0;
    constexpr Int max_stall = 10;
    Index schur_order_shown = -1;
    Index schur_dropped_shown = -1;

    Real b_norm = infNorm(b);
    for (const Index j : upper_cols) {
        b_norm = std::max(b_norm, std::abs(u[j]));
    }
    const Real inv_b = 1.0 / (1.0 + b_norm);
    const Real inv_c = 1.0 / (1.0 + infNorm(c));

    for (Int iter = 0; iter < opts.max_iter; ++iter) {
        if (opts.stop_flag != nullptr && opts.stop_flag->load(std::memory_order_relaxed)) {
            iters = iter;
            return BarrierIpmOutcome::Failed;
        }

        // Residuals.
        std::fill(az.begin(), az.end(), 0.0);
        std::fill(at_y.begin(), at_y.end(), 0.0);
        A.multiply(z, az);
        A.multiplyTranspose(y, at_y);

        for (Index i = 0; i < m; ++i) {
            rp[i] = b[i] - az[i];
        }
        for (Index j = 0; j < n; ++j) {
            rd[j] = c[j] - at_y[j] - s[j];
        }
        Real zs_sum = dot(z, s);
        Real ru_norm = 0.0;
        for (const Index j : upper_cols) {
            rd[j] += w[j];
            ru[j] = u[j] - z[j] - v[j];
            ru_norm = std::max(ru_norm, std::abs(ru[j]));
            zs_sum += v[j] * w[j];
        }

        Real mu = zs_sum / std::max<Index>(n_compl, 1);
        Real pinf = std::max(infNorm(rp), ru_norm) * inv_b;
        Real dinf = infNorm(rd) * inv_c;
        // Relative duality gap: z's (bound pairs included) is the gap of a
        // feasible pair, not mu = z's / n, which would stop n times early
        // (#253).
        const Real pobj = obj_offset + dot(c, z);
        Real gap = std::abs(zs_sum) / (1.0 + std::abs(pobj));

        if (opts.verbose) {
            const bool dualized = dualized_obj_sign != 0.0;
            const Real reported_obj =
                dualized ? dualized_obj_sign * (obj_offset + dot(b, y)) : pobj;
            std::printf("IPM %4d  pobj=% .10e  pinf=% .2e  dinf=% .2e  gap=% .2e  mu=% .2e\n", iter,
                        reported_obj, dualized ? dinf : pinf, dualized ? pinf : dinf, gap, mu);
        }

        if (pinf < opts.primal_dual_tol && dinf < opts.primal_dual_tol &&
            gap < opts.primal_dual_tol) {
            iters = iter;
            reducedCosts(s, w);
            return BarrierIpmOutcome::Optimal;
        }

        // The crossover hand-off keeps mu / (1 + |pobj|), the scale
        // kNearOptimalTol was set on: crossover proves optimality itself.
        const Real gap_mu = gap / static_cast<Real>(std::max<Index>(n_compl, 1));
        const Real err = std::max({pinf, dinf, gap_mu});
        if (err < best_err) {
            best_err = err;
            best_z = z;
            best_y = y;
            best_s = s;
            if (bounded) {
                best_w = w;
            }
        }

        // Stall detection: an iteration stalls when none of the three
        // measures gets 0.1% below its smallest value so far. The relative
        // gap alone is not progress: early on |pobj| can fall faster than
        // z's, so the gap rises while mu and pinf fall a thousandfold
        // (pilot87, #369). Against the smallest value, not the previous
        // one, a measure that bounces does not reset the count. A measure
        // already within tolerance does not count: at rounding level it
        // wobbles by more than 0.1%.
        const Real tol = opts.primal_dual_tol;
        auto improved = [tol](Real now, Real& low) {
            const bool better = low > tol && now < low * 0.999;
            low = std::min(low, now);
            return better;
        };
        // Each measure is updated, so no short-circuit.
        const bool gap_better = improved(gap, low_gap);
        const bool pinf_better = improved(pinf, low_pinf);
        const bool dinf_better = improved(dinf, low_dinf);
        if (!(gap_better || pinf_better || dinf_better)) {
            ++stall_count;
            if (stall_count >= max_stall) {
                return stopShort(iter);
            }
        } else {
            stall_count = 0;
        }

        // After the stopping test, so an iterate that converged on the last
        // step is still reported optimal.
        if (deadline.passed()) {
            iters = iter;
            return interrupted();
        }

        // Factorize.
        if (bounded) {
            ub_step.scaling(upper_cols, z, s, v, w);
        }
        const std::span<const Real> z_fac = bounded ? ub_step.z_eff : z;
        const std::span<const Real> s_fac = bounded ? ub_step.s_eff : s;
        if (!solver.factorize(z_fac, s_fac, reg)) {
            // Retry with boosted regularization, unless out of time.
            if (deadline.passed() || !solver.factorize(z_fac, s_fac, reg * 100.0)) {
                if (deadline.passed()) {
                    iters = iter;
                    return interrupted();
                }
                return stopShort(iter);
            }
        }
        if (gondzio_k < 0) {
            gondzio_k = gondzioCorrectorCount(opts.gondzio_correctors, solver.factorStats());
        }
        // One Newton solve for a right-hand side (rp, rd, rc, ru, rw).
        auto newtonFor = [&](std::span<const Real> rp_in, std::span<const Real> rd_in,
                             std::span<const Real> rc_in, std::span<const Real> ru_in,
                             std::span<const Real> rw_in, std::span<Real> dz_out,
                             std::span<Real> dy_out, std::span<Real> ds_out, std::span<Real> dv_out,
                             std::span<Real> dw_out) {
            return ub_step.solve(solver, upper_cols, z, s, v, w, rp_in, rd_in, rc_in, ru_in, rw_in,
                                 dz_out, dy_out, ds_out, dv_out, dw_out);
        };
        // A direction that is not finite is a failed solve too: the augmented
        // backend boosts every pivot and reports no breakdown of its own, so
        // this is where one shows (#140), as hsdDirection() checks it.
        auto newton = [&](std::span<Real> dz_out, std::span<Real> dy_out, std::span<Real> ds_out,
                          std::span<Real> dv_out, std::span<Real> dw_out) {
            return newtonFor(rp, rd, rc, ru, rw, dz_out, dy_out, ds_out, dv_out, dw_out) &&
                   std::ranges::all_of(dz_out, isFinite) && std::ranges::all_of(dy_out, isFinite) &&
                   std::ranges::all_of(ds_out, isFinite);
        };
        if (opts.verbose) {
            // The dense-column Schur complement of the sparse NE backend
            // (#314), printed when it changes: it grows with shifted pivots.
            const auto st = solver.factorStats();
            if (st.dense_cols > 0 &&
                (st.schur_order != schur_order_shown || st.schur_dropped != schur_dropped_shown)) {
                std::printf("  NE Schur: order=%d (dense_cols=%d) dropped=%d\n", st.schur_order,
                            st.dense_cols, st.schur_dropped);
                schur_order_shown = st.schur_order;
                schur_dropped_shown = st.schur_dropped;
            }
        }

        // Affine direction (predictor).
        for (Index j = 0; j < n; ++j) {
            rc[j] = -z[j] * s[j];
        }
        for (const Index j : upper_cols) {
            rw[j] = -v[j] * w[j];
        }
        if (!newton(dz_aff, dy_aff, ds_aff, dv_aff, dw_aff)) {
            return stopShort(iter);
        }

        Real alpha_aff_p = maxStepToBoundary(z, dz_aff, 1.0);
        Real alpha_aff_d = maxStepToBoundary(s, ds_aff, 1.0);
        if (bounded) {
            alpha_aff_p = maxStepOn(upper_cols, v, dv_aff, 1.0, alpha_aff_p);
            alpha_aff_d = maxStepOn(upper_cols, w, dw_aff, 1.0, alpha_aff_d);
        }

        Real mu_aff = 0.0;
        for (Index j = 0; j < n; ++j) {
            mu_aff += (z[j] + alpha_aff_p * dz_aff[j]) * (s[j] + alpha_aff_d * ds_aff[j]);
        }
        for (const Index j : upper_cols) {
            mu_aff += (v[j] + alpha_aff_p * dv_aff[j]) * (w[j] + alpha_aff_d * dw_aff[j]);
        }
        mu_aff /= std::max<Index>(n_compl, 1);

        Real sigma = std::pow(std::max(mu_aff, 0.0) / std::max(mu, 1e-30), 3.0);
        sigma = std::clamp(sigma, 0.0, 1.0);

        // Corrector direction.
        for (Index j = 0; j < n; ++j) {
            rc[j] = sigma * mu - z[j] * s[j] - dz_aff[j] * ds_aff[j];
        }
        for (const Index j : upper_cols) {
            rw[j] = sigma * mu - v[j] * w[j] - dv_aff[j] * dw_aff[j];
        }
        if (!newton(dz, dy, ds, dv, dw)) {
            return stopShort(iter);
        }

        if (gondzio_k > 0) {
            const Int used = gondzio.correct(gondzio_k, sigma * mu, newtonFor);
            corrections += used;
            if (opts.verbose) {
                std::printf("        gondzio correctors: %d of %d\n", used, gondzio_k);
            }
        }

        // Step to boundary.
        Real alpha_p = maxStepToBoundary(z, dz, opts.step_fraction);
        Real alpha_d = maxStepToBoundary(s, ds, opts.step_fraction);
        if (bounded) {
            alpha_p = maxStepOn(upper_cols, v, dv, opts.step_fraction, alpha_p);
            alpha_d = maxStepOn(upper_cols, w, dw, opts.step_fraction, alpha_d);
        }

        if (opts.verbose) {
            Real dz_norm = infNorm(std::span<const Real>(dz.data(), static_cast<size_t>(n)));
            Real dy_norm = infNorm(std::span<const Real>(dy.data(), static_cast<size_t>(m)));
            Real ds_norm = infNorm(std::span<const Real>(ds.data(), static_cast<size_t>(n)));
            std::printf(
                "        alpha_p=%.4e alpha_d=%.4e |dz|=%.2e |dy|=%.2e |ds|=%.2e sigma=%.4e\n",
                alpha_p, alpha_d, dz_norm, dy_norm, ds_norm, sigma);
        }

        for (Index j = 0; j < n; ++j) {
            z[j] += alpha_p * dz[j];
            s[j] += alpha_d * ds[j];
            z[j] = std::max(z[j], 1e-12);
            s[j] = std::max(s[j], 1e-12);
        }
        recenterSplitPairs(split_pairs, kSplitPairFloor, z);
        for (const Index j : upper_cols) {
            v[j] = std::max(v[j] + alpha_p * dv[j], 1e-12);
            w[j] = std::max(w[j] + alpha_d * dw[j], 1e-12);
        }
        for (Index i = 0; i < m; ++i) {
            y[i] += alpha_d * dy[i];
        }
    }

    return stopShort(opts.max_iter);
}

// Mehrotra's predictor-corrector on the homogeneous self-dual model of the
// standard form min c'x, A x = b, x >= 0 (#292, #370): Y. Xu, P.-F. Hung and
// Y. Ye, "A simplified homogeneous and self-dual linear programming
// algorithm and its implementation", Annals of OR 62, 1996; E. D. Andersen
// and K. D. Andersen, "The MOSEK interior point optimizer for linear
// programming", 2000, sec. 2-3. With tau, kappa >= 0 the model is
//   A z - b tau = 0,  A'y + s - c tau = 0,  -c'z + b'y - kappa = 0,
//   z's = 0,  tau kappa = 0,
// and x = z / tau, (y, s) / tau solve the LP when tau > 0. Its Newton system,
// with eta = 1 - sigma and rp = b tau - A z, rd = c tau - A'y - s,
// rg = kappa + c'z - b'y, is
//   A dz - b dtau = eta rp,  A'dy + ds - c dtau = eta rd,
//   -c'dz + b'dy - dkappa = eta rg,  S dz + Z ds = rc,  kappa dtau + tau dkappa = rk.
// The backend's system (A dz = rp, A'dy + ds = rd, S dz + Z ds = rc) solves it
// twice per direction: once for (b, c, 0), giving u, after each
// factorization, and once for (eta rp, eta rd, rc), giving p. Then
// d = p + dtau u, dkappa = (rk - kappa dtau) / tau, and the gap row gives
//   dtau = (eta rg + c'p_z - b'p_y + rk / tau) / (b'u_y - c'u_z + kappa / tau),
// whose denominator is positive for an exact solve: from A u_z = b, A'u_y + u_s = c and
// S u_z + Z u_s = 0, b'u_y - c'u_z = -u_z'u_s = u_z' S Z^-1 u_z. One step
// length for every variable, as in the paper. Gondzio's correctors follow
// Mehrotra's when opts.gondzio_correctors > 0 (HsdGondzioCorrectors, #335).
// For finite bounds (#443), apply Andersen's model (MOSEK TR-1-2009,
// equations (3) and (6), https://docs.mosek.com/whitepapers/homolo.pdf)
// to the equalities z_j + v_j = u_j with dual multipliers -w_j:
//   z_j + v_j - u_j tau = 0,  A'y + s - w - c tau = 0,
//   -c'z + b'y - u'w - kappa = 0,  v'w = 0.
// The two Newton solves then use bound-row RHS u and eta (u tau - z - v),
// respectively. UpperBoundStep eliminates both bound variables from the
// backend's system, so it still factors only the original standard form.
// The gap row adds u'p_w to the numerator and -u'u_w to the denominator;
// the energy bound also gains u_v' W V^-1 u_v.
BarrierIpmOutcome runHsdIpm(NewtonSolver& solver, const SparseMatrix& A, std::span<const Real> b,
                            std::span<const Real> c, std::span<const Real> u,
                            const BarrierOptions& opts, Real obj_offset, Real dualized_obj_sign,
                            std::vector<Real>& z, std::vector<Real>& y, std::vector<Real>& s,
                            Int& iters, Int& corrections) {
    const Index m = A.numRows();
    const Index n = A.numCols();
    const auto mm = static_cast<size_t>(m);
    const auto nn = static_cast<size_t>(n);
    const Real reg = std::max(opts.regularization, 1e-12);

    std::vector<Real> az(mm);
    std::vector<Real> at_y(nn);
    std::vector<Real> rp(mm);
    std::vector<Real> rd(nn);
    std::vector<Real> rc(nn);
    std::vector<Real> rp_eta(mm);
    std::vector<Real> rd_eta(nn);
    const std::vector<Real> zero_n(nn, 0.0);
    // The unit-tau solve (u_z, u_y, ...) and the residual solve (p_z, p_y, ...).
    std::vector<Real> uz(nn);
    std::vector<Real> uy(mm);
    std::vector<Real> us(nn);
    std::vector<Real> pz(nn);
    std::vector<Real> py(mm);
    std::vector<Real> ps(nn);
    std::vector<Real> dz(nn);
    std::vector<Real> dy(mm);
    std::vector<Real> ds(nn);
    std::vector<Real> dz_aff(nn);
    std::vector<Real> dy_aff(mm);
    std::vector<Real> ds_aff(nn);

    std::vector<Index> upper_cols;
    Real bound_rhs_norm = 0.0;
    for (Index j = 0; j < n; ++j) {
        if (isFinite(u[j])) {
            upper_cols.push_back(j);
            bound_rhs_norm = std::max(bound_rhs_norm, std::abs(u[j]));
        }
    }
    const bool bounded = !upper_cols.empty();
    const auto nb = bounded ? nn : 0;
    std::vector<Real> v(nb, 1.0);
    std::vector<Real> w(nb, 1.0);
    std::vector<Real> ru(nb);
    std::vector<Real> rw(nb);
    std::vector<Real> ru_eta(nb);
    std::vector<Real> uv(nb);
    std::vector<Real> uw(nb);
    std::vector<Real> pv(nb);
    std::vector<Real> pw(nb);
    std::vector<Real> dv(nb);
    std::vector<Real> dw(nb);
    std::vector<Real> dv_aff(nb);
    std::vector<Real> dw_aff(nb);
    UpperBoundStep ub_step;
    auto boundDot = [&](std::span<const Real> dual) {
        Real result = 0.0;
        for (const Index j : upper_cols) {
            result += u[j] * dual[j];
        }
        return result;
    };
    auto reducedCosts = [&](std::vector<Real>& out, Real t) {
        for (const Index j : upper_cols) {
            out[j] -= w[j] / t;
        }
    };

    // The time limit and the stop flag, as in runMehrotraIpm.
    const Deadline& deadline = solver.deadline();
    auto interrupted = [&] {
        return deadline.stopped() ? BarrierIpmOutcome::Failed : BarrierIpmOutcome::TimeLimit;
    };

    z.assign(nn, 1.0);
    s.assign(nn, 1.0);
    y.assign(mm, 0.0);
    Real tau = 1.0;
    Real kappa = 1.0;
    // The product of the rescalings applied so far (see the end of the loop).
    Real scale_total = 1.0;
    HsdGondzioCorrectors gondzio{upper_cols, z, s, v, w};
    Int gondzio_k = -1;  // set once the backend has factorized

    // out = in / t, the LP point of a homogeneous iterate.
    auto unscale = [](std::vector<Real>& out, std::span<const Real> in, Real t) {
        out.assign(in.begin(), in.end());
        for (Real& v : out) {
            v /= t;
        }
    };

    // Best iterate seen, by the largest of the three measures; the gap
    // measure is mu / (1 + |pobj|) of the LP point, kNearOptimalTol's scale.
    Real best_err = std::numeric_limits<Real>::infinity();
    std::vector<Real> best_z;
    std::vector<Real> best_y;
    std::vector<Real> best_s;
    auto stopShort = [&](Int iter) {
        iters = iter;
        if (best_err > kNearOptimalTol) {
            return BarrierIpmOutcome::Failed;
        }
        z = std::move(best_z);
        y = std::move(best_y);
        s = std::move(best_s);
        return BarrierIpmOutcome::NearOptimal;
    };

    // Stall detection: an iteration stalls when none of mu, pinf and dinf
    // gets 0.1% below its smallest value so far; pinf and dinf count only
    // above tolerance. mu, not the relative gap, which can rise early on
    // a converging run (pilot87, #369).
    Real low_mu = std::numeric_limits<Real>::infinity();
    Real low_pinf = std::numeric_limits<Real>::infinity();
    Real low_dinf = std::numeric_limits<Real>::infinity();
    Int stall_count = 0;
    constexpr Int max_stall = 10;

    const Real inv_b = 1.0 / (1.0 + std::max(infNorm(b), bound_rhs_norm));
    const Real inv_c = 1.0 / (1.0 + infNorm(c));
    const Real lp_pairs = static_cast<Real>(n) + static_cast<Real>(upper_cols.size());
    const Real n_compl = lp_pairs + 1.0;

    for (Int iter = 0; iter < opts.max_iter; ++iter) {
        if (opts.stop_flag != nullptr && opts.stop_flag->load(std::memory_order_relaxed)) {
            iters = iter;
            return BarrierIpmOutcome::Failed;
        }

        // Residuals of the homogeneous model.
        std::fill(az.begin(), az.end(), 0.0);
        std::fill(at_y.begin(), at_y.end(), 0.0);
        A.multiply(z, az);
        A.multiplyTranspose(y, at_y);
        for (Index i = 0; i < m; ++i) {
            rp[i] = b[i] * tau - az[i];
        }
        for (Index j = 0; j < n; ++j) {
            rd[j] = c[j] * tau - at_y[j] - s[j];
        }
        Real zs = dot(z, s);
        Real upper_res = 0.0;
        Real upper_ray_res = 0.0;
        for (const Index j : upper_cols) {
            // The Farkas check sees the original columns of the explicit
            // row model, A'y - w. Its added columns have dual activity -w <= 0.
            at_y[j] -= w[j];
            rd[j] += w[j];
            const Real activity = z[j] + v[j];
            ru[j] = u[j] * tau - activity;
            upper_res = std::max(upper_res, isFinite(ru[j]) ? std::abs(ru[j]) : kInf);
            // At tau = 0 the upper rows require z_j + v_j = 0.
            upper_ray_res = std::max(upper_ray_res, isFinite(activity) ? activity : kInf);
            zs += v[j] * w[j];
        }
        const Real ctz = dot(c, z);
        const Real bty = dot(b, y) - boundDot(w);
        const Real rg = kappa + ctz - bty;
        const Real mu = (zs + tau * kappa) / n_compl;

        // The measures of the LP point (z, y, s) / tau, scaled as in
        // runMehrotraIpm (#253). The gap is its complementarity x's, not
        // |pobj - dobj|: (c'z - b'y) tau = z's - y'rp + z'rd, and on a run
        // whose tau ends small the residual terms can cancel z's, so the
        // objectives agree while x's is far above tolerance (pilot87).
        const Real pinf = std::max(infNorm(rp), upper_res) / tau * inv_b;
        const Real dinf = infNorm(rd) / tau * inv_c;
        const Real pobj = obj_offset + ctz / tau;
        const Real gap = zs / (tau * tau) / (1.0 + std::abs(pobj));

        if (opts.verbose) {
            const bool dualized = dualized_obj_sign != 0.0;
            const Real reported_obj =
                dualized ? dualized_obj_sign * (obj_offset + bty / tau) : pobj;
            std::printf(
                "HSD %4d  pobj=% .10e  pinf=% .2e  dinf=% .2e  gap=% .2e  mu=% .2e  tau=% .2e  "
                "kappa=% .2e\n",
                iter, reported_obj, dualized ? dinf : pinf, dualized ? pinf : dinf, gap, mu, tau,
                kappa);
        }

        if (pinf < opts.primal_dual_tol && dinf < opts.primal_dual_tol &&
            gap < opts.primal_dual_tol) {
            iters = iter;
            for (std::vector<Real>* values : {&z, &y, &s}) {
                for (Real& e : *values) {
                    e /= tau;
                }
            }
            reducedCosts(s, tau);
            return BarrierIpmOutcome::Optimal;
        }

        // Infeasibility (#371). With tau -> 0 against kappa, c'z - b'y =
        // -kappa < 0 and (z, y, s) tends to a ray of A z = 0, A'y + s = 0.
        // mu of the iterate scaled to max(tau, kappa) = 1, against the
        // start's mu of 1 (z = s = 1, tau = kappa = 1).
        const Real big = std::max(tau, kappa);
        const Real mu_rel = mu / (big * big);
        if (const auto cert =
                hsdInfeasibility(b, c, az, at_y, tau, kappa, mu_rel, ctz, bty, opts.primal_dual_tol,
                                 opts.verbose, bound_rhs_norm, upper_ray_res);
            cert != BarrierIpmOutcome::Failed) {
            iters = iter;
            if (opts.verbose) {
                std::printf(
                    "HSD: %s infeasible at tau=%.2e kappa=%.2e (primal obj=% .3e "
                    "dual obj=% .3e)\n",
                    cert == BarrierIpmOutcome::PrimalInfeasible ? "primal" : "dual", tau, kappa,
                    ctz, bty);
            }
            return cert;
        }

        const Real gap_mu = gap / std::max(lp_pairs, 1.0);
        const Real err = std::max({pinf, dinf, gap_mu});
        if (err < best_err) {
            best_err = err;
            unscale(best_z, z, tau);
            unscale(best_y, y, tau);
            unscale(best_s, s, tau);
            reducedCosts(best_s, tau);
        }

        const Real tol = opts.primal_dual_tol;
        auto improved = [](Real now, Real& low, Real floor) {
            const bool better = low > floor && now < low * 0.999;
            low = std::min(low, now);
            return better;
        };
        // Each measure is updated, so no short-circuit. mu is that of the
        // homogeneous iterate before any rescaling (below), which falls
        // steadily; mu / tau^2, the LP point's, rises for many iterations
        // on a run whose tau falls (fffff800).
        const bool mu_better = improved(mu / (scale_total * scale_total), low_mu, 0.0);
        const bool pinf_better = improved(pinf, low_pinf, tol);
        const bool dinf_better = improved(dinf, low_dinf, tol);
        if (!(mu_better || pinf_better || dinf_better)) {
            if (++stall_count >= max_stall) {
                return stopShort(iter);
            }
        } else {
            stall_count = 0;
        }

        if (deadline.passed()) {
            iters = iter;
            return interrupted();
        }

        if (bounded) {
            ub_step.scaling(upper_cols, z, s, v, w);
        }
        const std::span<const Real> z_fac = bounded ? ub_step.z_eff : z;
        const std::span<const Real> s_fac = bounded ? ub_step.s_eff : s;
        if (!solver.factorize(z_fac, s_fac, reg)) {
            // Retry with boosted regularization, unless out of time.
            if (deadline.passed() || !solver.factorize(z_fac, s_fac, reg * 100.0)) {
                if (deadline.passed()) {
                    iters = iter;
                    return interrupted();
                }
                return stopShort(iter);
            }
        }
        if (gondzio_k < 0) {
            gondzio_k = gondzioCorrectorCount(opts.gondzio_correctors, solver.factorStats());
        }
        if (!ub_step.solve(solver, upper_cols, z, s, v, w, b, c, zero_n, u, zero_n, uz, uy, us, uv,
                           uw)) {
            return stopShort(iter);
        }
        // b'u_y - c'u_z as computed keeps the gap row exact for the computed
        // direction (well above q on fffff800); q bounds it below (blend's
        // last step on the dense backend went below zero).
        Real bound_energy = 0.0;
        for (const Index j : upper_cols) {
            bound_energy += w[j] * uv[j] * uv[j] / v[j];
        }
        const Real denom =
            hsdGapDenominator(b, c, uz, uy, z, s, tau, kappa, boundDot(uw), bound_energy);
        if (!(denom > 0.0) || !std::isfinite(denom)) {
            return stopShort(iter);
        }

        auto direction = [&](Real eta, std::span<const Real> rc_in, std::span<const Real> rw_in,
                             Real rk, std::span<Real> dz_out, std::span<Real> dy_out,
                             std::span<Real> ds_out, std::span<Real> dv_out, std::span<Real> dw_out,
                             Real& dtau, Real& dkappa) {
            for (Index i = 0; i < m; ++i) {
                rp_eta[i] = eta * rp[i];
            }
            for (Index j = 0; j < n; ++j) {
                rd_eta[j] = eta * rd[j];
            }
            for (const Index j : upper_cols) {
                ru_eta[j] = eta * ru[j];
            }
            if (!ub_step.solve(solver, upper_cols, z, s, v, w, rp_eta, rd_eta, rc_in, ru_eta, rw_in,
                               pz, py, ps, pv, pw) ||
                !hsdDirection(b, c, pz, py, ps, uz, uy, us, tau, kappa, denom, eta * rg, rk, dz_out,
                              dy_out, ds_out, dtau, dkappa, boundDot(pw))) {
                return false;
            }
            for (const Index j : upper_cols) {
                dv_out[j] = pv[j] + dtau * uv[j];
                dw_out[j] = pw[j] + dtau * uw[j];
                if (!isFinite(dv_out[j]) || !isFinite(dw_out[j])) {
                    return false;
                }
            }
            return true;
        };
        // The largest step that stays inside all three kinds of pairs.
        auto stepFor = [&](std::span<const Real> dz_in, std::span<const Real> ds_in,
                           std::span<const Real> dv_in, std::span<const Real> dw_in, Real dt,
                           Real dk, Real fraction) {
            Real alpha = std::min(maxStepToBoundary(z, dz_in, fraction),
                                  maxStepToBoundary(s, ds_in, fraction));
            alpha = maxStepOn(upper_cols, v, dv_in, fraction, alpha);
            alpha = maxStepOn(upper_cols, w, dw_in, fraction, alpha);
            if (dt < 0.0) {
                alpha = std::min(alpha, -fraction * tau / dt);
            }
            if (dk < 0.0) {
                alpha = std::min(alpha, -fraction * kappa / dk);
            }
            return std::clamp(alpha, 0.0, 1.0);
        };

        // Affine direction (predictor): eta = 1, sigma = 0.
        for (Index j = 0; j < n; ++j) {
            rc[j] = -z[j] * s[j];
        }
        for (const Index j : upper_cols) {
            rw[j] = -v[j] * w[j];
        }
        Real dtau_aff = 0.0;
        Real dkappa_aff = 0.0;
        if (!direction(1.0, rc, rw, -tau * kappa, dz_aff, dy_aff, ds_aff, dv_aff, dw_aff, dtau_aff,
                       dkappa_aff)) {
            return stopShort(iter);
        }
        const Real alpha_aff = stepFor(dz_aff, ds_aff, dv_aff, dw_aff, dtau_aff, dkappa_aff, 1.0);
        Real mu_aff = (tau + alpha_aff * dtau_aff) * (kappa + alpha_aff * dkappa_aff);
        for (Index j = 0; j < n; ++j) {
            mu_aff += (z[j] + alpha_aff * dz_aff[j]) * (s[j] + alpha_aff * ds_aff[j]);
        }
        for (const Index j : upper_cols) {
            mu_aff += (v[j] + alpha_aff * dv_aff[j]) * (w[j] + alpha_aff * dw_aff[j]);
        }
        mu_aff /= n_compl;
        const Real sigma =
            std::clamp(std::pow(std::max(mu_aff, 0.0) / std::max(mu, 1e-30), 3.0), 0.0, 1.0);

        // Corrector, with the affine second-order terms.
        for (Index j = 0; j < n; ++j) {
            rc[j] = sigma * mu - z[j] * s[j] - dz_aff[j] * ds_aff[j];
        }
        for (const Index j : upper_cols) {
            rw[j] = sigma * mu - v[j] * w[j] - dv_aff[j] * dw_aff[j];
        }
        const Real rk = sigma * mu - tau * kappa - dtau_aff * dkappa_aff;
        Real dtau = 0.0;
        Real dkappa = 0.0;
        if (!direction(1.0 - sigma, rc, rw, rk, dz, dy, ds, dv, dw, dtau, dkappa)) {
            return stopShort(iter);
        }
        if (gondzio_k > 0) {
            auto corrector = [&](std::span<const Real> t_c, std::span<const Real> t_w, Real t_k,
                                 std::span<Real> mz, std::span<Real> my, std::span<Real> ms,
                                 std::span<Real> mv, std::span<Real> mw, Real& dtau_m,
                                 Real& dkappa_m) {
                return direction(0.0, t_c, t_w, t_k, mz, my, ms, mv, mw, dtau_m, dkappa_m);
            };
            auto fullStep = [&](std::span<const Real> dz_in, std::span<const Real> ds_in,
                                std::span<const Real> dv_in, std::span<const Real> dw_in, Real dt,
                                Real dk) {
                return stepFor(dz_in, ds_in, dv_in, dw_in, dt, dk, 1.0);
            };
            const Int used = gondzio.correct(gondzio_k, sigma * mu, tau, kappa, dz, dy, ds, dv, dw,
                                             dtau, dkappa, corrector, fullStep);
            corrections += used;
            if (opts.verbose) {
                std::printf("        gondzio correctors: %d of %d\n", used, gondzio_k);
            }
        }
        const Real alpha = stepFor(dz, ds, dv, dw, dtau, dkappa, opts.step_fraction);

        if (opts.verbose) {
            std::printf(
                "        alpha=%.4e |dz|=%.2e |dy|=%.2e |ds|=%.2e dtau=% .2e dkappa=% .2e "
                "sigma=%.4e\n",
                alpha, infNorm(dz), infNorm(dy), infNorm(ds), dtau, dkappa, sigma);
        }

        for (Index j = 0; j < n; ++j) {
            z[j] = std::max(z[j] + alpha * dz[j], 1e-12);
            s[j] = std::max(s[j] + alpha * ds[j], 1e-12);
        }
        for (Index i = 0; i < m; ++i) {
            y[i] += alpha * dy[i];
        }
        tau = std::max(tau + alpha * dtau, 1e-12);
        kappa = std::max(kappa + alpha * dkappa, 1e-12);

        // Rescale the iterate to max(tau, kappa) = 1. The model is
        // homogeneous: when the iterate scales by lambda the feasibility
        // residuals scale by lambda and the pair products by lambda^2, so u, the dtau denominator,
        // sigma and the step length are unchanged and the direction scales by lambda. The LP point
        // (z, y, s) / tau is therefore the same in exact arithmetic (the regularized matrix A Z
        // S^-1 A' + reg I is the same at every scale). What it changes is the scale the 1e-12
        // clamps on z, s, tau and kappa act on: tau's limit is small on an LP whose solution is
        // large, and without this they stop the run at mu ~ 1e-12 far above tolerance (fffff800,
        // forplan). With tau = 1 the iterate is the LP point; with kappa = 1 (tau -> 0) b'y - c'z =
        // kappa - rg tends to 1 as rg falls (#371).
        const Real scale = 1.0 / std::max(tau, kappa);
        for (std::vector<Real>* values : {&z, &y, &s}) {
            for (Real& e : *values) {
                e *= scale;
            }
        }
        for (const Index j : upper_cols) {
            v[j] = std::max(v[j] + alpha * dv[j], 1e-12) * scale;
            w[j] = std::max(w[j] + alpha * dw[j], 1e-12) * scale;
        }
        tau *= scale;
        kappa *= scale;
        scale_total *= scale;
    }

    return stopShort(opts.max_iter);
}

}  // anonymous namespace

bool barrierMayUseGpu([[maybe_unused]] const BarrierOptions& options) {
#ifdef MIPX_HAS_CUDSS
    return (options.algorithm == BarrierAlgorithm::Auto || gpuAlgorithm(options.algorithm)) &&
           options.gondzio_correctors <= 0 && !options.homogeneous && defaultInitialPoint(options);
#else
    return false;
#endif
}

void recenterSplitPairs(std::span<const std::pair<Index, Index>> pairs, Real floor,
                        std::span<Real> z) {
    for (const auto& [p, n] : pairs) {
        const Real smaller = std::min(z[p], z[n]);
        const Real target = floor * std::max(1.0, std::abs(z[p] - z[n]));
        if (smaller > target) {
            const Real shift = smaller - target;
            z[p] -= shift;
            z[n] -= shift;
        }
    }
}

Real hsdGapDenominator(std::span<const Real> b, std::span<const Real> c, std::span<const Real> uz,
                       std::span<const Real> uy, std::span<const Real> z, std::span<const Real> s,
                       Real tau, Real kappa, Real bound_dual, Real bound_energy) {
    Real q = 0.0;
    for (size_t j = 0; j < uz.size(); ++j) {
        q += s[j] * uz[j] * uz[j] / z[j];
    }
    return std::max(dot(b, uy) - dot(c, uz) - bound_dual, q + bound_energy) + kappa / tau;
}

bool hsdDirection(std::span<const Real> b, std::span<const Real> c, std::span<const Real> pz,
                  std::span<const Real> py, std::span<const Real> ps, std::span<const Real> uz,
                  std::span<const Real> uy, std::span<const Real> us, Real tau, Real kappa,
                  Real denom, Real eta_rg, Real rk, std::span<Real> dz, std::span<Real> dy,
                  std::span<Real> ds, Real& dtau, Real& dkappa, Real bound_dual) {
    dtau = (eta_rg + dot(c, pz) - dot(b, py) + bound_dual + rk / tau) / denom;
    dkappa = (rk - kappa * dtau) / tau;
    bool finite = std::isfinite(dtau) && std::isfinite(dkappa);
    for (size_t j = 0; j < dz.size(); ++j) {
        dz[j] = pz[j] + dtau * uz[j];
        ds[j] = ps[j] + dtau * us[j];
        finite = finite && std::isfinite(dz[j]) && std::isfinite(ds[j]);
    }
    for (size_t i = 0; i < dy.size(); ++i) {
        dy[i] = py[i] + dtau * uy[i];
        finite = finite && std::isfinite(dy[i]);
    }
    return finite;
}

// The HSD loop's infeasibility test (#371), after Andersen & Andersen (2000),
// sec. 3. A verdict needs the run to have reached a solution of the
// homogeneous model with kappa > 0, tau = 0: mu <= tol mu0 (the termination
// test of MOSEK's homogeneous algorithm, step 4 of "The homogeneous and
// self-dual model and algorithm for linear optimization", MOSEK whitepaper,
// 2013, https://docs.mosek.com/whitepapers/homolo.pdf: the residuals fall
// with mu, eqs. (6)-(7)) and tau <= tol kappa. Both are scale-invariant, as
// the loop rescales the iterate: tau / kappa, and mu_rel = mu / max(tau,
// kappa)^2 against the start's mu (tau = kappa = 1). Without that gate the
// rays alone read feasible LPs whose solutions are far larger than the data
// (2^30 against |b| = 3) as infeasible mid-run. Then:
// - b'y > 0 and |(A'y)_+|_inf <= tol b'y / max(1, |b|_inf): y is a
//   Farkas ray to tolerance. The certificate can choose s = max(0, -A'y)
//   componentwise, independently of the IPM's strictly positive s, whose
//   floor can dominate the residual (#389). For any x >= 0 with A x = b,
//   b'y = x'A'y <= |x|_1 |(A'y)_+|_inf, so no feasible x has
//   |x|_1 < max(1, |b|_inf) / tol.
// - c'z < 0 and |A z|_inf <= -tol c'z / max(1, |c|_inf): z is a ray of the
//   dual. For any A'y + s = c, s >= 0, c'z = y'A z + s'z >= -|y|_1 |A z|_inf,
//   so no dual feasible y has |y|_1 < max(1, |c|_inf) / tol: dual infeasible.
// The bounds are relative to the data, as A is equilibrated but b and c keep
// their size: unnormalized, a feasible LP with b ~ 1e9 read as infeasible,
// and one with c ~ 1e9 as unbounded. Both ratios are invariant under scaling
// the iterate. Primal is checked first. A dual ray proves the dual
// infeasible, so the LP is infeasible or unbounded: solve() settles which.
// For the implicit upper rows the caller supplies their contributions in
// bty = b'y - u'w, at_y = A'y - w, and the norms of u and z + v on those rows.
// The slack columns have dual activity -w <= 0. The added rows require both
// z and v to vanish on boxed columns of a dual infeasibility certificate.
// A nonfinite ray residual cannot certify its verdict. Failed means neither.
BarrierIpmOutcome hsdInfeasibility(std::span<const Real> b, std::span<const Real> c,
                                   std::span<const Real> az, std::span<const Real> at_y, Real tau,
                                   Real kappa, Real mu_rel, Real ctz, Real bty, Real tol,
                                   bool verbose, Real bound_rhs_norm, Real bound_ray_res) {
    if (!(tau <= tol * kappa) || !(mu_rel <= tol)) {
        return BarrierIpmOutcome::Failed;
    }
    if (!std::isfinite(ctz) || !std::isfinite(bty)) {
        if (verbose) {
            std::printf("HSD rays: nonfinite objective (dual=% .3e, primal=% .3e)\n", bty, ctz);
        }
        return BarrierIpmOutcome::Failed;
    }
    auto rayNorm = [](std::span<const Real> ray, auto violation) {
        Real out = 0.0;
        for (Real v : ray) {
            if (!std::isfinite(v)) {
                return std::numeric_limits<Real>::quiet_NaN();
            }
            out = std::max(out, violation(v));
        }
        return out;
    };
    const Real primal_bound = tol * bty / std::max({1.0, infNorm(b), bound_rhs_norm});
    const Real primal_res = bty > 0.0 || verbose ? rayNorm(at_y, [](Real v) { return v; }) : 0.0;
    const bool primal = bty > 0.0 && primal_res <= primal_bound;
    if (primal && !verbose) {
        return BarrierIpmOutcome::PrimalInfeasible;
    }
    const Real dual_bound = -tol * ctz / std::max(1.0, infNorm(c));
    const Real dual_res = ctz < 0.0 || verbose
                              ? std::max(rayNorm(
                                             az, [](Real v) { return std::abs(v); }),
                                         bound_ray_res)
                              : 0.0;
    if (verbose) {
        std::printf(
            "HSD rays: dual objective=% .3e, dual ray violation=%.3e, limit=% .3e; "
            "primal objective=% .3e, primal ray violation=%.3e, limit=% .3e\n",
            bty, primal_res, primal_bound, ctz, dual_res, dual_bound);
    }
    if (primal) {
        return BarrierIpmOutcome::PrimalInfeasible;
    }
    if (ctz < 0.0 && isFinite(bound_ray_res) && dual_res <= dual_bound) {
        return BarrierIpmOutcome::DualInfeasible;
    }
    return BarrierIpmOutcome::Failed;
}

// ============================================================================
// BarrierSolver public interface (unchanged from before)
// ============================================================================

void BarrierSolver::load(const LpProblem& problem) {
    original_ = problem;
    loaded_ = true;
    status_ = Status::Error;
    objective_ = 0.0;
    scaled_obj_ = 0.0;
    iterations_ = 0;
    crossover_iters_ = 0;
    crossover_stats_ = {};
    last_error_.clear();
    primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
    dual_orig_.clear();
    reduced_costs_std_.clear();
    basis_orig_.clear();
    used_gpu_ = false;
    used_algorithm_ = BarrierAlgorithm::Auto;
    rebuildTransform();
}

void BarrierSolver::setOptions(const BarrierOptions& options) {
    const bool reselect =
        options.dualize == BarrierDualize::Auto &&
        (options.algorithm != options_.algorithm || options.ordering != options_.ordering ||
         options.dense_col_fraction != options_.dense_col_fraction ||
         options.ne_max_bytes != options_.ne_max_bytes ||
         options.ne_max_dense_cols != options_.ne_max_dense_cols ||
         options.gondzio_correctors != options_.gondzio_correctors ||
         options.homogeneous != options_.homogeneous ||
         options.initial_point != options_.initial_point);
    const bool reshape = options.dualize != options_.dualize ||
                         options.presolve != options_.presolve ||
                         options.implicit_upper_bounds != options_.implicit_upper_bounds ||
                         options.ruiz_iterations != options_.ruiz_iterations || reselect;
    // A pending edit's rebuild runs first, under the options it was made
    // with, as it did when edits rebuilt at once.
    if (loaded_ && transform_stale_ && !reshape) {
        rebuildTransform();
    }
    options_ = options;
    if (loaded_ && reshape) {
        rebuildTransform();
    }
}

bool BarrierSolver::buildStandardForm() {
    // Use the presolved problem if presolve is active, otherwise original.
    const auto& prob = presolve_active_ ? presolved_ : original_;

    transformed_infeasible_ = false;
    beq_.clear();
    cstd_.clear();
    ustd_.clear();
    const bool implicit_ub = options_.implicit_upper_bounds;
    col_expr_.assign(static_cast<size_t>(prob.num_cols), OriginalColExpr{});
    standard_rows_.assign(static_cast<size_t>(prob.num_rows), -1);
    // The standard form minimises obj_sign * c, so its offset carries the same sign.
    const Real obj_sign = (prob.sense == Sense::Minimize) ? 1.0 : -1.0;
    std_obj_offset_ = obj_sign * prob.obj_offset;

    std::vector<Triplet> trips;

    auto addStdCol = [&](Real cost, Real upper = kInf) {
        Index idx = static_cast<Index>(cstd_.size());
        cstd_.push_back(cost);
        ustd_.push_back(upper);
        return idx;
    };

    auto addEqRow = [&](const std::vector<std::pair<Index, Real>>& entries, Real rhs) {
        Index row = static_cast<Index>(beq_.size());
        beq_.push_back(rhs);
        for (const auto& [col, val] : entries) {
            if (std::abs(val) > 0.0) {
                trips.push_back({row, col, val});
            }
        }
    };

    for (Index j = 0; j < prob.num_cols; ++j) {
        Real lb = prob.col_lower[j];
        Real ub = prob.col_upper[j];
        Real obj = obj_sign * prob.obj[j];

        bool lb_finite = isFinite(lb);
        bool ub_finite = isFinite(ub);

        OriginalColExpr expr;

        if (lb_finite && ub_finite) {
            if (ub < lb - 1e-12) {
                transformed_infeasible_ = true;
                return false;
            }
            Index w = addStdCol(obj, implicit_ub ? std::max(ub - lb, 0.0) : kInf);
            expr.offset = lb;
            expr.col_a = w;
            expr.coeff_a = 1.0;
            std_obj_offset_ += obj * lb;
            if (!implicit_ub) {
                Index t = addStdCol(0.0);
                addEqRow({{w, 1.0}, {t, 1.0}}, ub - lb);
            }
        } else if (lb_finite && !ub_finite) {
            Index w = addStdCol(obj);
            expr.offset = lb;
            expr.col_a = w;
            expr.coeff_a = 1.0;
            std_obj_offset_ += obj * lb;
        } else if (!lb_finite && ub_finite) {
            Index w = addStdCol(-obj);
            expr.offset = ub;
            expr.col_a = w;
            expr.coeff_a = -1.0;
            std_obj_offset_ += obj * ub;
        } else {
            Index p = addStdCol(obj);
            Index n = addStdCol(-obj);
            expr.col_a = p;
            expr.coeff_a = 1.0;
            expr.col_b = n;
            expr.coeff_b = -1.0;
        }

        col_expr_[j] = expr;
    }

    // One standard-form row per original row. An equality row gets no slack:
    // splitting it into two inequalities would force both slacks to zero and
    // leave the feasible set without an interior, which pins the barrier
    // parameter and stalls the IPM (#204). A ranged row gets a slack bounded
    // by the range through a second row, as a bounded column does.
    std::vector<std::pair<Index, Real>> entries;
    const auto addModelRow = [&](Index i, Real rhs) {
        standard_rows_[i] = static_cast<Index>(beq_.size());
        addEqRow(entries, rhs);
    };
    for (Index i = 0; i < prob.num_rows; ++i) {
        const Real rl = prob.row_lower[i];
        const Real ru = prob.row_upper[i];
        const bool rl_finite = isFinite(rl);
        const bool ru_finite = isFinite(ru);
        if (!rl_finite && !ru_finite) {
            continue;
        }
        if (rl_finite && ru_finite && ru < rl - 1e-12) {
            transformed_infeasible_ = true;
            return false;
        }

        // Rows with only a lower bound are negated into upper-bound form.
        const Real sign = ru_finite ? 1.0 : -1.0;
        Real rhs = ru_finite ? ru : -rl;
        entries.clear();
        auto rv = prob.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const Real a = sign * rv.values[k];
            const auto& e = col_expr_[rv.indices[k]];
            rhs -= a * e.offset;
            if (e.col_a >= 0) {
                entries.push_back({e.col_a, a * e.coeff_a});
            }
            if (e.col_b >= 0) {
                entries.push_back({e.col_b, a * e.coeff_b});
            }
        }

        const bool equality = rl_finite && ru_finite && ru - rl <= 1e-12;
        if (equality) {
            if (entries.empty()) {
                // An empty equality row is either 0 = 0 or infeasible.
                if (std::abs(rhs) > 1e-9) {
                    transformed_infeasible_ = true;
                    return false;
                }
                continue;
            }
            addModelRow(i, rhs);
            continue;
        }
        const bool ranged = rl_finite && ru_finite;
        Index slack = addStdCol(0.0, implicit_ub && ranged ? ru - rl : kInf);
        entries.push_back({slack, 1.0});
        addModelRow(i, rhs);
        if (ranged && !implicit_ub) {
            Index t = addStdCol(0.0);
            addEqRow({{slack, 1.0}, {t, 1.0}}, ru - rl);
        }
    }

    aeq_ = SparseMatrix(static_cast<Index>(beq_.size()), static_cast<Index>(cstd_.size()),
                        std::move(trips));

    reduced_costs_std_.assign(cstd_.size(), 0.0);
    return true;
}

// A model edit defers the transform to the next solve() (#442): a batch of
// edits costs one presolve and standard-form build, not one per call. What
// the getters read is invalidated here as the rebuild would on success:
// no duals or reduced costs, the primal and basis kept unless their size no
// longer fits the model.
void BarrierSolver::invalidateTransform() {
    transform_stale_ = true;
    dual_orig_.clear();
    dualized_reduced_costs_.clear();
    reduced_costs_std_.clear();
    if (static_cast<Index>(primal_orig_.size()) != original_.num_cols) {
        primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
    }
    if (static_cast<Index>(basis_orig_.size()) != original_.num_cols + original_.num_rows) {
        basis_orig_.clear();
    }
}

void BarrierSolver::rebuildTransform() {
    transform_stale_ = false;
    presolve_active_ = false;
    dualized_ = false;
    dual_row_expr_.clear();
    standard_rows_.clear();
    dual_orig_.clear();
    dualized_reduced_costs_.clear();
    row_scale_.clear();
    col_scale_.clear();
    // Column changes resize the model; the solution vector, which postsolve
    // and the feasibility checks index by column, follows it.
    if (static_cast<Index>(primal_orig_.size()) != original_.num_cols) {
        primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
    }
    if (static_cast<Index>(basis_orig_.size()) != original_.num_cols + original_.num_rows) {
        basis_orig_.clear();
    }
    if (options_.presolve) {
        presolver_ = BarrierPresolver{};
        presolved_ = presolver_.presolve(original_);
        if (presolver_.isInfeasible()) {
            transformed_ok_ = false;
            transformed_infeasible_ = true;
            clearTransformedSolution();
            return;
        }
        if (presolved_.num_cols < original_.num_cols || presolved_.num_rows < original_.num_rows) {
            presolve_active_ = true;
            if (options_.verbose) {
                presolver_.stats().print();
            }
        }
    }
    const auto rebuildDual = [&] {
        const auto& problem = presolve_active_ ? presolved_ : original_;
        auto dual = buildDualForm(problem);
        if (!dual) {
            transformed_infeasible_ = true;
            return false;
        }
        if (options_.dualize == BarrierDualize::On ||
            estimatedFactorWork(dual->matrix, options_, false) <
                estimatedFactorWork(aeq_, options_, std::ranges::any_of(ustd_, isFinite))) {
            useDualForm(std::move(*dual));
        }
        return true;
    };
    transformed_infeasible_ = false;
    transformed_ok_ = options_.dualize == BarrierDualize::On ? rebuildDual() : buildStandardForm();
    if (transformed_ok_ && options_.dualize == BarrierDualize::Auto) {
        transformed_ok_ = rebuildDual();
    }
    if (!transformed_ok_) {
        clearTransformedSolution();
    }
}

// A model change that leaves no transform also leaves no solution: nothing
// from the previous model may be read back against this one.
void BarrierSolver::clearTransformedSolution() {
    col_expr_.clear();
    dual_orig_.clear();
    dualized_reduced_costs_.clear();
    reduced_costs_std_.clear();
    basis_orig_.clear();
    primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
}

std::vector<std::pair<Index, Index>> BarrierSolver::splitPairs() const {
    std::vector<std::pair<Index, Index>> pairs;
    for (const auto& e : dualized_ ? dual_row_expr_ : col_expr_) {
        // A ranged row's two multipliers are no such pair: their costs are
        // not opposite. The scaling treats both halves alike.
        if (e.col_a >= 0 && e.col_b >= 0 && cstd_[e.col_a] == -cstd_[e.col_b]) {
            pairs.emplace_back(e.col_a, e.col_b);
        }
    }
    return pairs;
}

std::vector<Real> BarrierSolver::getPrimalValues() const {
    return primal_orig_;
}

std::vector<Real> BarrierSolver::getDualValues() const {
    if (!dual_orig_.empty()) {
        return dual_orig_;
    }
    return std::vector<Real>(static_cast<size_t>(original_.num_rows), 0.0);
}

std::vector<Real> BarrierSolver::getReducedCosts() const {
    // The transform still describes the model before the edit.
    if (transform_stale_) {
        return std::vector<Real>(static_cast<size_t>(original_.num_cols), 0.0);
    }
    if (dualized_) {
        if (!dualized_reduced_costs_.empty()) {
            return dualized_reduced_costs_;
        }
        return std::vector<Real>(static_cast<size_t>(original_.num_cols), 0.0);
    }
    const auto& prob = presolve_active_ ? presolved_ : original_;
    const Real sense_sign = (prob.sense == Sense::Minimize) ? 1.0 : -1.0;
    // No transform for this model (presolve proved a changed model
    // infeasible before building one): nothing to map back.
    if (static_cast<Index>(col_expr_.size()) != prob.num_cols) {
        return std::vector<Real>(static_cast<size_t>(original_.num_cols), 0.0);
    }

    // Compute reduced costs in the presolved/original space.
    std::vector<Real> rc_prob(static_cast<size_t>(prob.num_cols), 0.0);
    for (Index j = 0; j < prob.num_cols; ++j) {
        const auto& e = col_expr_[j];
        Real v = 0.0;
        if (e.col_a >= 0 && e.col_a < static_cast<Index>(reduced_costs_std_.size())) {
            v += e.coeff_a * reduced_costs_std_[e.col_a];
        }
        if (e.col_b >= 0 && e.col_b < static_cast<Index>(reduced_costs_std_.size())) {
            v += e.coeff_b * reduced_costs_std_[e.col_b];
        }
        rc_prob[j] = sense_sign * v;
    }

    if (!presolve_active_) {
        return rc_prob;
    }

    // Map back to original space via presolver postsolve.
    std::vector<Real> rc(static_cast<size_t>(original_.num_cols), 0.0);
    const auto& col_map = presolver_.colMapping();
    for (Index jj = 0; jj < static_cast<Index>(col_map.size()); ++jj) {
        rc[col_map[jj]] = rc_prob[jj];
    }
    return rc;
}

std::vector<BasisStatus> BarrierSolver::getBasis() const {
    return basis_orig_;
}

void BarrierSolver::setBasis(std::span<const BasisStatus> basis) {
    (void)basis;
}

void BarrierSolver::addRows(std::span<const Index> starts, std::span<const Index> indices,
                            std::span<const Real> values, std::span<const Real> lower,
                            std::span<const Real> upper) {
    if (!loaded_) {
        return;
    }
    if (starts.empty()) {
        return;
    }

    Index rows_to_add = static_cast<Index>(lower.size());
    if (rows_to_add != static_cast<Index>(upper.size())) {
        return;
    }
    if (static_cast<Index>(starts.size()) != rows_to_add + 1) {
        return;
    }

    for (Index r = 0; r < rows_to_add; ++r) {
        Index s = starts[r];
        Index e = starts[r + 1];
        if (s < 0 || e < s || e > static_cast<Index>(indices.size()) ||
            e > static_cast<Index>(values.size())) {
            return;
        }
        std::span<const Index> ri(indices.data() + s, static_cast<size_t>(e - s));
        std::span<const Real> rv(values.data() + s, static_cast<size_t>(e - s));
        original_.matrix.addRow(ri, rv);
        original_.row_lower.push_back(lower[r]);
        original_.row_upper.push_back(upper[r]);
        original_.row_names.push_back("");
    }
    original_.num_rows += rows_to_add;
    invalidateTransform();
}

void BarrierSolver::removeRows(std::span<const Index> rows) {
    if (!loaded_) {
        return;
    }
    if (rows.empty()) {
        return;
    }

    std::vector<Index> sorted(rows.begin(), rows.end());
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
        Index r = *it;
        if (r < 0 || r >= original_.num_rows) {
            continue;
        }
        original_.matrix.removeRowStable(r);
        original_.row_lower.erase(original_.row_lower.begin() + r);
        original_.row_upper.erase(original_.row_upper.begin() + r);
        if (r < static_cast<Index>(original_.row_names.size())) {
            original_.row_names.erase(original_.row_names.begin() + r);
        }
        --original_.num_rows;
    }
    invalidateTransform();
}

void BarrierSolver::setColBounds(Index col, Real lower, Real upper) {
    if (!loaded_) {
        return;
    }
    if (col < 0 || col >= original_.num_cols) {
        return;
    }
    original_.col_lower[col] = lower;
    original_.col_upper[col] = upper;
    invalidateTransform();
}

void BarrierSolver::setObjective(std::span<const Real> obj) {
    if (!loaded_) {
        return;
    }
    if (static_cast<Index>(obj.size()) != original_.num_cols) {
        return;
    }
    original_.obj.assign(obj.begin(), obj.end());
    invalidateTransform();
}

void BarrierSolver::addCols(std::span<const Index> starts, std::span<const Index> indices,
                            std::span<const Real> values, std::span<const Real> obj,
                            std::span<const Real> lower, std::span<const Real> upper) {
    if (!loaded_) {
        return;
    }
    if (checkColumnBatch(original_.num_rows, starts, indices, values, obj, lower, upper) == 0) {
        return;
    }
    appendColumns(original_, starts, indices, values, obj, lower, upper);
    invalidateTransform();
}

void BarrierSolver::removeCols(std::span<const Index> cols) {
    if (!loaded_) {
        return;
    }
    const std::vector<Index> sorted = sortedColumnSet(original_.num_cols, cols);
    if (sorted.empty()) {
        return;
    }
    removeColumns(original_, sorted);
    invalidateTransform();
}

void BarrierSolver::setRowBounds(Index row, Real lower, Real upper) {
    if (!loaded_ || row < 0 || row >= original_.num_rows) {
        return;
    }
    original_.row_lower[row] = lower;
    original_.row_upper[row] = upper;
    invalidateTransform();
}

void BarrierSolver::setColObjective(Index col, Real cost) {
    if (!loaded_ || col < 0 || col >= original_.num_cols) {
        return;
    }
    original_.obj[col] = cost;
    invalidateTransform();
}

void BarrierSolver::reconstructOriginalSolution(const std::vector<Real>& z,
                                                const std::vector<Real>& y,
                                                std::vector<Real>* crossover_prices) {
    const auto& prob = presolve_active_ ? presolved_ : original_;
    const auto& values = dualized_ ? y : z;

    // Reconstruct primals in the (possibly presolved) problem space.
    std::vector<Real> primal_prob(static_cast<size_t>(prob.num_cols), 0.0);
    for (Index j = 0; j < prob.num_cols; ++j) {
        const auto& e = col_expr_[j];
        Real x = e.offset;
        if (e.col_a >= 0 && e.col_a < static_cast<Index>(values.size())) {
            x += e.coeff_a * values[e.col_a];
        }
        if (e.col_b >= 0 && e.col_b < static_cast<Index>(values.size())) {
            x += e.coeff_b * values[e.col_b];
        }
        if (isFinite(prob.col_lower[j])) {
            x = std::max(x, prob.col_lower[j]);
        }
        if (isFinite(prob.col_upper[j])) {
            x = std::min(x, prob.col_upper[j]);
        }
        primal_prob[j] = x;
    }

    std::vector<Real> dual_prob;
    std::vector<Real> rc_prob;
    auto reducedCosts = [](const LpProblem& model, const std::vector<Real>& prices) {
        std::vector<Real> costs(static_cast<size_t>(model.num_cols));
        model.matrix.multiplyTranspose(prices, costs);
        for (Index j = 0; j < model.num_cols; ++j) {
            costs[j] = model.obj[j] - costs[j];
        }
        return costs;
    };
    if (dualized_) {
        dual_prob.resize(dual_row_expr_.size());
        for (Index i = 0; i < prob.num_rows; ++i) {
            const auto& price = dual_row_expr_[i];
            if (price.col_a >= 0) {
                dual_prob[i] += price.coeff_a * z[price.col_a];
            }
            if (price.col_b >= 0) {
                dual_prob[i] += price.coeff_b * z[price.col_b];
            }
        }
        rc_prob = reducedCosts(prob, dual_prob);
    } else if (crossover_prices != nullptr) {
        dual_prob.resize(static_cast<size_t>(prob.num_rows));
        const Real sense = prob.sense == Sense::Minimize ? 1.0 : -1.0;
        for (Index i = 0; i < prob.num_rows; ++i) {
            const Index row = standard_rows_[i];
            if (row >= 0) {
                const Real sign = isFinite(prob.row_upper[i]) ? 1.0 : -1.0;
                dual_prob[i] = sense * sign * y[row];
            }
        }
        if (presolve_active_) {
            rc_prob = reducedCosts(prob, dual_prob);
        }
    }
    if (presolve_active_) {
        std::vector<Real> rc_orig;
        presolver_.postsolve(primal_prob, dual_prob, rc_prob, primal_orig_, dual_orig_, rc_orig);
        if (dualized_) {
            dualized_reduced_costs_ = reducedCosts(original_, dual_orig_);
        } else if (crossover_prices != nullptr) {
            *crossover_prices = std::exchange(dual_orig_, {});
        } else {
            dual_orig_.clear();
        }

        // Clamp to original bounds.
        for (Index j = 0; j < original_.num_cols; ++j) {
            if (isFinite(original_.col_lower[j])) {
                primal_orig_[j] = std::max(primal_orig_[j], original_.col_lower[j]);
            }
            if (isFinite(original_.col_upper[j])) {
                primal_orig_[j] = std::min(primal_orig_[j], original_.col_upper[j]);
            }
        }
    } else {
        primal_orig_ = std::move(primal_prob);
        if (!dualized_ && crossover_prices != nullptr) {
            *crossover_prices = std::move(dual_prob);
        } else {
            dual_orig_ = std::move(dual_prob);
            dualized_reduced_costs_ = std::move(rc_prob);
        }
    }
    if (dualized_ && crossover_prices != nullptr) {
        *crossover_prices = dual_orig_;
    }
}

bool BarrierSolver::checkOriginalPrimalFeasibility(std::span<const Real> x) const {
    const Real tol = 1e-5;
    for (Index j = 0; j < original_.num_cols; ++j) {
        if (!isFinite(x[j])) {
            return false;
        }
        if (isFinite(original_.col_lower[j]) && x[j] < original_.col_lower[j] - tol) {
            return false;
        }
        if (isFinite(original_.col_upper[j]) && x[j] > original_.col_upper[j] + tol) {
            return false;
        }
    }

    // A row's tolerance is 1e-6 times the magnitude of its terms, floored at
    // 1e-6 absolute. Large terms cancelling leave a rounding-size residual,
    // and the old fixed 1e-5 let a row of tiny terms be badly violated: a
    // generated infeasible LP passed that way once the IPM converged on it
    // (#204).
    constexpr Real kRowTol = 1e-6;
    for (Index i = 0; i < original_.num_rows; ++i) {
        const auto rv = original_.matrix.row(i);
        Real act = 0.0;
        Real magnitude = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            const Real term = rv.values[k] * x[rv.indices[k]];
            act += term;
            magnitude += std::abs(term);
        }
        const Real row_tol = kRowTol * std::max(1.0, magnitude);
        if (isFinite(original_.row_lower[i]) && act < original_.row_lower[i] - row_tol) {
            return false;
        }
        if (isFinite(original_.row_upper[i]) && act > original_.row_upper[i] + row_tol) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// solveStandardForm — dispatch + shared IPM
// ============================================================================

BarrierIpmOutcome BarrierSolver::solveStandardForm(std::vector<Real>& z, std::vector<Real>& y,
                                                   std::vector<Real>& s, Int& iters) {
    const Index m = aeq_.numRows();
    const Index n = aeq_.numCols();
    gondzio_corrections_ = 0;
    used_homogeneous_ = false;
    used_algorithm_ = BarrierAlgorithm::Auto;
    scaled_obj_ = std_obj_offset_;
    if (dualized_) {
        if (deadline_.orStop(options_.stop_flag).stopped()) {
            return BarrierIpmOutcome::Failed;
        }
        if (deadline_.passed()) {
            return BarrierIpmOutcome::TimeLimit;
        }
        for (Index i = 0; i < m; ++i) {
            if (aeq_.row(i).size() == 0 && beq_[i] != 0.0) {
                return BarrierIpmOutcome::PrimalInfeasible;
            }
        }
        if (options_.verbose) {
            std::printf("Barrier: solving dual standard form (%d rows, %d columns).\n", m, n);
        }
    }
    if (n == 0) {
        z.clear();
        y.assign(static_cast<size_t>(m), 0.0);
        s.clear();
        iters = 0;
        return BarrierIpmOutcome::Optimal;
    }
    if (m == 0) {
        z.assign(static_cast<size_t>(n), 0.0);
        y.clear();
        s = cstd_;
        for (Index j = 0; j < n; ++j) {
            if (s[j] < -1e-12) {
                // A negative cost pushes the column to its upper bound;
                // without one, z = e_j is a dual ray. The HSD loop reports
                // it (#371); the default path keeps its Failed.
                if (!isFinite(ustd_[j])) {
                    return options_.homogeneous ? BarrierIpmOutcome::DualInfeasible
                                                : BarrierIpmOutcome::Failed;
                }
                z[j] = ustd_[j];
            }
        }
        iters = 0;
        scaled_obj_ += dot(cstd_, z);
        return BarrierIpmOutcome::Optimal;
    }

    // Scale each transform once. A repeated solve uses the stored factors
    // to unscale the iterate back to the same model.
    if (row_scale_.empty()) {
        computeRuizScaling(aeq_, beq_, cstd_, row_scale_, col_scale_, options_.ruiz_iterations);
        // Column scaling x = C x_s moves an upper bound to u / C.
        for (Index j = 0; j < n; ++j) {
            if (isFinite(ustd_[j])) {
                ustd_[j] /= col_scale_[j];
            }
        }
    }
    const bool has_upper = std::ranges::any_of(ustd_, isFinite);

    // Select backend.
    auto algo = barrierAlgorithm(aeq_, options_, has_upper);
    [[maybe_unused]] const auto requested_algo = options_.algorithm;
    const Real dualized_obj_sign =
        dualized_ ? (original_.sense == Sense::Minimize ? -1.0 : 1.0) : 0.0;
#ifdef MIPX_HAS_CUDSS
    // Under the opt-in cap (#141), Auto keeps the GPU normal equations and
    // takes the dense columns out of the factor instead of switching to the
    // augmented system. Only when the dense columns are the reason: dense
    // rows still choose augmented.
    const auto density = detectDensity(aeq_, options_.dense_col_fraction);
    const bool try_gpu_dense_cols = options_.gpu_ne_max_dense_cols > 0 && density.dense_cols > 0 &&
                                    !denseBeyondColumns(density);
    if (requested_algo == BarrierAlgorithm::Auto && algo == BarrierAlgorithm::GpuAugmented &&
        try_gpu_dense_cols) {
        algo = BarrierAlgorithm::GpuCholesky;
    }
#endif

    // The GPU path solves the standard form without upper bounds; implicit
    // ones (#299), Gondzio's correctors (#293) and starting points other than
    // Mehrotra's (#144) are in the CPU loop only.
    // The CPU backend is the one a build without CUDA picks under Auto: the
    // sparse normal equations (#295).
    const bool hsd = options_.homogeneous;
    if (hsd && !defaultInitialPoint(options_) && options_.verbose) {
        std::printf(
            "Barrier: the homogeneous self-dual loop keeps its own starting point; "
            "ignoring the initial point option.\n");
    }
#ifdef MIPX_HAS_CUDSS
    if (options_.verbose && !gpuAlgorithm(algo) &&
        (requested_algo == BarrierAlgorithm::Auto || gpuAlgorithm(requested_algo))) {
        std::printf(
            "Barrier: implicit upper bounds, Gondzio correctors, the homogeneous loop and "
            "starting points other than Mehrotra's are CPU-only; using the CPU backend.\n");
    }
#endif

    bool ok = false;
    BarrierIpmOutcome outcome = BarrierIpmOutcome::Failed;
    std::string gpu_fallback_error;

#ifdef MIPX_HAS_CUDSS
    // GPU device-resident path: handles NE/Augmented internally with auto-switching.
    if (algo == BarrierAlgorithm::GpuCholesky || algo == BarrierAlgorithm::GpuAugmented) {
        const bool prefer_aug = algo == BarrierAlgorithm::GpuAugmented ||
                                (densityPrefersAugmented(aeq_, options_) && !try_gpu_dense_cols);
        std::string gpu_error;
        // The GPU loop checks only a stop flag, so under a time limit (#275)
        // it gets one of its own, raised by a watcher at the deadline or when
        // the caller's flag is.
        BarrierOptions gpu_opts = options_;
        std::atomic<bool> gpu_stop{false};
        std::jthread watcher;
        if (deadline_.isSet()) {
            gpu_opts.stop_flag = &gpu_stop;
            watcher = std::jthread([this, &gpu_stop](const std::stop_token& token) {
                while (!token.stop_requested()) {
                    if (deadline_.passed() ||
                        (options_.stop_flag != nullptr &&
                         options_.stop_flag->load(std::memory_order_relaxed))) {
                        gpu_stop.store(true, std::memory_order_relaxed);
                        return;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            });
        }
        // Tried, so reported even when it fails and the solve stops here.
        used_algorithm_ =
            prefer_aug ? BarrierAlgorithm::GpuAugmented : BarrierAlgorithm::GpuCholesky;
        ok = solveBarrierGpu(aeq_, m, n, beq_, cstd_, gpu_opts, std_obj_offset_, prefer_aug, z, y,
                             s, iters, &gpu_error, dualized_obj_sign);
        watcher = std::jthread();  // stops and joins it
        // No CPU fallback after a stop or at the time limit. A stop reads as
        // one (Failed, then IterLimit in solve()), as on the CPU path.
        if (!ok && options_.stop_flag != nullptr &&
            options_.stop_flag->load(std::memory_order_relaxed)) {
            return BarrierIpmOutcome::Failed;
        }
        if (!ok && deadline_.passed()) {
            return BarrierIpmOutcome::TimeLimit;
        }
        if (ok) {
            used_gpu_ = true;
            outcome = BarrierIpmOutcome::Optimal;
        } else {
            gpu_fallback_error = gpu_error.empty() ? "Barrier GPU solve failed." : gpu_error;
            if (options_.verbose && !gpu_error.empty()) {
                if (requested_algo == BarrierAlgorithm::Auto) {
                    std::fprintf(stderr, "Barrier GPU backend failed, falling back to CPU: %s\n",
                                 gpu_error.c_str());
                } else {
                    std::fprintf(stderr, "Barrier GPU backend failed: %s\n", gpu_error.c_str());
                }
            }
            if (requested_algo == BarrierAlgorithm::Auto) {
                algo = kCpuAutoAlgorithm;
            } else {
                last_error_ = gpu_fallback_error;
                return BarrierIpmOutcome::Failed;
            }
        }
    }
#endif

    const auto stopped = [&] {
        return options_.stop_flag != nullptr && options_.stop_flag->load(std::memory_order_relaxed);
    };
    const auto split_pairs = splitPairs();
    // One IPM run on a CPU backend with `opts` (options_ but for the retry's
    // starting point); on failure last_error_ says why. ipm_ran says whether
    // its setup succeeded and the IPM loop started.
    bool ipm_ran = false;
    const auto runCpuBackend = [&](BarrierAlgorithm backend, const BarrierOptions& opts) {
        used_algorithm_ = backend;
        ipm_ran = false;
        auto solver = createCpuNewtonSolver(backend);
        if (options_.verbose) {
            std::printf("Barrier Newton system: %s\n", newtonSystemName(backend));
        }
        BarrierIpmOutcome result = BarrierIpmOutcome::Failed;
        // A factor too large for memory ends the solve with an error status
        // rather than an exception out of solve() (#280).
        try {
            // The stop flag too, so a raised one ends a long factorization
            // rather than waiting it out (the MIP root race joins this arm).
            solver->setDeadline(deadline_.orStop(options_.stop_flag));
            // Setup can take seconds (the sparse NE's pattern, ordering and
            // analysis; the dense NE's memory is first touched later, in the
            // first factorize), so it starts only with time left, and a
            // setup cut short by the deadline is a time limit, not a failure
            // (#347). A stop ends as Failed, which solve() reads as a stop.
            const Deadline& backend_deadline = solver->deadline();
            auto interrupted = [&] {
                return backend_deadline.stopped() ? BarrierIpmOutcome::Failed
                                                  : BarrierIpmOutcome::TimeLimit;
            };
            if (backend_deadline.passed()) {
                return interrupted();
            }
            if (!solver->setup(aeq_, m, n, opts)) {
                if (backend_deadline.passed()) {
                    return interrupted();
                }
                last_error_ = solver->lastError().empty() ? "Barrier backend setup failed."
                                                          : solver->lastError();
                return BarrierIpmOutcome::Failed;
            }
            used_homogeneous_ = hsd;
            gondzio_corrections_ = 0;
            ipm_ran = true;
            result = hsd ? runHsdIpm(*solver, aeq_, beq_, cstd_, ustd_, opts, std_obj_offset_,
                                     dualized_obj_sign, z, y, s, iters, gondzio_corrections_)
                         : runMehrotraIpm(*solver, aeq_, beq_, cstd_, ustd_, split_pairs, opts,
                                          std_obj_offset_, dualized_obj_sign, z, y, s, iters,
                                          gondzio_corrections_);
        } catch (const std::bad_alloc&) {
            // The dense NE first allocates its factor inside the IPM's start,
            // and a rerun from another start would run out again (#480).
            ipm_ran = false;
            last_error_ = "Barrier ran out of memory in its Newton-system backend.";
            return BarrierIpmOutcome::Failed;
        }
        if (result == BarrierIpmOutcome::Failed && !stopped()) {
            last_error_ =
                solver->lastError().empty() ? "Barrier solve failed." : solver->lastError();
        }
        return result;
    };

    if (!ok) {
        outcome = runCpuBackend(algo, options_);
        const bool algo_ran = ipm_ran;
        // Under Auto the normal equations and the augmented system each take
        // over from the other when it fails (#140): its setup, its memory, or
        // its IPM run, including a stall or the iteration limit. They fail on
        // different LPs: on Netlib the augmented system stalls on bnl2,
        // fffff800 and forplan and runs out of iterations on perold, all of
        // which the normal equations solve (#162). A stop or the time limit
        // ends the solve as before, so the rerun costs at most the time left.
        if (outcome == BarrierIpmOutcome::Failed && requested_algo == BarrierAlgorithm::Auto &&
            !stopped() && !deadline_.passed()) {
            const auto other = otherNewtonSystem(algo);
            if (options_.verbose) {
                std::printf("Barrier: %s failed (%s); trying %s.\n", newtonSystemName(algo),
                            last_error_.c_str(), newtonSystemName(other));
            }
            const std::string first_error = last_error_;
            outcome = runCpuBackend(other, options_);
            const bool other_ran = ipm_ran;
            if (outcome == BarrierIpmOutcome::Failed && !stopped()) {
                last_error_ = first_error + " The " + newtonSystemName(other) +
                              " fallback also failed: " + last_error_;
            }
            // When both fail from Mehrotra's start, one runs once more from
            // HiPO's (#480): the first, or the other if the first never got
            // past its setup or its memory, which a start cannot change.
            // Netlib's perold without presolve fails on both from Mehrotra's
            // and solves on the augmented system from HiPO's. Only a solve
            // that would end in an error takes it; an explicit Mehrotra start
            // stays pinned, and the homogeneous loop keeps its own start.
            const bool rerun = algo_ran || other_ran;
            if (outcome == BarrierIpmOutcome::Failed && rerun && !hsd &&
                options_.initial_point == BarrierInitialPoint::Auto && !stopped() &&
                !deadline_.passed()) {
                const auto backend = algo_ran ? algo : other;
                if (options_.verbose) {
                    std::printf("Barrier: %s failed too; trying %s from HiPO's start.\n",
                                newtonSystemName(other), newtonSystemName(backend));
                }
                const std::string both_errors = last_error_;
                BarrierOptions hipo = options_;
                hipo.initial_point = BarrierInitialPoint::Hipo;
                outcome = runCpuBackend(backend, hipo);
                if (outcome == BarrierIpmOutcome::Failed && !stopped()) {
                    last_error_ = both_errors + " The " + newtonSystemName(backend) +
                                  " rerun from HiPO's start also failed: " + last_error_;
                }
            }
        }
        if (outcome == BarrierIpmOutcome::TimeLimit) {
            return outcome;  // no iterate to unscale or hand on
        }
        ok = outcome != BarrierIpmOutcome::Failed;
        if (!ok && !gpu_fallback_error.empty() && !stopped()) {
            last_error_ = gpu_fallback_error + " CPU fallback also failed: " + last_error_;
        }
        // A failed or stopped run has no iterate that solve() reads, and one
        // whose starting point failed (a stop inside its factorization) has
        // none at all: z is empty, and unscaling it would read past its end.
        // An infeasibility certificate is a ray, not a point (#371).
        if (!ok || outcome == BarrierIpmOutcome::PrimalInfeasible ||
            outcome == BarrierIpmOutcome::DualInfeasible) {
            return outcome;
        }
    }

    // The scaled costs and iterate give the unscaled formulation objective:
    // c_s'*z_s = (C*c)'*z_s = c'*(C*z_s).
    scaled_obj_ = std_obj_offset_ + dot(cstd_, z);

    // Unscale solution.
    if (!col_scale_.empty()) {
        for (Index j = 0; j < n; ++j) {
            z[j] *= col_scale_[j];
            s[j] /= col_scale_[j];
        }
        for (Index i = 0; i < m; ++i) {
            y[i] *= row_scale_[i];
        }
    }

    return outcome;
}

namespace {

struct PushStep {
    Index blocker = -1;
    Real distance;
};

// Dual then primal pushes follow HiGHS's IPX crossover (highs/ipm/ipx/crossover.cc,
// ERGO-Code/HiGHS, MIT). Here the push starts by clipping the original IPM point
// and costs to complementary boxes. A relative pivot floor accounts for
// tableau scale on the original model, in place of IPX's absolute floor.
// Both pushes limit a move by a box. First allow a small bound violation,
// then prefer the strongest pivot within that interval (Harris ratio test).
// Only `candidates` can block: the others have no entry in the tableau row or
// column. The blocker returned is one of them.
std::optional<PushStep> crossoverPushStep(std::span<const Index> candidates, Real target,
                                          Real pivot_scale, const auto& marginAndPivot) {
    constexpr Real kTolerance = 1e-9;
    const Real min_pivot = 1e-8 * std::max(1.0, pivot_scale);
    Real limit = target;
    for (const Index i : candidates) {
        const auto [margin, pivot] = marginAndPivot(i);
        // A weak coefficient can still restrict motion. Only apply the
        // stability threshold when choosing a pivot.
        if (pivot > 0.0) {
            limit = std::min(limit, (margin + kTolerance) / pivot);
        }
    }
    if (limit >= target) {
        return PushStep{-1, target};
    }
    std::optional<PushStep> step;
    Real strongest = min_pivot;
    for (const Index i : candidates) {
        const auto [margin, pivot] = marginAndPivot(i);
        if (pivot > strongest && margin / pivot <= limit) {
            strongest = pivot;
            step = PushStep{i, margin / pivot};
        }
    }
    return step;
}

std::optional<std::vector<BasisStatus>> pushCrossoverBasis(
    const LpProblem& lp, const SparseMatrix& matrix, std::span<const Real> primal,
    std::span<const Real> row_prices, std::vector<BasisStatus> basis, const Deadline& deadline,
    BarrierSolver::CrossoverStats& stats) {
    const Index m = lp.num_rows;
    const Index n = lp.num_cols;
    const Index total = n + m;
    if (m == 0 || std::ssize(row_prices) != m || deadline.passed()) {
        return std::nullopt;
    }
    std::vector<Real> lower = lp.col_lower;
    std::vector<Real> upper = lp.col_upper;
    lower.insert(lower.end(), lp.row_lower.begin(), lp.row_lower.end());
    upper.insert(upper.end(), lp.row_upper.begin(), lp.row_upper.end());
    std::vector<Real> values(static_cast<size_t>(total));
    std::ranges::copy(primal, values.begin());
    lp.matrix.multiply(primal, std::span<Real>(values).subspan(n));

    // On [A | -I], the logical's reduced cost is its row price. Work in
    // minimization signs for both kinds of column.
    const Real sense = lp.sense == Sense::Minimize ? 1.0 : -1.0;
    std::vector<Real> reduced(static_cast<size_t>(total));
    matrix.multiplyTranspose(row_prices, reduced);
    std::vector<Real> dual_lower(static_cast<size_t>(total));
    std::vector<Real> dual_upper(static_cast<size_t>(total));
    std::vector<Index> basic;
    basic.reserve(m);
    std::vector<std::pair<Real, Index>> dual_pushes;
    constexpr Real kSnapTolerance = 1e-8;
    for (Index j = 0; j < total; ++j) {
        if (lower[j] > upper[j] || !isFinite(values[j]) || !isFinite(reduced[j])) {
            return std::nullopt;
        }
        values[j] = std::clamp(values[j], lower[j], upper[j]);
        const auto bound = nearestCrossoverBound(values[j], lower[j], upper[j]);
        if (bound.distance <= kSnapTolerance) {
            values[j] = bound.status == BasisStatus::AtUpper ? upper[j] : lower[j];
        }
        dual_lower[j] = values[j] == upper[j] ? -kInf : 0.0;
        dual_upper[j] = values[j] == lower[j] ? kInf : 0.0;
        const Real cost = j < n ? lp.obj[j] : 0.0;
        // Clipping an approximate IPM point to the complementary box can
        // change the implied objective. Cleanup will use the original one.
        reduced[j] = std::clamp(sense * (cost - reduced[j]), dual_lower[j], dual_upper[j]);
        if (basis[j] == BasisStatus::Basic) {
            if (reduced[j] != 0.0) {
                dual_pushes.emplace_back(-std::abs(reduced[j]), static_cast<Index>(basic.size()));
            }
            basic.push_back(j);
        }
    }
    std::ranges::sort(dual_pushes);
    // The tableau row and column of a push, and the solves behind them, go by
    // nonzero pattern: each vector is zero off its pattern, so a push costs the
    // entries it touches rather than the rows and columns of the LP (#1029).
    std::vector<Real> work(static_cast<size_t>(m));
    std::vector<Index> work_pattern;
    const auto clear = [](std::vector<Real>& dense, std::vector<Index>& pattern) {
        for (const Index i : pattern) {
            dense[i] = 0.0;
        }
        pattern.clear();
    };
    const auto largest = [](const std::vector<Real>& dense, std::span<const Index> pattern) {
        Real norm = 0.0;
        for (const Index i : pattern) {
            norm = std::max(norm, std::abs(dense[i]));
        }
        return norm;
    };
    const auto equationsHold = [&] {
        for (Index i = 0; i < m; ++i) {
            const auto row = lp.matrix.row(i);
            Real activity = 0.0;
            Real magnitude = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                const Real term = row.values[k] * values[row.indices[k]];
                activity += term;
                magnitude += std::abs(term);
            }
            const Real residual = activity - values[n + i];
            if (!isFinite(residual) || std::abs(residual) > 1e-6 * std::max(1.0, magnitude)) {
                return false;
            }
        }
        return true;
    };
    if (!equationsHold()) {
        return std::nullopt;
    }
    SparseLU lu;
    lu.setLowFillPivotSearch(true);
    lu.setMaxUpdates(300);
    // The product form's etas hold the whole column of each pivot, and over
    // the many pivots of a large LP they fill the solves (#1029).
    lu.setForrestTomlin(true);
    const auto factor = [&] {
        if (!lu.factorizeUntil(matrix, basic, deadline)) {
            return false;
        }
        ++stats.push_lu_factors;
        return true;
    };
    // Retry selection on fresh factors before changing the point or basis.
    const auto stableMove = [&](const auto& choose) -> std::optional<PushStep> {
        if (auto move = choose()) {
            return move;
        }
        return lu.numUpdates() > 0 && factor() ? choose() : std::nullopt;
    };
    const auto pivotsAgree = [](Real ftran, Real btran) {
        return isFinite(btran) && std::abs(ftran - btran) <= 1e-6 * std::abs(btran) + 1e-12;
    };
    std::vector<Real> tableau(static_cast<size_t>(total));
    std::vector<Index> tableau_pattern;
    std::vector<std::uint8_t> in_tableau(static_cast<size_t>(total));
    // The tableau row of the basis position that `work` holds the BTRAN of.
    const auto tableauRow = [&] {
        for (const Index j : tableau_pattern) {
            in_tableau[j] = 0;
        }
        clear(tableau, tableau_pattern);
        for (const Index i : work_pattern) {
            const Real price = work[i];
            if (price == 0.0) {
                continue;
            }
            const auto row = matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                const Index j = row.indices[k];
                if (in_tableau[j] == 0) {
                    in_tableau[j] = 1;
                    tableau_pattern.push_back(j);
                }
                tableau[j] += row.values[k] * price;
            }
        }
    };
    const auto transform = [&](Index j) {
        clear(work, work_pattern);
        const auto col = matrix.col(j);
        for (Index k = 0; k < col.size(); ++k) {
            work[col.indices[k]] += col.values[k];
            work_pattern.push_back(col.indices[k]);
        }
        lu.ftranSparse(work, work_pattern, SparseLU::Spike::Keep);
    };
    const auto exchange = [&](Index pos, Index entering) {
        if (!isFinite(work[pos]) || work[pos] == 0.0 || deadline.passed()) {
            return false;
        }
        lu.updateFromFtranColumn(pos, work, work_pattern, SparseLU::Spike::Keep);
        basis[basic[pos]] = BasisStatus::Free;
        basis[entering] = BasisStatus::Basic;
        basic[pos] = entering;
        return !lu.needsRefactorization() || factor();
    };

    std::vector<std::pair<Real, Index>> primal_pushes;
    try {
        if (std::ssize(basic) != m || !factor()) {
            return std::nullopt;
        }
        // A dual push zeros a basic reduced cost or exchanges that basic
        // column for the nonbasic column whose complementary bound blocks it.
        for (const auto& [weight, pos] : dual_pushes) {
            if (deadline.passed()) {
                return std::nullopt;
            }
            const Index leaving = basic[pos];
            const Real target = reduced[leaving];
            if (target == 0.0) {
                continue;
            }
            ++stats.dual_pushes;
            const Real direction = std::copysign(1.0, target);
            const auto move = stableMove([&]() -> std::optional<PushStep> {
                clear(work, work_pattern);
                work[pos] = 1.0;
                work_pattern.push_back(pos);
                lu.btranSparse(work, work_pattern);
                tableauRow();
                const auto choice = crossoverPushStep(
                    tableau_pattern, std::abs(target), largest(tableau, tableau_pattern),
                    [&](Index j) {
                        const Real slope = -direction * tableau[j];
                        const Real margin =
                            slope < 0.0 ? reduced[j] - dual_lower[j] : dual_upper[j] - reduced[j];
                        const Real pivot = basis[j] == BasisStatus::Basic ? 0.0 : std::abs(slope);
                        return std::pair{margin, pivot};
                    });
                if (choice && choice->blocker >= 0) {
                    transform(choice->blocker);
                    if (!pivotsAgree(work[pos], tableau[choice->blocker])) {
                        return std::nullopt;
                    }
                }
                return choice;
            });
            if (!move) {
                return std::nullopt;
            }
            const Real step = direction * move->distance;
            for (const Index j : tableau_pattern) {
                if (basis[j] != BasisStatus::Basic) {
                    reduced[j] =
                        std::clamp(reduced[j] - step * tableau[j], dual_lower[j], dual_upper[j]);
                }
            }
            reduced[leaving] -= step;
            if (move->blocker >= 0) {
                reduced[move->blocker] = 0.0;
                if (!exchange(pos, move->blocker)) {
                    return std::nullopt;
                }
                ++stats.dual_push_pivots;
            }
        }

        // Basic reduced costs are now zero. Move each interior nonbasic
        // value to a bound (or zero for a free column), pivoting if blocked.
        for (Index j = 0; j < total; ++j) {
            if (basis[j] != BasisStatus::Basic && values[j] != lower[j] && values[j] != upper[j]) {
                const auto bound = nearestCrossoverBound(values[j], lower[j], upper[j]);
                primal_pushes.emplace_back(-bound.distance, j);
            }
        }
        std::ranges::sort(primal_pushes);
        std::vector<Real> btran_work(static_cast<size_t>(m));
        std::vector<Index> btran_pattern;
        for (const auto& [weight, entering] : primal_pushes) {
            if (deadline.passed()) {
                return std::nullopt;
            }
            const auto bound =
                nearestCrossoverBound(values[entering], lower[entering], upper[entering]);
            Real goal = 0.0;
            if (bound.status == BasisStatus::AtLower) {
                goal = lower[entering];
            } else if (bound.status == BasisStatus::AtUpper) {
                goal = upper[entering];
            }
            const Real target = goal - values[entering];
            if (target == 0.0) {
                continue;
            }
            ++stats.primal_pushes;
            const Real direction = std::copysign(1.0, target);
            const auto move = stableMove([&]() -> std::optional<PushStep> {
                transform(entering);
                const auto choice = crossoverPushStep(
                    work_pattern, std::abs(target), largest(work, work_pattern), [&](Index pos) {
                        const Index j = basic[pos];
                        const Real slope = -direction * work[pos];
                        const Real margin =
                            slope < 0.0 ? values[j] - lower[j] : upper[j] - values[j];
                        return std::pair{margin, std::abs(slope)};
                    });
                if (choice && choice->blocker >= 0) {
                    clear(btran_work, btran_pattern);
                    btran_work[choice->blocker] = 1.0;
                    btran_pattern.push_back(choice->blocker);
                    lu.btranSparse(btran_work, btran_pattern);
                    const auto col = matrix.col(entering);
                    Real pivot = 0.0;
                    for (Index k = 0; k < col.size(); ++k) {
                        pivot += col.values[k] * btran_work[col.indices[k]];
                    }
                    if (!pivotsAgree(work[choice->blocker], pivot)) {
                        return std::nullopt;
                    }
                }
                return choice;
            });
            if (!move) {
                return std::nullopt;
            }
            const Real step = direction * move->distance;
            for (const Index pos : work_pattern) {
                const Index j = basic[pos];
                values[j] = std::clamp(values[j] - step * work[pos], lower[j], upper[j]);
            }
            if (move->blocker < 0) {
                values[entering] = goal;
                continue;
            }
            const Index leaving = basic[move->blocker];
            values[leaving] =
                direction * work[move->blocker] > 0.0 ? lower[leaving] : upper[leaving];
            values[entering] =
                std::clamp(values[entering] + step, lower[entering], upper[entering]);
            if (!exchange(move->blocker, entering)) {
                return std::nullopt;
            }
            ++stats.primal_push_pivots;
        }
    } catch (const std::runtime_error&) {
        // Let simplex handle the original rank-screened basis if a push
        // factor becomes singular.
        return std::nullopt;
    }
    if (!equationsHold()) {
        return std::nullopt;
    }
    for (Index j = 0; j < total; ++j) {
        if (basis[j] != BasisStatus::Basic) {
            basis[j] = nearestCrossoverBound(values[j], lower[j], upper[j]).status;
        }
    }
    return basis;
}

}  // namespace

// For the ray y and d = A^T y, getDualRay()'s alpha and beta (lp_solver.h),
// from the model's own numbers, with every product and sum in long double.
// The simplex's ray is tolerance-bound: its contract lets alpha - beta fall
// short of zero by 1e-6 of its terms. Here alpha - beta must exceed two
// margins together:
// - kGapRel of `terms`, the sum of the magnitudes of the terms of alpha and
//   beta, so a proof is not a sliver of the numbers it is made of;
// - a bound on the sums' own round-off, `rel` * `cancel`, with rel = eps *
//   (terms summed) and `cancel` counting each d_j's spread, the sum of its
//   |y_i a_ij|, times its larger finite bound: d_j can be the remainder of
//   a large cancellation, its sign the round-off's.
// A d_j within its own round-off, eps * (its terms + 1) * its spread, has
// no sign the sums can tell: it counts as zero, and twice its finite
// bounds' share goes into `cancel`, for its value and its error. That is
// the one place the check is not exact: such a d_j against an infinite
// bound may truly be a sliver off zero, at long double's precision. Any
// larger d_j that meets an infinite bound leaves d^T x unbounded below, so
// there is no proof, even when it is the noise of the double solve that
// produced y: a ray is only accepted where such noise meets finite bounds.
// Netlib cplex2's ray (#408), every column in [0, 1], has alpha - beta =
// 6.0e-5 against terms of 3.2e-2, and rel * cancel is far below either.
bool farkasRayProvesInfeasible(const LpProblem& lp, std::span<const Real> ray) {
    using Wide = long double;
    constexpr Wide kGapRel = 1e-9L;
    if (ray.size() != static_cast<std::size_t>(lp.num_rows)) {
        return false;
    }
    const auto nn = static_cast<std::size_t>(lp.num_cols);
    std::vector<Wide> d(nn, 0.0L);
    std::vector<Wide> spread(nn, 0.0L);
    std::vector<Index> summed(nn, 0);  // terms in d_j
    Wide beta = 0.0L;
    Wide terms = 0.0L;
    bool any = false;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Wide yi = ray[static_cast<std::size_t>(i)];
        if (!std::isfinite(yi)) {
            return false;
        }
        const Real side = yi > 0.0L ? lp.row_upper[i] : lp.row_lower[i];
        if (yi == 0.0L || !isFinite(side)) {
            continue;
        }
        any = true;
        beta += yi * side;
        terms += std::abs(yi * side);
        const auto rv = lp.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const auto j = static_cast<std::size_t>(rv.indices[k]);
            const Wide t = yi * rv.values[k];
            d[j] += t;
            spread[j] += std::abs(t);
            ++summed[j];
        }
    }
    if (!any) {
        return false;
    }
    // Every product and partial sum here rounds once at most per term, and
    // no sum runs over more terms than there are entries, rows and columns.
    constexpr Wide kEps = std::numeric_limits<Wide>::epsilon();
    const Wide rel = kEps * (static_cast<Wide>(lp.matrix.numNonzeros()) +
                             static_cast<Wide>(lp.num_rows) + static_cast<Wide>(lp.num_cols));
    Wide cancel = terms;
    Wide alpha = 0.0L;
    for (Index j = 0; j < lp.num_cols; ++j) {
        const auto uj = static_cast<std::size_t>(j);
        if (spread[uj] == 0.0L) {
            continue;
        }
        Wide reach = 0.0L;  // the larger finite |bound|
        if (isFinite(lp.col_lower[j])) {
            reach = std::abs(static_cast<Wide>(lp.col_lower[j]));
        }
        if (isFinite(lp.col_upper[j])) {
            reach = std::max(reach, std::abs(static_cast<Wide>(lp.col_upper[j])));
        }
        const Wide own = kEps * static_cast<Wide>(summed[uj] + 1) * spread[uj];
        if (std::abs(d[uj]) <= own) {
            cancel += 2.0L * spread[uj] * reach;
            continue;
        }
        cancel += spread[uj] * reach;
        const Real bound = d[uj] > 0.0L ? lp.col_lower[j] : lp.col_upper[j];
        if (!isFinite(bound)) {
            return false;
        }
        alpha += d[uj] * bound;
        terms += std::abs(d[uj] * bound);
    }
    return alpha - beta > kGapRel * terms + rel * cancel;
}

bool pointMeetsLp(const LpProblem& lp, std::span<const Real> x, Real tol) {
    using Wide = long double;
    if (x.size() != static_cast<std::size_t>(lp.num_cols)) {
        return false;
    }
    // A value is held to its sides less `err`, a bound on its own round-off,
    // so the miss is at most the allowance however the sums rounded. Written
    // so that a NaN fails it.
    const auto meets = [tol](Wide value, Wide err, Real lower, Real upper) {
        const auto allowed = [tol, err](Real side) {
            return static_cast<Wide>(tol) * std::max(1.0, std::abs(side)) - err;
        };
        return (!isFinite(lower) || lower - value <= allowed(lower)) &&
               (!isFinite(upper) || value - upper <= allowed(upper));
    };
    constexpr Wide kEps = std::numeric_limits<Wide>::epsilon();
    for (Index j = 0; j < lp.num_cols; ++j) {
        const Real value = x[static_cast<std::size_t>(j)];
        if (!std::isfinite(value) || !meets(value, 0.0L, lp.col_lower[j], lp.col_upper[j])) {
            return false;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto rv = lp.matrix.row(i);
        Wide activity = 0.0L;
        Wide mass = 0.0L;  // the sum of |a_ik x_k|
        for (Index k = 0; k < rv.size(); ++k) {
            const Wide t =
                static_cast<Wide>(rv.values[k]) * x[static_cast<std::size_t>(rv.indices[k])];
            activity += t;
            mass += std::abs(t);
        }
        // Each product and partial sum rounds once at most, by kEps of the
        // terms so far; the subtraction from a side once more.
        const Wide err = kEps * static_cast<Wide>(rv.size() + 2) * mass;
        if (!meets(activity, err, lp.row_lower[i], lp.row_upper[i])) {
            return false;
        }
    }
    return true;
}

bool BarrierSolver::runCrossover(bool probe_infeasibility, std::span<const Real> prices) {
    crossover_status_ = Status::Error;
    crossover_proved_infeasible_ = false;
    const auto deadline = deadline_.orStop(options_.stop_flag);
    const auto stopped_status = [&] {
        return deadline.remainingSeconds() == 0.0 ? Status::TimeLimit : Status::IterLimit;
    };
    std::optional<std::vector<BasisStatus>> basis;
    if (!deadline.passed()) {
        auto reduced_costs = getReducedCosts();
        if (presolve_active_) {
            // A multiplier on a tightened bound can price a removed row
            // rather than the original column bound.
            const auto& col_map = presolver_.colMapping();
            for (Index k = 0; k < presolved_.num_cols; ++k) {
                const Index j = col_map[k];
                if (original_.col_lower[j] != presolved_.col_lower[k] ||
                    original_.col_upper[j] != presolved_.col_upper[k]) {
                    reduced_costs[j] = 0.0;
                }
            }
        }
        if (!deadline.passed()) {
            basis = crossoverBasis(original_, primal_orig_, reduced_costs, deadline);
        }
    }
    if (!basis || deadline.passed()) {
        crossover_status_ = stopped_status();
        return false;
    }

    if (!prices.empty()) {
        const auto push_start = std::chrono::steady_clock::now();
        if (const auto matrix = DualSimplexSolver::makeBasisMatrix(original_.matrix, deadline)) {
            if (auto pushed = pushCrossoverBasis(original_, *matrix, primal_orig_, prices, *basis,
                                                 deadline, crossover_stats_)) {
                basis = std::move(pushed);
                crossover_stats_.pushed_basis = true;
            }
        }
        crossover_stats_.push_seconds =
            std::chrono::duration<Real>(std::chrono::steady_clock::now() - push_start).count();
        if (options_.verbose) {
            const auto& s = crossover_stats_;
            std::printf(
                "Crossover pushes: %d dual (%d pivots), %d primal (%d pivots), %d LU "
                "factors, %.2f s, %s.\n",
                s.dual_pushes, s.dual_push_pivots, s.primal_pushes, s.primal_push_pivots,
                s.push_lu_factors, s.push_seconds,
                s.pushed_basis ? "basis ready" : "basis unavailable");
        }
    }
    if (deadline.passed()) {
        crossover_status_ = stopped_status();
        return false;
    }

    // Phase 2: Basis cleanup using dual simplex.
    crossover_stats_.attempted = true;
    DualSimplexSolver ds;

    DualSimplexOptions ds_opts =
        options_.legacy_simplex ? DualSimplexOptions::legacy() : DualSimplexOptions{};
    // The warm box pass, on by default since #774, was measured on LP
    // sequences, not on a crossover basis: the clean-up keeps its warm path.
    // Likewise power-of-two Ruiz scaling, the default since #786, measured on
    // dual simplex solves only: the clean-up keeps Auto, unrounded. And the
    // final primal tolerance (#695): an Infeasible of it on a presolved LP is
    // for the caller to check, which a barrier's caller is not told of. The
    // refactor window is the 300 updates without the work trigger: the longer
    // one of #839 pivots a different path from a crossover basis, which cost
    // 11% over a Netlib panel (d6cube 3329 -> 9479 iterations).
    ds_opts.warm_box_phase1 = false;
    ds_opts.lu_work_refactor_ratio = 0.0;
    ds_opts.final_primal_tolerance = 0.0;
    ds_opts.scaling_strategy = ScalingStrategy::Auto;
    ds_opts.scaling_round_pow2 = false;
    ds_opts.stop_flag = options_.stop_flag;
    ds_opts.enable_scaling = true;
    ds_opts.deadline = deadline_;
    ds.setOptions(ds_opts);
    if (!ds.loadUntil(original_, deadline)) {
        crossover_status_ = stopped_status();
        return false;
    }
    ds.setVerbose(false);
    if (crossover_stats_.pushed_basis) {
        ds.lu_.setLowFillPivotSearch(true);
    }

    const auto acceptBasis = [&](const DualSimplexSolver& simplex, const LpResult& result) {
        primal_orig_ = simplex.getPrimalValues();
        basis_orig_ = simplex.getBasis();
        objective_ = result.objective;
        if (dualized_) {
            dual_orig_ = simplex.getDualValues();
            dualized_reduced_costs_ = simplex.getReducedCosts();
        }
    };
    // A cold dual simplex from the slack basis, within the time left and
    // 3 * (m + n) iterations: generous for a fresh LP, and a bound on its
    // runtime in a MIP node's context.
    const auto solveCold = [&](DualSimplexSolver& cold) -> LpResult {
        DualSimplexOptions cold_opts =
            options_.legacy_simplex ? DualSimplexOptions::legacy() : DualSimplexOptions{};
        cold_opts.final_primal_tolerance = 0.0;
        cold_opts.lu_work_refactor_ratio = 0.0;  // as the clean-up's (#839)
        cold_opts.scaling_strategy = ScalingStrategy::Auto;
        cold_opts.scaling_round_pow2 = false;
        cold_opts.stop_flag = options_.stop_flag;
        cold_opts.deadline = deadline_;
        cold.setOptions(cold_opts);
        if (!cold.loadUntil(original_, deadline)) {
            return {stopped_status(), 0.0, 0};
        }
        cold.setVerbose(false);
        const Int dim_sum =
            static_cast<Int>(original_.num_rows) + static_cast<Int>(original_.num_cols);
        cold.setIterationLimit(3 * dim_sum);
        return cold.solve();
    };
    const auto proves = [&](const DualSimplexSolver& simplex, const LpResult& r) {
        return r.status == Status::Infeasible &&
               farkasRayProvesInfeasible(original_, simplex.getDualRay());
    };
    auto result = solveCrossoverBasis(ds, *basis);
    const auto starts = ds.basisStartStats();
    crossover_stats_.singular_recovery = starts.singular_recovery;
    crossover_stats_.cold_fallback = starts.cold_start;
    crossover_iters_ = result.iterations;
    crossover_status_ = result.status;

    if (result.status == Status::Optimal) {
        // A warm start from a barrier point that stopped short can land
        // within the simplex's tolerance of an LP that is infeasible by far
        // less, where no pivot sees a row miss by more than kPrimalTol:
        // Netlib cplex2 misses by 1.6e-11 at best, proven by a Farkas ray
        // with |y|_1 = 4.4e6, and the warm optimum by 1e-9 (#408). A cold
        // run approaches from the slack basis; its ray, if rigorous, is
        // the verdict, and otherwise the warm optimum stands. A warm run
        // that already started from the slack basis was that run.
        //
        // Where the optimum meets the LP itself, not only the simplex's
        // tolerance, the cold run is left out (#1031): on feasible LPs it
        // found nothing and could cost more than the solve. With y a ray and
        // d = A^T y, a point that misses no row or bound by more than
        // t max(1, |side|) bounds the ray's gap by t times the sum of
        // |y_i| max(1, |side_i|) and |d_j| max(1, |bound_j|). The probe's ray
        // on cplex2 has a gap of 1.68e-11 of that sum, so no point of cplex2
        // passes kProbeSkipTol. This is a policy, not a proof: the Farkas
        // recheck weighs sides without the max(1, .), so an LP whose ray's
        // gap is a smaller share of that sum, on sides near zero, can still
        // have a ray it would accept. Such an LP now ends Optimal on a point
        // within t of every side.
        constexpr Real kProbeSkipTol = 1e-11;
        const bool wants_probe = probe_infeasibility && !starts.cold_start && !deadline.passed();
        crossover_stats_.probe_skipped =
            wants_probe && options_.crossover_skip_probe &&
            pointMeetsLp(original_, ds.getPrimalValues(), kProbeSkipTol);
        if (wants_probe && !crossover_stats_.probe_skipped) {
            crossover_stats_.infeasibility_probe = true;
            DualSimplexSolver probe;
            const LpResult probed = solveCold(probe);
            crossover_stats_.probe_iterations = probed.iterations;
            if (proves(probe, probed)) {
                crossover_status_ = Status::Infeasible;
                crossover_proved_infeasible_ = true;
                return false;
            }
        }
        acceptBasis(ds, result);
        return true;
    }
    // A rigorous warm ray needs no cold run to stand.
    if (proves(ds, result)) {
        crossover_proved_infeasible_ = true;
        return false;
    }
    // No time left for a cold run. A warm proof of infeasibility or
    // unboundedness stands, even when the deadline passed as it ended.
    if (result.status != Status::Infeasible && result.status != Status::Unbounded) {
        if (result.status == Status::TimeLimit || deadline_.passed()) {
            crossover_status_ = Status::TimeLimit;
            return false;
        }
        if (deadline.stopped()) {
            crossover_status_ = Status::IterLimit;
            return false;
        }
    }

    // Crossover failed — fall back to cold dual simplex.
    crossover_stats_.cold_fallback = true;
    if (options_.verbose) {
        std::printf(
            "Crossover cleanup failed (status %d, %d iters), "
            "falling back to cold dual simplex.\n",
            static_cast<int>(result.status), result.iterations);
    }

    DualSimplexSolver ds_cold;
    const LpResult cold_result = solveCold(ds_cold);
    crossover_stats_.singular_recovery |= ds_cold.basisStartStats().singular_recovery;
    crossover_iters_ += cold_result.iterations;
    if (proves(ds_cold, cold_result)) {
        crossover_status_ = Status::Infeasible;
        crossover_proved_infeasible_ = true;
        return false;
    }
    // Keep a warm run's proof of infeasibility or unboundedness: a cold run
    // that only hits its iteration limit must not hide the contradiction.
    if (crossover_status_ != Status::Infeasible && crossover_status_ != Status::Unbounded) {
        crossover_status_ = cold_result.status;
    }

    if (cold_result.status == Status::Optimal) {
        acceptBasis(ds_cold, cold_result);
        return true;
    }

    return false;
}

// ============================================================================
// solve() — top-level entry point
// ============================================================================

LpResult BarrierSolver::solve() {
    last_error_.clear();
    gondzio_corrections_ = 0;
    crossover_iters_ = 0;
    crossover_stats_ = {};
    used_gpu_ = false;
    used_algorithm_ = BarrierAlgorithm::Auto;
    used_homogeneous_ = false;
    // The edits' deferred transform, outside the solve clock as load()'s is.
    if (loaded_ && transform_stale_) {
        rebuildTransform();
    }
    deadline_ = Deadline::after(options_.max_solve_seconds);
    if (!loaded_) {
        status_ = Status::Error;
        last_error_ = "Barrier solver has no loaded problem.";
        return {status_, 0.0, 0, 0.0};
    }

    if (!transformed_ok_) {
        status_ = transformed_infeasible_ ? Status::Infeasible : Status::Error;
        if (status_ == Status::Error) {
            last_error_ = "Barrier standard-form transformation failed.";
        }
        return {status_, 0.0, 0, 0.0};
    }

    std::vector<Real> z, y, s;
    Int iters = 0;

    const BarrierIpmOutcome outcome = solveStandardForm(z, y, s, iters);

    auto clearSolution = [&] {
        dual_orig_.clear();
        dualized_reduced_costs_.clear();
        reduced_costs_std_.clear();
        primal_orig_.clear();
        basis_orig_.clear();
        objective_ = 0.0;
    };
    auto limitReached = [&](Status limit, Int iterations) {
        clearSolution();
        status_ = limit;
        iterations_ = iterations;
        last_error_.clear();
        if (options_.verbose && limit == Status::TimeLimit) {
            std::printf("Barrier: time limit of %g s reached.\n", options_.max_solve_seconds);
        }
        return LpResult{status_, objective_, iterations_, 0.0};
    };
    if (outcome == BarrierIpmOutcome::TimeLimit) {
        return limitReached(Status::TimeLimit, iters);
    }

    // Interpret any certificate in the original orientation. A certificate
    // of dual infeasibility means infeasible or unbounded, so the LP's own
    // feasibility settles it: the same solve with a zero objective, which
    // cannot meet a dual ray (c'z = 0), ends Optimal on a feasible LP, so
    // this one is Unbounded, or Infeasible on its Farkas ray.
    if (outcome == BarrierIpmOutcome::PrimalInfeasible ||
        outcome == BarrierIpmOutcome::DualInfeasible) {
        clearSolution();
        iterations_ = iters;
        last_error_.clear();
        status_ = Status::Infeasible;
        const bool original_dual_infeasible =
            (outcome == BarrierIpmOutcome::DualInfeasible) != dualized_;
        if (original_dual_infeasible) {
            if (deadline_.orStop(options_.stop_flag).stopped()) {
                return limitReached(Status::IterLimit, iters);
            }
            if (deadline_.passed()) {
                return limitReached(Status::TimeLimit, iters);
            }
            LpProblem feasibility = original_;
            std::fill(feasibility.obj.begin(), feasibility.obj.end(), 0.0);
            feasibility.obj_offset = 0.0;
            BarrierOptions fopts = options_;
            fopts.crossover = false;
            if (dualized_) {
                // Its dual remains compact and has b = 0. In that form
                // z = 0 is feasible, so it cannot issue the certificate
                // that would recursively need another feasibility check.
                fopts.dualize = BarrierDualize::On;
                fopts.homogeneous = true;
            }
            BarrierSolver check;
            check.setOptions(fopts);
            check.load(feasibility);
            if (deadline_.orStop(options_.stop_flag).stopped()) {
                return limitReached(Status::IterLimit, iters);
            }
            fopts.max_solve_seconds = deadline_.remainingSeconds();
            if (fopts.max_solve_seconds == 0.0) {
                return limitReached(Status::TimeLimit, iters);
            }
            check.setOptions(fopts);
            const LpResult f = check.solve();
            iterations_ += f.iterations;
            if (options_.verbose) {
                std::printf("HSD: dual ray; zero-objective solve ends %s\n",
                            f.status == Status::Optimal      ? "Optimal: unbounded"
                            : f.status == Status::Infeasible ? "Infeasible"
                                                             : "neither");
            }
            if (f.status == Status::TimeLimit) {
                return limitReached(Status::TimeLimit, iterations_);
            }
            if (f.status == Status::IterLimit) {
                return limitReached(Status::IterLimit, iterations_);
            }
            if (f.status == Status::Optimal) {
                status_ = Status::Unbounded;
            } else if (f.status != Status::Infeasible) {
                status_ = Status::Error;
                last_error_ =
                    "Barrier HSD: dual infeasible, but primal feasibility was not settled.";
            }
        }
        return {status_, objective_, iterations_, 0.0};
    }

    if (outcome == BarrierIpmOutcome::Failed) {
        if (options_.stop_flag != nullptr && options_.stop_flag->load(std::memory_order_relaxed)) {
            return limitReached(Status::IterLimit, iters);
        }
        clearSolution();
        status_ = Status::Error;
        objective_ = 0.0;
        iterations_ = iters;
        if (last_error_.empty()) {
            last_error_ = "Barrier solve failed.";
        }
        return {status_, objective_, iterations_, 0.0};
    }

    std::vector<Real> crossover_prices;
    reconstructOriginalSolution(
        z, y, options_.crossover && options_.crossover_pushes ? &crossover_prices : nullptr);
    const bool near_optimal = outcome == BarrierIpmOutcome::NearOptimal;
    const bool feasible = checkOriginalPrimalFeasibility(primal_orig_);
    objective_ = computeOriginalObjective(original_, primal_orig_);
    const Real dual_objective = (original_.sense == Sense::Minimize ? -1.0 : 1.0) * scaled_obj_;
    const Real objective_tol = std::max(1e-6, options_.primal_dual_tol) *
                               std::max({1.0, std::abs(objective_), std::abs(dual_objective)});
    const bool objectives_match =
        !dualized_ || (isFinite(objective_) && isFinite(dual_objective) &&
                       std::abs(objective_ - dual_objective) <= objective_tol);
    // A point short of tolerance, or one that misses an original row once
    // unscaled, can still start crossover, which then proves optimality by
    // simplex. Without crossover it is an error.
    const bool needs_crossover = near_optimal || !feasible || !objectives_match;
    auto fail = [&](const char* reason) {
        clearSolution();
        status_ = Status::Error;
        objective_ = 0.0;
        iterations_ = iters;
        last_error_ = reason;
        return LpResult{status_, objective_, iterations_, 0.0};
    };
    if (needs_crossover && !options_.crossover) {
        return fail(near_optimal ? "Barrier stopped short of tolerance and crossover is disabled."
                    : !feasible  ? "Barrier produced a primal-infeasible solution."
                                 : "Barrier primal and dual objectives disagree.");
    }

    if (!dualized_) {
        reduced_costs_std_ = std::move(s);
    }

    status_ = Status::Optimal;
    iterations_ = iters;
    last_error_.clear();

    // Run crossover to extract a basic feasible solution.
    if (options_.crossover) {
        const bool crossed = runCrossover(near_optimal, crossover_prices);
        if (options_.verbose && crossover_stats_.attempted) {
            std::printf(
                "Crossover: %d simplex iterations, singular-basis recovery %s, "
                "cold fallback %s.\n",
                crossover_iters_, crossover_stats_.singular_recovery ? "yes" : "no",
                crossover_stats_.cold_fallback ? "yes" : "no");
            if (crossover_stats_.infeasibility_probe) {
                std::printf("Crossover: infeasibility probe, %d simplex iterations.\n",
                            crossover_stats_.probe_iterations);
            } else if (crossover_stats_.probe_skipped) {
                std::printf(
                    "Crossover: infeasibility probe skipped, the point meets every side "
                    "to 1e-11 * max(1, |side|).\n");
            }
        } else if (options_.verbose) {
            std::printf("Crossover: stopped before simplex cleanup.\n");
        }
        iterations_ += crossover_stats_.probe_iterations;
        if (!crossed && crossover_proved_infeasible_) {
            // A rigorous Farkas ray outranks a point within tolerance.
            clearSolution();
            status_ = Status::Infeasible;
            iterations_ += crossover_iters_;
            if (options_.verbose) {
                std::printf("Crossover: simplex proved the LP infeasible.\n");
            }
        } else if (!crossed) {
            if (crossover_status_ == Status::Infeasible || crossover_status_ == Status::Unbounded) {
                // Simplex on the same LP contradicts the barrier's optimum,
                // so neither verdict is reported.
                return fail("Barrier optimum contradicted by crossover's simplex.");
            }
            const bool stopped = crossover_status_ == Status::IterLimit &&
                                 deadline_.orStop(options_.stop_flag).stopped();
            if (needs_crossover && (crossover_status_ == Status::TimeLimit || stopped)) {
                return limitReached(crossover_status_, iters + crossover_iters_);
            }
            if (needs_crossover) {
                return fail(
                    near_optimal ? "Barrier stopped short of tolerance and crossover failed."
                    : !feasible
                        ? "Barrier produced a primal-infeasible solution and crossover failed."
                        : "Barrier primal and dual objectives disagree and crossover failed.");
            }
            // Crossover failed but barrier itself converged.
            // Keep barrier solution with empty basis.
            basis_orig_.clear();
            if (options_.verbose) {
                std::printf("Crossover failed; barrier solution retained without basis.\n");
            }
        } else {
            iterations_ += crossover_iters_;
        }
    }

    // Work units must be a deterministic function of the computation
    // performed (barrier iterations x per-iteration cost), never wall-clock
    // time. Folding elapsed seconds into the work measure makes it
    // non-reproducible under machine load, which breaks the deterministic
    // concurrent-root race (the race sums every arm's work_units).
    double work = static_cast<double>(iters) * (4.0 * static_cast<double>(aeq_.numNonzeros()) +
                                                10.0 * static_cast<double>(aeq_.numRows()));

    return {status_, objective_, iterations_, work};
}

}  // namespace mipx
