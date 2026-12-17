#include "mipx/pdlp.h"

#include "lp_crossover.h"
#include "mipx/dual_simplex.h"
#include "pdlp_residual.h"
#include "pdlp_restart.h"
#include "pdlp_sum.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>

#ifdef MIPX_HAS_CUDA
// clang-format off
// Order matters: cuda_runtime_api.h defines cudaStream_t, used by pdlp_kernels.cuh.
#include <cuda_runtime_api.h>
#include <cusparse.h>
#include "pdlp_kernels.cuh"
// clang-format on
#endif

namespace mipx {

namespace {

using pdlp_detail::ConvergenceSum;
using pdlp_detail::EvaluationCadence;
using pdlp_detail::ProjectedErrors;
using pdlp_detail::RestartPolicy;

inline bool isFinite(Real v) {
    return std::isfinite(v);
}

inline Real l2Norm(std::span<const Real> v) {
    Real sum = 0.0;
    for (Real x : v)
        sum += x * x;
    return std::sqrt(sum);
}

inline Real infNorm(std::span<const Real> v) {
    Real max_abs = 0.0;
    for (Real x : v)
        max_abs = std::max(max_abs, std::abs(x));
    return max_abs;
}

inline Real dot(std::span<const Real> a, std::span<const Real> b) {
    Real s = 0.0;
    for (Index i = 0; i < static_cast<Index>(a.size()); ++i)
        s += a[i] * b[i];
    return s;
}

ConvergenceSum convergenceDot(std::span<const Real> a, std::span<const Real> b, Real offset = 0.0) {
    ConvergenceSum sum(offset);
    for (std::size_t i = 0; i < a.size(); ++i)
        sum.add(a[i] * b[i]);
    return sum;
}

Real convergenceDistance(std::span<const Real> a, std::span<const Real> b) {
    ConvergenceSum squared;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const Real delta = a[i] - b[i];
        squared.add(delta * delta);
    }
    return std::sqrt(squared.value());
}

struct PdlpTerminationNorms {
    Real objective = 0.0;
    Real bounds = 0.0;
};

inline PdlpTerminationNorms computeTerminationNorms(const LpProblem& problem,
                                                    PdlpOptimalityNorm norm_mode) {
    PdlpTerminationNorms norms;
    if (norm_mode == PdlpOptimalityNorm::LInf) {
        norms.objective = infNorm(problem.obj);
        for (Index i = 0; i < problem.num_rows; ++i) {
            const Real rl = problem.row_lower[i];
            const Real ru = problem.row_upper[i];
            if (isFinite(ru))
                norms.bounds = std::max(norms.bounds, std::abs(ru));
            if (isFinite(rl) && rl != ru)
                norms.bounds = std::max(norms.bounds, std::abs(rl));
        }
        return norms;
    }

    norms.objective = std::sqrt(convergenceDot(problem.obj, problem.obj).value());
    ConvergenceSum bound_sq;
    for (Index i = 0; i < problem.num_rows; ++i) {
        const Real rl = problem.row_lower[i];
        const Real ru = problem.row_upper[i];
        if (isFinite(ru))
            bound_sq.add(ru * ru);
        if (isFinite(rl) && rl != ru)
            bound_sq.add(rl * rl);
    }
    norms.bounds = std::sqrt(bound_sq.value());
    return norms;
}

inline bool timeLimitReached(const std::chrono::steady_clock::time_point start_time,
                             Real max_solve_seconds) {
    if (max_solve_seconds < 0.0)
        return false;
    const Real elapsed =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - start_time).count();
    return elapsed >= max_solve_seconds;
}

// ---------------------------------------------------------------------------
// Infeasibility / unboundedness certificate checks.
//
// Following Applegate et al. (2021) "Practical Large-Scale Linear Programming
// using Primal-Dual Hybrid Gradient" and Applegate et al. (2024)
// "Infeasibility detection with primal-dual hybrid gradient for large-scale
// linear programming": on an infeasible LP the dual iterates diverge along a
// Farkas ray, on an unbounded one the primal iterates along a primal ray, and
// so do the differences between iterates some steps apart. Both the iterates
// and their differences are tried as candidates.
//
// A candidate decides the status, so the checks are those of the
// LpSolver::getDualRay() and getPrimalRay() contracts, in the original space
// and relative to the terms involved (#239). Absolute tolerances on a
// normalized ray let rows and columns with tiny coefficients, scaled models
// and free columns pass rays that prove nothing.
//   - A sign-violating entry is dropped (set to zero) when it is below
//     kRayZeroTol of the ray's largest entry, and refutes the ray otherwise.
//     Dropping an entry changes the candidate, not the model, and the rest is
//     checked on what remains.
//   - An entry of A^T y (A r) that meets an infinite bound (side) must be
//     below kRayRelTol of the terms that make it up. Treating it as zero is
//     then exact for the model with that column's (row's) coefficients
//     perturbed by that much.
//   - The proof must hold by more than kRayMargin of its terms: alpha - beta
//     for a Farkas ray, -c^T r for a primal ray.
// ---------------------------------------------------------------------------

constexpr Real kRayZeroTol = 1e-9;
constexpr long double kRayRelTol = 1e-9L;
constexpr long double kRayMargin = 1e-9L;

/// Copy of \p v with its sign-violating entries dropped, or empty when one
/// is too large to drop or \p v is zero or not finite. \p violates(k, v_k)
/// tells whether entry k may not have the sign of v_k.
template <typename Violates>
std::vector<Real> dropSignNoise(std::span<const Real> v, Violates violates) {
    Real vmax = 0.0;
    for (Real e : v) {
        if (!std::isfinite(e))
            return {};
        vmax = std::max(vmax, std::abs(e));
    }
    if (vmax == 0.0)
        return {};
    std::vector<Real> out(v.begin(), v.end());
    for (Index k = 0; k < static_cast<Index>(out.size()); ++k) {
        if (out[k] != 0.0 && violates(k, out[k])) {
            if (std::abs(out[k]) > kRayZeroTol * vmax)
                return {};
            out[k] = 0.0;
        }
    }
    return out;
}

/// Whether \p y_in (original space, y_i > 0 towards row_upper_i) is a Farkas
/// certificate of infeasibility in the sense of LpSolver::getDualRay().
inline bool checkInfeasibilityCertificate(std::span<const Real> y_in, const LpProblem& problem) {
    const Index m = problem.num_rows;
    const Index n = problem.num_cols;
    if (m == 0 || static_cast<Index>(y_in.size()) != m)
        return false;
    const std::vector<Real> y = dropSignNoise(y_in, [&](Index i, Real v) {
        return v > 0.0 ? !isFinite(problem.row_upper[i]) : !isFinite(problem.row_lower[i]);
    });
    if (y.empty())
        return false;

    long double beta = 0.0L;
    long double mag = 0.0L;
    std::vector<long double> d(static_cast<size_t>(n), 0.0L);
    std::vector<long double> d_terms(static_cast<size_t>(n), 0.0L);
    for (Index i = 0; i < m; ++i) {
        const long double yi = y[i];
        if (yi == 0.0L)
            continue;
        const long double side = yi > 0.0L ? problem.row_upper[i] : problem.row_lower[i];
        beta += yi * side;
        mag += std::abs(yi * side);
        const auto rv = problem.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * yi;
            d[rv.indices[k]] += t;
            d_terms[rv.indices[k]] += std::abs(t);
        }
    }

    // alpha = min of d^T x over the column bounds.
    long double alpha = 0.0L;
    for (Index j = 0; j < n; ++j) {
        if (d[j] == 0.0L)
            continue;
        const Real bound = d[j] > 0.0L ? problem.col_lower[j] : problem.col_upper[j];
        if (isFinite(bound)) {
            alpha += d[j] * bound;
            mag += std::abs(d[j] * bound);
        } else if (std::abs(d[j]) > kRayRelTol * d_terms[j]) {
            return false;
        }
    }
    return alpha - beta > kRayMargin * mag && alpha - beta > 0.0L;
}

/// Whether \p x_in (original space) is a primal ray in the sense of
/// LpSolver::getPrimalRay().
inline bool checkUnboundednessCertificate(std::span<const Real> x_in, const LpProblem& problem) {
    const Index m = problem.num_rows;
    const Index n = problem.num_cols;
    if (n == 0 || static_cast<Index>(x_in.size()) != n)
        return false;
    const std::vector<Real> r = dropSignNoise(x_in, [&](Index j, Real v) {
        return v > 0.0 ? isFinite(problem.col_upper[j]) : isFinite(problem.col_lower[j]);
    });
    if (r.empty())
        return false;

    const long double sense = problem.sense == Sense::Minimize ? 1.0L : -1.0L;
    long double cr = 0.0L;
    long double c_terms = 0.0L;
    for (Index j = 0; j < n; ++j) {
        const long double t = sense * static_cast<long double>(problem.obj[j]) * r[j];
        cr += t;
        c_terms += std::abs(t);
    }
    if (!(cr < -kRayMargin * c_terms))
        return false;

    for (Index i = 0; i < m; ++i) {
        long double q = 0.0L;
        long double q_terms = 0.0L;
        const auto rv = problem.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double t = static_cast<long double>(rv.values[k]) * r[rv.indices[k]];
            q += t;
            q_terms += std::abs(t);
        }
        const bool blocked = (q > 0.0L && isFinite(problem.row_upper[i])) ||
                             (q < 0.0L && isFinite(problem.row_lower[i]));
        if (blocked && std::abs(q) > kRayRelTol * q_terms)
            return false;
    }
    return true;
}

/// Whether the LP has a point that holds every row to \p primal_tol, found
/// from the iterate \p x that diverges along the ray \p r_in (#246).
///
/// A ray proves unboundedness only together with a feasible point; an
/// infeasible LP whose recession cone has an improving direction has the
/// ray and no point. \p x itself is no witness: it runs off as x0 + t*r, so
/// the terms of its rows grow with t while their violations stay, and any
/// test relative to those terms passes in the end. The point is built from
/// p = x - alpha*r instead, with alpha the component of x along r, projected
/// onto the column bounds. Nothing else limits alpha: a limit taken from a
/// bound or row that holds at x drops to zero at an active one, and p is x
/// again. So p is bounded, but it may break a row the ray moves towards its
/// infinite side; the point tested is p + beta*r, with beta the least that
/// mends every such row (each entry of r points to an infinite column
/// bound, so the columns stay in theirs). Every row must hold there to
/// primal_tol relative to its terms at p and its side. The terms are those
/// at p, not p + beta*r: a ray entry or row move at noise level needs a huge
/// beta, which must not excuse the other rows. Neither is there a floor
/// relative to the largest row (as acceptsPoint() has), which would let one
/// row with large terms excuse all the others.
bool boundedPointHolds(std::span<const Real> x, std::span<const Real> r_in,
                       const LpProblem& problem, Real primal_tol) {
    const Index m = problem.num_rows;
    const Index n = problem.num_cols;
    const std::vector<Real> r = dropSignNoise(r_in, [&](Index j, Real v) {
        return v > 0.0 ? isFinite(problem.col_upper[j]) : isFinite(problem.col_lower[j]);
    });
    if (r.empty())
        return false;

    long double xr = 0.0L;
    long double rr = 0.0L;
    for (Index j = 0; j < n; ++j) {
        xr += static_cast<long double>(x[j]) * r[j];
        rr += static_cast<long double>(r[j]) * r[j];
    }
    const Real alpha = static_cast<Real>(xr / rr);
    std::vector<Real> p(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        p[j] = std::max(problem.col_lower[j], std::min(problem.col_upper[j], x[j] - alpha * r[j]));
    }

    // Row activity, its terms and the ray's move at p.
    std::vector<long double> ap(static_cast<size_t>(m));
    std::vector<long double> allow(static_cast<size_t>(m));
    std::vector<long double> q(static_cast<size_t>(m));
    long double beta = 0.0L;
    for (Index i = 0; i < m; ++i) {
        long double a = 0.0L;
        long double terms = 0.0L;
        long double qi = 0.0L;
        const auto rv = problem.matrix.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const long double s = static_cast<long double>(rv.values[k]) * p[rv.indices[k]];
            a += s;
            terms += std::abs(s);
            qi += static_cast<long double>(rv.values[k]) * r[rv.indices[k]];
        }
        const long double lo = problem.row_lower[i];
        const long double up = problem.row_upper[i];
        const long double side = a < lo ? lo : (a > up ? up : a);
        ap[i] = a;
        q[i] = qi;
        allow[i] = primal_tol * (terms + std::abs(side));
        const long double viol = a < lo ? lo - a : (a > up ? a - up : 0.0L);
        if (viol <= allow[i])
            continue;
        if (a < lo && qi > 0.0L)
            beta = std::max(beta, viol / qi);
        else if (a > up && qi < 0.0L)
            beta = std::max(beta, viol / -qi);
        else
            return false;
    }
    for (Index i = 0; i < m; ++i) {
        const long double a = ap[i] + beta * q[i];
        const long double viol = std::max(
            {0.0L, problem.row_lower[i] - a, a - static_cast<long double>(problem.row_upper[i])});
        if (!(viol <= allow[i]))
            return false;
    }
    return true;
}

/// Ray detection over the iterates, mapped to the original space by the
/// caller. Keeps the iterates of the previous check for their differences.
class RayDetector {
public:
    /// Status::Infeasible or Status::Unbounded when \p x or \p y (or its
    /// difference from the previous call) certifies it, with the ray in
    /// \p ray; Status::Error otherwise. A primal ray counts only with a
    /// point that holds the rows to \p primal_tol (boundedPointHolds()).
    Status check(const LpProblem& problem, std::span<const Real> x, std::span<const Real> y,
                 Real primal_tol, std::vector<Real>& ray) {
        Status found = Status::Error;
        if (tryCandidates(y, prev_y_, ray, /*trim_difference=*/true, [&](std::span<const Real> c) {
                return checkInfeasibilityCertificate(c, problem);
            })) {
            found = Status::Infeasible;
        } else if (tryCandidates(x, prev_x_, ray, /*trim_difference=*/false,
                                 [&](std::span<const Real> c) {
                                     return checkUnboundednessCertificate(c, problem) &&
                                            boundedPointHolds(x, c, problem, primal_tol);
                                 })) {
            found = Status::Unbounded;
        }
        prev_x_.assign(x.begin(), x.end());
        prev_y_.assign(y.begin(), y.end());
        return found;
    }

private:
    template <typename Check>
    static bool tryCandidates(std::span<const Real> cur, const std::vector<Real>& prev,
                              std::vector<Real>& ray, bool trim_difference, Check check) {
        if (check(cur)) {
            ray.assign(cur.begin(), cur.end());
            return true;
        }
        if (prev.size() != cur.size())
            return false;
        std::vector<Real> diff(cur.size());
        for (size_t k = 0; k < cur.size(); ++k)
            diff[k] = cur[k] - prev[k];
        if (check(diff) || (trim_difference && dropDifferenceNoise(diff) && check(diff))) {
            ray = std::move(diff);
            return true;
        }
        return false;
    }

    // A bounded dual component can fluctuate by round-off even as the other
    // components diverge. The resulting tiny difference can be the only term
    // of A^T y in a column with an infinite bound, so it fails even the
    // relative cancellation check (#526). Try omitting tiny entries from the
    // difference, then validate the whole new candidate in the original LP.
    static bool dropDifferenceNoise(std::span<Real> diff) {
        Real max_abs = 0.0;
        for (const Real value : diff) {
            if (!std::isfinite(value))
                return false;
            max_abs = std::max(max_abs, std::abs(value));
        }
        const Real tol = kRayZeroTol * max_abs;
        bool dropped = false;
        for (Real& value : diff) {
            if (value != 0.0 && std::abs(value) <= tol) {
                value = 0.0;
                dropped = true;
            }
        }
        return dropped;
    }

    std::vector<Real> prev_x_;
    std::vector<Real> prev_y_;
};

// Anderson acceleration (Type-I, safeguarded) for restart extrapolation.
//
// Reference: Walker & Ni (2011), "Anderson acceleration for fixed-point
// iterations"; Zhang, O'Donoghue, Boyd (2020), "Globally convergent
// type-I Anderson acceleration for non-smooth fixed-point iterations".
// ---------------------------------------------------------------------------

class AndersonAccelerator {
public:
    AndersonAccelerator() = default;

    void init(Int window_size, Index dim, Real regularization) {
        window_ = window_size;
        dim_ = dim;
        reg_ = regularization;
        count_ = 0;
        iterates_.resize(static_cast<size_t>(window_));
        residuals_.resize(static_cast<size_t>(window_));
        for (Int i = 0; i < window_; ++i) {
            iterates_[i].resize(static_cast<size_t>(dim_), 0.0);
            residuals_[i].resize(static_cast<size_t>(dim_), 0.0);
        }
    }

    void store(std::span<const Real> iterate, std::span<const Real> residual) {
        Int slot = count_ % window_;
        auto& xi = iterates_[slot];
        auto& ri = residuals_[slot];
        for (Index k = 0; k < dim_; ++k) {
            xi[k] = iterate[k];
            ri[k] = residual[k];
        }
        ++count_;
    }

    [[nodiscard]] bool extrapolate(std::span<Real> result) const {
        Int depth = std::min(count_, static_cast<Int>(window_));
        if (depth < 2)
            return false;

        const Int d = depth;
        std::vector<Real> gram(static_cast<size_t>(d * d), 0.0);

        auto slot_of = [&](Int i) -> Int { return static_cast<Int>((count_ - d + i) % window_); };

        for (Int i = 0; i < d; ++i) {
            const auto& ri = residuals_[slot_of(i)];
            for (Int j = i; j < d; ++j) {
                const auto& rj = residuals_[slot_of(j)];
                Real s = 0.0;
                for (Index k = 0; k < dim_; ++k)
                    s += ri[k] * rj[k];
                gram[i * d + j] = s;
                gram[j * d + i] = s;
            }
        }

        // Tikhonov regularization.
        Real trace = 0.0;
        for (Int i = 0; i < d; ++i)
            trace += gram[i * d + i];
        Real mu = reg_ * trace / static_cast<Real>(d);
        for (Int i = 0; i < d; ++i)
            gram[i * d + i] += mu;

        // Cholesky factorization of (G + mu*I).
        std::vector<Real> chol(static_cast<size_t>(d * d), 0.0);
        for (Int i = 0; i < d; ++i) {
            for (Int j = 0; j <= i; ++j) {
                Real s = gram[i * d + j];
                for (Int p = 0; p < j; ++p) {
                    s -= chol[i * d + p] * chol[j * d + p];
                }
                if (i == j) {
                    if (s <= 0.0)
                        return false;
                    chol[i * d + j] = std::sqrt(s);
                } else {
                    chol[i * d + j] = s / chol[j * d + j];
                }
            }
        }

        // Forward solve: L * z = e.
        std::vector<Real> z(static_cast<size_t>(d), 0.0);
        for (Int i = 0; i < d; ++i) {
            Real s = 1.0;
            for (Int p = 0; p < i; ++p)
                s -= chol[i * d + p] * z[p];
            z[i] = s / chol[i * d + i];
        }

        // Back solve: L^T * alpha = z.
        std::vector<Real> alpha(static_cast<size_t>(d), 0.0);
        for (Int i = d - 1; i >= 0; --i) {
            Real s = z[i];
            for (Int p = i + 1; p < d; ++p)
                s -= chol[p * d + i] * alpha[p];
            alpha[i] = s / chol[i * d + i];
        }

        // Normalize so sum(alpha) = 1.
        Real sum_alpha = 0.0;
        for (Int i = 0; i < d; ++i)
            sum_alpha += alpha[i];
        if (std::abs(sum_alpha) < 1e-15)
            return false;
        for (Int i = 0; i < d; ++i)
            alpha[i] /= sum_alpha;

        // Extrapolated iterate: x_aa = sum(alpha_i * x_i).
        for (Index k = 0; k < dim_; ++k)
            result[k] = 0.0;
        for (Int i = 0; i < d; ++i) {
            const auto& xi = iterates_[slot_of(i)];
            Real ai = alpha[i];
            for (Index k = 0; k < dim_; ++k) {
                result[k] += ai * xi[k];
            }
        }

        // Safeguard: accept only if the extrapolated residual is smaller
        // than the latest iterate's residual.
        Real aa_resid_sq = 0.0;
        for (Index k = 0; k < dim_; ++k) {
            Real r = 0.0;
            for (Int i = 0; i < d; ++i) {
                r += alpha[i] * residuals_[slot_of(i)][k];
            }
            aa_resid_sq += r * r;
        }

        Int latest = slot_of(d - 1);
        Real latest_resid_sq = 0.0;
        for (Index k = 0; k < dim_; ++k) {
            Real r = residuals_[latest][k];
            latest_resid_sq += r * r;
        }

        return aa_resid_sq < latest_resid_sq;
    }

    void reset() { count_ = 0; }

private:
    Int window_ = 0;
    Index dim_ = 0;
    Real reg_ = 1e-10;
    Int count_ = 0;
    std::vector<std::vector<Real>> iterates_;
    std::vector<std::vector<Real>> residuals_;
};

}  // namespace

Real pdlpBoundNorm(const LpProblem& problem, PdlpOptimalityNorm norm) {
    return computeTerminationNorms(problem, norm).bounds;
}

Real pdlpRowResidual(const LpProblem& problem, std::span<const Real> x, PdlpOptimalityNorm norm,
                     Real bound_norm_limit) {
    if (static_cast<Index>(x.size()) != problem.num_cols || !std::ranges::all_of(x, isFinite)) {
        return kInf;
    }
    ConvergenceSum violation_sq;
    Real violation_max = 0.0;
    for (Index i = 0; i < problem.num_rows; ++i) {
        const auto row = problem.matrix.row(i);
        ConvergenceSum activity;
        for (Index k = 0; k < row.size(); ++k) {
            activity.add(row.values[k] * x[row.indices[k]]);
        }
        const Real ax = activity.value();
        const Real violation = ax - std::clamp(ax, problem.row_lower[i], problem.row_upper[i]);
        violation_sq.add(violation * violation);
        violation_max = std::max(violation_max, std::abs(violation));
    }
    const Real residual =
        norm == PdlpOptimalityNorm::LInf ? violation_max : std::sqrt(violation_sq.value());
    return residual / (1.0 + std::min(pdlpBoundNorm(problem, norm), bound_norm_limit));
}

// ---------------------------------------------------------------------------
// load / buildScaledProblem
// ---------------------------------------------------------------------------

void PdlpSolver::load(const LpProblem& problem) {
    original_ = problem;
    loaded_ = true;
    status_ = Status::Error;
    objective_ = 0.0;
    iterations_ = 0;
    has_warm_start_ = false;
    primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
    dual_orig_.assign(static_cast<size_t>(original_.num_rows), 0.0);
    buildScaledProblem();
}

void PdlpSolver::setWarmStart(std::span<const Real> x, std::span<const Real> y) {
    warm_start_x_.assign(x.begin(), x.end());
    warm_start_y_.assign(y.begin(), y.end());
    has_warm_start_ = true;
}

void PdlpSolver::clearWarmStart() {
    warm_start_x_.clear();
    warm_start_y_.clear();
    has_warm_start_ = false;
}

// A model edit defers the scaling to the next solve() (#442): a batch of
// edits costs one rebuild, not one per call. The getters read the original
// model and the last solution, so only the basis goes now, as before.
void PdlpSolver::invalidateScaled() {
    basis_.clear();
    scaled_stale_ = true;
}

void PdlpSolver::buildScaledProblem() {
    scaled_stale_ = false;
    basis_.clear();
    const Index m = original_.num_rows;
    const Index n = original_.num_cols;

    obj_sign_ = (original_.sense == Sense::Minimize) ? 1.0 : -1.0;

    // Copy objective with sense normalization.
    cscaled_.resize(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        cscaled_[j] = obj_sign_ * original_.obj[j];
    }

    // Copy bounds (will be scaled below).
    scaled_col_lower_.assign(original_.col_lower.begin(), original_.col_lower.end());
    scaled_col_upper_.assign(original_.col_upper.begin(), original_.col_upper.end());
    scaled_row_lower_.assign(original_.row_lower.begin(), original_.row_lower.end());
    scaled_row_upper_.assign(original_.row_upper.begin(), original_.row_upper.end());

    // Initialize scales to 1.
    row_scale_.assign(static_cast<size_t>(m), 1.0);
    col_scale_.assign(static_cast<size_t>(n), 1.0);

    // Copy matrix data for in-place scaling.
    auto values_span = original_.matrix.csr_values();
    auto cols_span = original_.matrix.csr_col_indices();
    auto rows_span = original_.matrix.csr_row_starts();
    std::vector<Real> values(values_span.begin(), values_span.end());
    std::vector<Index> col_indices(cols_span.begin(), cols_span.end());
    std::vector<Index> row_starts(rows_span.begin(), rows_span.end());

    // Filter near-zero matrix entries when matrix_zero_tol > 0.
    if (options_.matrix_zero_tol > 0.0 && !values.empty()) {
        const Real tol = options_.matrix_zero_tol;
        Index write = 0;
        for (Index i = 0; i < m; ++i) {
            const Index old_start = row_starts[i];
            const Index old_end = row_starts[i + 1];
            row_starts[i] = write;
            for (Index k = old_start; k < old_end; ++k) {
                if (std::abs(values[k]) >= tol) {
                    values[write] = values[k];
                    col_indices[write] = col_indices[k];
                    ++write;
                }
            }
        }
        row_starts[m] = write;
        values.resize(static_cast<size_t>(write));
        col_indices.resize(static_cast<size_t>(write));
    }

    // Ruiz scaling: alternating row/col inf-norm equilibration.
    if (options_.do_ruiz_scaling && m > 0 && n > 0 && !values.empty()) {
        std::vector<Real> col_norm(static_cast<size_t>(n), 0.0);
        for (Index it = 0; it < options_.ruiz_iterations; ++it) {
            // Row scaling.
            for (Index i = 0; i < m; ++i) {
                Real row_max = 0.0;
                for (Index k = row_starts[i]; k < row_starts[i + 1]; ++k) {
                    row_max = std::max(row_max, std::abs(values[k]));
                }
                if (row_max <= 1e-12)
                    continue;
                Real scale = 1.0 / std::sqrt(row_max);
                row_scale_[i] *= scale;
                for (Index k = row_starts[i]; k < row_starts[i + 1]; ++k) {
                    values[k] *= scale;
                }
            }

            // Column scaling.
            std::fill(col_norm.begin(), col_norm.end(), 0.0);
            for (Index k = 0; k < static_cast<Index>(values.size()); ++k) {
                Index j = col_indices[k];
                col_norm[j] = std::max(col_norm[j], std::abs(values[k]));
            }
            for (Index j = 0; j < n; ++j) {
                if (col_norm[j] <= 1e-12)
                    continue;
                Real scale = 1.0 / std::sqrt(col_norm[j]);
                col_scale_[j] *= scale;
            }
            for (Index k = 0; k < static_cast<Index>(values.size()); ++k) {
                Index j = col_indices[k];
                if (col_norm[j] > 1e-12) {
                    values[k] *= 1.0 / std::sqrt(col_norm[j]);
                }
            }
        }
    }

    // Scale objective and bounds.
    for (Index j = 0; j < n; ++j) {
        cscaled_[j] *= col_scale_[j];
        if (isFinite(scaled_col_lower_[j]))
            scaled_col_lower_[j] /= col_scale_[j];
        if (isFinite(scaled_col_upper_[j]))
            scaled_col_upper_[j] /= col_scale_[j];
    }
    for (Index i = 0; i < m; ++i) {
        if (isFinite(scaled_row_lower_[i]))
            scaled_row_lower_[i] *= row_scale_[i];
        if (isFinite(scaled_row_upper_[i]))
            scaled_row_upper_[i] *= row_scale_[i];
    }

    scaled_a_ =
        SparseMatrix(m, n, std::move(values), std::move(col_indices), std::move(row_starts));

    // Build explicit A^T in CSR format (used by GPU path).
    buildTransposeCSR();

    // Pock-Chambolle diagonal preconditioning.
    sigma_base_.assign(static_cast<size_t>(m), 1.0);
    tau_base_.assign(static_cast<size_t>(n), 1.0);
    if (options_.do_pock_chambolle_scaling && m > 0 && n > 0) {
        std::vector<Real> row_sq(static_cast<size_t>(m), 0.0);
        std::vector<Real> col_sq(static_cast<size_t>(n), 0.0);
        auto vals = scaled_a_.csr_values();
        auto cols = scaled_a_.csr_col_indices();
        auto rows = scaled_a_.csr_row_starts();
        for (Index i = 0; i < m; ++i) {
            for (Index k = rows[i]; k < rows[i + 1]; ++k) {
                Real a = vals[k];
                Index j = cols[k];
                row_sq[i] += a * a;
                col_sq[j] += a * a;
            }
        }
        for (Index i = 0; i < m; ++i) {
            sigma_base_[i] = 1.0 / std::max(std::sqrt(row_sq[i]), 1e-8);
        }
        for (Index j = 0; j < n; ++j) {
            tau_base_[j] = 1.0 / std::max(std::sqrt(col_sq[j]), 1e-8);
        }
    }

    // Stage 3: Bound-objective rescaling (cuPDLPx style).
    objective_scale_ = 1.0;
    constraint_scale_ = 1.0;
    if (options_.do_bound_obj_rescaling && m > 0 && n > 0) {
        Real obj_norm_sq = 0.0;
        for (Index j = 0; j < n; ++j)
            obj_norm_sq += cscaled_[j] * cscaled_[j];
        objective_scale_ = 1.0 / (std::sqrt(obj_norm_sq) + 1.0);

        Real bnd_norm_sq = 0.0;
        for (Index i = 0; i < m; ++i) {
            if (isFinite(scaled_row_lower_[i]))
                bnd_norm_sq += scaled_row_lower_[i] * scaled_row_lower_[i];
            if (isFinite(scaled_row_upper_[i]))
                bnd_norm_sq += scaled_row_upper_[i] * scaled_row_upper_[i];
        }
        constraint_scale_ = 1.0 / (std::sqrt(bnd_norm_sq) + 1.0);

        for (Index j = 0; j < n; ++j)
            cscaled_[j] *= objective_scale_;
        for (Index i = 0; i < m; ++i) {
            if (isFinite(scaled_row_lower_[i]))
                scaled_row_lower_[i] *= constraint_scale_;
            if (isFinite(scaled_row_upper_[i]))
                scaled_row_upper_[i] *= constraint_scale_;
        }
        // Scale column bounds to keep the problem equivalent under the
        // substitution x = constraint_scale * x̃.
        for (Index j = 0; j < n; ++j) {
            if (isFinite(scaled_col_lower_[j]))
                scaled_col_lower_[j] *= constraint_scale_;
            if (isFinite(scaled_col_upper_[j]))
                scaled_col_upper_[j] *= constraint_scale_;
        }
    }

    // Precompute finite-bound arrays (inf → 0) for branchless GPU reductions.
    finite_col_lower_.resize(static_cast<size_t>(n));
    finite_col_upper_.resize(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        finite_col_lower_[j] = isFinite(scaled_col_lower_[j]) ? scaled_col_lower_[j] : 0.0;
        finite_col_upper_[j] = isFinite(scaled_col_upper_[j]) ? scaled_col_upper_[j] : 0.0;
    }
    finite_row_lower_.resize(static_cast<size_t>(m));
    finite_row_upper_.resize(static_cast<size_t>(m));
    row_constraint_type_.resize(static_cast<size_t>(m));
    for (Index i = 0; i < m; ++i) {
        Real rl = scaled_row_lower_[i];
        Real ru = scaled_row_upper_[i];
        finite_row_lower_[i] = isFinite(rl) ? rl : 0.0;
        finite_row_upper_[i] = isFinite(ru) ? ru : 0.0;
        if (rl == ru) {
            row_constraint_type_[i] = 0;  // equality
        } else if (!isFinite(rl)) {
            row_constraint_type_[i] = 1;  // upper-bound only
        } else if (!isFinite(ru)) {
            row_constraint_type_[i] = 2;  // lower-bound only
        } else {
            row_constraint_type_[i] = 3;  // ranged
        }
    }

    precond_primal_weight_ = options_.primal_weight;
}

void PdlpSolver::buildTransposeCSR() {
    // Build A^T in CSR format via standard CSR→CSC transpose.
    // A^T in CSR with n rows and m cols is equivalent to A in CSC.
    const Index m = scaled_a_.numRows();
    const Index n = scaled_a_.numCols();
    const Index nnz = scaled_a_.numNonzeros();

    auto vals = scaled_a_.csr_values();
    auto cols = scaled_a_.csr_col_indices();
    auto rows = scaled_a_.csr_row_starts();

    at_row_starts_.assign(static_cast<size_t>(n + 1), 0);
    at_col_indices_.resize(static_cast<size_t>(nnz));
    at_values_.resize(static_cast<size_t>(nnz));

    if (nnz == 0)
        return;

    // Count nnz per column of A (= nnz per row of A^T).
    for (Index k = 0; k < nnz; ++k) {
        ++at_row_starts_[static_cast<size_t>(cols[k] + 1)];
    }
    // Prefix sum.
    for (Index j = 1; j <= n; ++j) {
        at_row_starts_[j] += at_row_starts_[j - 1];
    }
    // Scatter.
    std::vector<Index> cursor(at_row_starts_.begin(), at_row_starts_.begin() + n);
    for (Index i = 0; i < m; ++i) {
        for (Index k = rows[i]; k < rows[i + 1]; ++k) {
            Index j = cols[k];
            Index pos = cursor[j]++;
            at_col_indices_[pos] = i;
            at_values_[pos] = vals[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Preconditioner refresh
// ---------------------------------------------------------------------------

void PdlpSolver::refreshPreconditioner(Real primal_weight) {
    const Index m = scaled_a_.numRows();
    const Index n = scaled_a_.numCols();
    if (!options_.do_pock_chambolle_scaling || m == 0 || n == 0)
        return;

    // Recompute Pock-Chambolle diagonal preconditioner from current matrix
    // norms. Records the primal_weight at refresh time so drift can be
    // tracked for the next potential refresh.
    std::vector<Real> row_sq(static_cast<size_t>(m), 0.0);
    std::vector<Real> col_sq(static_cast<size_t>(n), 0.0);
    auto vals = scaled_a_.csr_values();
    auto cols = scaled_a_.csr_col_indices();
    auto rows = scaled_a_.csr_row_starts();
    for (Index i = 0; i < m; ++i) {
        for (Index k = rows[i]; k < rows[i + 1]; ++k) {
            Real a = vals[k];
            Index j = cols[k];
            row_sq[i] += a * a;
            col_sq[j] += a * a;
        }
    }
    for (Index i = 0; i < m; ++i) {
        sigma_base_[i] = 1.0 / std::max(std::sqrt(row_sq[i]), 1e-8);
    }
    for (Index j = 0; j < n; ++j) {
        tau_base_[j] = 1.0 / std::max(std::sqrt(col_sq[j]), 1e-8);
    }
    precond_primal_weight_ = primal_weight;
}

// ---------------------------------------------------------------------------
// Power iteration for spectral norm estimate
// ---------------------------------------------------------------------------

Real PdlpSolver::estimateSpectralNorm() const {
    const Index n = scaled_a_.numCols();
    const Index m = scaled_a_.numRows();
    if (n == 0 || m == 0)
        return 1.0;

    std::mt19937 rng(42);
    std::normal_distribution<Real> dist(0.0, 1.0);

    std::vector<Real> x(static_cast<size_t>(n));
    for (auto& v : x)
        v = dist(rng);
    Real xnorm = l2Norm(x);
    if (xnorm < 1e-15)
        xnorm = 1.0;
    for (auto& v : x)
        v /= xnorm;

    std::vector<Real> y(static_cast<size_t>(m));
    std::vector<Real> x_new(static_cast<size_t>(n));

    Real sigma_sq = 1.0;
    for (Index iter = 0; iter < options_.sv_max_iter; ++iter) {
        scaled_a_.multiply(x, y);
        scaled_a_.multiplyTranspose(y, x_new);

        sigma_sq = dot(x, x_new);

        // Residual check: ||x_new - sigma_sq * x||.
        Real resid_sq = 0.0;
        for (Index j = 0; j < n; ++j) {
            Real d = x_new[j] - sigma_sq * x[j];
            resid_sq += d * d;
        }
        Real resid = std::sqrt(resid_sq);

        x.swap(x_new);
        xnorm = l2Norm(x);
        if (xnorm < 1e-15)
            break;
        for (auto& v : x)
            v /= xnorm;

        if (resid < options_.sv_tol * std::abs(sigma_sq))
            break;
    }
    return std::sqrt(std::max(sigma_sq, 1e-12));
}

// ---------------------------------------------------------------------------
// acceptsPoint — the pointwise test an Optimal point must also pass (#205)
//
// The termination test compares norms of the residual vectors with norms of
// c and of the row sides. One large entry of c or side hides an absolute
// violation elsewhere: forplan stopped 5.6% from its optimum, and an
// unbounded LP (#239) passed with a dual residual of 5e-6 relative to
// |c| = 1e5. A point is accepted only if, besides that test,
//   - every row holds to primal_tol relative to its own terms, |a_i||x| and
//     the side it violates;
//   - every column's reduced cost meets an infinite bound only by dual_tol
//     relative to its own terms, |c_j| and |a_j||y|; a finite bound takes
//     any reduced cost into the dual objective, so only these make the dual
//     bound invalid;
//   - the relative gap holds at the point given (polishing never tests it),
//     with sum_i |y_i| * violation_i added to it: y prices the row
//     violations into the objective. forplan's rows held to 6e-6 of their
//     terms, and its duals made that an objective 7e-4 from the optimum.
//     The reported objective is c^T x with the true c, so the reduced costs
//     the column test allows move only the dual bound; pricing them by |x|
//     as well rejected accurate points (modszk1, whose free columns sit far
//     from zero). Their signed sum r^T x is in pobj - dobj, though, and can
//     cancel the complementarity terms there: with r_U those reduced costs
//     (zero elsewhere), dobj is the exact bound for c - r_U, so
//     dobj + r_U^T x is the bound for c to first order, and the gap is held
//     to it as well (#429: in the original objective's units, a free
//     column's r^T x of -3.3e-4 hid a row slack priced at 4.7e-4, and
//     Optimal came back 2e-4 relative off).
// A row or column whose terms are all tiny would hold its round-off to its
// own size (brandy: a reduced cost of 1e-14 against terms of 1e-14), so each
// test also allows kPointFloor of the largest row's (column's) terms.
// The ratios do not change under the row, column and objective scaling, so
// they are computed on the scaled problem. The iterates keep x within its
// bounds and y sign-feasible by projection, so neither needs a test.
// ---------------------------------------------------------------------------

constexpr Real kPointFloor = 1e-4;

bool PdlpSolver::acceptsPoint(std::span<const Real> x, std::span<const Real> y) const {
    const Index m = scaled_a_.numRows();
    const Index n = scaled_a_.numCols();
    std::vector<Real> row_viol(static_cast<size_t>(m), 0.0);
    std::vector<Real> row_terms(static_cast<size_t>(m), 0.0);
    std::vector<Real> at_y(static_cast<size_t>(n), 0.0);
    std::vector<Real> col_terms(cscaled_.size());
    for (Index j = 0; j < n; ++j)
        col_terms[j] = std::abs(cscaled_[j]);
    ConvergenceSum dual_rows;
    for (Index i = 0; i < m; ++i) {
        const auto row = scaled_a_.row(i);
        Real ax = 0.0;
        Real ax_terms = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            const Real ax_k = row.values[k] * x[row.indices[k]];
            ax += ax_k;
            ax_terms += std::abs(ax_k);
            at_y[row.indices[k]] += row.values[k] * y[i];
            col_terms[row.indices[k]] += std::abs(row.values[k] * y[i]);
        }
        const Real side = std::clamp(ax, scaled_row_lower_[i], scaled_row_upper_[i]);
        row_viol[i] = std::abs(ax - side);
        row_terms[i] = ax_terms + std::abs(side);
        if (y[i] > 0.0)
            dual_rows.add(-y[i] * scaled_row_upper_[i]);
        else if (y[i] < 0.0)
            dual_rows.add(-y[i] * scaled_row_lower_[i]);
    }

    // How far the row violations the test allows can move the objective, to
    // first order: y is the optimum's sensitivity to the row sides.
    ConvergenceSum slack;
    const Real row_floor = kPointFloor * infNorm(row_terms);
    for (Index i = 0; i < m; ++i) {
        if (row_viol[i] > options_.primal_tol * (row_terms[i] + row_floor))
            return false;
        slack.add(std::abs(y[i]) * row_viol[i]);
    }

    ConvergenceSum primal_objective;
    ConvergenceSum dual_cols;
    ConvergenceSum unbounded_side;
    const Real col_floor = kPointFloor * infNorm(col_terms);
    for (Index j = 0; j < n; ++j) {
        primal_objective.add(cscaled_[j] * x[j]);
        const Real grad = cscaled_[j] + at_y[j];
        const Real lb = scaled_col_lower_[j];
        const Real ub = scaled_col_upper_[j];
        if ((grad > 0.0 && !isFinite(lb)) || (grad < 0.0 && !isFinite(ub))) {
            if (std::abs(grad) > options_.dual_tol * (col_terms[j] + col_floor))
                return false;
            unbounded_side.add(grad * x[j]);
        } else if (grad > 0.0) {
            dual_cols.add(grad * lb);
        } else if (grad < 0.0) {
            dual_cols.add(grad * ub);
        }
    }

    const Real obj_unscale = 1.0 / (objective_scale_ * constraint_scale_);
    dual_cols.merge(dual_rows);
    const Real pobj =
        primal_objective.scaledWithOffset(obj_sign_ * obj_unscale, original_.obj_offset);
    const Real dobj = dual_cols.scaledWithOffset(obj_sign_ * obj_unscale, original_.obj_offset);
    dual_cols.merge(unbounded_side);
    const Real dobj_first_order =
        dual_cols.scaledWithOffset(obj_sign_ * obj_unscale, original_.obj_offset);
    const Real gap = std::max(std::abs(pobj - dobj), std::abs(pobj - dobj_first_order));
    return gap + slack.value() * obj_unscale <=
           options_.optimality_tol * (1.0 + std::abs(pobj) + std::abs(dobj));
}

// ---------------------------------------------------------------------------
// solve — Halpern PDHG
// ---------------------------------------------------------------------------

LpResult PdlpSolver::solve() {
    if (loaded_ && scaled_stale_) {
        buildScaledProblem();
    }
    basis_.clear();
    if (!options_.crossover) {
        return solvePdhg();
    }

    const auto deadline = Deadline::after(options_.max_solve_seconds);
    const auto stop = deadline.orStop(options_.stop_flag);
    auto result = solvePdhg();
    if (result.status != Status::Optimal || stop.passed()) {
        return result;
    }
    const auto basis = crossoverBasis(original_, primal_orig_, getReducedCosts(), stop);
    if (!basis) {
        return result;
    }

    DualSimplexSolver simplex;
    auto options = options_.legacy_simplex ? DualSimplexOptions::legacy() : simplex.getOptions();
    // As the barrier's crossover: the warm box pass (on since #774) was not
    // measured on a crossover basis, nor was power-of-two Ruiz scaling (#786),
    // nor the final primal tolerance (#695), and the work trigger's longer
    // refactor window lost on the barrier's (#839).
    options.warm_box_phase1 = false;
    options.lu_work_refactor_ratio = 0.0;
    options.final_primal_tolerance = 0.0;
    options.scaling_strategy = ScalingStrategy::Auto;
    options.scaling_round_pow2 = false;
    options.deadline = deadline;
    options.stop_flag = options_.stop_flag;
    simplex.setOptions(options);
    simplex.setVerbose(false);
    if (!simplex.loadUntil(original_, stop)) {
        return result;
    }
    const auto cleanup = solveCrossoverBasis(simplex, *basis);
    result.iterations += cleanup.iterations;
    result.work_units += cleanup.work_units;
    const auto starts = simplex.basisStartStats();
    if (cleanup.status == Status::Optimal && !starts.cold_start && !starts.singular_recovery) {
        basis_ = simplex.getBasis();
        primal_orig_ = simplex.getPrimalValues();
        dual_orig_ = simplex.getDualValues();
        // PDLP reports y in the convention c + A^T y.
        for (auto& y : dual_orig_) {
            y = -y;
        }
        objective_ = result.objective = cleanup.objective;
    }
    return result;
}

LpResult PdlpSolver::solvePdhg() {
    restart_stats_ = {};
    if (!loaded_) {
        status_ = Status::Error;
        return {status_, 0.0, 0, 0.0};
    }

    auto t0 = std::chrono::steady_clock::now();

    const Index m = scaled_a_.numRows();
    const Index n = scaled_a_.numCols();

    // Trivial: no variables. Every row is then empty and holds only if its
    // range contains 0; presolve can leave such a row for the solver (#236).
    if (n == 0) {
        constexpr Real kEmptyRowTol = 1e-6;
        status_ = Status::Optimal;
        for (Index i = 0; i < original_.num_rows; ++i) {
            if (original_.row_lower[i] > kEmptyRowTol || original_.row_upper[i] < -kEmptyRowTol) {
                status_ = Status::Infeasible;
            }
        }
        objective_ = original_.obj_offset;
        iterations_ = 0;
        primal_orig_.assign(static_cast<size_t>(original_.num_cols), 0.0);
        dual_orig_.assign(static_cast<size_t>(original_.num_rows), 0.0);
        return {status_, objective_, 0, 0.0};
    }

    // Bounds-only LP (m == 0): clamp to bounds in cost-minimizing direction.
    if (m == 0) {
        primal_orig_.resize(static_cast<size_t>(n));
        bool unbounded = false;
        for (Index j = 0; j < n; ++j) {
            Real c = cscaled_[j];  // already obj_sign * obj * col_scale
            Real lb = scaled_col_lower_[j];
            Real ub = scaled_col_upper_[j];
            Real xj;
            if (c > 0.0) {
                if (!isFinite(lb)) {
                    unbounded = true;
                    break;
                }
                xj = lb;
            } else if (c < 0.0) {
                if (!isFinite(ub)) {
                    unbounded = true;
                    break;
                }
                xj = ub;
            } else {
                xj = isFinite(lb) ? lb : (isFinite(ub) ? ub : 0.0);
            }
            // Unscale (col_scale + constraint_scale).
            primal_orig_[j] = xj * col_scale_[j] / constraint_scale_;
        }
        if (unbounded) {
            status_ = Status::Unbounded;
            return {status_, 0.0, 0, 0.0};
        }
        dual_orig_.assign(static_cast<size_t>(original_.num_rows), 0.0);
        objective_ = convergenceDot(primal_orig_, original_.obj, original_.obj_offset).value();
        status_ = Status::Optimal;
        iterations_ = 0;
        return {status_, objective_, 0, 0.0};
    }

#ifdef MIPX_HAS_CUDA
    // GPU path: all iterate vectors stay on device.
    bool should_use_gpu = options_.use_gpu && !gpu_fallback_ && m >= options_.gpu_min_rows &&
                          scaled_a_.numNonzeros() >= options_.gpu_min_nnz && gpuAvailable();
    if (should_use_gpu) {
        return solveGpu();
    }
#endif

    // Step size from spectral norm estimate.
    Real spectral = estimateSpectralNorm();
    Real step = 0.998 / spectral;

    // Adaptive step size state (mipx's heuristic; see PdlpOptions).
    const bool adaptive = options_.adaptive_step;
    const Real step_initial = step;
    const Real step_lb = step_initial * options_.adaptive_step_min;
    const Real step_ub = step_initial * options_.adaptive_step_max;
    Real fpe_step_cap =
        pdlpPreconditionedNormStepCap(scaled_a_, tau_base_, sigma_base_, step_initial);

    // Primal weight initialization.
    Real primal_weight = options_.primal_weight;

    // Halpern PDHG state.
    EvaluationCadence cadence(options_);
    const Int first_interval = cadence.interval();
    RestartPolicy restart(options_, restart_stats_);

    std::vector<Real> current_x(static_cast<size_t>(n), 0.0);
    std::vector<Real> current_y(static_cast<size_t>(m), 0.0);
    std::vector<Real> initial_x(static_cast<size_t>(n), 0.0);
    std::vector<Real> initial_y(static_cast<size_t>(m), 0.0);
    std::vector<Real> pdhg_x(static_cast<size_t>(n), 0.0);
    std::vector<Real> pdhg_y(static_cast<size_t>(m), 0.0);
    std::vector<Real> reflected_x(static_cast<size_t>(n), 0.0);
    std::vector<Real> reflected_y(static_cast<size_t>(m), 0.0);

    std::vector<Real> at_current_y(static_cast<size_t>(n), 0.0);
    std::vector<Real> at_pdhg_y(static_cast<size_t>(n), 0.0);
    std::vector<Real> a_xrefl(static_cast<size_t>(m), 0.0);
    std::vector<Real> ax(static_cast<size_t>(m), 0.0);
    std::vector<Real> delta_y_vec(static_cast<size_t>(m), 0.0);
    std::vector<Real> at_delta_y(static_cast<size_t>(n), 0.0);
    auto fixedPointError = [&] {
        return pdlpFixedPointResidual(scaled_a_, pdhg_x, reflected_x, pdhg_y, reflected_y,
                                      tau_base_, sigma_base_, primal_weight,
                                      std::min(step, fpe_step_cap), delta_y_vec, at_delta_y);
    };

    // Previous A*reflected_x for the adaptive step size.
    std::vector<Real> prev_a_xrefl;
    std::vector<Real> prev_reflected_x;
    if (adaptive) {
        prev_a_xrefl.assign(static_cast<size_t>(m), 0.0);
        prev_reflected_x.assign(static_cast<size_t>(n), 0.0);
    }
    bool have_prev_iterate = false;

    // Initialize at origin unless warm-started below.
    // initial_x = current_x = 0, initial_y = current_y = 0.

    // Warm-start: scale original-space vectors into the PDLP scaled space.
    // Primal: x_scaled = x_orig / col_scale * constraint_scale.
    // Dual:   y_scaled = y_orig * objective_scale / (obj_sign * row_scale).
    if (has_warm_start_ && static_cast<Index>(warm_start_x_.size()) == original_.num_cols &&
        static_cast<Index>(warm_start_y_.size()) == original_.num_rows) {
        for (Index j = 0; j < n; ++j) {
            Real xj = warm_start_x_[j] / col_scale_[j] * constraint_scale_;
            current_x[j] = xj;
            initial_x[j] = xj;
        }
        for (Index i = 0; i < m; ++i) {
            Real yi = warm_start_y_[i] * objective_scale_ / (obj_sign_ * row_scale_[i]);
            current_y[i] = yi;
            initial_y[i] = yi;
        }
    }

    Int inner_count = 0;
    Int total_count = 0;

    Real initial_fpe = -1.0;
    Real last_trial_fpe = std::numeric_limits<Real>::infinity();

    // PI controller state.
    Real pw_error_sum = 0.0;
    Real pw_last_error = 0.0;
    Real best_primal_weight = primal_weight;
    Real best_pw_score = std::numeric_limits<Real>::infinity();

    // Precompute original-problem norms for relative termination.
    const PdlpTerminationNorms termination_norms =
        computeTerminationNorms(original_, options_.optimality_norm);
    const Real c_norm = termination_norms.objective;
    const Real bound_norm = std::min(termination_norms.bounds, options_.bound_norm_limit);

    bool converged = false;
    RayDetector ray_detector;

    // Anderson acceleration state.
    AndersonAccelerator aa;
    std::vector<Real> aa_iterate;
    std::vector<Real> aa_residual;
    std::vector<Real> aa_result;
    const bool use_aa = options_.anderson_acceleration && options_.anderson_window_size >= 2;
    if (use_aa) {
        const Index aa_dim = n + m;
        aa.init(options_.anderson_window_size, aa_dim, options_.anderson_regularization);
        aa_iterate.resize(static_cast<size_t>(aa_dim));
        aa_residual.resize(static_cast<size_t>(aa_dim));
        aa_result.resize(static_cast<size_t>(aa_dim));
    }

    // Projected primal and dual objectives in the original objective space.
    auto projectedObjectives = [&] {
        const Real scale = obj_sign_ / (objective_scale_ * constraint_scale_);
        const Real pobj =
            convergenceDot(cscaled_, pdhg_x).scaledWithOffset(scale, original_.obj_offset);

        // Dual objective via support function (scaled space).
        // dobj = -delta*_{[lb,ub]}(-grad) - delta*_{[rl,ru]}(y)
        // where delta*(z) = sup_{s in [l,u]} z*s = max(0,z)*u + min(0,z)*l.
        // Corrected dual objective: project reduced costs and dual values
        // to be sign-feasible, then compute dual function.
        // d(y) = sum_j col_term[j] + sum_i row_term[i] where:
        //   col_term[j] = g_j * lb_j if g_j > 0, g_j * ub_j if g_j < 0
        //   row_term[i] = -y_i * ru_i if y_i > 0, -y_i * rl_i if y_i < 0
        ConvergenceSum dual_cols;
        for (Index j = 0; j < n; ++j) {
            Real grad = cscaled_[j] + at_pdhg_y[j];
            Real lb = scaled_col_lower_[j];
            Real ub = scaled_col_upper_[j];
            // Project grad to dual-feasible region.
            if (!isFinite(lb))
                grad = std::min(grad, 0.0);
            if (!isFinite(ub))
                grad = std::max(grad, 0.0);
            if (grad > 0.0 && isFinite(lb))
                dual_cols.add(grad * lb);
            else if (grad < 0.0 && isFinite(ub))
                dual_cols.add(grad * ub);
        }
        ConvergenceSum dual_rows;
        for (Index i = 0; i < m; ++i) {
            Real yi = pdhg_y[i];
            Real rl = scaled_row_lower_[i];
            Real ru = scaled_row_upper_[i];
            // Project y to sign-feasible region.
            if (!isFinite(ru))
                yi = std::min(yi, 0.0);
            if (!isFinite(rl))
                yi = std::max(yi, 0.0);
            if (yi > 0.0 && isFinite(ru))
                dual_rows.add(-yi * ru);
            else if (yi < 0.0 && isFinite(rl))
                dual_rows.add(-yi * rl);
        }
        dual_cols.merge(dual_rows);
        const Real dobj = dual_cols.scaledWithOffset(scale, original_.obj_offset);

        return std::pair{pobj, dobj};
    };

    while (total_count < options_.max_iter) {
        if (timeLimitReached(t0, options_.max_solve_seconds)) {
            status_ = Status::TimeLimit;
            iterations_ = total_count;
            return {status_, 0.0, iterations_, 0.0};
        }
        if (options_.stop_flag != nullptr && options_.stop_flag->load(std::memory_order_relaxed)) {
            status_ = Status::IterLimit;
            iterations_ = total_count;
            return {status_, 0.0, iterations_, 0.0};
        }

        // Run a batch of Halpern PDHG iterations.
        const Int batch = std::min(cadence.interval(), options_.max_iter - total_count);
        for (Int k_offset = 1; k_offset <= batch; ++k_offset) {
            if (timeLimitReached(t0, options_.max_solve_seconds)) {
                status_ = Status::TimeLimit;
                iterations_ = total_count + k_offset - 1;
                return {status_, 0.0, iterations_, 0.0};
            }
            Real lambda = static_cast<Real>(inner_count + k_offset) /
                          static_cast<Real>(inner_count + k_offset + 1);

            // 1. A^T * current_y.
            scaled_a_.multiplyTranspose(current_y, at_current_y);

            // 2. Primal step + project + reflect + Halpern.
            for (Index j = 0; j < n; ++j) {
                Real tau = step * tau_base_[j] / primal_weight;
                Real temp = current_x[j] - tau * (cscaled_[j] + at_current_y[j]);
                pdhg_x[j] = std::clamp(temp, scaled_col_lower_[j], scaled_col_upper_[j]);
                reflected_x[j] = 2.0 * pdhg_x[j] - current_x[j];
                current_x[j] = lambda * reflected_x[j] + (1.0 - lambda) * initial_x[j];
            }

            // 3. A * reflected_x → a_xrefl.
            scaled_a_.multiply(reflected_x, a_xrefl);

            // 3b. Adaptive step size (mipx's grow/shrink heuristic, see
            // PdlpOptions): estimate a local Lipschitz constant from
            // consecutive reflected iterates and adjust the step within a
            // bounded range.
            if (adaptive && have_prev_iterate) {
                // ||A*(x_k - x_{k-1})||^2 weighted by sigma_base.
                Real a_diff_sq = 0.0;
                for (Index i = 0; i < m; ++i) {
                    Real d = a_xrefl[i] - prev_a_xrefl[i];
                    a_diff_sq += sigma_base_[i] * d * d;
                }
                // ||x_k - x_{k-1}||^2 weighted by 1/tau_base.
                Real x_diff_sq = 0.0;
                for (Index j = 0; j < n; ++j) {
                    Real d = reflected_x[j] - prev_reflected_x[j];
                    x_diff_sq += d * d / tau_base_[j];
                }
                if (x_diff_sq > 1e-30) {
                    // Local spectral norm estimate (preconditioned).
                    Real local_lip_sq = a_diff_sq / x_diff_sq;
                    // Shrink when the step exceeds 0.998/local_lip, else
                    // grow; the factors are adaptive_step_down/_up.
                    Real local_step = 0.998 / std::sqrt(std::max(local_lip_sq, 1e-30));
                    Real new_step;
                    if (step > local_step) {
                        // Step too large — shrink.
                        new_step = step * options_.adaptive_step_down;
                    } else {
                        // Step is safe — grow conservatively.
                        new_step = step * options_.adaptive_step_up;
                    }
                    step = std::clamp(new_step, step_lb, step_ub);
                }
            }
            if (adaptive) {
                std::copy(a_xrefl.begin(), a_xrefl.end(), prev_a_xrefl.begin());
                std::copy(reflected_x.begin(), reflected_x.end(), prev_reflected_x.begin());
                have_prev_iterate = true;
            }

            // 4. Dual step + proximal + reflect + Halpern.
            for (Index i = 0; i < m; ++i) {
                Real sigma = step * sigma_base_[i] * primal_weight;
                Real v = current_y[i] + sigma * a_xrefl[i];
                Real rl = scaled_row_lower_[i];
                Real ru = scaled_row_upper_[i];

                Real pdhg_yi;
                if (rl == ru) {
                    // Equality constraint.
                    pdhg_yi = v - sigma * rl;
                } else if (!isFinite(rl)) {
                    // Upper-bound only: y >= 0 after projection.
                    pdhg_yi = std::max(0.0, v - sigma * ru);
                } else if (!isFinite(ru)) {
                    // Lower-bound only: y <= 0 after projection.
                    pdhg_yi = std::min(0.0, v - sigma * rl);
                } else {
                    // Ranged constraint.
                    if (v >= sigma * ru)
                        pdhg_yi = v - sigma * ru;
                    else if (v <= sigma * rl)
                        pdhg_yi = v - sigma * rl;
                    else
                        pdhg_yi = 0.0;
                }
                pdhg_y[i] = pdhg_yi;
                reflected_y[i] = 2.0 * pdhg_yi - current_y[i];
                current_y[i] = lambda * reflected_y[i] + (1.0 - lambda) * initial_y[i];
            }
            // Use the projected and reflected points before the next step replaces them.
            if (options_.restart_first_step_anchor && initial_fpe < 0.0)
                initial_fpe = fixedPointError();
        }
        inner_count += batch;
        total_count += batch;

        // --- Fixed-point residual ‖z − T(z)‖_P for the restart decision ---
        const Real fpe = fixedPointError();

        if (initial_fpe < 0.0)
            initial_fpe = fpe;

        // --- Convergence check on pdhg_x, pdhg_y ---
        scaled_a_.multiply(pdhg_x, ax);

        // Primal residual.
        ConvergenceSum primal_resid_sq;
        Real primal_resid_max = 0.0;
        for (Index i = 0; i < m; ++i) {
            Real violation_scaled =
                ax[i] - std::clamp(ax[i], scaled_row_lower_[i], scaled_row_upper_[i]);
            Real violation = violation_scaled / (constraint_scale_ * row_scale_[i]);
            primal_resid_sq.add(violation * violation);
            primal_resid_max = std::max(primal_resid_max, std::abs(violation));
        }
        Real abs_primal_resid = std::sqrt(primal_resid_sq.value());
        Real rel_primal_resid = abs_primal_resid / (1.0 + bound_norm);
        Real rel_primal_resid_inf = primal_resid_max / (1.0 + bound_norm);

        // Refresh A^T * pdhg_y for convergence checks on the current iterate.
        scaled_a_.multiplyTranspose(pdhg_y, at_pdhg_y);
        ConvergenceSum dual_resid_sq;
        Real dual_resid_max = 0.0;
        for (Index j = 0; j < n; ++j) {
            Real grad = cscaled_[j] + at_pdhg_y[j];
            Real xj = pdhg_x[j];
            Real lb = scaled_col_lower_[j];
            Real ub = scaled_col_upper_[j];
            // At interior: grad should be 0.
            // At lower bound: grad >= 0.
            // At upper bound: grad <= 0.
            Real dr = 0.0;
            if (xj <= lb + 1e-12 && isFinite(lb)) {
                dr = std::min(grad, 0.0);
            } else if (xj >= ub - 1e-12 && isFinite(ub)) {
                dr = std::max(grad, 0.0);
            } else {
                dr = grad;
            }
            Real dr_orig = dr / (objective_scale_ * col_scale_[j]);
            dual_resid_sq.add(dr_orig * dr_orig);
            dual_resid_max = std::max(dual_resid_max, std::abs(dr_orig));
        }
        Real abs_dual_resid = std::sqrt(dual_resid_sq.value());
        Real rel_dual_resid = abs_dual_resid / (1.0 + c_norm);
        Real rel_dual_resid_inf = dual_resid_max / (1.0 + c_norm);
        const Real rel_primal_term = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                         ? rel_primal_resid_inf
                                         : rel_primal_resid;
        const Real rel_dual_term = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                       ? rel_dual_resid_inf
                                       : rel_dual_resid;

        const auto [pobj, dobj] = projectedObjectives();
        Real rel_gap = std::abs(pobj - dobj) / (1.0 + std::abs(pobj) + std::abs(dobj));

        const ProjectedErrors errors =
            restart.needsProjectedErrors()
                ? ProjectedErrors::measure(rel_primal_term, rel_dual_term, pobj, dobj)
                : ProjectedErrors{};
        cadence.observe(errors.kkt);
        const bool periodic_check = cadence.periodicCheck(total_count);
        if (options_.verbose && (total_count <= first_interval || periodic_check)) {
            std::printf(
                "PDLP %7d  pobj=% .8e  pinf=% .2e  dinf=% .2e  gap=% .2e  "
                "fpe=% .2e  pw=% .2e  step=% .2e\n",
                total_count, pobj, rel_primal_term, rel_dual_term, rel_gap, fpe, primal_weight,
                step);
        }

        if (rel_primal_term <= options_.primal_tol && rel_dual_term <= options_.dual_tol &&
            rel_gap <= options_.optimality_tol && acceptsPoint(pdhg_x, pdhg_y)) {
            converged = true;
            break;
        }

        // --- Infeasibility / unboundedness detection ---
        // Check periodically (every 10 batches after an initial warm-up)
        // to avoid overhead. We unscale iterates to original space and
        // verify certificates.
        if (periodic_check) {
            // Unscale the iterates to the original space. The dual ray does
            // not depend on the objective, so unlike the dual values it does
            // not take obj_sign_: with it, no maximization was ever found
            // infeasible (#239).
            std::vector<Real> y_orig(static_cast<size_t>(m));
            Real inv_obj_sc = 1.0 / objective_scale_;
            for (Index i = 0; i < m; ++i) {
                y_orig[i] = pdhg_y[i] * row_scale_[i] * inv_obj_sc;
            }
            std::vector<Real> x_orig(static_cast<size_t>(n));
            Real inv_con_sc = 1.0 / constraint_scale_;
            for (Index j = 0; j < n; ++j) {
                x_orig[j] = pdhg_x[j] * col_scale_[j] * inv_con_sc;
            }
            std::vector<Real> ray;
            const Status found =
                ray_detector.check(original_, x_orig, y_orig, options_.primal_tol, ray);
            if (found != Status::Error) {
                status_ = found;
                iterations_ = total_count;
                (found == Status::Infeasible ? dual_orig_ : primal_orig_) = std::move(ray);
                double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double work = static_cast<double>(total_count) *
                              (4.0 * static_cast<double>(scaled_a_.numNonzeros()) +
                               2.0 * static_cast<double>(m + n));
                work += seconds * 1e-6;
                return {status_, 0.0, iterations_, work};
            }
        }

        // --- Restart decision ---
        const bool do_restart =
            restart.restart(total_count == first_interval, inner_count, total_count, fpe,
                            initial_fpe, last_trial_fpe, errors, total_count);
        last_trial_fpe = fpe;

        if (do_restart) {
            // PI controller for primal weight update.
            if (options_.update_primal_weight) {
                const Real primal_dist = convergenceDistance(pdhg_x, initial_x);
                const Real dual_dist = convergenceDistance(pdhg_y, initial_y);

                Real ratio_infeas =
                    (rel_primal_resid > 1e-15) ? rel_dual_resid / rel_primal_resid : 0.0;

                if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 &&
                    dual_dist < 1e12 && ratio_infeas > 1e-8 && ratio_infeas < 1e8) {
                    Real error =
                        std::log(dual_dist) - std::log(primal_dist) - std::log(primal_weight);
                    pw_error_sum = options_.pid_i_smooth * pw_error_sum + error;
                    Real delta_error = error - pw_last_error;
                    primal_weight *=
                        std::exp(options_.pid_kp * error + options_.pid_ki * pw_error_sum +
                                 options_.pid_kd * delta_error);
                    primal_weight = std::clamp(primal_weight, 1e-4, 1e8);
                    pw_last_error = error;

                    // Track best weight.
                    Real score = std::abs(std::log10(std::max(rel_dual_resid, 1e-15)) -
                                          std::log10(std::max(rel_primal_resid, 1e-15)));
                    if (score < best_pw_score) {
                        best_pw_score = score;
                        best_primal_weight = primal_weight;
                    }
                } else {
                    primal_weight = best_primal_weight;
                    pw_error_sum = 0.0;
                    pw_last_error = 0.0;
                }
            }

            // Preconditioner refresh when primal weight has drifted.
            if (options_.preconditioner_refresh && precond_primal_weight_ > 0.0) {
                Real drift = primal_weight / precond_primal_weight_;
                if (drift > options_.preconditioner_refresh_ratio ||
                    drift < 1.0 / options_.preconditioner_refresh_ratio) {
                    refreshPreconditioner(primal_weight);
                    fpe_step_cap = pdlpPreconditionedNormStepCap(scaled_a_, tau_base_, sigma_base_,
                                                                 step_initial);
                    if (options_.verbose) {
                        std::printf(
                            "PDLP preconditioner refresh at iter %d "
                            "(pw drift %.2e -> %.2e)\n",
                            total_count, precond_primal_weight_, primal_weight);
                    }
                }
            }

            // Restart iterates, possibly with Anderson acceleration.
            if (use_aa) {
                // Build concatenated iterate [pdhg_x; pdhg_y] and
                // residual [pdhg_x - initial_x; pdhg_y - initial_y].
                for (Index j = 0; j < n; ++j) {
                    aa_iterate[j] = pdhg_x[j];
                    aa_residual[j] = pdhg_x[j] - initial_x[j];
                }
                for (Index i = 0; i < m; ++i) {
                    aa_iterate[n + i] = pdhg_y[i];
                    aa_residual[n + i] = pdhg_y[i] - initial_y[i];
                }
                aa.store(aa_iterate, aa_residual);

                // Try Anderson extrapolation.
                bool aa_accepted = aa.extrapolate(aa_result);
                if (aa_accepted) {
                    // Use extrapolated point, projecting x onto bounds.
                    for (Index j = 0; j < n; ++j) {
                        Real xj =
                            std::clamp(aa_result[j], scaled_col_lower_[j], scaled_col_upper_[j]);
                        initial_x[j] = xj;
                        current_x[j] = xj;
                    }
                    for (Index i = 0; i < m; ++i) {
                        initial_y[i] = aa_result[n + i];
                        current_y[i] = aa_result[n + i];
                    }
                } else {
                    // Standard restart.
                    for (Index j = 0; j < n; ++j) {
                        initial_x[j] = pdhg_x[j];
                        current_x[j] = pdhg_x[j];
                    }
                    for (Index i = 0; i < m; ++i) {
                        initial_y[i] = pdhg_y[i];
                        current_y[i] = pdhg_y[i];
                    }
                }
            } else {
                // Standard restart (no AA).
                for (Index j = 0; j < n; ++j) {
                    initial_x[j] = pdhg_x[j];
                    current_x[j] = pdhg_x[j];
                }
                for (Index i = 0; i < m; ++i) {
                    initial_y[i] = pdhg_y[i];
                    current_y[i] = pdhg_y[i];
                }
            }
            inner_count = 0;
            initial_fpe = -1.0;
            last_trial_fpe = std::numeric_limits<Real>::infinity();
            have_prev_iterate = false;  // Reset adaptive state on restart.
        }
    }

    iterations_ = total_count;

    // -----------------------------------------------------------------------
    // Polishing phase (post-solve).
    //
    // After the main PDHG loop converges, one residual (primal or dual) may
    // be nearly tight while the other stalls. We run additional PDHG
    // iterations on the same problem, targeting the tighter polish
    // tolerances. This is not PDLP's feasibility polishing, which solves
    // separate zero-objective primal and dual feasibility problems. The polish reuses
    // the restart logic and primal weight controller from the main loop.
    // -----------------------------------------------------------------------
    if (converged && options_.enable_polishing) {
        // Check if either residual already meets the polish tolerance.
        // Re-evaluate current residuals (rel_primal_term / rel_dual_term
        // were computed just before exiting the main loop — reuse the
        // last-computed pdhg_x / pdhg_y which are still valid).
        scaled_a_.multiply(pdhg_x, ax);

        ConvergenceSum polish_primal_sq;
        Real polish_primal_max = 0.0;
        for (Index i = 0; i < m; ++i) {
            Real viol = ax[i] - std::clamp(ax[i], scaled_row_lower_[i], scaled_row_upper_[i]);
            Real v = viol / (constraint_scale_ * row_scale_[i]);
            polish_primal_sq.add(v * v);
            polish_primal_max = std::max(polish_primal_max, std::abs(v));
        }
        Real rp = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                      ? polish_primal_max / (1.0 + bound_norm)
                      : std::sqrt(polish_primal_sq.value()) / (1.0 + bound_norm);

        scaled_a_.multiplyTranspose(pdhg_y, at_pdhg_y);
        ConvergenceSum polish_dual_sq;
        Real polish_dual_max = 0.0;
        for (Index j = 0; j < n; ++j) {
            Real grad = cscaled_[j] + at_pdhg_y[j];
            Real xj = pdhg_x[j];
            Real lb = scaled_col_lower_[j];
            Real ub = scaled_col_upper_[j];
            Real dr = 0.0;
            if (xj <= lb + 1e-12 && isFinite(lb))
                dr = std::min(grad, 0.0);
            else if (xj >= ub - 1e-12 && isFinite(ub))
                dr = std::max(grad, 0.0);
            else
                dr = grad;
            Real dr_orig = dr / (objective_scale_ * col_scale_[j]);
            polish_dual_sq.add(dr_orig * dr_orig);
            polish_dual_max = std::max(polish_dual_max, std::abs(dr_orig));
        }
        Real rd = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                      ? polish_dual_max / (1.0 + c_norm)
                      : std::sqrt(polish_dual_sq.value()) / (1.0 + c_norm);

        bool needs_polish = rp > options_.polish_primal_tol || rd > options_.polish_dual_tol;

        if (needs_polish && !timeLimitReached(t0, options_.max_solve_seconds)) {
            if (options_.verbose) {
                std::printf("PDLP polish: entering polish phase  pinf=% .2e  dinf=% .2e\n", rp, rd);
            }
            // The converged point, kept unless polishing ends at a better one.
            const std::vector<Real> converged_x = pdhg_x;
            const std::vector<Real> converged_y = pdhg_y;

            // Continue PDHG from current iterate with polish tolerances.
            // Restart state is set from pdhg_x / pdhg_y.
            for (Index j = 0; j < n; ++j) {
                initial_x[j] = pdhg_x[j];
                current_x[j] = pdhg_x[j];
            }
            for (Index i = 0; i < m; ++i) {
                initial_y[i] = pdhg_y[i];
                current_y[i] = pdhg_y[i];
            }
            inner_count = 0;
            initial_fpe = -1.0;
            last_trial_fpe = std::numeric_limits<Real>::infinity();

            Int polish_count = 0;
            bool polish_converged = false;
            EvaluationCadence polish_cadence(options_);
            RestartPolicy polish_restart(options_, restart_stats_);

            while (polish_count < options_.polish_max_iter) {
                if (timeLimitReached(t0, options_.max_solve_seconds))
                    break;
                if (options_.stop_flag != nullptr &&
                    options_.stop_flag->load(std::memory_order_relaxed))
                    break;

                const Int batch =
                    std::min(polish_cadence.interval(), options_.polish_max_iter - polish_count);
                Int k_offset = 1;
                for (; k_offset <= batch; ++k_offset) {
                    if (timeLimitReached(t0, options_.max_solve_seconds))
                        break;
                    Real lambda = static_cast<Real>(inner_count + k_offset) /
                                  static_cast<Real>(inner_count + k_offset + 1);

                    scaled_a_.multiplyTranspose(current_y, at_current_y);
                    for (Index j = 0; j < n; ++j) {
                        Real tau = step * tau_base_[j] / primal_weight;
                        Real temp = current_x[j] - tau * (cscaled_[j] + at_current_y[j]);
                        pdhg_x[j] = std::clamp(temp, scaled_col_lower_[j], scaled_col_upper_[j]);
                        reflected_x[j] = 2.0 * pdhg_x[j] - current_x[j];
                        current_x[j] = lambda * reflected_x[j] + (1.0 - lambda) * initial_x[j];
                    }

                    scaled_a_.multiply(reflected_x, a_xrefl);

                    for (Index i = 0; i < m; ++i) {
                        Real sigma = step * sigma_base_[i] * primal_weight;
                        Real v = current_y[i] + sigma * a_xrefl[i];
                        Real rl = scaled_row_lower_[i];
                        Real ru = scaled_row_upper_[i];

                        Real pdhg_yi;
                        if (rl == ru) {
                            pdhg_yi = v - sigma * rl;
                        } else if (!isFinite(rl)) {
                            pdhg_yi = std::max(0.0, v - sigma * ru);
                        } else if (!isFinite(ru)) {
                            pdhg_yi = std::min(0.0, v - sigma * rl);
                        } else {
                            if (v >= sigma * ru)
                                pdhg_yi = v - sigma * ru;
                            else if (v <= sigma * rl)
                                pdhg_yi = v - sigma * rl;
                            else
                                pdhg_yi = 0.0;
                        }
                        pdhg_y[i] = pdhg_yi;
                        reflected_y[i] = 2.0 * pdhg_yi - current_y[i];
                        current_y[i] = lambda * reflected_y[i] + (1.0 - lambda) * initial_y[i];
                    }
                    if (options_.restart_first_step_anchor && initial_fpe < 0.0)
                        initial_fpe = fixedPointError();
                }
                const Int completed = k_offset - 1;
                polish_count += completed;
                total_count += completed;
                if (completed < batch)
                    break;  // The interrupted batch did not reach a check.
                inner_count += batch;

                // Fixed-point residual ‖z − T(z)‖_P, as in the main loop.
                const Real fpe = fixedPointError();
                if (initial_fpe < 0.0)
                    initial_fpe = fpe;

                // Convergence check with polish tolerances.
                scaled_a_.multiply(pdhg_x, ax);

                ConvergenceSum pr_sq;
                Real pr_max = 0.0;
                for (Index i = 0; i < m; ++i) {
                    Real viol =
                        ax[i] - std::clamp(ax[i], scaled_row_lower_[i], scaled_row_upper_[i]);
                    Real v = viol / (constraint_scale_ * row_scale_[i]);
                    pr_sq.add(v * v);
                    pr_max = std::max(pr_max, std::abs(v));
                }
                const Real rel_primal_resid_pol = std::sqrt(pr_sq.value()) / (1.0 + bound_norm);
                Real rp_now = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                  ? pr_max / (1.0 + bound_norm)
                                  : rel_primal_resid_pol;

                scaled_a_.multiplyTranspose(pdhg_y, at_pdhg_y);
                ConvergenceSum dr_sq;
                Real dr_max = 0.0;
                for (Index j = 0; j < n; ++j) {
                    Real grad = cscaled_[j] + at_pdhg_y[j];
                    Real xj = pdhg_x[j];
                    Real lb = scaled_col_lower_[j];
                    Real ub = scaled_col_upper_[j];
                    Real d = 0.0;
                    if (xj <= lb + 1e-12 && isFinite(lb))
                        d = std::min(grad, 0.0);
                    else if (xj >= ub - 1e-12 && isFinite(ub))
                        d = std::max(grad, 0.0);
                    else
                        d = grad;
                    Real d_orig = d / (objective_scale_ * col_scale_[j]);
                    dr_sq.add(d_orig * d_orig);
                    dr_max = std::max(dr_max, std::abs(d_orig));
                }
                const Real rel_dual_resid_pol = std::sqrt(dr_sq.value()) / (1.0 + c_norm);
                Real rd_now = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                  ? dr_max / (1.0 + c_norm)
                                  : rel_dual_resid_pol;

                ProjectedErrors errors;
                if (polish_restart.needsProjectedErrors()) {
                    const auto [pobj, dobj] = projectedObjectives();
                    errors = ProjectedErrors::measure(rp_now, rd_now, pobj, dobj);
                }
                polish_cadence.observe(errors.kkt);
                if (options_.verbose && polish_cadence.periodicCheck(polish_count)) {
                    std::printf(
                        "PDLP polish %7d  pinf=% .2e  dinf=% .2e  "
                        "fpe=% .2e\n",
                        polish_count, rp_now, rd_now, fpe);
                }

                if (rp_now <= options_.polish_primal_tol && rd_now <= options_.polish_dual_tol) {
                    polish_converged = true;
                    break;
                }

                // Restart decision (same logic as main loop).
                const bool do_restart =
                    polish_restart.restart(polish_count == batch, inner_count, polish_count, fpe,
                                           initial_fpe, last_trial_fpe, errors, total_count);
                last_trial_fpe = fpe;

                if (do_restart) {
                    if (options_.update_primal_weight) {
                        const Real pdist = convergenceDistance(pdhg_x, initial_x);
                        const Real ddist = convergenceDistance(pdhg_y, initial_y);

                        Real ratio = (rel_primal_resid_pol > 1e-15)
                                         ? rel_dual_resid_pol / rel_primal_resid_pol
                                         : 0.0;

                        if (pdist > 1e-16 && ddist > 1e-16 && pdist < 1e12 && ddist < 1e12 &&
                            ratio > 1e-8 && ratio < 1e8) {
                            Real err = std::log(ddist) - std::log(pdist) - std::log(primal_weight);
                            pw_error_sum = options_.pid_i_smooth * pw_error_sum + err;
                            Real de = err - pw_last_error;
                            primal_weight *=
                                std::exp(options_.pid_kp * err + options_.pid_ki * pw_error_sum +
                                         options_.pid_kd * de);
                            primal_weight = std::clamp(primal_weight, 1e-4, 1e8);
                            pw_last_error = err;
                        }
                    }

                    for (Index j = 0; j < n; ++j) {
                        initial_x[j] = pdhg_x[j];
                        current_x[j] = pdhg_x[j];
                    }
                    for (Index i = 0; i < m; ++i) {
                        initial_y[i] = pdhg_y[i];
                        current_y[i] = pdhg_y[i];
                    }
                    inner_count = 0;
                    initial_fpe = -1.0;
                    last_trial_fpe = std::numeric_limits<Real>::infinity();
                }
            }

            iterations_ = total_count;

            if (options_.verbose) {
                std::printf("PDLP polish: %s after %d iterations\n",
                            polish_converged ? "converged" : "exhausted budget", polish_count);
            }
            // Polishing tests the residuals only, and a budget it exhausts
            // leaves wherever it got to: forplan ended 7.7% from its
            // optimum (#205). Keep its point only if it passes everything
            // the converged point did.
            if (!polish_converged || !acceptsPoint(pdhg_x, pdhg_y)) {
                pdhg_x = converged_x;
                pdhg_y = converged_y;
            }
        }
    }

    if (converged) {
        // Reconstruct original solution.
        // x_pdlp lives in scaled space: x_scaled = x_orig / col_scale * constraint_scale.
        // Invert: x_orig = col_scale * x_pdlp / constraint_scale.
        primal_orig_.resize(static_cast<size_t>(original_.num_cols));
        Real inv_con_scale = 1.0 / constraint_scale_;
        for (Index j = 0; j < n; ++j) {
            Real xj = pdhg_x[j] * col_scale_[j] * inv_con_scale;
            if (isFinite(original_.col_lower[j]))
                xj = std::max(xj, original_.col_lower[j]);
            if (isFinite(original_.col_upper[j]))
                xj = std::min(xj, original_.col_upper[j]);
            primal_orig_[j] = xj;
        }
        // Dual: y_pdlp is scaled by row_scale * objective_scale.
        dual_orig_.resize(static_cast<size_t>(original_.num_rows));
        Real inv_obj_scale = 1.0 / objective_scale_;
        for (Index i = 0; i < m; ++i) {
            dual_orig_[i] = obj_sign_ * pdhg_y[i] * row_scale_[i] * inv_obj_scale;
        }

        // Compute objective from original primals.
        objective_ = convergenceDot(primal_orig_, original_.obj, original_.obj_offset).value();
        status_ = Status::Optimal;
    } else {
        status_ = timeLimitReached(t0, options_.max_solve_seconds) ? Status::TimeLimit
                                                                   : Status::IterLimit;
        objective_ = 0.0;
    }

    // Work units must be a deterministic function of the computation
    // performed (PDHG iterations x per-iteration cost), never wall-clock
    // time. Folding elapsed seconds into the work measure makes it
    // non-reproducible under machine load, which breaks the deterministic
    // concurrent-root race (the race sums every arm's work_units).
    double work =
        static_cast<double>(total_count) *
        (4.0 * static_cast<double>(scaled_a_.numNonzeros()) + 2.0 * static_cast<double>(m + n));
    return {status_, objective_, iterations_, work};
}

// ---------------------------------------------------------------------------
// GPU solve path
// ---------------------------------------------------------------------------

#ifdef MIPX_HAS_CUDA

namespace {

inline bool cudaOk(cudaError_t code) {
    return code == cudaSuccess;
}
inline bool cusparseOk(cusparseStatus_t code) {
    return code == CUSPARSE_STATUS_SUCCESS;
}

}  // namespace

bool PdlpSolver::gpuAvailable() {
    // A build for a GPU it has no device code for runs no kernel at all: each
    // launch fails, the iterates stay zero and the solve ends with objective
    // 0.0 (#192). Probe once, and fall back to the CPU path instead.
    static const bool available = [] {
        int count = 0;
        const bool ok =
            cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && probeKernels() == cudaSuccess;
        cudaGetLastError();  // leave no error behind for the next call
        return ok;
    }();
    return available;
}

LpResult PdlpSolver::solveGpu() {
    auto t0 = std::chrono::steady_clock::now();

    const Index m = scaled_a_.numRows();
    const Index n = scaled_a_.numCols();
    const Index nnz = scaled_a_.numNonzeros();
    const Index at_nnz = static_cast<Index>(at_values_.size());

    used_gpu_ = false;
    cudaGetLastError();  // so the check after the loop sees only this solve's

    // Arena layout: 14n + 13m + 5 doubles.
    // Iterate vectors (8n + 7m):
    //   current_x(n), current_y(m), initial_x(n), initial_y(m),
    //   pdhg_x(n), pdhg_y(m), reflected_x(n), reflected_y(m),
    //   at_y(n), a_xrefl(m), ax(m), delta_y(m), at_delta_y(n)
    // Constant vectors (4n + 4m):
    //   cscaled(n), col_lower(n), col_upper(n), tau_base(n),
    //   row_lower(m), row_upper(m), sigma_base(m)
    // Finite-bound arrays (2n + 2m):
    //   finite_col_lower(n), finite_col_upper(n),
    //   finite_row_lower(m), finite_row_upper(m)
    // Power iteration (2n + m): pi_x(n), pi_y(m), pi_x_new(n)
    // Scalars (5): scratch(1), lambda(1), inner_count(1 Int, 1-double slot),
    //              step(1), primal_weight(1)
    const size_t sn = static_cast<size_t>(n);
    const size_t sm = static_cast<size_t>(m);
    const size_t arena_doubles = 14 * sn + 13 * sm + 5;

    Real* d_arena = nullptr;
    if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_arena), arena_doubles * sizeof(Real)))) {
        // Fall back to the CPU path; gpu_fallback_ keeps solve() from coming
        // straight back here.
        struct ResetFallback {
            bool& flag;
            ~ResetFallback() { flag = false; }
        } reset{gpu_fallback_};
        gpu_fallback_ = true;
        return solvePdhg();
    }

    // Pointers into arena.
    Real* d_current_x = d_arena;
    Real* d_current_y = d_current_x + n;
    Real* d_initial_x = d_current_y + m;
    Real* d_initial_y = d_initial_x + n;
    Real* d_pdhg_x = d_initial_y + m;
    Real* d_pdhg_y = d_pdhg_x + n;
    Real* d_reflected_x = d_pdhg_y + m;
    Real* d_reflected_y = d_reflected_x + n;  // read by the fixed-point residual (#251)
    Real* d_at_y = d_reflected_y + m;
    Real* d_a_xrefl = d_at_y + n;
    Real* d_ax = d_a_xrefl + m;
    Real* d_delta_y = d_ax + m;
    Real* d_at_delta_y = d_delta_y + m;
    Real* d_cscaled = d_at_delta_y + n;
    Real* d_col_lower = d_cscaled + n;
    Real* d_col_upper = d_col_lower + n;
    Real* d_row_lower = d_col_upper + n;
    Real* d_row_upper = d_row_lower + m;
    Real* d_tau_base = d_row_upper + m;
    Real* d_sigma_base = d_tau_base + n;
    Real* d_finite_col_lower = d_sigma_base + m;
    Real* d_finite_col_upper = d_finite_col_lower + n;
    Real* d_finite_row_lower = d_finite_col_upper + n;
    Real* d_finite_row_upper = d_finite_row_lower + m;
    Real* d_pi_x = d_finite_row_upper + m;
    Real* d_pi_y = d_pi_x + n;
    Real* d_pi_x_new = d_pi_y + m;
    Real* d_scratch = d_pi_x_new + n;
    Real* d_lambda = d_scratch + 1;
    Int* d_inner_count = reinterpret_cast<Int*>(d_lambda + 1);
    // d_inner_count occupies 1 Int within a double-aligned slot; skip a full
    // double (not just sizeof(Int)) to keep subsequent Real* 8-byte aligned.
    Real* d_step = d_lambda + 2;  // skip lambda(1) + inner_count_slot(1)
    Real* d_primal_weight = d_step + 1;

    // Zero all iterate vectors (constants are overwritten by uploads below).
    cudaMemset(d_arena, 0, arena_doubles * sizeof(Real));

    // Warm-start: scale original-space vectors and upload to device.
    if (has_warm_start_ && static_cast<Index>(warm_start_x_.size()) == original_.num_cols &&
        static_cast<Index>(warm_start_y_.size()) == original_.num_rows) {
        std::vector<Real> ws_x(sn);
        std::vector<Real> ws_y(sm);
        for (Index j = 0; j < n; ++j) {
            ws_x[j] = warm_start_x_[j] / col_scale_[j] * constraint_scale_;
        }
        for (Index i = 0; i < m; ++i) {
            ws_y[i] = warm_start_y_[i] * objective_scale_ / (obj_sign_ * row_scale_[i]);
        }
        cudaMemcpy(d_current_x, ws_x.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
        cudaMemcpy(d_initial_x, ws_x.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
        cudaMemcpy(d_current_y, ws_y.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);
        cudaMemcpy(d_initial_y, ws_y.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);
    }

    // Upload constant vectors.
    cudaMemcpy(d_cscaled, cscaled_.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_lower, scaled_col_lower_.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_upper, scaled_col_upper_.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_lower, scaled_row_lower_.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_upper, scaled_row_upper_.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tau_base, tau_base_.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sigma_base, sigma_base_.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);

    // Upload finite-bound arrays.
    cudaMemcpy(d_finite_col_lower, finite_col_lower_.data(), sn * sizeof(Real),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_finite_col_upper, finite_col_upper_.data(), sn * sizeof(Real),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_finite_row_lower, finite_row_lower_.data(), sm * sizeof(Real),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_finite_row_upper, finite_row_upper_.data(), sm * sizeof(Real),
               cudaMemcpyHostToDevice);

    // Upload constraint type array (separate allocation for Int type).
    Int* d_row_constraint_type = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_row_constraint_type), sm * sizeof(Int));
    cudaMemcpy(d_row_constraint_type, row_constraint_type_.data(), sm * sizeof(Int),
               cudaMemcpyHostToDevice);

    std::vector<Real> primal_resid_scale(static_cast<size_t>(m), 0.0);
    for (Index i = 0; i < m; ++i) {
        primal_resid_scale[i] = 1.0 / (constraint_scale_ * row_scale_[i]);
    }
    std::vector<Real> dual_resid_scale(static_cast<size_t>(n), 0.0);
    for (Index j = 0; j < n; ++j) {
        dual_resid_scale[j] = 1.0 / (objective_scale_ * col_scale_[j]);
    }
    Real* d_primal_resid_scale = nullptr;
    Real* d_dual_resid_scale = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_primal_resid_scale), sm * sizeof(Real));
    cudaMalloc(reinterpret_cast<void**>(&d_dual_resid_scale), sn * sizeof(Real));
    cudaMemcpy(d_primal_resid_scale, primal_resid_scale.data(), sm * sizeof(Real),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_dual_resid_scale, dual_resid_scale.data(), sn * sizeof(Real),
               cudaMemcpyHostToDevice);

    // Upload A CSR to device.
    auto a_vals = scaled_a_.csr_values();
    auto a_cols = scaled_a_.csr_col_indices();
    auto a_rows = scaled_a_.csr_row_starts();

    Real* d_a_values = nullptr;
    Index* d_a_col_indices = nullptr;
    Index* d_a_row_starts = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_a_values), sizeof(Real) * nnz);
    cudaMalloc(reinterpret_cast<void**>(&d_a_col_indices), sizeof(Index) * nnz);
    cudaMalloc(reinterpret_cast<void**>(&d_a_row_starts), sizeof(Index) * (m + 1));
    cudaMemcpy(d_a_values, a_vals.data(), sizeof(Real) * nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_col_indices, a_cols.data(), sizeof(Index) * nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_row_starts, a_rows.data(), sizeof(Index) * (m + 1), cudaMemcpyHostToDevice);

    // Upload A^T CSR to device.
    Real* d_at_values = nullptr;
    Index* d_at_col_indices = nullptr;
    Index* d_at_row_starts = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_at_values), sizeof(Real) * at_nnz);
    cudaMalloc(reinterpret_cast<void**>(&d_at_col_indices), sizeof(Index) * at_nnz);
    cudaMalloc(reinterpret_cast<void**>(&d_at_row_starts), sizeof(Index) * (n + 1));
    cudaMemcpy(d_at_values, at_values_.data(), sizeof(Real) * at_nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_at_col_indices, at_col_indices_.data(), sizeof(Index) * at_nnz,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_at_row_starts, at_row_starts_.data(), sizeof(Index) * (n + 1),
               cudaMemcpyHostToDevice);

    // cuSPARSE setup.
    cusparseHandle_t handle = nullptr;
    cusparseCreate(&handle);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cusparseSetStream(handle, stream);

    // A sparse matrix descriptor (m x n).
    cusparseSpMatDescr_t a_desc = nullptr;
    cusparseCreateCsr(&a_desc, m, n, nnz, d_a_row_starts, d_a_col_indices, d_a_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);

    // A^T sparse matrix descriptor (n x m).
    cusparseSpMatDescr_t at_desc = nullptr;
    cusparseCreateCsr(&at_desc, n, m, at_nnz, d_at_row_starts, d_at_col_indices, d_at_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);

    // Dense vector descriptors.
    auto makeVecDesc = [](cusparseDnVecDescr_t& desc, int64_t size, Real* data) {
        cusparseCreateDnVec(&desc, size, data, CUDA_R_64F);
    };
    cusparseDnVecDescr_t desc_current_y = nullptr, desc_at_y = nullptr;
    cusparseDnVecDescr_t desc_reflected_x = nullptr, desc_a_xrefl = nullptr;
    cusparseDnVecDescr_t desc_pdhg_x = nullptr, desc_ax = nullptr;
    cusparseDnVecDescr_t desc_pdhg_y = nullptr;
    cusparseDnVecDescr_t desc_delta_y = nullptr, desc_at_delta_y = nullptr;
    cusparseDnVecDescr_t desc_pi_x = nullptr, desc_pi_y = nullptr, desc_pi_x_new = nullptr;

    makeVecDesc(desc_current_y, m, d_current_y);
    makeVecDesc(desc_at_y, n, d_at_y);
    makeVecDesc(desc_reflected_x, n, d_reflected_x);
    makeVecDesc(desc_a_xrefl, m, d_a_xrefl);
    makeVecDesc(desc_pdhg_x, n, d_pdhg_x);
    makeVecDesc(desc_ax, m, d_ax);
    makeVecDesc(desc_pdhg_y, m, d_pdhg_y);
    makeVecDesc(desc_delta_y, m, d_delta_y);
    makeVecDesc(desc_at_delta_y, n, d_at_delta_y);
    makeVecDesc(desc_pi_x, n, d_pi_x);
    makeVecDesc(desc_pi_y, m, d_pi_y);
    makeVecDesc(desc_pi_x_new, n, d_pi_x_new);

    const Real alpha_one = 1.0, beta_zero = 0.0;

    // Allocate SpMV buffers.
    // A * x (non-transpose): A_desc * desc_reflected_x -> desc_a_xrefl
    size_t buf_a_size = 0, buf_at_size = 0;
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, a_desc,
                            desc_reflected_x, &beta_zero, desc_a_xrefl, CUDA_R_64F,
                            CUSPARSE_SPMV_CSR_ALG2, &buf_a_size);
    // A^T * y (non-transpose on A^T desc): AT_desc * desc_current_y -> desc_at_y
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, at_desc,
                            desc_current_y, &beta_zero, desc_at_y, CUDA_R_64F,
                            CUSPARSE_SPMV_CSR_ALG2, &buf_at_size);

    void* d_buf_a = nullptr;
    void* d_buf_at = nullptr;
    if (buf_a_size > 0)
        cudaMalloc(&d_buf_a, buf_a_size);
    if (buf_at_size > 0)
        cudaMalloc(&d_buf_at, buf_at_size);

    // Convergence metrics.
    const Index col_metric_blocks = convergenceMetricBlocks(n);
    const Index metric_blocks = col_metric_blocks + convergenceMetricBlocks(m);
    const auto metric_entries =
        static_cast<size_t>(1) + metric_blocks + convergenceMetricBlocks(metric_blocks);
    GpuConvergenceMetrics* d_metrics = nullptr;
    GpuConvergenceMetrics* h_metrics = nullptr;
    const bool metrics_ready =
        cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_metrics),
                          metric_entries * sizeof(GpuConvergenceMetrics))) &&
        cudaOk(cudaMallocHost(reinterpret_cast<void**>(&h_metrics), sizeof(GpuConvergenceMetrics)));

    used_gpu_ = true;

    // SpMV helper lambdas.
    auto spmv_a = [&](cusparseDnVecDescr_t in, cusparseDnVecDescr_t out) -> bool {
        return cusparseOk(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, a_desc,
                                       in, &beta_zero, out, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2,
                                       d_buf_a));
    };
    auto spmv_at = [&](cusparseDnVecDescr_t in, cusparseDnVecDescr_t out) -> bool {
        return cusparseOk(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one,
                                       at_desc, in, &beta_zero, out, CUDA_R_64F,
                                       CUSPARSE_SPMV_CSR_ALG2, d_buf_at));
    };
    auto failGpuSolve = [&](Int iters) {
        status_ = Status::Error;
        objective_ = 0.0;
        iterations_ = iters;
    };

    // -----------------------------------------------------------------------
    // Power iteration on device for spectral norm.
    // -----------------------------------------------------------------------
    bool power_iter_spmv_failed = false;
    Real step = 1.0;
    if (metrics_ready) {
        std::mt19937 rng(42);
        std::normal_distribution<Real> dist(0.0, 1.0);
        std::vector<Real> x_host(sn);
        for (auto& v : x_host)
            v = dist(rng);
        Real xnorm = l2Norm(x_host);
        if (xnorm < 1e-15)
            xnorm = 1.0;
        for (auto& v : x_host)
            v /= xnorm;
        cudaMemcpy(d_pi_x, x_host.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);

        Real sigma_sq = 1.0;
        for (Index iter = 0; iter < options_.sv_max_iter; ++iter) {
            // y = A * x
            if (!spmv_a(desc_pi_x, desc_pi_y)) {
                power_iter_spmv_failed = true;
                break;
            }
            // x_new = A^T * y
            if (!spmv_at(desc_pi_y, desc_pi_x_new)) {
                power_iter_spmv_failed = true;
                break;
            }

            sigma_sq = launchDotProduct(n, d_pi_x, d_pi_x_new, d_scratch, stream);

            // Residual: ||x_new - sigma_sq * x||
            // Compute x_new = x_new - sigma_sq * x, then norm
            launchAxpby(n, 1.0, d_pi_x_new, -sigma_sq, d_pi_x, stream);
            // Now d_pi_x = x_new - sigma_sq * x_old. Get its norm.
            Real resid_sq = launchDotProduct(n, d_pi_x, d_pi_x, d_scratch, stream);
            Real resid = std::sqrt(resid_sq);

            // Restore: swap pi_x and pi_x_new (just copy x_new → pi_x and normalize).
            xnorm = std::sqrt(launchDotProduct(n, d_pi_x_new, d_pi_x_new, d_scratch, stream));
            if (xnorm < 1e-15)
                break;
            // pi_x = pi_x_new / xnorm
            cudaMemcpy(d_pi_x, d_pi_x_new, sn * sizeof(Real), cudaMemcpyDeviceToDevice);
            launchScale(n, 1.0 / xnorm, d_pi_x, stream);

            if (resid < options_.sv_tol * std::abs(sigma_sq))
                break;
        }

        if (!power_iter_spmv_failed) {
            Real spectral = std::sqrt(std::max(sigma_sq, 1e-12));
            step = 0.998 / spectral;
        }
    }

    // Upload step and primal_weight to device-resident scalars so kernels
    // read via pointer indirection — this allows CUDA graphs to survive restarts.
    Real primal_weight = options_.primal_weight;
    const bool adaptive = options_.adaptive_step;
    const Real step_initial = step;
    const Real step_lb = step_initial * options_.adaptive_step_min;
    const Real step_ub = step_initial * options_.adaptive_step_max;
    Real fpe_step_cap =
        pdlpPreconditionedNormStepCap(scaled_a_, tau_base_, sigma_base_, step_initial);
    cudaMemcpy(d_step, &step, sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_primal_weight, &primal_weight, sizeof(Real), cudaMemcpyHostToDevice);
    EvaluationCadence cadence(options_);
    const Int first_interval = cadence.interval();
    RestartPolicy restart(options_, restart_stats_);

    Int inner_count = 0;
    Int total_count = 0;
    Real initial_fpe = -1.0;
    Real last_trial_fpe = std::numeric_limits<Real>::infinity();

    // Adaptive step state for GPU path: track previous pdhg_x and A*pdhg_x
    // on host across convergence-check boundaries.
    std::vector<Real> prev_pdhg_x_host, prev_ax_host;
    bool gpu_have_prev = false;
    if (adaptive) {
        prev_pdhg_x_host.assign(sn, 0.0);
        prev_ax_host.assign(sm, 0.0);
    }

    // PI controller state.
    Real pw_error_sum = 0.0;
    Real pw_last_error = 0.0;
    Real best_primal_weight = primal_weight;
    Real best_pw_score = std::numeric_limits<Real>::infinity();

    // Precompute original-problem norms for relative termination.
    const PdlpTerminationNorms termination_norms =
        computeTerminationNorms(original_, options_.optimality_norm);
    const Real c_norm = termination_norms.objective;
    const Real bound_norm = std::min(termination_norms.bounds, options_.bound_norm_limit);

    bool converged = false;
    RayDetector ray_detector;

    // Anderson acceleration state (GPU path: AA runs on host at restart).
    AndersonAccelerator gpu_aa;
    std::vector<Real> gpu_aa_iterate;
    std::vector<Real> gpu_aa_residual;
    std::vector<Real> gpu_aa_result;
    const bool gpu_use_aa = options_.anderson_acceleration && options_.anderson_window_size >= 2;
    if (gpu_use_aa) {
        const Index aa_dim = n + m;
        gpu_aa.init(options_.anderson_window_size, aa_dim, options_.anderson_regularization);
        gpu_aa_iterate.resize(static_cast<size_t>(aa_dim));
        gpu_aa_residual.resize(static_cast<size_t>(aa_dim));
        gpu_aa_result.resize(static_cast<size_t>(aa_dim));
    }

    // Initialize d_inner_count on device.
    cudaMemset(d_inner_count, 0, sizeof(Int));

    // CUDA graph capture state.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    Int graph_batch_size = 0;
    bool graphCaptureFailed = false;

    auto destroyBatchGraph = [&] {
        if (graphExec) {
            cudaGraphExecDestroy(graphExec);
            graphExec = nullptr;
        }
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
    };

    auto launchSteps = [&](Int first_offset, Int last_offset) {
        for (Int k_offset = first_offset; k_offset <= last_offset; ++k_offset) {
            launchComputeLambda(d_lambda, d_inner_count, k_offset, stream);
            if (!spmv_at(desc_current_y, desc_at_y))
                return false;
            launchPrimalHalpernStep(n, d_lambda, d_step, d_primal_weight, d_current_x, d_initial_x,
                                    d_pdhg_x, d_reflected_x, d_cscaled, d_at_y, d_tau_base,
                                    d_col_lower, d_col_upper, stream);
            if (!spmv_a(desc_reflected_x, desc_a_xrefl))
                return false;
            launchDualHalpernStep(m, d_lambda, d_step, d_primal_weight, d_current_y, d_initial_y,
                                  d_pdhg_y, d_reflected_y, d_a_xrefl, d_sigma_base, d_row_lower,
                                  d_row_upper, d_row_constraint_type, stream);
        }
        return true;
    };

    auto computeProjectedMetrics = [&] {
        if (!spmv_a(desc_pdhg_x, desc_ax))
            return false;
        // The reflected point minus the projected point is the PDHG residual.
        launchSubtract(m, d_reflected_y, d_pdhg_y, d_delta_y, stream);
        if (!spmv_at(desc_delta_y, desc_at_delta_y) || !spmv_at(desc_pdhg_y, desc_at_y))
            return false;

        // Each block writes its partial; the device then sums them pairwise.
        auto* d_partials = d_metrics + 1;
        launchConvergenceMetricsCol(n, d_pdhg_x, d_initial_x, d_reflected_x, d_cscaled, d_at_y,
                                    d_col_lower, d_col_upper, d_finite_col_lower,
                                    d_finite_col_upper, d_dual_resid_scale, d_at_delta_y,
                                    d_tau_base, primal_weight, d_partials, stream);
        launchConvergenceMetricsRow(m, d_pdhg_y, d_initial_y, d_reflected_y, d_ax, d_row_lower,
                                    d_row_upper, d_finite_row_lower, d_finite_row_upper,
                                    d_primal_resid_scale, d_sigma_base, primal_weight,
                                    d_partials + col_metric_blocks, stream);
        launchReduceConvergenceMetrics(metric_blocks, d_partials, d_metrics, stream);
        return cudaPeekAtLastError() == cudaSuccess &&
               cudaMemcpyAsync(h_metrics, d_metrics, sizeof(GpuConvergenceMetrics),
                               cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess;
    };

    auto fixedPointError = [&] {
        return pdlpPNorm(h_metrics->fpe_movement, h_metrics->fpe_cross,
                         std::min(step, fpe_step_cap));
    };

    // With first-step anchoring, keep step one outside the graph so the same
    // graph tail can follow it whether or not this batch starts a new epoch.
    const Int tail_offset = options_.restart_first_step_anchor ? 2 : 1;
    auto beginBatch = [&] {
        if (cudaMemcpyAsync(d_inner_count, &inner_count, sizeof(Int), cudaMemcpyHostToDevice,
                            stream) != cudaSuccess)
            return false;
        if (!options_.restart_first_step_anchor)
            return true;
        if (!launchSteps(1, 1))
            return false;
        if (initial_fpe < 0.0) {
            if (!computeProjectedMetrics())
                return false;
            initial_fpe = fixedPointError();
        }
        return true;
    };

    auto launchMainBatch = [&](Int batch) {
        if (!beginBatch())
            return false;
        if (batch < tail_offset)
            return true;
        if (batch != cadence.interval() || graphCaptureFailed)
            return launchSteps(tail_offset, batch);
        if (graphExec && batch == graph_batch_size)
            return cudaGraphLaunch(graphExec, stream) == cudaSuccess;

        // The adaptive interval changed, or this is the first full batch.
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            return false;
        destroyBatchGraph();
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            const bool captured_steps = launchSteps(tail_offset, batch);
            const auto result = cudaStreamEndCapture(stream, &graph);
            if (captured_steps && result == cudaSuccess && graph &&
                cudaGraphInstantiate(&graphExec, graph, 0) == cudaSuccess) {
                graph_batch_size = batch;
                return cudaGraphLaunch(graphExec, stream) == cudaSuccess;
            }
        }

        // Capture never executed these steps. Submit them directly once.
        graphCaptureFailed = true;
        cudaGetLastError();
        return launchSteps(tail_offset, batch);
    };

    auto projectedObjectives = [&] {
        const Real obj_unscale = 1.0 / (objective_scale_ * constraint_scale_);
        const Real pobj = original_.obj_offset + obj_sign_ * h_metrics->primal_obj * obj_unscale;
        const Real dobj =
            original_.obj_offset +
            obj_sign_ * (h_metrics->dual_obj_col + h_metrics->dual_obj_row) * obj_unscale;
        return std::pair{pobj, dobj};
    };

    if (!metrics_ready || power_iter_spmv_failed) {
        failGpuSolve(0);
        goto cleanup;
    }

    // -----------------------------------------------------------------------
    // Main PDHG loop (GPU-resident).
    // -----------------------------------------------------------------------
    while (total_count < options_.max_iter) {
        if (timeLimitReached(t0, options_.max_solve_seconds)) {
            status_ = Status::TimeLimit;
            iterations_ = total_count;
            goto cleanup;
        }
        if (options_.stop_flag != nullptr && options_.stop_flag->load(std::memory_order_relaxed)) {
            status_ = Status::IterLimit;
            iterations_ = total_count;
            goto cleanup;
        }

        {
            const Int batch = std::min(cadence.interval(), options_.max_iter - total_count);

            if (!launchMainBatch(batch)) {
                failGpuSolve(total_count);
                goto cleanup;
            }

            inner_count += batch;
            total_count += batch;
        }

        // --- Convergence check ---
        if (!computeProjectedMetrics()) {
            failGpuSolve(total_count);
            goto cleanup;
        }

        // Host-side convergence computation.
        Real abs_primal_resid = std::sqrt(h_metrics->primal_resid_sq);
        Real rel_primal_resid = abs_primal_resid / (1.0 + bound_norm);
        Real rel_primal_resid_inf = h_metrics->primal_resid_max / (1.0 + bound_norm);
        Real abs_dual_resid = std::sqrt(h_metrics->dual_resid_sq);
        Real rel_dual_resid = abs_dual_resid / (1.0 + c_norm);
        Real rel_dual_resid_inf = h_metrics->dual_resid_max / (1.0 + c_norm);
        const Real rel_primal_term = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                         ? rel_primal_resid_inf
                                         : rel_primal_resid;
        const Real rel_dual_term = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                       ? rel_dual_resid_inf
                                       : rel_dual_resid;

        const auto [pobj, dobj] = projectedObjectives();
        Real rel_gap = std::abs(pobj - dobj) / (1.0 + std::abs(pobj) + std::abs(dobj));

        const Real fpe = fixedPointError();

        if (initial_fpe < 0.0)
            initial_fpe = fpe;

        const ProjectedErrors errors =
            restart.needsProjectedErrors()
                ? ProjectedErrors::measure(rel_primal_term, rel_dual_term, pobj, dobj)
                : ProjectedErrors{};
        cadence.observe(errors.kkt);
        const bool periodic_check = cadence.periodicCheck(total_count);
        if (options_.verbose && (total_count <= first_interval || periodic_check)) {
            std::printf(
                "PDLP %7d  pobj=% .8e  pinf=% .2e  dinf=% .2e  gap=% .2e  "
                "fpe=% .2e  pw=% .2e  step=% .2e  [GPU]\n",
                total_count, pobj, rel_primal_term, rel_dual_term, rel_gap, fpe, primal_weight,
                step);
        }

        if (rel_primal_term <= options_.primal_tol && rel_dual_term <= options_.dual_tol &&
            rel_gap <= options_.optimality_tol) {
            std::vector<Real> x_host(sn), y_host(sm);
            cudaMemcpy(x_host.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
            cudaMemcpy(y_host.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);
            if (acceptsPoint(x_host, y_host)) {
                converged = true;
                break;
            }
        }

        // --- Adaptive step size (GPU path) ---
        // Use pdhg_x and ax (= A*pdhg_x) already computed for convergence
        // to estimate local Lipschitz constant between convergence checks.
        if (adaptive) {
            std::vector<Real> cur_pdhg_x_host(sn);
            std::vector<Real> cur_ax_host(sm);
            cudaMemcpy(cur_pdhg_x_host.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
            cudaMemcpy(cur_ax_host.data(), d_ax, sm * sizeof(Real), cudaMemcpyDeviceToHost);

            if (gpu_have_prev) {
                Real a_diff_sq = 0.0;
                for (Index i = 0; i < m; ++i) {
                    Real d = cur_ax_host[i] - prev_ax_host[i];
                    a_diff_sq += sigma_base_[i] * d * d;
                }
                Real x_diff_sq = 0.0;
                for (Index j = 0; j < n; ++j) {
                    Real d = cur_pdhg_x_host[j] - prev_pdhg_x_host[j];
                    x_diff_sq += d * d / tau_base_[j];
                }
                if (x_diff_sq > 1e-30) {
                    Real local_lip_sq = a_diff_sq / x_diff_sq;
                    Real local_step = 0.998 / std::sqrt(std::max(local_lip_sq, 1e-30));
                    Real new_step;
                    if (step > local_step) {
                        new_step = step * options_.adaptive_step_down;
                    } else {
                        new_step = step * options_.adaptive_step_up;
                    }
                    step = std::clamp(new_step, step_lb, step_ub);
                    cudaMemcpyAsync(d_step, &step, sizeof(Real), cudaMemcpyHostToDevice, stream);
                }
            }
            prev_pdhg_x_host.swap(cur_pdhg_x_host);
            prev_ax_host.swap(cur_ax_host);
            gpu_have_prev = true;
        }

        // --- Infeasibility / unboundedness detection (GPU path) ---
        if (periodic_check) {
            // Download iterates for certificate checks.
            std::vector<Real> pdhg_x_host(sn), pdhg_y_host(sm);
            cudaMemcpy(pdhg_x_host.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
            cudaMemcpy(pdhg_y_host.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);

            // Unscale the iterates to the original space; the dual ray takes
            // no obj_sign_ (see the CPU path).
            std::vector<Real> y_orig(sm);
            Real inv_obj_sc = 1.0 / objective_scale_;
            for (Index i = 0; i < m; ++i) {
                y_orig[i] = pdhg_y_host[i] * row_scale_[i] * inv_obj_sc;
            }
            std::vector<Real> x_orig(sn);
            Real inv_con_sc = 1.0 / constraint_scale_;
            for (Index j = 0; j < n; ++j) {
                x_orig[j] = pdhg_x_host[j] * col_scale_[j] * inv_con_sc;
            }
            std::vector<Real> ray;
            const Status found =
                ray_detector.check(original_, x_orig, y_orig, options_.primal_tol, ray);
            if (found != Status::Error) {
                status_ = found;
                iterations_ = total_count;
                (found == Status::Infeasible ? dual_orig_ : primal_orig_) = std::move(ray);
                goto cleanup;
            }
        }

        // --- Restart decision ---
        const bool do_restart =
            restart.restart(total_count == first_interval, inner_count, total_count, fpe,
                            initial_fpe, last_trial_fpe, errors, total_count);
        last_trial_fpe = fpe;

        if (do_restart) {
            // PI controller for primal weight.
            if (options_.update_primal_weight) {
                Real primal_dist = std::sqrt(h_metrics->primal_dist_sq);
                Real dual_dist = std::sqrt(h_metrics->dual_dist_sq);

                Real ratio_infeas =
                    (rel_primal_resid > 1e-15) ? rel_dual_resid / rel_primal_resid : 0.0;

                if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 &&
                    dual_dist < 1e12 && ratio_infeas > 1e-8 && ratio_infeas < 1e8) {
                    Real error =
                        std::log(dual_dist) - std::log(primal_dist) - std::log(primal_weight);
                    pw_error_sum = options_.pid_i_smooth * pw_error_sum + error;
                    Real delta_error = error - pw_last_error;
                    primal_weight *=
                        std::exp(options_.pid_kp * error + options_.pid_ki * pw_error_sum +
                                 options_.pid_kd * delta_error);
                    primal_weight = std::clamp(primal_weight, 1e-4, 1e8);
                    pw_last_error = error;

                    Real score = std::abs(std::log10(std::max(rel_dual_resid, 1e-15)) -
                                          std::log10(std::max(rel_primal_resid, 1e-15)));
                    if (score < best_pw_score) {
                        best_pw_score = score;
                        best_primal_weight = primal_weight;
                    }
                } else {
                    primal_weight = best_primal_weight;
                    pw_error_sum = 0.0;
                    pw_last_error = 0.0;
                }
            }

            // Upload updated primal_weight to device — the graph reads it
            // via pointer indirection, so no graph re-capture needed.
            cudaMemcpyAsync(d_primal_weight, &primal_weight, sizeof(Real), cudaMemcpyHostToDevice,
                            stream);

            // Preconditioner refresh when primal weight has drifted.
            if (options_.preconditioner_refresh && precond_primal_weight_ > 0.0) {
                Real drift = primal_weight / precond_primal_weight_;
                if (drift > options_.preconditioner_refresh_ratio ||
                    drift < 1.0 / options_.preconditioner_refresh_ratio) {
                    refreshPreconditioner(primal_weight);
                    fpe_step_cap = pdlpPreconditionedNormStepCap(scaled_a_, tau_base_, sigma_base_,
                                                                 step_initial);
                    // Re-upload updated preconditioner to device.
                    cudaMemcpyAsync(d_tau_base, tau_base_.data(), sn * sizeof(Real),
                                    cudaMemcpyHostToDevice, stream);
                    cudaMemcpyAsync(d_sigma_base, sigma_base_.data(), sm * sizeof(Real),
                                    cudaMemcpyHostToDevice, stream);
                    if (options_.verbose) {
                        std::printf(
                            "PDLP preconditioner refresh at iter %d "
                            "(pw drift %.2e -> %.2e) [GPU]\n",
                            total_count, precond_primal_weight_, primal_weight);
                    }
                }
            }

            if (gpu_use_aa) {
                // Download pdhg and initial iterates to host for AA.
                std::vector<Real> pdhg_x_h(sn), pdhg_y_h(sm);
                std::vector<Real> init_x_h(sn), init_y_h(sm);
                cudaMemcpy(pdhg_x_h.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
                cudaMemcpy(pdhg_y_h.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);
                cudaMemcpy(init_x_h.data(), d_initial_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
                cudaMemcpy(init_y_h.data(), d_initial_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);

                for (Index j = 0; j < n; ++j) {
                    gpu_aa_iterate[j] = pdhg_x_h[j];
                    gpu_aa_residual[j] = pdhg_x_h[j] - init_x_h[j];
                }
                for (Index i = 0; i < m; ++i) {
                    gpu_aa_iterate[n + i] = pdhg_y_h[i];
                    gpu_aa_residual[n + i] = pdhg_y_h[i] - init_y_h[i];
                }
                gpu_aa.store(gpu_aa_iterate, gpu_aa_residual);

                bool aa_accepted = gpu_aa.extrapolate(gpu_aa_result);
                if (aa_accepted) {
                    // Project x onto bounds and upload to device.
                    for (Index j = 0; j < n; ++j) {
                        pdhg_x_h[j] = std::clamp(gpu_aa_result[j], scaled_col_lower_[j],
                                                 scaled_col_upper_[j]);
                    }
                    for (Index i = 0; i < m; ++i) {
                        pdhg_y_h[i] = gpu_aa_result[n + i];
                    }
                    // Upload AA result as both initial and current.
                    cudaMemcpy(d_initial_x, pdhg_x_h.data(), sn * sizeof(Real),
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(d_initial_y, pdhg_y_h.data(), sm * sizeof(Real),
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(d_current_x, pdhg_x_h.data(), sn * sizeof(Real),
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(d_current_y, pdhg_y_h.data(), sm * sizeof(Real),
                               cudaMemcpyHostToDevice);
                } else {
                    launchRestartCopy(n, m, d_pdhg_x, d_pdhg_y, d_initial_x, d_initial_y,
                                      d_current_x, d_current_y, stream);
                }
            } else {
                launchRestartCopy(n, m, d_pdhg_x, d_pdhg_y, d_initial_x, d_initial_y, d_current_x,
                                  d_current_y, stream);
            }
            inner_count = 0;
            // d_inner_count will be updated at the start of the next batch.
            initial_fpe = -1.0;
            last_trial_fpe = std::numeric_limits<Real>::infinity();
            gpu_have_prev = false;  // Reset adaptive state on restart.
        }
    }

    iterations_ = total_count;

    // -------------------------------------------------------------------
    // GPU polishing phase: continued PDHG, as in the CPU path.
    // -------------------------------------------------------------------
    if (converged && options_.enable_polishing &&
        !timeLimitReached(t0, options_.max_solve_seconds)) {
        // Evaluate current residuals on host via the metrics struct.
        if (!computeProjectedMetrics()) {
            failGpuSolve(total_count);
            goto cleanup;
        }

        Real rp_gpu = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                          ? h_metrics->primal_resid_max / (1.0 + bound_norm)
                          : std::sqrt(h_metrics->primal_resid_sq) / (1.0 + bound_norm);
        Real rd_gpu = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                          ? h_metrics->dual_resid_max / (1.0 + c_norm)
                          : std::sqrt(h_metrics->dual_resid_sq) / (1.0 + c_norm);

        bool needs_polish =
            rp_gpu > options_.polish_primal_tol || rd_gpu > options_.polish_dual_tol;

        if (needs_polish) {
            if (options_.verbose) {
                std::printf(
                    "PDLP polish: entering polish phase  pinf=% .2e  "
                    "dinf=% .2e  [GPU]\n",
                    rp_gpu, rd_gpu);
            }
            // The converged point, kept unless polishing ends at a better
            // one (see the CPU path).
            std::vector<Real> converged_x(sn), converged_y(sm);
            cudaMemcpy(converged_x.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
            cudaMemcpy(converged_y.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);

            // Restart iterates from current pdhg solution.
            launchRestartCopy(n, m, d_pdhg_x, d_pdhg_y, d_initial_x, d_initial_y, d_current_x,
                              d_current_y, stream);
            inner_count = 0;
            initial_fpe = -1.0;
            last_trial_fpe = std::numeric_limits<Real>::infinity();

            destroyBatchGraph();

            Int polish_count = 0;
            bool polish_converged = false;
            EvaluationCadence polish_cadence(options_);
            RestartPolicy polish_restart(options_, restart_stats_);

            while (polish_count < options_.polish_max_iter) {
                if (timeLimitReached(t0, options_.max_solve_seconds))
                    break;
                if (options_.stop_flag != nullptr &&
                    options_.stop_flag->load(std::memory_order_relaxed))
                    break;

                const Int batch =
                    std::min(polish_cadence.interval(), options_.polish_max_iter - polish_count);

                if (!beginBatch() || !launchSteps(tail_offset, batch)) {
                    failGpuSolve(total_count);
                    goto cleanup;
                }

                inner_count += batch;
                polish_count += batch;
                total_count += batch;

                // Convergence check.
                if (!computeProjectedMetrics()) {
                    failGpuSolve(total_count);
                    goto cleanup;
                }

                Real rp_now = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                  ? h_metrics->primal_resid_max / (1.0 + bound_norm)
                                  : std::sqrt(h_metrics->primal_resid_sq) / (1.0 + bound_norm);
                Real rd_now = (options_.optimality_norm == PdlpOptimalityNorm::LInf)
                                  ? h_metrics->dual_resid_max / (1.0 + c_norm)
                                  : std::sqrt(h_metrics->dual_resid_sq) / (1.0 + c_norm);

                Real rel_primal_resid_pol =
                    std::sqrt(h_metrics->primal_resid_sq) / (1.0 + bound_norm);
                Real rel_dual_resid_pol = std::sqrt(h_metrics->dual_resid_sq) / (1.0 + c_norm);

                const Real fpe = fixedPointError();
                if (initial_fpe < 0.0)
                    initial_fpe = fpe;

                ProjectedErrors errors;
                if (polish_restart.needsProjectedErrors()) {
                    const auto [pobj, dobj] = projectedObjectives();
                    errors = ProjectedErrors::measure(rp_now, rd_now, pobj, dobj);
                }
                polish_cadence.observe(errors.kkt);
                if (options_.verbose && polish_cadence.periodicCheck(polish_count)) {
                    std::printf(
                        "PDLP polish %7d  pinf=% .2e  dinf=% .2e  "
                        "fpe=% .2e  [GPU]\n",
                        polish_count, rp_now, rd_now, fpe);
                }

                if (rp_now <= options_.polish_primal_tol && rd_now <= options_.polish_dual_tol) {
                    polish_converged = true;
                    break;
                }

                // Restart decision.
                const bool do_restart =
                    polish_restart.restart(polish_count == batch, inner_count, polish_count, fpe,
                                           initial_fpe, last_trial_fpe, errors, total_count);
                last_trial_fpe = fpe;

                if (do_restart) {
                    if (options_.update_primal_weight) {
                        Real pdist = std::sqrt(h_metrics->primal_dist_sq);
                        Real ddist = std::sqrt(h_metrics->dual_dist_sq);
                        Real ratio = (rel_primal_resid_pol > 1e-15)
                                         ? rel_dual_resid_pol / rel_primal_resid_pol
                                         : 0.0;

                        if (pdist > 1e-16 && ddist > 1e-16 && pdist < 1e12 && ddist < 1e12 &&
                            ratio > 1e-8 && ratio < 1e8) {
                            Real err = std::log(ddist) - std::log(pdist) - std::log(primal_weight);
                            pw_error_sum = options_.pid_i_smooth * pw_error_sum + err;
                            Real de = err - pw_last_error;
                            primal_weight *=
                                std::exp(options_.pid_kp * err + options_.pid_ki * pw_error_sum +
                                         options_.pid_kd * de);
                            primal_weight = std::clamp(primal_weight, 1e-4, 1e8);
                            pw_last_error = err;
                        }
                    }

                    cudaMemcpyAsync(d_primal_weight, &primal_weight, sizeof(Real),
                                    cudaMemcpyHostToDevice, stream);
                    launchRestartCopy(n, m, d_pdhg_x, d_pdhg_y, d_initial_x, d_initial_y,
                                      d_current_x, d_current_y, stream);
                    inner_count = 0;
                    initial_fpe = -1.0;
                    last_trial_fpe = std::numeric_limits<Real>::infinity();
                }
            }

            iterations_ = total_count;

            if (options_.verbose) {
                std::printf("PDLP polish: %s after %d iterations  [GPU]\n",
                            polish_converged ? "converged" : "exhausted budget", polish_count);
            }
            bool keep_polished = polish_converged;
            if (keep_polished) {
                std::vector<Real> x_host(sn), y_host(sm);
                cudaMemcpy(x_host.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
                cudaMemcpy(y_host.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);
                keep_polished = acceptsPoint(x_host, y_host);
            }
            if (!keep_polished) {
                cudaMemcpy(d_pdhg_x, converged_x.data(), sn * sizeof(Real), cudaMemcpyHostToDevice);
                cudaMemcpy(d_pdhg_y, converged_y.data(), sm * sizeof(Real), cudaMemcpyHostToDevice);
            }
        }
    }

    // A failed kernel launch leaves its outputs untouched, and the loop goes
    // on with them; whatever it reached is no answer (#192).
    if (cudaGetLastError() != cudaSuccess) {
        failGpuSolve(total_count);
        goto cleanup;
    }

    if (converged) {
        // Download solution.
        std::vector<Real> pdhg_x_host(sn);
        std::vector<Real> pdhg_y_host(sm);
        cudaMemcpy(pdhg_x_host.data(), d_pdhg_x, sn * sizeof(Real), cudaMemcpyDeviceToHost);
        cudaMemcpy(pdhg_y_host.data(), d_pdhg_y, sm * sizeof(Real), cudaMemcpyDeviceToHost);

        // Unscale to original space.
        primal_orig_.resize(sn);
        Real inv_con_scale = 1.0 / constraint_scale_;
        for (Index j = 0; j < n; ++j) {
            Real xj = pdhg_x_host[j] * col_scale_[j] * inv_con_scale;
            if (isFinite(original_.col_lower[j]))
                xj = std::max(xj, original_.col_lower[j]);
            if (isFinite(original_.col_upper[j]))
                xj = std::min(xj, original_.col_upper[j]);
            primal_orig_[j] = xj;
        }
        dual_orig_.resize(sm);
        Real inv_obj_scale = 1.0 / objective_scale_;
        for (Index i = 0; i < m; ++i) {
            dual_orig_[i] = obj_sign_ * pdhg_y_host[i] * row_scale_[i] * inv_obj_scale;
        }

        objective_ = convergenceDot(primal_orig_, original_.obj, original_.obj_offset).value();
        status_ = Status::Optimal;
    } else {
        status_ = timeLimitReached(t0, options_.max_solve_seconds) ? Status::TimeLimit
                                                                   : Status::IterLimit;
        objective_ = 0.0;
    }

cleanup:
    destroyBatchGraph();

    // Destroy cuSPARSE descriptors.
    if (desc_current_y)
        cusparseDestroyDnVec(desc_current_y);
    if (desc_at_y)
        cusparseDestroyDnVec(desc_at_y);
    if (desc_reflected_x)
        cusparseDestroyDnVec(desc_reflected_x);
    if (desc_a_xrefl)
        cusparseDestroyDnVec(desc_a_xrefl);
    if (desc_pdhg_x)
        cusparseDestroyDnVec(desc_pdhg_x);
    if (desc_ax)
        cusparseDestroyDnVec(desc_ax);
    if (desc_pdhg_y)
        cusparseDestroyDnVec(desc_pdhg_y);
    if (desc_delta_y)
        cusparseDestroyDnVec(desc_delta_y);
    if (desc_at_delta_y)
        cusparseDestroyDnVec(desc_at_delta_y);
    if (desc_pi_x)
        cusparseDestroyDnVec(desc_pi_x);
    if (desc_pi_y)
        cusparseDestroyDnVec(desc_pi_y);
    if (desc_pi_x_new)
        cusparseDestroyDnVec(desc_pi_x_new);
    if (a_desc)
        cusparseDestroySpMat(a_desc);
    if (at_desc)
        cusparseDestroySpMat(at_desc);

    // Free device memory.
    if (d_buf_a)
        cudaFree(d_buf_a);
    if (d_buf_at)
        cudaFree(d_buf_at);
    if (d_primal_resid_scale)
        cudaFree(d_primal_resid_scale);
    if (d_dual_resid_scale)
        cudaFree(d_dual_resid_scale);
    if (d_metrics)
        cudaFree(d_metrics);
    if (h_metrics)
        cudaFreeHost(h_metrics);
    if (d_a_values)
        cudaFree(d_a_values);
    if (d_a_col_indices)
        cudaFree(d_a_col_indices);
    if (d_a_row_starts)
        cudaFree(d_a_row_starts);
    if (d_at_values)
        cudaFree(d_at_values);
    if (d_at_col_indices)
        cudaFree(d_at_col_indices);
    if (d_at_row_starts)
        cudaFree(d_at_row_starts);
    if (d_row_constraint_type)
        cudaFree(d_row_constraint_type);
    if (d_arena)
        cudaFree(d_arena);

    if (stream)
        cudaStreamDestroy(stream);
    if (handle)
        cusparseDestroy(handle);

    // Work units must be a deterministic function of the computation
    // performed (PDHG iterations x per-iteration cost), never wall-clock
    // time. See the CPU solve path for the full rationale.
    double work = static_cast<double>(total_count) *
                  (4.0 * static_cast<double>(nnz) + 2.0 * static_cast<double>(m + n));
    return {status_, objective_, iterations_, work};
}

#else

bool PdlpSolver::gpuAvailable() {
    return false;
}

#endif  // MIPX_HAS_CUDA

// ---------------------------------------------------------------------------
// Solution accessors
// ---------------------------------------------------------------------------

std::vector<Real> PdlpSolver::getPrimalValues() const {
    return primal_orig_;
}

std::vector<Real> PdlpSolver::getDualValues() const {
    return dual_orig_;
}

std::vector<Real> PdlpSolver::getReducedCosts() const {
    if (status_ == Status::Optimal && original_.num_rows == 0) {
        return original_.obj;
    }
    std::vector<Real> rc(static_cast<size_t>(original_.num_cols), 0.0);
    if (!loaded_ || dual_orig_.empty())
        return rc;

    std::vector<Real> at_y(static_cast<size_t>(original_.num_cols), 0.0);
    original_.matrix.multiplyTranspose(dual_orig_, at_y);
    for (Index j = 0; j < original_.num_cols; ++j) {
        rc[j] = original_.obj[j] + at_y[j];
    }
    return rc;
}

std::vector<BasisStatus> PdlpSolver::getBasis() const {
    return basis_;
}

void PdlpSolver::setBasis(std::span<const BasisStatus> basis) {
    (void)basis;
}

// ---------------------------------------------------------------------------
// Incremental modifications
// ---------------------------------------------------------------------------

void PdlpSolver::addRows(std::span<const Index> starts, std::span<const Index> indices,
                         std::span<const Real> values, std::span<const Real> lower,
                         std::span<const Real> upper) {
    if (!loaded_)
        return;
    if (starts.empty())
        return;

    Index rows_to_add = static_cast<Index>(lower.size());
    if (rows_to_add != static_cast<Index>(upper.size()))
        return;
    if (static_cast<Index>(starts.size()) != rows_to_add + 1)
        return;

    basis_.clear();
    for (Index r = 0; r < rows_to_add; ++r) {
        Index s = starts[r];
        Index e = starts[r + 1];
        if (s < 0 || e < s || e > static_cast<Index>(indices.size()) ||
            e > static_cast<Index>(values.size())) {
            return;
        }
        std::span<const Index> row_idx(indices.data() + s, static_cast<size_t>(e - s));
        std::span<const Real> row_val(values.data() + s, static_cast<size_t>(e - s));
        original_.matrix.addRow(row_idx, row_val);
        original_.row_lower.push_back(lower[r]);
        original_.row_upper.push_back(upper[r]);
        original_.row_names.push_back("");
    }
    original_.num_rows += rows_to_add;
    invalidateScaled();
}

void PdlpSolver::removeRows(std::span<const Index> rows) {
    if (!loaded_)
        return;
    if (rows.empty())
        return;

    std::vector<Index> sorted(rows.begin(), rows.end());
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
        Index r = *it;
        if (r < 0 || r >= original_.num_rows)
            continue;
        original_.matrix.removeRowStable(r);
        original_.row_lower.erase(original_.row_lower.begin() + r);
        original_.row_upper.erase(original_.row_upper.begin() + r);
        if (r < static_cast<Index>(original_.row_names.size())) {
            original_.row_names.erase(original_.row_names.begin() + r);
        }
        --original_.num_rows;
    }
    invalidateScaled();
}

void PdlpSolver::setColBounds(Index col, Real lower, Real upper) {
    if (!loaded_)
        return;
    if (col < 0 || col >= original_.num_cols)
        return;
    original_.col_lower[col] = lower;
    original_.col_upper[col] = upper;
    invalidateScaled();
}

void PdlpSolver::setObjective(std::span<const Real> obj) {
    if (!loaded_)
        return;
    if (static_cast<Index>(obj.size()) != original_.num_cols)
        return;
    original_.obj.assign(obj.begin(), obj.end());
    invalidateScaled();
}

void PdlpSolver::addCols(std::span<const Index> starts, std::span<const Index> indices,
                         std::span<const Real> values, std::span<const Real> obj,
                         std::span<const Real> lower, std::span<const Real> upper) {
    if (!loaded_) {
        return;
    }
    if (checkColumnBatch(original_.num_rows, starts, indices, values, obj, lower, upper) == 0) {
        return;
    }
    appendColumns(original_, starts, indices, values, obj, lower, upper);
    invalidateScaled();
}

void PdlpSolver::removeCols(std::span<const Index> cols) {
    if (!loaded_) {
        return;
    }
    const std::vector<Index> sorted = sortedColumnSet(original_.num_cols, cols);
    if (sorted.empty()) {
        return;
    }
    removeColumns(original_, sorted);
    invalidateScaled();
}

void PdlpSolver::setRowBounds(Index row, Real lower, Real upper) {
    if (!loaded_ || row < 0 || row >= original_.num_rows) {
        return;
    }
    original_.row_lower[row] = lower;
    original_.row_upper[row] = upper;
    invalidateScaled();
}

void PdlpSolver::setColObjective(Index col, Real cost) {
    if (!loaded_ || col < 0 || col >= original_.num_cols) {
        return;
    }
    original_.obj[col] = cost;
    invalidateScaled();
}

}  // namespace mipx
