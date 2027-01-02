// A part of this file is translated from HiGHS 1.16.0; the rest is mipx's own.
// The translated part: computePow2EquilibrationScaling, from scaleLp() and
// equilibrationScaleMatrix() in highs/lp_data/HighsLpUtils.cpp. HiGHS's licence
// is in dual_simplex_pass.cpp.

#include "mipx/dual_simplex.h"

#include "dual_simplex_pass.h"
#include "nonbasic_row_matrix.h"
#include "row_price_kernel.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mipx {

namespace {

// The input is already sorted by column within each row. Keep the merging
// and zero removal of the triplet constructor without sorting a second time.
template <typename MapValue>
std::optional<SparseMatrix> copySimplexMatrix(const SparseMatrix& matrix, bool add_logicals,
                                              const Deadline& deadline, MapValue map_value) {
    if (deadline.passed()) {
        return std::nullopt;
    }
    const Index rows = matrix.numRows();
    const Index cols = matrix.numCols();
    const Index entries = matrix.numNonzeros() + (add_logicals ? rows : 0);
    std::vector<Index> starts(static_cast<std::size_t>(rows) + 1);
    std::vector<Index> indices;
    std::vector<Real> values;
    indices.reserve(entries);
    values.reserve(entries);
    for (Index i = 0; i < rows; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return std::nullopt;
        }
        const auto row = matrix.row(i);
        for (Index k = 0; k < row.size();) {
            const Index j = row.indices[k];
            Real value = 0.0;
            do {
                if (k % 4096 == 0 && k != 0 && deadline.passed()) {
                    return std::nullopt;
                }
                value += map_value(i, j, row.values[k++]);
            } while (k < row.size() && row.indices[k] == j);
            if (value != 0.0) {
                indices.push_back(j);
                values.push_back(value);
            }
        }
        if (add_logicals) {
            indices.push_back(cols + i);
            values.push_back(-1.0);
        }
        starts[i + 1] = static_cast<Index>(values.size());
    }
    return SparseMatrix(rows, cols + (add_logicals ? rows : 0), std::move(values),
                        std::move(indices), std::move(starts));
}
}  // namespace

// ---------------------------------------------------------------------------
//  Load
// ---------------------------------------------------------------------------

Int DualSimplexSolver::devexStallSwitchPivots() const {
    if (options_.devex_stall_dse_switch_pivots >= 0) {
        return options_.devex_stall_dse_switch_pivots;
    }
    constexpr Int kMinPivots = 50000;
    constexpr Int kPivotsPerRow = 25;
    return std::max(kMinPivots, kPivotsPerRow * num_rows_);
}

void DualSimplexSolver::setOptions(const DualSimplexOptions& options) {
    if (options_.retain_dse_weights &&
        (!options.retain_dse_weights || options.pricing == PricingStrategy::Devex)) {
        // The next solve may use the same vector for Devex.
        if (dse_active_) {
            std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
            devex_reset_count_ = 0;
            devex_clamp_row_ = -1;
        }
        dse_weights_valid_ = false;
        dse_row_exact_.clear();
    }
    if (options.dse_exact_init != options_.dse_exact_init ||
        options.dse_exact_init_max_dim != options_.dse_exact_init_max_dim) {
        dse_weights_valid_ = false;
    }
    options_ = options;
}

void DualSimplexSolver::load(const LpProblem& problem) {
    static_cast<void>(loadUntil(problem, {}));
}

bool DualSimplexSolver::loadUntil(const LpProblem& problem, const Deadline& deadline) {
    optimal_basis_current_ = false;
    pending_edit_refactors_ = 0;  // the edits were the replaced model's
    loaded_ = false;
    has_basis_ = false;
    factors_available_ = false;
    dse_weights_valid_ = false;
    structure_edited_ = false;  // so were these edits
    ++structure_serial_;
    kept_start_ = false;
    dse_row_exact_.clear();
    if (deadline.passed()) {
        return false;
    }
    dual_ray_.clear();
    primal_ray_.clear();
    num_cols_ = problem.num_cols;
    num_rows_ = problem.num_rows;
    sense_ = problem.sense;
    obj_offset_ = problem.obj_offset;

    // Copy objective (negate for maximize).
    obj_ = problem.obj;
    if (sense_ == Sense::Maximize) {
        for (auto& c : obj_) {
            c = -c;
        }
    }

    col_lower_ = problem.col_lower;
    col_upper_ = problem.col_upper;
    row_lower_ = problem.row_lower;
    row_upper_ = problem.row_upper;
    setMatrix(problem.matrix);
    scaling_dropped_ = false;
    scalings_ = 0;

    // Apply scaling.
    if (options_.enable_scaling) {
        if (!computeScaling(deadline) || !applyScaling(deadline)) {
            return false;
        }
    } else {
        scaled_ = false;
        row_scale_.assign(num_rows_, 1.0);
        col_scale_.assign(num_cols_, 1.0);
    }

    // [A | -I] is built where it is factorized (solveFromCurrentBasis).
    status_ = Status::Error;
    iterations_ = 0;
    basis_start_stats_ = {};
    nonbasic_pos_.clear();
    bound_perturb_active_ = false;
    bound_perturb_activations_ = 0;
    bound_perturb_level_ = 0;
    lower_bound_perturb_.clear();
    upper_bound_perturb_.clear();
    loaded_ = !deadline.passed();
    return loaded_;
}

// ---------------------------------------------------------------------------
//  Scaling
// ---------------------------------------------------------------------------

namespace {

// Compute the ratio max|a_ij| / min|a_ij| over all nonzeros.
std::optional<Real> coefficientRange(const SparseMatrix& A, const Deadline& deadline) {
    Real absmax = 0.0;
    Real absmin = std::numeric_limits<Real>::infinity();
    auto vals = A.csr_values();
    for (std::size_t k = 0; k < vals.size(); ++k) {
        if (k % 4096 == 0 && deadline.passed()) {
            return std::nullopt;
        }
        Real a = std::abs(vals[k]);
        if (a > 1e-30) {
            absmax = std::max(absmax, a);
            absmin = std::min(absmin, a);
        }
    }
    if (absmin <= 0.0 || absmax <= 0.0) {
        return 1.0;
    }
    return absmax / absmin;
}

ScalingStrategy selectScalingStrategy(Real range) {
    if (range < 1e4) {
        return ScalingStrategy::Equilibration;
    }
    if (range < 1e8) {
        return ScalingStrategy::GeometricMean;
    }
    return ScalingStrategy::Ruiz;
}

/// The power of two nearest `s` in log scale; `s` itself unless it is
/// positive and finite.
Real nearestPowerOfTwo(Real s) {
    if (!(s > 0.0) || !std::isfinite(s)) {
        return s;
    }
    int e = 0;
    const Real m = std::frexp(s, &e);  // s = m 2^e, m in [0.5, 1)
    // 2^1024 overflows: the largest finite power of two stands for it.
    const int exponent = std::min(m < std::numbers::sqrt2 / 2.0 ? e - 1 : e,
                                  std::numeric_limits<Real>::max_exponent - 1);
    return std::ldexp(1.0, exponent);
}

}  // namespace

bool DualSimplexSolver::computeScaling(const Deadline& deadline) {
    if (deadline.passed()) {
        return false;
    }
    row_scale_.assign(num_rows_, 1.0);
    col_scale_.assign(num_cols_, 1.0);

    ScalingStrategy strategy = options_.scaling_strategy;
    if (strategy == ScalingStrategy::Auto) {
        const auto range = coefficientRange(matrix_, deadline);
        if (!range) {
            return false;
        }
        strategy = selectScalingStrategy(*range);
    }

    switch (strategy) {
        case ScalingStrategy::Equilibration:
            scaled_ = computeEquilibrationScaling(deadline);
            break;
        case ScalingStrategy::GeometricMean:
            scaled_ = computeGeometricMeanScaling(deadline);
            break;
        case ScalingStrategy::Ruiz:
            scaled_ = computeRuizScaling(deadline);
            break;
        case ScalingStrategy::Pow2Equilibration: {
            // Declining to scale is not a failure here, unlike the others.
            const auto scale = computePow2EquilibrationScaling(deadline);
            if (!scale) {
                scaled_ = false;
                return false;
            }
            scaled_ = *scale;
            return true;
        }
        case ScalingStrategy::Auto:
            // Already resolved above; unreachable.
            scaled_ = computeEquilibrationScaling(deadline);
            break;
    }

    if (scaled_ && options_.scaling_round_pow2) {
        for (Real& s : row_scale_) {
            s = nearestPowerOfTwo(s);
        }
        for (Real& s : col_scale_) {
            s = nearestPowerOfTwo(s);
        }
    }
    return scaled_;
}

bool DualSimplexSolver::computeEquilibrationScaling(const Deadline& deadline) {
    // Row scaling: max absolute value in each row.
    for (Index i = 0; i < num_rows_; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return false;
        }
        auto rv = matrix_.row(i);
        Real maxval = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            maxval = std::max(maxval, std::abs(rv.values[k]));
        }
        if (maxval > kZeroTol) {
            row_scale_[i] = 1.0 / maxval;
        }
    }

    // Column scaling: max absolute value in each column (after row scaling).
    std::vector<Real> col_max(static_cast<std::size_t>(num_cols_));
    for (Index i = 0; i < num_rows_; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return false;
        }
        const auto row = matrix_.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            auto& maxval = col_max[row.indices[k]];
            maxval = std::max(maxval, std::abs(row.values[k] * row_scale_[i]));
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        if (j % 4096 == 0 && deadline.passed()) {
            return false;
        }
        if (col_max[j] > kZeroTol) {
            col_scale_[j] = 1.0 / col_max[j];
        }
    }
    return true;
}

bool DualSimplexSolver::computeGeometricMeanScaling(const Deadline& deadline) {
    const Int max_passes = options_.scaling_max_passes;

    // Work on CSR data to avoid repeated row() calls.
    auto vals = matrix_.csr_values();
    auto cols = matrix_.csr_col_indices();
    auto rows = matrix_.csr_row_starts();
    std::vector<Real> values(vals.begin(), vals.end());

    // Pre-allocate work vectors outside the loop to avoid per-pass heap churn.
    std::vector<Real> r(num_rows_);
    std::vector<Real> cs(num_cols_);
    std::vector<Real> cs_max(num_cols_);
    std::vector<Real> cs_min(num_cols_);

    for (Int pass = 0; pass < max_passes; ++pass) {
        if (deadline.passed()) {
            return false;
        }
        // Row scaling: geometric mean of absolute nonzero values.
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            Real mx = 0.0;
            Real mn = std::numeric_limits<Real>::infinity();
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                Real a = std::abs(values[p]);
                if (a > 1e-30) {
                    mx = std::max(mx, a);
                    mn = std::min(mn, a);
                }
            }
            r[i] = (mx > 1e-30 && mn < std::numeric_limits<Real>::infinity())
                       ? 1.0 / std::sqrt(mx * mn)
                       : 1.0;
        }

        // Apply row scaling to working values.
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                values[p] *= r[i];
            }
        }

        // Column scaling: geometric mean of absolute nonzero values (after row scaling).
        std::fill(cs_max.begin(), cs_max.end(), 0.0);
        std::fill(cs_min.begin(), cs_min.end(), std::numeric_limits<Real>::infinity());
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                Real a = std::abs(values[p]);
                if (a > 1e-30) {
                    cs_max[cols[p]] = std::max(cs_max[cols[p]], a);
                    cs_min[cols[p]] = std::min(cs_min[cols[p]], a);
                }
            }
        }
        for (Index j = 0; j < num_cols_; ++j) {
            if (j % 4096 == 0 && deadline.passed()) {
                return false;
            }
            cs[j] = (cs_max[j] > 1e-30 && cs_min[j] < std::numeric_limits<Real>::infinity())
                        ? 1.0 / std::sqrt(cs_max[j] * cs_min[j])
                        : 1.0;
        }

        // Apply column scaling to working values.
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                values[p] *= cs[cols[p]];
            }
        }

        // Accumulate into overall scale factors.
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            row_scale_[i] *= r[i];
        }
        for (Index j = 0; j < num_cols_; ++j) {
            if (j % 4096 == 0 && deadline.passed()) {
                return false;
            }
            col_scale_[j] *= cs[j];
        }

        // Check convergence: if the range is close to 1, stop early.
        Real mx = 0.0;
        Real mn = std::numeric_limits<Real>::infinity();
        for (std::size_t p = 0; p < values.size(); ++p) {
            if (p % 4096 == 0 && deadline.passed()) {
                return false;
            }
            Real a = std::abs(values[p]);
            if (a > 1e-30) {
                mx = std::max(mx, a);
                mn = std::min(mn, a);
            }
        }
        if (mn > 1e-30 && mx / mn < 16.0) {
            break;
        }
    }
    return true;
}

bool DualSimplexSolver::computeRuizScaling(const Deadline& deadline) {
    const Int max_passes = options_.scaling_max_passes;

    // Work on CSR data directly, adapted from barrier.cpp Ruiz implementation.
    auto vals = matrix_.csr_values();
    auto cols = matrix_.csr_col_indices();
    auto rows = matrix_.csr_row_starts();
    std::vector<Real> values(vals.begin(), vals.end());

    // Pre-allocate work vectors outside the loop.
    std::vector<Real> r(num_rows_);
    std::vector<Real> cs(num_cols_);

    for (Int pass = 0; pass < max_passes; ++pass) {
        if (deadline.passed()) {
            return false;
        }
        // Row scaling: r_i = 1 / sqrt(max_j |A[i,j]|)
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            Real mx = 0.0;
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                mx = std::max(mx, std::abs(values[p]));
            }
            r[i] = (mx > 1e-30) ? 1.0 / std::sqrt(mx) : 1.0;
        }

        // Column scaling: cs_j = 1 / sqrt(max_i |r_i * A[i,j]|)
        std::fill(cs.begin(), cs.end(), 0.0);
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                cs[cols[p]] = std::max(cs[cols[p]], std::abs(values[p]) * r[i]);
            }
        }
        for (Index j = 0; j < num_cols_; ++j) {
            if (j % 4096 == 0 && deadline.passed()) {
                return false;
            }
            cs[j] = (cs[j] > 1e-30) ? 1.0 / std::sqrt(cs[j]) : 1.0;
        }

        // Apply: A[i,j] *= r[i] * cs[j]
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                values[p] *= r[i] * cs[cols[p]];
            }
        }

        // Accumulate into overall scale factors.
        for (Index i = 0; i < num_rows_; ++i) {
            if (i % 64 == 0 && deadline.passed()) {
                return false;
            }
            row_scale_[i] *= r[i];
        }
        for (Index j = 0; j < num_cols_; ++j) {
            if (j % 4096 == 0 && deadline.passed()) {
                return false;
            }
            col_scale_[j] *= cs[j];
        }

        // Early convergence check: stop when residual coefficient range is tight.
        Real mx = 0.0;
        Real mn = std::numeric_limits<Real>::infinity();
        for (std::size_t p = 0; p < values.size(); ++p) {
            if (p % 4096 == 0 && deadline.passed()) {
                return false;
            }
            Real a = std::abs(values[p]);
            if (a > 1e-30) {
                mx = std::max(mx, a);
                mn = std::min(mn, a);
            }
        }
        if (mn > 1e-30 && mx / mn < 16.0) {
            break;
        }
    }
    return true;
}

// A port of HiGHS 1.16.0's scaleLp() and equilibrationScaleMatrix()
// (lp_data/HighsLpUtils.cpp) under its default simplex_scale_strategy,
// equilibration, which may abandon the scaling. HiGHS walks CSC columns; the
// same passes are taken here over CSR rows, so each column's min/max is
// gathered before its factor is set, as there. HiGHS's sentinels 1e200 and
// 1e-200 are kept, so an empty row or column gets 1 as in HiGHS. Explicit
// zeros, which HiGHS's matrix does not hold, are skipped.
std::optional<bool> DualSimplexSolver::computePow2EquilibrationScaling(const Deadline& deadline) {
    constexpr Real kBig = 1e200;
    constexpr Real kSmall = 1.0 / kBig;
    constexpr Int kPasses = 6;
    const auto vals = matrix_.csr_values();
    const auto cols = matrix_.csr_col_indices();
    const auto rows = matrix_.csr_row_starts();
    const auto nr = static_cast<std::size_t>(num_rows_);
    const auto nc = static_cast<std::size_t>(num_cols_);
    auto& rs = row_scale_;
    auto& cs = col_scale_;
    const auto keep_unscaled = [&]() -> std::optional<bool> {
        rs.assign(nr, 1.0);
        cs.assign(nc, 1.0);
        return false;
    };

    if (nr == 0 || nc == 0) {
        return keep_unscaled();
    }
    // scaleLp(): no scaling when every |a| is in [0.2, 5].
    Real orig_min = kBig;
    Real orig_max = 0.0;
    for (std::size_t p = 0; p < vals.size(); ++p) {
        const Real a = std::abs(vals[p]);
        if (a != 0.0) {
            orig_min = std::min(orig_min, a);
            orig_max = std::max(orig_max, a);
        }
    }
    if (deadline.passed()) {
        return std::nullopt;
    }
    if (orig_min >= 0.2 && orig_max <= 5.0) {
        return keep_unscaled();
    }

    // Costs join the column pass when the smallest nonzero |c| is under 0.1.
    Real min_cost = kBig;
    for (const Real c : obj_) {
        if (c != 0.0) {
            min_cost = std::min(min_cost, std::abs(c));
        }
    }
    const bool with_cost = min_cost < 0.1;
    // HiGHS's range for allowed_matrix_scale_factor.
    const Real max_scale = std::ldexp(1.0, std::clamp<Int>(options_.scaling_max_pow2, 0, 30));
    const Real min_scale = 1.0 / max_scale;

    rs.assign(nr, 1.0);
    cs.assign(nc, 1.0);
    std::vector<Real> mn(nc);
    std::vector<Real> mx(nc);
    for (Int pass = 0; pass < kPasses; ++pass) {
        if (deadline.passed()) {
            return std::nullopt;
        }
        // Column factors from the row-scaled entries (and the cost).
        std::ranges::fill(mn, kBig);
        std::ranges::fill(mx, kSmall);
        if (with_cost) {
            for (std::size_t j = 0; j < nc; ++j) {
                const Real c = std::abs(obj_[j]);
                if (c != 0.0) {
                    mn[j] = std::min(mn[j], c);
                    mx[j] = std::max(mx[j], c);
                }
            }
        }
        for (std::size_t i = 0; i < nr; ++i) {
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                const Real a = std::abs(vals[p]);
                if (a != 0.0) {
                    const auto j = static_cast<std::size_t>(cols[p]);
                    const Real v = a * rs[i];
                    mn[j] = std::min(mn[j], v);
                    mx[j] = std::max(mx[j], v);
                }
            }
        }
        for (std::size_t j = 0; j < nc; ++j) {
            cs[j] = std::clamp(1.0 / std::sqrt(mn[j] * mx[j]), min_scale, max_scale);
        }
        // Row factors from the column-scaled entries.
        for (std::size_t i = 0; i < nr; ++i) {
            Real lo = kBig;
            Real hi = kSmall;
            for (Index p = rows[i]; p < rows[i + 1]; ++p) {
                const Real a = std::abs(vals[p]);
                if (a != 0.0) {
                    const Real v = a * cs[static_cast<std::size_t>(cols[p])];
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
            rs[i] = std::clamp(1.0 / std::sqrt(lo * hi), min_scale, max_scale);
        }
    }
    if (deadline.passed()) {
        return std::nullopt;
    }
    // "Make it numerically better": the nearest power of two.
    // HiGHS's expression exactly: exp2/log2 round differently near 2^(k-1/2).
    const auto pow2 = [](Real f) {
        return std::pow(2.0, std::floor(std::log(f) / std::log(2.0) + 0.5));
    };
    for (auto& f : cs) {
        f = pow2(f);
    }
    for (auto& f : rs) {
        f = pow2(f);
    }

    // The improvement gate: extreme and mean equilibration of the rows and
    // columns, and the matrix's value ratio, before and after, costs aside.
    std::vector<Real> omn(nc, kBig);
    std::vector<Real> omx(nc, kSmall);
    std::ranges::fill(mn, kBig);
    std::ranges::fill(mx, kSmall);
    Real mat_min = kBig;
    Real mat_max = 0.0;
    struct Equilibration {
        Real min = kBig;
        Real max = 0.0;
        Real sum_log = 0.0;
        void add(Real lo, Real hi) {
            const Real e = 1.0 / std::sqrt(lo * hi);
            min = std::min(min, e);
            max = std::max(max, e);
            sum_log += std::log(e);
        }
    };
    Equilibration orig_row;
    Equilibration new_row;
    for (std::size_t i = 0; i < nr; ++i) {
        Real olo = kBig;
        Real ohi = kSmall;
        Real lo = kBig;
        Real hi = kSmall;
        for (Index p = rows[i]; p < rows[i + 1]; ++p) {
            const Real a = std::abs(vals[p]);
            if (a == 0.0) {
                continue;
            }
            const auto j = static_cast<std::size_t>(cols[p]);
            const Real v = a * rs[i] * cs[j];
            olo = std::min(olo, a);
            ohi = std::max(ohi, a);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            omn[j] = std::min(omn[j], a);
            omx[j] = std::max(omx[j], a);
            mn[j] = std::min(mn[j], v);
            mx[j] = std::max(mx[j], v);
            mat_min = std::min(mat_min, v);
            mat_max = std::max(mat_max, v);
        }
        orig_row.add(olo, ohi);
        new_row.add(lo, hi);
    }
    Equilibration orig_col;
    Equilibration new_col;
    for (std::size_t j = 0; j < nc; ++j) {
        orig_col.add(omn[j], omx[j]);
        new_col.add(mn[j], mx[j]);
    }
    if (deadline.passed()) {
        return std::nullopt;
    }
    const auto off_one = [](Real sum_log, std::size_t n) {
        const Real g = std::exp(sum_log / static_cast<Real>(n));
        return std::max(g, 1.0 / g);
    };
    const Real mean_improvement =
        std::sqrt((off_one(orig_col.sum_log, nc) * off_one(orig_row.sum_log, nr)) /
                  (off_one(new_col.sum_log, nc) * off_one(new_row.sum_log, nr)));
    const Real extreme_improvement = (orig_col.max / orig_col.min + orig_row.max / orig_row.min) /
                                     (new_col.max / new_col.min + new_row.max / new_row.min);
    const Real value_improvement = (orig_max / orig_min) / (mat_max / mat_min);
    if (extreme_improvement * mean_improvement * value_improvement < 1.0) {
        return keep_unscaled();
    }
    return true;
}

bool DualSimplexSolver::applyScaling(const Deadline& deadline) {
    if (!scaled_) {
        return true;
    }

    // Scale the matrix: A' = R * A * C where R = diag(row_scale_), C = diag(col_scale_).
    auto scaled = copySimplexMatrix(matrix_, false, deadline, [&](Index row, Index col, Real a) {
        const Real val = a * row_scale_[row] * col_scale_[col];
        if (std::abs(val) > kZeroTol) {
            return val;
        }
        scaling_dropped_ |= a != 0.0;
        return 0.0;
    });
    if (!scaled || deadline.passed()) {
        return false;
    }
    factors_available_ = false;
    dse_weights_valid_ = false;
    dse_row_exact_.clear();
    setMatrix(std::move(*scaled));
    ++scalings_;

    // Scale bounds: row bounds *= row_scale, col bounds /= col_scale (since x = C * x').
    for (Index i = 0; i < num_rows_; ++i) {
        if (row_lower_[i] != -kInf) {
            row_lower_[i] *= row_scale_[i];
        }
        if (row_upper_[i] != kInf) {
            row_upper_[i] *= row_scale_[i];
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        // x_j = col_scale_[j] * x'_j, so x'_j = x_j / col_scale_[j]
        // bounds: l_j / col_scale_[j] <= x'_j <= u_j / col_scale_[j]
        // But col_scale_ = 1/maxval, so we multiply bounds by maxval = 1/col_scale_.
        // Actually: x = C*x', so l <= x <= u becomes l <= C*x' <= u
        // For component j: l_j <= col_scale_j * x'_j <= u_j
        // So: l_j / col_scale_j <= x'_j <= u_j / col_scale_j
        if (col_lower_[j] != -kInf) {
            col_lower_[j] /= col_scale_[j];
        }
        if (col_upper_[j] != kInf) {
            col_upper_[j] /= col_scale_[j];
        }
        // Objective: c^T x = c^T C x' = (C c)^T x'. So c'_j = c_j * col_scale_j.
        obj_[j] *= col_scale_[j];
    }
    return true;
}

// ---------------------------------------------------------------------------
//  Build augmented matrix [A | -I]
// ---------------------------------------------------------------------------

std::optional<SparseMatrix> DualSimplexSolver::makeBasisMatrix(const SparseMatrix& matrix,
                                                               const Deadline& deadline) {
    return copySimplexMatrix(matrix, true, deadline, [](Index, Index, Real a) { return a; });
}

void DualSimplexSolver::setMatrix(SparseMatrix matrix) {
    matrix_ = std::move(matrix);
    ++matrix_serial_;
    augmented_current_ = false;
}

void DualSimplexSolver::appendMatrixRows(std::span<const Index> starts,
                                         std::span<const Index> indices,
                                         std::span<const Real> values) {
    const Index old_rows = matrix_.numRows();
    matrix_.appendRows(starts, indices, values);
    if (!augmented_current_) {
        return;
    }
    const Index num_new = matrix_.numRows() - old_rows;
    std::vector<Index> logical_starts;
    std::vector<Index> logical_indices;
    std::vector<Real> logical_values;
    logical_starts.reserve(static_cast<std::size_t>(num_new) + 1);
    logical_indices.reserve(indices.size() + static_cast<std::size_t>(num_new));
    logical_values.reserve(values.size() + static_cast<std::size_t>(num_new));
    logical_starts.push_back(0);
    for (Index i = old_rows; i < matrix_.numRows(); ++i) {
        const auto row = matrix_.row(i);
        logical_indices.insert(logical_indices.end(), row.indices.begin(), row.indices.end());
        logical_values.insert(logical_values.end(), row.values.begin(), row.values.end());
        logical_indices.push_back(matrix_.numCols() + i);
        logical_values.push_back(-1.0);
        logical_starts.push_back(static_cast<Index>(logical_values.size()));
    }
    augmented_.appendRows(logical_starts, logical_indices, logical_values, num_new);
}

void DualSimplexSolver::removeMatrixRows(std::span<const Index> row_map) {
    matrix_.removeRows(row_map);
    ++matrix_serial_;
    if (augmented_current_) {
        augmented_.removeRows(row_map, matrix_.numCols());
    }
}

bool DualSimplexSolver::buildBasisMatrixSource(const Deadline& deadline) {
    // A tree's node LPs differ in their bounds alone, so most solves find the
    // last one's copy, with the CSC its factorization built (#892).
    if (augmented_current_) {
        return !deadline.passed();
    }
    auto augmented = makeBasisMatrix(matrix_, deadline);
    if (!augmented || deadline.passed()) {
        return false;
    }
    augmented_ = std::move(*augmented);
    augmented_current_ = true;
    return true;
}

// ---------------------------------------------------------------------------
//  Variable bounds and costs
// ---------------------------------------------------------------------------

Real DualSimplexSolver::varLower(Index k) const {
    assert(k >= 0 && k < numVars());
    const std::size_t idx = static_cast<std::size_t>(k);
    Real lb = (k < num_cols_) ? col_lower_[k] : row_lower_[k - num_cols_];
    if (bound_perturb_active_ && lb != -kInf) {
        assert(lower_bound_perturb_.size() == static_cast<std::size_t>(numVars()));
        lb += lower_bound_perturb_[idx];
    }
    // Slack variable for row (k - num_cols_): s = Ax component.
    // Row i: row_lower_[i] <= a_i^T x <= row_upper_[i]
    // Slack s_i = a_i^T x, so row_lower_[i] <= s_i <= row_upper_[i].
    return lb;
}

Real DualSimplexSolver::varUpper(Index k) const {
    assert(k >= 0 && k < numVars());
    const std::size_t idx = static_cast<std::size_t>(k);
    Real ub = (k < num_cols_) ? col_upper_[k] : row_upper_[k - num_cols_];
    if (bound_perturb_active_ && ub != kInf) {
        assert(upper_bound_perturb_.size() == static_cast<std::size_t>(numVars()));
        ub -= upper_bound_perturb_[idx];
    }
    return ub;
}

Real DualSimplexSolver::varCost(Index k) const {
    if (k < num_cols_) {
        return obj_[k];
    }
    return 0.0;  // slacks have zero cost
}

// ---------------------------------------------------------------------------
//  Initial basis
// ---------------------------------------------------------------------------

void DualSimplexSolver::setupInitialBasis() {
    Index n = numVars();

    basis_.resize(num_rows_);
    nonbasic_.clear();
    nonbasic_.reserve(num_cols_);
    nonbasic_pos_.assign(n, -1);
    basis_pos_.assign(n, -1);
    var_status_.resize(n);
    primal_.resize(n);
    dual_.resize(num_rows_);
    reduced_cost_.resize(n);

    // Initialize pricing weights.
    devex_weights_.assign(num_rows_, 1.0);
    dse_row_exact_.clear();
    devex_reset_count_ = 0;
    // A new basis, mid-pass too (a crash restart), takes a new HiGHS Devex
    // framework (#568), begun at its first Devex pivot.
    devex_reference_.clear();
    dse_active_ = false;
    dse_weights_valid_ = false;
    dse_fell_back_ = false;
    dse_pivots_since_init_ = 0;
    dse_btran_work_ = 0.0;
    dse_total_work_ = 0.0;
    dse_window_pivots_ = 0;

    // All slacks basic.
    for (Index i = 0; i < num_rows_; ++i) {
        Index slack = num_cols_ + i;
        basis_[i] = slack;
        basis_pos_[slack] = i;
        var_status_[slack] = BasisStatus::Basic;
    }

    // Structural variables nonbasic.
    // With all-slack basis, y = 0 (slack costs are 0), so reduced_cost_j = c_j.
    // For dual feasibility: rc_j >= 0 if at lower, rc_j <= 0 if at upper.
    for (Index j = 0; j < num_cols_; ++j) {
        Real lb = col_lower_[j];
        Real ub = col_upper_[j];
        Real cj = obj_[j];

        bool has_lower = (lb != -kInf);
        bool has_upper = (ub != kInf);

        if (has_lower && has_upper && std::abs(lb - ub) < kZeroTol) {
            // Fixed.
            var_status_[j] = BasisStatus::Fixed;
            primal_[j] = lb;
        } else if (!has_lower && !has_upper) {
            // Free variable. Place at 0 and apply cost shifting for dual feasibility.
            var_status_[j] = BasisStatus::Free;
            primal_[j] = 0.0;
        } else if (cj >= 0.0 && has_lower) {
            // rc = c_j >= 0, at lower is dual feasible.
            var_status_[j] = BasisStatus::AtLower;
            primal_[j] = lb;
        } else if (cj < 0.0 && has_upper) {
            // rc = c_j < 0, at upper is dual feasible.
            var_status_[j] = BasisStatus::AtUpper;
            primal_[j] = ub;
        } else if (has_lower) {
            // Only lower bound. rc = c_j must be >= 0 for dual feasibility.
            // If c_j < 0, apply cost shifting: shift c_j up to 0.
            var_status_[j] = BasisStatus::AtLower;
            primal_[j] = lb;
        } else {
            // Only upper bound.
            var_status_[j] = BasisStatus::AtUpper;
            primal_[j] = ub;
        }

        nonbasic_.push_back(j);
        nonbasic_pos_[j] = static_cast<Index>(nonbasic_.size() - 1);
    }
}

// ---------------------------------------------------------------------------
//  Compute primals: x_B = B^{-1} * (b - N * x_N)
// ---------------------------------------------------------------------------

void DualSimplexSolver::computePrimals() {
    // Row i's logical is its activity s_i = a_i^T x, so [A | -I][x; s] = 0
    // and B x_B = -N x_N, where column k of [A | -I] (augmented_) is a
    // column of A for a structural and -e_i for the logical of row i.

    // rhs = - sum_{k in N} a_k * x_k
    // where a_k is column k of A_aug = [A | -I].
    std::vector<Real> rhs(num_rows_, 0.0);
    lapWork(ActualWorkStats::Other);
    // Charge: each nonbasic, the entries of those off zero, and the rows.
    std::uint64_t visited = nonbasic_.size() + 2 * static_cast<std::uint64_t>(num_rows_);

    for (Index k : nonbasic_) {
        Real xk = primal_[k];
        if (std::abs(xk) < kZeroTol) {
            continue;
        }

        if (k < num_cols_) {
            // Structural: a_k = column k of A.
            auto cv = matrix_.col(k);
            visited += static_cast<std::uint64_t>(cv.size());
            for (Index p = 0; p < cv.size(); ++p) {
                rhs[cv.indices[p]] -= cv.values[p] * xk;
            }
        } else {
            // Slack (n+i): a_k = -e_i in [A|-I]. So contribution = -(-e_i)*x_k = e_i * x_k.
            Index i = k - num_cols_;
            rhs[i] += xk;
        }
    }

    // Solve B * x_B = rhs using FTRAN.
    lu_.ftran(rhs);

    // Assign basic variable values.
    for (Index i = 0; i < num_rows_; ++i) {
        primal_[basis_[i]] = rhs[i];
    }
    ++primal_epoch_;
    chargeWork(ActualWorkStats::Rebuild, visited);
    lapWork(ActualWorkStats::Rebuild);
}

// ---------------------------------------------------------------------------
//  Compute duals and reduced costs
// ---------------------------------------------------------------------------

void DualSimplexSolver::computeDuals() {
    // y = B^{-T} * c_B
    // Reduced cost: rc_k = c_k - y^T * a_k
    //   For structural k: rc_k = c_k - y^T * A_col_k
    //   For slack (n+i): rc_{n+i} = 0 - y^T * (-e_i) = y_i

    std::vector<Real> cb(num_rows_, 0.0);
    lapWork(ActualWorkStats::Other);
    std::uint64_t basic_entries = 0;
    for (Index i = 0; i < num_rows_; ++i) {
        const Index k = basis_[i];
        cb[i] = varCost(k);
        if (k < num_cols_) {
            basic_entries += static_cast<std::uint64_t>(matrix_.col(k).size());
        }
    }
    const std::uint64_t col_entries =
        static_cast<std::uint64_t>(matrix_.numNonzeros()) - basic_entries;
    // Charge: each variable, the dot product of each nonbasic structural
    // column, and the rows.
    const std::uint64_t visited = static_cast<std::uint64_t>(numVars()) +
                                  2 * static_cast<std::uint64_t>(num_rows_) + col_entries;

    // BTRAN: y = B^{-T} * c_B
    lu_.btran(cb);
    dual_ = cb;

    // Reduced costs of the structurals, rc_k = c_k - y^T * A_col_k: along the
    // rows that have a multiplier where those hold fewer entries than the
    // nonbasic columns. Rows and columns are both stored in order and a zero
    // y_i takes nothing off, so the terms and their order are the same, and so
    // are the numbers, but for the sign of a zero, unless the compiler fuses
    // the loop by columns (GCC does not). The charge is the columns' either way.
    std::uint64_t row_entries = 0;
    for (Index i = 0; i < num_rows_; ++i) {
        if (dual_[i] != 0.0) {
            row_entries += static_cast<std::uint64_t>(matrix_.row(i).size());
        }
    }
    if (row_entries < col_entries) {
        std::copy_n(obj_.begin(), num_cols_, reduced_cost_.begin());
        for (Index i = 0; i < num_rows_; ++i) {
            const Real yi = dual_[i];
            if (yi == 0.0) {
                continue;
            }
            // Not a loop here: the compiler may fuse its products into the
            // subtractions, where it does not in the loop by columns.
            const auto rv = matrix_.row(i);
            addScaledUntracked(reduced_cost_.data(), -yi, rv.indices, rv.values);
        }
    } else {
        for (Index k = 0; k < num_cols_; ++k) {
            if (var_status_[k] == BasisStatus::Basic) {
                continue;  // zeroed below
            }
            Real rc = obj_[k];
            auto cv = matrix_.col(k);
            for (Index p = 0; p < cv.size(); ++p) {
                rc -= dual_[cv.indices[p]] * cv.values[p];
            }
            reduced_cost_[k] = rc;
        }
    }
    // Slack (n+i): rc = 0 - y^T * (-e_i) = y_i. A basic variable has none.
    std::copy_n(dual_.begin(), num_rows_, reduced_cost_.begin() + num_cols_);
    for (Index i = 0; i < num_rows_; ++i) {
        reduced_cost_[basis_[i]] = 0.0;
    }
    chargeWork(ActualWorkStats::Rebuild, visited);
    lapWork(ActualWorkStats::Rebuild);
}

Real DualSimplexSolver::dualBound(std::span<const Real> cost, std::vector<Real>& y,
                                  std::vector<Real>& d) {
    lapWork(ActualWorkStats::Other);
    const auto m = static_cast<std::size_t>(num_rows_);
    y.assign(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        const Index k = basis_[i];
        y[i] = k < num_cols_ ? cost[static_cast<std::size_t>(k)] : 0.0;
    }
    lu_.btran(y);
    return lagrangianBound(cost, y, d, /*of_basis=*/true);
}

Real DualSimplexSolver::lagrangianBound(std::span<const Real> cost, std::vector<Real>& y,
                                        std::vector<Real>& d, bool of_basis) {
    const auto n = static_cast<std::size_t>(num_cols_);
    const auto m = static_cast<std::size_t>(num_rows_);
    d.assign(n + m, 0.0);

    // min c'x over rl <= Ax <= ru, l <= x <= u is at least
    //   sum_i (y_i > 0 ? y_i rl_i : y_i ru_i) + sum_j (d_j > 0 ? d_j l_j : d_j u_j)
    // for any y, with d = c - A'y. So a multiplier that needs an infinite side
    // is set to zero and the bound still holds; d_j has no such freedom.
    Real bound = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        const Real side = y[i] > 0.0 ? row_lower_[i] : row_upper_[i];
        if (y[i] == 0.0 || (of_basis && basis_pos_[n + i] >= 0) || std::abs(side) == kInf) {
            y[i] = 0.0;
            continue;
        }
        bound += y[i] * side;
        d[n + i] = y[i];
    }
    // Charge: as computeDuals, the variables, the rows and the columns priced.
    std::uint64_t visited = n + 3 * static_cast<std::uint64_t>(m);

    // The bound that the rows imply for a column without one of its own:
    // each row's side less the least (or most) the other columns can add.
    // Infinite when no row gives one.
    struct Activity {
        Real sum = 0.0;  // of the finite terms
        Int infinite = 0;
    };
    std::vector<Activity> least;
    std::vector<Activity> most;
    const auto term = [&](Index j, Real a, bool minimum) {
        return a * ((a > 0.0) == minimum ? col_lower_[j] : col_upper_[j]);
    };
    const auto impliedBound = [&](Index j, bool upper) {
        if (least.empty()) {
            least.resize(m);
            most.resize(m);
            for (Index i = 0; i < num_rows_; ++i) {
                const auto rv = matrix_.row(i);
                visited += static_cast<std::uint64_t>(rv.size());
                for (Index p = 0; p < rv.size(); ++p) {
                    for (const bool minimum : {true, false}) {
                        if (rv.values[p] == 0.0) {
                            continue;
                        }
                        auto& act = (minimum ? least : most)[static_cast<std::size_t>(i)];
                        const Real t = term(rv.indices[p], rv.values[p], minimum);
                        if (std::isfinite(t)) {
                            act.sum += t;
                        } else {
                            ++act.infinite;
                        }
                    }
                }
            }
        }
        Real implied = upper ? kInf : -kInf;
        const auto cv = matrix_.col(j);
        visited += static_cast<std::uint64_t>(cv.size());
        for (Index p = 0; p < cv.size(); ++p) {
            const Real a = cv.values[p];
            const Index i = cv.indices[p];
            const bool minimum = (a > 0.0) == upper;
            const Real side = minimum ? row_upper_[i] : row_lower_[i];
            if (a == 0.0 || std::abs(side) == kInf) {
                continue;
            }
            const auto& act = (minimum ? least : most)[static_cast<std::size_t>(i)];
            const Real own = term(j, a, minimum);
            const bool own_finite = std::isfinite(own);
            if (act.infinite != (own_finite ? 0 : 1)) {
                continue;
            }
            const Real limit = (side - (own_finite ? act.sum - own : act.sum)) / a;
            implied = upper ? std::min(implied, limit) : std::max(implied, limit);
        }
        // Room for the round-off of the sums.
        const Real room = kImpliedBoundRoom * std::max(1.0, std::abs(implied));
        return upper ? implied + room : implied - room;
    };

    for (std::size_t j = 0; j < n; ++j) {
        const auto cv = matrix_.col(static_cast<Index>(j));
        visited += static_cast<std::uint64_t>(cv.size());
        Real dj = cost[j];
        Real largest = std::abs(dj);
        for (Index p = 0; p < cv.size(); ++p) {
            const Real price = y[static_cast<std::size_t>(cv.indices[p])] * cv.values[p];
            dj -= price;
            largest = std::max(largest, std::abs(price));
        }
        if (dj == 0.0) {
            continue;
        }
        const bool basic = of_basis && basis_pos_[j] >= 0;
        Real side = dj > 0.0 ? col_lower_[j] : col_upper_[j];
        if (std::abs(side) == kInf) {
            // However small d_j is, a column that can move far makes its term
            // large, so no tolerance applies here (#693 is the same trap for
            // an Optimal). Only the round-off of the sum counts as zero; a
            // basic column's d_j is all round-off, that of the BTRAN included.
            if (std::abs(dj) <= kCutoffRoundOff * largest) {
                continue;
            }
            side = impliedBound(static_cast<Index>(j), dj < 0.0);
            if (std::abs(side) == kInf) {
                if (basic && std::abs(dj) <= kResolvableRelTol * largest) {
                    continue;
                }
                bound = -kInf;
                break;
            }
        }
        bound += dj * side;
        if (!basic) {
            d[j] = dj;
        }
    }
    chargeWork(ActualWorkStats::Rebuild, visited);
    lapWork(ActualWorkStats::Rebuild);
    return std::isfinite(bound) ? bound : -kInf;
}

Real DualSimplexSolver::provenBound() {
    std::vector<Real> y;
    std::vector<Real> d;
    const auto cost = std::span<const Real>(obj_).first(static_cast<std::size_t>(num_cols_));
    Real bound = -kInf;
    if (has_basis_ && factors_available_ && lu_.dimension() == num_rows_ &&
        factors_structure_serial_ == structure_serial_) {
        bound = dualBound(cost, y, d);
    } else if (static_cast<Index>(reduced_cost_.size()) == numVars()) {
        // Stopped inside a factorization. The logicals' reduced costs are the
        // last iteration's multipliers, for the working costs.
        y.assign(reduced_cost_.begin() + num_cols_, reduced_cost_.end());
        if (std::any_of(y.begin(), y.end(), [](Real v) { return v != 0.0; })) {
            bound = lagrangianBound(cost, y, d, /*of_basis=*/false);
        }
    }
    // The multipliers zero: each column at its cheapest bound.
    Real from_columns = 0.0;
    for (Index j = 0; j < num_cols_; ++j) {
        if (obj_[j] != 0.0) {
            from_columns += obj_[j] * (obj_[j] > 0.0 ? col_lower_[j] : col_upper_[j]);
        }
    }
    if (std::isfinite(from_columns)) {
        bound = std::max(bound, from_columns);
    }
    return (sense_ == Sense::Maximize ? -bound : bound) + obj_offset_;
}

// ---------------------------------------------------------------------------
//  Refactorize
// ---------------------------------------------------------------------------

void DualSimplexSolver::refactorize() {
    ++pending_edit_refactors_;
    ++factorization_serial_;
    factors_available_ = false;
    factors_available_ = lu_.factorizeUntil(augmented_, basis_, {});
    factors_structure_serial_ = structure_serial_;
}

bool DualSimplexSolver::refactorize(const Deadline& deadline, Int RefactorStats::* trigger) {
    ++(refactor_stats_.*trigger);
    // Build the basis matrix: for each basis position i, the column of [A | -I].
    // We need a SparseMatrix whose column j is the basis_[j] column of [A | -I].
    // SparseLU::factorize(matrix, basis_cols) extracts columns basis_cols[i] from matrix.
    // So we need augmented_ to be [A | -I] and pass basis_ as basis_cols.

    // LU applies its permutations internally. FTRAN/BTRAN still address the
    // same basis positions, so a reinversion alone leaves DSE weights valid.
    // Only where basis_ is what the updates made of the last factors: not a
    // crash, restart, restore or a new pass's basis.
    const bool basis_from_updates =
        trigger != &RefactorStats::start && trigger != &RefactorStats::singular_recovery &&
        trigger != &RefactorStats::singular_backtrack && trigger != &RefactorStats::stall_restart &&
        trigger != &RefactorStats::cold_restore && trigger != &RefactorStats::unscaled_cleanup;
    if (basis_check_samples_ > 0 && basis_from_updates && factors_available_ &&
        lu_.numUpdates() > 0) {
        ++basis_check_.checks;
        basis_check_.max_residual =
            std::max(basis_check_.max_residual,
                     lu_.identityResidualForTesting(augmented_, basis_, basis_check_samples_));
    }
    ++factorization_serial_;
    factors_available_ = false;
    factors_available_ = lu_.factorizeUntil(augmented_, basis_, deadline);
    factors_structure_serial_ = structure_serial_;
    return factors_available_;
}

// ---------------------------------------------------------------------------
//  Solve
// ---------------------------------------------------------------------------

const char* DualSimplexSolver::ActualWorkStats::name(std::size_t p) {
    constexpr std::array<const char*, kNumPhases> kNames = {
        "rebuild",      "pricing",     "row solve",     "row price",   "ratio test",
        "column solve", "flip update", "primal update", "dual update", "weight update",
        "weight init",  "LU update",   "other"};
    return p < kNames.size() ? kNames[p] : "";
}

void DualSimplexSolver::lapOpenWork(ActualWorkStats::Phase p) {
    auto& e = actual_work_.phase[p];
    const std::uint64_t lu_now = lu_.workUnits().ticks();
    e.lu += lu_now - actual_lu_mark_;
    actual_lu_mark_ = lu_now;
    if (options_.actual_work_times) {
        const auto now = SolveClock::now();
        e.seconds += std::chrono::duration<double>(now - actual_time_mark_).count();
        actual_time_mark_ = now;
    }
}

LpResult DualSimplexSolver::solve() {
    optimal_basis_current_ = false;
    optimal_basis_from_unscaled_cleanup_ = false;
    // The earlier of the two limits (#351) covers all passes and factorizations.
    const auto deadline = Deadline::after(options_.max_solve_seconds)
                              .limitBy(options_.deadline)
                              .orStop(options_.stop_flag);
    // The row-price counters cover the whole call, cold retry and unscaled
    // clean-up included; each pass restarts only the density history.
    row_price_stats_ = RowPriceStats{};
    dse_fallback_stats_ = DseFallbackStats{};
    dse_init_stats_ = DseInitStats{};
    chuzr_stats_ = ChuzrStats{};
    actual_work_ = ActualWorkStats{};
    // LU ticks from before this call (edits, tableau rows) are not its work.
    actual_lu_mark_ = lu_.workUnits().ticks();
    // The work limit's count W (#651) starts here and covers every pass.
    solve_work_mark_ = lu_.totalRefactorWork();
    setup_work_ = 0;
    setup_work_taken_ = false;
    struct WorkScope {
        DualSimplexSolver& s;
        ~WorkScope() {
            s.lapWork(ActualWorkStats::Other);  // what followed the last pass
            s.last_solve_work_ = s.actual_work_open_ ? s.solveWorkSoFar() : 0;
            if (!s.setup_work_taken_) {
                s.setup_work_ = s.last_solve_work_;
            }
            s.actual_work_open_ = false;
        }
    } work_scope{*this};
    actual_work_open_ = options_.actual_work_counter || work_limit_ > 0;
    if (actual_work_open_ && options_.actual_work_times) {
        actual_time_mark_ = SolveClock::now();
    }
    degeneracy_stats_ = DegeneracyStats{};
    basis_start_stats_ = {};
    refactor_stats_ = RefactorStats{};
    refactor_stats_.edits = std::exchange(pending_edit_refactors_, 0);
    // A HiGHS Devex framework (#568) lasts one call, as HiGHS begins one at
    // each solve that starts on Devex.
    devex_reference_.clear();
    // The switch back to DSE after a Devex stall (#712) lasts one call too:
    // the next one starts where Auto's fallback left it, on Devex, unless
    // auto_dse_each_solve takes it back to DSE (#775).
    auto_devex_pivots_ = 0;
    dse_stall_switched_ = false;
    dse_exact_init_pending_ = false;
    if (options_.auto_dse_each_solve && options_.pricing == PricingStrategy::Auto &&
        dse_fell_back_ && has_basis_) {
        dse_fell_back_ = false;
        dse_exact_init_pending_ = retainDseWeights() && !dse_weights_valid_;
        ++dse_fallback_stats_.dse_solve_restarts;
    }
    struct StallSwitchScope {
        DualSimplexSolver& s;
        ~StallSwitchScope() {
            s.dse_exact_init_pending_ = false;
            if (!s.dse_stall_switched_) {
                return;
            }
            s.dse_stall_switched_ = false;
            s.dse_fell_back_ = true;
            s.dse_active_ = false;
            s.dse_weights_valid_ = false;
            s.dse_row_exact_.clear();
            std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
            s.devex_reset_count_ = 0;
            s.devex_clamp_row_ = -1;
        }
    } stall_switch_scope{*this};
    repair_overshot_ = false;
    box_phase1_ran_ = false;
    may_keep_factors_ = options_.keep_start_factors;
    LpResult res = solveWithColdFallback(deadline);
    // Overshooting a primal repair row (#539) trusts the dual phase to find
    // an entry that repairs it, which the row check before the pivot only
    // approximates: the row changes with the pivot, and the dual ratio test
    // rejects entries the check admits. When it finds none it reports an
    // Infeasible whose ray cannot hold. A call that overshot and ends there
    // is solved again cold, pivoting on every repair row as before #539. So
    // is one that ran the box dual phase 1: its basis can lead the main pass
    // to the same end without an overshoot (#609), and so can a triangular
    // crash basis (#614). The re-solve leaves out all three, as any can cause it.
    if (res.status == Status::Infeasible &&
        (repair_overshot_ || box_phase1_ran_ || basis_start_stats_.crash_pivots > 0) &&
        !dualRayMeetsContract() && res.iterations < iter_limit_ && !workLimitReached() &&
        !deadline.passed()) {
        // Restores the limit and the options on every exit, a throw too.
        struct RetryScope {
            DualSimplexSolver& s;
            Int iter_limit;
            bool box_phase1;
            TriangularCrash triangular_crash;
            ~RetryScope() {
                s.iter_limit_ = iter_limit;
                s.options_.box_phase1 = box_phase1;
                s.options_.triangular_crash = triangular_crash;
                s.repair_overshoot_enabled_ = true;
            }
        } scope{*this, iter_limit_, options_.box_phase1, options_.triangular_crash};
        iter_limit_ -= res.iterations;
        has_basis_ = false;
        options_.box_phase1 = false;
        options_.triangular_crash = TriangularCrash::Off;
        repair_overshoot_enabled_ = false;
        LpResult retry = solveWithColdFallback(deadline);
        retry.iterations += res.iterations;
        retry.work_units += res.work_units;
        iterations_ = retry.iterations;
        // A re-solve that stops on a limit leaves a cold point whose
        // objective strong branching would read as a gain; the verdict it
        // replaces was no proof, so it is withdrawn as that one would be
        // (#318).
        if (retry.status == Status::IterLimit || retry.status == Status::TimeLimit) {
            return withdrawVerdict(retry, Status::Error);
        }
        res = retry;
    }
    // An Infeasible whose ray fails the getDualRay() contract in the model's
    // units is no proof: that check is the certificate, not stricter than it,
    // so #249's reason to leave a cold verdict unchecked does not apply. Of the
    // cuts audit's cold rays the clean-up cannot repair, a third came from
    // feasible models (cuts seed 44: a free column needed at 2.3e7 against
    // coefficients of 0.0026 and 2.75e8, its pivot skipped as round-off). A
    // wrong Infeasible prunes a node and teaches a conflict, so the verdict is
    // withdrawn to Error, which B&B retries cold and then drops with its
    // bound kept (#318). Not only an unchecked verdict: a checked Optimal
    // whose point misses a column bound is cleaned up, and that re-solve's
    // Infeasible is unchecked; a checked Infeasible passes again unchanged.
    if (res.status == Status::Infeasible && !dualRayMeetsContract()) {
        return withdrawVerdict(res, Status::Error);
    }
    // Nor is an Optimal whose objective overflowed or is NaN: every pruning
    // test against it is false, and B&B would branch on a point at infinity.
    // Column bounds past 1e306 gave such optima (#1207).
    if (res.status == Status::Optimal && !std::isfinite(res.objective)) {
        return withdrawVerdict(res, Status::Error);
    }
    optimal_basis_current_ = res.status == Status::Optimal && has_basis_;
    return res;
}

bool DualSimplexSolver::allSlackBasisNeedsBoxPhase1() const {
    // With every slack basic, y = 0 and each structural's reduced cost is its
    // cost; setupInitialBasis puts a boxed column on the bound its sign asks
    // for, so only a column missing that bound is dual infeasible.
    for (Index j = 0; j < num_cols_; ++j) {
        const bool has_lower = col_lower_[j] != -kInf;
        const bool has_upper = col_upper_[j] != kInf;
        const Real cj = obj_[j];
        if ((has_lower && !has_upper && cj < -kDualTol) ||
            (!has_lower && has_upper && cj > kDualTol) ||
            (!has_lower && !has_upper && std::abs(cj) > kDualTol)) {
            return true;
        }
    }
    return false;
}

bool DualSimplexSolver::reducedCostsNeedBoxPhase1() {
    // Charge: the nonbasics.
    chargeWork(ActualWorkStats::Rebuild, nonbasic_.size());
    return std::ranges::any_of(nonbasic_, [&](Index k) {
        const Real d = reduced_cost_[k];
        return (d < -kDualTol && varUpper(k) == kInf) || (d > kDualTol && varLower(k) == -kInf);
    });
}

void DualSimplexSolver::beginDevexFramework(Index entered, Index left) {
    // HEkkDual::initialiseDevexFramework.
    // Charge: the weights and the reference flag of each variable.
    chargeWork(ActualWorkStats::WeightUpdate,
               devex_weights_.size() + static_cast<std::uint64_t>(numVars()));
    std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
    dse_row_exact_.clear();
    devex_reset_count_ = 0;
    devex_clamp_row_ = -1;
    ++dse_fallback_stats_.devex_frameworks;
    const auto num_vars = static_cast<std::size_t>(numVars());
    devex_reference_.resize(num_vars);
    for (std::size_t k = 0; k < num_vars; ++k) {
        devex_reference_[k] = basis_pos_[k] >= 0 ? 1 : 0;
    }
    if (entered >= 0) {
        devex_reference_[static_cast<std::size_t>(entered)] = 0;
    }
    if (left >= 0) {
        devex_reference_[static_cast<std::size_t>(left)] = 1;
    }
}

// The box dual phase 1 (Fourer's subproblem form; Koberstein, PhD thesis,
// Paderborn 2005, ch. 4; Huangfu and Hall, Math. Prog. Comp. 2018). Every
// bound is replaced by a box, which zeroes the right-hand side: the auxiliary
// LP min c'x, [A | -I][x; s] = 0, all of x and s boxed. Every variable is
// boxed, so the crash basis is dual feasible once each nonbasic sits on the
// bound its reduced cost asks for, and the dual solves it without cost shifts.
// Its optimal basis is dual feasible for the true bounds wherever the bound a
// reduced cost asks for exists; the main pass, warm from it, starts dual
// infeasible only where it does not: its cost shifts take the structurals,
// and the primal phase what is left on the logicals.
//
// The box pass's cost perturbation is made for the true bounds, as HiGHS's,
// but box_phase1_cost_perturbation_scale times its size, and the box pass
// stops at the perturbed optimum.
//
// Three deviations from the references. They read a negative box optimum as
// a proof that the LP is dual infeasible; here the main pass runs whatever
// the box pass ended on and reaches that verdict as a cold start would,
// through its cost shifts and primal phase. HiGHS's dual phase 2 carries on
// with phase 1's perturbed costs; here the main pass perturbs afresh at the
// usual size. Against carrying the scaled perturbation on, measured on the
// #539 panel: pilot87's clean-up 2386 -> 435 primal pivots, greenbea 8972 ->
// 9660 iterations, panel total 122974 -> 121352. And the main pass signs a
// boxed nonbasic's perturbation by the bound it sits on rather than by its
// cost as HiGHS's initialiseCost does: off the slack basis the two can
// differ, and the cost's sign would push its reduced cost to the wrong side.
//
// Warm (warm_box_phase1, #664), the box pass starts from the current basis,
// each nonbasic on the box bound its reduced cost asks for, and is perturbed
// as a cold one is; the rest is the same.
// This is HiGHS's warm dual, which enters dual phase 1 whenever dual
// infeasibilities remain after its flips (HEkkDual::solve).
LpResult DualSimplexSolver::solveWithBoxPhase1(const Deadline& deadline, bool warm) {
    double start_work = 0.0;
    if (warm) {
        // The main pass checks the reduced costs it starts from and, if they
        // ask for the box pass, returns before its first pivot.
        warm_box_check_ = WarmBoxCheck::Pending;
        const LpResult start = solveFromCurrentBasis(deadline);
        if (std::exchange(warm_box_check_, WarmBoxCheck::Off) != WarmBoxCheck::Needed) {
            return start;
        }
        start_work = start.work_units;
    } else {
        // The crash passes, off by default, can move the start off the
        // all-slack basis the check prices; with either on, the box pass
        // always runs.
        const bool crash_moves_start =
            (options_.enable_structural_crash && options_.structural_crash_max_swaps > 0) ||
            (options_.enable_idiot_crash && options_.idiot_crash_passes > 0);
        if (!crash_moves_start && !allSlackBasisNeedsBoxPhase1()) {
            return solveFromCurrentBasis(deadline);
        }
    }

    const auto boxBounds = [](Real& lo, Real& up) {
        const bool has_lower = lo != -kInf;
        const bool has_upper = up != kInf;
        if (has_lower && has_upper) {
            lo = 0.0;
            up = 0.0;
        } else if (has_lower) {
            lo = 0.0;
            up = 1.0;
        } else if (has_upper) {
            lo = -1.0;
            up = 0.0;
        } else {
            lo = -1000.0;
            up = 1000.0;
        }
    };
    // Restores the true bounds and options on every exit, a throw included.
    struct Restore {
        DualSimplexSolver& s;
        std::vector<Real> col_lower, col_upper, row_lower, row_upper;
        std::optional<bool> enable_bfrt;
        Real cost_perturbation_multiplier;
        bool active = true;
        void operator()() {
            if (!active) {
                return;
            }
            active = false;
            s.col_lower_ = std::move(col_lower);
            s.col_upper_ = std::move(col_upper);
            s.row_lower_ = std::move(row_lower);
            s.row_upper_ = std::move(row_upper);
            s.options_.enable_bfrt = enable_bfrt;
            s.options_.cost_perturbation_multiplier = cost_perturbation_multiplier;
            s.box_phase1_pass_ = false;
            s.box_true_col_lower_ = nullptr;
            s.box_true_col_upper_ = nullptr;
        }
        ~Restore() { (*this)(); }
    } restore{*this,
              col_lower_,
              col_upper_,
              row_lower_,
              row_upper_,
              options_.enable_bfrt,
              options_.cost_perturbation_multiplier};
    options_.cost_perturbation_multiplier *= options_.box_phase1_cost_perturbation_scale;
    box_true_num_boxed_ = 0;
    for (Index k = 0; k < numVars(); ++k) {
        const Real lb = varLower(k);
        const Real ub = varUpper(k);
        if (lb != -kInf && ub != kInf && ub - lb < 1e30) {
            ++box_true_num_boxed_;
        }
    }
    box_true_col_lower_ = restore.col_lower.data();
    box_true_col_upper_ = restore.col_upper.data();
    box_phase1_pass_ = true;
    box_phase1_ran_ = true;
    for (Index j = 0; j < num_cols_; ++j) {
        boxBounds(col_lower_[j], col_upper_[j]);
    }
    for (Index i = 0; i < num_rows_; ++i) {
        boxBounds(row_lower_[i], row_upper_[i]);
    }
    if (warm) {
        // Each nonbasic on the box bound its reduced cost asks for, as the
        // cold crash basis puts it: the box pass then starts dual feasible,
        // and primal infeasible wherever a nonbasic sits off zero. Left to
        // reconcileNonbasicStatus, nonbasics would sit at zero (free ones at
        // -1000), and a start whose only dual infeasibilities are logicals,
        // which the cost shifts never cover, would end the pass at once.
        // The main pass's start left them in reduced_cost_.
        for (Index k : nonbasic_) {
            const bool structural = k < num_cols_;
            const Index i = k - num_cols_;
            const Real lo = structural ? col_lower_[k] : row_lower_[i];
            const Real up = structural ? col_upper_[k] : row_upper_[i];
            if (lo == up) {
                continue;
            }
            const Real d = reduced_cost_[k];
            if (std::abs(d) <= kDualTol && (lo == 0.0 || up == 0.0)) {
                // Round-off at a degenerate warm optimum: the box end at
                // zero, the true bound's side, adds no infeasibility.
                var_status_[k] = lo == 0.0 ? BasisStatus::AtLower : BasisStatus::AtUpper;
            } else {
                var_status_[k] = d >= 0.0 ? BasisStatus::AtLower : BasisStatus::AtUpper;
            }
        }
    }
    // Every variable is boxed, so every ratio test may flip bounds.
    options_.enable_bfrt = true;

    const Int iter_limit = iter_limit_;
    start_factored_ = warm;  // set here, where no throw can leave it to a later pass
    const LpResult box = solveFromCurrentBasis(deadline);
    restore();
    degeneracy_stats_.box_phase1_iterations = box.iterations;
    // A DSE-to-Devex fallback in the box pass is kept for the main pass, as
    // it is kept within one pass: the box LP has the same matrix, and the
    // main pass goes on from its basis. Resetting it to DSE cost iterations
    // on the #539 panel (stocfor3 +1.5%, pilot87 +3%, 25fv47 +9%).

    // An Error or a stop before the factors leaves no basis; the main pass
    // then starts cold, as it would without the box pass.
    if (has_basis_) {
        // Reduced costs of the true costs, which the main pass perturbs.
        computeDuals();
        for (Index k : nonbasic_) {
            const Real lo = varLower(k);
            const Real up = varUpper(k);
            const bool has_lower = lo != -kInf;
            const bool has_upper = up != kInf;
            BasisStatus st = BasisStatus::Free;
            if (has_lower && has_upper) {
                if (std::abs(up - lo) < kZeroTol) {
                    st = BasisStatus::Fixed;
                } else {
                    st = reduced_cost_[k] >= 0.0 ? BasisStatus::AtLower : BasisStatus::AtUpper;
                }
            } else if (has_lower) {
                st = BasisStatus::AtLower;
            } else if (has_upper) {
                st = BasisStatus::AtUpper;
            }
            var_status_[k] = st;
            primal_[k] = st == BasisStatus::AtUpper ? up : (st == BasisStatus::Free ? 0.0 : lo);
        }
        computePrimals();
    }

    iter_limit_ = std::max<Int>(0, iter_limit - box.iterations);
    box_phase1_main_pass_ = has_basis_;
    LpResult res;
    try {
        res = solveFromCurrentBasis(deadline);
    } catch (...) {
        box_phase1_main_pass_ = false;
        iter_limit_ = iter_limit;
        throw;
    }
    box_phase1_main_pass_ = false;
    iter_limit_ = iter_limit;
    res.iterations += box.iterations;
    res.work_units += box.work_units + start_work;
    iterations_ = res.iterations;
    return res;
}

LpResult DualSimplexSolver::solveWithColdFallback(const Deadline& deadline) {
    const bool warm = has_basis_;
    const bool edit_init =
        std::exchange(structure_edited_, false) && warm && options_.warm_exact_dse_init;
    if (edit_init) {
        // The next DSE weight initialization, the first pass's, is exact.
        dse_weights_valid_ = false;
        dse_exact_init_pending_ = true;
    }
    // solve()'s exit drops a pending exact initialization (#775). A call that
    // ends before one (a limit hit first, or no DSE pass) keeps the edit for
    // the next call instead.
    struct EditScope {
        DualSimplexSolver& s;
        bool armed;
        ~EditScope() {
            if (armed && s.dse_exact_init_pending_) {
                s.structure_edited_ = true;
            }
        }
    } edit_scope{*this, edit_init};
    if (!warm && options_.box_phase1) {
        return cleanUpUnscaled(solveWithBoxPhase1(deadline, /*warm=*/false), deadline,
                               CleanupCheck::Unchecked);
    }
    LpResult res = warm && options_.warm_box_phase1 ? solveWithBoxPhase1(deadline, /*warm=*/true)
                                                    : solveFromCurrentBasis(deadline);
    // A warm basis can carry the solve into a corner its tolerances cannot
    // see out of: ill-conditioned pivots after addRows left optima that miss
    // rows or optimality badly in the model's own units, and Farkas rows that
    // lean on entries the current scaling makes look like zero (#241). Check
    // the verdict in the model's units and, when it does not hold, repair an
    // Optimal from its basis (#1129), and give what that does not settle to a
    // cold start, which takes another path, within what is left of the
    // iteration and time limits. A warm verdict that fails its check is never
    // returned (#249): with no budget left for the cold start it becomes that
    // limit's status on the warm point, and when the cold start stops on a
    // limit or Error, the cold status on the restored warm point. The cold
    // verdict is returned as a first cold solve's is, not withdrawn: the check
    // is stricter than the certificate and rejects many correct cold verdicts
    // (#249's measurements, #282). The unscaled clean-up still re-solves
    // a scaled cold Optimal or Infeasible the model's units refute (#307,
    // #306, #305), and solve() withdraws to Error an Infeasible whose ray
    // fails after it (#318). Under warm_verdict_as_cold a warm Optimal whose
    // point holds gets the same treatment and no more (#645); one whose point
    // misses, and an Infeasible, are treated as without it.
    if (!warm ||
        (options_.warm_verdict_as_cold && res.status == Status::Optimal && primalHoldsUnscaled())) {
        return cleanUpUnscaled(res, deadline, CleanupCheck::Unchecked);
    }
    if (res.status == Status::Optimal) {
        const UnscaledPoint point = unscaledPoint();
        if (optimalityHoldsUnscaled(point)) {
            return cleanUpUnscaled(res, deadline, CleanupCheck::Checked, &point);
        }
        // Repair it on the unscaled model from its own basis first: on
        // lotsize the cold starts took 82% of the tree's LP iterations
        // (#1129).
        if (scaled_ && has_basis_) {
            basis_start_stats_.reach_only_cleanup = true;
            const LpResult clean = cleanUpUnscaled(res, deadline, CleanupCheck::Refuted);
            if (clean.status == Status::Optimal || clean.status == Status::Infeasible ||
                clean.status == Status::Unbounded) {
                return clean;
            }
            // The clean-up restored the warm point. Carry its cost into the
            // cold retry or the limit status if it spent the remaining budget.
            res.iterations = clean.iterations;
            res.work_units = clean.work_units;
        }
    } else if (res.status != Status::Infeasible || dualRayMeetsContract()) {
        return cleanUpUnscaled(res, deadline, CleanupCheck::Checked);
    }
    if (res.iterations >= iter_limit_ || workLimitReached()) {
        return withdrawVerdict(res, Status::IterLimit);
    }
    const Int iter_limit = iter_limit_;
    if (deadline.passed()) {
        return withdrawVerdict(res, stoppedStatus(deadline));
    }
    // A cold run that stops on a limit has no verdict; the warm point is then
    // the better one to leave (strong branching reads IterLimit objectives),
    // so keep what it left to put back. Its verdict is not kept.
    auto primal = primal_;
    auto dual = dual_;
    auto reduced_cost = reduced_cost_;
    auto var_status = var_status_;
    auto basis = basis_;
    auto nonbasic = nonbasic_;
    auto basis_pos = basis_pos_;
    auto nonbasic_pos = nonbasic_pos_;
    const bool dse_fell_back = dse_fell_back_;
    const bool dse_active = dse_active_;
    const bool dse_weights_valid = dse_weights_valid_;
    std::vector<Real> dse_weights;
    if (dse_weights_valid) {
        dse_weights = devex_weights_;
    }
    iter_limit_ = iter_limit - res.iterations;
    basis_start_stats_.cold_fallback = true;
    basis_start_stats_.fallback_warm_iterations = res.iterations;
    has_basis_ = false;
    LpResult cold = solveFromCurrentBasis(deadline);
    iter_limit_ = iter_limit;
    cold.iterations += res.iterations;
    cold.work_units += res.work_units;
    iterations_ = cold.iterations;
    if (cold.status == Status::Optimal || cold.status == Status::Infeasible ||
        cold.status == Status::Unbounded || cold.status == Status::ObjectiveCutoff) {
        return cleanUpUnscaled(cold, deadline, CleanupCheck::Unchecked);
    }
    primal_ = std::move(primal);
    dual_ = std::move(dual);
    reduced_cost_ = std::move(reduced_cost);
    var_status_ = std::move(var_status);
    basis_ = std::move(basis);
    nonbasic_ = std::move(nonbasic);
    basis_pos_ = std::move(basis_pos);
    nonbasic_pos_ = std::move(nonbasic_pos);
    dual_ray_.clear();
    primal_ray_.clear();
    status_ = cold.status;
    dse_fell_back_ = dse_fell_back;
    dse_weights_valid_ = false;
    dse_row_exact_.clear();
    // The factors are the cold run's; getTableauRow (cut separation) reads
    // them against the restored basis.
    try {
        lapWork(ActualWorkStats::Other);
        has_basis_ = refactorize(deadline, &RefactorStats::cold_restore);
        lapWork(ActualWorkStats::Rebuild);
    } catch (const std::runtime_error&) {
        has_basis_ = false;
        return cold;
    }
    if (has_basis_ && retainDseWeights()) {
        if (dse_weights_valid) {
            devex_weights_ = std::move(dse_weights);
        } else {
            std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
        }
        dse_weights_valid_ = dse_weights_valid;
        dse_active_ = dse_active;
        devex_reset_count_ = 0;
        devex_clamp_row_ = -1;
    }
    res.status = cold.status;
    res.iterations = cold.iterations;
    res.work_units = cold.work_units;
    res.objective = getObjective();
    return res;
}

LpResult DualSimplexSolver::withdrawVerdict(LpResult res, Status status) {
    status_ = status;
    dual_ray_.clear();
    primal_ray_.clear();
    res.status = status;
    return res;
}

// The getDualRay() contract, in the model's units: a nonzero ray; every entry
// of d = A^T y meeting an infinite column bound round-off, below kPivotTol of
// the ray's largest term; and alpha - beta, the box minimum of d^T x less the
// row-side bound of y^T A x, not short of zero by more than kUnscaledRelTol
// of its terms (the margin perturbed bounds may cost, per the contract).
bool DualSimplexSolver::dualRayMeetsContract() const {
    if (std::all_of(dual_ray_.begin(), dual_ray_.end(), [](Real v) { return v == 0.0; })) {
        return false;
    }
    // In long double, as a certificate is checked, and a hair (kTie, relative)
    // stricter than kPivotTol: the ratio test drops an entry at kPivotTol of
    // the row's terms, so a d_j can sit on this threshold exactly. In double
    // the product kPivotTol * size rounds up onto it and passes a d_j the
    // model's units fail (cuts seed 59370: d5 = 0.0005 against terms of 5000,
    // on a model HiGHS finds feasible), and the scaled entries read back
    // through scales of 1/max carry round-off that can take a tie below the
    // threshold (cuts seed 2367: 0.00025 against 2500 in one row). A ray in
    // that band is no proof either way; it gets the clean-up, then Error.
    using Wide = long double;
    constexpr Wide kTie = 1e-12L;
    std::vector<Wide> d(static_cast<std::size_t>(num_cols_), 0.0L);
    Wide size = 0.0L;
    Wide beta = 0.0L;
    Wide mag = 0.0L;
    for (Index i = 0; i < num_rows_; ++i) {
        const Wide yi = dual_ray_[static_cast<std::size_t>(i)];
        if (yi == 0.0L) {
            continue;
        }
        const Wide rs = scaled_ ? row_scale_[i] : 1.0;
        const Real side = yi > 0.0L ? row_upper_[i] : row_lower_[i];
        if (!std::isfinite(side)) {
            return false;
        }
        beta += yi * side / rs;
        mag = std::max(mag, std::abs(yi * side / rs));
        const auto rv = matrix_.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const Index j = rv.indices[k];
            const Wide t = yi * rv.values[k] / (rs * (scaled_ ? col_scale_[j] : 1.0));
            d[static_cast<std::size_t>(j)] += t;
            size = std::max(size, std::abs(t));
        }
    }
    Wide alpha = 0.0L;
    for (Index j = 0; j < num_cols_; ++j) {
        const Wide dj = d[static_cast<std::size_t>(j)];
        if (dj == 0.0L) {
            continue;
        }
        const Real bound = dj > 0.0L ? col_lower_[j] : col_upper_[j];
        if (std::isfinite(bound)) {
            const Wide t = dj * bound * (scaled_ ? col_scale_[j] : 1.0);
            alpha += t;
            mag = std::max(mag, std::abs(t));
        } else if (std::abs(dj) > kPivotTol * (1.0L - kTie) * size) {
            return false;
        }
    }
    // A ray whose every side and finite bound term is zero has a gap of
    // exactly zero, and the margin below would accept it: it proves nothing
    // (#545). A gap within the margin of zero with nonzero terms is kept, as
    // the contract allows perturbed bounds that much.
    if (mag == 0.0L) {
        return false;
    }
    return alpha - beta > -kUnscaledRelTol * std::max(1.0L, mag);
}

// Whether dual_ray_ is a Farkas proof for the model, beyond round-off. Read
// on the scaled data through its scales, or during the unscaled clean-up
// (scaled_ false), on the entries, sides and
// bounds the scaling round trips give back: each within kData, relative, of
// the model's, unless scaling dropped an entry or summed duplicates, which
// leaves no proof. So each
// quantity is an interval, and the proof has to hold at its worst end (#602's
// reviews: a column's two entries an ulp apart can come back equal, and a d_j
// of exactly zero is then no proof that x_j may not grow):
// - d_j = sum_i y_i a_ij lies within r_j of what is summed, r_j the data and
//   summation error on sum_i |y_i a_ij|. The least d_j x_j over x_j's box is
//   concave in d_j, so it is least at an end of d_j's interval: an end above
//   zero needs a lower bound on x_j, one below zero an upper bound.
// - Where the column has no such bound, a row may imply one: (side less the
//   other columns' extreme activity over their boxes) / a, loosened by its
//   error. Outside the screen, a box takes the rows' implied bounds where
//   the model gives none, chained (#682). Without either the ray proves
//   nothing.
// - beta, the row-side bound of y^T A x, is raised by its error.
// alpha - beta must then exceed the long double sums' own error, and nothing
// more: the margin is round-off, not a share of the largest term. A ray that
// multiplies a row by 2e4 to prove a gap of 1e-5 has terms of 2e7, so 1e-12 of
// them refused a proof a hundred times its error, and the clean-up put back a
// point that misses a row by 1e-5 (#670). A deadline that passes leaves no
// proof.
bool DualSimplexSolver::dualRayProves(const Deadline& deadline, bool contract_d) const {
    using Wide = long double;
    if (scaling_dropped_ || deadline.passed() ||
        dual_ray_.size() != static_cast<std::size_t>(num_rows_)) {
        return false;
    }
    constexpr Wide kInfW = std::numeric_limits<Wide>::infinity();
    // Each scaling and its unscaling round an entry, side or bound to double
    // at most four times (by one or two factors each way): within 2 eps of
    // what they were given, relative. Rescaling (rescaleKeepingBasis())
    // repeats the round trip on the data, so it is 2 eps per scaling since
    // load(). Twice that. On scaled data (#655) the scaled values are read
    // back in long double, which adds no double rounding to the round trip.
    const Wide kData = 4.0L * static_cast<Wide>(std::max<Index>(scalings_, 1)) *
                       std::numeric_limits<Real>::epsilon();
    // The model's entries, sides and bounds, read through the scales when the
    // data is scaled; dual_ray_ is in the model's units either way.
    const auto rowScale = [&](Index i) -> Wide { return scaled_ ? row_scale_[i] : 1.0L; };
    const auto colScale = [&](Index j) -> Wide { return scaled_ ? col_scale_[j] : 1.0L; };
    const auto entry = [&](Index i, Index j, Real a) -> Wide {
        return Wide{a} / (rowScale(i) * colScale(j));
    };
    const auto rowSide = [&](Index i, Real side) -> Wide { return Wide{side} / rowScale(i); };
    const auto colBound = [&](Index j, Real bound) -> Wide { return Wide{bound} * colScale(j); };
    // A long double sum of n products is within (n + 1) kSum of their
    // absolute sum.
    constexpr Wide kSum = std::numeric_limits<Wide>::epsilon();
    const auto n = static_cast<std::size_t>(num_cols_);
    std::vector<Wide> d(n, 0.0L);
    std::vector<Wide> d_abs(n, 0.0L);  // sum_i |y_i a_ij|
    std::vector<Index> d_count(n, 0);
    Wide beta = 0.0L;
    Wide beta_abs = 0.0L;
    Wide mag = 0.0L;  // the largest term of alpha or beta: none, no proof (#545)
    Index count = 0;  // their number
    for (Index i = 0; i < num_rows_; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return false;
        }
        const Wide yi = dual_ray_[static_cast<std::size_t>(i)];
        if (yi == 0.0L) {
            continue;
        }
        const Real side = yi > 0.0L ? row_upper_[i] : row_lower_[i];
        if (!std::isfinite(side)) {
            return false;
        }
        const Wide t = yi * rowSide(i, side);
        beta += t;
        beta_abs += std::abs(t);
        mag = std::max(mag, std::abs(t));
        ++count;
        const auto rv = matrix_.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const auto u = static_cast<std::size_t>(rv.indices[k]);
            const Wide p = yi * entry(i, rv.indices[k], rv.values[k]);
            d[u] += p;
            d_abs[u] += std::abs(p);
            ++d_count[u];
        }
    }
    const auto radius = [&](std::size_t u) {
        return (kData + static_cast<Wide>(d_count[u] + 1) * kSum) * d_abs[u];
    };
    // Whether an end of d_j's interval needs a bound x_j does not have.
    const auto needsLower = [&](std::size_t u) {
        return d_abs[u] > 0.0L && d[u] + radius(u) > 0.0L && !std::isfinite(col_lower_[u]);
    };
    const auto needsUpper = [&](std::size_t u) {
        return d_abs[u] > 0.0L && d[u] - radius(u) < 0.0L && !std::isfinite(col_upper_[u]);
    };
    // The tightest bounds the rows imply where a needed one is missing,
    // loosened by their error.
    std::vector<Wide> implied_lower(n, -kInfW);
    std::vector<Wide> implied_upper(n, kInfW);
    // A column's box: its own bound, else, once `chained`, one a row implies
    // (#682).
    bool chained = false;
    const auto boxLower = [&](Index j) -> Wide {
        if (std::isfinite(col_lower_[j])) {
            return colBound(j, col_lower_[j]);
        }
        return chained ? implied_lower[static_cast<std::size_t>(j)] : -kInfW;
    };
    const auto boxUpper = [&](Index j) -> Wide {
        if (std::isfinite(col_upper_[j])) {
            return colBound(j, col_upper_[j]);
        }
        return chained ? implied_upper[static_cast<std::size_t>(j)] : kInfW;
    };
    // Applied after the row, which then reads one box throughout.
    struct Found {
        std::size_t u;
        bool lower;
        Wide bound;
    };
    std::vector<Found> found_bounds;
    // Row i's implied bounds for the columns `want` names (column, lower?),
    // over the boxes above. Appends to `turned` each column one of whose
    // bounds was infinite and is not now.
    const auto implyFromRow = [&](Index i, const auto& want, std::vector<std::size_t>& turned) {
        const auto rv = matrix_.row(i);
        // Entry k's term at the row's largest activity over the boxes (w 0)
        // or its smallest (w 1); infinite where the bound it takes is.
        const auto term = [&](Index k, int w) -> Wide {
            const Index j = rv.indices[k];
            const Wide a = entry(i, j, rv.values[k]);
            const Wide b = (w == 0) == (a > 0.0L) ? boxUpper(j) : boxLower(j);
            return std::isfinite(b) ? a * b : kInfW;
        };
        Wide sum[2] = {0.0L, 0.0L};  // the finite terms'
        Wide sum_abs[2] = {0.0L, 0.0L};
        Index inf[2] = {0, 0};
        for (Index k = 0; k < rv.size(); ++k) {
            for (int w = 0; w < 2; ++w) {
                const Wide t = term(k, w);
                if (std::isfinite(t)) {
                    sum[w] += t;
                    sum_abs[w] += std::abs(t);
                } else {
                    ++inf[w];
                }
            }
        }
        // The side's error, each term's (two data, so 2 kData), the sums',
        // and a's own on the quotient: within 3 kData + (len + 3) kSum of
        // the terms and the side over |a|. Twice that.
        // An implied bound is a box bound like the model's, so the same
        // error covers terms that take one (#682): it was loosened by its own.
        const Wide tol = 2.0L * (3.0L * kData + static_cast<Wide>(rv.size() + 3) * kSum);
        found_bounds.clear();
        for (Index k = 0; k < rv.size(); ++k) {
            const auto u = static_cast<std::size_t>(rv.indices[k]);
            const Wide a = entry(i, rv.indices[k], rv.values[k]);
            for (int want_lower = 1; want_lower >= 0; --want_lower) {
                if (a == 0.0L || !want(u, want_lower != 0)) {
                    continue;
                }
                // a x_j >= lo less the others' largest activity, a bound below
                // where a > 0 and above where a < 0; a x_j <= up less their
                // smallest, the other way round.
                const bool from_lower_side = (want_lower != 0) == (a > 0.0L);
                const Real scaled_side = from_lower_side ? row_lower_[i] : row_upper_[i];
                if (!std::isfinite(scaled_side)) {
                    continue;
                }
                const Wide side = rowSide(i, scaled_side);
                const int w = from_lower_side ? 0 : 1;
                const Wide own = term(k, w);
                const bool own_finite = std::isfinite(own);
                if (inf[w] > (own_finite ? 0 : 1)) {
                    continue;
                }
                const Wide bound = (side - (sum[w] - (own_finite ? own : 0.0L))) / a;
                const Wide err = tol * (sum_abs[w] + std::abs(side)) / std::abs(a);
                found_bounds.push_back(
                    {u, want_lower != 0, want_lower != 0 ? bound - err : bound + err});
            }
        }
        for (const Found& f : found_bounds) {
            Wide& b = f.lower ? implied_lower[f.u] : implied_upper[f.u];
            if (!std::isfinite(b) && std::isfinite(f.bound)) {
                turned.push_back(f.u);
            }
            b = f.lower ? std::max(b, f.bound) : std::min(b, f.bound);
        }
    };
    std::vector<std::size_t> turned;
    const auto needed = [&](std::size_t u, bool lower) {
        return lower ? needsLower(u) : needsUpper(u);
    };
    for (Index i = 0; i < num_rows_; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return false;
        }
        const auto rv = matrix_.row(i);
        bool wanted = false;
        for (Index k = 0; k < rv.size() && !wanted; ++k) {
            const auto u = static_cast<std::size_t>(rv.indices[k]);
            wanted = needsLower(u) || needsUpper(u);
        }
        if (wanted) {
            implyFromRow(i, needed, turned);
        }
    }
    // A needed bound can hang on a bound the rows imply for another column,
    // one with no bound of its own on the side its row takes (seed3469 of
    // #603's sweep: no row bounds x1 >= -95 above over the model's bounds,
    // only over the free x0's implied ones; refused, the proof put back a
    // point that misses a row by 1e-3). The strict proof takes such bounds as
    // boxes, for every column without its own bound on a side, in further
    // rounds, until none it needs is missing or a round makes no bound
    // finite: at most 2n + 1, as a bound once finite stays so. The first
    // chained round reads every row with such a column; a later one only the
    // rows of a column whose box gained a side in the round before, so a long
    // chain costs its rows, not a pass over the matrix per link. The first
    // pass reads only the model's bounds, as before. The screen
    // (`contract_d`) reads a missing bound as zero, so it runs no further
    // rounds.
    const auto missing = [&] {
        for (std::size_t u = 0; u < n; ++u) {
            if ((needsLower(u) && !std::isfinite(implied_lower[u])) ||
                (needsUpper(u) && !std::isfinite(implied_upper[u]))) {
                return true;
            }
        }
        return false;
    };
    const auto unbounded = [&](std::size_t u, bool lower) {
        return !std::isfinite(lower ? col_lower_[u] : col_upper_[u]);
    };
    chained = true;
    std::vector<Index> work;
    if (!contract_d && missing()) {
        for (Index i = 0; i < num_rows_; ++i) {
            const auto rv = matrix_.row(i);
            for (Index k = 0; k < rv.size(); ++k) {
                const auto u = static_cast<std::size_t>(rv.indices[k]);
                if (unbounded(u, true) || unbounded(u, false)) {
                    work.push_back(i);
                    break;
                }
            }
        }
    }
    std::vector<char> queued(static_cast<std::size_t>(num_rows_), 0);
    std::vector<Index> next;
    std::size_t done = 0;
    while (!work.empty()) {
        turned.clear();
        for (const Index i : work) {
            if (done++ % 64 == 0 && deadline.passed()) {
                return false;
            }
            implyFromRow(i, unbounded, turned);
        }
        if (!missing()) {
            break;
        }
        next.clear();
        for (const std::size_t u : turned) {
            for (const Index i : matrix_.col(static_cast<Index>(u)).indices) {
                if (queued[static_cast<std::size_t>(i)] == 0) {
                    queued[static_cast<std::size_t>(i)] = 1;
                    next.push_back(i);
                }
            }
        }
        for (const Index i : next) {
            queued[static_cast<std::size_t>(i)] = 0;
        }
        work.swap(next);
    }
    Wide alpha = 0.0L;
    Wide alpha_abs = 0.0L;
    for (Index j = 0; j < num_cols_; ++j) {
        const auto u = static_cast<std::size_t>(j);
        if (d_abs[u] == 0.0L) {
            continue;
        }
        const Wide lo = colBound(j, col_lower_[j]);
        const Wide up = colBound(j, col_upper_[j]);
        const Wide lower = std::isfinite(lo) ? lo - kData * std::abs(lo) : implied_lower[u];
        const Wide upper = std::isfinite(up) ? up + kData * std::abs(up) : implied_upper[u];
        const auto least = [&](Wide dj) -> Wide {
            if (dj > 0.0L) {
                return dj * lower;
            }
            return dj < 0.0L ? dj * upper : 0.0L;
        };
        const Wide r = radius(u);
        const Wide t = std::min(least(d[u] - r), least(d[u] + r));
        if (!std::isfinite(t)) {
            // A column without the bound one end of its d_j interval needs:
            // no proof, unless `contract_d` reads it as zero, near what the
            // contract does (it bounds such a |d_j| by kPivotTol of the
            // ray's largest term). On a one-sided column whose interval
            // straddles zero this also drops the finite end's term, which
            // the contract counts: a looser screen, so fewer clean-ups.
            if (contract_d) {
                continue;
            }
            return false;
        }
        alpha += t;
        alpha_abs += std::abs(t);
        mag = std::max(mag, std::abs(t));
        ++count;
    }
    const Wide beta_up = beta + (kData + static_cast<Wide>(count + 1) * kSum) * beta_abs;
    const Wide sums = static_cast<Wide>(count + 2) * kSum * (alpha_abs + beta_abs);
    return mag > 0.0L && alpha - beta_up > sums;
}

// By columns, leaving out those at zero, which add nothing. Rows and columns
// are both stored in order, so each row's terms are added in the order of a
// pass along the row, and the sums are the same to the last bit.
DualSimplexSolver::UnscaledPoint DualSimplexSolver::unscaledPoint() const {
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    UnscaledPoint point{getPrimalValues(), std::vector<Real>(uz(num_rows_), 0.0),
                        std::vector<Real>(uz(num_rows_), 1.0)};
    for (Index j = 0; j < num_cols_; ++j) {
        const Real xj = point.x[uz(j)];
        if (xj == 0.0) {
            continue;
        }
        const Real cs = scaled_ ? col_scale_[uz(j)] : 1.0;
        const auto cv = matrix_.col(j);
        for (Index p = 0; p < cv.size(); ++p) {
            const std::size_t i = uz(cv.indices[p]);
            const Real t = cv.values[p] / ((scaled_ ? row_scale_[i] : 1.0) * cs) * xj;
            point.activity[i] += t;
            point.largest_term[i] = std::max(point.largest_term[i], std::abs(t));
        }
    }
    return point;
}

// The optimum read back in the model's units: rows within a relative
// kUnscaledRelTol of their sides, no multiplier of the wrong sign on a side or
// bound that is infinite, and c^T x within kUnscaledRelTol of the Lagrangian
// bound of y, relative to the terms that make up either. Tolerances hold in
// the scaled space, where a basis reached through ill-conditioned pivots can
// still miss all three badly: a dual infeasibility of 1e-9 times a primal
// value of 1e7 left an optimum 5% above the true one (#241).
//
// The bound is L(y) = sum_i y_i side_i + sum_j d_j bound_j, each side and
// bound the one its multiplier's sign picks, so c^T x - L(y) is the sum of
// y_i (a_i x - side_i) and d_j (x_j - bound_j): what complementary slackness
// leaves. Every multiplier counts, however small: dropping a d_j of 6e-7 on a
// column fixed at 31250 left a gap of 0.02 on a correct optimum (#282). One
// that meets an infinite side or bound has the wrong sign; under the sign
// check's threshold it counts as zero, so its term (y_i a_i x, d_j x_j) stays
// in the gap: the backstop for a tiny wrong-sign multiplier against a large
// activity or value, the #241 failure. Also check each priced row's term on
// its own scale. The aggregate gap can hide drift off a priced side when
// other objective terms are large (#527). The row check allows a_i x to miss
// side_i by kUnscaledRelTol of the row's terms, so the gap also allows, summed
// over rows, |y_i| times the row's actual miss up to that much. The actual
// miss, not the allowance: a row's terms include a_ij x_j, so allowing
// |y_i| kUnscaledRelTol of them would cover any sub-threshold d_j x_j.
//
// Two bands are knowingly stricter than the scaled tolerances deliver, and
// cost a needless repair, or a cold re-solve where that does not pass, never a
// wrong verdict (#282, measured on the LP audits): a row missed by 1e-6 to 1e-5 of its terms, which
// is the scaled feasibility tolerance read in model units; and a gap made of a d_j far under any
// tolerance on a basic column far from its finite bound, which the Lagrangian bound counts as d_j
// (x_j - bound_j). Loosening kUnscaledRelTol would let more ill-conditioned optima through, so it
// stays.
bool DualSimplexSolver::optimalityHoldsUnscaled(const UnscaledPoint& point) const {
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    const std::vector<Real>& x = point.x;
    const std::vector<Real> y = getDualValues();
    const Real s = sense_ == Sense::Maximize ? -1.0 : 1.0;
    // Reduced costs in minimization terms, d = c - A^T y, and the largest
    // term of each, against which its sign is read.
    std::vector<Real> d(uz(num_cols_));
    std::vector<Real> d_mag(uz(num_cols_));
    Real primal_obj = 0.0;
    Real gap_mag = 1.0;
    for (Index j = 0; j < num_cols_; ++j) {
        d[uz(j)] = obj_[j] / (scaled_ ? col_scale_[j] : 1.0);
        d_mag[uz(j)] = std::abs(d[uz(j)]);
        primal_obj += d[uz(j)] * x[uz(j)];
        gap_mag = std::max(gap_mag, std::abs(d[uz(j)] * x[uz(j)]));
    }
    Real dual_obj = 0.0;
    Real row_allow = 0.0;
    std::vector<Real> row_max(uz(num_rows_), 0.0);
    std::vector<Real> yi_min(uz(num_rows_));
    for (Index i = 0; i < num_rows_; ++i) {
        const Real rs = scaled_ ? row_scale_[i] : 1.0;
        const Real lo = row_lower_[i] == -kInf ? -kInf : row_lower_[i] / rs;
        const Real up = row_upper_[i] == kInf ? kInf : row_upper_[i] / rs;
        const Real yi = s * y[uz(i)];
        yi_min[uz(i)] = yi;
        const Real act = point.activity[uz(i)];
        Real mag = point.largest_term[uz(i)];
        // A row without a multiplier takes no part in the reduced costs.
        if (yi != 0.0) {
            const auto rv = matrix_.row(i);
            for (Index k = 0; k < rv.size(); ++k) {
                const Index j = rv.indices[k];
                const Real a = rv.values[k] / (rs * (scaled_ ? col_scale_[j] : 1.0));
                row_max[uz(i)] = std::max(row_max[uz(i)], std::abs(a));
                d[uz(j)] -= a * yi;
                d_mag[uz(j)] = std::max(d_mag[uz(j)], std::abs(a * yi));
            }
        }
        if (std::isfinite(lo)) {
            mag = std::max(mag, std::abs(lo));
        }
        if (std::isfinite(up)) {
            mag = std::max(mag, std::abs(up));
        }
        if (act < lo - kUnscaledRelTol * mag || act > up + kUnscaledRelTol * mag) {
            return false;
        }
        const Real side = yi > 0.0 ? lo : up;
        if (yi != 0.0 && std::isfinite(side)) {
            const Real slack = std::abs(act - side);
            const Real row_tol = kUnscaledRelTol * mag;
            const Real comp_tol = 10.0 * std::abs(yi) * row_tol +
                                  kUnscaledRelTol * std::max(1.0, std::abs(yi * side));
            if (std::abs(yi) * slack > comp_tol) {
                return false;
            }
            row_allow += std::abs(yi) * std::min(slack, row_tol);
        }
    }
    Real dual_scale = 1.0;
    for (Index j = 0; j < num_cols_; ++j) {
        dual_scale = std::max(dual_scale, d_mag[uz(j)]);
    }
    // An infinite improving side contributes nothing to the Lagrangian
    // bound below. A resolvable price on a movable nonbasic can hide a
    // large gain there (#697), so also check the final cleanup's reach
    // pricing floor (#693). Row i's logical has reduced cost yi_min[i].
    const bool reach_pricing = scaled_ && options_.final_dual_tolerance > 0.0 &&
                               options_.final_dual_tolerance < kDualTol &&
                               options_.final_dual_tolerance_iter_limit > 0;
    auto canPriceReach = [&](Index var, Real price) {
        const BasisStatus st = var_status_[var];
        return reach_pricing &&
               (st == BasisStatus::Free || (st == BasisStatus::AtLower && price < 0.0) ||
                (st == BasisStatus::AtUpper && price > 0.0));
    };
    for (Index i = 0; i < num_rows_; ++i) {
        const Real yi = yi_min[uz(i)];
        if (yi == 0.0) {
            continue;
        }
        const Real rs = scaled_ ? row_scale_[i] : 1.0;
        const Real side = yi > 0.0 ? row_lower_[i] : row_upper_[i];
        if (std::isfinite(side)) {
            const Real t = yi * side / rs;
            dual_obj += t;
            gap_mag = std::max(gap_mag, std::abs(t));
        } else {
            // The logical must pass the reach pricing floor in row units.
            // Its effect on the structural prices must also clear round-off
            // on the scale of their terms, as in the original sign check.
            const Real effect = std::abs(yi) * row_max[uz(i)];
            if (effect > kUnscaledRelTol * dual_scale) {
                return false;
            }
            if (canPriceReach(num_cols_ + i, yi) && std::abs(yi) > kResolvableRelTol &&
                effect > kResolvableRelTol * dual_scale) {
                return false;
            }
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        const Real dj = d[uz(j)];
        if (dj == 0.0) {
            continue;
        }
        const Real cs = scaled_ ? col_scale_[j] : 1.0;
        const Real bound = dj > 0.0 ? col_lower_[j] : col_upper_[j];
        if (std::isfinite(bound)) {
            const Real t = dj * bound * cs;
            dual_obj += t;
            gap_mag = std::max(gap_mag, std::abs(t));
        } else {
            const Real mag = std::max(1.0, d_mag[uz(j)]);
            if (std::abs(dj) > kUnscaledRelTol * mag) {
                return false;
            }
            if (canPriceReach(j, dj) && std::abs(dj) > kResolvableRelTol * mag) {
                return false;
            }
        }
    }
    if (!(std::abs(primal_obj - dual_obj) <= kUnscaledRelTol * gap_mag + row_allow)) {
        return false;
    }
    return true;
}

// The point read back in the model's units: every row within kUnscaledRelTol
// of its sides, relative to its terms and sides (optimalityHoldsUnscaled()'s row
// check), and every column within kUnscaledRelTol of its bounds, relative to
// them and to x_j, or within as much as moves no row by more than its own
// allowance (the #236 policy the LP audits hold bounds to).
//
// The scaled feasibility tolerance kPrimalTol is kPrimalTol / rs_i on row i
// and kPrimalTol cs_j on column j in the model's units, so large factors let a
// point that holds scaled miss grossly. Cuts seed 1498 (#307): the cut
// R5: 5000 C0 >= 0.0631 on a column fixed at 0, so an infeasible model, was
// scaled to a side of 1.7e-8 and read as met at C0 = 0.
//
// `tight` holds every row and column to kUnscaledAbsTol, or kResolvableRelTol
// of its largest term where that is more, with no allowance for columns: the
// measure of pointViolation(), which a point that holds relatively can still
// miss (presolved grow15, #304: equality rows with rhs 0 missed by 2.1e-5
// against terms of 1.2e5, 1.7e-10 of them, where the scaled tolerance is
// kPrimalTol / rs_i).
bool DualSimplexSolver::primalHoldsUnscaled(bool tight) const {
    if (tight) {
        return pointHoldsTight(unscaledPoint());
    }
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    const std::vector<Real> x = getPrimalValues();
    std::vector<Real> reach(uz(num_cols_), kInf);
    for (Index i = 0; i < num_rows_; ++i) {
        const Real rs = scaled_ ? row_scale_[i] : 1.0;
        const Real lo = row_lower_[i] == -kInf ? -kInf : row_lower_[i] / rs;
        const Real up = row_upper_[i] == kInf ? kInf : row_upper_[i] / rs;
        const auto rv = matrix_.row(i);
        const auto entry = [&](Index k) {
            return rv.values[k] / (rs * (scaled_ ? col_scale_[rv.indices[k]] : 1.0));
        };
        Real act = 0.0;
        Real mag = 1.0;
        for (Index k = 0; k < rv.size(); ++k) {
            const Real t = entry(k) * x[uz(rv.indices[k])];
            act += t;
            mag = std::max(mag, std::abs(t));
        }
        if (std::isfinite(lo)) {
            mag = std::max(mag, std::abs(lo));
        }
        if (std::isfinite(up)) {
            mag = std::max(mag, std::abs(up));
        }
        const Real tol = kUnscaledRelTol * mag;
        if (act < lo - tol || act > up + tol) {
            return false;
        }
        for (Index k = 0; k < rv.size(); ++k) {
            const Real a = std::abs(entry(k));
            if (a != 0.0) {
                Real& r = reach[uz(rv.indices[k])];
                r = std::min(r, tol / a);
            }
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        const Real cs = scaled_ ? col_scale_[j] : 1.0;
        const Real lo = col_lower_[j] == -kInf ? -kInf : col_lower_[j] * cs;
        const Real up = col_upper_[j] == kInf ? kInf : col_upper_[j] * cs;
        const Real xj = x[uz(j)];
        Real mag = std::max(1.0, std::abs(xj));
        if (std::isfinite(lo)) {
            mag = std::max(mag, std::abs(lo));
        }
        if (std::isfinite(up)) {
            mag = std::max(mag, std::abs(up));
        }
        Real tol = kUnscaledRelTol * mag;
        if (std::isfinite(reach[uz(j)])) {
            tol = std::max(tol, reach[uz(j)]);
        }
        if (xj < lo - tol || xj > up + tol) {
            return false;
        }
    }
    return true;
}

bool DualSimplexSolver::pointHoldsTight(const UnscaledPoint& point) const {
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    for (Index i = 0; i < num_rows_; ++i) {
        const Real rs = scaled_ ? row_scale_[uz(i)] : 1.0;
        const Real lo = row_lower_[uz(i)] == -kInf ? -kInf : row_lower_[uz(i)] / rs;
        const Real up = row_upper_[uz(i)] == kInf ? kInf : row_upper_[uz(i)] / rs;
        const Real act = point.activity[uz(i)];
        // Each side by its own size: a ranged row [0, 1e8] resolves 1e-6
        // at 0. An infinite side gets an infinite allowance.
        const auto side_tol = [&](Real side) {
            return std::max(kUnscaledAbsTol, kResolvableRelTol * std::max(point.largest_term[uz(i)],
                                                                          std::abs(side)));
        };
        if (act < lo - side_tol(lo) || act > up + side_tol(up)) {
            return false;
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        const Real cs = scaled_ ? col_scale_[uz(j)] : 1.0;
        const Real lo = col_lower_[uz(j)] == -kInf ? -kInf : col_lower_[uz(j)] * cs;
        const Real up = col_upper_[uz(j)] == kInf ? kInf : col_upper_[uz(j)] * cs;
        const Real xj = point.x[uz(j)];
        const auto side_tol = [&](Real side) {
            return std::max(kUnscaledAbsTol, kResolvableRelTol * std::abs(side));
        };
        if (xj < lo - side_tol(lo) || xj > up + side_tol(up)) {
            return false;
        }
    }
    return true;
}

// An Optimal the model's units refute is re-solved on the unscaled model from
// its basis, the way HiGHS cleans up an optimum that holds only scaled: in the
// model's units kPrimalTol and kDualTol are what the rows, bounds and
// multipliers are held to, and the basis is the scaled optimum's, so the
// clean-up starts close. Refuted means a point that misses
// (primalHoldsUnscaled(), #307), a point that holds but misses a row or bound
// absolutely (primalHoldsUnscaled(true), #304; it counts as one that holds
// below), or, on a point that holds, multipliers of the
// wrong sign or a duality gap (optimalityHoldsUnscaled(), #306): the scaled dual
// tolerance is kDualTol cs_j on column j in the model's units. It runs within
// what is left of the iteration and time limits. Its own verdict is returned
// unchecked, as a cold one is. The scaled model is put back exactly as it was
// afterwards, and the values, the basis and the factors with it, so later
// solves keep the scaling. If the scaled basis cannot be refactorized, the
// verdict stands without factors (has_basis_ false), as on solve()'s cold
// fallback.
//
// A scaled point that missed has no verdict to fall back on: with no budget
// left the verdict is withdrawn to that limit, as an unchecked warm verdict
// is (#249), and a clean-up that stops on a limit keeps its own point, unlike
// solve()'s cold fallback, which puts the warm point back: there the cold run
// starts over from a slack basis, while the clean-up continues from the
// scaled optimum's basis, so its point is the later one of the same path.
// A scaled point that held, refuted only by its multipliers, is a feasible
// point and a cold verdict, which stood unchecked before #306. It is not
// traded for less: with no budget left it stands, and it is put back when
// the clean-up ends on anything but a point that holds (an Optimal that
// misses, cuts seed 45269; Infeasible, which a feasible point contradicts; a
// limit; Error), or when a reported Unbounded lacks a checked ray and a
// tightly feasible point (#698). A scaled point with multipliers that held
// but refuted only absolutely (#304) is kept the same way. It is also put
// back when the clean-up's point misses absolutely or its multipliers fail.
// A point that misses absolutely can give way to an Infeasible whose ray
// proves infeasibility beyond round-off: what holds only relatively can miss
// a row by far more than the model's infeasibility (#602, by 300 on sides of 3e10).
// The proof's margin is round-off, not the primal tolerance, so a model
// infeasible by less than the tolerance is Infeasible here too. A proof that
// needs a bound implied by the rows can still fail dualRayMeetsContract() in
// solve(), and is then withdrawn to Error, not put back as Optimal.
//
// An Infeasible whose ray fails the getDualRay() contract in the model's
// units (dualRayMeetsContract()) is cleaned up the same way (#305): on scaled
// cut models the scaled pivots skip entries the scaling makes look like
// round-off, and the unscaled re-solve from the same basis repairs most such
// rays. It has no point to put back: a clean-up that stops on a limit is
// withdrawn to Error here, and solve() withdraws a ray that still fails to
// Error (#318). One that meets the contract but is no Farkas proof beyond
// round-off (dualRayProves(), read as a screen) is cleaned up too: the
// contract's margin is relative to the ray's terms, and on rows of 1e10 it
// admits rays of feasible models, which the unscaled re-solve finds Optimal
// (#655). Its verdict is traded only for an Optimal whose point passes the
// tight check (primalHoldsUnscaled(true)); on anything else the verdict
// and its ray are put back. The strict proof fails on most rays that a free
// column's round-off d_j touches, so it cannot replace the contract.
//
// Checked skips the optimality or ray contract check already passed by the
// warm verdict. Refuted starts from a warm Optimal the check refuted (#711,
// #1129), a point that misses a row included. Restore that point and report
// failure unless the clean-up verifies an optimum or a ray.
//
// On default, with no option to turn it off (#313): it fires only on a
// verdict the model's units refute.
LpResult DualSimplexSolver::cleanUpUnscaled(LpResult res, const Deadline& deadline,
                                            CleanupCheck check, const UnscaledPoint* point) {
    if (!scaled_ || !has_basis_) {
        return res;
    }
    const bool refuted = check == CleanupCheck::Refuted;
    const bool checked = check == CleanupCheck::Checked;
    bool primal_held = false;
    // Refuted only by the absolute check: a certified optimum whose point
    // misses rows or bounds by more than kUnscaledAbsTol (#304).
    bool tight_only = false;
    bool tight_held = false;
    if (res.status == Status::Optimal) {
        // The absolute check is never looser than the relative one, so a
        // point that holds it holds relatively too: one pass on the common
        // path, every warm B&B node's. A point that holds relatively but
        // misses absolutely is cleaned up too, and kept as one that holds.
        std::optional<UnscaledPoint> own;
        if (point == nullptr) {
            point = &own.emplace(unscaledPoint());
        }
        tight_held = pointHoldsTight(*point);
        primal_held = tight_held || (!refuted && primalHoldsUnscaled());
        if (primal_held && !refuted && (checked || optimalityHoldsUnscaled(*point))) {
            if (tight_held) {
                return res;
            }
            tight_only = true;
        }
    } else if (res.status != Status::Infeasible) {
        return res;
    }
    // An Infeasible whose ray meets the contract but is no proof beyond
    // round-off (#655): the clean-up may find the model Optimal, and the
    // verdict and its ray are put back if it does not. Where scaling dropped
    // or summed entries the screen can never pass, and every infeasible node
    // would pay for a re-solve: the verdict stands there as before.
    bool ray_met = false;
    if (res.status == Status::Infeasible) {
        ray_met = checked || dualRayMeetsContract();
        if (ray_met && (scaling_dropped_ || dualRayProves(deadline, /*contract_d=*/true))) {
            return res;
        }
    }
    // With no budget left, a point that held stands, and so does an
    // Infeasible: solve() withdraws its failing ray to Error, not to a limit,
    // whose objective strong branching would read as a bound (#318).
    const bool keep = !refuted && (primal_held || res.status == Status::Infeasible);
    if (res.iterations >= iter_limit_ || workLimitReached()) {
        return keep ? res : withdrawVerdict(res, Status::IterLimit);
    }
    const Int iter_limit = iter_limit_;
    if (deadline.passed()) {
        return keep ? res : withdrawVerdict(res, stoppedStatus(deadline));
    }
    SparseMatrix matrix = matrix_;
    std::vector<Real> row_lower = row_lower_;
    std::vector<Real> row_upper = row_upper_;
    std::vector<Real> col_lower = col_lower_;
    std::vector<Real> col_upper = col_upper_;
    std::vector<Real> obj = obj_;
    std::vector<Real> row_scale = row_scale_;
    std::vector<Real> col_scale = col_scale_;
    // A DSE-to-Devex fallback tripped on the unscaled model says nothing of
    // the scaled one, which later warm solves (every B&B node) run on.
    const bool dse_fell_back = dse_fell_back_;
    // A scaled optimum refuted only by its multipliers (#306) or only
    // absolutely (#304) holds its rows and bounds relatively; keep its point
    // to put back if the clean-up's does not.
    struct Point {
        std::vector<Real> primal, dual, reduced_cost;
        std::vector<BasisStatus> var_status;
        std::vector<Index> basis, nonbasic, basis_pos, nonbasic_pos;
        // Put back with the point, so the next warm solve prices as it would
        // have without the clean-up.
        std::vector<Real> devex_weights;
        std::vector<std::uint8_t> dse_row_exact;
        bool dse_active;
        bool dse_weights_valid;
    };
    std::optional<Point> scaled_point;
    std::vector<Real> met_ray;
    if (ray_met) {
        met_ray = dual_ray_;
    }
    // A refuted optimum's caller goes on from the warm point if this fails, whether
    // it holds or not. Always snapshot it before an unscaled solve can
    // overwrite the point or its basis.
    if (refuted || primal_held) {
        scaled_point = Point{primal_,        dual_,          reduced_cost_, var_status_,
                             basis_,         nonbasic_,      basis_pos_,    nonbasic_pos_,
                             devex_weights_, dse_row_exact_, dse_active_,   dse_weights_valid_};
    }
    if (!unapplyScaling(deadline)) {
        return keep ? res : withdrawVerdict(res, stoppedStatus(deadline));
    }
    convertValues(true);
    row_scale_.assign(static_cast<std::size_t>(num_rows_), 1.0);
    col_scale_.assign(static_cast<std::size_t>(num_cols_), 1.0);
    scaled_ = false;
    std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
    // The unscaled clean-up begins its own HiGHS Devex framework (#568).
    devex_reference_.clear();
    iter_limit_ = iter_limit - res.iterations;
    // A point that held, refuted by its multipliers or a duality gap, enters
    // columns by their reach in the final dual tolerance phase (#693): the
    // refutation can be a reduced cost under every tolerance on a column that
    // can move far, which the re-solve would otherwise accept as it stands.
    struct ReachPass {
        bool& flag;
        ~ReachPass() { flag = false; }
    };
    LpResult clean;
    {
        reach_cleanup_pass_ = refuted || (primal_held && !tight_only);
        const ReachPass reach_pass{reach_cleanup_pass_};
        // It repairs a verdict, so it runs to one: no cutoff (#889).
        struct CutoffOff {
            std::optional<Real>& cutoff;
            std::optional<Real> saved;
            ~CutoffOff() { cutoff = saved; }
        } cutoff_off{objective_cutoff_, std::exchange(objective_cutoff_, std::nullopt)};
        // A refuted warm optimum's repair (#1129) needs the final dual
        // tolerance to price what refuted it, also where the caller's options
        // leave it off (MipSolver's). The checks below run on the caller's.
        struct FinalDualTol {
            Real& tol;
            Real saved;
            ~FinalDualTol() { tol = saved; }
        } final_dual_tol{options_.final_dual_tolerance, options_.final_dual_tolerance};
        if (refuted && options_.final_dual_tolerance <= 0.0) {
            options_.final_dual_tolerance = DualSimplexOptions{}.final_dual_tolerance;
        }
        clean = solveFromCurrentBasis(deadline);
    }
    iter_limit_ = iter_limit;
    // Check rays on the model the clean-up used before restoring scaling.
    bool proved_infeasible = scaled_point && clean.status == Status::Infeasible && !tight_held &&
                             dualRayProves(deadline);
    const bool unbounded_holds = scaled_point && clean.status == Status::Unbounded &&
                                 primalRayHoldsUnscaled(deadline) &&
                                 (tight_held || primalHoldsUnscaled(true)) && !deadline.passed();

    setMatrix(std::move(matrix));
    row_lower_ = std::move(row_lower);
    row_upper_ = std::move(row_upper);
    col_lower_ = std::move(col_lower);
    col_upper_ = std::move(col_upper);
    obj_ = std::move(obj);
    row_scale_ = std::move(row_scale);
    col_scale_ = std::move(col_scale);
    scaled_ = true;
    factors_available_ = false;
    dse_fell_back_ = dse_fell_back;
    dse_weights_valid_ = false;  // the clean-up's weights describe the unscaled matrix
    convertValues(false);
    std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
    dse_row_exact_.clear();
    bool verified_optimal = false;
    if (refuted && clean.status == Status::Optimal && has_basis_) {
        for (Index k : nonbasic_) {
            reconcileNonbasicStatus(k);
        }
        verified_optimal = primalHoldsUnscaled() && optimalityHoldsUnscaled();
        clean.objective = getObjective();
    }
    if (refuted && proved_infeasible) {
        proved_infeasible = dualRayMeetsContract();
    }
    const bool valid_ray = proved_infeasible || unbounded_holds;
    // A certified optimum refuted only absolutely is traded only for a point
    // that holds absolutely, with multipliers that hold (#304): the unscaled
    // factors can read an ill-conditioned basis's point worse.
    const bool restore =
        scaled_point && !valid_ray &&
        (refuted ? !verified_optimal
                 : clean.status != Status::Optimal || !primalHoldsUnscaled() ||
                       (tight_only && (!primalHoldsUnscaled(true) || !optimalityHoldsUnscaled())));
    // An Infeasible whose ray met the contract is traded only for an Optimal
    // whose point holds absolutely: the unscaled re-solve can end on a ray
    // that fails the contract where the scaled one met it (Regression #237's
    // astronomically long step), and that would be withdrawn to Error; and a
    // point that holds only relatively can miss a row of an exactly
    // infeasible model by far more than its infeasibility (#602, #655).
    if (ray_met && (clean.status != Status::Optimal || !primalHoldsUnscaled(true))) {
        status_ = Status::Infeasible;
        clean.status = Status::Infeasible;
        dual_ray_ = std::move(met_ray);
        primal_ray_.clear();
    }
    if (restore) {
        // The unscaled factors of an ill-conditioned basis can read its point
        // worse than the scaled ones did (cuts seed 45269): a dual refutation
        // is not traded for a row miss, nor for no point at all. The scaled
        // optimum stands, unchecked.
        status_ = Status::Optimal;
        clean.status = Status::Optimal;
        primal_ = std::move(scaled_point->primal);
        dual_ = std::move(scaled_point->dual);
        reduced_cost_ = std::move(scaled_point->reduced_cost);
        var_status_ = std::move(scaled_point->var_status);
        basis_ = std::move(scaled_point->basis);
        nonbasic_ = std::move(scaled_point->nonbasic);
        basis_pos_ = std::move(scaled_point->basis_pos);
        nonbasic_pos_ = std::move(scaled_point->nonbasic_pos);
        devex_weights_ = std::move(scaled_point->devex_weights);
        dse_row_exact_ = std::move(scaled_point->dse_row_exact);
        dse_weights_valid_ = scaled_point->dse_weights_valid;
        if (retainDseWeights()) {
            dse_active_ = scaled_point->dse_active;
        }
        devex_clamp_row_ = kDevexClampAll;
        dual_ray_.clear();
        primal_ray_.clear();
        has_basis_ = true;
    }
    if (has_basis_) {
        // Nonbasic values back exactly on the scaled bounds, and the factors
        // of the scaled basis for getTableauRow and the next warm solve.
        for (Index k : nonbasic_) {
            reconcileNonbasicStatus(k);
        }
        try {
            lapWork(ActualWorkStats::Other);
            has_basis_ = buildBasisMatrixSource(deadline) &&
                         refactorize(deadline, &RefactorStats::unscaled_cleanup);
            lapWork(ActualWorkStats::Rebuild);
        } catch (const std::runtime_error&) {
            has_basis_ = false;
        }
        if (!has_basis_) {
            dse_weights_valid_ = false;
        }
    }
    if (restore) {
        clean.objective = getObjective();
    }
    optimal_basis_from_unscaled_cleanup_ = !restore && clean.status == Status::Optimal;
    clean.iterations += res.iterations;
    clean.work_units += res.work_units;
    iterations_ = clean.iterations;
    if (refuted && !verified_optimal && !valid_ray) {
        return withdrawVerdict(clean, Status::Error);
    }
    // A refuted Infeasible whose clean-up stops on a limit has no verdict and
    // a point of no standing: the dual-infeasible retry can reach Infeasible
    // from a basis that is not dual feasible, so its objective is no bound
    // for strong branching to read. Error, as with no budget (#318).
    if (res.status == Status::Infeasible &&
        (clean.status == Status::IterLimit || clean.status == Status::TimeLimit)) {
        return withdrawVerdict(clean, Status::Error);
    }
    return clean;
}

LpResult DualSimplexSolver::solveFromCurrentBasis(const Deadline& deadline) {
    return Pass(*this, deadline).run();
}

// ---------------------------------------------------------------------------
//  Getters
// ---------------------------------------------------------------------------

Real DualSimplexSolver::getObjective() const {
    // Primals are in internal (scaled) coordinates.
    // obj_internal[j] = obj_original[j] * col_scale[j] (negated if maximize).
    // primal_internal[j] = primal_external[j] / col_scale[j].
    // So obj_internal[j] * primal_internal[j] = obj_original[j] * primal_external[j]
    //   (with negation if maximize).
    // The offset is never negated, so it is added once the sign is restored.
    Real obj = 0.0;
    for (Index j = 0; j < num_cols_; ++j) {
        obj += obj_[j] * primal_[j];
    }
    if (sense_ == Sense::Maximize) {
        obj = -obj;
    }
    return obj + obj_offset_;
}

std::vector<Real> DualSimplexSolver::getPrimalValues() const {
    // Unscale: external = internal * col_scale.
    std::vector<Real> result(num_cols_);
    for (Index j = 0; j < num_cols_; ++j) {
        result[j] = primal_[j] * (scaled_ ? col_scale_[j] : 1.0);
    }
    return result;
}

std::vector<Real> DualSimplexSolver::getDualValues() const {
    // Unscale: dual_external[i] = dual_internal[i] * row_scale[i].
    //
    // A row whose logical is basic has y_i = -d_logical = 0 exactly; what
    // the BTRAN leaves there is round-off. On a row far from its sides that
    // round-off times the slack shows up as a duality gap (#241), so report
    // the exact zero.
    const bool basis_known = has_basis_ && static_cast<Index>(var_status_.size()) == numVars();
    std::vector<Real> result(num_rows_);
    for (Index i = 0; i < num_rows_; ++i) {
        if (basis_known && var_status_[num_cols_ + i] == BasisStatus::Basic) {
            result[i] = 0.0;
            continue;
        }
        result[i] = dual_[i] * (scaled_ ? row_scale_[i] : 1.0);
        if (sense_ == Sense::Maximize) {
            result[i] = -result[i];
        }
    }
    return result;
}

// The leaving row r gives the identity rho^T [A | -I] z = 0 over all
// z = (x, s) with s = Ax, i.e. z_B[r] = -sum_{j nonbasic} alpha_j z_j. With
// no eligible entering variable, no nonbasic move can bring z_B[r] towards
// its violated bound, so (for sigma = +1, below the lower bound)
//   min over the bound box of rho^T A x - rho^T s  =  lb_r - max(-sum alpha_j z_j)  >  0,
// which is the LpSolver::getDualRay() contract for y = rho (and for y = -rho
// when sigma = -1). Scaling: the scaled matrix is R A C and the scaled
// slack R s, so the external multiplier is R rho -- the same map as the duals.
// The objective plays no part, so neither does the sense flip.
//
// Entries the ratio test never looked at are dropped: |rho_i| below kZeroTol
// (skipped when the pivot row is assembled), and a sign the row cannot carry
// because the bound it needs is infinite. The latter can only be a slack whose
// alpha = -rho_i fell under the pivot tolerance, i.e. round-off; left in, it
// would make the certificate's row bound sum infinite.
void DualSimplexSolver::storeDualRay(std::span<const Real> rho, Real sigma) {
    dual_ray_.assign(static_cast<std::size_t>(num_rows_), 0.0);
    for (Index i = 0; i < num_rows_; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const Real yi = sigma * rho[ui];
        if (std::abs(yi) < kZeroTol || (yi > 0.0 && row_upper_[ui] == kInf) ||
            (yi < 0.0 && row_lower_[ui] == -kInf)) {
            continue;
        }
        dual_ray_[ui] = yi * (scaled_ ? row_scale_[ui] : 1.0);
    }
}

std::vector<Real> DualSimplexSolver::getDualRay() const {
    if (status_ != Status::Infeasible || static_cast<Index>(dual_ray_.size()) != num_rows_) {
        return {};
    }
    return dual_ray_;
}

// Moving the entering variable q by delta_dir * t changes the basic
// variables by -delta_dir * t * B^{-1} a_q and nothing else, so with
// [A | -I] z = 0 kept, the structural part of that direction is a ray of the
// rows; the ratio test found no basic variable and no bound of q that stops
// it, and q priced in with c^T d = rc_q * delta_dir < 0, the
// LpSolver::getPrimalRay() contract in internal minimization terms (the
// external objective is -c for maximize, hence c^T r > 0 there). Scaling:
// x = C x', so r_j = col_scale_j * d'_j.
//
// A structural entry whose sign its finite bound cannot carry is one the
// ratio test skipped (any other would have blocked): below kPivotTol, or
// below harris_min_relative_pivot of ||B^{-1} a_q||, or blocking only past
// kRepairMaxStep. It is dropped, as the ratio test treated it as zero, so
// q = A r (the caller's to form; slack entries are not returned) is off by
// up to those skipped entries -- small against ||B^{-1} a_q|| in the scaled
// space, which may be far larger than |r| when slacks carry the column.
void DualSimplexSolver::storePrimalRay(std::span<const Real> pivot_col, Index entering,
                                       Real delta_dir) {
    primal_ray_.assign(static_cast<std::size_t>(num_cols_), 0.0);
    if (entering < num_cols_) {
        primal_ray_[static_cast<std::size_t>(entering)] =
            delta_dir * (scaled_ ? col_scale_[static_cast<std::size_t>(entering)] : 1.0);
    }
    for (Index i = 0; i < num_rows_; ++i) {
        const Index k = basis_[i];
        const Real f = pivot_col[i] * delta_dir;
        if (k >= num_cols_ || std::abs(f) < kZeroTol) {
            continue;
        }
        const Real dk = -f;
        if ((dk > 0.0 && varUpper(k) != kInf) || (dk < 0.0 && varLower(k) != -kInf)) {
            continue;
        }
        primal_ray_[static_cast<std::size_t>(k)] =
            dk * (scaled_ ? col_scale_[static_cast<std::size_t>(k)] : 1.0);
    }
}

// Recompute the exported direction's gain and row movements on the unscaled
// model. The ratio test can skip a small pivot on a row that actually blocks
// the ray. Allow cancellation at round-off of that row's own terms, so a
// small entry that blocks on its own still counts (#698).
bool DualSimplexSolver::primalRayHoldsUnscaled(const Deadline& deadline) const {
    assert(!scaled_);
    if (scaling_dropped_ || deadline.passed() ||
        primal_ray_.size() != static_cast<std::size_t>(num_cols_)) {
        return false;
    }
    using Wide = long double;
    Wide gain = 0.0L;
    Wide gain_mag = 0.0L;
    for (Index j = 0; j < num_cols_; ++j) {
        if (j % 4096 == 0 && deadline.passed()) {
            return false;
        }
        const Wide d = primal_ray_[j];
        if (!std::isfinite(d) || (d > 0.0L && col_upper_[j] != kInf) ||
            (d < 0.0L && col_lower_[j] != -kInf)) {
            return false;
        }
        const Wide term = obj_[j] * d;  // already in minimization terms
        gain += term;
        gain_mag += std::abs(term);
    }
    if (!std::isfinite(gain) || !(gain < -kRayGainRelTol * gain_mag)) {
        return false;
    }
    // Account for coefficient scaling round trips and the wide dot product.
    const Wide data_error =
        4.0L * std::max<Index>(scalings_, 1) * std::numeric_limits<Real>::epsilon();
    for (Index i = 0; i < num_rows_; ++i) {
        if (i % 64 == 0 && deadline.passed()) {
            return false;
        }
        const auto row = matrix_.row(i);
        Wide movement = 0.0L;
        Wide magnitude = 0.0L;
        for (Index k = 0; k < row.size(); ++k) {
            if (k % 4096 == 0 && k != 0 && deadline.passed()) {
                return false;
            }
            const Wide term = static_cast<Wide>(row.values[k]) * primal_ray_[row.indices[k]];
            movement += term;
            magnitude += std::abs(term);
        }
        const Wide tol =
            magnitude * (data_error + (1.0L + row.size()) * std::numeric_limits<Wide>::epsilon());
        if (!std::isfinite(tol) || (movement > tol && row_upper_[i] != kInf) ||
            (movement < -tol && row_lower_[i] != -kInf)) {
            return false;
        }
    }
    return !deadline.passed();
}

std::vector<Real> DualSimplexSolver::getPrimalRay() const {
    if (status_ != Status::Unbounded || static_cast<Index>(primal_ray_.size()) != num_cols_) {
        return {};
    }
    return primal_ray_;
}

std::vector<Real> DualSimplexSolver::getReducedCosts() const {
    // Unscale: rc_external[j] = rc_internal[j] / col_scale[j].
    std::vector<Real> result(num_cols_);
    for (Index j = 0; j < num_cols_; ++j) {
        result[j] = reduced_cost_[j] / (scaled_ ? col_scale_[j] : 1.0);
        if (sense_ == Sense::Maximize) {
            result[j] = -result[j];
        }
    }
    return result;
}

std::optional<LpDualDegeneracy> DualSimplexSolver::measureDualDegeneracy() const {
    if (!optimal_basis_current_ || bound_perturb_active_) {
        return std::nullopt;
    }
    LpDualDegeneracy result;
    for (Index j = 0; j < num_cols_; ++j) {
        const auto status = var_status_[j];
        if (status != BasisStatus::AtLower && status != BasisStatus::AtUpper) {
            continue;
        }
        const Real lower = col_lower_[j];
        const Real upper = col_upper_[j];
        const Real active = status == BasisStatus::AtLower ? lower : upper;
        if (!std::isfinite(active) || upper - lower < kZeroTol) {
            continue;
        }
        const Real scale = optimal_basis_from_unscaled_cleanup_ ? col_scale_[j] : 1.0;
        const Real magnitude = std::abs(reduced_cost_[j]) / scale;
        if (!std::isfinite(magnitude)) {
            return std::nullopt;
        }
        ++result.eligible;
        result.zero_reduced_cost += magnitude <= kDualTol;
    }
    if (result.eligible == 0) {
        return std::nullopt;
    }
    return result;
}

std::optional<LpDualInfeasibility> DualSimplexSolver::measureDualInfeasibility() const {
    const auto sized = [&](const auto& v) { return static_cast<Index>(v.size()) == numVars(); };
    if (!loaded_ || !has_basis_ || static_cast<Index>(basis_.size()) != num_rows_ ||
        !sized(var_status_) || !sized(reduced_cost_)) {
        return std::nullopt;
    }
    // Every position holds a variable whose status says basic.
    for (const Index k : basis_) {
        if (k < 0 || k >= numVars() || var_status_[k] != BasisStatus::Basic) {
            return std::nullopt;
        }
    }
    DualSimplexSolver probe = *this;
    if (!probe.buildBasisMatrixSource()) {
        return std::nullopt;
    }
    try {
        probe.refactorize();
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (!probe.factors_available_) {
        return std::nullopt;
    }
    probe.computeDuals();
    LpDualInfeasibility result;
    for (Index k = 0; k < numVars(); ++k) {
        const BasisStatus status = var_status_[k];
        if (status == BasisStatus::Basic || status == BasisStatus::Fixed ||
            varLower(k) == varUpper(k)) {
            continue;
        }
        const Real d = probe.reduced_cost_[k];
        const bool free = varLower(k) == -kInf && varUpper(k) == kInf;
        Real wrong = 0.0;
        if (free || status == BasisStatus::Free) {
            wrong = std::abs(d);
        } else if (status == BasisStatus::AtLower) {
            wrong = -d;
        } else {
            wrong = d;
        }
        if (wrong > kDualTol) {
            ++result.count;
            result.sum += wrong;
        }
    }
    return result;
}

std::optional<Real> DualSimplexSolver::checkedOptimalObjective() const {
    if (status_ != Status::Optimal || !optimal_basis_current_ || bound_perturb_active_ ||
        !primalHoldsUnscaled() || !optimalityHoldsUnscaled()) {
        return std::nullopt;
    }
    const Real objective = getObjective();
    return std::isfinite(objective) ? std::optional{objective} : std::nullopt;
}

std::vector<BasisStatus> DualSimplexSolver::getBasis() const {
    // Before any solve or setBasis, load() has not sized the statuses:
    // return none rather than read past them.
    if (static_cast<Index>(var_status_.size()) < numVars()) {
        return {};
    }
    return std::vector<BasisStatus>(var_status_.begin(),
                                    var_status_.begin() + num_cols_ + num_rows_);
}

// Reconcile one nonbasic variable's status with the bounds in force now.
//
// A basis can outlive the bounds it was taken under: a branch-and-bound node
// installs a basis saved at its parent, and setColBounds can move a bound under
// a status that is already installed. A stale status is not cosmetic -- a
// variable marked Fixed is ineligible to enter the basis, so a variable that is
// no longer fixed stays pinned at a bound and the solve stops at a suboptimal
// point and reports it as optimal.
void DualSimplexSolver::reconcileNonbasicStatus(Index k) {
    reconcileNonbasicStatus(k, varLower(k), varUpper(k));
}

void DualSimplexSolver::reconcileNonbasicStatus(Index k, Real lo, Real up) {
    const bool lo_finite = lo != -kInf;
    const bool up_finite = up != kInf;

    BasisStatus st = var_status_[k];
    if (lo_finite && up_finite && std::abs(up - lo) < kZeroTol) {
        st = BasisStatus::Fixed;
    } else if (st == BasisStatus::Fixed || st == BasisStatus::AtLower) {
        st = lo_finite ? BasisStatus::AtLower
                       : (up_finite ? BasisStatus::AtUpper : BasisStatus::Free);
    } else if (st == BasisStatus::AtUpper) {
        st = up_finite ? BasisStatus::AtUpper
                       : (lo_finite ? BasisStatus::AtLower : BasisStatus::Free);
    } else {  // Free
        if (lo_finite) {
            st = BasisStatus::AtLower;
        } else if (up_finite) {
            st = BasisStatus::AtUpper;
        }
    }

    var_status_[k] = st;
    if (st == BasisStatus::AtUpper) {
        primal_[k] = up;
    } else if (st == BasisStatus::Free) {
        primal_[k] = 0.0;
    } else {
        primal_[k] = lo;
    }
}

void DualSimplexSolver::setBasis(std::span<const BasisStatus> basis) {
    // External basis: first num_cols are structural, next num_rows are slacks.
    Index n = numVars();
    if (static_cast<Index>(basis.size()) != n) {
        return;
    }
    // A basis has exactly one basic variable per row. Any other count would
    // install a basis matrix that is not square, which the factorization and
    // every solve with it index past (#239); keep the current basis instead.
    if (std::count(basis.begin(), basis.end(), BasisStatus::Basic) != num_rows_) {
        return;
    }

    // From here the next solve factorizes, also on the fast path, unless
    // keep_start_factors finds its factors in memory.
    kept_start_ = false;

    // Fast path: identical basis status vector already installed.
    if (has_basis_ && static_cast<Index>(var_status_.size()) == n &&
        std::equal(basis.begin(), basis.end(), var_status_.begin())) {
        return;
    }

    // The same basic variables: the factors stay good for basis_ in its
    // order, which the LU's positions follow.
    const bool keep_factors =
        options_.keep_start_factors && factorsFitModel() &&
        std::ranges::all_of(basis_, [&](Index k) { return basis[k] == BasisStatus::Basic; });

    // Ensure solution vectors are allocated.
    optimal_basis_current_ = false;
    factors_available_ = keep_factors;
    var_status_.resize(n);
    primal_.resize(n, 0.0);
    dual_.resize(num_rows_, 0.0);
    reduced_cost_.resize(n, 0.0);
    devex_weights_.assign(num_rows_, 1.0);
    devex_reset_count_ = 0;
    dse_active_ = false;
    dse_weights_valid_ = false;
    dse_row_exact_.clear();
    dse_pivots_since_init_ = 0;
    dse_btran_work_ = 0.0;
    dse_total_work_ = 0.0;
    dse_window_pivots_ = 0;

    if (!keep_factors) {
        basis_.clear();
        basis_pos_.assign(n, -1);
    }
    nonbasic_.clear();
    nonbasic_pos_.assign(n, -1);

    for (Index k = 0; k < n; ++k) {
        if (basis[k] == BasisStatus::Basic) {
            if (keep_factors) {
                continue;  // in place already
            }
            var_status_[k] = BasisStatus::Basic;
            basis_pos_[k] = static_cast<Index>(basis_.size());
            basis_.push_back(k);
            continue;
        }

        nonbasic_.push_back(k);
        nonbasic_pos_[k] = static_cast<Index>(nonbasic_.size() - 1);

        var_status_[k] = basis[k];
        reconcileNonbasicStatus(k);
    }
    has_basis_ = true;
}

std::optional<DualSimplexSolver::KeptBasis> DualSimplexSolver::keepBasis() {
    if (!loaded_ || !has_basis_ || !factorizeCurrentBasis()) {
        return std::nullopt;
    }
    KeptBasis kept;
    kept.basis_ = basis_;
    kept.nonbasic_ = nonbasic_;
    kept.basis_pos_ = basis_pos_;
    kept.nonbasic_pos_ = nonbasic_pos_;
    kept.var_status_ = var_status_;
    kept.weights_ = devex_weights_;
    kept.row_exact_ = dse_row_exact_;
    kept.scaled_ = scaled_;
    kept.weight_resets_ = devex_reset_count_;
    kept.weights_dse_ = dse_active_;
    kept.lu_mark_ = lu_.markForRollback();
    kept.structure_serial_ = structure_serial_;
    return kept;
}

bool DualSimplexSolver::returnToBasis(KeptBasis& kept, bool keep_weights) {
    if (!loaded_ || kept.structure_serial_ != structure_serial_) {
        return false;
    }
    optimal_basis_current_ = false;
    basis_ = kept.basis_;
    nonbasic_ = kept.nonbasic_;
    basis_pos_ = kept.basis_pos_;
    nonbasic_pos_ = kept.nonbasic_pos_;
    var_status_ = kept.var_status_;
    for (const Index k : nonbasic_) {
        reconcileNonbasicStatus(k);
    }
    has_basis_ = true;

    if (keep_weights) {
        devex_weights_ = kept.weights_;
        dse_row_exact_ = kept.row_exact_;
    } else {
        devex_weights_.assign(static_cast<std::size_t>(num_rows_), 1.0);
        dse_row_exact_.clear();
    }
    if (kept.scaled_ != scaled_) {
        // A clean-up dropped the scaling the kept weights are exact for.
        dse_row_exact_.clear();
    }
    devex_reset_count_ = keep_weights ? kept.weight_resets_ : 0;
    devex_clamp_row_ = kDevexClampAll;
    dse_active_ = keep_weights && kept.weights_dse_;
    dse_weights_valid_ = false;
    dse_pivots_since_init_ = 0;
    dse_btran_work_ = 0.0;
    dse_total_work_ = 0.0;
    dse_window_pivots_ = 0;

    if (!factors_available_ || !lu_.rollBackUpdates(kept.lu_mark_)) {
        // The factors at hand, if any, are another basis's.
        const bool source_current = factors_available_;
        factors_available_ = false;
        if (factorizeCurrentBasis(source_current)) {
            kept.lu_mark_ = lu_.markForRollback();
        }
    }
    kept_start_ = factors_available_;
    kept_start_weights_ = keep_weights;
    return true;
}

bool DualSimplexSolver::factorizeCurrentBasis(bool source_current) {
    if (factors_available_ && lu_.dimension() == num_rows_) {
        return true;
    }
    const Deadline deadline = options_.deadline.orStop(options_.stop_flag);
    ++pending_edit_refactors_;
    ++factorization_serial_;
    factors_available_ = false;
    try {
        factors_available_ = (source_current || buildBasisMatrixSource(deadline)) &&
                             lu_.factorizeUntil(augmented_, basis_, deadline);
        factors_structure_serial_ = structure_serial_;
    } catch (const std::runtime_error&) {
        // Singular: the next solve's own start repairs it.
    }
    return factors_available_;
}

// ---------------------------------------------------------------------------
//  Incremental modifications (Step 8)
// ---------------------------------------------------------------------------

void DualSimplexSolver::setColBounds(Index col, Real lower, Real upper) {
    dual_ray_.clear();    // the proof leans on the column bounds
    primal_ray_.clear();  // a new finite bound may stop the ray
    if (!loaded_ || col < 0 || col >= num_cols_) {
        return;
    }

    // Apply scaling: internal bounds = external / col_scale.
    Real scale = scaled_ ? col_scale_[col] : 1.0;
    Real int_lower = (lower == -kInf) ? -kInf : lower / scale;
    Real int_upper = (upper == kInf) ? kInf : upper / scale;

    if (int_lower != col_lower_[col] || int_upper != col_upper_[col]) {
        optimal_basis_current_ = false;
    }
    col_lower_[col] = int_lower;
    col_upper_[col] = int_upper;

    // If we have a basis, update the nonbasic variable's status/value.
    if (has_basis_) {
        BasisStatus st = var_status_[col];
        if (st != BasisStatus::Basic) {
            if (int_lower != -kInf && int_upper != kInf &&
                std::abs(int_lower - int_upper) < kZeroTol) {
                var_status_[col] = BasisStatus::Fixed;
                primal_[col] = int_lower;
            } else if (st == BasisStatus::AtLower || st == BasisStatus::Fixed) {
                if (int_lower != -kInf) {
                    primal_[col] = int_lower;
                    var_status_[col] = BasisStatus::AtLower;
                } else if (int_upper != kInf) {
                    primal_[col] = int_upper;
                    var_status_[col] = BasisStatus::AtUpper;
                } else {
                    primal_[col] = 0.0;
                    var_status_[col] = BasisStatus::Free;
                }
            } else if (st == BasisStatus::AtUpper) {
                if (int_upper != kInf) {
                    primal_[col] = int_upper;
                } else if (int_lower != -kInf) {
                    primal_[col] = int_lower;
                    var_status_[col] = BasisStatus::AtLower;
                } else {
                    primal_[col] = 0.0;
                    var_status_[col] = BasisStatus::Free;
                }
            }
        }
        // If basic, the value may now violate bounds — dual simplex handles this.
    }
}

void DualSimplexSolver::getColBounds(Index col, Real& lower, Real& upper) const {
    if (!loaded_ || col < 0 || col >= num_cols_) {
        lower = -kInf;
        upper = kInf;
        return;
    }
    Real scale = scaled_ ? col_scale_[col] : 1.0;
    lower = (col_lower_[col] == -kInf) ? -kInf : col_lower_[col] * scale;
    upper = (col_upper_[col] == kInf) ? kInf : col_upper_[col] * scale;
}

void DualSimplexSolver::setObjective(std::span<const Real> obj) {
    primal_ray_.clear();  // the ray need not improve the new objective
    if (!loaded_ || static_cast<Index>(obj.size()) != num_cols_) {
        return;
    }

    optimal_basis_current_ = false;
    for (Index j = 0; j < num_cols_; ++j) {
        Real c = obj[j];
        if (sense_ == Sense::Maximize) {
            c = -c;
        }
        if (scaled_) {
            c *= col_scale_[j];
        }
        obj_[j] = c;
    }
}

void DualSimplexSolver::addRows(std::span<const Index> starts, std::span<const Index> indices,
                                std::span<const Real> values, std::span<const Real> lower,
                                std::span<const Real> upper) {
    dual_ray_.clear();
    primal_ray_.clear();
    if (!loaded_) {
        return;
    }

    Index num_new = static_cast<Index>(lower.size());
    if (num_new == 0) {
        return;
    }

    optimal_basis_current_ = false;
    structure_edited_ = true;
    ++structure_serial_;
    kept_start_ = false;
    Index old_rows = num_rows_;
    Index old_vars = numVars();
    num_rows_ += num_new;
    factors_available_ = false;

    // Extend row bounds.
    for (Index i = 0; i < num_new; ++i) {
        row_lower_.push_back(lower[i]);
        row_upper_.push_back(upper[i]);
    }

    // Extend scaling factors (new rows get scale = 1.0).
    // The new rows meet column scales chosen without them. A row whose
    // coefficients land far from 1, or far apart, there makes the scaled
    // model ill-conditioned (#241), so the model is then rescaled whole.
    // Rescaling always cost up to 2.5x the LP iterations on MIPLIB cut
    // loops, for little gain on rows that already sit well.
    bool rescale = false;
    if (scaled_) {
        row_scale_.resize(num_rows_, 1.0);
        for (Index i = 0; i < num_new; ++i) {
            const Index start = starts[i];
            const Index end = (i + 1 < num_new) ? starts[i + 1] : static_cast<Index>(values.size());
            Real mx = 0.0;
            Real mn = kInf;
            for (Index p = start; p < end; ++p) {
                const Real a = std::abs(values[p] * col_scale_[indices[p]]);
                if (a > 0.0) {
                    mx = std::max(mx, a);
                    mn = std::min(mn, a);
                }
            }
            if (mx > 0.0 && std::max({mx / mn, mx, 1.0 / mx}) > kRescaleSpread) {
                rescale = true;
            }
        }
    }

    std::vector<Index> new_starts;
    std::vector<Index> new_indices;
    std::vector<Real> new_values;
    new_starts.reserve(static_cast<std::size_t>(num_new) + 1);
    new_indices.reserve(values.size());
    new_values.reserve(values.size());
    new_starts.push_back(0);
    for (Index i = 0; i < num_new; ++i) {
        Index start = starts[i];
        Index end = (i + 1 < num_new) ? starts[i + 1] : static_cast<Index>(values.size());
        for (Index p = start; p < end; ++p) {
            // Apply column scaling to match internal matrix representation.
            // The input is in external space. Internal: a'_j = a_j * rs_i * cs_j.
            // For new rows, rs_i = 1.0, so internal = a_j * cs_j.
            Real val = values[p];
            if (scaled_ && indices[p] < num_cols_) {
                val *= col_scale_[indices[p]];
            }
            if (std::abs(val) > kZeroTol) {
                new_indices.push_back(indices[p]);
                new_values.push_back(val);
            } else {
                scaling_dropped_ |= values[p] != 0.0;
            }
        }
        new_starts.push_back(static_cast<Index>(new_values.size()));
    }
    const Index entries = matrix_.numNonzeros() + static_cast<Index>(new_values.size());
    appendMatrixRows(new_starts, new_indices, new_values);
    // Duplicates are summed in scaled units: no rounding of the model's sum.
    scaling_dropped_ |= matrix_.numNonzeros() < entries;

    // Extend basis: new slack variables enter as basic.
    Index new_total = numVars();
    basis_pos_.resize(new_total, -1);
    nonbasic_pos_.resize(new_total, -1);
    var_status_.resize(new_total);
    primal_.resize(new_total);
    reduced_cost_.resize(new_total, 0.0);
    dual_.resize(num_rows_, 0.0);
    // With new logicals basic, B grows by a lower-left block and -I.
    // The old rows of B^{-1} acquire only zeros in the new coordinates.
    devex_weights_.resize(num_rows_, 1.0);
    if (static_cast<Index>(dse_row_exact_.size()) == old_rows && old_rows > 0) {
        dse_row_exact_.resize(static_cast<std::size_t>(num_rows_), 0);
    }

    // With no basis to extend, resizing is all there is to do: pushing the new
    // logicals onto a basis_ that does not describe the current problem, and
    // then claiming has_basis_, is how a stale basis gets into the next solve.
    // The cold start there builds one over the new size instead.
    if (!has_basis_) {
        if (rescale) {
            rescaleKeepingBasis();
        }
        return;
    }

    for (Index i = 0; i < num_new; ++i) {
        Index slack = old_vars + i;
        basis_.push_back(slack);
        basis_pos_[slack] = old_rows + i;
        var_status_[slack] = BasisStatus::Basic;

        // Slack value = activity of new row in internal coords.
        // The new row in internal matrix: sum_j (a_j * cs_j) * x'_j.
        // This equals sum_j a_j * cs_j * (x_j / cs_j) = sum_j a_j * x_j = external activity.
        // But primal_[indices[p]] is in internal coords (x'_j), so:
        // activity = sum_j (a_j * cs_j) * x'_j.
        Real activity = 0.0;
        Index start = starts[i];
        Index end = (i + 1 < num_new) ? starts[i + 1] : static_cast<Index>(values.size());
        for (Index p = start; p < end; ++p) {
            Real val = values[p];
            if (scaled_ && indices[p] < num_cols_) {
                val *= col_scale_[indices[p]];
            }
            activity += val * primal_[indices[p]];
        }
        primal_[slack] = activity;
    }

    has_basis_ = true;
    if (rescale) {
        rescaleKeepingBasis();
    }
}

bool DualSimplexSolver::unapplyScaling(const Deadline& deadline) {
    auto unscaled = copySimplexMatrix(matrix_, false, deadline, [&](Index row, Index col, Real a) {
        return a / (row_scale_[row] * col_scale_[col]);
    });
    if (!unscaled || deadline.passed()) {
        return false;
    }
    factors_available_ = false;
    dse_weights_valid_ = false;
    dse_row_exact_.clear();
    setMatrix(std::move(*unscaled));
    for (Index i = 0; i < num_rows_; ++i) {
        if (row_lower_[i] != -kInf) {
            row_lower_[i] /= row_scale_[i];
        }
        if (row_upper_[i] != kInf) {
            row_upper_[i] /= row_scale_[i];
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        if (col_lower_[j] != -kInf) {
            col_lower_[j] *= col_scale_[j];
        }
        if (col_upper_[j] != kInf) {
            col_upper_[j] *= col_scale_[j];
        }
        obj_[j] /= col_scale_[j];
    }
    return true;
}

// Values move with their scales: x = cs x', s = s' / rs, y = rs y',
// d_j = d'_j / cs_j, and a logical's reduced cost is its row's dual. The same
// operations as the bounds get, so nonbasic values stay exactly on them.
void DualSimplexSolver::convertValues(bool to_model) {
    const bool have_values = static_cast<Index>(primal_.size()) == numVars() &&
                             static_cast<Index>(reduced_cost_.size()) == numVars() &&
                             static_cast<Index>(dual_.size()) == num_rows_;
    if (!have_values) {
        return;
    }
    for (Index j = 0; j < num_cols_; ++j) {
        if (to_model) {
            primal_[j] *= col_scale_[j];
            reduced_cost_[j] /= col_scale_[j];
        } else {
            primal_[j] /= col_scale_[j];
            reduced_cost_[j] *= col_scale_[j];
        }
    }
    for (Index i = 0; i < num_rows_; ++i) {
        const auto k = static_cast<std::size_t>(num_cols_ + i);
        if (to_model) {
            primal_[k] /= row_scale_[i];
            dual_[i] *= row_scale_[i];
            reduced_cost_[k] *= row_scale_[i];
        } else {
            primal_[k] *= row_scale_[i];
            dual_[i] /= row_scale_[i];
            reduced_cost_[k] /= row_scale_[i];
        }
    }
}

void DualSimplexSolver::rescaleKeepingBasis() {
    if (!scaled_ || !options_.enable_scaling) {
        return;
    }
    // Back to the model's own units, then scaled afresh.
    static_cast<void>(unapplyScaling());
    convertValues(true);
    static_cast<void>(computeScaling());
    static_cast<void>(applyScaling());
    convertValues(false);
    std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
}

void DualSimplexSolver::removeRows(std::span<const Index> rows) {
    dual_ray_.clear();
    primal_ray_.clear();
    if (!loaded_ || rows.empty()) {
        return;
    }

    Index old_rows = num_rows_;
    Index old_vars = numVars();

    std::vector<Index> sorted_rows(rows.begin(), rows.end());
    std::sort(sorted_rows.begin(), sorted_rows.end());

    // Build row mapping: old row -> new row (-1 if removed).
    std::vector<Index> row_map(num_rows_, 0);
    Index removed = 0;
    Index ri = 0;
    for (Index i = 0; i < num_rows_; ++i) {
        if (ri < static_cast<Index>(sorted_rows.size()) && sorted_rows[ri] == i) {
            row_map[i] = -1;
            ++removed;
            ++ri;
        } else {
            row_map[i] = i - removed;
        }
    }

    optimal_basis_current_ = false;
    structure_edited_ = true;
    ++structure_serial_;
    kept_start_ = false;
    Index new_rows = num_rows_ - removed;

    // #519: while the old model is still in place, make every removed row's
    // logical basic. The remap below then drops those logicals with their
    // positions, and what is left of B stays nonsingular: each dropped column
    // is the unit column of a dropped row.
    bool repack = false;
    if (has_basis_) {
        const auto sized = [&](const auto& v) { return static_cast<Index>(v.size()) == old_vars; };
        repack = static_cast<Index>(basis_.size()) == old_rows && sized(var_status_) &&
                 sized(primal_) && sized(reduced_cost_) && sized(basis_pos_) &&
                 pivotInRemovedRowLogicals(row_map);
    }

    // Compact row bounds and scaling.
    std::vector<Real> new_row_lower, new_row_upper;
    std::vector<Real> new_row_scale;
    new_row_lower.reserve(new_rows);
    new_row_upper.reserve(new_rows);
    if (scaled_) {
        new_row_scale.reserve(new_rows);
    }

    for (Index i = 0; i < num_rows_; ++i) {
        if (row_map[i] < 0) {
            continue;
        }
        new_row_lower.push_back(row_lower_[i]);
        new_row_upper.push_back(row_upper_[i]);
        if (scaled_) {
            new_row_scale.push_back(row_scale_[i]);
        }
    }

    num_rows_ = new_rows;
    factors_available_ = false;
    row_lower_ = std::move(new_row_lower);
    row_upper_ = std::move(new_row_upper);
    if (scaled_) {
        row_scale_ = std::move(new_row_scale);
    }
    removeMatrixRows(row_map);

    // Try to preserve basis via slack index remapping.
    if (has_basis_) {
        // old var index -> new var index (-1 if removed)
        std::vector<Index> var_map(old_vars, -1);
        for (Index j = 0; j < num_cols_; ++j) {
            var_map[j] = j;
        }
        for (Index i = 0; i < old_rows; ++i) {
            Index old_slack = num_cols_ + i;
            if (row_map[i] >= 0) {
                var_map[old_slack] = num_cols_ + row_map[i];
            }
        }

        // The weights that stay exact (#829): with every removed row's logical
        // basic at a position dropped here, the rows B^{-T} e_i of the other
        // positions lose only zeros.
        const bool keep_weights = static_cast<Index>(dse_row_exact_.size()) == old_rows;
        std::vector<Real> kept_weights;
        std::vector<std::uint8_t> kept_exact;
        if (keep_weights) {
            kept_weights.assign(static_cast<std::size_t>(new_rows), 1.0);
            kept_exact.assign(static_cast<std::size_t>(new_rows), 0);
        }
        const auto keepWeight = [&](Index old_pos, Index new_pos) {
            if (keep_weights && dse_row_exact_[old_pos] != 0) {
                kept_weights[new_pos] = devex_weights_[old_pos];
                kept_exact[new_pos] = 1;
            }
        };

        bool can_preserve = repack;
        std::vector<Index> new_basis(static_cast<std::size_t>(new_rows), -1);
        if (can_preserve) {
            // Every removed row's logical is basic: drop their positions and
            // pack the rest in order.
            Index pos = 0;
            for (Index old_pos = 0; old_pos < old_rows; ++old_pos) {
                const Index old_var = basis_[old_pos];
                if (old_var < 0 || old_var >= old_vars) {
                    can_preserve = false;
                    break;
                }
                const Index new_var = var_map[old_var];
                if (new_var < 0) {
                    continue;
                }
                if (pos == new_rows) {
                    can_preserve = false;
                    break;
                }
                keepWeight(old_pos, pos);
                new_basis[pos++] = new_var;
            }
            if (pos != new_rows) {
                can_preserve = false;
            }
        }

        if (can_preserve) {
            Index new_vars = numVars();
            std::vector<BasisStatus> new_var_status(static_cast<std::size_t>(new_vars),
                                                    BasisStatus::AtLower);
            std::vector<Real> new_primal(static_cast<std::size_t>(new_vars), 0.0);
            std::vector<Real> new_reduced(static_cast<std::size_t>(new_vars), 0.0);
            std::vector<Index> new_basis_pos(static_cast<std::size_t>(new_vars), -1);
            std::vector<Index> new_nonbasic;
            new_nonbasic.reserve(static_cast<std::size_t>(new_vars - new_rows));

            // Transfer mapped solution/status values.
            for (Index old_var = 0; old_var < old_vars; ++old_var) {
                Index new_var = var_map[old_var];
                if (new_var < 0) {
                    continue;
                }
                if (old_var < static_cast<Index>(var_status_.size())) {
                    new_var_status[new_var] = var_status_[old_var];
                }
                if (old_var < static_cast<Index>(primal_.size())) {
                    new_primal[new_var] = primal_[old_var];
                }
                if (old_var < static_cast<Index>(reduced_cost_.size())) {
                    new_reduced[new_var] = reduced_cost_[old_var];
                }
            }

            // Enforce basis rows and rebuild basis_pos.
            for (Index i = 0; i < new_rows; ++i) {
                Index v = new_basis[i];
                new_basis_pos[v] = i;
                new_var_status[v] = BasisStatus::Basic;
                new_reduced[v] = 0.0;
            }

            // Rebuild nonbasic list and sanitize statuses.
            for (Index v = 0; v < new_vars; ++v) {
                if (new_basis_pos[v] >= 0) {
                    continue;
                }
                BasisStatus st = new_var_status[v];
                if (st == BasisStatus::Basic) {
                    Real lb = varLower(v);
                    Real ub = varUpper(v);
                    if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                        st = BasisStatus::Fixed;
                        new_primal[v] = lb;
                    } else if (lb != -kInf) {
                        st = BasisStatus::AtLower;
                        new_primal[v] = lb;
                    } else if (ub != kInf) {
                        st = BasisStatus::AtUpper;
                        new_primal[v] = ub;
                    } else {
                        st = BasisStatus::Free;
                        new_primal[v] = 0.0;
                    }
                    new_var_status[v] = st;
                }
                new_nonbasic.push_back(v);
            }

            basis_ = std::move(new_basis);
            basis_pos_ = std::move(new_basis_pos);
            var_status_ = std::move(new_var_status);
            primal_ = std::move(new_primal);
            reduced_cost_ = std::move(new_reduced);
            nonbasic_ = std::move(new_nonbasic);
            nonbasic_pos_.assign(static_cast<std::size_t>(new_vars), -1);
            for (Index pos = 0; pos < static_cast<Index>(nonbasic_.size()); ++pos) {
                nonbasic_pos_[nonbasic_[pos]] = pos;
            }
            dual_.assign(static_cast<std::size_t>(num_rows_), 0.0);
            if (keep_weights) {
                devex_weights_ = std::move(kept_weights);
                dse_row_exact_ = std::move(kept_exact);
            } else {
                devex_weights_.assign(static_cast<std::size_t>(num_rows_), 1.0);
                dse_row_exact_.clear();
            }
            dse_weights_valid_ = false;
            devex_reset_count_ = 0;
            has_basis_ = true;
            return;
        }
    }

    // Could not preserve the basis. Every per-variable vector has to come down
    // to the new variable count here, not just be marked unusable: addRows may
    // run before the next solve(), and it resizes those vectors back into range
    // and sets has_basis_ again. solve() then walks a nonbasic_ still holding
    // the variable indices of rows that no longer exist and indexes bounds out
    // of range with them (issue #211 surfaced this once Gomory started feeding
    // the in-tree cut loop, which adds and removes rows node after node).
    dropBasis();
}

bool DualSimplexSolver::pivotInRemovedRowLogicals(std::span<const Index> row_map) {
    const auto removed_logical = [&](Index v) {
        return v >= num_cols_ && row_map[v - num_cols_] < 0;
    };
    std::vector<Index> pending;
    for (Index i = 0; i < num_rows_; ++i) {
        if (row_map[i] < 0 && basis_pos_[num_cols_ + i] < 0) {
            pending.push_back(i);
        }
    }
    if (pending.empty()) {
        return true;
    }
    dse_weights_valid_ = false;
    if (!buildBasisMatrixSource()) {
        return false;
    }
    std::vector<Real> alpha(static_cast<std::size_t>(num_rows_));
    for (std::size_t t = 0; t < pending.size(); ++t) {
        if (t == 0 || lu_.needsRefactorization()) {
            try {
                refactorize();
            } catch (const std::runtime_error&) {
                return false;
            }
            if (!factors_available_) {
                return false;
            }
        }
        // alpha = B^{-1} a_s for the logical's column -e_i of [A | -I]. Some
        // position other than a removed row's logical has alpha != 0, or
        // -e_i would be a combination of other rows' unit columns.
        const Index row = pending[t];
        std::ranges::fill(alpha, 0.0);
        alpha[row] = -1.0;
        lu_.ftran(alpha);
        Index best = -1;
        Real best_abs = 0.0;
        for (Index p = 0; p < num_rows_; ++p) {
            if (removed_logical(basis_[p])) {
                continue;
            }
            const Real a = std::abs(alpha[p]);
            if (a > best_abs) {
                best_abs = a;
                best = p;
            }
        }
        if (best < 0 || best_abs < kPivotTol) {
            return false;
        }
        const Index slack = num_cols_ + row;
        const Index leaving = basis_[best];
        if (dseRowsTracked()) {
            for (Index p = 0; p < num_rows_; ++p) {
                if (alpha[p] != 0.0) {
                    dse_row_exact_[p] = 0;
                }
            }
        }
        lu_.updateFromFtranColumn(best, alpha);
        basis_[best] = slack;
        basis_pos_[slack] = best;
        basis_pos_[leaving] = -1;
        var_status_[slack] = BasisStatus::Basic;
        reduced_cost_[slack] = 0.0;
        // The leaving variable goes to the bound nearest its current value.
        const Real lo = leaving < num_cols_ ? col_lower_[leaving] : row_lower_[leaving - num_cols_];
        const Real up = leaving < num_cols_ ? col_upper_[leaving] : row_upper_[leaving - num_cols_];
        const Real x = primal_[leaving];
        const bool nearer_upper =
            up != kInf && (lo == -kInf || std::abs(up - x) < std::abs(x - lo));
        var_status_[leaving] = nearer_upper ? BasisStatus::AtUpper : BasisStatus::AtLower;
        reconcileNonbasicStatus(leaving, lo, up);
        reduced_cost_[leaving] = 0.0;
    }
    return true;
}

void DualSimplexSolver::dropBasis() {
    const Index new_vars = numVars();
    optimal_basis_current_ = false;
    has_basis_ = false;
    kept_start_ = false;
    factors_available_ = false;
    dse_weights_valid_ = false;
    dse_row_exact_.clear();
    basis_.assign(static_cast<std::size_t>(num_rows_), -1);
    basis_pos_.assign(static_cast<std::size_t>(new_vars), -1);
    nonbasic_.clear();
    nonbasic_pos_.assign(static_cast<std::size_t>(new_vars), -1);
    var_status_.assign(static_cast<std::size_t>(new_vars), BasisStatus::AtLower);
    primal_.assign(static_cast<std::size_t>(new_vars), 0.0);
    reduced_cost_.assign(static_cast<std::size_t>(new_vars), 0.0);
    dual_.assign(static_cast<std::size_t>(num_rows_), 0.0);
    devex_weights_.assign(static_cast<std::size_t>(num_rows_), 1.0);
    devex_reset_count_ = 0;
}

// ---------------------------------------------------------------------------
//  Column changes (column generation)
// ---------------------------------------------------------------------------

namespace {

// Rebuild basis_pos_ and nonbasic_ / nonbasic_pos_ from basis_ and the
// statuses: every variable that is not basic is nonbasic, in index order.
void rebuildPositions(Index num_vars, const std::vector<Index>& basis,
                      const std::vector<BasisStatus>& status, std::vector<Index>& basis_pos,
                      std::vector<Index>& nonbasic, std::vector<Index>& nonbasic_pos) {
    basis_pos.assign(static_cast<std::size_t>(num_vars), -1);
    for (Index i = 0; i < static_cast<Index>(basis.size()); ++i) {
        basis_pos[basis[i]] = i;
    }
    nonbasic.clear();
    nonbasic_pos.assign(static_cast<std::size_t>(num_vars), -1);
    for (Index k = 0; k < num_vars; ++k) {
        if (status[k] != BasisStatus::Basic) {
            nonbasic_pos[k] = static_cast<Index>(nonbasic.size());
            nonbasic.push_back(k);
        }
    }
}

}  // namespace

void DualSimplexSolver::addCols(std::span<const Index> starts, std::span<const Index> indices,
                                std::span<const Real> values, std::span<const Real> obj,
                                std::span<const Real> lower, std::span<const Real> upper) {
    if (!loaded_) {
        return;
    }
    const Index k = checkColumnBatch(num_rows_, starts, indices, values, obj, lower, upper);
    if (k == 0) {
        return;
    }
    optimal_basis_current_ = false;
    structure_edited_ = true;
    ++structure_serial_;
    kept_start_ = false;
    dual_ray_.clear();  // a new column can break a Farkas proof
    primal_ray_.clear();
    bound_perturb_active_ = false;
    lower_bound_perturb_.clear();
    upper_bound_perturb_.clear();

    const auto nnz = static_cast<Index>(indices.size());
    const Index old_cols = num_cols_;
    const Index old_vars = numVars();
    const auto sized = [&](const auto& v) { return static_cast<Index>(v.size()) == old_vars; };
    const bool keep = has_basis_ && static_cast<Index>(basis_.size()) == num_rows_ &&
                      sized(var_status_) && sized(primal_) && sized(reduced_cost_);

    // Internal units: a' = a rs cs, c' = c cs (negated to minimize), and
    // bounds / cs. Each new column's scale brings its largest entry to 1
    // against the row scaling in force, as the equilibration's column pass
    // would (to within sqrt(2) with scaling_round_pow2, which rounds it to a
    // power of two); the existing columns keep theirs.
    std::vector<Real> cs(static_cast<std::size_t>(k), 1.0);
    if (scaled_) {
        for (Index t = 0; t < k; ++t) {
            Real mx = 0.0;
            for (Index p = starts[t]; p < columnBatchEnd(starts, t, nnz); ++p) {
                mx = std::max(mx, std::abs(values[p] * row_scale_[indices[p]]));
            }
            if (mx > kZeroTol) {
                cs[t] = options_.scaling_round_pow2 ? nearestPowerOfTwo(1.0 / mx) : 1.0 / mx;
            }
        }
    }

    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>(matrix_.numNonzeros() + nnz));
    for (Index i = 0; i < num_rows_; ++i) {
        auto rv = matrix_.row(i);
        for (Index p = 0; p < rv.size(); ++p) {
            triplets.push_back({i, rv.indices[p], rv.values[p]});
        }
    }
    for (Index t = 0; t < k; ++t) {
        for (Index p = starts[t]; p < columnBatchEnd(starts, t, nnz); ++p) {
            const Index i = indices[p];
            const Real val = scaled_ ? values[p] * row_scale_[i] * cs[t] : values[p];
            if (std::abs(val) > kZeroTol) {
                triplets.push_back({i, old_cols + t, val});
            } else {
                scaling_dropped_ |= values[p] != 0.0;
            }
        }
    }
    num_cols_ += k;
    const auto entries = static_cast<Index>(triplets.size());
    setMatrix(SparseMatrix(num_rows_, num_cols_, std::move(triplets)));
    // Duplicates are summed in scaled units: no rounding of the model's sum.
    scaling_dropped_ |= matrix_.numNonzeros() < entries;

    for (Index t = 0; t < k; ++t) {
        const Real c = (sense_ == Sense::Maximize) ? -obj[t] : obj[t];
        obj_.push_back(c * cs[t]);
        col_lower_.push_back(lower[t] == -kInf ? -kInf : lower[t] / cs[t]);
        col_upper_.push_back(upper[t] == kInf ? kInf : upper[t] / cs[t]);
        col_scale_.push_back(cs[t]);
    }

    if (!keep) {
        dropBasis();
        return;
    }

    // The logicals move up by k; the new columns slot in before them.
    const auto at = static_cast<std::ptrdiff_t>(old_cols);
    var_status_.insert(var_status_.begin() + at, static_cast<std::size_t>(k), BasisStatus::AtLower);
    primal_.insert(primal_.begin() + at, static_cast<std::size_t>(k), 0.0);
    reduced_cost_.insert(reduced_cost_.begin() + at, static_cast<std::size_t>(k), 0.0);
    for (Index& v : basis_) {
        if (v >= old_cols) {
            v += k;
        }
    }
    for (Index t = 0; t < k; ++t) {
        const Index j = old_cols + t;
        reconcileNonbasicStatus(j, col_lower_[j], col_upper_[j]);
    }
    rebuildPositions(numVars(), basis_, var_status_, basis_pos_, nonbasic_, nonbasic_pos_);
}

bool DualSimplexSolver::swapOutBasicColumns(std::span<const Index> cols) {
    std::vector<Index> positions;
    for (const Index j : cols) {
        if (basis_pos_[j] >= 0) {
            positions.push_back(basis_pos_[j]);
        }
    }
    if (positions.empty()) {
        return true;
    }
    dse_weights_valid_ = false;
    static_cast<void>(buildBasisMatrixSource());
    try {
        refactorize();
    } catch (const std::runtime_error&) {
        return false;
    }
    // The ratio test (#785) prices the current basis once and carries the
    // reduced costs d through the swaps; gone marks the deleted columns, which
    // neither bind nor enter.
    const auto nv = static_cast<std::size_t>(numVars());
    std::vector<char> gone;
    std::vector<Real> d;
    RemovalRow row;
    gone.assign(nv, 0);
    for (const Index j : cols) {
        gone[j] = 1;
    }
    std::vector<Real> y(static_cast<std::size_t>(num_rows_));
    for (Index i = 0; i < num_rows_; ++i) {
        y[i] = varCost(basis_[i]);
    }
    lu_.btran(y);
    d.assign(nv, 0.0);
    for (Index k = 0; k < numVars(); ++k) {
        if (var_status_[k] == BasisStatus::Basic) {
            continue;
        }
        if (k < num_cols_) {
            Real rc = varCost(k);
            const auto cv = matrix_.col(k);
            for (Index q = 0; q < cv.size(); ++q) {
                rc -= y[cv.indices[q]] * cv.values[q];
            }
            d[k] = rc;
        } else {
            d[k] = y[k - num_cols_];
        }
    }
    row.alpha.assign(nv, 0.0);
    row.listed.assign(nv, 0);
    // The row rho = B^{-T} e_p of the leaving column has rho^T b_p = 1 and is
    // zero on every row whose logical is basic elsewhere, so its largest entry
    // names a nonbasic logical whose swap keeps B nonsingular: the ratio
    // test's fallback when no candidate passes its floor.
    std::vector<Real> rho(static_cast<std::size_t>(num_rows_));
    for (const Index p : positions) {
        if (lu_.needsRefactorization()) {
            try {
                refactorize();
            } catch (const std::runtime_error&) {
                return false;
            }
        }
        std::ranges::fill(rho, 0.0);
        rho[p] = 1.0;
        lu_.btran(rho);
        Index entering = removalRatioEntering(rho, gone, d, row);
        if (entering < 0) {
            Index best = -1;
            Real best_abs = 0.0;
            for (Index r = 0; r < num_rows_; ++r) {
                if (var_status_[num_cols_ + r] == BasisStatus::Basic) {
                    continue;
                }
                const Real a = std::abs(rho[r]);
                if (a > best_abs) {
                    best_abs = a;
                    best = r;
                }
            }
            if (best < 0 || best_abs < kPivotTol) {
                return false;
            }
            entering = num_cols_ + best;
        }
        const Index leaving = basis_[p];
        // d_k -= theta alpha_k on the row's nonbasics, theta = d_q / alpha_q,
        // which takes d_q to 0; the leaving column's goes with it.
        const Real theta = d[entering] / row.alpha[entering];
        for (const Index k : row.touched) {
            if (var_status_[k] != BasisStatus::Basic) {
                d[k] -= theta * row.alpha[k];
            }
            row.alpha[k] = 0.0;
            row.listed[k] = 0;
        }
        row.touched.clear();
        d[entering] = 0.0;
        if (dseRowsTracked()) {
            // The rows the swap changes: the support of the entering column's
            // FTRAN, p's among them.
            std::vector<Real> alpha(static_cast<std::size_t>(num_rows_), 0.0);
            std::vector<Index> pattern;
            if (entering >= num_cols_) {
                alpha[entering - num_cols_] = -1.0;
                pattern.push_back(entering - num_cols_);
            } else {
                const auto cv = matrix_.col(entering);
                for (Index q = 0; q < cv.size(); ++q) {
                    alpha[cv.indices[q]] = cv.values[q];
                    pattern.push_back(cv.indices[q]);
                }
            }
            lu_.ftranSparse(alpha, pattern);
            for (const Index i : pattern) {
                if (alpha[i] != 0.0) {
                    dse_row_exact_[i] = 0;
                }
            }
            dse_row_exact_[p] = 0;
        }
        if (entering >= num_cols_) {
            const Index r = entering - num_cols_;
            const Real minus_one = -1.0;
            lu_.update(p, std::span(&r, 1), std::span(&minus_one, 1));
        } else {
            const auto cv = matrix_.col(entering);
            lu_.update(p, cv.indices, cv.values);
        }
        basis_[p] = entering;
        basis_pos_[entering] = p;
        basis_pos_[leaving] = -1;
        var_status_[entering] = BasisStatus::Basic;
        var_status_[leaving] = BasisStatus::AtLower;  // removed next
        if (p < static_cast<Index>(devex_weights_.size())) {
            devex_weights_[p] = 1.0;
        }
    }
    return true;
}

Index DualSimplexSolver::removalRatioEntering(std::span<const Real> rho, std::span<const char> gone,
                                              std::span<const Real> d, RemovalRow& row) const {
    // alpha = rho^T [A | -I], row-wise over rho's nonzeros.
    constexpr Real kZero = 1e-12;
    std::vector<Real>& alpha = row.alpha;
    std::vector<Index>& touched = row.touched;
    const auto touch = [&](Index k, Real v) {
        if (row.listed[k] == 0) {
            row.listed[k] = 1;
            touched.push_back(k);
        }
        alpha[k] += v;
    };
    for (Index r = 0; r < num_rows_; ++r) {
        const Real rr = rho[r];
        if (std::abs(rr) <= kZero) {
            continue;
        }
        touch(num_cols_ + r, -rr);
        const auto rv = matrix_.row(r);
        for (Index q = 0; q < rv.size(); ++q) {
            touch(rv.indices[q], rr * rv.values[q]);
        }
    }
    // The pivot sends d_k to d_k - theta alpha_k. Pass 1 bounds theta, on
    // both sides as the leaving column's own sign does not matter, by each
    // dual feasible nonbasic's tolerance (Harris); a fixed one never binds.
    Real lo = -kInf;
    Real hi = kInf;
    Real max_abs = 0.0;
    const auto candidate = [&](Index k) {
        return var_status_[k] != BasisStatus::Basic && gone[k] == 0 && std::abs(alpha[k]) > kZero;
    };
    for (const Index k : touched) {
        if (!candidate(k)) {
            continue;
        }
        const Real a = alpha[k];
        max_abs = std::max(max_abs, std::abs(a));
        const Real l = varLower(k);
        const Real u = varUpper(k);
        const BasisStatus st = var_status_[k];
        if (st == BasisStatus::Fixed || l == u) {
            continue;
        }
        const bool free = st == BasisStatus::Free || (l == -kInf && u == kInf);
        // d_k - theta a >= -tol (at lower) and/or <= tol (at upper).
        const bool lower_side = free || st == BasisStatus::AtLower;
        const bool upper_side = free || st == BasisStatus::AtUpper;
        if ((lower_side && d[k] < -kDualTol) || (upper_side && d[k] > kDualTol)) {
            continue;  // already infeasible: nothing to keep
        }
        if (lower_side) {
            const Real t = (d[k] + kDualTol) / a;
            if (a > 0.0) {
                hi = std::min(hi, t);
            } else {
                lo = std::max(lo, t);
            }
        }
        if (upper_side) {
            const Real t = (d[k] - kDualTol) / a;
            if (a > 0.0) {
                lo = std::max(lo, t);
            } else {
                hi = std::min(hi, t);
            }
        }
    }
    // Pass 2: within [lo, hi], the largest |alpha| above the floor.
    constexpr Real kRelFloor = 1e-3;
    const Real floor = std::max(kPivotTol, kRelFloor * max_abs);
    Index best = -1;
    Real best_abs = 0.0;
    for (const Index k : touched) {
        if (!candidate(k)) {
            continue;
        }
        const Real a = std::abs(alpha[k]);
        if (a < floor || a <= best_abs) {
            continue;
        }
        const Real theta = d[k] / alpha[k];
        if (theta >= lo && theta <= hi) {
            best = k;
            best_abs = a;
        }
    }
    return best;
}

void DualSimplexSolver::removeCols(std::span<const Index> cols) {
    if (!loaded_) {
        return;
    }
    const std::vector<Index> sorted = sortedColumnSet(num_cols_, cols);
    if (sorted.empty()) {
        return;
    }
    optimal_basis_current_ = false;
    structure_edited_ = true;
    ++structure_serial_;
    kept_start_ = false;
    dual_ray_.clear();
    primal_ray_.clear();
    bound_perturb_active_ = false;
    lower_bound_perturb_.clear();
    upper_bound_perturb_.clear();

    const Index old_cols = num_cols_;
    const Index old_vars = numVars();
    const auto sized = [&](const auto& v) { return static_cast<Index>(v.size()) == old_vars; };
    bool keep = has_basis_ && static_cast<Index>(basis_.size()) == num_rows_ &&
                sized(var_status_) && sized(primal_) && sized(reduced_cost_) && sized(basis_pos_);
    if (keep) {
        keep = swapOutBasicColumns(sorted);
    }

    std::vector<Index> col_map(static_cast<std::size_t>(old_cols), 0);
    Index new_cols = 0;
    std::size_t r = 0;
    for (Index j = 0; j < old_cols; ++j) {
        if (r < sorted.size() && sorted[r] == j) {
            col_map[j] = -1;
            ++r;
        } else {
            col_map[j] = new_cols++;
        }
    }
    const auto removed = old_cols - new_cols;

    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>(matrix_.numNonzeros()));
    for (Index i = 0; i < num_rows_; ++i) {
        auto rv = matrix_.row(i);
        for (Index p = 0; p < rv.size(); ++p) {
            const Index j = col_map[rv.indices[p]];
            if (j >= 0) {
                triplets.push_back({i, j, rv.values[p]});
            }
        }
    }
    // Old variable k to its new index, or -1: columns by col_map, the
    // logicals down by the number removed.
    const auto var_map = [&](Index k) { return k < old_cols ? col_map[k] : k - removed; };
    const auto compact = [&](auto& v, Index old_size) {
        if (static_cast<Index>(v.size()) != old_size) {
            return;
        }
        for (Index k = 0; k < old_size; ++k) {
            const Index nk = var_map(k);
            if (nk >= 0 && nk != k) {
                v[nk] = v[k];
            }
        }
        v.resize(static_cast<std::size_t>(old_size - removed));
    };
    compact(obj_, old_cols);
    compact(col_lower_, old_cols);
    compact(col_upper_, old_cols);
    compact(col_scale_, old_cols);
    num_cols_ = new_cols;
    setMatrix(SparseMatrix(num_rows_, num_cols_, std::move(triplets)));

    if (!keep) {
        dropBasis();
        return;
    }
    compact(var_status_, old_vars);
    compact(primal_, old_vars);
    compact(reduced_cost_, old_vars);
    for (Index& v : basis_) {
        v = var_map(v);
    }
    rebuildPositions(numVars(), basis_, var_status_, basis_pos_, nonbasic_, nonbasic_pos_);
}

void DualSimplexSolver::setRowBounds(Index row, Real lower, Real upper) {
    dual_ray_.clear();  // the proof leans on the row sides
    primal_ray_.clear();
    if (!loaded_ || row < 0 || row >= num_rows_) {
        return;
    }
    optimal_basis_current_ = false;
    const Real rs = scaled_ ? row_scale_[row] : 1.0;
    row_lower_[row] = (lower == -kInf) ? -kInf : lower * rs;
    row_upper_[row] = (upper == kInf) ? kInf : upper * rs;
    const Index k = num_cols_ + row;
    if (has_basis_ && static_cast<Index>(var_status_.size()) == numVars() &&
        static_cast<Index>(primal_.size()) == numVars() && var_status_[k] != BasisStatus::Basic) {
        reconcileNonbasicStatus(k, row_lower_[row], row_upper_[row]);
    }
}

void DualSimplexSolver::setColObjective(Index col, Real cost) {
    primal_ray_.clear();  // the ray need not improve the new objective
    if (!loaded_ || col < 0 || col >= num_cols_) {
        return;
    }
    optimal_basis_current_ = false;
    Real c = (sense_ == Sense::Maximize) ? -cost : cost;
    if (scaled_) {
        c *= col_scale_[col];
    }
    obj_[col] = c;
}

// ---------------------------------------------------------------------------
//  getTableauRow — for cut generation
// ---------------------------------------------------------------------------

std::uint64_t DualSimplexSolver::getTableauRow(Index basis_pos, std::vector<Real>& tableau_row) {
    Index nv = numVars();
    tableau_row.assign(static_cast<std::size_t>(nv), 0.0);
    if (!has_basis_ || !factors_available_) {
        return 0;
    }
    // The dense passes over the row: clear, slacks, scaling.
    std::uint64_t visited = 2 * static_cast<std::uint64_t>(nv);

    // BTRAN: compute rho = B^{-T} * e_{basis_pos}.
    std::vector<Real> rho(static_cast<std::size_t>(num_rows_), 0.0);
    rho[basis_pos] = 1.0;
    lu_.btran(rho);

    // Compute tableau row: alpha_j = rho^T * a_j for each variable j.
    // Structural: alpha_j = rho^T * A_col_j.
    // Slack (n+i): alpha_{n+i} = rho^T * (-e_i) = -rho[i].

    // Row-wise computation (faster when rho is dense):
    for (Index i = 0; i < num_rows_; ++i) {
        Real rho_i = rho[i];
        if (std::abs(rho_i) < kZeroTol) {
            continue;
        }
        auto rv = matrix_.row(i);
        visited += static_cast<std::uint64_t>(rv.size());
        for (Index p = 0; p < rv.size(); ++p) {
            tableau_row[rv.indices[p]] += rho_i * rv.values[p];
        }
    }

    // Slack entries.
    for (Index i = 0; i < num_rows_; ++i) {
        tableau_row[num_cols_ + i] = -rho[i];
    }

    // Convert to external (unscaled) coordinates.
    // Internal: x'_bvar + sum_j alpha_j^int * x'_j = b^int
    // External: x_bvar + sum_j alpha_j^ext * x_j = b^ext
    //
    // Relations: x'_j = x_j / cs_j (structural), s'_k = s_k * rs_k (slack)
    // x'_bvar = x_bvar / cs_bvar (assuming bvar is structural)
    //
    // Substituting into internal equation and multiplying by cs_bvar:
    //   x_bvar + sum_j (alpha_j^int * cs_bvar / cs_j) * x_j
    //          + sum_k (alpha_{n+k}^int * cs_bvar / (1/rs_k)) * ... = b^ext
    //
    // More carefully for slacks: s'_k = s_k * rs_k, so x'_{n+k} = s_k * rs_k
    //   alpha_{n+k}^int * s'_k = alpha_{n+k}^int * rs_k * s_k
    //   = alpha_{n+k}^int * cs_bvar * rs_k * s_k / cs_bvar
    // After multiplying by cs_bvar:
    //   alpha_{n+k}^ext * s_k = alpha_{n+k}^int * cs_bvar * rs_k * s_k
    // So alpha_{n+k}^ext = alpha_{n+k}^int * cs_bvar * rs_k
    if (scaled_) {
        Index bvar = basis_[basis_pos];
        Real cs_bvar = (bvar < num_cols_) ? col_scale_[bvar] : 1.0;
        // For slacks as basic variable: cs_bvar should be 1/rs_k
        // Actually, the basic variable could be a slack. In that case,
        // x'_{n+k} = s_k * rs_k, so the "scale" for the basic slack is rs_k.
        // The equation becomes: s'_k + sum = b^int
        // In external: s_k * rs_k + sum = b^int
        // s_k + (1/rs_k) * sum = b^int / rs_k = b^ext
        // So the "multiplier" is 1/rs_k for a slack basic variable.
        if (bvar >= num_cols_) {
            Index ridx = bvar - num_cols_;
            cs_bvar = 1.0 / row_scale_[ridx];
        }

        for (Index j = 0; j < num_cols_; ++j) {
            tableau_row[j] *= cs_bvar / col_scale_[j];
        }
        for (Index k = 0; k < num_rows_; ++k) {
            tableau_row[num_cols_ + k] *= cs_bvar * row_scale_[k];
        }
    }
    return visited;
}

std::uint64_t DualSimplexSolver::getBasisInverseRow(Index basis_pos, std::vector<Index>& rows,
                                                    std::vector<Real>& weights) {
    rows.clear();
    weights.clear();
    if (!has_basis_ || !factors_available_) {
        return 0;
    }
    std::vector<Real> rho(static_cast<std::size_t>(num_rows_), 0.0);
    rho[basis_pos] = 1.0;
    rows.assign(1, basis_pos);
    lu_.btranSparse(rho, rows);
    const auto visited = static_cast<std::uint64_t>(rows.size());
    std::erase_if(rows, [&](Index i) { return std::abs(rho[i]) < kZeroTol; });
    std::ranges::sort(rows);

    // The scaling of getTableauRow()'s slack entries, whose negation this is.
    const Index bvar = basis_[basis_pos];
    Real basic_scale = 1.0;
    if (scaled_) {
        basic_scale = bvar < num_cols_ ? col_scale_[bvar] : 1.0 / row_scale_[bvar - num_cols_];
    }
    weights.reserve(rows.size());
    for (const Index i : rows) {
        weights.push_back(rho[i] * basic_scale * (scaled_ ? row_scale_[i] : 1.0));
    }
    return visited;
}

// Adding theta times the tableau row of a basic column r,
// x_r + sum_j alpha_j x_j = const, to the objective keeps the optimum when x_r
// sits at its bound, gives r the reduced cost theta and moves every nonbasic
// d_j by theta * alpha_j. theta may grow until some d_j would change sign.
std::uint64_t DualSimplexSolver::addBasicDegenerateReducedCosts(std::span<const Index> cols,
                                                                Real threshold,
                                                                std::span<Real> reduced_costs) {
    if (!optimal_basis_current_ || bound_perturb_active_ || !factors_available_) {
        return 0;
    }
    constexpr Real kBoundTol = 1e-6;  // mip_feasibility_tolerance
    constexpr Real kAlphaTol = 1e-9;  // HiGHS's epsilon
    const std::uint64_t lu_before = lu_.workUnits().ticks();
    std::uint64_t work = 0;
    std::vector<Real> rho(num_rows_, 0.0);
    std::vector<Index> rho_rows;
    std::vector<Real> alpha(num_cols_, 0.0);
    std::vector<Index> alpha_cols;
    std::vector<std::uint8_t> in_alpha(num_cols_, 0);

    for (const Index col : cols) {
        const Index pos = basisPosition(col);
        if (pos < 0 || var_status_[col] != BasisStatus::Basic) {
            continue;
        }
        const Real scale = scaled_ ? col_scale_[col] : 1.0;
        const Real below = (primal_[col] - col_lower_[col]) * scale;
        const Real above = (col_upper_[col] - primal_[col]) * scale;
        if (below + above < kBoundTol || std::min(below, above) > kBoundTol) {
            continue;
        }
        const Real sign = below < above ? 1.0 : -1.0;
        const Real internal_threshold = threshold * scale;

        Real theta = kInf;
        // False once the column's reduced cost cannot reach the threshold.
        const auto admit = [&](Index var, Real coefficient) {
            const auto status = var_status_[var];
            if (status == BasisStatus::Basic || varLower(var) == varUpper(var)) {
                return true;
            }
            const bool blocks = (coefficient > 0.0 && status != BasisStatus::AtLower) ||
                                (coefficient < 0.0 && status != BasisStatus::AtUpper);
            if (blocks) {
                theta = std::min(theta, -reduced_cost_[var] / coefficient);
            }
            return theta >= internal_threshold;
        };

        rho[pos] = 1.0;
        rho_rows.assign(1, pos);
        lu_.btranSparse(rho, rho_rows);
        work += rho_rows.size();
        bool useful = std::ranges::all_of(rho_rows, [&](Index i) {
            return std::abs(rho[i]) <= kAlphaTol || admit(num_cols_ + i, -sign * rho[i]);
        });
        if (useful) {
            for (const Index i : rho_rows) {
                const auto row = matrix_.row(i);
                work += static_cast<std::uint64_t>(row.size());
                for (Index p = 0; p < row.size(); ++p) {
                    const Index j = row.indices[p];
                    if (in_alpha[j] == 0) {
                        in_alpha[j] = 1;
                        alpha_cols.push_back(j);
                    }
                    alpha[j] += rho[i] * row.values[p];
                }
            }
            work += alpha_cols.size();
            useful = std::ranges::all_of(alpha_cols, [&](Index j) {
                return std::abs(alpha[j]) <= kAlphaTol || admit(j, sign * alpha[j]);
            });
            for (const Index j : alpha_cols) {
                alpha[j] = 0.0;
                in_alpha[j] = 0;
            }
            alpha_cols.clear();
        }
        for (const Index i : rho_rows) {
            rho[i] = 0.0;
        }
        if (useful) {
            reduced_costs[col] = (sense_ == Sense::Maximize ? -sign : sign) * theta / scale;
        }
    }
    return work + (lu_.workUnits().ticks() - lu_before);
}

void DualSimplexSolver::getRowExternal(Index row, std::vector<Index>& indices,
                                       std::vector<Real>& values, Real& lower, Real& upper) const {
    indices.clear();
    values.clear();
    lower = -kInf;
    upper = kInf;
    if (!loaded_ || row < 0 || row >= num_rows_) {
        return;
    }

    // Internal a'_ij = a_ij * rs_i * cs_j (applyScaling), so external is the
    // internal entry divided by both scales. Rows added after load() carry
    // rs_i = 1 and column-scaled entries, which this same formula undoes.
    const Real rs = scaled_ ? row_scale_[row] : 1.0;
    auto rv = matrix_.row(row);
    indices.reserve(static_cast<std::size_t>(rv.size()));
    values.reserve(static_cast<std::size_t>(rv.size()));
    for (Index p = 0; p < rv.size(); ++p) {
        const Index j = rv.indices[p];
        const Real cs = scaled_ ? col_scale_[j] : 1.0;
        indices.push_back(j);
        values.push_back(rv.values[p] / (rs * cs));
    }

    lower = (row_lower_[row] == -kInf) ? -kInf : row_lower_[row] / rs;
    upper = (row_upper_[row] == kInf) ? kInf : row_upper_[row] / rs;
}

}  // namespace mipx
