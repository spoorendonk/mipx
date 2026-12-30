// Parts of this file are translated from HiGHS; the rest is mipx's own. The
// version they were first translated from was not recorded; they follow
// HiGHS 1.16, with the deviations named below. The translated parts, both in
// DualSimplexSolver::solveFromCurrentBasis:
//
// - the Harris ratio test with bound flipping: HEkkDualRow::chooseFinal,
//   chooseFinalWorkGroupQuad and chooseFinalLargeAlpha in
//   highs/simplex/HEkkDualRow.cpp. The candidate filter (choosePossible's
//   place: a fixed pivot tolerance, a relative-pivot filter,
//   repair candidates), the tie-break by index instead of a random order and
//   the Harris step's clamp at 0 are mipx's own;
// - the cost perturbation against dual degeneracy: HEkk::initialiseCost in
//   highs/simplex/HEkk.cpp. mipx draws its own random numbers, makes the
//   logicals' jitter opt-in (put on the rows' structurals, #428), and does
//   not perturb when every cost is zero, where HiGHS perturbs as if the
//   largest cost were 1.
//
// HiGHS's licence:
//
// MIT License
//
// Copyright (c) 2026 HiGHS
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "mipx/dual_simplex.h"

#include "../simd.h"
#include "mipx/sparse_work_vector.h"
#include "nonbasic_row_matrix.h"
#include "row_price_kernel.h"
#include "triangular_crash.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MIPX_HAS_TBB
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>
#include <tbb/task_arena.h>
#endif

namespace mipx {

namespace {

Status stoppedStatus(const Deadline& deadline) {
    return deadline.remainingSeconds() == 0.0 ? Status::TimeLimit : Status::IterLimit;
}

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

// A dual ratio test candidate. The fused scan leaves the gap to the large-step
// prefilter, the first to read it.
struct BfrtCand {
    Real tight;  // move * rc: the dual slack
    Real value;  // |alpha|
    Real gap;    // ub - lb, kInf if no finite opposite bound
    Index var;
};

// What the fused candidate scan (DualSimplexOptions::fused_chuzc) reads off
// the candidates beside collecting them.
struct RatioScan {
    Real harris = kInf;  // min (tight + Td) / value, in the scan's order
    bool finite = true;
    bool dual_infeasible = false;
    Int rejected = 0;
    Index count = 0;   // the candidates seen, stored or not
    Index stored = 0;  // those in the buffer
};

struct RatioScanRule {
    Real sigma;  // +1 or -1
    Real pivot_tol;
    Real dual_tol;
    bool check_rel_pivot;
    Real min_rel_pivot;
    Real max_norm;  // the largest column norm
    // Store every candidate, not only those the prefilter's first pass can
    // take.
    bool keep_all;
};

constexpr Index kRatioScanBlock = 32;

// The scan over one block of row entries, in order (#838); `norm` is indexed by
// variable, the rest by slot. Most blocks only count and store their
// candidates: the first loop is branch-free, so it vectorizes, and tells
// whether any candidate changes what else `scan` holds or may need the
// relative-pivot division. Only then does the last loop take the block's
// candidates one at a time. The Harris bound only falls, so a candidate that
// does not lower the block's starting bound does not lower a later one either.
//
// The prefilter's first pass takes tight <= value * (10 theta_h + 1e-7) for the
// final bound theta_h. A candidate past a looser multiple of the bound so far
// is past that too, so it is counted but not stored.
void scanRatioBlock(const RatioScanRule& rule, const Index* var, const Real* alpha, const Real* rc,
                    const Real* norm, const BasisStatus* status, RatioScan& scan, BfrtCand* out) {
    constexpr int kCandidate = 1;
    constexpr int kOdd = 2;
    constexpr int kKeep = 4;
    constexpr Real kMax = std::numeric_limits<Real>::max();
    const auto storeLimit = [&rule](Real harris) {
        return rule.keep_all ? kInf : 11.0 * std::max(harris, 0.0) + 2e-7;
    };
    const Real sigma = rule.sigma;
    const Real ptol = rule.pivot_tol;
    const Real dtol = rule.dual_tol;
    // fl(|alpha|) >= fl(2 t c) gives fl(|alpha| / c) >= t for the
    // relative-pivot threshold t, as |alpha| >= 2 t c (1 - u) > t c, so only
    // below it does the test need the division. Eligibility keeps
    // |alpha| >= kPivotTol (or NaN, which is odd below), far above where an
    // underflow of 2 t c could matter.
    const Real rel_skip = rule.check_rel_pivot ? 2.0 * rule.min_rel_pivot : 0.0;
    // The first loop tests against the largest norm, so that it need not read
    // them.
    const Real rel_floor = rel_skip * rule.max_norm;
    const Real harris = scan.harris;
    const Real limit = storeLimit(harris);
    std::array<int, kRatioScanBlock> flags;
    int any = 0;
    int eligible = 0;
    for (Index j = 0; j < kRatioScanBlock; ++j) {
        const Real value = std::abs(alpha[j]);
        const Real dir = sigma * alpha[j];
        // An eligible candidate moves up (+1) exactly when dir < 0, at
        // either bound or free, so the status is not needed for the sign.
        const Real tight = dir < 0.0 ? rc[j] : -rc[j];
        const BasisStatus st = status[j];
        // A free column passes on !(|alpha| < tol), so a NaN alpha does too.
        const int e =
            (static_cast<int>(st == BasisStatus::AtLower) & static_cast<int>(dir < -ptol)) |
            (static_cast<int>(st == BasisStatus::AtUpper) & static_cast<int>(dir > ptol)) |
            (static_cast<int>(st == BasisStatus::Free) & static_cast<int>(!(value < ptol)));
        const int odd = static_cast<int>(!(value >= rel_floor)) | static_cast<int>(tight < -dtol) |
                        static_cast<int>(!(std::abs(tight) <= kMax)) |
                        static_cast<int>(!(value <= kMax)) |
                        static_cast<int>(tight + dtol < value * harris);
        const int keep = static_cast<int>(value * limit >= tight);
        const int flag = -e & (kCandidate | (odd * kOdd) | (keep * kKeep));
        flags[static_cast<std::size_t>(j)] = flag;
        any |= flag;
        eligible += e;
    }
    if ((any & kOdd) == 0) {
        scan.count += eligible;
        if ((any & kKeep) != 0) {
            std::uint32_t kept = 0;
            for (Index j = 0; j < kRatioScanBlock; ++j) {
                kept |=
                    static_cast<std::uint32_t>((flags[static_cast<std::size_t>(j)] & kKeep) != 0)
                    << j;
            }
            BfrtCand* to = out + scan.stored;
            scan.stored += static_cast<Index>(std::popcount(kept));
            for (; kept != 0; kept &= kept - 1) {
                const int j = std::countr_zero(kept);
                *to++ = {sigma * alpha[j] < 0.0 ? rc[j] : -rc[j], std::abs(alpha[j]), kInf, var[j]};
            }
        }
        return;
    }
    for (Index j = 0; j < kRatioScanBlock; ++j) {
        if (flags[static_cast<std::size_t>(j)] == 0) {
            continue;
        }
        const Real value = std::abs(alpha[j]);
        if (rule.check_rel_pivot && !(value >= rel_skip * norm[var[j]]) &&
            value / norm[var[j]] < rule.min_rel_pivot) {
            ++scan.rejected;
            continue;
        }
        const Real tight = sigma * alpha[j] < 0.0 ? rc[j] : -rc[j];
        scan.dual_infeasible |= tight < -dtol && std::isfinite(tight);
        scan.finite &= std::isfinite(tight) && std::isfinite(value);
        if (tight + dtol < value * scan.harris) {
            scan.harris = (tight + dtol) / value;
        }
        ++scan.count;
        if (rule.keep_all || value * storeLimit(scan.harris) >= tight) {
            out[scan.stored++] = {tight, value, kInf, var[j]};
        }
    }
}

// rc[k] -= step * row[k] for the entries of row[0..n) above tol. A row with
// entries on basic columns, whose reduced costs stay 0, comes with the variables'
// nonbasic positions, negative for those; null says it has none.
// GCC vectorizes both loops, but only with rc[k] read once: a read in each arm
// of the condition it takes for an alias of the store (#932).
void subtractRowStep(Real* rc, const Real* row, const Index* nonbasic_pos, Real step, Real tol,
                     Index n) {
    if (nonbasic_pos == nullptr) {
        for (Index k = 0; k < n; ++k) {
            const Real d = rc[k];
            const Real alpha = row[k];
            rc[k] = std::abs(alpha) > tol ? d - step * alpha : d;
        }
        return;
    }
    for (Index k = 0; k < n; ++k) {
        const Real d = rc[k];
        const Real alpha = row[k];
        const bool moves =
            (static_cast<int>(std::abs(alpha) > tol) & static_cast<int>(nonbasic_pos[k] >= 0)) != 0;
        rc[k] = moves ? d - step * alpha : d;
    }
}

inline void axpyInPlace(std::span<Real> dst, std::span<const Real> src, Real alpha,
                        const DualSimplexOptions& options) {
    assert(dst.size() == src.size());
    (void)options;
    if constexpr (simd::kDenseReal4) {
        if (options.enable_simd_kernels && options.simd_min_length > 0 &&
            static_cast<Index>(dst.size()) >= options.simd_min_length) {
            simd::axpy<simd::NativeReal4>(dst.data(), src.data(), alpha, dst.size());
            return;
        }
    }
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i] += alpha * src[i];
    }
}

// The counter of a refactorization the loop schedules (#517): the LU's own
// reason, or, when it has none, the degenerate-stall rule.
Int DualSimplexSolver::RefactorStats::* refactorTrigger(SparseLU::RefactorReason reason) {
    using Reason = SparseLU::RefactorReason;
    using Stats = DualSimplexSolver::RefactorStats;
    switch (reason) {
        case Reason::UpdateLimit:
            return &Stats::update_limit;
        case Reason::UpdateCost:
            return &Stats::update_cost;
        case Reason::UpdateWork:
            return &Stats::update_work;
        case Reason::Growth:
            return &Stats::growth;
        case Reason::Unstable:
            return &Stats::ft_unstable;
        case Reason::None:
            break;
    }
    return &Stats::degenerate_stall;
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
    bound_perturb_outward_ = false;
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

void DualSimplexSolver::unscaleResults() {
    if (!scaled_) {
        return;
    }

    // Unscale primal values: x_j = col_scale_j * x'_j for structural, row_scale_i * s'_i for slack.
    for (Index j = 0; j < num_cols_; ++j) {
        primal_[j] *= col_scale_[j];
    }
    for (Index i = 0; i < num_rows_; ++i) {
        primal_[num_cols_ + i] /= row_scale_[i];
    }

    // Unscale duals: y'_i was computed for scaled problem. Original y_i = y'_i * row_scale_i.
    for (Index i = 0; i < num_rows_; ++i) {
        dual_[i] *= row_scale_[i];
    }

    // Unscale reduced costs for structural vars.
    for (Index j = 0; j < num_cols_; ++j) {
        reduced_cost_[j] /= col_scale_[j];
    }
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
    // Charge: each variable, the dot product of each nonbasic structural
    // column, and the rows.
    std::uint64_t visited =
        static_cast<std::uint64_t>(numVars()) + 2 * static_cast<std::uint64_t>(num_rows_);
    for (Index i = 0; i < num_rows_; ++i) {
        cb[i] = varCost(basis_[i]);
    }

    // BTRAN: y = B^{-T} * c_B
    lu_.btran(cb);
    dual_ = cb;

    // Reduced costs.
    for (Index k = 0; k < numVars(); ++k) {
        if (var_status_[k] == BasisStatus::Basic) {
            reduced_cost_[k] = 0.0;
        } else if (k < num_cols_) {
            // Structural: rc = c_k - y^T * A_col_k.
            Real rc = obj_[k];
            auto cv = matrix_.col(k);
            visited += static_cast<std::uint64_t>(cv.size());
            for (Index p = 0; p < cv.size(); ++p) {
                rc -= dual_[cv.indices[p]] * cv.values[p];
            }
            reduced_cost_[k] = rc;
        } else {
            // Slack (n+i): rc = 0 - y^T * (-e_i) = y_i.
            reduced_cost_[k] = dual_[k - num_cols_];
        }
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

bool DualSimplexSolver::warmBasisNeedsBoxPhase1(const Deadline& deadline) {
    // The factors a solve leaves describe its basis_, and an edit that
    // changes the basis matrix (addRows, setBasis) drops them; addCols keeps
    // them, as the basic columns are unchanged.
    // Otherwise it factorizes, counted as a start; the pass then counts its
    // own start too.
    lapWork(ActualWorkStats::Other);
    if (!factors_available_ || lu_.dimension() != num_rows_) {
        try {
            const bool factored =
                buildBasisMatrixSource(deadline) && refactorize(deadline, &RefactorStats::start);
            lapWork(ActualWorkStats::Rebuild);
            if (!factored) {
                return false;
            }
        } catch (const std::runtime_error&) {
            // A singular basis: the main pass's own factorization repairs it.
            lapWork(ActualWorkStats::Rebuild);
            factors_available_ = false;
            return false;
        }
    }
    std::vector<Real> y(static_cast<std::size_t>(num_rows_), 0.0);
    for (Index i = 0; i < num_rows_; ++i) {
        y[static_cast<std::size_t>(i)] = varCost(basis_[i]);
    }
    lu_.btran(y);
    // Charge: as computeDuals, each variable, the rows and the nonbasic
    // structurals' columns priced.
    std::uint64_t visited =
        static_cast<std::uint64_t>(numVars()) + 2 * static_cast<std::uint64_t>(num_rows_);
    bool needs = false;
    for (Index k : nonbasic_) {
        Real d = 0.0;
        if (k < num_cols_) {
            d = obj_[k];
            const auto cv = matrix_.col(k);
            visited += static_cast<std::uint64_t>(cv.size());
            for (Index p = 0; p < cv.size(); ++p) {
                d -= y[static_cast<std::size_t>(cv.indices[p])] * cv.values[p];
            }
        } else {
            d = y[static_cast<std::size_t>(k - num_cols_)];
        }
        const bool has_lower = varLower(k) != -kInf;
        const bool has_upper = varUpper(k) != kInf;
        if ((!has_upper && d < -kDualTol) || (!has_lower && d > kDualTol)) {
            needs = true;
            break;
        }
    }
    chargeWork(ActualWorkStats::Rebuild, visited);
    lapWork(ActualWorkStats::Rebuild);
    return needs;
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
    if (warm) {
        if (!warmBasisNeedsBoxPhase1(deadline)) {
            return solveFromCurrentBasis(deadline);
        }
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
        // The check left the factors of this basis.
        computeDuals();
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
    res.work_units += box.work_units;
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
    // the verdict in the model's units and, when it does not hold, give it
    // to a cold start, which takes another path, within what is left of the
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
    // misses, and an Infeasible, still get the check and the cold start.
    if (!warm ||
        (options_.warm_verdict_as_cold && res.status == Status::Optimal && primalHoldsUnscaled())) {
        return cleanUpUnscaled(res, deadline, CleanupCheck::Unchecked);
    }
    if (res.status == Status::Optimal) {
        const auto optimality = checkUnscaledOptimality();
        if (optimality == UnscaledOptimality::Holds) {
            return cleanUpUnscaled(res, deadline, CleanupCheck::Checked);
        }
        if (scaled_ && has_basis_ && optimality == UnscaledOptimality::ReachOnly &&
            primalHoldsUnscaled()) {
            basis_start_stats_.reach_only_cleanup = true;
            const LpResult clean = cleanUpUnscaled(res, deadline, CleanupCheck::ReachOnly);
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
// cost a needless cold re-solve, never a wrong verdict (#282, measured on the
// LP audits): a row missed by 1e-6 to 1e-5 of its terms, which is the scaled
// feasibility tolerance read in model units; and a gap made of a d_j far under
// any tolerance on a basic column far from its finite bound, which the
// Lagrangian bound counts as d_j (x_j - bound_j). Loosening kUnscaledRelTol
// would let more ill-conditioned optima through, so it stays.
DualSimplexSolver::UnscaledOptimality DualSimplexSolver::checkUnscaledOptimality() const {
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    const std::vector<Real> x = getPrimalValues();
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
        Real act = 0.0;
        Real mag = 1.0;
        const auto rv = matrix_.row(i);
        for (Index k = 0; k < rv.size(); ++k) {
            const Index j = rv.indices[k];
            const Real a = rv.values[k] / (rs * (scaled_ ? col_scale_[j] : 1.0));
            const Real t = a * x[uz(j)];
            act += t;
            mag = std::max(mag, std::abs(t));
            row_max[uz(i)] = std::max(row_max[uz(i)], std::abs(a));
            d[uz(j)] -= a * yi;
            d_mag[uz(j)] = std::max(d_mag[uz(j)], std::abs(a * yi));
        }
        if (std::isfinite(lo)) {
            mag = std::max(mag, std::abs(lo));
        }
        if (std::isfinite(up)) {
            mag = std::max(mag, std::abs(up));
        }
        if (act < lo - kUnscaledRelTol * mag || act > up + kUnscaledRelTol * mag) {
            return UnscaledOptimality::Failed;
        }
        const Real side = yi > 0.0 ? lo : up;
        if (yi != 0.0 && std::isfinite(side)) {
            const Real slack = std::abs(act - side);
            const Real row_tol = kUnscaledRelTol * mag;
            const Real comp_tol = 10.0 * std::abs(yi) * row_tol +
                                  kUnscaledRelTol * std::max(1.0, std::abs(yi * side));
            if (std::abs(yi) * slack > comp_tol) {
                return UnscaledOptimality::Failed;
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
    bool reach_only = false;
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
                return UnscaledOptimality::Failed;
            }
            reach_only |= canPriceReach(num_cols_ + i, yi) && std::abs(yi) > kResolvableRelTol &&
                          effect > kResolvableRelTol * dual_scale;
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
                return UnscaledOptimality::Failed;
            }
            reach_only |= canPriceReach(j, dj) && std::abs(dj) > kResolvableRelTol * mag;
        }
    }
    if (!(std::abs(primal_obj - dual_obj) <= kUnscaledRelTol * gap_mag + row_allow)) {
        return UnscaledOptimality::Failed;
    }
    return reach_only ? UnscaledOptimality::ReachOnly : UnscaledOptimality::Holds;
}

// The point read back in the model's units: every row within kUnscaledRelTol
// of its sides, relative to its terms and sides (checkUnscaledOptimality()'s row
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
    const auto uz = [](Index k) { return static_cast<std::size_t>(k); };
    const std::vector<Real> x = getPrimalValues();
    std::vector<Real> reach(tight ? 0 : uz(num_cols_), kInf);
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
        if (tight) {
            // Each side by its own size: a ranged row [0, 1e8] resolves 1e-6
            // at 0. An infinite side gets an infinite allowance.
            const auto side_tol = [&](Real side) {
                return std::max(kUnscaledAbsTol, kResolvableRelTol * std::max(mag, std::abs(side)));
            };
            if (act < lo - side_tol(lo) || act > up + side_tol(up)) {
                return false;
            }
            continue;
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
        if (tight) {
            const auto side_tol = [&](Real side) {
                return std::max(kUnscaledAbsTol, kResolvableRelTol * std::abs(side));
            };
            if (xj < lo - side_tol(lo) || xj > up + side_tol(up)) {
                return false;
            }
            continue;
        }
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

// An Optimal the model's units refute is re-solved on the unscaled model from
// its basis, the way HiGHS cleans up an optimum that holds only scaled: in the
// model's units kPrimalTol and kDualTol are what the rows, bounds and
// multipliers are held to, and the basis is the scaled optimum's, so the
// clean-up starts close. Refuted means a point that misses
// (primalHoldsUnscaled(), #307), a point that holds but misses a row or bound
// absolutely (primalHoldsUnscaled(true), #304; it counts as one that holds
// below), or, on a point that holds, multipliers of the
// wrong sign or a duality gap (checkUnscaledOptimality(), #306): the scaled dual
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
// warm verdict. ReachOnly starts from a warm point that holds but has no
// verified verdict. Restore that point and report failure unless the clean-up
// verifies an optimum or a ray.
//
// On default, with no option to turn it off (#313): it fires only on a
// verdict the model's units refute.
LpResult DualSimplexSolver::cleanUpUnscaled(LpResult res, const Deadline& deadline,
                                            CleanupCheck check) {
    if (!scaled_ || !has_basis_) {
        return res;
    }
    const bool reach_only = check == CleanupCheck::ReachOnly;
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
        tight_held = primalHoldsUnscaled(true);
        primal_held = tight_held || (!reach_only && primalHoldsUnscaled());
        if (primal_held && !reach_only &&
            (checked || checkUnscaledOptimality() == UnscaledOptimality::Holds)) {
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
    const bool keep = !reach_only && (primal_held || res.status == Status::Infeasible);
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
    // The reach-only caller has checked the warm point. Always snapshot it
    // before an unscaled solve can overwrite the point or its basis.
    if (reach_only || primal_held) {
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
        reach_cleanup_pass_ = reach_only || (primal_held && !tight_only);
        const ReachPass reach_pass{reach_cleanup_pass_};
        // It repairs a verdict, so it runs to one: no cutoff (#889).
        struct CutoffOff {
            std::optional<Real>& cutoff;
            std::optional<Real> saved;
            ~CutoffOff() { cutoff = saved; }
        } cutoff_off{objective_cutoff_, std::exchange(objective_cutoff_, std::nullopt)};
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
    if (reach_only && clean.status == Status::Optimal && has_basis_) {
        for (Index k : nonbasic_) {
            reconcileNonbasicStatus(k);
        }
        verified_optimal =
            primalHoldsUnscaled() && checkUnscaledOptimality() == UnscaledOptimality::Holds;
        clean.objective = getObjective();
    }
    if (reach_only && proved_infeasible) {
        proved_infeasible = dualRayMeetsContract();
    }
    const bool valid_ray = proved_infeasible || unbounded_holds;
    // A certified optimum refuted only absolutely is traded only for a point
    // that holds absolutely, with multipliers that hold (#304): the unscaled
    // factors can read an ill-conditioned basis's point worse.
    const bool restore =
        scaled_point && !valid_ray &&
        (reach_only ? !verified_optimal
                    : clean.status != Status::Optimal || !primalHoldsUnscaled() ||
                          (tight_only && (!primalHoldsUnscaled(true) ||
                                          checkUnscaledOptimality() != UnscaledOptimality::Holds)));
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
    if (reach_only && !verified_optimal && !valid_ray) {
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
    dual_ray_.clear();
    primal_ray_.clear();
    if (!loaded_) {
        return {Status::Error, 0.0, 0};
    }
    iterations_ = 0;
    // returnToBasis()'s factors (#890) are those of [A | -I] as it is.
    const bool returned_start = std::exchange(kept_start_, false) && has_basis_ &&
                                factors_available_ && lu_.dimension() == num_rows_;
    // The last solve's factors are too, if nothing changed the basis (#935).
    const bool in_memory_start =
        std::exchange(may_keep_factors_, false) && !returned_start && factorsFitModel();
    const bool kept_start = returned_start || in_memory_start;
    // Rebuild augmented matrix as [A | -I] for correct basis representation.
    if (kept_start ? deadline.passed() : !buildBasisMatrixSource(deadline)) {
        if (!has_basis_) {
            dropBasis();
        }
        factors_available_ = false;
        has_basis_ = false;
        dse_weights_valid_ = false;
        status_ = stoppedStatus(deadline);
        return {status_, getObjective(), iterations_};
    }

    // A warm basis may have been assembled by any route -- setBasis, repeated
    // setColBounds calls, or an earlier solve on this object whose bounds have
    // since moved. Bring every nonbasic status back in line with the current
    // bounds before iterating.
    if (has_basis_ && static_cast<Index>(var_status_.size()) == numVars()) {
        for (Index k : nonbasic_) {
            reconcileNonbasicStatus(k);
        }
    }

    // Reset iteration counter and verdict for this solve call: every exit
    // below sets a status, and one that hits the iteration limit must not
    // report the previous solve's Optimal or Infeasible (#222).
    status_ = Status::Error;
    solve_start_ = SolveClock::now();
    bound_perturb_active_ = false;
    bound_perturb_outward_ = false;
    bound_perturb_activations_ = 0;
    bound_perturb_level_ = 0;
    lower_bound_perturb_.clear();
    upper_bound_perturb_.clear();
    // Adaptive Harris (#159) numerical-incident tracking.
    bfrt_high_flip_iters_ = 0;
    adaptive_harris_stats_ = AdaptiveHarrisStats{};
    // Hyper-sparse row-price (#131) density history; solve() resets the
    // path counters once per call.
    row_price_stats_.ema_alpha_density = 0.0;

    // Snapshot work at start of solve to compute delta.
    double work_at_start = work_.units();

    auto rowViolation = [&](Real activity, Real lower, Real upper) -> Real {
        if (activity < lower - kPrimalTol) {
            return lower - activity;
        }
        if (activity > upper + kPrimalTol) {
            return activity - upper;
        }
        return 0.0;
    };

    auto runStructuralCrash = [&]() {
        if (!options_.enable_structural_crash || options_.structural_crash_max_swaps <= 0) {
            return;
        }
        struct StructuralCand {
            Index col = -1;
            Index row = -1;
            Real score = 0.0;
        };
        std::vector<StructuralCand> candidates;
        candidates.reserve(static_cast<std::size_t>(num_cols_));
        for (Index j = 0; j < num_cols_; ++j) {
            if (nonbasic_pos_[j] < 0) {
                continue;
            }
            auto cv = matrix_.col(j);
            if (cv.size() <= 0) {
                continue;
            }

            Real sum_abs = 0.0;
            Real best_abs = 0.0;
            Index best_row = -1;
            for (Index p = 0; p < cv.size(); ++p) {
                const Real abs_val = std::abs(cv.values[p]);
                sum_abs += abs_val;
                if (abs_val > best_abs) {
                    best_abs = abs_val;
                    best_row = cv.indices[p];
                }
            }
            if (best_row < 0 || best_abs < options_.structural_crash_min_pivot) {
                continue;
            }
            if (basis_[best_row] < num_cols_) {
                continue;  // keep already-structural rows untouched
            }

            const Real off_abs = sum_abs - best_abs;
            // Prefer near-singleton columns to preserve a stable crash basis.
            if (off_abs > best_abs) {
                continue;
            }

            const Real score = best_abs / (1.0 + off_abs);
            candidates.push_back({j, best_row, score});
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const StructuralCand& a, const StructuralCand& b) {
                      if (a.score != b.score) {
                          return a.score > b.score;
                      }
                      if (a.row != b.row) {
                          return a.row < b.row;
                      }
                      return a.col < b.col;
                  });

        std::vector<uint8_t> used_row(static_cast<std::size_t>(num_rows_), 0);
        Int swaps = 0;
        for (const auto& cand : candidates) {
            if (swaps >= options_.structural_crash_max_swaps) {
                break;
            }
            if (used_row[cand.row] != 0) {
                continue;
            }
            if (nonbasic_pos_[cand.col] < 0) {
                continue;
            }

            const Index leaving = basis_[cand.row];
            if (leaving < num_cols_) {
                continue;  // conservative: only swap out slacks
            }

            const Index nb_pos = nonbasic_pos_[cand.col];
            if (nb_pos < 0) {
                continue;
            }

            basis_[cand.row] = cand.col;
            basis_pos_[cand.col] = cand.row;
            basis_pos_[leaving] = -1;
            var_status_[cand.col] = BasisStatus::Basic;

            const Real lb = varLower(leaving);
            const Real ub = varUpper(leaving);
            if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                var_status_[leaving] = BasisStatus::Fixed;
                primal_[leaving] = lb;
            } else if (lb != -kInf) {
                var_status_[leaving] = BasisStatus::AtLower;
                primal_[leaving] = lb;
            } else if (ub != kInf) {
                var_status_[leaving] = BasisStatus::AtUpper;
                primal_[leaving] = ub;
            } else {
                var_status_[leaving] = BasisStatus::Free;
                primal_[leaving] = 0.0;
            }

            nonbasic_[nb_pos] = leaving;
            nonbasic_pos_[leaving] = nb_pos;
            nonbasic_pos_[cand.col] = -1;
            used_row[cand.row] = 1;
            ++swaps;
        }
    };

    auto runIdiotCrash = [&]() {
        if (!options_.enable_idiot_crash || options_.idiot_crash_passes <= 0) {
            return;
        }

        std::vector<Real> row_activity(num_rows_, 0.0);
        for (Index j = 0; j < num_cols_; ++j) {
            Real xj = primal_[j];
            if (std::abs(xj) <= kZeroTol) {
                continue;
            }
            auto cv = matrix_.col(j);
            for (Index p = 0; p < cv.size(); ++p) {
                row_activity[cv.indices[p]] += cv.values[p] * xj;
            }
        }

        Int flips = 0;
        for (Index pass = 0; pass < options_.idiot_crash_passes; ++pass) {
            bool changed = false;
            for (Index j = 0; j < num_cols_; ++j) {
                if (nonbasic_pos_[j] < 0) {
                    continue;
                }
                BasisStatus st = var_status_[j];
                if (st != BasisStatus::AtLower && st != BasisStatus::AtUpper) {
                    continue;
                }

                Real lb = col_lower_[j];
                Real ub = col_upper_[j];
                if (lb == -kInf || ub == kInf) {
                    continue;
                }
                if (std::abs(ub - lb) <= kZeroTol) {
                    continue;
                }

                Real old_x = primal_[j];
                Real new_x = (st == BasisStatus::AtLower) ? ub : lb;
                Real delta = new_x - old_x;
                if (std::abs(delta) <= kZeroTol) {
                    continue;
                }

                auto cv = matrix_.col(j);
                Real gain = 0.0;
                for (Index p = 0; p < cv.size(); ++p) {
                    Index i = cv.indices[p];
                    Real old_act = row_activity[i];
                    Real new_act = old_act + cv.values[p] * delta;
                    gain += rowViolation(old_act, row_lower_[i], row_upper_[i]) -
                            rowViolation(new_act, row_lower_[i], row_upper_[i]);
                }

                if (gain <= options_.idiot_crash_min_gain) {
                    continue;
                }

                primal_[j] = new_x;
                var_status_[j] =
                    (st == BasisStatus::AtLower) ? BasisStatus::AtUpper : BasisStatus::AtLower;
                for (Index p = 0; p < cv.size(); ++p) {
                    row_activity[cv.indices[p]] += cv.values[p] * delta;
                }
                changed = true;
                ++flips;
                if (options_.idiot_crash_max_flips > 0 && flips >= options_.idiot_crash_max_flips) {
                    break;
                }
            }

            if (!changed ||
                (options_.idiot_crash_max_flips > 0 && flips >= options_.idiot_crash_max_flips)) {
                break;
            }
        }
    };

    auto setupCrashBasis = [&]() {
        setupInitialBasis();
        runStructuralCrash();
        runIdiotCrash();
    };

    const bool triangular_crash =
        options_.triangular_crash != TriangularCrash::Off &&
        !(options_.enable_structural_crash && options_.structural_crash_max_swaps > 0) &&
        !(options_.enable_idiot_crash && options_.idiot_crash_passes > 0);
    // From the slack basis setupInitialBasis leaves, at the costs as they are
    // now (perturbed, say); the caller factorizes. True if the basis moved.
    auto runTriangularCrash = [&]() {
        if (!triangular_crash) {
            return false;
        }
        const detail::TriangularCrashLp lp{matrix_,    obj_,       col_lower_,
                                           col_upper_, row_lower_, row_upper_};
        const auto dualInfeasible = [&](Index k, Real d) {
            return (d < -kDualTol && varUpper(k) == kInf) || (d > kDualTol && varLower(k) == -kInf);
        };
        const auto crash = detail::triangularCrash(
            lp, std::span<const Real>(primal_).first(static_cast<std::size_t>(num_cols_)),
            options_.triangular_crash, {kPrimalTol, kDualTol, options_.triangular_crash_min_pivot});
        // Charge: the entries visited, and the columns below.
        chargeWork(ActualWorkStats::Other, crash.visited + static_cast<std::uint64_t>(num_cols_));
        auto& stats = basis_start_stats_;
        stats.crash_set_rows += crash.set_rows;
        stats.crash_infeasible_rows += crash.infeasible_rows;
        stats.crash_blocked_rows += crash.blocked_rows;
        stats.crash_pivots += static_cast<Int>(crash.pivots.size());
        stats.crash_slack_dual_infeasible = 0;
        stats.crash_dual_infeasible = 0;
        for (Index j = 0; j < num_cols_; ++j) {
            stats.crash_slack_dual_infeasible += dualInfeasible(j, obj_[j]) ? 1 : 0;
            stats.crash_dual_infeasible += dualInfeasible(j, crash.reduced_cost[j]) ? 1 : 0;
            if (var_status_[j] == BasisStatus::AtLower || var_status_[j] == BasisStatus::AtUpper) {
                const bool upper = crash.col_at_upper[j] != 0;
                var_status_[j] = upper ? BasisStatus::AtUpper : BasisStatus::AtLower;
                primal_[j] = upper ? col_upper_[j] : col_lower_[j];
            }
        }
        for (const auto& pivot : crash.pivots) {
            const Index leaving = basis_[pivot.row];
            const Index pos = nonbasic_pos_[pivot.col];
            basis_[pivot.row] = pivot.col;
            basis_pos_[pivot.col] = pivot.row;
            basis_pos_[leaving] = -1;
            nonbasic_[pos] = leaving;
            nonbasic_pos_[leaving] = pos;
            nonbasic_pos_[pivot.col] = -1;
            var_status_[pivot.col] = BasisStatus::Basic;
            const Real lo = varLower(leaving);
            const Real up = varUpper(leaving);
            if (lo != -kInf && up != kInf && std::abs(up - lo) < kZeroTol) {
                var_status_[leaving] = BasisStatus::Fixed;
            } else {
                var_status_[leaving] = pivot.at_upper ? BasisStatus::AtUpper : BasisStatus::AtLower;
            }
            primal_[leaving] = pivot.at_upper ? up : lo;
        }
        return !crash.pivots.empty();
    };

    // Size LU update budget by default from basis dimension to reduce costly
    // full reinversions and update-drift stalls.
    Real lu_work_ratio = options_.lu_work_refactor_ratio;
    if (lu_work_ratio < 0.0) {
        // Measured under the Forrest-Tomlin update only (#839): with the 5000
        // cap below, 0.935 times the 300 window's cycles on a Netlib panel,
        // where its worst LP beat 8's and 16's. Faster on pds-100 and
        // snp-02-004-104, perhaps slightly slower on sing44.
        lu_work_ratio = options_.lu_forrest_tomlin ? 4.0 : 0.0;
    }
    Int lu_update_limit = options_.lu_update_limit;
    if (lu_update_limit <= 0) {
        // Product form: narrower bases benefit from earlier reinversion,
        // while larger ones still prefer a deeper eta chain. The
        // Forrest-Tomlin update grows by a spike and a row eta, not a whole
        // column, so it takes a longer window, ended early by the LU's cost
        // trigger. A 300 window with that trigger beat the 75/150 auto by
        // 1% (greenbea), 33% (pilot) and 21% (pilot87), and a 500 one with
        // it by 2-10% less (#544). Large LPs ran into that 300 nearly every
        // time, so where the work trigger ends the window the count is only
        // HiGHS's backstop (#839).
        if (options_.lu_forrest_tomlin) {
            lu_update_limit = lu_work_ratio > 0.0 ? 5000 : 300;
        } else {
            lu_update_limit = (num_rows_ < 2000) ? 75 : 150;
        }
    }
    lu_.setMaxUpdates(lu_update_limit);
    lu_.setForrestTomlin(options_.lu_forrest_tomlin);
    Real lu_ft_drop_tol = options_.lu_ft_drop_tolerance;
    if (lu_ft_drop_tol <= 0.0) {
        lu_ft_drop_tol = 1e-12;
    }
    lu_.setFtDropTolerance(lu_ft_drop_tol);
    lu_.setDenseSwitchDensity(options_.lu_dense_switch_density);
    lu_.setSingletonPrepass(options_.lu_singleton_prepass);
    lu_.setThresholdPivotSearch(options_.lu_threshold_pivot_search);
    lu_.setLogicalFirst(options_.lu_logical_first);
    lu_.setWorkRefactorRatio(lu_work_ratio);
    lu_.setRowSingletonsFirst(options_.lu_row_singletons_first);
    lu_.setLTransposeByRow(options_.lu_ltranspose_by_row);
    lu_.setSolveDropTolerance(options_.lu_solve_drop_tolerance);
    // After each factorization the loop recomputes the basic primal values
    // and the duals, each a pass over [A | -I].
    lu_.setRefactorOverheadWork(2 * static_cast<uint64_t>(augmented_.numNonzeros()));

    const bool cold_start = !has_basis_;
    if (cold_start) {
        basis_start_stats_.cold_start = true;
        // Cold start: set up crash basis (all-slack + optional crash passes).
        setupCrashBasis();
    }
    // Warm-start: primals are already in internal (scaled) coordinates.
    // No re-scaling needed — we keep primals in internal coords at all times.

    // Columns the primal path's ray guard priced out (#241, #319) stay out of
    // pricing until the basis changes: guard_priced[k] == basis_epoch. Their
    // reduced costs are kept as priced, not zeroed, so the reported ones stay
    // c - A^T y of the reported duals.
    Int basis_epoch = 0;
    std::vector<Int> guard_priced(static_cast<std::size_t>(numVars()), -1);
    bool guard_fired_since_duals = false;
    const auto guardPriced = [&](Index k) {
        return guard_priced[static_cast<std::size_t>(k)] == basis_epoch;
    };

    // The row whose repair pivot was rejected as numerically zero on fresh
    // factors, or -1. Cleared by the next basis change.
    Index repair_rejected_row = -1;
    // The same for an ordinary pivot (#634), after HiGHS's taboo of a bad
    // basis change: the entering columns whose pivot in row
    // pivot_taboo_row, read by column from fresh factors, was numerically
    // zero, though the pivot row (BTRAN, then the row of B^-1 N) offered it
    // above kPivotTol. Fresh factors give the same row and column again, so
    // without the taboo the ratio test picked the same column, the pivot was
    // rejected and the basis refactorized, forever (scsd8 from a
    // perturbed-dual basis: a row entry of -2.4e-7, round-off of large terms,
    // against an exact zero by column). The ratio test skips them for that
    // row, with its leaving variable, while the basis epoch they were
    // rejected at lasts.
    Index pivot_taboo_row = -1;
    Index pivot_taboo_leaving = -1;
    Int pivot_taboo_epoch = -1;
    std::vector<Index> pivot_taboo_vars;
    const auto pivotTabooApplies = [&](Index row) {
        return row == pivot_taboo_row && pivot_taboo_epoch == basis_epoch &&
               basis_[row] == pivot_taboo_leaving;
    };
    const auto isPivotTaboo = [&](Index k) {
        return std::find(pivot_taboo_vars.begin(), pivot_taboo_vars.end(), k) !=
               pivot_taboo_vars.end();
    };
    // The basic variables' effective bounds by row, each the base bound with
    // its perturbation shift applied exactly as lowerBoundFast and
    // upperBoundFast compute it. updateRowsInfeasibility and CHUZR's
    // scoreRow then read them by row instead of gathering four arrays
    // through basis_ (#558, #559).
    // A factorization (whose repair may change basis_) and a perturbation
    // change mark them stale. A stale copy is rebuilt before its next use.
    // The basis swaps update their own row.
    std::vector<Real> row_lb(static_cast<std::size_t>(num_rows_));
    std::vector<Real> row_ub(static_cast<std::size_t>(num_rows_));
    bool row_bounds_valid = false;
    // The shift arrays the copy was built with. The loop samples them once
    // per iteration, so a perturbation switched on or off mid-iteration
    // shows up as a mismatch at the next iteration.
    const Real* row_bounds_lo_shift = nullptr;
    const Real* row_bounds_up_shift = nullptr;
    // The basic values by row, row_x[i] == primal_[basis_[i]] while live, so
    // that CHUZR and the infeasibility update stream them instead of
    // gathering through basis_ (#564). The pivot column's and the flips'
    // primal updates write both. computePrimals (which bumps primal_epoch_)
    // and a factorization (whose repair may change basis_) make the copy
    // stale; it is rebuilt before its next use. The basis swaps refresh their
    // row. No other write in the loop touches a basic value.
    std::vector<Real> row_x(static_cast<std::size_t>(num_rows_));
    bool row_x_valid = false;
    std::uint64_t row_x_epoch = 0;
    // CHUZR's merit by row (#561): for each row of the infeasible set,
    // row_m[i] is viol * viol as rowMerit computes it from row_x and the
    // row bounds, the numerator of scoreRow's score, so the scan streams it
    // and the weight. Rows outside the set hold stale values. Every
    // reclassification writes the rows it classifies infeasible, and a
    // pivot column's tiny entries (moved, not reclassified) are refreshed.
    // A rebuild of row_x or of the row bounds, or a primal-phase update,
    // bumps merit_inputs_gen; CHUZR then refreshes the set's merits first.
    std::vector<Real> row_m(static_cast<std::size_t>(num_rows_));
    std::uint64_t merit_inputs_gen = 0;
    std::uint64_t row_m_gen = ~std::uint64_t{0};
    // HiGHS's backtracking basis (HEkk::putBacktrackingBasis and
    // getNonsingularInverse; singular_backtrack, #860): the basis of the last
    // factorization that succeeded, with its nonbasic values and pricing
    // weights. A basis that then factors singular goes back to it, and the LU
    // takes half the updates it had until the next factorization succeeds.
    // Without it, the crash basis below starts the pass over: on pilot87 a
    // singular basis 340 primal pivots past the optimum of the perturbed
    // costs cost 14000 more iterations.
    struct BacktrackBasis {
        bool saved = false;
        bool weights_valid = false;
        bool dse_active = false;
        std::vector<Index> basis;
        std::vector<Index> nonbasic;
        std::vector<Index> basis_pos;
        std::vector<Index> nonbasic_pos;
        std::vector<BasisStatus> var_status;
        std::vector<Real> primal;
        std::vector<Real> weights;
        std::vector<std::uint8_t> row_exact;
    } backtrack;
    bool backtrack_limit_lowered = false;
    // A pass that ends on a lowered limit leaves the LU its own limit.
    struct BacktrackLimitScope {
        SparseLU& lu;
        const bool& lowered;
        Int limit;
        ~BacktrackLimitScope() {
            if (lowered) {
                lu.setMaxUpdates(limit);
            }
        }
    } backtrack_limit_scope{lu_, backtrack_limit_lowered, lu_update_limit};
    const auto putBacktrackingBasis = [&]() {
        if (!options_.singular_backtrack) {
            return;
        }
        backtrack.saved = true;
        backtrack.weights_valid = dse_weights_valid_;
        backtrack.dse_active = dse_active_;
        backtrack.basis = basis_;
        backtrack.nonbasic = nonbasic_;
        backtrack.basis_pos = basis_pos_;
        backtrack.nonbasic_pos = nonbasic_pos_;
        backtrack.var_status = var_status_;
        backtrack.primal = primal_;
        backtrack.weights = devex_weights_;
        backtrack.row_exact = dse_row_exact_;
        // Charge: the copies. The only cost on a path that never goes
        // singular, and only the work counter (and so a work limit) sees it.
        chargeWork(ActualWorkStats::Rebuild, 5 * static_cast<std::uint64_t>(numVars()) +
                                                 3 * static_cast<std::uint64_t>(num_rows_));
        if (backtrack_limit_lowered) {
            backtrack_limit_lowered = false;
            lu_.setMaxUpdates(lu_update_limit);
        }
    };
    // Puts the saved basis back. Its nonbasics at a bound take that bound as
    // it is now (a bound perturbation may have come or gone since), the
    // others the values they had then; the callers recompute the basics and
    // the duals, as after a crash basis. Its weights come back if the
    // pricing is still the one they were kept for.
    const auto getBacktrackingBasis = [&]() {
        basis_ = backtrack.basis;
        nonbasic_ = backtrack.nonbasic;
        basis_pos_ = backtrack.basis_pos;
        nonbasic_pos_ = backtrack.nonbasic_pos;
        var_status_ = backtrack.var_status;
        for (const Index k : nonbasic_) {
            const std::size_t ks = static_cast<std::size_t>(k);
            switch (var_status_[ks]) {
                case BasisStatus::AtLower:
                case BasisStatus::Fixed:
                    primal_[ks] = varLower(k);
                    break;
                case BasisStatus::AtUpper:
                    primal_[ks] = varUpper(k);
                    break;
                default:
                    primal_[ks] = backtrack.primal[ks];
                    break;
            }
        }
        if (backtrack.dse_active == dse_active_) {
            devex_weights_ = backtrack.weights;
            dse_row_exact_ = backtrack.row_exact;
            dse_weights_valid_ = backtrack.weights_valid;
        } else {
            std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
            dse_row_exact_.clear();
            dse_weights_valid_ = false;
        }
        devex_reset_count_ = 0;
        chargeWork(ActualWorkStats::Rebuild, 5 * static_cast<std::uint64_t>(numVars()) +
                                                 3 * static_cast<std::uint64_t>(num_rows_));
    };
    const auto factorBasis = [&](Int RefactorStats::* trigger) -> bool {
        row_bounds_valid = false;
        row_x_valid = false;
        lapWork(ActualWorkStats::Other);
        // The updates the basis is past the last factorization by.
        const Int updates = factors_available_ ? lu_.numUpdates() : 0;
        try {
            if (refactorize(deadline, trigger)) {
                lapWork(ActualWorkStats::Rebuild);
                putBacktrackingBasis();
                return true;
            }
        } catch (const std::runtime_error&) {
            // HiGHS gives up on a backtrack within one update of the saved
            // basis; here the crash basis takes over. So it does for a
            // basis the updates did not make (a pass's start, a stall
            // restart), whose distance from the saved one is not `updates`.
            const bool from_updates =
                trigger != &RefactorStats::start && trigger != &RefactorStats::stall_restart;
            if (options_.singular_backtrack && backtrack.saved && from_updates && updates > 1) {
                ++basis_epoch;
                repair_rejected_row = -1;
                getBacktrackingBasis();
                try {
                    // It factored before, so it should again.
                    if (refactorize(deadline, &RefactorStats::singular_backtrack)) {
                        lapWork(ActualWorkStats::Rebuild);
                        lu_.setMaxUpdates(std::max<Int>(updates / 2, 1));
                        backtrack_limit_lowered = true;
                        return true;
                    }
                    status_ = stoppedStatus(deadline);
                    return false;
                } catch (const std::runtime_error&) {
                    backtrack.saved = false;
                }
            }
            basis_start_stats_.singular_recovery = true;
            ++basis_epoch;
            repair_rejected_row = -1;
            setupCrashBasis();
            try {
                if (refactorize(deadline, &RefactorStats::singular_recovery)) {
                    lapWork(ActualWorkStats::Rebuild);
                    putBacktrackingBasis();
                    return true;
                }
            } catch (const std::runtime_error&) {
                status_ = Status::Error;
                return false;
            }
        }
        status_ = stoppedStatus(deadline);
        return false;
    };

    // Barrier crossover can request lower fill for its warm start. Later
    // simplex refactorizations use the usual pivot search.
    basis_start_stats_.kept_factors |= returned_start;
    basis_start_stats_.factors_in_memory |= in_memory_start;
    const bool start_factored = kept_start || factorBasis(&RefactorStats::start);
    if (kept_start) {
        putBacktrackingBasis();
    }
    lu_.setLowFillPivotSearch(false);
    if (!start_factored) {
        has_basis_ = false;
        dse_weights_valid_ = false;
        lapWork(ActualWorkStats::Other);
        work_.add(lu_.workUnits());
        lu_.resetWorkUnits();
        actual_lu_mark_ = 0;
        return {status_, getObjective(), iterations_, work_.units() - work_at_start};
    }

    // Compute primal and dual values from the basis.
    computePrimals();
    computeDuals();

    // Determine initial pricing strategy.
    // If auto-fallback previously switched to Devex, stay on Devex.
    const bool want_dse = (options_.pricing == PricingStrategy::SteepestEdge ||
                           options_.pricing == PricingStrategy::Auto) &&
                          !dse_fell_back_;
    // The kept weights (#890) start this pass if its pricing is their kind.
    const bool kept_weights = returned_start && kept_start_weights_ && !dse_exact_init_pending_ &&
                              dse_active_ == want_dse;
    if (returned_start && !kept_weights) {
        std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
        dse_row_exact_.clear();
        devex_reset_count_ = 0;
    }
    dse_active_ = want_dse;
    if (!dse_active_ || !reuseDseWeights()) {
        dse_row_exact_.clear();  // Devex writes the same weights
    }
    dse_pivots_since_init_ = 0;
    dse_btran_work_ = 0.0;
    dse_total_work_ = 0.0;
    dse_window_pivots_ = 0;
    highs_dse_switch_ = HighsDseSwitch{};
    highs_dse_switch_.iteration0 = iterations_;

    // CHUZR's short candidate list (#841). While short_live, short_rows holds
    // exactly the infeasible rows whose score is at least short_cutoff,
    // short_scores their scores, and short_slot[i] row i's place in both (-1
    // if absent), so that the scan reads one array in order. A score changes
    // where its row's value, bounds or weight do. A pivot changes those of its
    // column's and its flips' rows, and clamps the weight of devex_clamp_row_,
    // and each is then scored again (noteShortRows); anything that rewrites
    // more of them clears short_live.
    std::vector<Index> short_rows;
    std::vector<Real> short_scores;
    std::vector<Index> short_slot(static_cast<std::size_t>(num_rows_), -1);
    std::vector<Real> short_nth;  // scratch of the build
    Real short_cutoff = 0.0;
    bool short_live = false;
    bool short_built = false;  // a list was built and its service not yet judged
    // A list longer than this is dropped, as one that ran out.
    std::size_t short_max_rows = 0;
    // Scans the live list has settled. One that settled few did not repay its
    // build, so the next build waits short_wait full scans, twice as long
    // each time in a row.
    Int short_served = 0;
    Int short_wait = 0;
    Int short_wait_next = 0;
    // Running average of the rows a pivot scores again, or would with a list.
    Real short_touched_rows = 0.0;

    // Helper: initialize DSE weights.
    //
    // The exact initialization w_i = ||B^{-T} e_i||^2 requires m BTRANs and is
    // O(m * nnz(L,U)) work. This is too expensive for medium and large bases
    // (m^2-scaling), and even for small bases the upfront cost outweighs the
    // benefit because Goldfarb-Forrest converges within O(m) pivots when
    // starting from w_i = 1.0. Per-refactor re-initialization compounds the
    // overhead because each refactorization triggers another m BTRANs even
    // when the basis is unchanged. Use approximate init (1.0) by default,
    // mirroring HiGHS / CLP. Exact init is gated by an opt-in option, and
    // even when opted in we skip it for tiny bases where the m BTRANs are
    // pure overhead.
    // Exact DSE weights for the current basis: w_i = ||B^{-T} e_i||^2 =
    // ||rho_i||^2, m BTRANs.
    auto exactDseWeights = [&]() {
        std::vector<Real> ei(static_cast<std::size_t>(num_rows_), 0.0);
        for (Index i = 0; i < num_rows_; ++i) {
            std::fill(ei.begin(), ei.end(), 0.0);
            ei[i] = 1.0;
            lu_.btran(ei);
            Real norm_sq = 0.0;
            for (Index j = 0; j < num_rows_; ++j) {
                norm_sq += ei[j] * ei[j];
            }
            if (retainDseWeights() && !std::isfinite(norm_sq)) {
                // Fall back to the approximate initialization.
                std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
                break;
            }
            devex_weights_[i] = std::max(kDualTol, norm_sq);
        }
        ++dse_init_stats_.exact_inits;
        dse_init_stats_.computed_rows += num_rows_;
    };
    // warm_exact_dse_reuse (#829): the same for the rows not known to be
    // exact, by the BTRANs' patterns.
    auto exactDseWeightsOfStaleRows = [&]() {
        std::vector<Real> rho(static_cast<std::size_t>(num_rows_), 0.0);
        std::vector<Index> pattern;
        std::int64_t computed = 0;
        std::uint64_t visited = 0;
        for (Index i = 0; i < num_rows_; ++i) {
            if (dse_row_exact_[i] != 0) {
                continue;
            }
            rho[i] = 1.0;
            pattern.assign(1, i);
            lu_.btranSparse(rho, pattern);
            Real norm_sq = 0.0;
            for (const Index r : pattern) {
                norm_sq += rho[r] * rho[r];
                rho[r] = 0.0;
            }
            visited += pattern.size();
            ++computed;
            if (!std::isfinite(norm_sq)) {
                // As above, and no row is known any more.
                std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
                dse_row_exact_.clear();
                break;
            }
            devex_weights_[i] = std::max(kDualTol, norm_sq);
            dse_row_exact_[i] = 1;
        }
        chargeWork(ActualWorkStats::WeightInit, visited);
        ++dse_init_stats_.exact_inits;
        dse_init_stats_.computed_rows += computed;
        dse_init_stats_.kept_rows += num_rows_ - computed;
    };
    auto initDseWeights = [&]() {
        if (!dse_active_) {
            return;
        }
        // Preserve the fallback's per-refactor warmup policy.
        dse_pivots_since_init_ = 0;
        if (dse_weights_valid_) {
            return;
        }
        short_live = false;
        constexpr Index kExactInitMinDim = 50;
        const bool exact = std::exchange(dse_exact_init_pending_, false) ||
                           (options_.dse_exact_init && num_rows_ >= kExactInitMinDim &&
                            num_rows_ <= options_.dse_exact_init_max_dim);
        const bool reuse = reuseDseWeights();
        if (reuse && !dseRowsTracked()) {
            // Unit weights are exact at a basis of logicals.
            const bool logicals =
                std::ranges::all_of(basis_, [&](Index v) { return v >= num_cols_; });
            std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
            dse_row_exact_.assign(static_cast<std::size_t>(num_rows_), logicals ? 1 : 0);
        }
        lapWork(ActualWorkStats::Other);
        if (exact && reuse) {
            exactDseWeightsOfStaleRows();
        } else if (exact) {
            exactDseWeights();
        } else if (reuse) {
            // Approximate, but for the rows that are known.
            for (Index i = 0; i < num_rows_; ++i) {
                if (dse_row_exact_[i] == 0) {
                    devex_weights_[i] = 1.0;
                }
            }
        } else {
            // Approximate: reset to 1.0 and let Goldfarb-Forrest converge.
            std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
        }
        lapWork(ActualWorkStats::WeightInit);
        devex_reset_count_ = 0;
        dse_weights_valid_ = retainDseWeights();
    };
    if (kept_weights) {
        dse_weights_valid_ = true;  // for this start
    }
    initDseWeights();
    if (kept_weights) {
        dse_weights_valid_ = dse_active_ && retainDseWeights();
    }
    const bool highs_devex = options_.devex_highs_update || options_.devex_highs_framework;
    // A pass of the same call keeps the framework (HiGHS keeps it across its
    // phases); solve() empties the reference set, so a call begins its own.
    if (highs_devex && !dse_active_ &&
        devex_reference_.size() != static_cast<std::size_t>(numVars())) {
        beginDevexFramework();
    }

    // Helper: fall back from DSE to Devex pricing.
    auto fallbackToDevex = [&]() {
        dse_active_ = false;
        dse_fell_back_ = true;
        dse_weights_valid_ = false;
        dse_row_exact_.clear();
        std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
        short_live = false;
        devex_reset_count_ = 0;
        if (dse_fallback_stats_.first_fallback_iteration < 0) {
            // The pivot in progress counts, as in HiGHS's switch rule.
            dse_fallback_stats_.first_fallback_iteration = solveIterationCount() + 1;
        }
        if (highs_devex) {
            // HiGHS begins a framework at its switch (HEkkDual::iterationAnalysis).
            beginDevexFramework();
        }
    };

    // Cost perturbation against dual degeneracy (#278). With many zero costs
    // every dual ratio is zero, the dual objective never moves and the bound
    // flipping ratio test can cycle forever (woodw after presolve keeps 4
    // nonzero costs of 2297). This follows HiGHS's HEkk::initialiseCost: the
    // scale C is max |c_j|, damped to C^(1/4) above 100 and capped at 1 when
    // under 1% of the variables are boxed; each structural with a finite
    // bound moves by (1 + |c_j|) * 5e-7 * C * (1 + u_j), u_j in [0, 1), the
    // way that keeps it dual feasible at that bound. HiGHS also gives the
    // logicals a +-5e-13 jitter; logicals here have no cost slot, so that
    // goes through the rows (cost_perturbation_logical_jitter, #428), on by
    // default under pure DSE only (#642), and the other shapes of #428 are
    // opt-in. The perturbation comes off once the perturbed LP is optimal.
    std::vector<Real> cost_perturb;
    bool has_cost_perturb = false;
    // Whether the start-of-pass perturbation below was made, as opposed to
    // only stall shifts; the box pass stops at its optimum only with that one.
    bool initial_cost_perturb = false;
    // The costs as this solve found them. Shifts and the perturbation come
    // off by subtraction mid-solve, which leaves a few ulps behind; at exit,
    // with all of them off, the costs are put back exactly from this copy so
    // the drift does not build up over warm re-solves.
    const std::vector<Real> obj_at_entry(obj_.begin(), obj_.begin() + num_cols_);
    bool costs_moved = false;
    // Cost shifting for dual feasibility (Phase 1), applied further down.
    std::vector<Real> cost_shift(num_cols_, 0.0);
    bool has_cost_shift = false;
    // Charge (#651): the copy of the costs and the shifts' zeroing.
    const auto num_cols_u = static_cast<std::uint64_t>(num_cols_);
    const auto num_vars_u = static_cast<std::uint64_t>(numVars());
    const auto nnz_u = static_cast<std::uint64_t>(matrix_.numNonzeros());
    chargeWork(ActualWorkStats::Other, 2 * num_cols_u);
    // Mid-solve too, once neither the shifts nor the perturbation is on, the
    // costs are put back exactly. Taking them off by subtraction leaves the
    // rounding of the largest of them behind, and a start far from dual
    // feasible can shift a cost by 5e15 (#634: maros-r7 from a perturbed-dual
    // basis). The primal phase then priced on costs up to 7 off, and the
    // ratio test's ray gain, read from them, reported Unbounded on a ray the
    // true costs make worse.
    auto restoreCostsWhenClear = [&]() {
        if (costs_moved && !has_cost_perturb && !has_cost_shift) {
            std::copy(obj_at_entry.begin(), obj_at_entry.end(), obj_.begin());
            costs_moved = false;
        }
    };
    auto clearCostPerturbation = [&]() {
        if (!has_cost_perturb) {
            return;
        }
        for (Index j = 0; j < num_cols_; ++j) {
            obj_[j] -= cost_perturb[static_cast<std::size_t>(j)];
        }
        chargeWork(ActualWorkStats::Other, num_cols_u);
        cost_perturb.clear();
        has_cost_perturb = false;
        restoreCostsWhenClear();
    };
    auto addCostShift = [&](Index j, Real shift) {
        if (!has_cost_perturb) {
            cost_perturb.assign(static_cast<std::size_t>(num_cols_), 0.0);
            chargeWork(ActualWorkStats::Other, num_cols_u);
            has_cost_perturb = true;
        }
        cost_perturb[static_cast<std::size_t>(j)] += shift;
        obj_[j] += shift;
        costs_moved = true;
    };
    // cuOpt's remove_leaving_perturbation (cost_perturbation_remove_on_leave,
    // #859), for a column k that a dual pivot has just made nonbasic: its
    // cost moves its own reduced cost alone, so the true cost comes back
    // wherever that keeps k dual feasible at its new bound. A boxed column
    // keeps all of its perturbation otherwise; a one-sided one keeps the part
    // that puts its reduced cost at zero. cuOpt's tight tolerance (1e-10)
    // allows a wrong side that small. A fixed column takes any reduced cost.
    // A free one, which cuOpt clears too, keeps its: off the basis it is dual
    // feasible only at a zero reduced cost.
    const bool remove_on_leave = options_.cost_perturbation_remove_on_leave && !box_phase1_pass_;
    auto removeLeavingPerturbation = [&](Index k) {
        constexpr Real kTightTol = 1e-10;
        if (!has_cost_perturb || k >= num_cols_) {
            return;
        }
        Real& perturb = cost_perturb[static_cast<std::size_t>(k)];
        if (perturb == 0.0) {
            return;
        }
        const Real lb = varLower(k);
        const Real ub = varUpper(k);
        const BasisStatus st = var_status_[k];
        const Real rc_true = reduced_cost_[k] - perturb;
        Real keep = 0.0;
        if (st == BasisStatus::Fixed) {
            // Dual feasible at any reduced cost.
        } else if (lb != -kInf && ub != kInf) {
            if ((st == BasisStatus::AtLower && rc_true < -kTightTol) ||
                (st == BasisStatus::AtUpper && rc_true > kTightTol)) {
                ++degeneracy_stats_.cost_perturbation_leave_kept;
                return;
            }
        } else if (lb != -kInf) {
            // At its lower bound, so it needs a reduced cost of 0 or more.
            if (rc_true < -kTightTol) {
                keep = -rc_true;
            }
        } else if (ub != kInf) {
            if (rc_true > kTightTol) {
                keep = -rc_true;
            }
        } else {
            return;  // free
        }
        obj_[k] -= perturb - keep;
        reduced_cost_[k] = rc_true + keep;
        perturb = keep;
        if (keep == 0.0) {
            ++degeneracy_stats_.cost_perturbation_leave_removals;
        } else {
            ++degeneracy_stats_.cost_perturbation_leave_kept;
        }
    };
    // HiGHS's HEkkDual::correctDual, run after a rebuild in the dual phase:
    // a nonbasic whose reduced cost is wrong by Td or more flips to its other
    // bound when it has one, else its cost shifts to leave the reduced cost
    // (1 + u) Td on the right side; a logical's shift goes through its row
    // (below). A free column has no side and is left to the ratio test,
    // which steps zero on it. Returns whether anything flipped (primals then
    // change); `shifted` (when given) reports whether any cost moved, which
    // also moves y when a logical was shifted.
    auto correctDualInfeasibilities = [&](bool* shifted = nullptr) -> bool {
        bool flipped = false;
        // Charge: the nonbasics, and below the row of each logical shifted.
        chargeWork(ActualWorkStats::Other, nonbasic_.size());
        for (Index k : nonbasic_) {
            const BasisStatus st = var_status_[k];
            Real move = 0.0;
            if (st == BasisStatus::AtLower) {
                move = 1.0;
            } else if (st == BasisStatus::AtUpper) {
                move = -1.0;
            } else {
                continue;
            }
            const Real rc = reduced_cost_[k];
            if (move * rc > -kDualTol) {
                continue;
            }
            const Real lb = varLower(k);
            const Real ub = varUpper(k);
            if (lb != -kInf && ub != kInf) {
                if (st == BasisStatus::AtLower) {
                    primal_[k] = ub;
                    var_status_[k] = BasisStatus::AtUpper;
                } else {
                    primal_[k] = lb;
                    var_status_[k] = BasisStatus::AtLower;
                }
                flipped = true;
            } else {
                const uint32_t hash = static_cast<uint32_t>(k + 1) * 2246822519u;
                const Real u = static_cast<Real>(hash >> 8) / 16777216.0;
                const Real new_rc = move * (1.0 + u) * kDualTol;
                const Real delta = new_rc - rc;
                if (k < num_cols_) {
                    addCostShift(k, delta);
                } else {
                    // A logical has no cost slot, but on the feasible set
                    // s_i = a_i x, so moving its cost by delta is the same
                    // LP as moving each c_j of row i by delta * a_ij. That
                    // changes the reduced cost of s_i alone, by delta.
                    const auto rv = matrix_.row(k - num_cols_);
                    for (Index p = 0; p < rv.size(); ++p) {
                        addCostShift(rv.indices[p], delta * rv.values[p]);
                    }
                    chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(rv.size()));
                }
                reduced_cost_[k] = new_rc;
                if (shifted != nullptr) {
                    *shifted = true;
                }
            }
        }
        return flipped;
    };
    // The perturbation's base and the size of variable k's move, both from the
    // costs at entry, a logical's being zero: a stall mid-solve (#427) is
    // sized without the shifts held by then. The HiGHS shape: base =
    // multiplier * 5e-7 * C, size (1 + u_k) (|c_k| + 1) base. ByTheBook
    // (#428): base = multiplier, size (1 + u_k) (1e-5 |c_k| + 1e-7 max|c| +
    // 10 Td) base. The nth activation of a stall scales the base by 10^(n-1)
    // either way, up to the activation limit.
    using Shape = DualSimplexOptions::CostPerturbationShape;
    const bool by_the_book = options_.cost_perturbation_shape == Shape::ByTheBook;
    Real max_abs_cost_at_entry = 0.0;
    for (Real c : obj_at_entry) {
        max_abs_cost_at_entry = std::max(max_abs_cost_at_entry, std::abs(c));
    }
    chargeWork(ActualWorkStats::Other, num_cols_u);
    // u_k in [0, 1) for variable k (logicals after the columns): the
    // multiplicative hash, or the k-th draw of a splitmix64 stream seeded
    // with cost_perturbation_seed (#428), which is counter based and so needs
    // no state.
    auto costPerturbationRandom = [&](Index k) -> Real {
        if (options_.cost_perturbation_seeded_random) {
            uint64_t z = options_.cost_perturbation_seed +
                         (static_cast<uint64_t>(k) + 1) * 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= z >> 31;
            return static_cast<Real>(z >> 11) * 0x1.0p-53;
        }
        const uint32_t hash = static_cast<uint32_t>(k + 1) * 2654435761u;
        return static_cast<Real>(hash >> 8) / 16777216.0;
    };
    // With every cost zero the HiGHS shape's C, so its base, is 0: nothing
    // moves at entry. A stall takes C as 1 (#805), or it would move nothing
    // either and the zero dual steps could go on without end.
    const bool zero_cost_base = !by_the_book && max_abs_cost_at_entry == 0.0;
    auto costPerturbationBase = [&](bool stalled) -> Real {
        if (by_the_book) {
            return options_.cost_perturbation_multiplier;
        }
        Real bigc = stalled && zero_cost_base ? 1.0 : max_abs_cost_at_entry;
        if (bigc > 100.0) {
            bigc = std::sqrt(std::sqrt(bigc));
        }
        Index num_boxed = 0;
        if (box_phase1_pass_) {
            num_boxed = box_true_num_boxed_;
        } else {
            for (Index k = 0; k < numVars(); ++k) {
                const Real lb = varLower(k);
                const Real ub = varUpper(k);
                if (lb != -kInf && ub != kInf && ub - lb < 1e30) {
                    ++num_boxed;
                }
            }
            chargeWork(ActualWorkStats::Other, num_vars_u);
        }
        if (static_cast<Real>(num_boxed) < 0.01 * static_cast<Real>(numVars())) {
            bigc = std::min(bigc, 1.0);
        }
        return options_.cost_perturbation_multiplier * 5e-7 * bigc;
    };
    auto costPerturbationSize = [&](Index k, Real base) -> Real {
        const Real u = costPerturbationRandom(k);
        const Real abs_c =
            k < num_cols_ ? std::abs(obj_at_entry[static_cast<std::size_t>(k)]) : 0.0;
        if (by_the_book) {
            return (1.0 + u) * (1e-5 * abs_c + 1e-7 * max_abs_cost_at_entry + 10.0 * kDualTol) *
                   base;
        }
        return (1.0 + u) * (abs_c + 1.0) * base;
    };
    // A warm box pass (#664) is perturbed as a cold one.
    if ((cold_start || box_phase1_pass_ || box_phase1_main_pass_) &&
        options_.enable_cost_perturbation && options_.cost_perturbation_multiplier > 0.0) {
        Real base = costPerturbationBase(/*stalled=*/false);
        // cuOpt's stronger start on a dual degenerate basis (#859): more than
        // 1 in 20 of all variables nonbasic, boxed and with a zero reduced
        // cost, read from the duals of the true costs computed above.
        if (base > 0.0 && options_.cost_perturbation_degenerate_factor > 1.0) {
            Index num_degenerate = 0;
            for (Index k : nonbasic_) {
                const bool true_col = box_phase1_pass_ && k < num_cols_;
                const Real lb = true_col ? box_true_col_lower_[k] : varLower(k);
                const Real ub = true_col ? box_true_col_upper_[k] : varUpper(k);
                if (lb != -kInf && ub != kInf && ub - lb > kZeroTol &&
                    std::abs(reduced_cost_[k]) < kDualTol) {
                    ++num_degenerate;
                }
            }
            chargeWork(ActualWorkStats::Other, nonbasic_.size());
            if (20 * static_cast<std::int64_t>(num_degenerate) >
                static_cast<std::int64_t>(numVars())) {
                base *= options_.cost_perturbation_degenerate_factor;
                ++degeneracy_stats_.cost_perturbation_degenerate_starts;
            }
        }
        if (base > 0.0) {
            cost_perturb.assign(static_cast<std::size_t>(num_cols_), 0.0);
            degeneracy_stats_.max_cost_perturbation = 0.0;  // this application's
            for (Index j = 0; j < num_cols_; ++j) {
                const Real lb = box_phase1_pass_ ? box_true_col_lower_[j] : col_lower_[j];
                const Real ub = box_phase1_pass_ ? box_true_col_upper_[j] : col_upper_[j];
                const Real xpert = costPerturbationSize(j, base);
                Real delta = 0.0;
                if (lb == -kInf && ub == kInf) {
                    continue;  // free: no side to keep
                }
                if (ub == kInf) {
                    delta = xpert;
                } else if (lb == -kInf) {
                    delta = -xpert;
                } else if (lb != ub && box_phase1_main_pass_ &&
                           var_status_[j] == BasisStatus::AtUpper) {
                    // Off the slack basis a boxed nonbasic's cost sign need
                    // not match the bound it sits on, so it is perturbed
                    // toward that bound's side (a deviation, see
                    // solveWithBoxPhase1).
                    delta = -xpert;
                } else if (lb != ub && box_phase1_main_pass_ &&
                           var_status_[j] == BasisStatus::AtLower) {
                    delta = xpert;
                } else if (lb != ub) {
                    delta = obj_[j] >= 0.0 ? xpert : -xpert;
                }
                cost_perturb[static_cast<std::size_t>(j)] = delta;
                obj_[j] += delta;
                degeneracy_stats_.max_cost_perturbation =
                    std::max(degeneracy_stats_.max_cost_perturbation, std::abs(delta));
            }
            degeneracy_stats_.cost_perturbation_base = base;
            // HiGHS's jitter on the logicals' zero costs (#428), through the
            // structurals of each row, as correctDualInfeasibilities does.
            if (options_.logicalJitterEnabled()) {
                const Real row_base = options_.cost_perturbation_multiplier * 1e-12;
                for (Index i = 0; i < num_rows_; ++i) {
                    const Real jitter = (0.5 - costPerturbationRandom(num_cols_ + i)) * row_base;
                    const auto rv = matrix_.row(i);
                    for (Index p = 0; p < rv.size(); ++p) {
                        const Index j = rv.indices[p];
                        const Real d = jitter * rv.values[p];
                        cost_perturb[static_cast<std::size_t>(j)] += d;
                        obj_[j] += d;
                    }
                }
                chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(num_rows_) + nnz_u);
            }
            // Charge: the columns' perturbation and its zeroing.
            chargeWork(ActualWorkStats::Other, 2 * num_cols_u);
            has_cost_perturb = true;
            initial_cost_perturb = true;
            degeneracy_stats_.cost_perturbed = true;
            costs_moved = true;
            computeDuals();
        }
    }

    // The triangular crash (#614) after the cost perturbation, so that its
    // ratio tests read the perturbed costs the dual starts from.
    if (cold_start && runTriangularCrash()) {
        ++basis_epoch;
        if (!factorBasis(&RefactorStats::start)) {
            clearCostPerturbation();
            if (costs_moved) {
                std::copy(obj_at_entry.begin(), obj_at_entry.end(), obj_.begin());
            }
            has_basis_ = false;
            dse_weights_valid_ = false;
            lapWork(ActualWorkStats::Other);
            work_.add(lu_.workUnits());
            lu_.resetWorkUnits();
            actual_lu_mark_ = 0;
            return {status_, getObjective(), iterations_, work_.units() - work_at_start};
        }
        computePrimals();
        computeDuals();
        // The pricing weights set above were the slack basis's.
        dse_weights_valid_ = false;
        dse_row_exact_.clear();
        initDseWeights();
        if (highs_devex && !dse_active_) {
            beginDevexFramework();
        }
    }

    // Cost shifting for dual feasibility (Phase 1).
    auto clearCostShifts = [&]() {
        if (!has_cost_shift) {
            return;
        }
        for (Index j = 0; j < num_cols_; ++j) {
            if (std::abs(cost_shift[j]) > kZeroTol) {
                obj_[j] -= cost_shift[j];
                cost_shift[j] = 0.0;
            }
        }
        chargeWork(ActualWorkStats::Other, num_cols_u);
        has_cost_shift = false;
        restoreCostsWhenClear();
    };
    auto applyCostShifts = [&]() {
        clearCostShifts();
        Int shifted = 0;
        chargeWork(ActualWorkStats::Other, num_cols_u);
        for (Index j = 0; j < num_cols_; ++j) {
            if (var_status_[j] == BasisStatus::Basic) {
                continue;
            }
            const Real rc = reduced_cost_[j];
            if (var_status_[j] == BasisStatus::AtLower) {
                if (rc < -kDualTol) {
                    cost_shift[j] = -rc + kDualTol;
                    obj_[j] += cost_shift[j];
                    reduced_cost_[j] = kDualTol;
                    ++shifted;
                }
            } else if (var_status_[j] == BasisStatus::AtUpper) {
                if (rc > kDualTol) {
                    cost_shift[j] = -rc - kDualTol;
                    obj_[j] += cost_shift[j];
                    reduced_cost_[j] = -kDualTol;
                    ++shifted;
                }
            } else if (var_status_[j] == BasisStatus::Free) {
                if (std::abs(rc) > kDualTol) {
                    cost_shift[j] = -rc;
                    obj_[j] += cost_shift[j];
                    reduced_cost_[j] = 0.0;
                    ++shifted;
                }
            }
        }
        has_cost_shift = shifted > 0;
        degeneracy_stats_.cost_shifted_columns += shifted;
        if (has_cost_shift) {
            costs_moved = true;
            computeDuals();
        }
    };
    // Puts each nonbasic whose reduced cost has the wrong sign on its other
    // bound, if it has one. Returns whether any moved: the basics' values are
    // then stale.
    auto flipWrongSignedNonbasics = [&]() -> bool {
        bool flipped = false;
        for (const Index k : nonbasic_) {
            const Real rc = reduced_cost_[k];
            const BasisStatus st = var_status_[k];
            if (st == BasisStatus::AtLower && rc < -kDualTol && varUpper(k) != kInf) {
                primal_[k] = varUpper(k);
                var_status_[k] = BasisStatus::AtUpper;
                flipped = true;
            } else if (st == BasisStatus::AtUpper && rc > kDualTol && varLower(k) != -kInf) {
                primal_[k] = varLower(k);
                var_status_[k] = BasisStatus::AtLower;
                flipped = true;
            }
        }
        return flipped;
    };
    // A warm start flips before it shifts, as HiGHS's correctDual does (#927).
    // A column fixed at its upper bound when the basis was saved and loose now
    // sits at its lower bound (reconcileNonbasicStatus), with the reduced cost
    // of the upper one. A shift would solve an LP of other costs first. The
    // box phase 1 places its own nonbasics.
    if (!cold_start && !box_phase1_pass_ && !box_phase1_main_pass_) {
        chargeWork(ActualWorkStats::Other, nonbasic_.size());
        if (flipWrongSignedNonbasics()) {
            computePrimals();
        }
    }
    applyCostShifts();
    // warm_cost_perturbation (#988). The duals are feasible by now, so only
    // nonbasic columns at a bound move, each to its dual-feasible side: the
    // duals stay, and so does every reduced cost's sign.
    if (!cold_start && !box_phase1_pass_ && !box_phase1_main_pass_ &&
        options_.warm_cost_perturbation && options_.cost_perturbation_multiplier > 0.0) {
        Int num_infeasible = 0;
        Real max_infeasible = 0.0;
        for (const Index k : basis_) {
            const Real violation = std::max(varLower(k) - primal_[k], primal_[k] - varUpper(k));
            if (violation > kPrimalTol) {
                ++num_infeasible;
                max_infeasible = std::max(max_infeasible, violation);
            }
        }
        chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(num_rows_));
        const bool near_optimal = num_infeasible < 1000 && max_infeasible < 1e-3;
        const Real base = near_optimal ? 0.0 : costPerturbationBase(/*stalled=*/false);
        if (base > 0.0) {
            for (const Index k : nonbasic_) {
                if (k >= num_cols_ || col_lower_[k] == col_upper_[k]) {
                    continue;
                }
                const BasisStatus st = var_status_[k];
                if (st != BasisStatus::AtLower && st != BasisStatus::AtUpper) {
                    continue;
                }
                const Real size = costPerturbationSize(k, base);
                const Real delta = st == BasisStatus::AtLower ? size : -size;
                addCostShift(k, delta);
                reduced_cost_[k] += delta;
            }
            chargeWork(ActualWorkStats::Other, nonbasic_.size());
            // Without a column to move, the hard-stall guard stays armed.
            if (has_cost_perturb) {
                initial_cost_perturb = true;
                degeneracy_stats_.cost_perturbed = true;
            }
        }
    }

    // Work vectors for the iteration.
    std::vector<Real> base_var_lower(static_cast<std::size_t>(numVars()));
    std::vector<Real> base_var_upper(static_cast<std::size_t>(numVars()));
    std::copy(col_lower_.begin(), col_lower_.end(), base_var_lower.begin());
    std::copy(col_upper_.begin(), col_upper_.end(), base_var_upper.begin());
    std::copy(row_lower_.begin(), row_lower_.end(),
              base_var_lower.begin() + static_cast<std::size_t>(num_cols_));
    std::copy(row_upper_.begin(), row_upper_.end(),
              base_var_upper.begin() + static_cast<std::size_t>(num_cols_));

    // Per-variable perturbation base magnitudes (problem-adapted).
    // For structural columns: based on column coefficient range and objective.
    // For slacks: based on base magnitude and bound-width scaling.
    // Uses logarithmic distribution: eps_j = base * 10^(hash_uniform * range).
    std::vector<Real> var_perturb_base(static_cast<std::size_t>(numVars()), 0.0);
    {
        const Real base_mag = options_.bound_perturbation_magnitude;
        // Compute per-column max|a_ij| for coefficient-range scaling.
        std::vector<Real> col_max_abs(static_cast<std::size_t>(num_cols_), 0.0);
        for (Index i = 0; i < num_rows_; ++i) {
            auto rv = matrix_.row(i);
            for (Index p = 0; p < rv.size(); ++p) {
                const Index j = rv.indices[p];
                const Real av = std::abs(rv.values[p]);
                Real& cm = col_max_abs[static_cast<std::size_t>(j)];
                if (av > cm) {
                    cm = av;
                }
            }
        }
        for (Index k = 0; k < numVars(); ++k) {
            const std::size_t ks = static_cast<std::size_t>(k);
            const Real lb = base_var_lower[ks];
            const Real ub = base_var_upper[ks];
            if (lb == -kInf && ub == kInf) {
                continue;
            }

            // Deterministic hash for logarithmic distribution.
            const uint32_t hash = static_cast<uint32_t>(k + 1) * 2246822519u;
            // Uniform in [0, 1) from hash bits.
            const Real u = static_cast<Real>((hash >> 8) & 0xffffff) / 16777216.0;
            // Logarithmic spread: 10^(u * 2) gives range [1, 100].
            const Real log_weight = std::pow(10.0, u * 2.0);

            Real coeff_scale = 1.0;
            if (k < num_cols_) {
                // Scale by column coefficient range and objective magnitude.
                const Real cm = col_max_abs[ks];
                if (cm > kZeroTol) {
                    coeff_scale = std::max(1.0, 1.0 / cm);
                }
                const Real obj_mag = std::abs(obj_[k]);
                if (obj_mag > kZeroTol) {
                    coeff_scale = std::max(coeff_scale, obj_mag);
                }
            }
            // Bound-width scaling: narrower bounds get smaller perturbation.
            Real bound_scale = 1.0;
            if (lb != -kInf && ub != kInf) {
                const Real width = ub - lb;
                if (width > 4.0 * kPrimalTol) {
                    bound_scale = std::min(1.0, width * 0.1);
                }
            }

            var_perturb_base[ks] = base_mag * log_weight * coeff_scale * bound_scale;
        }
        // Charge: the bounds' copy, the column maxima (zeroing and the
        // entries) and the bases (zeroing and the loop).
        chargeWork(ActualWorkStats::Other, 3 * num_vars_u + num_cols_u + nnz_u);
    }

    SparseWorkVector pivot_row_alpha(numVars());
    // pivot_row_alpha's entries on structurals, from its last assembly.
    std::size_t pivot_row_structurals = 0;
    // The row price's nonbasic-first row copy (row_price_nonbasic_only,
    // #549). The two pivot sites move their columns' entries. Every other
    // basis this loop installs (a crash, a restart, a restore) comes with a
    // factorization, so the first use after one checks the copy's nonbasic
    // set, its mask, and rebuilds only if it is not the basis's: a
    // factorization alone leaves the copy valid (#816).
    NonbasicRowMatrix nonbasic_rows;
    std::vector<char> nonbasic_rows_mask;
    bool nonbasic_rows_built = false;
    uint64_t nonbasic_rows_serial = 0;
    const auto nonbasicRowsCurrent = [&]() {
        return nonbasic_rows_built && nonbasic_rows_serial == factorization_serial_;
    };
    const auto nonbasicRows = [&]() -> const NonbasicRowMatrix& {
        if (!nonbasicRowsCurrent()) {
            nonbasic_rows_mask.resize(static_cast<std::size_t>(num_cols_), 0);
            bool same_set = nonbasic_rows_built;
            for (Index j = 0; j < num_cols_; ++j) {
                const char nonbasic = nonbasic_pos_[j] >= 0 ? 1 : 0;
                char& mask = nonbasic_rows_mask[static_cast<std::size_t>(j)];
                same_set = same_set && mask == nonbasic;
                mask = nonbasic;
            }
            // Charge: the mask's columns, and a build's two passes over the
            // entries.
            chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(num_cols_));
            if (!same_set) {
                nonbasic_rows.build(matrix_, nonbasic_rows_mask);
                ++row_price_stats_.nonbasic_row_builds;
                chargeWork(ActualWorkStats::RowPrice,
                           2 * static_cast<std::uint64_t>(matrix_.numNonzeros()));
            }
            nonbasic_rows_built = true;
            nonbasic_rows_serial = factorization_serial_;
        }
        return nonbasic_rows;
    };
    // At a pivot, after nonbasic_pos_ has the swap.
    const auto pivotNonbasicRows = [&](Index entering, Index leaving) {
        if (!options_.row_price_nonbasic_only || !nonbasicRowsCurrent()) {
            return;
        }
        lapWork(ActualWorkStats::DualUpdate);
        if (entering < num_cols_) {
            // Charge: makeBasic finds the entry in, and shifts the rest of,
            // the nonbasic part of each of the column's rows: that part once.
            if (actual_work_open_) {
                for (const Index i : matrix_.col(entering).indices) {
                    chargeWork(ActualWorkStats::RowPrice,
                               static_cast<std::uint64_t>(nonbasic_rows.nonbasicRow(i).size()));
                }
            }
            nonbasic_rows.makeBasic(matrix_, entering);
            nonbasic_rows_mask[static_cast<std::size_t>(entering)] = 0;
        }
        if (leaving < num_cols_) {
            // Charge: makeNonbasic finds the entry in a row's basic part and
            // shifts its nonbasic part after it: at most the row, once each.
            if (actual_work_open_) {
                for (const Index i : matrix_.col(leaving).indices) {
                    chargeWork(ActualWorkStats::RowPrice,
                               static_cast<std::uint64_t>(matrix_.row(i).size()));
                }
            }
            nonbasic_rows.makeNonbasic(matrix_, leaving);
            nonbasic_rows_mask[static_cast<std::size_t>(leaving)] = 1;
        }
        lapWork(ActualWorkStats::RowPrice);
    };
    std::vector<Real> pivot_col(num_rows_, 0.0);
    // Sparse index list of nonzero entries in pivot_col, populated after FTRAN.
    // Used by incremental infeasibility updates to avoid O(m) scans.
    std::vector<Index> pivot_col_nz;
    pivot_col_nz.reserve(static_cast<std::size_t>(num_rows_));
    // Every exactly nonzero entry of pivot_col (a superset of pivot_col_nz),
    // for the primal and Devex updates, which must see the same entries a
    // dense loop does to give the same values.
    std::vector<Index> pivot_col_support;
    pivot_col_support.reserve(static_cast<std::size_t>(num_rows_));
    // The entries of pivot_col_support not in pivot_col_nz: moved by the
    // dual phase's primal update but not reclassified, so their merit is
    // refreshed on its own (#561).
    std::vector<Index> pivot_col_tiny;
    pivot_col_tiny.reserve(static_cast<std::size_t>(num_rows_));
    // pivot_col's pattern from its last FTRAN (pivot_col is zero elsewhere),
    // so the next column clears and is built by it, not over all rows.
    std::vector<Index> pivot_col_pattern;
    pivot_col_pattern.reserve(static_cast<std::size_t>(num_rows_));
    IndexSorter pivot_col_sorter;
    SparseWorkVector btran_work(num_rows_);
    // The pivot's y += theta_d rho, rho in btran_work: over rho's pattern when
    // it is sparse, else over all rows (#816). Both give the same y.
    const auto updateRowDuals = [&](Real theta_d) {
        constexpr std::size_t kDenseUpdateRatio = 8;
        const auto& rows = btran_work.touched();
        // Charge: the rows visited, also by a zero step, which visits none, so
        // that work limits fall where they did before it was skipped (#838).
        if (rows.size() * kDenseUpdateRatio < static_cast<std::size_t>(num_rows_)) {
            chargeWork(ActualWorkStats::DualUpdate, rows.size());
            if (theta_d == 0.0) {
                return;
            }
            for (const Index i : rows) {
                dual_[static_cast<std::size_t>(i)] += theta_d * btran_work[i];
            }
            return;
        }
        chargeWork(ActualWorkStats::DualUpdate, static_cast<std::uint64_t>(num_rows_));
        if (theta_d == 0.0) {
            return;
        }
        axpyInPlace(std::span<Real>(dual_.data(), static_cast<std::size_t>(num_rows_)),
                    btran_work.dense(), theta_d, options_);
    };
    // DSE BTRAN result: tau = B^{-T} e_p (steepest-edge update vector), and
    // after its FTRAN v = B^{-1} tau, with v's pattern (zero elsewhere).
    std::vector<Real> dse_tau(num_rows_, 0.0);
    std::vector<Index> dse_tau_pattern;
    dse_tau_pattern.reserve(static_cast<std::size_t>(num_rows_));
    // FTRAN of the entering column into pivot_col by pattern. The pattern is
    // put in ascending order, as the dense scan it replaces gave it, so the
    // updates that walk it break ties as before.
    auto ftranPivotColumn = [&](Index entering) {
        for (Index i : pivot_col_pattern) {
            pivot_col[static_cast<std::size_t>(i)] = 0.0;
        }
        // Charge: the old pattern's clear, and below the new one's entries
        // and either the sort's or the scan of all rows.
        std::uint64_t visited = pivot_col_pattern.size();
        pivot_col_pattern.clear();
        if (entering < num_cols_) {
            auto cv = matrix_.col(entering);
            visited += static_cast<std::uint64_t>(cv.size());
            for (Index p = 0; p < cv.size(); ++p) {
                pivot_col[static_cast<std::size_t>(cv.indices[p])] = cv.values[p];
                pivot_col_pattern.push_back(cv.indices[p]);
            }
        } else {
            pivot_col[static_cast<std::size_t>(entering - num_cols_)] = -1.0;
            pivot_col_pattern.push_back(entering - num_cols_);
        }
        // The update of this column takes its Forrest-Tomlin spike from here.
        lu_.ftranSparse(pivot_col, pivot_col_pattern, SparseLU::Spike::Keep);
        // Past m / 16 entries a scan of all m rows gives the ascending
        // pattern. The limit is the comparison sort's (k log k, log k ~ 16)
        // from before #840; the charge below goes by it.
        visited += pivot_col_pattern.size() * 16 > static_cast<std::size_t>(num_rows_)
                       ? static_cast<std::uint64_t>(num_rows_)
                       : pivot_col_pattern.size();
        if (pivot_col_pattern.size() * 16 > static_cast<std::size_t>(num_rows_)) {
            if (options_.fused_update_passes) {
                // The same pattern, written at every row and kept where the
                // entry is nonzero: no branch to mispredict at mid densities.
                const Index m = num_rows_;
                pivot_col_pattern.resize(static_cast<std::size_t>(m));
                Index* out = pivot_col_pattern.data();
                const Real* col = pivot_col.data();
                std::size_t count = 0;
                for (Index i = 0; i < m; ++i) {
                    out[count] = i;
                    count += static_cast<std::size_t>(col[i] != 0.0);
                }
                pivot_col_pattern.resize(count);
            } else {
                pivot_col_pattern.clear();
                for (Index i = 0; i < num_rows_; ++i) {
                    if (pivot_col[static_cast<std::size_t>(i)] != 0.0) {
                        pivot_col_pattern.push_back(i);
                    }
                }
            }
        } else {
            pivot_col_sorter.sort(pivot_col_pattern, num_rows_);
        }
        chargeWork(ActualWorkStats::ColumnSolve, visited);
        lapWork(ActualWorkStats::ColumnSolve);
    };
    SparseWorkVector pricing_reduced_cost(numVars());
    // Columns the bound-flipping ratio test moved this iteration. A flip is
    // dual feasible only with the dual step that follows it, so a pivot
    // abandoned after the flips puts them back.
    std::vector<Index> bfrt_flipped;
    // Each flip's move, new value less old, beside bfrt_flipped.
    std::vector<Real> bfrt_flip_delta;
    auto undoBoundFlips = [&]() {
        for (Index k : bfrt_flipped) {
            if (var_status_[k] == BasisStatus::AtUpper) {
                primal_[k] = varLower(k);
                var_status_[k] = BasisStatus::AtLower;
            } else {
                primal_[k] = varUpper(k);
                var_status_[k] = BasisStatus::AtUpper;
            }
        }
        bfrt_flipped.clear();
        bfrt_flip_delta.clear();
    };
    // bfrt_sparse_flip_update: B^{-1} of the flipped columns' combined move
    // and its pattern (zero elsewhere), and a mark per row for building it.
    std::vector<Real> flip_col;
    std::vector<Index> flip_pattern;
    std::vector<char> flip_mark;
    if (options_.bfrt_sparse_flip_update) {
        flip_col.assign(static_cast<std::size_t>(num_rows_), 0.0);
        flip_mark.assign(static_cast<std::size_t>(num_rows_), 0);
    }
    // Column 2-norms for pivot quality scoring in ratio tests.
    // col_norms[k] = ||a_k||_2 for structural columns, 1.0 for slacks.
    std::vector<Real> col_norms(static_cast<std::size_t>(numVars()), 1.0);
    std::fill(col_norms.begin(), col_norms.begin() + static_cast<std::size_t>(num_cols_), 0.0);
    for (Index i = 0; i < num_rows_; ++i) {
        auto rv = matrix_.row(i);
        for (Index p = 0; p < rv.size(); ++p) {
            const Index j = rv.indices[p];
            const Real a = rv.values[p];
            col_norms[static_cast<std::size_t>(j)] += a * a;
        }
    }
    for (Index j = 0; j < num_cols_; ++j) {
        Real& norm = col_norms[static_cast<std::size_t>(j)];
        norm = (norm <= kZeroTol) ? 1.0 : std::sqrt(norm);
    }
    chargeWork(ActualWorkStats::Other, num_vars_u + num_cols_u + nnz_u);
    const bool use_dual_phase_norm_weight = num_rows_ >= 2000;
    // Static entering-score normalization for primal-feasible/dual-infeasible phase:
    // score(k) = rc(k)^2 / col_norm(k), where slacks have norm 1.
    // Reuse col_norms which stores ||a_k||_2 (same data dual_phase_col_norm_sq used).
    std::vector<Real>& dual_phase_col_norm_sq = col_norms;
    const Real max_col_norm = col_norms.empty() ? 1.0 : std::ranges::max(col_norms);
    // Primal Devex (#266, opt-in) for the primal pivots of the
    // primal-feasible phase, which re-solves after addCols spend their
    // pivots on (Harris 1973; Forrest & Goldfarb 1992, sec. 3). A reference
    // framework R, the nonbasics at a reset, carries weights w_k ~ the norm
    // of column k's tableau entries on R (plus 1 when k is in R); a column is
    // priced by rc^2 / w_k (squared norms throughout). The entering column's
    // weight is recomputed exactly from its FTRAN, and R restarts when the
    // kept one is off by more than kPrimalDevexErrorRatio either way. Only
    // the entering column is checked: a stale or inflated weight elsewhere,
    // e.g. one the dual phase's pivots left, is caught when that column
    // enters, as in the reference.
    const bool use_primal_devex = options_.enable_primal_devex;
    const auto devex_size = use_primal_devex ? static_cast<std::size_t>(numVars()) : 0;
    std::vector<Real> primal_devex_w(devex_size, 1.0);
    std::vector<char> primal_devex_ref(devex_size, 0);
    auto resetPrimalDevex = [&]() {
        std::ranges::fill(primal_devex_w, 1.0);
        for (std::size_t k = 0; k < devex_size; ++k) {
            primal_devex_ref[k] = var_status_[k] != BasisStatus::Basic ? 1 : 0;
        }
    };
    if (use_primal_devex) {
        resetPrimalDevex();
    }
    auto primalEnteringScore = [&](Index k, Real rc) -> Real {
        const auto kk = static_cast<std::size_t>(k);
        if (use_primal_devex) {
            return (rc * rc) / primal_devex_w[kk];
        }
        return use_dual_phase_norm_weight ? (rc * rc) / dual_phase_col_norm_sq[kk] : std::abs(rc);
    };

    // Maintained sparse infeasible-row tracking for CHUZR.
    // infeasible_rows holds indices of rows currently primal-infeasible.
    // infeasible_pos[i] is the position of row i in infeasible_rows (-1 if absent).
    // This enables O(1) swap-erase removal in updateRowsInfeasibility.
    std::vector<Index> infeasible_rows;
    std::vector<Index> infeasible_pos(static_cast<std::size_t>(num_rows_), -1);
    infeasible_rows.reserve(static_cast<std::size_t>(num_rows_));

    // Initial build of the infeasible set (before bound perturbation is active).
    for (Index i = 0; i < num_rows_; ++i) {
        Index k = basis_[i];
        Real xk = primal_[k];
        Real lb = varLower(k);
        Real ub = varUpper(k);
        if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
            infeasible_pos[static_cast<std::size_t>(i)] =
                static_cast<Index>(infeasible_rows.size());
            infeasible_rows.push_back(i);
        }
    }
    chargeWork(ActualWorkStats::Other, 2 * static_cast<std::uint64_t>(num_rows_));
    // Flag: when true, the infeasible set must be fully rebuilt using current
    // perturbed bounds before the next CHUZR scan. Set by any code path that
    // changes bounds or primals globally but cannot call rebuildInfeasibleSet
    // because the per-iteration bound lambdas are not yet defined.
    bool need_infeasible_rebuild = false;

    Int degenerate_pivot_streak = 0;
    // The outward mode's stall count (#426), after SoPlex's m_numCycle: one
    // up per degenerate pivot, halved by a non-degenerate one; refactors and
    // retries leave it alone. It goes back to 0 when the perturbation comes
    // off at an optimum and at a stall restart.
    Int stall_cycle_count = 0;
    // The same decaying count over the primal phase's pivots only (#546):
    // once it reaches primal_stall_perturbation_pivots, the outward
    // perturbation goes on (see the primal phase). Dual pivots leave it
    // alone; it goes back to 0 where stall_cycle_count does.
    Int primal_stall_cycle_count = 0;
    // Consecutive zero dual steps, for DegeneracyStats only (#422).
    Int dual_zero_step_streak = 0;
    // The stall-triggered cost perturbation (#427): zero dual steps since the
    // last nonzero one or activation, and the activations so far.
    Int stall_cost_streak = 0;
    Int stall_cost_activations = 0;
    // The row, and its basic variable, of an empty ratio test being rechecked
    // on fresh factors (#545); -1 when none is. Set by the retry and cleared
    // by the next row selection, so only the pass right after a retry, on
    // the factors it refreshed, may declare Infeasible.
    Index recheck_row = -1;
    Index recheck_var = -1;
    // Passes of the main loop, and the pass on which the dual ratio test last
    // restored dual feasibility before pivoting. The pass right after a
    // repair does not repair again, so round-off cannot loop it; any pass
    // in between (a rejected pivot's refactor, the shifts coming off)
    // re-arms it, since those recompute the duals.
    std::int64_t loop_pass = 0;
    std::int64_t dual_repair_pass = -2;
    // The pass on which no Harris group formed, and its row (#676).
    std::int64_t no_group_pass = -2;
    Index no_group_row = -1;
    // Whether the last large-step prefilter needed more than its first pass,
    // so the fused candidate scan had better store every candidate (#838).
    bool prefilter_widened = false;
    // Whether the last dual step was zero, so the next likely is too (#838).
    bool last_dual_step_zero = false;
    Int stall_restart_count = 0;
    Int best_pinf_count = std::numeric_limits<Int>::max();
    Int iters_since_pinf_improve = 0;
    // Cleanup phase: bounded iteration budget after removing perturbation.
    bool in_cleanup_phase = false;
    Int cleanup_iters_remaining = 0;
    const Int primal_feasible_stall_pivots =
        std::max<Int>(1, options_.primal_feasible_adaptive_refactor_stall_pivots);
    const Int primal_feasible_min_updates =
        std::max<Int>(0, options_.primal_feasible_adaptive_refactor_min_updates);
    const Int primal_feasible_progress_window =
        std::max<Int>(0, options_.primal_feasible_dual_progress_window);
    const Int primal_feasible_refactor_cooldown =
        std::max<Int>(0, options_.primal_feasible_refactor_cooldown);
    const Real primal_feasible_progress_rel_tol =
        std::max<Real>(0.0, options_.primal_feasible_dual_progress_improve_rel_tol);
    const Int auto_bfrt_min_cols = std::max<Int>(0, options_.auto_bfrt_min_cols);
    const Real auto_bfrt_min_ratio = std::max<Real>(1.0, options_.auto_bfrt_min_col_row_ratio);
    const bool auto_bfrt_wide =
        options_.enable_auto_bfrt_wide && num_rows_ > 0 && num_cols_ >= auto_bfrt_min_cols &&
        static_cast<Real>(num_cols_) >= auto_bfrt_min_ratio * static_cast<Real>(num_rows_);
    const bool primal_progress_gate_enabled = primal_feasible_progress_window > 0;
    Real primal_feasible_dual_progress_reference = kInf;
    Int primal_feasible_dual_stall_pivots = 0;
    Int primal_feasible_pivots_since_refactor = 0;
    // The entering scan's dual tolerance: kDualTol, until the final clean-up
    // applies final_dual_tolerance (#608), at most once per pass.
    const bool final_dual_tol_on = options_.final_dual_tolerance > 0.0 &&
                                   options_.final_dual_tolerance < kDualTol && !box_phase1_pass_;
    bool final_dual_tol_applied = false;
    Real entering_dual_tol = kDualTol;
    // iterations_ when it was applied: final_dual_tolerance_iter_limit
    // counts from here (#685).
    Int final_dual_tol_start = 0;
    // The objective change past which a column under entering_dual_tol still
    // enters by its reach (kReachGainRelTol, #693): finite only while the
    // final dual tolerance is in force in an unscaled clean-up of a refuted
    // optimum.
    Real reach_gain_tol = kInf;
    // The rows' primal tolerance: kPrimalTol, until the final clean-up applies
    // final_primal_tolerance (#695), at most once per pass and for at most
    // final_primal_tolerance_iter_limit iterations from final_primal_tol_start.
    const bool final_primal_tol_on =
        options_.final_primal_tolerance > 0.0 && options_.final_primal_tolerance < kPrimalTol &&
        options_.final_primal_tolerance_iter_limit > 0 && !box_phase1_pass_;
    bool final_primal_tol_applied = false;
    Real leaving_primal_tol = kPrimalTol;
    Int final_primal_tol_start = 0;
    // The basis optimal to kPrimalTol that the tolerance was applied to. Its
    // pivots can carry a miss past kPrimalTol before the tolerance is given
    // up, so from then on an Infeasible without a proof goes back to it.
    struct LoosePoint {
        std::vector<Real> primal, dual, reduced_cost;
        std::vector<BasisStatus> var_status;
        std::vector<Index> basis, nonbasic, basis_pos, nonbasic_pos;
    };
    std::optional<LoosePoint> loose_optimum;
    // Whether a row violated by `viol` at basic value xk is so by round-off on
    // the value alone, a few ulp, within kPrimalTol: not worth a pivot. No
    // wider: at 1e-12 of the value it left misses that cost the objective
    // (#599's seed 184074).
    const auto violatedByRoundOff = [](Real viol, Real xk) {
        constexpr Real kUlps = 16.0 * std::numeric_limits<Real>::epsilon();
        return viol <= std::min(kPrimalTol, kUlps * std::abs(xk));
    };
    // Whether a basic value misses its true bound by more than
    // final_primal_tolerance and by more than round-off on the value.
    auto basicsMissFinalTol = [&]() -> bool {
        chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(num_rows_));
        for (Index i = 0; i < num_rows_; ++i) {
            const Index bk = basis_[i];
            const Real xk = primal_[bk];
            const auto bs = static_cast<std::size_t>(bk);
            const Real miss = std::max(base_var_lower[bs] - xk, xk - base_var_upper[bs]);
            if (miss > options_.final_primal_tolerance && !violatedByRoundOff(miss, xk)) {
                return true;
            }
        }
        return false;
    };

    auto saturatingIncrement = [](Int& value) {
        if (value < std::numeric_limits<Int>::max()) {
            ++value;
        }
    };
    // Hyper-sparse pivot-row ("row price") assembly, #131.
    //
    // alpha = rho^T A with alpha_{n+i} = -rho_i. The sparse kernel walks only
    // the BTRAN support of rho; the dense kernel scans all m rows. Three gates
    // decide, all lifted from the EMA-density-guided switching used by the LU
    // hyper-sparse solves (SparseLU::kHyperSparseMaxDensity, kEmaAlpha):
    //   1. This iteration's measured BTRAN output density must be below
    //      kRowPriceMaxDensity.
    //   2. The EMA of recent assembled alpha-row densities must also be below
    //      it. LU predicts a stage's density from history because it is not
    //      known before the stage runs; the same applies here, where a thin
    //      rho can still scatter into a near-dense alpha row and the scatter,
    //      not the walk, then dominates. Until history exists (first assembly
    //      of a solve) only gate 1 applies, matching the LU ternary.
    //   3. Mid-assembly fill-in: if alpha crosses kRowPriceFillInFactor times
    //      the density budget while the sparse walk is running, the walk is
    //      abandoned and the dense scan finishes the remaining rows.
    //
    // The support is walked in ascending row order, so the sparse kernel
    // accumulates in exactly the order the dense kernel does. That makes the
    // two kernels agree entry-for-entry and lets a mid-assembly bail-out
    // resume the dense scan at the first row the walk has not yet reached.
    auto buildPivotRowAlphaFromWork = [&]() {
        // Charge: the old row's clear, and below the assembly.
        if (options_.row_price_untracked &&
            pivot_row_alpha.touched().size() * 2 > static_cast<std::size_t>(numVars())) {
            chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(numVars()));
            pivot_row_alpha.clearDense();
        } else {
            chargeWork(ActualWorkStats::RowPrice, pivot_row_alpha.touched().size());
            pivot_row_alpha.clear();
        }
        pivot_row_structurals = 0;
        // The work this assembly does, charged under row_price_actual_work:
        // one unit per row visited (an abandoned sparse walk's rows and the
        // dense scan that resumes after it both count), plus each accumulated
        // row's nonzeros and its slack entry.
        uint64_t assembly_work = 0;
        // Over the nonbasic columns only (#549): each row's nonbasic part is
        // in its own order, so the sum is the full scan's, less the basic
        // columns' terms.
        const NonbasicRowMatrix* nb_rows =
            options_.row_price_nonbasic_only ? &nonbasicRows() : nullptr;

        auto accumulateRow = [&](Index i) {
            ++assembly_work;
            const Real rho_i = btran_work[i];
            if (std::abs(rho_i) < kZeroTol) {
                return;
            }
            auto rv = nb_rows != nullptr ? nb_rows->nonbasicRow(i) : matrix_.row(i);
            assembly_work += static_cast<uint64_t>(rv.size()) + 1;
            const std::size_t touched_before = pivot_row_alpha.touched().size();
            // Four entries at a time where the build has AVX2 (#857) or, with
            // MIPX_SIMD_ISA=neon, NEON (#933): the scalar loop's row and
            // support order, bit for bit. Without a vector type the call is
            // the scalar loop out of line, 2 % slower in all on the long
            // recordings (#894).
            if constexpr (simd::kHasNativeReal4) {
                addScaledSimd(pivot_row_alpha, rho_i, rv.indices, rv.values);
            } else {
                pivot_row_alpha.addScaled(rho_i, rv.indices, rv.values);
            }
            pivot_row_structurals += pivot_row_alpha.touched().size() - touched_before;
            const Index slack = num_cols_ + i;
            if (nb_rows == nullptr || nonbasic_pos_[slack] >= 0) {
                pivot_row_alpha.set(slack, -rho_i);
            }
        };

        const std::span<const Index> touched_rows = btran_work.touched();
        const Real btran_density =
            num_rows_ > 0 ? static_cast<Real>(touched_rows.size()) / static_cast<Real>(num_rows_)
                          : 1.0;
        const Real predicted_density = row_price_stats_.ema_alpha_density;
        const bool use_sparse_row_support =
            !options_.force_dense_pivot_row && !touched_rows.empty() &&
            btran_density < kRowPriceMaxDensity &&
            (predicted_density <= 0.0 || predicted_density < kRowPriceMaxDensity);

        // First row not yet accumulated; the dense scan resumes here.
        Index dense_scan_from = 0;
        bool completed_sparse = false;
        if (use_sparse_row_support) {
            btran_work.sortTouched();
            // Floor of 1: on models narrower than a handful of columns the
            // budget truncates to zero, which would report every sparse
            // assembly as a fill-in fallback after its first row.
            const auto fill_in_limit = std::max<std::size_t>(
                1, static_cast<std::size_t>(kRowPriceFillInFactor * kRowPriceMaxDensity *
                                            static_cast<Real>(numVars())));
            completed_sparse = true;
            for (Index i : touched_rows) {
                accumulateRow(i);
                if (pivot_row_alpha.touched().size() > fill_in_limit) {
                    dense_scan_from = i + 1;
                    completed_sparse = false;
                    ++row_price_stats_.fill_in_fallbacks;
                    break;
                }
            }
        }
        if (!completed_sparse && options_.row_price_untracked &&
            predicted_density > kRowPriceUntrackedMinDensity) {
            // Most entries end up touched, so sum without listing them and
            // list them at the end (#894): ascending, and without those that
            // cancelled to zero. The ratio test and the updates read a row
            // this full by variable, so the list's order shows only where the
            // prediction missed. The counts below leave the cancelled out too.
            ++row_price_stats_.untracked_assemblies;
            Real* const alpha = pivot_row_alpha.data();
            for (Index i = dense_scan_from; i < num_rows_; ++i) {
                ++assembly_work;
                const Real rho_i = btran_work[i];
                if (std::abs(rho_i) < kZeroTol) {
                    continue;
                }
                const auto rv = nb_rows != nullptr ? nb_rows->nonbasicRow(i) : matrix_.row(i);
                assembly_work += static_cast<uint64_t>(rv.size()) + 1;
                addScaledUntracked(alpha, rho_i, rv.indices, rv.values);
                const Index slack = num_cols_ + i;
                if (nb_rows == nullptr || nonbasic_pos_[slack] >= 0) {
                    alpha[slack] = -rho_i;
                }
            }
            std::vector<Index>& touched = pivot_row_alpha.touchedMut();
            touched.resize(static_cast<std::size_t>(numVars()) + 8);
            touched.resize(
                static_cast<std::size_t>(nonzeroIndices(alpha, numVars(), touched.data())));
            pivot_row_structurals = static_cast<std::size_t>(
                std::ranges::lower_bound(touched, num_cols_) - touched.begin());
            chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(numVars()));
        } else if (!completed_sparse) {
            for (Index i = dense_scan_from; i < num_rows_; ++i) {
                accumulateRow(i);
            }
        }

        // Alpha computation. By default every assembly is charged the whole
        // matrix, whichever kernel ran (#378 keeps that until benchmarked).
        work_.count(options_.row_price_actual_work ? assembly_work
                                                   : static_cast<uint64_t>(matrix_.numNonzeros()));
        // The second counter always takes the assembly's own work.
        chargeWork(ActualWorkStats::RowPrice, assembly_work);
        lapWork(ActualWorkStats::RowPrice);
        if (completed_sparse) {
            ++row_price_stats_.sparse_assemblies;
        } else {
            ++row_price_stats_.dense_assemblies;
        }
        // Density history for the next assembly's gate 2.
        const Real alpha_density = static_cast<Real>(pivot_row_alpha.touched().size()) /
                                   static_cast<Real>(std::max<Index>(numVars(), 1));
        row_price_stats_.ema_alpha_density =
            kRowPriceEmaAlpha * alpha_density +
            (1.0 - kRowPriceEmaAlpha) * row_price_stats_.ema_alpha_density;
    };
    auto resetPrimalFeasibleProgress = [&]() {
        primal_feasible_dual_progress_reference = kInf;
        primal_feasible_dual_stall_pivots = 0;
    };

    // The degenerate streak at the last activation or escalation, so each
    // escalation waits another bound_perturbation_stall_pivots.
    Int bound_perturb_streak_mark = 0;

    // While perturbed, pivots park nonbasic variables on the perturbed bounds
    // (lb + eps, ub - eps; lb - eps, ub + eps for the outward perturbation,
    // #425), and they stay there after the perturbation comes
    // off mid-solve: moving them back at once would undo the progress the
    // perturbation bought. snapNonbasicToBounds() moves each back onto its
    // true bound, so the basis is a vertex of the model again, before the
    // solve accepts an optimum and when it stops; the caller then recomputes
    // the basic primals (it returns true when it moved anything).
    bool nonbasic_off_bounds = false;
    // The outward perturbation (#425) goes on at most once per call of this
    // function (one solve() may make up to three: warm, cold fallback,
    // unscaled clean-up), so a cleanup that returns to the primal phase does
    // not perturb again.
    bool outward_perturbation_applied = false;
    // An outward perturbation (#425, #426) has been on in this call, so a
    // fixed variable may sit nonbasic at a widened bound.
    bool outward_perturbation_used = false;
    const bool stall_outward =
        options_.enable_bound_perturbation && options_.bound_perturbation_outward;
    // Every pivot (a primal bound flip included) moves the decaying count.
    auto countStallPivot = [&](bool degenerate) {
        if (degenerate) {
            saturatingIncrement(stall_cycle_count);
        } else {
            stall_cycle_count /= 2;
        }
    };
    auto countPrimalStallPivot = [&](bool degenerate) {
        countStallPivot(degenerate);
        if (degenerate) {
            saturatingIncrement(primal_stall_cycle_count);
        } else {
            primal_stall_cycle_count /= 2;
        }
    };

    auto clearBoundPerturbation = [&]() {
        if (!bound_perturb_active_) {
            return;
        }
        bound_perturb_active_ = false;
        bound_perturb_outward_ = false;
        row_bounds_valid = false;
        std::fill(lower_bound_perturb_.begin(), lower_bound_perturb_.end(), 0.0);
        std::fill(upper_bound_perturb_.begin(), upper_bound_perturb_.end(), 0.0);
        chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(lower_bound_perturb_.size() +
                                                                      upper_bound_perturb_.size()));
    };

    auto snapNonbasicToBounds = [&]() -> bool {
        if (!nonbasic_off_bounds) {
            return false;
        }
        nonbasic_off_bounds = false;
        chargeWork(ActualWorkStats::Other, nonbasic_.size());
        for (Index k : nonbasic_) {
            const std::size_t ks = static_cast<std::size_t>(k);
            // The outward perturbation widens fixed variables too (HiGHS
            // does, for basic ones), so one that left the basis while it was
            // on carries AtLower or AtUpper: it is Fixed again.
            if (outward_perturbation_used && base_var_lower[ks] == base_var_upper[ks] &&
                (var_status_[k] == BasisStatus::AtLower ||
                 var_status_[k] == BasisStatus::AtUpper)) {
                var_status_[k] = BasisStatus::Fixed;
            }
            switch (var_status_[k]) {
                case BasisStatus::AtLower:
                case BasisStatus::Fixed:
                    primal_[k] = base_var_lower[ks];
                    break;
                case BasisStatus::AtUpper:
                    primal_[k] = base_var_upper[ks];
                    break;
                default:
                    break;
            }
        }
        return true;
    };

    // Activate or escalate bound perturbation using problem-adapted magnitudes.
    // level_override >= 0 forces a specific escalation level.
    auto activateBoundPerturbation = [&](Int level_override = -1) -> bool {
        if (!options_.enable_bound_perturbation) {
            return false;
        }
        if (options_.bound_perturbation_magnitude <= 0.0) {
            return false;
        }

        const Int level = (level_override >= 0) ? level_override : bound_perturb_level_;
        if (!bound_perturb_active_) {
            // Fresh activation: check activation budget.
            if (options_.bound_perturbation_max_activations >= 0 &&
                bound_perturb_activations_ >= options_.bound_perturbation_max_activations) {
                return false;
            }
        }

        // Compute level multiplier: initial_scale * expand_factor^level.
        const Real initial_scale = std::max(1e-6, options_.bound_perturbation_initial_scale);
        const Real expand_factor = std::max(1.0, options_.bound_perturbation_expand_factor);
        Real level_mult = initial_scale;
        for (Int i = 0; i < level; ++i) {
            level_mult *= expand_factor;
        }

        const Index n = numVars();
        lower_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
        upper_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
        chargeWork(ActualWorkStats::Other, 3 * num_vars_u);  // the zeroing, the loop

        for (Index k = 0; k < n; ++k) {
            const std::size_t ks = static_cast<std::size_t>(k);
            const Real lb = base_var_lower[ks];
            const Real ub = base_var_upper[ks];
            if (lb == -kInf && ub == kInf) {
                continue;
            }

            Real eps = var_perturb_base[ks] * level_mult;
            if (eps <= kZeroTol) {
                continue;
            }

            if (lb != -kInf && ub != kInf) {
                const Real width = ub - lb;
                if (width <= 4.0 * kPrimalTol) {
                    continue;
                }
                eps = std::min(eps, 0.25 * width);
                lower_bound_perturb_[k] = eps;
                upper_bound_perturb_[k] = eps;
            } else if (lb != -kInf) {
                lower_bound_perturb_[k] = eps;
            } else if (ub != kInf) {
                upper_bound_perturb_[k] = eps;
            }
        }

        if (!bound_perturb_active_) {
            ++bound_perturb_activations_;
        }
        bound_perturb_active_ = true;
        row_bounds_valid = false;
        nonbasic_off_bounds = true;
        bound_perturb_level_ = level;
        return true;
    };

    // The a priori outward perturbation (#425), after HiGHS's
    // HEkk::initialiseBound for its primal simplex: each finite bound v moves
    // outward by base * expand_factor^level * r_k * max(1, |v|), r_k in
    // [0, 1) from a fixed-seed hash of k. Widening keeps a feasible basis
    // feasible, and nonbasics stay where they are (inside the wider box), so
    // no primal value moves; a variable that leaves the basis while it is on
    // is parked on its widened bound, which snapNonbasicToBounds() undoes.
    auto activateOutwardBoundPerturbation = [&](Int level) -> bool {
        const Real base = options_.primal_bound_perturbation_base;
        if (!(base > 0.0)) {
            return false;
        }
        const Real expand_factor = std::max(1.0, options_.bound_perturbation_expand_factor);
        Real scale = base;
        for (Int i = 0; i < level; ++i) {
            scale *= expand_factor;
        }
        const Index n = numVars();
        lower_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
        upper_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
        chargeWork(ActualWorkStats::Other, 3 * num_vars_u);  // the zeroing, the loop
        for (Index k = 0; k < n; ++k) {
            const std::size_t ks = static_cast<std::size_t>(k);
            // splitmix64 of k: r in [0, 1), the same on every solve.
            uint64_t z = static_cast<uint64_t>(k) + 0x9e3779b97f4a7c15ull;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= z >> 31;
            const Real r = static_cast<Real>(z >> 11) * 0x1.0p-53;
            const Real lb = base_var_lower[ks];
            const Real ub = base_var_upper[ks];
            if (var_status_[k] == BasisStatus::Fixed) {
                continue;  // nonbasic and fixed: it never enters (HiGHS skips it too)
            }
            if (lb != -kInf) {
                lower_bound_perturb_[ks] = -scale * r * std::max(1.0, std::abs(lb));
            }
            if (ub != kInf) {
                upper_bound_perturb_[ks] = -scale * r * std::max(1.0, std::abs(ub));
            }
        }
        bound_perturb_active_ = true;
        bound_perturb_outward_ = true;
        row_bounds_valid = false;
        outward_perturbation_used = true;
        nonbasic_off_bounds = true;
        bound_perturb_level_ = level;
        return true;
    };

    // Feasibility of the current basis for the unperturbed LP: every basic
    // within its true bounds, every nonbasic's reduced cost of the right sign.
    auto basicsWithinBaseBounds = [&]() -> bool {
        chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(num_rows_));
        for (Index i = 0; i < num_rows_; ++i) {
            const Index bk = basis_[i];
            const Real xk = primal_[bk];
            const std::size_t bs = static_cast<std::size_t>(bk);
            if (xk < base_var_lower[bs] - kPrimalTol || xk > base_var_upper[bs] + kPrimalTol) {
                return false;
            }
        }
        return true;
    };
    // Held to the entering scan's tolerance: kDualTol, or the final one once
    // applied (#608).
    auto nonbasicsDualFeasible = [&]() -> bool {
        chargeWork(ActualWorkStats::Other, nonbasic_.size());
        const Real td = entering_dual_tol;
        for (Index k : nonbasic_) {
            const Real rc = reduced_cost_[k];
            const BasisStatus st = var_status_[k];
            if ((st == BasisStatus::AtLower && rc < -td) ||
                (st == BasisStatus::AtUpper && rc > td) ||
                (st == BasisStatus::Free && std::abs(rc) > td)) {
                return false;
            }
        }
        return true;
    };
    auto basisOptimalForBaseBounds = [&]() -> bool {
        return basicsWithinBaseBounds() && nonbasicsDualFeasible();
    };

    // A stall's first activation (#426's outward mode or the inward one),
    // within bound_perturbation_max_activations.
    auto activateStallBoundPerturbation = [&]() -> bool {
        if (!stall_outward) {
            return activateBoundPerturbation(0);
        }
        if (options_.bound_perturbation_max_activations >= 0 &&
            bound_perturb_activations_ >= options_.bound_perturbation_max_activations) {
            return false;
        }
        if (!activateOutwardBoundPerturbation(0)) {
            return false;
        }
        ++bound_perturb_activations_;
        return true;
    };

    // Escalate perturbation to the next level if degeneracy persists.
    auto escalateBoundPerturbation = [&]() -> bool {
        const Int max_level = std::max<Int>(0, options_.bound_perturbation_max_level);
        if (bound_perturb_level_ >= max_level) {
            return false;
        }
        if (bound_perturb_outward_) {
            return activateOutwardBoundPerturbation(bound_perturb_level_ + 1);
        }
        return activateBoundPerturbation(bound_perturb_level_ + 1);
    };

    // Log header.
    if (verbose_) {
        std::printf("%-7s  %9s  %20s  %11s  %9s\n", "Method", "Iteration", "Objective",
                    "Primal.NInf", "Time");
    }

#ifdef MIPX_HAS_TBB
    auto sipThreadGatePass = [&]() -> bool {
        Int need = std::max<Int>(1, options_.sip_parallel_min_threads);
        return static_cast<Int>(tbb::this_task_arena::max_concurrency()) >= need;
    };
#endif

    // The objective cutoff (#889), in internal units: minimizing, no offset.
    // The proof costs a BTRAN and a pass over the matrix, so it waits for an
    // estimate, the objective of the basic solution at the working costs: kept
    // up by the dual pivots, and taken afresh every kCutoffSyncPivots
    // iterations (shifts, primal pivots and drift move it) and before a proof.
    struct ObjectiveCutoffCheck {
        Real cutoff = kInf;   // kInf: off
        Real trigger = kInf;  // the estimate a proof waits for
        Real estimate = -kInf;
        Real bound = -kInf;  // what the last proof proved
        Int synced_at = -1;  // the iteration of the last fresh estimate
        Int next_proof = 0;  // and the first one that may try a proof
        Int wait = kCutoffProofWait;
    } cutoff_check;
    if (objective_cutoff_ && !box_phase1_pass_) {
        const Real above_offset = *objective_cutoff_ - obj_offset_;
        cutoff_check.cutoff = sense_ == Sense::Maximize ? -above_offset : above_offset;
        cutoff_check.trigger = cutoff_check.cutoff;
    }
    const bool cutoff_on = cutoff_check.cutoff < kInf;
    auto syncCutoffEstimate = [&]() {
        Real obj = 0.0;
        for (Index j = 0; j < num_cols_; ++j) {
            obj += obj_[static_cast<std::size_t>(j)] * primal_[static_cast<std::size_t>(j)];
        }
        chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(num_cols_));
        cutoff_check.estimate = obj;
        cutoff_check.synced_at = iterations_;
    };
    // Whether the current basis proves the cutoff; its multipliers and reduced
    // costs for the true costs are then dual_ and reduced_cost_.
    auto cutoffProved = [&]() -> bool {
        auto& cc = cutoff_check;
        if (cc.synced_at < 0 || iterations_ - cc.synced_at >= kCutoffSyncPivots) {
            syncCutoffEstimate();
        }
        if (!(cc.estimate >= cc.trigger) || iterations_ < cc.next_proof) {
            return false;
        }
        if (cc.synced_at != iterations_) {
            syncCutoffEstimate();
            if (!(cc.estimate >= cc.trigger)) {
                return false;
            }
        }
        std::vector<Real> y;
        std::vector<Real> d;
        cc.bound = dualBound(obj_at_entry, y, d);
        if (cc.bound >= cc.cutoff) {
            dual_ = std::move(y);
            reduced_cost_ = std::move(d);
            return true;
        }
        // The shifts and the perturbation hold the estimate above what the
        // true costs prove. Wait for it to rise by as much, and for longer
        // each time.
        cc.next_proof = iterations_ + cc.wait;
        cc.wait = std::min(2 * cc.wait, kCutoffProofMaxWait);
        cc.trigger =
            cc.bound > -kInf ? cc.cutoff + std::max(0.0, cc.estimate - cc.bound) : cc.cutoff;
        return false;
    };

    // Main dual simplex loop.
    while (iterations_ < iter_limit_) {
        ++loop_pass;
        lapWork(ActualWorkStats::Other);
        // Track work at iteration start for DSE cost/benefit analysis.
        double iter_work_start = work_.units();
        double iter_lu_work_start = lu_.workUnits().units();

        if (deadline.passed()) {
            status_ = stoppedStatus(deadline);
            break;
        }
        if (!setup_work_taken_) {
            setup_work_taken_ = true;
            setup_work_ = actual_work_open_ ? solveWorkSoFar() : 0;
        }
        if (workLimitReached()) {
            status_ = Status::IterLimit;
            break;
        }

        // The final dual tolerance's budget (#685): once it is spent, the
        // entering scan goes back to kDualTol, and the pass stops Optimal at
        // the first basis optimal to it.
        if (entering_dual_tol < kDualTol &&
            iterations_ - final_dual_tol_start >=
                std::max<Int>(0, options_.final_dual_tolerance_iter_limit)) {
            entering_dual_tol = kDualTol;
            reach_gain_tol = kInf;
            ++degeneracy_stats_.final_dual_budget_exhausted;
        }
        // The final primal tolerance's budget (#695), likewise.
        if (leaving_primal_tol < kPrimalTol &&
            iterations_ - final_primal_tol_start >= options_.final_primal_tolerance_iter_limit) {
            leaving_primal_tol = kPrimalTol;
            need_infeasible_rebuild = true;
            ++degeneracy_stats_.final_primal_budget_exhausted;
        }

        // Cleanup phase budget: once it is exhausted, either accept the
        // basis (optimal for the unperturbed LP) or leave cleanup.
        if (in_cleanup_phase) {
            --cleanup_iters_remaining;
            if (cleanup_iters_remaining <= 0) {
                if (has_cost_perturb || has_cost_shift) {
                    // The cleanup's dual pivots shifted costs (a zero step,
                    // correctDualInfeasibilities at a refactor): the basis
                    // is optimal only for the shifted costs. Leave cleanup
                    // and let the main loop take the shifts off.
                    in_cleanup_phase = false;
                } else {
                    // Budget exhausted, with reduced costs priced from fresh
                    // duals if the ray guard priced a column out since the
                    // last ones (#319). Accept the basis only if it is
                    // optimal for the unperturbed LP (#426); otherwise leave
                    // cleanup and let the main loop finish the solve.
                    if (guard_fired_since_duals) {
                        guard_fired_since_duals = false;
                        computeDuals();
                    }
                    in_cleanup_phase = false;
                    if (!bound_perturb_active_ && !nonbasic_off_bounds &&
                        basisOptimalForBaseBounds()) {
                        // With the final dual or primal tolerance still to
                        // apply (#608, #695), the main loop's own Optimal
                        // exit applies it first.
                        if ((!final_dual_tol_on || final_dual_tol_applied) &&
                            (!final_primal_tol_on || final_primal_tol_applied)) {
                            ++degeneracy_stats_.cleanup_budget_exhausted;
                            status_ = Status::Optimal;
                            break;
                        }
                    } else {
                        ++degeneracy_stats_.cleanup_budget_rejected;
                    }
                    need_infeasible_rebuild = true;
                }
            }
        }

        if (bound_perturb_active_) {
            const std::size_t expected = static_cast<std::size_t>(numVars());
            if (lower_bound_perturb_.size() != expected ||
                upper_bound_perturb_.size() != expected) {
                status_ = Status::Error;
                break;
            }
            if (degenerate_pivot_streak == 0) {
                if (bound_perturb_outward_) {
                    // The outward perturbation stays until the optimum; the
                    // next escalation waits for a new stall (in the outward
                    // mode, #426, the mark follows the decaying count below).
                    if (!stall_outward) {
                        bound_perturb_streak_mark = 0;
                    }
                } else {
                    // Degeneracy resolved: de-activate perturbation.
                    clearBoundPerturbation();
                    bound_perturb_level_ = 0;
                    need_infeasible_rebuild = true;
                }
            }
        }
        // The outward mode (#426) counts the stall on its decaying count, the
        // others on the streak.
        const Int stall_count = stall_outward ? stall_cycle_count : degenerate_pivot_streak;
        if (stall_outward) {
            // The mark follows the count down, so an escalation waits for
            // bound_perturbation_stall_pivots more than the lowest count since
            // the last activation or escalation.
            bound_perturb_streak_mark = std::min(bound_perturb_streak_mark, stall_count);
        }
        if ((options_.enable_bound_perturbation || bound_perturb_outward_) &&
            options_.bound_perturbation_stall_pivots > 0 &&
            stall_count >= options_.bound_perturbation_stall_pivots) {
            if (!bound_perturb_active_) {
                // First activation at level 0.
                if (activateStallBoundPerturbation()) {
                    ++degeneracy_stats_.bound_perturbation_activations;
                    bound_perturb_streak_mark = stall_count;
                    in_cleanup_phase = false;
                    need_infeasible_rebuild = true;
                }
            } else if (stall_count - bound_perturb_streak_mark >=
                       options_.bound_perturbation_stall_pivots) {
                // Degeneracy persists despite perturbation: escalate one
                // level per further bound_perturbation_stall_pivots.
                bound_perturb_streak_mark = stall_count;
                if (escalateBoundPerturbation()) {
                    ++degeneracy_stats_.bound_perturbation_escalations;
                    need_infeasible_rebuild = true;
                }
            }
        }

        // The stall-triggered cost perturbation (#427). Only nonbasic costs
        // move, each toward the side that keeps its reduced cost dual
        // feasible, so only those reduced costs change, and no dual but that
        // of a moved logical's row. It joins cost_perturb and comes off with
        // it. Zero steps in a cleanup, where it does not fire, are not
        // counted. The hard-stall guard (#640) fires it at a longer run,
        // without the option, in a pass that got no perturbation at entry.
        // With every cost zero (#805) every step is zero until it fires,
        // stalled or not, so there a cold start waits for rows + columns of
        // them. A warm one does not (#1096).
        if (in_cleanup_phase) {
            stall_cost_streak = 0;
        }
        const Int hard_stall_pivots =
            zero_cost_base && cold_start
                ? std::max<Int>(options_.cost_perturbation_hard_stall_pivots, numVars())
                : options_.cost_perturbation_hard_stall_pivots;
        const bool stall_cost_opt_in = options_.enable_stall_cost_perturbation &&
                                       options_.cost_perturbation_stall_pivots > 0 &&
                                       stall_cost_streak >= options_.cost_perturbation_stall_pivots;
        const bool stall_cost_guard = !initial_cost_perturb &&
                                      options_.cost_perturbation_hard_stall_pivots > 0 &&
                                      stall_cost_streak >= hard_stall_pivots;
        // With the activations used up, only a run of rows + columns zero steps
        // more fires it, at the last one's size and with the logicals (#1078).
        const Int stall_cost_max_activations = options_.cost_perturbation_stall_max_activations;
        const bool stall_cost_spent = stall_cost_activations >= stall_cost_max_activations;
        const bool stall_cost_backstop =
            stall_cost_spent && stall_cost_max_activations > 0 &&
            options_.stall_cost_perturbation_logicals &&
            stall_cost_streak >=
                std::max<Int>(options_.cost_perturbation_hard_stall_pivots, numVars());
        if ((stall_cost_opt_in || stall_cost_guard) &&
            options_.cost_perturbation_multiplier > 0.0 && !in_cleanup_phase &&
            (!stall_cost_spent || stall_cost_backstop)) {
            stall_cost_streak = 0;
            const Real base = costPerturbationBase(/*stalled=*/true) *
                              std::pow(10.0, stall_cost_spent ? stall_cost_max_activations - 1
                                                              : stall_cost_activations);
            ++stall_cost_activations;
            bool moved = false;
            for (Index k : nonbasic_) {
                const bool logical = k >= num_cols_;
                if ((logical && !stall_cost_spent) || base <= 0.0) {
                    continue;
                }
                const Real lb = logical ? row_lower_[k - num_cols_] : col_lower_[k];
                const Real ub = logical ? row_upper_[k - num_cols_] : col_upper_[k];
                const BasisStatus st = var_status_[k];
                Real delta = 0.0;
                if (st == BasisStatus::AtLower && lb != -kInf && lb != ub) {
                    delta = costPerturbationSize(k, base);
                } else if (st == BasisStatus::AtUpper && ub != kInf && lb != ub) {
                    delta = -costPerturbationSize(k, base);
                } else {
                    continue;
                }
                if (logical) {
                    // Through its row, as in correctDualInfeasibilities: only
                    // its own reduced cost moves, which is its row's dual.
                    const Index i = k - num_cols_;
                    const auto rv = matrix_.row(i);
                    for (Index p = 0; p < rv.size(); ++p) {
                        addCostShift(rv.indices[p], delta * rv.values[p]);
                    }
                    chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(rv.size()));
                    dual_[i] += delta;
                } else {
                    addCostShift(k, delta);
                }
                reduced_cost_[k] += delta;
                moved = true;
            }
            if (moved) {
                ++degeneracy_stats_.stall_cost_perturbations;
            }
        }

        const bool restart_budget_ok = (options_.stall_restart_max_restarts < 0) ||
                                       (stall_restart_count < options_.stall_restart_max_restarts);
        if (options_.enable_stall_restart && options_.stall_restart_pivots > 0 &&
            degenerate_pivot_streak >= options_.stall_restart_pivots && restart_budget_ok) {
            clearBoundPerturbation();
            bound_perturb_level_ = 0;
            stall_cycle_count = 0;
            primal_stall_cycle_count = 0;
            clearCostShifts();
            ++basis_epoch;
            setupCrashBasis();
            runTriangularCrash();
            if (!factorBasis(&RefactorStats::stall_restart)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            applyCostShifts();
            need_infeasible_rebuild = true;

            ++stall_restart_count;
            degenerate_pivot_streak = 0;
            recheck_row = -1;
            best_pinf_count = std::numeric_limits<Int>::max();
            iters_since_pinf_improve = 0;
            resetPrimalFeasibleProgress();
            primal_feasible_pivots_since_refactor = 0;
            ++degeneracy_stats_.retry_iterations;
            ++iterations_;
            continue;
        }

        // Log every kLogFrequency iterations.
        if (verbose_ && iterations_ % kLogFrequency == 0) {
            // Compute current objective.
            Real obj_val = 0.0;
            for (Index k = 0; k < numVars(); ++k) {
                obj_val += varCost(k) * primal_[k];
            }

            // Count primal infeasibilities (number of infeasible rows).
            Int pinf_count = 0;
            for (Index i = 0; i < num_rows_; ++i) {
                Index k = basis_[i];
                Real xk = primal_[k];
                Real lb = varLower(k);
                Real ub = varUpper(k);
                if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
                    ++pinf_count;
                }
            }
            double solve_elapsed =
                std::chrono::duration<double>(SolveClock::now() - solve_start_).count();
            std::printf("%-7s  %9d  %20.10e  %11d  %7.2fs\n", "Dual", iterations_, obj_val,
                        pinf_count, solve_elapsed);
        }

#ifdef MIPX_HAS_TBB
        bool sip_numerical_gate = true;
        if (options_.sip_parallel_disable_on_stall && options_.sip_parallel_stall_pivots > 0 &&
            degenerate_pivot_streak >= options_.sip_parallel_stall_pivots) {
            sip_numerical_gate = false;
        }
#endif

        bool use_dual_perturbation =
            options_.enable_dual_perturbation && options_.dual_perturbation_stall_pivots > 0 &&
            degenerate_pivot_streak >= options_.dual_perturbation_stall_pivots;
        if (use_dual_perturbation) {
            pricing_reduced_cost.clear();
            for (Index k : nonbasic_) {
                Real rc = reduced_cost_[k];
                const uint32_t hash = static_cast<uint32_t>(k + 1) * 2654435761u;
                const Real weight = 1.0 + static_cast<Real>((hash >> 22) & 0x3ff) / 1024.0;
                const Real eps = options_.dual_perturbation_magnitude * weight;
                const BasisStatus st = var_status_[k];
                if (st == BasisStatus::AtLower) {
                    rc += eps;
                } else if (st == BasisStatus::AtUpper) {
                    rc -= eps;
                } else if (st == BasisStatus::Free) {
                    rc += ((k & 1) ? eps : -eps);
                }
                pricing_reduced_cost.set(k, rc);
            }
        }
        auto reducedCostForPricing = [&](Index k) -> Real {
            if (!use_dual_perturbation) {
                return reduced_cost_[k];
            }
            return pricing_reduced_cost[k];
        };
        const Real* lower_perturb = bound_perturb_active_ ? lower_bound_perturb_.data() : nullptr;
        const Real* upper_perturb = bound_perturb_active_ ? upper_bound_perturb_.data() : nullptr;
        auto lowerBoundFast = [&](Index k) -> Real {
            Real lb = base_var_lower[static_cast<std::size_t>(k)];
            if (lower_perturb != nullptr) {
                lb += lower_perturb[static_cast<std::size_t>(k)];
            }
            return lb;
        };
        auto upperBoundFast = [&](Index k) -> Real {
            Real ub = base_var_upper[static_cast<std::size_t>(k)];
            if (upper_perturb != nullptr) {
                ub -= upper_perturb[static_cast<std::size_t>(k)];
            }
            return ub;
        };
        // A nonbasic column under the entering scan's tolerance that still
        // enters by its reach (#693): rc of the improving sign, beyond
        // kResolvableRelTol of its terms (c_k and a_ik y_i, or y_i for a
        // logical), and rc times the move to its far bound, unbounded when
        // there is none, past reach_gain_tol. Only while that is finite.
        auto reachEnters = [&](Index k, Real rc) -> bool {
            if (reach_gain_tol == kInf || rc == 0.0) {
                return false;
            }
            const BasisStatus st = var_status_[k];
            Real reach = kInf;
            if (st == BasisStatus::AtLower && rc < 0.0) {
                reach = upperBoundFast(k) - primal_[k];
            } else if (st == BasisStatus::AtUpper && rc > 0.0) {
                reach = primal_[k] - lowerBoundFast(k);
            } else if (st != BasisStatus::Free) {
                return false;
            }
            const Real abs_rc = std::abs(rc);
            if (abs_rc * reach <= reach_gain_tol || abs_rc <= kResolvableRelTol) {
                return false;
            }
            Real mag = k < num_cols_ ? std::abs(obj_[k]) : std::abs(dual_[k - num_cols_]);
            if (k < num_cols_) {
                const auto cv = matrix_.col(k);
                for (Index p = 0; p < cv.size(); ++p) {
                    mag = std::max(mag, std::abs(dual_[cv.indices[p]] * cv.values[p]));
                }
            }
            return abs_rc > kResolvableRelTol * std::max(1.0, mag);
        };

        auto rebuildRowBounds = [&]() {
            for (Index i = 0; i < num_rows_; ++i) {
                const Index k = basis_[i];
                row_lb[static_cast<std::size_t>(i)] = lowerBoundFast(k);
                row_ub[static_cast<std::size_t>(i)] = upperBoundFast(k);
            }
            row_bounds_valid = true;
            row_bounds_lo_shift = lower_perturb;
            row_bounds_up_shift = upper_perturb;
            ++merit_inputs_gen;
        };
        auto rowBoundsLive = [&]() {
            return row_bounds_valid && row_bounds_lo_shift == lower_perturb &&
                   row_bounds_up_shift == upper_perturb;
        };
        // After basis_[r] changed: refresh row r's copy, if the copy is live.
        auto refreshRowBounds = [&](Index r) {
            if (rowBoundsLive()) {
                const Index k = basis_[r];
                row_lb[static_cast<std::size_t>(r)] = lowerBoundFast(k);
                row_ub[static_cast<std::size_t>(r)] = upperBoundFast(k);
            }
        };
        // The row-indexed basic values, rebuilt if stale.
        auto liveRowX = [&]() -> Real* {
            if (!row_x_valid || row_x_epoch != primal_epoch_) {
                for (Index i = 0; i < num_rows_; ++i) {
                    row_x[static_cast<std::size_t>(i)] = primal_[basis_[i]];
                }
                row_x_valid = true;
                row_x_epoch = primal_epoch_;
                ++merit_inputs_gen;
            }
            return row_x.data();
        };
        // The numerator of CHUZR's score: the squared violation, or 0 for a
        // row within its tolerance, by the same branches scoreRow used (#561).
        // Selected by bit masks, not branches: the infeasibility update
        // stores it for every row it visits, where a branch on the row's
        // status mispredicts, and GCC turns ?: on doubles back into branches
        // (fit2p: +13% cycles). A masked-out operand, an infinite bound's
        // included, contributes +0.0, as the branches' 0.0 did.
        const Real row_tol = leaving_primal_tol;
        const auto rowMerit = [row_tol](Real xk, Real lb, Real ub) -> Real {
            const auto keep = [](bool c, Real v) -> std::uint64_t {
                return std::bit_cast<std::uint64_t>(v) & (std::uint64_t{0} - std::uint64_t{c});
            };
            const bool low = xk < lb - row_tol;
            const bool high = !low && xk > ub + row_tol;
            const Real viol = std::bit_cast<Real>(keep(low, lb - xk) | keep(high, xk - ub));
            return std::bit_cast<Real>(keep(viol > row_tol, viol * viol));
        };
        // After basis_[r] changed and its new basic value is set: refresh
        // row r's copy, if the copy is live.
        auto refreshRowX = [&](Index r) {
            if (row_x_valid && row_x_epoch == primal_epoch_) {
                row_x[static_cast<std::size_t>(r)] = primal_[basis_[r]];
            }
        };

        // Rebuild the full infeasible set by scanning all rows, and the
        // row-indexed bounds with it.
        auto rebuildInfeasibleSet = [&]() {
            infeasible_rows.clear();
            std::fill(infeasible_pos.begin(), infeasible_pos.end(), -1);
            rebuildRowBounds();
            const Real* rx = liveRowX();
            for (Index i = 0; i < num_rows_; ++i) {
                Real xk = rx[i];
                assert(xk == primal_[basis_[i]]);
                Real lb = row_lb[static_cast<std::size_t>(i)];
                Real ub = row_ub[static_cast<std::size_t>(i)];
                if (xk < lb - row_tol || xk > ub + row_tol) {
                    infeasible_pos[static_cast<std::size_t>(i)] =
                        static_cast<Index>(infeasible_rows.size());
                    infeasible_rows.push_back(i);
                    row_m[static_cast<std::size_t>(i)] = rowMerit(xk, lb, ub);
                }
            }
            row_m_gen = merit_inputs_gen;
            short_live = false;
            // Charge: the rows, once for their bounds and once for the scan
            // (not the fills, nor a stale row x's refresh).
            chargeWork(ActualWorkStats::Rebuild, 2 * static_cast<std::uint64_t>(num_rows_));
            lapWork(ActualWorkStats::Rebuild);
        };

        // Update infeasible tracking for rows whose primals changed, in the
        // given order. Uses the position map for O(1) swap-erase. The loop
        // reads through locals, not the closure's references, and takes a
        // data-dependent branch only on a status change: a call per row ran
        // at load latency on fit2p, where the pivot column and the flips
        // cover most rows (#555). The bounds (#558) and the values (#564)
        // come from the row-indexed copies, so nothing is gathered through
        // basis_.
        auto updateRowsInfeasibility = [&](std::span<const Index> rows) {
            if (!rowBoundsLive()) {
                rebuildRowBounds();
            }
            const Real* x = liveRowX();
            const Real* lo = row_lb.data();
            const Real* up = row_ub.data();
            Real* merit = row_m.data();
            Index* pos_of = infeasible_pos.data();
            // Charge: each row reclassified.
            chargeWork(ActualWorkStats::PrimalUpdate, rows.size());
            for (const Index i : rows) {
                const Real xk = x[i];
                const Real lb = lo[i];
                const Real ub = up[i];
                assert(xk == primal_[basis_[i]]);
                assert(lb == lowerBoundFast(basis_[i]) && ub == upperBoundFast(basis_[i]));
                const Index pos = pos_of[i];
                const bool was_infeasible = pos >= 0;
                const bool is_infeasible = (xk < lb - row_tol) | (xk > ub + row_tol);
                // Unconditional: the merit of a row outside the set is never read.
                merit[i] = rowMerit(xk, lb, ub);
                if (was_infeasible == is_infeasible) {
                    continue;
                }
                if (was_infeasible) {
                    // O(1) swap-erase: move the last element into the removed
                    // slot and update its position.
                    const Index last = infeasible_rows.back();
                    infeasible_rows[static_cast<std::size_t>(pos)] = last;
                    pos_of[last] = pos;
                    infeasible_rows.pop_back();
                    pos_of[i] = -1;
                } else {
                    pos_of[i] = static_cast<Index>(infeasible_rows.size());
                    infeasible_rows.push_back(i);
                }
            }
        };

        // Score the rows again on CHUZR's short list, once their merits and
        // weights are final (#841). Rows off the list are first tested without
        // the division, loosened by more than the rounding of either side, so
        // that it misses no row.
        auto noteShortRows = [&](std::span<const Index> rows) {
            const Real low_cutoff = short_cutoff * (1.0 - 1e-12);
            const Real* merit = row_m.data();
            const Real* weight = devex_weights_.data();
            const Index* pos_of = infeasible_pos.data();
            chargeWork(ActualWorkStats::Pricing, rows.size());
            for (const Index i : rows) {
                const Index slot = short_slot[static_cast<std::size_t>(i)];
                const bool infeasible = pos_of[i] >= 0;
                if (slot < 0 && (!infeasible || !(merit[i] >= low_cutoff * weight[i]))) {
                    continue;
                }
                const Real score = infeasible ? merit[i] / weight[i] : 0.0;
                if (score >= short_cutoff) {
                    if (slot >= 0) {
                        short_scores[static_cast<std::size_t>(slot)] = score;
                    } else {
                        short_slot[static_cast<std::size_t>(i)] =
                            static_cast<Index>(short_rows.size());
                        short_rows.push_back(i);
                        short_scores.push_back(score);
                    }
                } else if (slot >= 0) {
                    // Swap-erase.
                    const Index last = short_rows.back();
                    short_rows[static_cast<std::size_t>(slot)] = last;
                    short_scores[static_cast<std::size_t>(slot)] = short_scores.back();
                    short_slot[static_cast<std::size_t>(last)] = slot;
                    short_slot[static_cast<std::size_t>(i)] = -1;
                    short_rows.pop_back();
                    short_scores.pop_back();
                }
            }
        };

        // Deferred infeasible set rebuild (from bound perturbation or stall restart).
        if (need_infeasible_rebuild) {
            rebuildInfeasibleSet();
            need_infeasible_rebuild = false;
        }

        // The top of the loop (the iteration log, the limits) is not pricing.
        lapWork(ActualWorkStats::Other);
        // ---- CHUZR: Find leaving variable (Devex pricing) ----
        // Reinitialize after an untracked pivot or an invalid weight update,
        // even when there was no reinversion.
        if (retainDseWeights() && dse_active_ && !dse_weights_valid_ && !infeasible_rows.empty()) {
            initDseWeights();
        }
        Index leaving_row = -1;
        // This pass follows an empty ratio test's retry (#545).
        bool rechecking = false;
        Real max_score = 0.0;
        Int current_pinf_count = 0;

        // The bounds (#559) and the values (#564) come from the row-indexed
        // copies, the same values as lowerBoundFast/upperBoundFast and
        // primal_ of basis_[i].
        if (!rowBoundsLive()) {
            rebuildRowBounds();
        }
        const Real* chuzr_x = liveRowX();
        // The merit of row i, fresh from its value and bounds.
        auto freshMerit = [&](Index i) -> Real {
            const Real xk = chuzr_x[i];
            assert(xk == primal_[basis_[i]]);
            const Real lb = row_lb[static_cast<std::size_t>(i)];
            const Real ub = row_ub[static_cast<std::size_t>(i)];
            assert(lb == lowerBoundFast(basis_[i]) && ub == upperBoundFast(basis_[i]));
            return rowMerit(xk, lb, ub);
        };
        // A very large retained weight can underflow the score. The violated
        // row must still be eligible to leave.
        const bool underflow_floor = dse_active_ && retainDseWeights();
        auto scoreRow = [&](Index i) -> Real {
            const Real m = freshMerit(i);
            if (m > 0.0) {
                const Real score = m / devex_weights_[i];
                if (score == 0.0 && underflow_floor) {
                    return std::numeric_limits<Real>::min();
                }
                return score;
            }
            return 0.0;
        };

        // A rebuild of the values or bounds since the set's merits were
        // written: refresh them, on the rows the scan reads (#561).
        if (row_m_gen != merit_inputs_gen) {
            for (Index i : infeasible_rows) {
                row_m[static_cast<std::size_t>(i)] = freshMerit(i);
            }
            chargeWork(ActualWorkStats::Pricing, infeasible_rows.size());
            row_m_gen = merit_inputs_gen;
            short_live = false;
        }

        // Scan only the maintained infeasible set instead of all rows. By
        // default the score is scoreRow's: m / w, the same double as
        // viol * viol / w, and a row within tolerance (m == 0) scores 0 and is
        // never taken. chuzr_division_free compares instead (below).
        // The count is the whole set's even when the short list settles the
        // scan: work units pace the search and stay those of the full scan.
        work_.count(static_cast<uint64_t>(infeasible_rows.size()));  // pricing scan
        current_pinf_count = static_cast<Int>(infeasible_rows.size());
        // A short list of candidates (#841), after HiGHS's
        // HEkkDualRHS::createInfeasList, while there are many infeasible rows
        // and a pivot moves few. It holds every infeasible row whose score is
        // at least a cutoff, the scores' 500th largest (or 0.1% of them) when
        // it was built. Only the rows of a pivot's column and flips change
        // score, and they are checked against the cutoff as they do, so the
        // list stays complete; once no score in it reaches the cutoff, the
        // next full scan builds another. Unlike HiGHS's, the row chosen is
        // always the full scan's, ties included.
        const bool short_usable = !options_.chuzr_division_free && leaving_primal_tol >= kPrimalTol;
        if (!short_usable) {
            short_live = false;
        }
        if (short_live) {
            // The best row is on the list if its score reaches the cutoff,
            // and so is every row tied with it. The full scan takes the first
            // of those in the set's order.
            const std::size_t listed = short_rows.size();
            chargeWork(ActualWorkStats::Pricing, listed);
            chuzr_stats_.rows_scanned += static_cast<std::int64_t>(listed);
            // Eight lanes, as one running maximum waits on itself.
            std::array<Real, 8> best{};
            const Real* const scores = short_scores.data();
            std::size_t next = 0;
            for (; next + best.size() <= listed; next += best.size()) {
                for (std::size_t l = 0; l < best.size(); ++l) {
                    best[l] = scores[next + l] > best[l] ? scores[next + l] : best[l];
                }
            }
            for (; next < listed; ++next) {
                best[0] = std::max(best[0], scores[next]);
            }
            max_score = *std::max_element(best.begin(), best.end());
            Index leaving_pos = num_rows_;
            for (std::size_t s = 0; s < listed; ++s) {
                if (short_scores[s] == max_score) {
                    const Index pos = infeasible_pos[static_cast<std::size_t>(short_rows[s])];
                    if (pos < leaving_pos) {
                        leaving_row = short_rows[s];
                        leaving_pos = pos;
                    }
                }
            }
            if (leaving_row >= 0) {
                ++short_served;
                ++chuzr_stats_.short_scans;
            }
            if (leaving_row < 0 || listed > short_max_rows) {
                short_live = false;  // run out, or grown long
            }
        }
        const bool list_settled = leaving_row >= 0;
#ifndef NDEBUG
        const Index short_leaving_row = leaving_row;
        if (short_leaving_row >= 0) {
            max_score = 0.0;
            leaving_row = -1;
        }
        const bool full_scan = true;
#else
        const bool full_scan = !list_settled;
#endif
        if (full_scan) {
            const Real* merit = row_m.data();
            const Real* weight = devex_weights_.data();
            if (!list_settled) {  // not the Debug check of the list's choice
                chargeWork(ActualWorkStats::Pricing, infeasible_rows.size());
                ++chuzr_stats_.full_scans;
                chuzr_stats_.rows_scanned += static_cast<std::int64_t>(infeasible_rows.size());
            }
            if (leaving_primal_tol < kPrimalTol) {
                // The final primal tolerance (#695): the set holds every row
                // past it, those off by round-off on a large value too, which
                // no ray could prove. They stay in it and are never taken.
                for (const Index i : infeasible_rows) {
                    const auto ui = static_cast<std::size_t>(i);
                    const Real xk = chuzr_x[i];
                    if (violatedByRoundOff(std::max(row_lb[ui] - xk, xk - row_ub[ui]), xk)) {
                        continue;
                    }
                    const Real score = scoreRow(i);
                    if (score > max_score) {
                        max_score = score;
                        leaving_row = i;
                    }
                }
            } else if (options_.chuzr_division_free) {
                // m > best * w, dividing only on a new best (#562), as
                // HiGHS's chooseNormal. A row whose score underflows to 0 is
                // taken only under the floor and only while no row has
                // scored; the dividing scan, whose floored score is DBL_MIN,
                // would also let it replace a denormal best. Under the floor
                // the weights are finite (a
                // non-finite retained weight resets them all): with w = inf,
                // 0 * w is NaN and the row could never be taken.
                for (const Index i : infeasible_rows) {
                    const Real m = merit[i];
                    assert(m == freshMerit(i));
                    const Real w = weight[i];
                    assert(!underflow_floor || std::isfinite(w));
                    if (m > max_score * w) {
                        Real score = m / w;
                        if (score == 0.0) {
                            if (!underflow_floor) {
                                continue;
                            }
                            score = std::numeric_limits<Real>::min();
                        }
                        max_score = score;
                        leaving_row = i;
                    }
                }
            } else {
                for (const Index i : infeasible_rows) {
                    const Real m = merit[i];
                    assert(m == freshMerit(i));
                    Real score = m / weight[i];
                    if (score == 0.0 && m > 0.0 && underflow_floor) {
                        score = std::numeric_limits<Real>::min();
                    }
                    if (score > max_score) {
                        max_score = score;
                        leaving_row = i;
                    }
                }
            }
        }
#ifndef NDEBUG
        // Debug builds scan the whole set every time and check the list.
        assert(short_leaving_row < 0 || short_leaving_row == leaving_row);
#endif
        if (short_built && !short_live) {
            // The last list is gone, whatever dropped it.
            constexpr Int kShortMinServed = 16;
            constexpr Int kShortMaxWait = 1024;
            short_built = false;
            short_wait_next = short_served >= kShortMinServed
                                  ? 0
                                  : std::clamp(2 * short_wait_next, kShortMinServed, kShortMaxWait);
            short_wait = short_wait_next;
        }
        // HiGHS's thresholds (HEkkDualRHS::createInfeasList): a set over 500
        // rows and 1% of them all, and a list of 500 rows or 0.1% of the set.
        // Its third, pivot columns under 5% dense, is not enough here, as the
        // full scan streams its rows and the list's upkeep does not: on
        // sing44 (2% dense) a pivot scores three quarters as many rows as the
        // set holds, and the list tripled CHUZR's time. So the set must hold
        // three times as many.
        constexpr std::size_t kShortMinRows = 500;
        if (short_usable && !short_live && infeasible_rows.size() > kShortMinRows &&
            infeasible_rows.size() > static_cast<std::size_t>(num_rows_) / 100 &&
            static_cast<Real>(infeasible_rows.size()) > 3.0 * short_touched_rows) {
            if (short_wait > 0) {
                --short_wait;
            } else {
                const std::size_t count = infeasible_rows.size();
                const std::size_t target = std::max(kShortMinRows, count / 1000);
                const auto shortScore = [&](Index i) -> Real {
                    const Real score = row_m[static_cast<std::size_t>(i)] / devex_weights_[i];
                    return score > 0.0 ? score : 0.0;  // and NaN
                };
                for (const Index i : short_rows) {
                    short_slot[static_cast<std::size_t>(i)] = -1;
                }
                short_rows.clear();
                short_scores.clear();
                short_nth.clear();
                for (const Index i : infeasible_rows) {
                    short_nth.push_back(shortScore(i));
                }
                const auto nth = short_nth.begin() + static_cast<std::ptrdiff_t>(target - 1);
                std::nth_element(short_nth.begin(), nth, short_nth.end(), std::greater<>{});
                short_cutoff = *nth;
                // The list takes every row tied at the cutoff. Where they are
                // many, it takes the rows above them only.
                if (static_cast<std::size_t>(std::count(nth, short_nth.end(), short_cutoff)) >
                    target) {
                    short_cutoff =
                        std::nextafter(short_cutoff, std::numeric_limits<Real>::infinity());
                }
                // Above every score the floor makes up for an underflow.
                if (short_cutoff > std::numeric_limits<Real>::min()) {
                    for (const Index i : infeasible_rows) {
                        const Real score = shortScore(i);
                        if (score >= short_cutoff) {
                            short_slot[static_cast<std::size_t>(i)] =
                                static_cast<Index>(short_rows.size());
                            short_rows.push_back(i);
                            short_scores.push_back(score);
                        }
                    }
                }
                chargeWork(ActualWorkStats::Pricing, 2 * static_cast<std::uint64_t>(count));
                short_live = !short_rows.empty();
                short_max_rows = 4 * target;
                short_served = 0;
                if (short_live) {
                    short_built = true;
                    ++chuzr_stats_.list_builds;
                } else {
                    short_wait = 16;
                }
            }
        }
        // After an empty ratio test the same row leaves again, on the fresh
        // primals, if it is still violated: that is the recheck (#545).
        if (recheck_row >= 0) {
            rechecking = true;
            if (basis_[recheck_row] == recheck_var && scoreRow(recheck_row) > 0.0) {
                leaving_row = recheck_row;
            }
            recheck_row = -1;
        }
        lapWork(ActualWorkStats::Pricing);

        if (current_pinf_count < best_pinf_count) {
            best_pinf_count = current_pinf_count;
            iters_since_pinf_improve = 0;
        } else {
            ++iters_since_pinf_improve;
        }
        if (leaving_row < 0) {
            // All basic variables are primal feasible.

            if (has_cost_shift) {
                // Phase 1 complete: remove cost shifts.
                clearCostShifts();
                computeDuals();
                resetPrimalFeasibleProgress();

                if (flipWrongSignedNonbasics()) {
                    computePrimals();
                    rebuildInfeasibleSet();
                }
                continue;  // Flipping may have created primal infeasibility.
            }
            if (has_cost_perturb && box_phase1_pass_ && initial_cost_perturb) {
                // The box pass ends at its perturbed optimum: only its basis
                // goes on. A pass with stall shifts alone takes them off and
                // cleans up as any other.
                status_ = Status::Optimal;
                break;
            }
            if (has_cost_perturb) {
                // Optimal for the perturbed costs: restore the true costs.
                // The primal-feasible phase below repairs any reduced cost
                // that now has the wrong sign.
                ++degeneracy_stats_.cost_perturbation_removals;
                if (degeneracy_stats_.first_cost_perturbation_removal < 0) {
                    degeneracy_stats_.first_cost_perturbation_removal = solveIterationCount();
                }
                clearCostPerturbation();
                computeDuals();
                resetPrimalFeasibleProgress();
                continue;
            }

            // No cost shifts active. Check dual feasibility, to kDualTol or,
            // after the final clean-up has applied it, final_dual_tolerance.
            const Real td = entering_dual_tol;
            Index entering_p = -1;
            Real worst_rc = 0.0;
            // Charge: the primal entering scan reads every nonbasic.
            chargeWork(ActualWorkStats::Pricing, nonbasic_.size());
#ifdef MIPX_HAS_TBB
            Index nnb = static_cast<Index>(nonbasic_.size());
#endif

#ifdef MIPX_HAS_TBB
            if (options_.enable_sip_parallel_dual_scan &&
                nnb >= options_.sip_parallel_min_nonbasic && options_.sip_parallel_grain > 0 &&
                sipThreadGatePass() && sip_numerical_gate) {
                struct DualScanBest {
                    Index var = -1;
                    Index pos = -1;
                    Real rc = 0.0;
                    Real score = 0.0;
                };
                auto better = [](const DualScanBest& a, const DualScanBest& b) {
                    if (a.var < 0) {
                        return false;
                    }
                    if (b.var < 0) {
                        return true;
                    }
                    if (a.score > b.score) {
                        return true;
                    }
                    if (a.score < b.score) {
                        return false;
                    }
                    return a.pos < b.pos;  // deterministic tie-break
                };

                tbb::enumerable_thread_specific<DualScanBest> locals;
                const Index grain = std::max<Index>(1, options_.sip_parallel_grain);
                tbb::parallel_for(tbb::blocked_range<Index>(0, nnb, grain),
                                  [&](const tbb::blocked_range<Index>& range) {
                                      DualScanBest local;
                                      for (Index pos = range.begin(); pos < range.end(); ++pos) {
                                          Index k = nonbasic_[pos];
                                          Real rc = reducedCostForPricing(k);
                                          BasisStatus st = var_status_[k];
                                          bool dual_inf =
                                              (st == BasisStatus::AtLower && rc < -td) ||
                                              (st == BasisStatus::AtUpper && rc > td) ||
                                              (st == BasisStatus::Free && std::abs(rc) > td) ||
                                              reachEnters(k, rc);
                                          if (!dual_inf || guardPriced(k)) {
                                              continue;
                                          }
                                          const Real score = primalEnteringScore(k, rc);
                                          DualScanBest cand{k, pos, rc, score};
                                          if (better(cand, local)) {
                                              local = cand;
                                          }
                                      }
                                      if (local.var >= 0) {
                                          auto& slot = locals.local();
                                          if (better(local, slot)) {
                                              slot = local;
                                          }
                                      }
                                  });

                DualScanBest best;
                for (const auto& local : locals) {
                    if (better(local, best)) {
                        best = local;
                    }
                }
                if (best.var >= 0) {
                    entering_p = best.var;
                    worst_rc = best.rc;
                }
            } else
#endif
            {
                Real best_entering_score = -1.0;
                for (Index k : nonbasic_) {
                    Real rc = reducedCostForPricing(k);
                    BasisStatus st = var_status_[k];
                    bool dual_inf = (st == BasisStatus::AtLower && rc < -td) ||
                                    (st == BasisStatus::AtUpper && rc > td) ||
                                    (st == BasisStatus::Free && std::abs(rc) > td) ||
                                    reachEnters(k, rc);
                    if (!dual_inf || guardPriced(k)) {
                        continue;
                    }
                    const Real score = primalEnteringScore(k, rc);
                    if (score > best_entering_score) {
                        best_entering_score = score;
                        worst_rc = rc;
                        entering_p = k;
                    }
                }
            }

            lapWork(ActualWorkStats::Pricing);
            if (entering_p >= 0 && std::abs(worst_rc) <= td) {
                ++degeneracy_stats_.final_dual_reach_entries;
            }

            if (entering_p < 0) {
                if (bound_perturb_active_ || nonbasic_off_bounds) {
                    // Cleanup phase: freeze basis, restore original bounds,
                    // put the nonbasics back on them, recompute
                    // primals/duals, and re-validate.
                    clearBoundPerturbation();
                    snapNonbasicToBounds();
                    bound_perturb_level_ = 0;
                    computePrimals();
                    computeDuals();
                    degenerate_pivot_streak = 0;
                    // The stall it answered is over: the cleanup counts its
                    // own from zero, or a high count would perturb it at once.
                    stall_cycle_count = 0;
                    primal_stall_cycle_count = 0;
                    bound_perturb_streak_mark = 0;
                    resetPrimalFeasibleProgress();

                    // Check if primal feasibility was lost by removing perturbation.
                    if (!basicsWithinBaseBounds()) {
                        // Primal infeasibilities from unperturbing: allow bounded
                        // cleanup iterations to resolve them via normal dual pivots.
                        in_cleanup_phase = true;
                        ++degeneracy_stats_.cleanup_phases;
                        cleanup_iters_remaining =
                            std::max<Int>(1, options_.bound_perturbation_cleanup_iter_limit);
                        rebuildInfeasibleSet();
                        continue;
                    }

                    // Primal OK: check if dual feasibility was lost.
                    if (!nonbasicsDualFeasible()) {
                        // Shift-back: flip dual-infeasible nonbasic variables.
                        bool flipped = false;
                        for (Index k : nonbasic_) {
                            const Real rc = reduced_cost_[k];
                            const BasisStatus st = var_status_[k];
                            const Real lbk = base_var_lower[static_cast<std::size_t>(k)];
                            const Real ubk = base_var_upper[static_cast<std::size_t>(k)];
                            if (st == BasisStatus::AtLower && rc < -kDualTol && ubk != kInf) {
                                primal_[k] = ubk;
                                var_status_[k] = BasisStatus::AtUpper;
                                flipped = true;
                            } else if (st == BasisStatus::AtUpper && rc > kDualTol &&
                                       lbk != -kInf) {
                                primal_[k] = lbk;
                                var_status_[k] = BasisStatus::AtLower;
                                flipped = true;
                            }
                        }
                        if (flipped) {
                            computePrimals();
                            // Flips may introduce primal infeasibilities.
                            in_cleanup_phase = true;
                            ++degeneracy_stats_.cleanup_phases;
                            cleanup_iters_remaining =
                                std::max<Int>(1, options_.bound_perturbation_cleanup_iter_limit);
                        }
                    }
                    // Re-enter main loop to check final optimality.
                    rebuildInfeasibleSet();
                    continue;
                }
                // A guard-priced column's incremental price is no longer
                // checked against y: price once more from fresh duals, so the
                // reported reduced costs are c - A^T y (#319). The guard's
                // columns stay skipped, so this cannot loop.
                if (guard_fired_since_duals) {
                    guard_fired_since_duals = false;
                    computeDuals();
                    rebuildInfeasibleSet();
                    continue;
                }
                // The final clean-up (#608): optimal to kDualTol for the true
                // costs and bounds. Price once from fresh duals and hold the
                // entering scan to final_dual_tolerance for the rest of the
                // pass; the primal-feasible phase pivots on what is beyond
                // it. Once per pass, so this cannot loop.
                if (final_dual_tol_on && !final_dual_tol_applied) {
                    final_dual_tol_applied = true;
                    entering_dual_tol = options_.final_dual_tolerance;
                    final_dual_tol_start = iterations_;
                    if (reach_cleanup_pass_) {
                        Real obj = 0.0;
                        for (Index j = 0; j < num_cols_; ++j) {
                            obj += obj_[j] * primal_[j];
                        }
                        reach_gain_tol = kReachGainRelTol * std::max(1.0, std::abs(obj));
                    }
                    ++degeneracy_stats_.final_dual_pricings;
                    if (degeneracy_stats_.first_final_dual_pricing < 0) {
                        degeneracy_stats_.first_final_dual_pricing = solveIterationCount();
                    }
                    guard_fired_since_duals = false;
                    computeDuals();
                    resetPrimalFeasibleProgress();
                    rebuildInfeasibleSet();
                    continue;
                }
                // Optimal to kPrimalTol, and to the final dual tolerance: hold
                // the rows to final_primal_tolerance for the rest of the pass
                // (#695) if the fresh basic values miss it. Once per pass, so
                // this cannot loop. row_tol is read at the top of the loop,
                // which rebuilds the infeasible set with it.
                if (final_primal_tol_on && !final_primal_tol_applied) {
                    final_primal_tol_applied = true;
                    if (basicsMissFinalTol()) {
                        computePrimals();
                        if (basicsMissFinalTol()) {
                            leaving_primal_tol = options_.final_primal_tolerance;
                            final_primal_tol_start = iterations_;
                            loose_optimum =
                                LoosePoint{primal_, dual_,     reduced_cost_, var_status_,
                                           basis_,  nonbasic_, basis_pos_,    nonbasic_pos_};
                            ++degeneracy_stats_.final_primal_pricings;
                            best_pinf_count = std::numeric_limits<Int>::max();
                            iters_since_pinf_improve = 0;
                        }
                        resetPrimalFeasibleProgress();
                        need_infeasible_rebuild = true;
                        continue;
                    }
                }
                status_ = Status::Optimal;
                break;
            }

            // First primal pivot of this call: widen the bounds first (#425).
            // The bound lambdas read the perturbation pointers taken at the
            // top of the loop, so price again there.
            if (options_.enable_primal_bound_perturbation && !outward_perturbation_applied &&
                !bound_perturb_active_ && !in_cleanup_phase) {
                outward_perturbation_applied = true;
                if (activateOutwardBoundPerturbation(0)) {
                    ++degeneracy_stats_.primal_bound_perturbation_activations;
                    bound_perturb_streak_mark =
                        stall_outward ? stall_cycle_count : degenerate_pivot_streak;
                    need_infeasible_rebuild = true;
                    continue;
                }
            }
            // A primal phase that stalls (#546): once its decaying count
            // reaches primal_stall_perturbation_pivots, the same outward
            // perturbation replaces an inward one that is on, at most once
            // per call; an outward one already on (#426's stall mode) stays
            // as it is. Its escalation and removal are those of #425's.
            if (options_.primal_stall_perturbation_pivots > 0 && !outward_perturbation_applied &&
                !bound_perturb_outward_ && !in_cleanup_phase &&
                primal_stall_cycle_count >= options_.primal_stall_perturbation_pivots) {
                outward_perturbation_applied = true;
                if (activateOutwardBoundPerturbation(0)) {
                    ++degeneracy_stats_.primal_stall_perturbation_activations;
                    bound_perturb_streak_mark =
                        stall_outward ? stall_cycle_count : degenerate_pivot_streak;
                    need_infeasible_rebuild = true;
                    continue;
                }
            }

            const Real worst_dual_inf_abs = std::abs(worst_rc);
            if (primal_progress_gate_enabled) {
                if (primal_feasible_dual_progress_reference == kInf) {
                    primal_feasible_dual_progress_reference = worst_dual_inf_abs;
                    primal_feasible_dual_stall_pivots = 0;
                } else {
                    const Real target = primal_feasible_dual_progress_reference *
                                        (1.0 - primal_feasible_progress_rel_tol);
                    if (worst_dual_inf_abs + td <= target) {
                        primal_feasible_dual_progress_reference = worst_dual_inf_abs;
                        primal_feasible_dual_stall_pivots = 0;
                    } else {
                        if (worst_dual_inf_abs < primal_feasible_dual_progress_reference) {
                            primal_feasible_dual_progress_reference = worst_dual_inf_abs;
                        }
                        saturatingIncrement(primal_feasible_dual_stall_pivots);
                    }
                }
            }

            // Primal feasible but not dual feasible: primal simplex pivot.

            // FTRAN: compute pivot column eta = B^{-1} * a_entering.
            ftranPivotColumn(entering_p);

            // Direction: entering moves to improve objective.
            Real delta_dir;
            if (var_status_[entering_p] == BasisStatus::AtLower) {
                delta_dir = 1.0;  // increase (rc < 0)
            } else if (var_status_[entering_p] == BasisStatus::AtUpper) {
                delta_dir = -1.0;  // decrease (rc > 0)
            } else {
                delta_dir = (worst_rc < 0) ? 1.0 : -1.0;
            }

            // Primal ratio test: find leaving variable.
            // Two-pass adaptive Harris with pivot quality scoring.
            Index leaving_row_p = -1;
            Real min_step = kInf;
            Real best_leaving_score = 0.0;

            // Compute pivot column norm and build sparse nonzero index in one pass.
            Real pivot_col_norm = 0.0;
            pivot_col_nz.clear();
            for (Index i : pivot_col_pattern) {
                Real v = pivot_col[i];
                pivot_col_norm += v * v;
                if (std::abs(v) > kZeroTol) {
                    pivot_col_nz.push_back(i);
                }
            }
            pivot_col_norm = std::sqrt(pivot_col_norm);
            // Charge: the norm pass over the column's pattern; then one per
            // entry of each Harris pass and of the skipped-entry pass.
            chargeWork(ActualWorkStats::RatioTest, pivot_col_pattern.size());
            if (pivot_col_norm <= kZeroTol) {
                pivot_col_norm = 1.0;
            }

            const Real min_rel_pivot = options_.harris_min_relative_pivot;
            const Real harris_tight = options_.harris_tight_tol;
            const Real harris_max = options_.harris_max_tol;
            const Real harris_expand = options_.harris_expand_factor;

            // Two-pass expanding tolerance: start tight, expand if no good
            // candidate found, capped at harris_max.
            bool harris_first_pass = true;
            for (Real harris_tol_p = harris_tight; harris_tol_p <= harris_max;
                 harris_tol_p *= harris_expand) {
                min_step = kInf;
                leaving_row_p = -1;
                best_leaving_score = 0.0;
                chargeWork(ActualWorkStats::RatioTest, pivot_col_nz.size());

                // Only entries above kPivotTol can pass, and pivot_col_nz holds
                // every entry above kZeroTol (< kPivotTol), ascending: the same
                // candidates in the same order as a scan of all rows.
                for (Index i : pivot_col_nz) {
                    Real f = pivot_col[i] * delta_dir;
                    // x_B[i]_new = x_B[i]_old - f * step
                    if (std::abs(f) < kPivotTol) {
                        continue;
                    }

                    // Reject candidates with poor relative pivot quality.
                    const Real abs_f = std::abs(f);
                    const Real rel_pivot = abs_f / pivot_col_norm;
                    if (options_.enable_adaptive_harris && rel_pivot < min_rel_pivot) {
                        ++adaptive_harris_stats_.rejected_pivots;
                        continue;
                    }

                    Index bvar = basis_[i];
                    Real lb = varLower(bvar);
                    Real ub = varUpper(bvar);
                    Real xval = primal_[bvar];

                    Real step;
                    if (f > 0) {
                        // x_B[i] decreases: limited by lower bound.
                        step = (lb == -kInf) ? kInf : (xval - lb) / f;
                    } else {
                        // x_B[i] increases: limited by upper bound.
                        step = (ub == kInf) ? kInf : (ub - xval) / (-f);
                    }

                    // A basic variable already past the bound it moves towards
                    // blocks at once. Skipping it (the old step < -kPrimalTol
                    // test, which compared a step length with a primal
                    // tolerance) let the ray run on and reported a bounded LP
                    // Unbounded (#237).
                    step = std::max<Real>(step, 0.0);

                    // Score by relative pivot size |alpha|/||column|| for stability.
                    const Real score = rel_pivot;
                    if (step + harris_tol_p < min_step) {
                        min_step = step;
                        leaving_row_p = i;
                        best_leaving_score = score;
                    } else if (step <= min_step + harris_tol_p && score > best_leaving_score) {
                        leaving_row_p = i;
                        best_leaving_score = score;
                    }
                }

                if (leaving_row_p >= 0 || !options_.enable_adaptive_harris) {
                    // A leaving row found only after expanding past the tight
                    // tolerance signals a numerically marginal pivot (#159
                    // expansion-frequency tracking).
                    if (leaving_row_p >= 0 && !harris_first_pass) {
                        ++adaptive_harris_stats_.primal_expansion_pivots;
                    }
                    break;
                }
                harris_first_pass = false;
            }

            // Check entering variable's opposite bound.
            Real entering_bound_step = kInf;
            if (delta_dir > 0 && varUpper(entering_p) != kInf) {
                entering_bound_step = varUpper(entering_p) - primal_[entering_p];
            } else if (delta_dir < 0 && varLower(entering_p) != -kInf) {
                entering_bound_step = primal_[entering_p] - varLower(entering_p);
            }

            // The ratio test above skips entries below kPivotTol (or of poor
            // relative size). A skipped entry still blocks when the step
            // would carry its basic variable past its bound by more than the
            // primal tolerance: otherwise the step overshoots it, and the dual
            // phase pivots the overshoot back, which cycled on a two-column
            // LP; with nothing else blocking, the ray was reported Unbounded
            // on a bounded LP (#237). Such an entry becomes the pivot, unless
            // it blocks only past kRepairMaxStep, or it is below
            // kRepairRelPivotTol of its column while something else blocks
            // within kRepairMaxStep and its row has an entry that can repair
            // it: a pivot that small leaves a basis whose next prices are
            // noise, so that row is overshot and the dual phase pivots on the
            // other entry (#539). A row with no such entry is pivoted on, as
            // the dual phase would find nothing in it to repair it with and
            // report the LP Infeasible. Its pivot passes the check below by
            // the same floor, as both read the same pivot column.
            bool repair_pivot_p = false;
            {
                const Real limit = std::min(min_step, entering_bound_step);
                // Whether row i of B^-1 N has an entry other than the
                // entering column's that is larger than it, at least
                // kPivotTol, and of a nonbasic that can move the row's basic
                // variable back towards the bound it overshoots. Uses the
                // BTRAN and pivot-row buffers, which the basis change below
                // rebuilds.
                auto rowCanRepair = [&](Index i, Real f, Real abs_f) {
                    lapWork(ActualWorkStats::RatioTest);
                    chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
                    btran_work.clear();
                    btran_work.set(i, 1.0);
                    lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
                    lapWork(ActualWorkStats::RowSolve);
                    buildPivotRowAlphaFromWork();
                    // Charge: the row's support, walked (at most) once.
                    chargeWork(ActualWorkStats::RatioTest, pivot_row_alpha.touched().size());
                    const Real min_entry = std::max(abs_f, kPivotTol);
                    for (Index k : pivot_row_alpha.touched()) {
                        if (k == entering_p || nonbasic_pos_[k] < 0) {
                            continue;
                        }
                        // x_B[i] moves by -alpha_ik per unit of x_k, and by
                        // -f per unit of the entering step it overshoots on.
                        const Real a = pivot_row_alpha[k];
                        if (std::abs(a) < min_entry) {
                            continue;
                        }
                        const BasisStatus st = var_status_[k];
                        if (st == BasisStatus::Free || (st == BasisStatus::AtLower && a * f < 0) ||
                            (st == BasisStatus::AtUpper && a * f > 0)) {
                            return true;
                        }
                    }
                    return false;
                };
                chargeWork(ActualWorkStats::RatioTest, pivot_col_nz.size());
                Real repair_step = kInf;
                Index repair_row = -1;
                Real overshot_step = kInf;
                // Entries below kRepairPivotTol (> kZeroTol) are skipped, so
                // pivot_col_nz gives what a scan of all rows gives.
                for (Index i : pivot_col_nz) {
                    const Real f = pivot_col[i] * delta_dir;
                    const Real abs_f = std::abs(f);
                    const bool skipped =
                        abs_f < kPivotTol ||
                        (options_.enable_adaptive_harris && abs_f / pivot_col_norm < min_rel_pivot);
                    if (!skipped || abs_f < kRepairPivotTol) {
                        continue;
                    }
                    const Index bvar = basis_[i];
                    const Real bound = f > 0 ? varLower(bvar) : varUpper(bvar);
                    if (!std::isfinite(bound)) {
                        continue;
                    }
                    const Real step_i = std::max<Real>((primal_[bvar] - bound) / f, 0.0);
                    if (step_i > kRepairMaxStep || step_i >= repair_step ||
                        (limit != kInf && abs_f * (limit - step_i) <= kPrimalTol)) {
                        continue;
                    }
                    if (repair_overshoot_enabled_ && limit <= kRepairMaxStep &&
                        abs_f < kRepairRelPivotTol * pivot_col_norm && rowCanRepair(i, f, abs_f)) {
                        overshot_step = std::min(overshot_step, step_i);
                        continue;
                    }
                    repair_step = step_i;
                    repair_row = i;
                }
                // Once per pivot that carries a row past its bound.
                if (overshot_step < repair_step) {
                    ++adaptive_harris_stats_.overshot_repairs;
                    repair_overshot_ = true;
                }
                if (repair_row >= 0) {
                    min_step = repair_step;
                    leaving_row_p = repair_row;
                    repair_pivot_p = true;
                }
            }

            if (min_step == kInf && entering_bound_step == kInf) {
                // The ray improves the objective by its reduced cost, read
                // here from the column itself: c_q - c_B^T B^-1 a_q. The
                // maintained reduced cost can be round-off of large terms; a
                // ray whose gain is at that level is no proof (#241: gains of
                // 1e-7 against terms of 2e9 on bounded LPs). Refresh updated
                // factors and price again, and on fresh ones take the column
                // as priced out: skipped by pricing until the basis changes,
                // its reduced cost kept. Zeroing it (as before #319) reported
                // a d_j that c - A^T y contradicts. On an ill-conditioned basis
                // that d_j can be real in the model's units and still below
                // what the basis resolves, about |c_B|^T |B^-1 a_q| eps (cuts
                // seed 2609: d2 = -1.4e-6 exactly, against ray terms of 3e10,
                // on an LP that sits on the Optimal/Unbounded edge). A column
                // the guard already priced out on fresh factors in this solve
                // is priced out on updated ones too: its kept d_j brings it
                // back after every basis change, and a refactor each time
                // would trade the LU updates for one refactor per pivot.
                Real ray_gain = varCost(entering_p);
                Real ray_mag = std::abs(ray_gain);
                for (Index i = 0; i < num_rows_; ++i) {
                    const Real t = varCost(basis_[i]) * pivot_col[i];
                    ray_gain -= t;
                    ray_mag += std::abs(t);
                }
                ray_gain *= delta_dir;
                lapWork(ActualWorkStats::RatioTest);
                if (ray_gain >= -kRayGainRelTol * ray_mag) {
                    if (lu_.numUpdates() > 0 &&
                        guard_priced[static_cast<std::size_t>(entering_p)] < 0) {
                        if (!factorBasis(&RefactorStats::ray_guard)) {
                            break;
                        }
                        computePrimals();
                        computeDuals();
                        initDseWeights();
                    } else {
                        guard_priced[static_cast<std::size_t>(entering_p)] = basis_epoch;
                        guard_fired_since_duals = true;
                    }
                    rebuildInfeasibleSet();
                    ++degeneracy_stats_.retry_iterations;
                    ++iterations_;
                    continue;
                }
                status_ = Status::Unbounded;
                storePrimalRay(pivot_col, entering_p, delta_dir);
                break;
            }

            lapWork(ActualWorkStats::RatioTest);
            Real step = std::min(min_step, entering_bound_step);
            if (step < 0) {
                step = 0;
            }
            Real delta_entering = delta_dir * step;
            const bool primal_step_degenerate =
                std::abs(step) <= options_.adaptive_refactor_degenerate_pivot_tol;

            // Update primals. The column is exactly zero off its FTRAN
            // pattern (ftranSparse's contract), so the pattern is enough.
            // The row-indexed copy is written beside primal_ (#564).
            {
                Real* rx = liveRowX();
                chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_pattern.size());
                for (Index i : pivot_col_pattern) {
                    const Real v = rx[i] - pivot_col[i] * delta_entering;
                    rx[i] = v;
                    primal_[basis_[i]] = v;
                }
                // Its tiny entries are not reclassified: the set's merits
                // are refreshed at the next CHUZR (#561).
                ++merit_inputs_gen;
            }
            primal_[entering_p] += delta_entering;

            if (entering_bound_step <= min_step) {
                // Entering variable hits its opposite bound. No basis change.
                if (delta_dir > 0) {
                    primal_[entering_p] = varUpper(entering_p);
                    var_status_[entering_p] = BasisStatus::AtUpper;
                } else {
                    primal_[entering_p] = varLower(entering_p);
                    var_status_[entering_p] = BasisStatus::AtLower;
                }
                // Incrementally update infeasible rows affected by this pivot.
                // Iterate only the sparse nonzero indices (built after FTRAN).
                updateRowsInfeasibility(pivot_col_nz);
                lapWork(ActualWorkStats::PrimalUpdate);
                ++degeneracy_stats_.primal_pivots;
                if (primal_step_degenerate) {
                    ++degenerate_pivot_streak;
                    ++degeneracy_stats_.primal_degenerate_pivots;
                    degeneracy_stats_.max_degenerate_streak =
                        std::max(degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
                } else {
                    degenerate_pivot_streak = 0;
                }
                countPrimalStallPivot(primal_step_degenerate);
                saturatingIncrement(primal_feasible_pivots_since_refactor);
                ++iterations_;
                continue;
            }

            // Basis swap: entering enters, leaving exits.
            Index leaving_var_p = basis_[leaving_row_p];
            Real pivot_elem = pivot_col[leaving_row_p];

            // Guard against numerically degenerate pivot. Ratio test filters
            // |alpha| < kPivotTol, but values can drift after LU updates between
            // selection and use. Refactorize and retry on degeneracy.
            if (std::abs(pivot_elem) < (repair_pivot_p ? kRepairPivotTol : kPivotTol)) {
                if (!factorBasis(&RefactorStats::pivot_rejected)) {
                    break;
                }
                computePrimals();
                computeDuals();
                initDseWeights();
                degenerate_pivot_streak = 0;
                resetPrimalFeasibleProgress();
                primal_feasible_pivots_since_refactor = 0;
                rebuildInfeasibleSet();
                continue;
            }

            // BTRAN for dual update.
            lapWork(ActualWorkStats::PrimalUpdate);
            chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
            btran_work.clear();
            btran_work.set(leaving_row_p, 1.0);
            lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
            lapWork(ActualWorkStats::RowSolve);

            // Compute pivot row alphas (row-wise).
            buildPivotRowAlphaFromWork();

            // Devex, before the basis changes: the entering column's exact
            // reference weight from its FTRAN (basis position order), and a
            // restart of the framework when the kept weight is that far off.
            Real devex_wq = 1.0;
            if (use_primal_devex) {
                const auto q = static_cast<std::size_t>(entering_p);
                Real exact = primal_devex_ref[q] != 0 ? 1.0 : 0.0;
                for (Index i : pivot_col_nz) {
                    if (primal_devex_ref[static_cast<std::size_t>(basis_[i])] != 0) {
                        exact += pivot_col[i] * pivot_col[i];
                    }
                }
                exact = std::max(exact, 1.0);
                const Real kept = primal_devex_w[q];
                if (kept > kPrimalDevexErrorRatio * exact ||
                    exact > kPrimalDevexErrorRatio * kept) {
                    resetPrimalDevex();
                } else {
                    primal_devex_w[q] = exact;
                    devex_wq = exact;
                }
            }

            // Update reduced costs, and the Devex weights with them:
            // w_k >= (alpha_rk / alpha_rq)^2 w_q for the nonbasics. Only the
            // row-price support can have alpha_k != 0, and each k is updated
            // on its own, so walking it gives what a loop over every nonbasic
            // gives, as in the dual phase (#281).
            Real theta_d_p = reduced_cost_[entering_p] / pivot_elem;
            // Charge: the row's support for the reduced costs (and primal
            // Devex weights); the exact Devex weight above reads the column's
            // entries. updateRowDuals charges y's.
            chargeWork(
                ActualWorkStats::DualUpdate,
                pivot_row_alpha.touched().size() + (use_primal_devex ? pivot_col_nz.size() : 0));
            for (Index k : pivot_row_alpha.touched()) {
                if (k == entering_p || nonbasic_pos_[k] < 0) {
                    continue;
                }
                const Real a = pivot_row_alpha[k];
                if (std::abs(a) > kZeroTol) {
                    reduced_cost_[k] -= theta_d_p * a;
                    if (use_primal_devex) {
                        const Real ratio = a / pivot_elem;
                        Real& wk = primal_devex_w[static_cast<std::size_t>(k)];
                        wk = std::max(wk, ratio * ratio * devex_wq);
                    }
                }
            }
            reduced_cost_[entering_p] = 0.0;
            reduced_cost_[leaving_var_p] = -theta_d_p;
            // The leaving variable takes w_q / alpha_rq^2, at least 1.
            if (use_primal_devex) {
                primal_devex_w[static_cast<std::size_t>(leaving_var_p)] =
                    std::max(devex_wq / (pivot_elem * pivot_elem), 1.0);
            }

            // Update duals.
            updateRowDuals(theta_d_p);

            // Determine leaving variable status.
            Real leaving_lb = varLower(leaving_var_p);
            Real leaving_ub = varUpper(leaving_var_p);
            BasisStatus leaving_st;
            if (leaving_lb != -kInf && leaving_ub != kInf &&
                std::abs(leaving_lb - leaving_ub) < kZeroTol) {
                leaving_st = BasisStatus::Fixed;
            } else if (pivot_col[leaving_row_p] * delta_dir > 0) {
                // x_B decreased -> hit lower bound.
                primal_[leaving_var_p] = leaving_lb;
                leaving_st = BasisStatus::AtLower;
            } else {
                primal_[leaving_var_p] = leaving_ub;
                leaving_st = BasisStatus::AtUpper;
            }

            // Swap basis.
            ++basis_epoch;
            basis_[leaving_row_p] = entering_p;
            refreshRowBounds(leaving_row_p);
            refreshRowX(leaving_row_p);
            dse_weights_valid_ = false;
            if (dseRowsTracked()) {
                // Only the rows in the column's support change; the pivot
                // row's BTRAN gives its new weight.
                Real norm_sq = 0.0;
                for (const Index i : btran_work.touched()) {
                    norm_sq += btran_work[i] * btran_work[i];
                }
                for (const Index i : pivot_col_pattern) {
                    if (pivot_col[i] != 0.0) {
                        dse_row_exact_[i] = 0;
                    }
                }
                const Real weight = norm_sq / (pivot_elem * pivot_elem);
                if (std::isfinite(weight)) {
                    devex_weights_[leaving_row_p] = std::max(kDualTol, weight);
                    dse_row_exact_[leaving_row_p] = 1;
                }
                chargeWork(ActualWorkStats::WeightUpdate,
                           btran_work.touched().size() + pivot_col_pattern.size());
            }
            basis_pos_[entering_p] = leaving_row_p;
            repair_rejected_row = -1;
            basis_pos_[leaving_var_p] = -1;
            var_status_[entering_p] = BasisStatus::Basic;
            var_status_[leaving_var_p] = leaving_st;

            Index nb_pos = nonbasic_pos_[entering_p];
            if (nb_pos >= 0) {
                nonbasic_[nb_pos] = leaving_var_p;
                nonbasic_pos_[leaving_var_p] = nb_pos;
                nonbasic_pos_[entering_p] = -1;
                pivotNonbasicRows(entering_p, leaving_var_p);
            }

            lapWork(ActualWorkStats::DualUpdate);
            // Reuse transformed pivot column and avoid a second FTRAN in LU update.
            lu_.updateFromFtranColumn(
                leaving_row_p,
                std::span<const Real>(pivot_col.data(), static_cast<std::size_t>(num_rows_)),
                pivot_col_pattern, SparseLU::Spike::Keep);
            lapWork(ActualWorkStats::LuUpdate);

            ++degeneracy_stats_.primal_pivots;
            ++iterations_;
            if (primal_step_degenerate) {
                ++degenerate_pivot_streak;
                ++degeneracy_stats_.primal_degenerate_pivots;
                degeneracy_stats_.max_degenerate_streak =
                    std::max(degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
            } else {
                degenerate_pivot_streak = 0;
            }
            countPrimalStallPivot(primal_step_degenerate);
            saturatingIncrement(primal_feasible_pivots_since_refactor);

            const SparseLU::RefactorReason lu_reason = lu_.refactorReason();
            bool should_refactorize = lu_reason != SparseLU::RefactorReason::None;
            const bool primal_progress_stalled =
                !primal_progress_gate_enabled ||
                primal_feasible_dual_stall_pivots >= primal_feasible_progress_window;
            const bool primal_cooldown_elapsed =
                primal_feasible_pivots_since_refactor >= primal_feasible_refactor_cooldown;
            if (!should_refactorize && options_.enable_adaptive_refactorization &&
                degenerate_pivot_streak >= primal_feasible_stall_pivots &&
                lu_.numUpdates() >= primal_feasible_min_updates && primal_progress_stalled &&
                primal_cooldown_elapsed) {
                should_refactorize = true;
            }

            if (should_refactorize) {
                if (!factorBasis(refactorTrigger(lu_reason))) {
                    break;
                }
                computePrimals();
                computeDuals();
                initDseWeights();
                // The streak carries over: this refactor fires on a stall
                // of primal_feasible_adaptive_refactor_stall_pivots (24),
                // and resetting here kept the streak from ever reaching
                // bound_perturbation_stall_pivots (512), so a degenerate
                // primal phase was never perturbed (cycle, #298).
                resetPrimalFeasibleProgress();
                primal_feasible_pivots_since_refactor = 0;
                rebuildInfeasibleSet();
            } else {
                // Incremental update: only rows with nonzero pivot_col entries
                // had their primals changed. Iterate the sparse index list.
                updateRowsInfeasibility(pivot_col_nz);
                lapWork(ActualWorkStats::PrimalUpdate);
            }

            continue;
        }

        if (cutoff_on && cutoffProved()) {
            status_ = Status::ObjectiveCutoff;
            break;
        }

        Index leaving_var = basis_[leaving_row];
        Real leaving_val = primal_[leaving_var];
        Real leaving_lb = lowerBoundFast(leaving_var);
        Real leaving_ub = upperBoundFast(leaving_var);

        // Direction: +1 if below lower bound, -1 if above upper bound.
        Real sigma = (leaving_val < leaving_lb) ? 1.0 : -1.0;

        // ---- BTRAN: Compute pivot row representation ----
        // y = B^{-T} * e_{leaving_row}
        // Under the fused passes btran_work last held DSE's v, often dense.
        // Charge: the clear.
        if (options_.fused_update_passes &&
            btran_work.touched().size() * 8 > static_cast<std::size_t>(num_rows_)) {
            chargeWork(ActualWorkStats::RowSolve, static_cast<std::uint64_t>(num_rows_));
            btran_work.clearDense();
        } else {
            chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
            btran_work.clear();
        }
        btran_work.set(leaving_row, 1.0);
        lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
        // The leaving row's exact DSE weight comes free with its BTRAN. It
        // stays right for the current basis whether or not this pivot is
        // taken, and the weight update below reads it (HiGHS's chooseRow).
        const bool highs_dse_switch = dse_active_ && options_.pricing == PricingStrategy::Auto &&
                                      options_.dse_fallback_rule == DseFallbackRule::HiGHS &&
                                      !dse_stall_switched_;
        if (dse_active_ && (options_.dse_exact_pivot_weight || highs_dse_switch)) {
            Real exact_weight = 0.0;
            for (Index i : btran_work.touched()) {
                exact_weight += btran_work[i] * btran_work[i];
            }
            if (std::isfinite(exact_weight)) {
                const Real computed_weight = std::max(kDualTol, exact_weight);
                if (highs_dse_switch) {
                    // HiGHS's assessDSEWeightError: running averages of the
                    // log error, low and high apart.
                    const Real updated_weight = devex_weights_[leaving_row];
                    auto& sw = highs_dse_switch_;
                    if (updated_weight < computed_weight) {
                        sw.avg_log_low_error = 0.99 * sw.avg_log_low_error +
                                               0.01 * std::log(computed_weight / updated_weight);
                    } else {
                        sw.avg_log_high_error = 0.99 * sw.avg_log_high_error +
                                                0.01 * std::log(updated_weight / computed_weight);
                    }
                }
                if (options_.dse_exact_pivot_weight) {
                    devex_weights_[leaving_row] = computed_weight;
                    if (short_live) {
                        // The pivot may yet be rejected, the weight kept.
                        noteShortRows({&leaving_row, 1});
                    }
                    if (dseRowsTracked()) {
                        dse_row_exact_[leaving_row] = 1;  // and after the pivot
                    }
                }
            }
            // Charge: the exact weight's squares.
            chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
        }
        lapWork(ActualWorkStats::RowSolve);

        // Compute alpha_j = rho^T * a_j for all nonbasic j.
        // Row-wise: alpha = rho^T * A, then alpha_{n+i} = -rho[i] for slacks.
        // This is much faster than column-wise when rho is sparse.
        buildPivotRowAlphaFromWork();

        // ---- CHUZC: Dual ratio test with BFRT (Bound Flipping) ----
        Index entering_var = -1;

        auto isEligible = [&](Index k, Real alpha) -> bool {
            if (std::abs(alpha) < kPivotTol) {
                return false;
            }
            BasisStatus st = var_status_[k];
            if (st == BasisStatus::Fixed) {
                return false;
            }
            if (st == BasisStatus::Free) {
                return true;
            }
            if (sigma > 0.0) {
                if (st == BasisStatus::AtLower && alpha < -kPivotTol) {
                    return true;
                }
                if (st == BasisStatus::AtUpper && alpha > kPivotTol) {
                    return true;
                }
            } else {
                if (st == BasisStatus::AtLower && alpha > kPivotTol) {
                    return true;
                }
                if (st == BasisStatus::AtUpper && alpha < -kPivotTol) {
                    return true;
                }
            }
            return false;
        };

        // Collect eligible candidates with their bound gaps.
        static thread_local std::vector<BfrtCand> bfrt_cands;
        bfrt_cands.clear();

        bool has_flips = false;
        bfrt_flipped.clear();
        bfrt_flip_delta.clear();
        Real target = (sigma > 0.0) ? leaving_lb : leaving_ub;

        bool adaptive_bfrt_gate = true;
        if (options_.adaptiveBfrtEnabled()) {
            const bool high_primal_infeasibility =
                current_pinf_count > options_.adaptive_bfrt_max_pinf;
            const bool stalled_pinf_progress =
                options_.adaptive_bfrt_progress_window > 0 &&
                iters_since_pinf_improve >= options_.adaptive_bfrt_progress_window;
            adaptive_bfrt_gate = high_primal_infeasibility || stalled_pinf_progress;
        }
        const bool bfrt_enabled = options_.bfrtEnabled() || auto_bfrt_wide;
        const bool need_bfrt_gap_scan = bfrt_enabled && adaptive_bfrt_gate;

        Index nnb = static_cast<Index>(nonbasic_.size());
        if (bfrt_cands.capacity() < static_cast<std::size_t>(nnb)) {
            bfrt_cands.reserve(static_cast<std::size_t>(nnb));
        }
        // The candidate and its gap, once isEligible holds and its pivot quality
        // passes; the passes below fill in its slack and |alpha|.
        // `rejected` is taken by reference so the parallel candidate scan can
        // accumulate into a thread-local counter (avoiding a data race on the
        // shared stats member); serial callers pass the member directly.
        auto appendEligibleCandidate = [&](Index pos, std::vector<BfrtCand>& out, Int& rejected) {
            Index k = nonbasic_[pos];
            Real alpha = pivot_row_alpha[k];
            // Pivot quality: |alpha| / ||column||.
            const Real cnorm = col_norms[static_cast<std::size_t>(k)];
            const Real rp = std::abs(alpha) / cnorm;
            // Reject candidates with very poor relative pivot quality.
            if (options_.enable_adaptive_harris && rp < options_.harris_min_relative_pivot) {
                ++rejected;
                return;
            }
            Real gap = kInf;
            if (need_bfrt_gap_scan) {
                Real lb = lowerBoundFast(k);
                Real ub = upperBoundFast(k);
                gap = (lb != -kInf && ub != kInf) ? (ub - lb) : kInf;
            }
            out.push_back({0.0, 0.0, gap, k});
        };
        // The parallel scan's per-position form (TBB builds only).
        [[maybe_unused]] auto appendCandidate = [&](Index pos, std::vector<BfrtCand>& out,
                                                    Int& rejected) {
            const Index k = nonbasic_[pos];
            if (isEligible(k, pivot_row_alpha[k])) {
                appendEligibleCandidate(pos, out, rejected);
            }
        };

        // isEligible as data, by status, for the dense walk (#553): on a
        // dense pivot row its branches mispredicted on most positions. An
        // AtLower or AtUpper variable is eligible on a strict sign test, a
        // free one on !(|alpha| < tol) (so a NaN alpha passes, as there), and
        // a basic or fixed one never. The tables are picked by the same
        // sigma > 0 test, so the comparisons are isEligible's.
        constexpr std::size_t kNumStatus = static_cast<std::size_t>(BasisStatus::Free) + 1;
        std::array<uint8_t, kNumStatus> elig_neg{};   // eligible if alpha < -tol
        std::array<uint8_t, kNumStatus> elig_pos{};   // eligible if alpha > tol
        std::array<uint8_t, kNumStatus> elig_free{};  // eligible if !(|alpha| < tol)
        {
            const auto lo = static_cast<std::size_t>(BasisStatus::AtLower);
            const auto up = static_cast<std::size_t>(BasisStatus::AtUpper);
            (sigma > 0.0 ? elig_neg : elig_pos)[lo] = 1;
            (sigma > 0.0 ? elig_pos : elig_neg)[up] = 1;
            elig_free[static_cast<std::size_t>(BasisStatus::Free)] = 1;
        }
        static thread_local std::vector<Index> eligible_pos;
        // The eligible nonbasic positions, in order, without a branch on
        // eligibility: each position is stored and the count advanced by it.
        auto filterEligible = [&]() {
            Index* outp = eligible_pos.data();
            const Index* nb = nonbasic_.data();
            const BasisStatus* status = var_status_.data();
            for (Index pos = 0; pos < nnb; ++pos) {
                const Index k = nb[pos];
                const Real alpha = pivot_row_alpha[k];
                const auto st = static_cast<std::size_t>(status[k]);
                const uint8_t e =
                    (elig_neg[st] & static_cast<uint8_t>(alpha < -kPivotTol)) |
                    (elig_pos[st] & static_cast<uint8_t>(alpha > kPivotTol)) |
                    (elig_free[st] & static_cast<uint8_t>(!(std::abs(alpha) < kPivotTol)));
                *outp = pos;
                outp += e;
            }
            return static_cast<Index>(outp - eligible_pos.data());
        };

        auto collectCandidatesSerial = [&]() {
            if (eligible_pos.size() < static_cast<std::size_t>(nnb)) {
                eligible_pos.resize(static_cast<std::size_t>(nnb));
            }
            const Index n = filterEligible();
            for (Index i = 0; i < n; ++i) {
                appendEligibleCandidate(eligible_pos[static_cast<std::size_t>(i)], bfrt_cands,
                                        adaptive_harris_stats_.rejected_pivots);
            }
        };

        auto collectCandidatesFromAlphaSupport = [&](std::vector<BfrtCand>& out) {
            for (Index k : pivot_row_alpha.touched()) {
                const Index pos = nonbasic_pos_[k];
                if (pos < 0) {
                    continue;
                }
                const Real alpha = pivot_row_alpha[k];
                if (!isEligible(k, alpha)) {
                    continue;
                }
                const Real cnorm = col_norms[static_cast<std::size_t>(k)];
                const Real rp = std::abs(alpha) / cnorm;
                if (options_.enable_adaptive_harris && rp < options_.harris_min_relative_pivot) {
                    ++adaptive_harris_stats_.rejected_pivots;
                    continue;
                }
                Real gap = kInf;
                if (need_bfrt_gap_scan) {
                    Real lb = lowerBoundFast(k);
                    Real ub = upperBoundFast(k);
                    gap = (lb != -kInf && ub != kInf) ? (ub - lb) : kInf;
                }
                out.push_back({0.0, 0.0, gap, k});
            }
        };

        auto collectCandidates = [&]() {
#ifdef MIPX_HAS_TBB
            if (options_.enable_sip_parallel_candidates &&
                nnb >= options_.sip_parallel_min_nonbasic && options_.sip_parallel_grain > 0 &&
                sipThreadGatePass() && sip_numerical_gate) {
                tbb::enumerable_thread_specific<std::vector<BfrtCand>> locals;
                tbb::enumerable_thread_specific<Int> local_rejected(0);
                const Index grain = std::max<Index>(1, options_.sip_parallel_grain);
                tbb::parallel_for(
                    tbb::blocked_range<Index>(0, nnb, grain),
                    [&](const tbb::blocked_range<Index>& range) {
                        auto& local = locals.local();
                        Int& rejected = local_rejected.local();
                        local.reserve(local.size() + static_cast<std::size_t>(
                                                         (range.end() - range.begin()) / 4 + 8));
                        for (Index pos = range.begin(); pos < range.end(); ++pos) {
                            appendCandidate(pos, local, rejected);
                        }
                    });

                for (auto& local : locals) {
                    bfrt_cands.insert(bfrt_cands.end(), local.begin(), local.end());
                }
                for (Int r : local_rejected) {
                    adaptive_harris_stats_.rejected_pivots += r;
                }
                return;
            }
#endif
            collectCandidatesSerial();
        };

        // fused_chuzc (#586): each candidate's dual slack and |alpha| are
        // computed as it is collected, with what the passes after the
        // collection read off the candidates (the Harris bound, finiteness, a
        // dual infeasibility past Td), in the collection's order, so each is
        // the value those passes compute. It goes block by block (see
        // scanRatioBlock). The sparse scan counts the nonbasic row entries
        // above kZeroTol, the reduced-cost update's charge, and packs them for
        // it when it is likely to run.
        const bool fused_chuzc = options_.fused_chuzc;
        RatioScan fused;
        static thread_local std::vector<Index> rc_upd_var;
        static thread_local std::vector<Real> rc_upd_alpha;
        Index rc_upd_count = -1;  // -1: not counted
        bool rc_upd_packed = false;
        const Real* fused_rc =
            use_dual_perturbation ? pricing_reduced_cost.data() : reduced_cost_.data();
        const Real* fused_norms = col_norms.data();
        const BasisStatus* fused_status = var_status_.data();
        // The fused scan's candidates, with a block to spare.
        static thread_local std::vector<BfrtCand> fused_cands;
        if (fused_chuzc && fused_cands.size() < static_cast<std::size_t>(nnb + kRatioScanBlock)) {
            fused_cands.resize(static_cast<std::size_t>(nnb + kRatioScanBlock));
        }
        BfrtCand* const fused_out = fused_cands.data();
        struct BlockCopy {
            std::array<Real, kRatioScanBlock> alpha{};
            std::array<Real, kRatioScanBlock> rc{};
            std::array<BasisStatus, kRatioScanBlock> status{};
        };
        struct BlockView {
            const Real* alpha;
            const Real* rc;
            const BasisStatus* status;
        };
        const auto putEntry = [&](Index k, Index j, BlockCopy& b) {
            const auto uj = static_cast<std::size_t>(j);
            b.alpha[uj] = pivot_row_alpha.data()[k];
            b.rc[uj] = fused_rc[k];
            b.status[uj] = fused_status[k];
        };
        // A slot past the end is Basic, which is never eligible.
        const auto gatherBlock = [&](const Index* vars, Index n, BlockCopy& b) -> BlockView {
            if (n == kRatioScanBlock) {
                using simd::NativeReal4;
                for (std::size_t j = 0; j < kRatioScanBlock; j += 8) {
                    NativeReal4::copyAt8(b.alpha.data() + j, pivot_row_alpha.data(), vars + j);
                    NativeReal4::copyAt8(b.rc.data() + j, fused_rc, vars + j);
                }
                for (std::size_t j = 0; j < kRatioScanBlock; j += 16) {
                    NativeReal4::copyAt16(b.status.data() + j, fused_status, vars + j);
                }
                return {b.alpha.data(), b.rc.data(), b.status.data()};
            }
            for (Index j = 0; j < n; ++j) {
                putEntry(vars[j], j, b);
            }
            std::fill(b.status.begin() + n, b.status.end(), BasisStatus::Basic);
            return {b.alpha.data(), b.rc.data(), b.status.data()};
        };
        // Pivots replace few of a wide LP's nonbasic columns, so most blocks
        // of nonbasic_ are a run of consecutive variables but for a few. A
        // whole run is read in place; a run with misfits is copied and they
        // are put over it.
        const Index num_vars = numVars();
        const auto viewNonbasicBlock = [&](const Index* vars, Index n, BlockCopy& b) -> BlockView {
            constexpr int kMaxMisfits = kRatioScanBlock / 4;
            const Real* row = pivot_row_alpha.data();
            Index first = vars[0];
            std::uint32_t misfits = ~0U;  // bit j: vars[j] is one
            if (n == kRatioScanBlock) {
                if (vars[1] - 1 == vars[2] - 2) {
                    first = vars[1] - 1;  // vars[0] may be a misfit itself
                }
                if (first >= 0 && first <= num_vars - kRatioScanBlock) {
                    misfits = 0;
                    for (Index j = 0; j < kRatioScanBlock; ++j) {
                        misfits |= static_cast<std::uint32_t>(vars[j] != first + j) << j;
                    }
                }
            }
            if (misfits == 0) {
                return {row + first, fused_rc + first, fused_status + first};
            }
            if (std::popcount(misfits) > kMaxMisfits) {
                return gatherBlock(vars, n, b);
            }
            std::copy_n(row + first, kRatioScanBlock, b.alpha.begin());
            std::copy_n(fused_rc + first, kRatioScanBlock, b.rc.begin());
            std::copy_n(fused_status + first, kRatioScanBlock, b.status.begin());
            for (; misfits != 0; misfits &= misfits - 1) {
                const Index j = std::countr_zero(misfits);
                putEntry(vars[j], j, b);
            }
            return {b.alpha.data(), b.rc.data(), b.status.data()};
        };
        auto collectFusedDense = [&](const RatioScanRule& rule, RatioScan& scan) {
            BlockCopy block;
            const Index* nb = nonbasic_.data();
            for (Index from = 0; from < nnb; from += kRatioScanBlock) {
                const Index n = std::min(kRatioScanBlock, nnb - from);
                const BlockView v = viewNonbasicBlock(nb + from, n, block);
                scanRatioBlock(rule, nb + from, v.alpha, v.rc, fused_norms, v.status, scan,
                               fused_out);
            }
        };
        auto collectFusedFromAlphaSupport = [&](const RatioScanRule& rule, RatioScan& scan) {
            const auto touched = pivot_row_alpha.touched();
            // Packing pays only if the reduced costs change, so not after a
            // zero step: those come in long runs.
            rc_upd_packed = !last_dual_step_zero;
            if (rc_upd_packed && rc_upd_var.size() < touched.size()) {
                rc_upd_var.resize(touched.size());
                rc_upd_alpha.resize(touched.size());
            }
            BlockCopy block;
            Index* rv = rc_upd_var.data();
            Real* ra = rc_upd_alpha.data();
            Index count = 0;
            const Index size = static_cast<Index>(touched.size());
            for (Index from = 0; from < size; from += kRatioScanBlock) {
                const Index* vars = touched.data() + from;
                const Index n = std::min(kRatioScanBlock, size - from);
                const BlockView v = gatherBlock(vars, n, block);
                if (rc_upd_packed) {
                    for (Index j = 0; j < n; ++j) {
                        rv[count] = vars[j];
                        ra[count] = v.alpha[j];
                        count += static_cast<Index>(v.status[j] != BasisStatus::Basic) &
                                 static_cast<Index>(std::abs(v.alpha[j]) > kZeroTol);
                    }
                } else {
                    for (Index j = 0; j < n; ++j) {
                        count += static_cast<Index>(v.status[j] != BasisStatus::Basic) &
                                 static_cast<Index>(std::abs(v.alpha[j]) > kZeroTol);
                    }
                }
                scanRatioBlock(rule, vars, v.alpha, v.rc, fused_norms, v.status, scan, fused_out);
            }
            rc_upd_count = count;
        };

        // Every eligible nonbasic is a candidate: a step chosen from some of
        // them can be too long for the others, which then lose dual
        // feasibility by any amount (#783).
        const bool use_sparse_candidate_scan =
            static_cast<Index>(pivot_row_alpha.touched().size()) * 2 < nnb;
        // Charge: the positions or row entries the collection reads, then
        // each candidate per pass of the stages below.
        std::uint64_t ratio_visited = use_sparse_candidate_scan ? pivot_row_alpha.touched().size()
                                                                : static_cast<std::uint64_t>(nnb);
        const auto collectFused = [&](bool keep_all) {
            const RatioScanRule rule{.sigma = sigma,
                                     .pivot_tol = kPivotTol,
                                     .dual_tol = kDualTol,
                                     .check_rel_pivot = options_.enable_adaptive_harris,
                                     .min_rel_pivot = options_.harris_min_relative_pivot,
                                     .max_norm = max_col_norm,
                                     .keep_all = keep_all};
            RatioScan scan;
            if (use_sparse_candidate_scan) {
                collectFusedFromAlphaSupport(rule, scan);
            } else {
                collectFusedDense(rule, scan);
            }
            return scan;
        };
        // The taboo below goes over the candidates themselves.
        const bool fused_keep_all = prefilter_widened || pivotTabooApplies(leaving_row);
        if (fused_chuzc) {
            fused = collectFused(fused_keep_all);
            adaptive_harris_stats_.rejected_pivots += fused.rejected;
        } else if (use_sparse_candidate_scan) {
            collectCandidatesFromAlphaSupport(bfrt_cands);
        } else {
            collectCandidates();
        }

        // Taboo columns leave the ordinary candidates only: the repair scan
        // below still admits them, as a repair pivot rejected on fresh
        // factors is held off by repair_rejected_row instead.
        if (pivotTabooApplies(leaving_row)) {
            const auto taboo = [&](const BfrtCand& c) { return isPivotTaboo(c.var); };
            if (fused_chuzc) {
                BfrtCand* const end = std::remove_if(fused_out, fused_out + fused.stored, taboo);
                fused.stored = fused.count = static_cast<Index>(end - fused_out);
            } else {
                std::erase_if(bfrt_cands, taboo);
            }
        }
        // The fused scan may have stored only some of the candidates.
        Index num_cands = fused_chuzc ? fused.count : static_cast<Index>(bfrt_cands.size());

        // An empty ratio test proves infeasibility only if the entries it
        // skipped as too small (below kPivotTol, or rejected for relative
        // size) cannot repair the row either. A free column with alpha 1e-8
        // can close any violation; dropping it reported a feasible LP
        // Infeasible (#237). Admit the skipped entries when, moved over their
        // whole ranges, they could reach the violated bound.
        bool repair_pivot = false;
        // A row only the final primal tolerance holds violated (#695) is not
        // worth a pivot that small.
        const bool final_tol_row =
            leaving_primal_tol < kPrimalTol &&
            (sigma > 0.0 ? leaving_lb - leaving_val : leaving_val - leaving_ub) <= kPrimalTol;
        if (num_cands == 0 && leaving_row != repair_rejected_row && !final_tol_row) {
            ratio_visited += static_cast<std::uint64_t>(nnb);
            const Real violation =
                sigma > 0.0 ? leaving_lb - leaving_val : leaving_val - leaving_ub;
            Real repair = 0.0;
            for (Index pos = 0; pos < nnb; ++pos) {
                const Index k = nonbasic_[pos];
                const Real alpha = pivot_row_alpha[k];
                const BasisStatus st = var_status_[k];
                if (std::abs(alpha) < kRepairPivotTol || st == BasisStatus::Fixed) {
                    continue;
                }
                // The move that helps: x_k up when sigma * alpha < 0.
                const bool up = sigma * alpha < 0.0;
                if (st != BasisStatus::Free && (st == BasisStatus::AtLower) != up) {
                    continue;
                }
                const Real lb = lowerBoundFast(k);
                const Real ub = upperBoundFast(k);
                const Real range =
                    (st == BasisStatus::Free || lb == -kInf || ub == kInf) ? kInf : ub - lb;
                repair += std::abs(alpha) * std::min(range, kRepairMaxStep);
                bfrt_cands.push_back({0.0, 0.0, range, k});
            }
            // The row needs to come back only to within kPrimalTol. On a
            // feasible set of one point the full repair equals the violation,
            // and comparing them exactly let rounding decide (#243).
            if (repair < violation - kPrimalTol) {
                bfrt_cands.clear();
            }
            num_cands = static_cast<Index>(bfrt_cands.size());
            repair_pivot = num_cands > 0;
        }

        // Charged before the exits below, so an empty test is too. The fused
        // scan computes each candidate as it collects it; without it the
        // slack, Harris, sign and finiteness checks below are passes of their
        // own, at most five reads a candidate (the sign and finiteness ones
        // stop early, and a repair skips the rest).
        chargeWork(ActualWorkStats::RatioTest,
                   ratio_visited + (fused_chuzc && !repair_pivot ? 1 : 5) *
                                       static_cast<std::uint64_t>(num_cands));
        ratio_visited = 0;
        lapWork(ActualWorkStats::RatioTest);
        if (num_cands == 0) {
            // The proof needs no dual feasibility: no nonbasic move within its
            // bounds brings the leaving variable towards its violated bound,
            // whatever the reduced costs are. But the violation is read from
            // the updated primal_, and the row from the updated factors: both
            // can be drift. Refactorize and recompute once, and declare only
            // when the same row, still violated on the fresh primals, comes
            // back empty from the fresh factors (or, its violation gone, the
            // row chosen in its place does), as HiGHS rechecks on a fresh
            // INVERT before declaring dual unboundedness. A dual-feasible
            // iterate gets the recheck as well: Netlib cycle under the FT
            // update was declared Infeasible from a violation that was drift
            // (#545, after #237).
            // With the final primal tolerance in force (#695) a point within
            // kPrimalTol was in hand, so it takes a ray that meets the
            // contract and proves it beyond round-off: entries the test
            // skipped, or round-off in the values, can be all of so small a
            // violation. Without one the rows go back to kPrimalTol, where the
            // screen every Infeasible passes (cleanUpUnscaled()) is enough:
            // the violation is past kPrimalTol by then. A ray that fails that
            // too ends the pass at the optimum in hand.
            if (rechecking) {
                storeDualRay(btran_work.dense(), sigma);
                const bool tight = leaving_primal_tol < kPrimalTol;
                if (!loose_optimum ||
                    (dualRayMeetsContract() && dualRayProves(deadline, /*contract_d=*/!tight))) {
                    status_ = Status::Infeasible;
                    break;
                }
                dual_ray_.clear();
                if (tight) {
                    leaving_primal_tol = kPrimalTol;
                    need_infeasible_rebuild = true;
                    ++degeneracy_stats_.final_primal_given_up;
                    continue;
                }
                // The phase may have perturbed the bounds; the optimum held
                // the true ones.
                clearBoundPerturbation();
                primal_ = std::move(loose_optimum->primal);
                dual_ = std::move(loose_optimum->dual);
                reduced_cost_ = std::move(loose_optimum->reduced_cost);
                var_status_ = std::move(loose_optimum->var_status);
                basis_ = std::move(loose_optimum->basis);
                nonbasic_ = std::move(loose_optimum->nonbasic);
                basis_pos_ = std::move(loose_optimum->basis_pos);
                nonbasic_pos_ = std::move(loose_optimum->nonbasic_pos);
                ++basis_epoch;
                // The updates did not make this basis: no backtrack from it.
                backtrack.saved = false;
                // A basis that factored before: were it to come back singular,
                // the slack basis put in its place would be no optimum.
                const Int singular =
                    refactor_stats_.singular_recovery + refactor_stats_.singular_backtrack;
                if (!factorBasis(&RefactorStats::empty_ratio_test)) {
                    break;
                }
                if (refactor_stats_.singular_recovery + refactor_stats_.singular_backtrack !=
                    singular) {
                    status_ = Status::Error;
                    break;
                }
                // The weights are those of the basis left behind.
                dse_weights_valid_ = false;
                dse_row_exact_.clear();
                initDseWeights();
                ++degeneracy_stats_.final_primal_restored;
                status_ = Status::Optimal;
                break;
            }

            if (!factorBasis(&RefactorStats::empty_ratio_test)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            recheck_row = leaving_row;
            recheck_var = basis_[leaving_row];
            ++degeneracy_stats_.retry_iterations;
            ++iterations_;
            continue;
        }

        // Harris ratio test with bound flipping (#278), after HiGHS's
        // HEkkDualRow::choosePossible, chooseFinal and
        // chooseFinalWorkGroupQuad. For candidate k, value_k = |alpha_k| and
        // tight_k = move_k * rc_k, its dual slack, with move_k = +1 at lower
        // and -1 at upper (a free column takes the side that helps the row).
        // The dual step is theta = tight_q / value_q for the entering q.
        //   1. Harris bound: theta_h = min (tight_k + Td) / value_k.
        //   2. Large-step prefilter: keep the candidates with
        //      tight_k <= value_k * s, s = 10 theta_h + 1e-7 and growing
        //      tenfold, until moving them all to their other bounds would
        //      overshoot the row's infeasibility.
        //   3. Groups: group 1 takes tight_k <= value_k * theta_h, group g + 1
        //      those within the Harris bound of the rest, until the bound
        //      ranges passed (sum value_k * range_k) cover the infeasibility.
        //   4. From the last group back, the first whose largest value
        //      exceeds min(0.1 * max value, 1) gives the entering column; the
        //      groups before it flip to their other bounds.
        // A wrong-signed tight_q steps zero (no flips) and q's cost is
        // shifted so its reduced cost is zero, as HiGHS's updateDual does;
        // the shift comes off with the cost perturbation.
        constexpr Real kQuadInitialTotalChange = 1e-12;
        constexpr Real kQuadInitialRemainTheta = 1e100;
        constexpr Real kQuadMaxSelectTheta = 1e18;
        const Real td = kDualTol;
        const Real total_delta = std::abs(leaving_val - target);
        // The repair candidates are not collected by the fused scan.
        const bool fused_ready = fused_chuzc && !repair_pivot;
        BfrtCand* const cands = fused_ready ? fused_out : bfrt_cands.data();
        if (!fused_ready) {
            for (BfrtCand& c : bfrt_cands) {
                const BasisStatus st = var_status_[c.var];
                const Real alpha = pivot_row_alpha[c.var];
                Real move = 1.0;
                if (st == BasisStatus::AtUpper) {
                    move = -1.0;
                } else if (st == BasisStatus::Free) {
                    move = sigma * alpha < 0.0 ? 1.0 : -1.0;
                }
                c.tight = move * reducedCostForPricing(c.var);
                c.value = std::abs(alpha);
            }
        }
        // The groups below assume HiGHS's invariant: no reduced cost is
        // wrong by more than Td. Removing the phase-1 shifts or the
        // perturbation, and the primal pivots that follow, can leave a
        // nonbasic wrong by far more (greenbea: 2e3); a dual pivot on that
        // row then steps zero onto a tiny pivot and shifts its cost by the
        // whole error, and the iterates blow up. Restore the invariant first,
        // as HiGHS's correctDual does at each rebuild, and choose again.
        // Not twice in a row: should round-off leave a candidate wrong right
        // after a repair, the ratio test below copes rather than repairing
        // forever.
        if (dual_repair_pass != loop_pass - 1 &&
            (fused_ready ? fused.dual_infeasible
                         : std::ranges::any_of(bfrt_cands, [td = kDualTol](const BfrtCand& c) {
                               return c.tight < -td && std::isfinite(c.tight);
                           }))) {
            dual_repair_pass = loop_pass;
            bool shifted = false;
            const bool flipped = correctDualInfeasibilities(&shifted);
            if (flipped || shifted) {
                if (flipped) {
                    computePrimals();
                }
                if (shifted) {
                    computeDuals();  // a logical's shift moves y
                }
                rebuildInfeasibleSet();
                continue;
            }
        }
        Real harris_theta = kInf;
        if (fused_ready) {
            harris_theta = fused.harris;
        } else {
            for (const auto& c : bfrt_cands) {
                if (c.tight + td < c.value * harris_theta) {
                    harris_theta = (c.tight + td) / c.value;
                }
            }
        }
        // HiGHS keeps every dual infeasibility within Td (correctDual at each
        // rebuild), so the bound is never negative there. Round-off between
        // rebuilds can still push one past it; a negative bound would drive
        // the tenfold growth below to -inf, so clamp it: the wrong-signed
        // candidates then form the first group and the step is zero.
        harris_theta = std::max(harris_theta, 0.0);
        const bool row_finite =
            std::isfinite(harris_theta) &&
            (fused_ready ? fused.finite : std::ranges::all_of(bfrt_cands, [](const BfrtCand& c) {
                return std::isfinite(c.tight) && std::isfinite(c.value);
            }));
        // Stage 2: large-step prefilter.
        Index work_count = 0;
        if (row_finite) {
            Real total_change = 0.0;
            Real select_theta = 10.0 * harris_theta + 1e-7;
            Int passes = 0;
            // A list that holds only what the first pass can take is compacted
            // rather than swapped. If that pass is not enough, the next needs
            // the rest, in the order the swaps leave: collect them all and
            // start over.
            bool short_list = fused_ready && !fused_keep_all;
            for (;;) {
                // Charge: every candidate left, stored or not.
                ratio_visited += static_cast<std::uint64_t>(num_cands - work_count);
                const Index stored = fused_ready ? fused.stored : num_cands;
                for (Index i = work_count; i < stored; ++i) {
                    auto& c = cands[i];
                    if (c.value * select_theta >= c.tight) {
                        if (fused_ready) {
                            c.gap = kInf;
                            if (need_bfrt_gap_scan) {
                                const Real lb = lowerBoundFast(c.var);
                                const Real ub = upperBoundFast(c.var);
                                c.gap = (lb != -kInf && ub != kInf) ? (ub - lb) : kInf;
                            }
                        }
                        total_change += c.gap * c.value;
                        if (i != work_count) {
                            if (short_list) {
                                cands[work_count] = c;
                            } else {
                                std::swap(cands[work_count], c);
                            }
                        }
                        ++work_count;
                    }
                }
                select_theta *= 10.0;
                ++passes;
                if (total_change >= total_delta || work_count == num_cands) {
                    break;
                }
                if (short_list) {
                    fused.stored = collectFused(/*keep_all=*/true).stored;
                    ++adaptive_harris_stats_.candidate_rescans;
                    short_list = false;
                    ratio_visited -= static_cast<std::uint64_t>(num_cands);
                    work_count = 0;
                    total_change = 0.0;
                    select_theta = 10.0 * harris_theta + 1e-7;
                    passes = 0;
                }
            }
            prefilter_widened = passes > 1;
        }
        // Stage 3: Harris groups.
        static thread_local std::vector<Index> work_group;
        work_group.clear();
        work_group.push_back(0);
        Real final_compare = 0.0;  // the largest value in the groups
        bool groups_ok = row_finite;
        if (groups_ok) {
            const Index full_count = work_count;
            work_count = 0;
            Real total_change = kQuadInitialTotalChange;
            Real select_theta = harris_theta;
            Index prev_work_count = work_count;
            Real prev_remain_theta = kQuadInitialRemainTheta;
            Real prev_select_theta = select_theta;
            bool ulp_raised = false;
            while (select_theta < kQuadMaxSelectTheta) {
                Real remain_theta = kQuadInitialRemainTheta;
                const Index pass_start = work_count;
                ratio_visited += static_cast<std::uint64_t>(full_count - work_count);
                for (Index i = work_count; i < full_count; ++i) {
                    const auto& c = cands[i];
                    if (c.tight <= select_theta * c.value) {
                        total_change += c.value * c.gap;
                        final_compare = std::max(final_compare, c.value);
                        if (i != work_count) {
                            std::swap(cands[work_count], cands[i]);
                        }
                        ++work_count;
                    } else if (c.tight + td < remain_theta * c.value) {
                        remain_theta = (c.tight + td) / c.value;
                    }
                }
                // A pass that admits nothing, under a bound no higher than the
                // one it used, is round-off: a tight above about 1e9 absorbs
                // Td, so (tight + Td) / value times value can fall an ulp
                // short of tight, and the candidate that set the bound never
                // enters. HiGHS's chooseFinalWorkGroupQuad fails the row there
                // and rebuilds, and fresh factors find the same row again
                // (#676: a million retries on a 3x3 LP). Raise the bound one
                // ulp instead: then theta * value reaches tight + Td, so
                // that candidate enters on the next pass. Once in a row, so
                // the loop ends even if that reasoning ever fails.
                if (work_count == pass_start && remain_theta <= select_theta && !ulp_raised) {
                    select_theta = std::nextafter(remain_theta, kInf);
                    ulp_raised = true;
                    continue;
                }
                ulp_raised = false;
                work_group.push_back(work_count);
                select_theta = remain_theta;
                if (work_count == prev_work_count && prev_select_theta == select_theta &&
                    prev_remain_theta == remain_theta) {
                    groups_ok = false;  // no progress: NaN or inf in the row
                    break;
                }
                prev_work_count = work_count;
                prev_select_theta = select_theta;
                prev_remain_theta = remain_theta;
                if (total_change >= total_delta || work_count == full_count) {
                    break;
                }
            }
            if (work_group.size() <= 1) {
                groups_ok = false;
            }
        }
        // Charge: stages 2 and 3 as counted.
        chargeWork(ActualWorkStats::RatioTest, ratio_visited);
        if (!groups_ok) {
            lapWork(ActualWorkStats::RatioTest);
            // HiGHS rebuilds when no group forms; refactorize and choose again.
            // The same row failing again on the next pass fails on the values
            // that rebuild computed, and another would compute them again:
            // stop rather than retry to the iteration limit (#676).
            if (no_group_pass == loop_pass - 1 && no_group_row == leaving_row) {
                status_ = Status::Error;
                break;
            }
            no_group_pass = loop_pass;
            no_group_row = leaving_row;
            if (!factorBasis(&RefactorStats::no_bfrt_group)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            ++degeneracy_stats_.retry_iterations;
            ++iterations_;
            continue;
        }
        // Charge: stage 4's max pass over the groups, and its walk back with
        // the flips, which between them read each grouped candidate at most
        // once.
        chargeWork(ActualWorkStats::RatioTest, 2 * static_cast<std::uint64_t>(work_count));
        // Stage 4: the entering column, then the flips.
        final_compare = std::min(0.1 * final_compare, 1.0);
        Index break_group = -1;
        Index break_index = -1;
        for (Index g = static_cast<Index>(work_group.size()) - 2; g >= 0; --g) {
            Real max_value = 0.0;
            Index max_index = -1;
            for (Index i = work_group[static_cast<std::size_t>(g)];
                 i < work_group[static_cast<std::size_t>(g) + 1]; ++i) {
                const auto& c = cands[i];
                if (max_value < c.value) {
                    max_value = c.value;
                    max_index = i;
                } else if (max_value == c.value && max_index >= 0 && c.var < cands[max_index].var) {
                    max_index = i;
                }
            }
            if (max_index >= 0 && cands[max_index].value > final_compare) {
                break_index = max_index;
                break_group = g;
                break;
            }
        }
        if (break_index < 0) {
            // Only when every value is zero, which eligibility rules out.
            break_index = 0;
            break_group = 0;
        }
        const BfrtCand& chosen = cands[break_index];
        entering_var = chosen.var;
        const bool zero_dual_step = !(chosen.tight > 0.0);
        Int flip_count = 0;
        if (!zero_dual_step) {
            for (Index i = 0; i < work_group[static_cast<std::size_t>(break_group)]; ++i) {
                const Index k = cands[i].var;
                const Real old_value = primal_[k];
                if (var_status_[k] == BasisStatus::AtLower) {
                    primal_[k] = upperBoundFast(k);
                    var_status_[k] = BasisStatus::AtUpper;
                } else if (var_status_[k] == BasisStatus::AtUpper) {
                    primal_[k] = lowerBoundFast(k);
                    var_status_[k] = BasisStatus::AtLower;
                } else {
                    continue;  // a free column has no bound to flip to
                }
                has_flips = true;
                bfrt_flipped.push_back(k);
                bfrt_flip_delta.push_back(primal_[k] - old_value);
                ++flip_count;
            }
        }
        // Track high-flip iterations for early refactorization.
        if (options_.enable_adaptive_harris &&
            flip_count >= options_.bfrt_high_flip_refactor_threshold) {
            ++bfrt_high_flip_iters_;
        } else {
            bfrt_high_flip_iters_ = 0;
        }

        Real alpha_entering = pivot_row_alpha[entering_var];
        lapWork(ActualWorkStats::RatioTest);

        // ---- FTRAN: Compute pivot column ----
        // aq = B^{-1} * a_entering (use matrix_ directly, not augmented_)
        ftranPivotColumn(entering_var);

        // Build sparse nonzero index list for incremental infeasibility updates.
        pivot_col_nz.clear();
        pivot_col_support.clear();
        pivot_col_tiny.clear();
        chargeWork(ActualWorkStats::ColumnSolve, pivot_col_pattern.size());
        for (Index i : pivot_col_pattern) {
            if (pivot_col[i] != 0.0) {
                pivot_col_support.push_back(i);
                if (std::abs(pivot_col[i]) > kZeroTol) {
                    pivot_col_nz.push_back(i);
                } else {
                    pivot_col_tiny.push_back(i);
                }
            }
        }

        // A pivot admitted only to repair the row is small by construction;
        // rejecting it here again would refactorize and pick it forever.
        Real pivot_element = pivot_col[leaving_row];
        if (std::abs(pivot_element) < (repair_pivot ? kRepairPivotTol : kPivotTol)) {
            // A repair pivot that fresh factors reject is round-off, so the
            // row's next empty ratio test, after its recheck on fresh factors
            // (#545), stands as the proof. Updated factors may have drifted,
            // so then only refactorize and try it again.
            if (repair_pivot && lu_.numUpdates() == 0) {
                repair_rejected_row = leaving_row;
            }
            if (!repair_pivot && lu_.numUpdates() == 0) {
                if (!pivotTabooApplies(leaving_row)) {
                    pivot_taboo_row = leaving_row;
                    pivot_taboo_leaving = basis_[leaving_row];
                    pivot_taboo_epoch = basis_epoch;
                    pivot_taboo_vars.clear();
                }
                pivot_taboo_vars.push_back(entering_var);
            }
            undoBoundFlips();
            // Numerically degenerate pivot. Refactorize and retry.
            if (!factorBasis(&RefactorStats::pivot_rejected)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            continue;
        }
        // The pivot element computed by row (BTRAN, then the row of B^-1 N)
        // and by column (FTRAN) agree up to round-off on sound factors. When
        // they do not, the updated factors have drifted, and pivoting on them
        // takes steps the model does not have: after addRows a 5% mismatch
        // on a 3e-6 pivot moved a column by 8e15 and ended in a false Optimal
        // (#241). Refactorize and choose again from fresh factors.
        if (lu_.numUpdates() > 0 &&
            std::abs(pivot_element - alpha_entering) >
                kAlphaTroubleTol * std::min(std::abs(pivot_element), std::abs(alpha_entering))) {
            undoBoundFlips();
            if (!factorBasis(&RefactorStats::pivot_mismatch)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            continue;
        }
        // The pivot stands, so the basis changes and a rejected repair may
        // be retried.
        repair_rejected_row = -1;
        lapWork(ActualWorkStats::ColumnSolve);

        // The flips move x_B by -B^{-1} sum_j a_j delta_j on the factors of
        // the basis they were chosen on, and the primal step below is then
        // taken from the leaving row's moved value, as HiGHS's updateFlip
        // before updatePrimal (Koberstein 2005, alg. 7, step 14).
        flip_pattern.clear();
        if (has_flips) {
            ++adaptive_harris_stats_.bfrt_flip_iterations;
        }
        if (has_flips && options_.bfrt_sparse_flip_update) {
            const auto addFlipEntry = [&](Index i, Real v) {
                const auto ui = static_cast<std::size_t>(i);
                if (flip_mark[ui] == 0) {
                    flip_mark[ui] = 1;
                    flip_pattern.push_back(i);
                }
                flip_col[ui] += v;
            };
            for (std::size_t f = 0; f < bfrt_flipped.size(); ++f) {
                const Index k = bfrt_flipped[f];
                const Real delta = bfrt_flip_delta[f];
                if (k < num_cols_) {
                    const auto cv = matrix_.col(k);
                    for (Index p = 0; p < cv.size(); ++p) {
                        addFlipEntry(cv.indices[p], cv.values[p] * delta);
                    }
                } else {
                    addFlipEntry(k - num_cols_, -delta);
                }
            }
            for (Index i : flip_pattern) {
                flip_mark[static_cast<std::size_t>(i)] = 0;
            }
            // Charge: the flipped columns' entries, and the pattern before and
            // after the FTRAN.
            if (actual_work_open_) {
                std::uint64_t visited = flip_pattern.size() + bfrt_flipped.size();
                for (const Index k : bfrt_flipped) {
                    visited +=
                        k < num_cols_ ? static_cast<std::uint64_t>(matrix_.col(k).size()) : 0;
                }
                chargeWork(ActualWorkStats::FlipUpdate, visited);
            }
            lu_.ftranSparse(flip_col, flip_pattern);
            Real* rx = liveRowX();
            chargeWork(ActualWorkStats::FlipUpdate, flip_pattern.size());
            for (Index i : flip_pattern) {
                const auto ui = static_cast<std::size_t>(i);
                const Real v = rx[ui] - flip_col[ui];
                rx[ui] = v;
                primal_[basis_[i]] = v;
                flip_col[ui] = 0.0;
            }
            leaving_val = primal_[leaving_var];
        }
        lapWork(ActualWorkStats::FlipUpdate);

        // ---- UPDATE ----
        // Dual step size: delta_dual = sigma * (bound violation) / alpha_entering? No.
        // The dual step: theta_d = -rc_entering / alpha_entering (to drive rc_entering to 0
        // in the correct direction). Actually:
        // theta_d = best_ratio (the dual ratio test result).
        // But we need the sign right.
        //
        // Standard dual simplex update:
        // Primal step for leaving var:
        //   If below lower: leaving moves to lower bound. Step = (lower - val) / pivot_element.
        //   But pivot_element = (B^{-1} a_entering)[leaving_row].
        //
        // Let's use the direct approach:
        // theta_p = primal step = (target - leaving_val) / pivot_element
        // where target is the bound we're moving toward.
        Real theta_p = (leaving_val - target) / pivot_element;

        // Update primal values of basic variables.
        // A zero entry leaves its primal unchanged, so the support suffices.
        // The row-indexed copy is written beside primal_ (#564); the leaving
        // row's is refreshed at the swap.
        {
            Real* rx = liveRowX();
            chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_support.size());
            for (Index i : pivot_col_support) {
                if (i != leaving_row) {
                    const Real v = rx[i] - theta_p * pivot_col[i];
                    rx[i] = v;
                    primal_[basis_[i]] = v;
                }
            }
        }
        primal_[leaving_var] = target;  // leaving goes to its bound

        // Entering variable primal: x_entering changes by theta_p.
        Real old_entering_val = primal_[entering_var];
        primal_[entering_var] = old_entering_val + theta_p;

        // If BFRT flipped variables, recompute primals after the basis swap.

        lapWork(ActualWorkStats::PrimalUpdate);
        if (cutoff_on) {
            // The objective moves by the entering step and the flips, each at
            // its reduced cost before the pivot.
            Real gain = reduced_cost_[entering_var] * theta_p;
            for (std::size_t f = 0; f < bfrt_flipped.size(); ++f) {
                gain += reduced_cost_[bfrt_flipped[f]] * bfrt_flip_delta[f];
            }
            cutoff_check.estimate += gain;
        }
        // Update reduced costs.
        Real theta_d = reduced_cost_[entering_var] / alpha_entering;
        if (zero_dual_step) {
            // A wrong-signed (within Harris) reduced cost steps zero; shift
            // the entering cost so the reduced cost it leaves is zero, as
            // HiGHS's shiftCost. A logical's shift goes through its row, as
            // in correctDualInfeasibilities: that moves its reduced cost
            // alone, so the other reduced costs stay those of the new basis.
            theta_d = 0.0;
            const Real delta = -reduced_cost_[entering_var];
            if (entering_var < num_cols_) {
                addCostShift(entering_var, delta);
            } else {
                const auto rv = matrix_.row(entering_var - num_cols_);
                for (Index p = 0; p < rv.size(); ++p) {
                    addCostShift(rv.indices[p], delta * rv.values[p]);
                }
            }
            if (delta != 0.0) {
                ++degeneracy_stats_.zero_step_cost_shifts;
            }
        }
        if (std::abs(theta_d) <= kDualZeroStepTol) {
            ++degeneracy_stats_.dual_zero_steps;
            ++dual_zero_step_streak;
            ++stall_cost_streak;
            degeneracy_stats_.max_dual_zero_step_streak =
                std::max(degeneracy_stats_.max_dual_zero_step_streak, dual_zero_step_streak);
        } else {
            dual_zero_step_streak = 0;
            stall_cost_streak = 0;
        }
        // Only the row-price support can have alpha_k != 0, so walking it
        // instead of every nonbasic gives the same reduced costs (each k is
        // updated on its own) at O(support) rather than O(n) (#281). A zero
        // step changes none (#838).
        // Charge: after the fused sparse scan the nonbasic entries it counted,
        // else the row's support, whichever loop below runs, if any: the
        // charges from before #838, so work limits fall where they did.
        // updateRowDuals charges y's.
        chargeWork(ActualWorkStats::DualUpdate, rc_upd_count >= 0
                                                    ? static_cast<std::uint64_t>(rc_upd_count)
                                                    : pivot_row_alpha.touched().size());
        last_dual_step_zero = theta_d == 0.0;
        if (last_dual_step_zero) {
            // Nothing to update.
        } else if (rc_upd_packed) {
            // The same entries, packed by the collection; the entering
            // column's is among them and is overwritten just below.
            for (Index i = 0; i < rc_upd_count; ++i) {
                reduced_cost_[rc_upd_var[static_cast<std::size_t>(i)]] -=
                    theta_d * rc_upd_alpha[static_cast<std::size_t>(i)];
            }
        } else if (!use_sparse_candidate_scan &&
                   static_cast<Index>(pivot_row_alpha.touched().size()) >= numVars() / 8) {
            // A dense row: every variable in order, which vectorizes, instead
            // of the support in the row price's. Dense for the nonbasics alone
            // is not enough where the basics are many times more.
            subtractRowStep(reduced_cost_.data(), pivot_row_alpha.data(),
                            options_.row_price_nonbasic_only ? nullptr : nonbasic_pos_.data(),
                            theta_d, kZeroTol, numVars());
        } else {
            for (Index k : pivot_row_alpha.touched()) {
                if (k == entering_var || nonbasic_pos_[k] < 0) {
                    continue;
                }
                Real alpha_k = pivot_row_alpha[k];
                if (std::abs(alpha_k) > kZeroTol) {
                    reduced_cost_[k] -= theta_d * alpha_k;
                }
            }
        }
        reduced_cost_[entering_var] = 0.0;  // entering becomes basic

        // Update dual values.
        updateRowDuals(theta_d);  // btran_work still holds btran result

        // Reduced cost of leaving var (now nonbasic).
        // The leaving var was basic (rc=0). Its column through B^{-1} gives e_r.
        // So alpha_leaving_self = rho^T * a_leaving = 1.
        // rc_leaving_new = 0 - theta_d * 1 = -theta_d.
        reduced_cost_[leaving_var] = -theta_d;

        // ---- Swap basis ----
        // Entering goes into basis at leaving_row position.
        // Leaving goes nonbasic.
        ++basis_epoch;
        basis_[leaving_row] = entering_var;
        refreshRowBounds(leaving_row);
        refreshRowX(leaving_row);
        basis_pos_[entering_var] = leaving_row;
        basis_pos_[leaving_var] = -1;

        var_status_[entering_var] = BasisStatus::Basic;

        // Set leaving variable status based on which bound it moved to.
        if (sigma > 0.0) {
            // Moved to lower bound.
            Real lb = varLower(leaving_var);
            Real ub = varUpper(leaving_var);
            if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                var_status_[leaving_var] = BasisStatus::Fixed;
            } else {
                var_status_[leaving_var] = BasisStatus::AtLower;
            }
        } else {
            Real lb = varLower(leaving_var);
            Real ub = varUpper(leaving_var);
            if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                var_status_[leaving_var] = BasisStatus::Fixed;
            } else {
                var_status_[leaving_var] = BasisStatus::AtUpper;
            }
        }
        if (remove_on_leave) {
            removeLeavingPerturbation(leaving_var);
        }

        // Update nonbasic list.
        // Remove entering_var, add leaving_var.
        Index nb_pos = nonbasic_pos_[entering_var];
        if (nb_pos >= 0) {
            nonbasic_[nb_pos] = leaving_var;
            nonbasic_pos_[leaving_var] = nb_pos;
            nonbasic_pos_[entering_var] = -1;
            pivotNonbasicRows(entering_var, leaving_var);
        }

        lapWork(ActualWorkStats::DualUpdate);
        // ---- Update pricing weights ----
        // Must happen before LU update since we need the old basis factorization.
        //
        // mipx's own Devex weight update (the default).
        // A zero entry only clamps its weight to kDualTol, and every weight
        // is at least that except devex_clamp_row_, so the support plus
        // that one row give what a dense loop over all rows gives (#281).
        auto updateMipxDevexWeights = [&]() {
            // Charge: the rows this update visits.
            chargeWork(ActualWorkStats::WeightUpdate, devex_clamp_row_ == kDevexClampAll
                                                          ? static_cast<std::uint64_t>(num_rows_)
                                                          : pivot_col_support.size());
            Real pivot_sq = pivot_col[leaving_row] * pivot_col[leaving_row];
            auto updateDevexRow = [&](Index i) {
                Real ratio = pivot_col[i] / pivot_col[leaving_row];
                devex_weights_[i] = std::max(
                    kDualTol, devex_weights_[i] + ratio * ratio * devex_weights_[leaving_row]);
            };
            if (devex_clamp_row_ == kDevexClampAll) {
                for (Index i = 0; i < num_rows_; ++i) {
                    if (i != leaving_row) {
                        updateDevexRow(i);
                    }
                }
            } else {
                for (Index i : pivot_col_support) {
                    if (i != leaving_row) {
                        updateDevexRow(i);
                    }
                }
                if (devex_clamp_row_ >= 0 && devex_clamp_row_ < num_rows_ &&
                    devex_clamp_row_ != leaving_row && pivot_col[devex_clamp_row_] == 0.0) {
                    devex_weights_[devex_clamp_row_] =
                        std::max(kDualTol, devex_weights_[devex_clamp_row_]);
                }
            }
            devex_weights_[leaving_row] = 1.0 / pivot_sq;
            devex_clamp_row_ = leaving_row;
        };
        // The weight update clamps this row's weight, in the column or not.
        const Index clamped_row = devex_clamp_row_;
        if (clamped_row == kDevexClampAll) {
            short_live = false;
        }
        if (dse_active_) {
            // DSE (Dual Steepest Edge) weight update via Goldfarb-Forrest formula.
            //
            // tau_p = B^{-T} e_p is already in `work` from the BTRAN above.
            // d = B^{-1} a_q is `pivot_col` (FTRAN result).
            // w_p = devex_weights_[leaving_row] = ||tau_p||^2.
            //
            // Compute v = B^{-1} tau_p (extra FTRAN for DSE).
            // Then v_i = dot(B^{-T} e_i, tau_p), used in the update formula:
            //   w_i_new = w_i - 2*(d_i/d_p)*v_i + (d_i/d_p)^2 * w_p
            //   w_p_new = w_p / (d_p^2)

            // Track DSE FTRAN cost for fallback decision (includes LU work).
            double lu_work_before_dse = lu_.workUnits().units();

            const bool fused = options_.fused_update_passes;
            const std::size_t tau_count = btran_work.touched().size();
            // v = B^{-1} tau, zero off v_pattern.
            const Real* v = nullptr;
            std::span<const Index> v_pattern;
            if (fused) {
                // tau is btran_work's, with its pattern, and nothing reads
                // it after this: the FTRAN takes the same input in place, and
                // the next BTRAN's clear goes by v's pattern.
                lu_.ftranSparse(btran_work.dense(), btran_work.touchedMut());
                v = btran_work.data();
                v_pattern = btran_work.touched();
            } else {
                // tau by the BTRAN result's pattern, over the last v's pattern.
                chargeWork(ActualWorkStats::WeightUpdate, dse_tau_pattern.size());
                for (Index i : dse_tau_pattern) {
                    dse_tau[static_cast<std::size_t>(i)] = 0.0;
                }
                dse_tau_pattern.clear();
                for (Index i : btran_work.touched()) {
                    dse_tau[static_cast<std::size_t>(i)] = btran_work[i];
                    dse_tau_pattern.push_back(i);
                }
                // Charge: the copy (the last v's clear is charged above).
                chargeWork(ActualWorkStats::WeightUpdate, dse_tau_pattern.size());
                lu_.ftranSparse(dse_tau, dse_tau_pattern);
                v = dse_tau.data();
                v_pattern = dse_tau_pattern;
            }

            const Real d_p = pivot_col[leaving_row];
            const Real d_p_inv = 1.0 / d_p;
            const Real w_p = devex_weights_[leaving_row];

            auto storeDseWeight = [&](Index i, Real weight) {
                // Approximation errors can grow across many warm re-solves.
                // Restart pricing before a nonfinite estimate hides a row.
                if (dse_weights_valid_ && !std::isfinite(weight)) {
                    dse_weights_valid_ = false;
                }
                devex_weights_[i] = std::max(kDualTol, weight);
            };

            // A row with d_i == 0 keeps w_i exactly, which only clamps it to
            // kDualTol, and every weight but devex_clamp_row_ is already at
            // least that: the support of d plus that row give what a loop over
            // all rows gives (as for Devex, #281), and v is read only there.
            auto updateDseRow = [&](Index i) {
                const Real d_i = pivot_col[i];
                const Real ratio = d_i * d_p_inv;
                const Real v_i = v[i];
                storeDseWeight(i, devex_weights_[i] - 2.0 * ratio * v_i + ratio * ratio * w_p);
            };
            // The fused loops: storeDseWeight's finiteness test folded into
            // one flag (|x| <= max is false for inf and NaN alike), read
            // once after the loop.
            constexpr Real kFiniteMax = std::numeric_limits<Real>::max();
            Real* const weights = devex_weights_.data();
            const Real* const col = pivot_col.data();
            unsigned nonfinite = 0;
            // Every row in [lo, hi): a row with d_i == 0 keeps w_i (only the
            // clamp, as above), selected rather than branched on, so the
            // loop vectorizes and v is read at every row but used only where
            // d_i != 0, as in the indexed loop. The arrays are distinct.
            // Bit-identity rests on the invariant above: every weight but
            // devex_clamp_row_ is at least kDualTol (or kDevexClampAll is
            // set, which keeps the full loop), so clamping the rows the
            // indexed loop skips changes none of them. A writer that stores a
            // weight below kDualTol must set devex_clamp_row_.
            auto updateDseRange = [d_p_inv, w_p](Real* __restrict__ w, const Real* __restrict__ d,
                                                 const Real* __restrict__ vv, Index lo, Index hi) {
                unsigned bad = 0;
                for (Index i = lo; i < hi; ++i) {
                    const Real d_i = d[i];
                    const Real ratio = d_i * d_p_inv;
                    const Real w_i = w[i];
                    const Real updated = w_i - 2.0 * ratio * vv[i] + ratio * ratio * w_p;
                    const bool moved = d_i != 0.0;
                    const Real weight = moved ? updated : w_i;
                    bad |= static_cast<unsigned>(moved & !(std::abs(weight) <= kFiniteMax));
                    w[i] = std::max(kDualTol, weight);
                }
                return bad;
            };
            // Past this share of rows in d's support, the dense loop is the
            // cheaper one (#587).
            constexpr std::size_t kDseDenseUpdateRatio = 8;
            std::size_t dse_rows = pivot_col_support.size();
            if (fused && devex_clamp_row_ != kDevexClampAll &&
                pivot_col_support.size() * kDseDenseUpdateRatio >
                    static_cast<std::size_t>(num_rows_)) {
                nonfinite |= updateDseRange(weights, col, v, 0, leaving_row);
                nonfinite |= updateDseRange(weights, col, v, leaving_row + 1, num_rows_);
            } else if (fused && devex_clamp_row_ != kDevexClampAll) {
                for (Index i : pivot_col_support) {
                    if (i != leaving_row) {
                        const Real d_i = col[i];
                        const Real ratio = d_i * d_p_inv;
                        const Real weight = weights[i] - 2.0 * ratio * v[i] + ratio * ratio * w_p;
                        nonfinite |= static_cast<unsigned>(!(std::abs(weight) <= kFiniteMax));
                        weights[i] = std::max(kDualTol, weight);
                    }
                }
                if (devex_clamp_row_ >= 0 && devex_clamp_row_ < num_rows_ &&
                    devex_clamp_row_ != leaving_row) {
                    weights[devex_clamp_row_] = std::max(kDualTol, weights[devex_clamp_row_]);
                }
            } else if (devex_clamp_row_ == kDevexClampAll) {
                for (Index i = 0; i < num_rows_; ++i) {
                    if (i != leaving_row) {
                        updateDseRow(i);
                    }
                }
                dse_rows = static_cast<std::size_t>(num_rows_);
            } else {
                for (Index i : pivot_col_support) {
                    if (i != leaving_row) {
                        updateDseRow(i);
                    }
                }
                if (devex_clamp_row_ >= 0 && devex_clamp_row_ < num_rows_ &&
                    devex_clamp_row_ != leaving_row) {
                    devex_weights_[devex_clamp_row_] =
                        std::max(kDualTol, devex_weights_[devex_clamp_row_]);
                }
            }
            // Charge: the rows the update visits. Unlike dse_rows, which the
            // fallback rule reads, the dense loop's are all of them.
            const bool dse_all_rows = devex_clamp_row_ == kDevexClampAll ||
                                      (fused && pivot_col_support.size() * kDseDenseUpdateRatio >
                                                    static_cast<std::size_t>(num_rows_));
            chargeWork(ActualWorkStats::WeightUpdate, dse_all_rows
                                                          ? static_cast<std::uint64_t>(num_rows_)
                                                          : pivot_col_support.size());
            if (nonfinite != 0) {
                dse_weights_valid_ = false;
            }
            storeDseWeight(leaving_row, w_p / (d_p * d_p));
            if (retainDseWeights() && !dse_weights_valid_) {
                dse_row_exact_.clear();
                std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
                short_live = false;
            }
            // Every weight is now at least kDualTol.
            devex_clamp_row_ = -1;

            double dse_extra_work = lu_.workUnits().units() - lu_work_before_dse +
                                    static_cast<double>(tau_count + dse_rows);

            ++dse_pivots_since_init_;

            if (dse_stall_switched_) {
                // Back on DSE after a Devex stall (#712): no fallback again.
            } else if (options_.pricing == PricingStrategy::Auto &&
                       options_.dse_fallback_rule == DseFallbackRule::HiGHS) {
                // HEkk::switchToDevex, after this iteration's densities join
                // their running averages (updateOperationResultDensity).
                auto& sw = highs_dse_switch_;
                const Real inv_m = 1.0 / static_cast<Real>(std::max<Index>(num_rows_, 1));
                // HiGHS prices the row over the nonbasic columns only, so
                // count the structurals that were nonbasic before the swap
                // above: the entering one, not the leaving one. A
                // nonbasic-only row price has no others in the row, so its
                // assembly counted them (#840).
                std::size_t row_ap_count = 0;
                if (options_.row_price_nonbasic_only) {
                    row_ap_count = pivot_row_structurals;
                } else {
                    for (Index k : pivot_row_alpha.touched()) {
                        if (k < num_cols_ &&
                            (k == entering_var || (basis_pos_[k] < 0 && k != leaving_var))) {
                            ++row_ap_count;
                        }
                    }
                }
                auto runningAverage = [](Real& density, Real local) {
                    constexpr Real kRunningAverageMultiplier = 0.05;
                    density = (1.0 - kRunningAverageMultiplier) * density +
                              kRunningAverageMultiplier * local;
                };
                runningAverage(sw.row_ep_density, static_cast<Real>(tau_count) * inv_m);
                runningAverage(sw.col_aq_density,
                               static_cast<Real>(pivot_col_support.size()) * inv_m);
                runningAverage(sw.row_ap_density,
                               static_cast<Real>(row_ap_count) /
                                   static_cast<Real>(std::max<Index>(num_cols_, 1)));
                runningAverage(sw.row_dse_density, static_cast<Real>(v_pattern.size()) * inv_m);
                constexpr Real kCostlyDseMeasureLimit = 1000.0;
                constexpr Real kCostlyDseMinimumDensity = 0.01;
                constexpr Real kCostlyDseFractionNumTotalIterationBeforeSwitch = 0.1;
                constexpr Real kCostlyDseFractionNumCostlyDseIterationBeforeSwitch = 0.05;
                const Real denominator =
                    std::max({sw.row_ep_density, sw.col_aq_density, sw.row_ap_density});
                Real costly_measure = 0.0;
                if (denominator > 0.0) {
                    costly_measure = sw.row_dse_density / denominator;
                    costly_measure *= costly_measure;
                }
                bool switch_to_devex = false;
                if (costly_measure > kCostlyDseMeasureLimit &&
                    sw.row_dse_density > kCostlyDseMinimumDensity) {
                    ++sw.num_costly_iterations;
                    // HiGHS has counted this iteration by now (updatePivots).
                    const Real local_iterations =
                        static_cast<Real>(iterations_ + 1 - sw.iteration0);
                    const Real local_num_tot = static_cast<Real>(num_cols_ + num_rows_);
                    switch_to_devex =
                        static_cast<Real>(sw.num_costly_iterations) >
                            local_iterations *
                                kCostlyDseFractionNumCostlyDseIterationBeforeSwitch &&
                        local_iterations >
                            kCostlyDseFractionNumTotalIterationBeforeSwitch * local_num_tot;
                    if (switch_to_devex) {
                        ++dse_fallback_stats_.density;
                    }
                }
                if (!switch_to_devex && sw.avg_log_low_error + sw.avg_log_high_error >
                                            options_.dse_weight_log_error_threshold) {
                    switch_to_devex = true;
                    ++dse_fallback_stats_.weight_error;
                }
                if (switch_to_devex) {
                    fallbackToDevex();
                }
            } else if (options_.pricing == PricingStrategy::Auto) {
                // Accumulate cost tracking for auto-fallback.
                dse_btran_work_ += dse_extra_work;
                ++dse_window_pivots_;

                // Early warmup check: if DSE is expensive in the first
                // few pivots, fall back immediately without waiting for
                // the full evaluation window.
                const bool warmup_check = dse_pivots_since_init_ <= options_.dse_warmup_window &&
                                          dse_window_pivots_ >= options_.dse_warmup_window;
                const bool window_check = dse_window_pivots_ >= options_.dse_fallback_window;

                if (warmup_check || window_check) {
                    // Check if DSE cost exceeds threshold.
                    if (dse_total_work_ > 0.0 &&
                        dse_btran_work_ / dse_total_work_ > options_.dse_fallback_cost_ratio) {
                        fallbackToDevex();
                        ++dse_fallback_stats_.cost;
                    }
                    dse_btran_work_ = 0.0;
                    dse_total_work_ = 0.0;
                    dse_window_pivots_ = 0;
                }
                // Fall back if DSE is not helping with degeneracy: a long
                // degenerate pivot streak under DSE suggests the weights are
                // not guiding the solver well (common with approximate init).
                if (dse_active_ && degenerate_pivot_streak >= options_.dse_fallback_window) {
                    fallbackToDevex();
                    ++dse_fallback_stats_.degenerate;
                }
            }
        } else if (highs_devex) {
            // HiGHS's dual Devex (#568): HEkkDual::newDevexFramework and
            // HEkk::updateDualDevexWeights, each part apart.
            //
            // The pivotal row's exact weight in the framework: its squares
            // over the reference variables nonbasic before this pivot's swap
            // above, i.e. the entering one and the nonbasic ones but the
            // leaving one (HEkkDualRow::computeDevexWeight), at least 1.
            if (devex_reference_.size() != static_cast<std::size_t>(numVars())) {
                // A new basis mid-pass (setupInitialBasis, which also ends
                // DSE for the pass) dropped the reference set: begin one at
                // the basis before this pivot, as at a pass start.
                beginDevexFramework(entering_var, leaving_var);
                short_live = false;
            }
            Real computed_weight = 0.0;
            // Charge: the row's support here, the column's below (mipx's own
            // update charges its own).
            chargeWork(ActualWorkStats::WeightUpdate,
                       pivot_row_alpha.touched().size() +
                           (options_.devex_highs_update ? pivot_col_support.size() : 0));
            for (Index k : pivot_row_alpha.touched()) {
                const bool was_nonbasic =
                    k == entering_var || (k != leaving_var && basis_pos_[k] < 0);
                if (was_nonbasic && devex_reference_[static_cast<std::size_t>(k)] != 0) {
                    const Real a = pivot_row_alpha[k];
                    computed_weight += a * a;
                }
            }
            computed_weight = std::max(1.0, computed_weight);
            bool new_framework = false;
            if (options_.devex_highs_framework) {
                // Off by over 3x in the norm (9x in the squared weight) either
                // way, or past max(25, m / 1e-2) pivots in the framework.
                constexpr Real kMaxAllowedDevexWeightRatio = 3.0;
                constexpr std::int64_t kMinAbsNumberDevexIterations = 25;
                constexpr Real kMinRlvNumberDevexIterations = 1e-2;
                const Real updated_weight = devex_weights_[leaving_row];
                const Real devex_ratio =
                    std::max(updated_weight / computed_weight, computed_weight / updated_weight);
                const std::int64_t iteration_limit =
                    std::max(kMinAbsNumberDevexIterations,
                             static_cast<std::int64_t>(static_cast<Real>(num_rows_) /
                                                       kMinRlvNumberDevexIterations));
                const bool accept_ratio =
                    devex_ratio <= kMaxAllowedDevexWeightRatio * kMaxAllowedDevexWeightRatio;
                const bool accept_iterations = devex_reset_count_ <= iteration_limit;
                new_framework = !accept_ratio || !accept_iterations;
            }
            if (options_.devex_highs_update) {
                // Weights restored from elsewhere may sit below kDualTol;
                // the max update never lowers one, so clamp them first.
                if (devex_clamp_row_ == kDevexClampAll) {
                    for (Real& w : devex_weights_) {
                        w = std::max(kDualTol, w);
                    }
                } else if (devex_clamp_row_ >= 0 && devex_clamp_row_ < num_rows_) {
                    devex_weights_[devex_clamp_row_] =
                        std::max(kDualTol, devex_weights_[devex_clamp_row_]);
                }
                const Real alpha_p = pivot_col[leaving_row];
                const Real new_pivotal_weight =
                    std::max(1.0, computed_weight / (alpha_p * alpha_p));
                for (Index i : pivot_col_support) {
                    const Real a = pivot_col[i];
                    devex_weights_[i] = std::max(devex_weights_[i], new_pivotal_weight * a * a);
                }
                devex_weights_[leaving_row] = new_pivotal_weight;
                devex_clamp_row_ = -1;
            } else {
                updateMipxDevexWeights();
            }
            ++devex_reset_count_;
            if (options_.devex_highs_framework ? new_framework
                                               : devex_reset_count_ >= kDevexResetFreq) {
                beginDevexFramework();
                short_live = false;
            }
        } else {
            updateMipxDevexWeights();
            ++devex_reset_count_;
            if (devex_reset_count_ >= kDevexResetFreq) {
                chargeWork(ActualWorkStats::WeightUpdate, devex_weights_.size());
                std::fill(devex_weights_.begin(), devex_weights_.end(), 1.0);
                devex_reset_count_ = 0;
                short_live = false;
            }
        }
        short_touched_rows =
            0.95 * short_touched_rows +
            0.05 * static_cast<Real>(pivot_col_support.size() + flip_pattern.size());

        lapWork(ActualWorkStats::WeightUpdate);
        // ---- LU update ----
        // Reuse transformed pivot column and avoid a second FTRAN in LU update.
        lu_.updateFromFtranColumn(
            leaving_row,
            std::span<const Real>(pivot_col.data(), static_cast<std::size_t>(num_rows_)),
            pivot_col_pattern, SparseLU::Spike::Keep);

        lapWork(ActualWorkStats::LuUpdate);

        ++degeneracy_stats_.dual_pivots;
        // Auto's Devex has stalled for long enough: back to DSE, with exact
        // weights kept across refactorizations, for the rest of the call
        // (#712).
        if (!dse_active_ && dse_fell_back_ && options_.pricing == PricingStrategy::Auto &&
            !dse_stall_switched_) {
            const Int switch_pivots = devexStallSwitchPivots();
            if (switch_pivots > 0 && ++auto_devex_pivots_ >= switch_pivots) {
                dse_stall_switched_ = true;
                dse_fell_back_ = false;
                dse_active_ = true;
                // Exact weights, whatever dse_exact_init_max_dim says: unit
                // weights are exact only at a slack basis, and from the
                // stalled one they cost neos-787933 133k DSE pivots against
                // 37k. The m BTRANs are few beside the >= 25 m pivots that
                // the default threshold has already spent. They wait for the
                // next initialization (the CHUZR's, or a refactorization's),
                // as this pivot's LU update may have left a refactorization
                // due. A non-finite norm there falls back to unit weights.
                dse_weights_valid_ = false;
                dse_exact_init_pending_ = true;
                devex_reset_count_ = 0;
                devex_clamp_row_ = -1;
                dse_pivots_since_init_ = 0;
                ++dse_fallback_stats_.devex_stall_switches;
            }
        }
        if (!bfrt_flipped.empty()) {
            degeneracy_stats_.bound_flips += static_cast<Int>(bfrt_flipped.size());
            ++degeneracy_stats_.flip_pivots;
        }
        ++iterations_;
        const bool dual_step_primal_degenerate =
            std::abs(theta_p) <= options_.adaptive_refactor_degenerate_pivot_tol;
        if (dual_step_primal_degenerate) {
            ++degenerate_pivot_streak;
            ++degeneracy_stats_.dual_degenerate_pivots;
            degeneracy_stats_.max_degenerate_streak =
                std::max(degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
        } else {
            degenerate_pivot_streak = 0;
        }
        countStallPivot(dual_step_primal_degenerate);

        // Check if refactorization needed.
        const SparseLU::RefactorReason lu_reason = lu_.refactorReason();
        bool should_refactorize = lu_reason != SparseLU::RefactorReason::None;
        Int RefactorStats::* trigger = refactorTrigger(lu_reason);
        if (!should_refactorize && options_.enable_adaptive_refactorization &&
            degenerate_pivot_streak >= options_.adaptive_refactor_stall_pivots &&
            lu_.numUpdates() >= options_.adaptive_refactor_min_updates) {
            should_refactorize = true;
        }
        // Early refactorization after consecutive high-flip-count BFRT iterations.
        if (!should_refactorize && options_.enable_adaptive_harris && bfrt_high_flip_iters_ >= 3 &&
            lu_.numUpdates() >= 4) {
            should_refactorize = true;
            trigger = &RefactorStats::bfrt_high_flip;
            bfrt_high_flip_iters_ = 0;
            ++adaptive_harris_stats_.bfrt_high_flip_refactors;
        }

        if (should_refactorize) {
            if (!factorBasis(trigger)) {
                break;
            }
            computePrimals();
            computeDuals();
            initDseWeights();
            degenerate_pivot_streak = 0;
            resetPrimalFeasibleProgress();
            primal_feasible_pivots_since_refactor = 0;

            // Re-apply cost shifts if still active.
            if (has_cost_shift) {
                computeDuals();
            }
            bool shifted = false;
            if (correctDualInfeasibilities(&shifted)) {
                computePrimals();
            }
            if (shifted) {
                computeDuals();  // a logical's shift moves y
            }
            rebuildInfeasibleSet();
        } else if (has_flips && !options_.bfrt_sparse_flip_update) {
            // BFRT flipped nonbasic variables, so the incremental primal
            // update is inexact. Recompute from scratch (one extra FTRAN).
            computePrimals();
            rebuildInfeasibleSet();
        } else {
            // The flip update moved the rows of flip_pattern too.
            updateRowsInfeasibility(flip_pattern);
            // Incremental update: only rows with nonzero pivot_col entries
            // had their primals changed (including leaving_row which now
            // holds the entering variable). Iterate the sparse index list.
            updateRowsInfeasibility(pivot_col_nz);
            // The tiny entries moved too, without reclassification: keep
            // the merits of those in the set fresh (#561).
            const Real* rx = liveRowX();
            for (const Index i : pivot_col_tiny) {
                const auto ui = static_cast<std::size_t>(i);
                if (infeasible_pos[ui] >= 0) {
                    row_m[ui] = rowMerit(rx[ui], row_lb[ui], row_ub[ui]);
                }
            }
            chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_tiny.size());
            lapWork(ActualWorkStats::PrimalUpdate);
            if (short_live) {
                // Every row the pivot gave a new value, bound or weight.
                noteShortRows(flip_pattern);
                noteShortRows(pivot_col_support);
                if (clamped_row >= 0 && clamped_row < num_rows_) {
                    noteShortRows({&clamped_row, 1});
                }
                lapWork(ActualWorkStats::Pricing);
            }
        }

        // Track total iteration work for DSE cost/benefit analysis.
        // Include LU work units (FTRAN/BTRAN) since they dominate cost.
        if (dse_active_ && options_.pricing == PricingStrategy::Auto) {
            double iter_work =
                (work_.units() - iter_work_start) + (lu_.workUnits().units() - iter_lu_work_start);
            dse_total_work_ += iter_work;
        }
    }

    if (factors_available_ && iterations_ >= iter_limit_ && status_ != Status::Optimal &&
        status_ != Status::Infeasible && status_ != Status::TimeLimit &&
        status_ != Status::ObjectiveCutoff) {
        status_ = Status::IterLimit;
    }

    clearBoundPerturbation();
    if (snapNonbasicToBounds() && factors_available_ && status_ != Status::Error) {
        // Stopped with nonbasics off their true bounds (a limit, a proof of
        // infeasibility): report the primals of the basis's vertex.
        computePrimals();
    }
    const bool stopped_shifted = has_cost_perturb || has_cost_shift;
    clearCostShifts();
    clearCostPerturbation();
    if (costs_moved) {
        std::copy(obj_at_entry.begin(), obj_at_entry.end(), obj_.begin());
    }
    if (stopped_shifted && factors_available_ && status_ != Status::Error &&
        status_ != Status::ObjectiveCutoff) {
        // Stopped before the shifts or the perturbation came off (a limit,
        // an infeasibility proof): report duals for the true costs.
        computeDuals();
    }

    // Tableau reads need completed factors, even on a limit.
    has_basis_ = factors_available_ && status_ != Status::Error;
    if (!has_basis_) {
        dse_weights_valid_ = false;
        dse_row_exact_.clear();
    }

    // Final iteration log (only if it wouldn't duplicate a periodic line).
    if (verbose_ && (iterations_ % kLogFrequency) != 0) {
        Real obj_val = 0.0;
        for (Index k = 0; k < numVars(); ++k) {
            obj_val += varCost(k) * primal_[k];
        }
        Int pinf_count = 0;
        for (Index i = 0; i < num_rows_; ++i) {
            Index k = basis_[i];
            Real xk = primal_[k];
            Real lb = varLower(k);
            Real ub = varUpper(k);
            if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
                ++pinf_count;
            }
        }
        double solve_elapsed =
            std::chrono::duration<double>(SolveClock::now() - solve_start_).count();
        std::printf("%-7s  %9d  %20.10e  %11d  %7.2fs\n", "Dual", iterations_, obj_val, pinf_count,
                    solve_elapsed);
    }

    // Note: primals are kept in internal (scaled) coordinates.
    // Getters (getPrimalValues, getObjective, etc.) unscale on-the-fly.

    // Collect LU work accumulated during this solve.
    lapWork(ActualWorkStats::Other);
    work_.add(lu_.workUnits());
    lu_.resetWorkUnits();
    actual_lu_mark_ = 0;

    Real objective = getObjective();
    if (status_ == Status::ObjectiveCutoff) {
        // The offset's round-off must not put a bound that met the cutoff
        // short of it.
        const Real bound = cutoff_check.bound;
        objective = sense_ == Sense::Maximize ? std::min(-bound + obj_offset_, *objective_cutoff_)
                                              : std::max(bound + obj_offset_, *objective_cutoff_);
    }
    return {status_, objective, iterations_, work_.units() - work_at_start};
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
        !primalHoldsUnscaled() || checkUnscaledOptimality() != UnscaledOptimality::Holds) {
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
    kept.weight_resets_ = devex_reset_count_;
    kept.weights_dse_ = dse_active_;
    kept.lu_mark_ = lu_.markUpdates();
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
            kept.lu_mark_ = lu_.markUpdates();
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
    bool repack_failed = false;
    if (options_.keep_basis_on_row_removal && has_basis_) {
        const auto sized = [&](const auto& v) { return static_cast<Index>(v.size()) == old_vars; };
        repack = static_cast<Index>(basis_.size()) == old_rows && sized(var_status_) &&
                 sized(primal_) && sized(reduced_cost_) && sized(basis_pos_) &&
                 pivotInRemovedRowLogicals(row_map);
        repack_failed = !repack;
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
        bool keep_weights = static_cast<Index>(dse_row_exact_.size()) == old_rows;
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

        bool can_preserve = !repack_failed;
        std::vector<Index> new_basis(static_cast<std::size_t>(new_rows), -1);
        if (!can_preserve || static_cast<Index>(basis_.size()) != old_rows) {
            can_preserve = false;
        } else if (repack) {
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
        } else {
            for (Index old_row = 0; old_row < old_rows; ++old_row) {
                Index new_row = row_map[old_row];
                if (new_row < 0) {
                    const Index dropped = basis_[old_row];
                    keep_weights = keep_weights && dropped >= num_cols_ && dropped < old_vars &&
                                   row_map[dropped - num_cols_] < 0;
                    continue;
                }
                Index old_var = basis_[old_row];
                if (old_var < 0 || old_var >= old_vars) {
                    can_preserve = false;
                    break;
                }
                Index new_var = var_map[old_var];
                if (new_var < 0) {
                    can_preserve = false;
                    break;
                }
                keepWeight(old_row, new_row);
                new_basis[new_row] = new_var;
            }
            for (Index i = 0; i < new_rows; ++i) {
                if (new_basis[i] < 0) {
                    can_preserve = false;
                    break;
                }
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
    bound_perturb_outward_ = false;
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
    // column_removal_dual_ratio (#785) prices the current basis once and
    // carries the reduced costs d through the swaps; gone marks the deleted
    // columns, which neither bind nor enter.
    const bool ratio = options_.column_removal_dual_ratio;
    const auto nv = static_cast<std::size_t>(numVars());
    std::vector<char> gone;
    std::vector<Real> d;
    RemovalRow row;
    if (ratio) {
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
    }
    // The row rho = B^{-T} e_p of the leaving column has rho^T b_p = 1 and is
    // zero on every row whose logical is basic elsewhere, so its largest entry
    // names a nonbasic logical whose swap keeps B nonsingular: the old rule,
    // and the ratio test's fallback when no candidate passes its floor.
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
        Index entering = ratio ? removalRatioEntering(rho, gone, d, row) : -1;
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
        if (ratio) {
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
        }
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
    bound_perturb_outward_ = false;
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
