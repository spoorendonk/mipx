// Parts of this file are translated from HiGHS; the rest is mipx's own. The
// version they were first translated from was not recorded; they follow
// HiGHS 1.16, with the deviations named below. The translated parts:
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

#include "dual_simplex_pass.h"

#include "../simd.h"
#include "row_price_kernel.h"
#include "triangular_crash.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <utility>

namespace mipx {

namespace {

// A dual ratio test candidate. The fused scan leaves the gap to the large-step
// prefilter, the first to read it.
struct BfrtCand {
    Real tight;  // move * rc: the dual slack
    Real value;  // |alpha|
    Real gap;    // ub - lb, kInf if no finite opposite bound
    Index var;
};

// What the candidate scan reads off the candidates beside collecting them.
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

Real DualSimplexSolver::Pass::rowViolation(Real activity, Real lower, Real upper) {
    if (activity < lower - kPrimalTol) {
        return lower - activity;
    }
    if (activity > upper + kPrimalTol) {
        return activity - upper;
    }
    return 0.0;
}

void DualSimplexSolver::Pass::runStructuralCrash() {
    if (!s.options_.enable_structural_crash || s.options_.structural_crash_max_swaps <= 0) {
        return;
    }
    struct StructuralCand {
        Index col = -1;
        Index row = -1;
        Real score = 0.0;
    };
    std::vector<StructuralCand> candidates;
    candidates.reserve(static_cast<std::size_t>(s.num_cols_));
    for (Index j = 0; j < s.num_cols_; ++j) {
        if (s.nonbasic_pos_[j] < 0) {
            continue;
        }
        auto cv = s.matrix_.col(j);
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
        if (best_row < 0 || best_abs < s.options_.structural_crash_min_pivot) {
            continue;
        }
        if (s.basis_[best_row] < s.num_cols_) {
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

    std::vector<uint8_t> used_row(static_cast<std::size_t>(s.num_rows_), 0);
    Int swaps = 0;
    for (const auto& cand : candidates) {
        if (swaps >= s.options_.structural_crash_max_swaps) {
            break;
        }
        if (used_row[cand.row] != 0) {
            continue;
        }
        if (s.nonbasic_pos_[cand.col] < 0) {
            continue;
        }

        const Index leaving = s.basis_[cand.row];
        if (leaving < s.num_cols_) {
            continue;  // conservative: only swap out slacks
        }

        const Index nb_pos = s.nonbasic_pos_[cand.col];
        if (nb_pos < 0) {
            continue;
        }

        s.basis_[cand.row] = cand.col;
        s.basis_pos_[cand.col] = cand.row;
        s.basis_pos_[leaving] = -1;
        s.var_status_[cand.col] = BasisStatus::Basic;

        const Real lb = s.varLower(leaving);
        const Real ub = s.varUpper(leaving);
        if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
            s.var_status_[leaving] = BasisStatus::Fixed;
            s.primal_[leaving] = lb;
        } else if (lb != -kInf) {
            s.var_status_[leaving] = BasisStatus::AtLower;
            s.primal_[leaving] = lb;
        } else if (ub != kInf) {
            s.var_status_[leaving] = BasisStatus::AtUpper;
            s.primal_[leaving] = ub;
        } else {
            s.var_status_[leaving] = BasisStatus::Free;
            s.primal_[leaving] = 0.0;
        }

        s.nonbasic_[nb_pos] = leaving;
        s.nonbasic_pos_[leaving] = nb_pos;
        s.nonbasic_pos_[cand.col] = -1;
        used_row[cand.row] = 1;
        ++swaps;
    }
}

void DualSimplexSolver::Pass::runIdiotCrash() {
    if (!s.options_.enable_idiot_crash || s.options_.idiot_crash_passes <= 0) {
        return;
    }

    std::vector<Real> row_activity(s.num_rows_, 0.0);
    for (Index j = 0; j < s.num_cols_; ++j) {
        Real xj = s.primal_[j];
        if (std::abs(xj) <= kZeroTol) {
            continue;
        }
        auto cv = s.matrix_.col(j);
        for (Index p = 0; p < cv.size(); ++p) {
            row_activity[cv.indices[p]] += cv.values[p] * xj;
        }
    }

    Int flips = 0;
    for (Index pass = 0; pass < s.options_.idiot_crash_passes; ++pass) {
        bool changed = false;
        for (Index j = 0; j < s.num_cols_; ++j) {
            if (s.nonbasic_pos_[j] < 0) {
                continue;
            }
            BasisStatus st = s.var_status_[j];
            if (st != BasisStatus::AtLower && st != BasisStatus::AtUpper) {
                continue;
            }

            Real lb = s.col_lower_[j];
            Real ub = s.col_upper_[j];
            if (lb == -kInf || ub == kInf) {
                continue;
            }
            if (std::abs(ub - lb) <= kZeroTol) {
                continue;
            }

            Real old_x = s.primal_[j];
            Real new_x = (st == BasisStatus::AtLower) ? ub : lb;
            Real delta = new_x - old_x;
            if (std::abs(delta) <= kZeroTol) {
                continue;
            }

            auto cv = s.matrix_.col(j);
            Real gain = 0.0;
            for (Index p = 0; p < cv.size(); ++p) {
                Index i = cv.indices[p];
                Real old_act = row_activity[i];
                Real new_act = old_act + cv.values[p] * delta;
                gain += rowViolation(old_act, s.row_lower_[i], s.row_upper_[i]) -
                        rowViolation(new_act, s.row_lower_[i], s.row_upper_[i]);
            }

            if (gain <= s.options_.idiot_crash_min_gain) {
                continue;
            }

            s.primal_[j] = new_x;
            s.var_status_[j] =
                (st == BasisStatus::AtLower) ? BasisStatus::AtUpper : BasisStatus::AtLower;
            for (Index p = 0; p < cv.size(); ++p) {
                row_activity[cv.indices[p]] += cv.values[p] * delta;
            }
            changed = true;
            ++flips;
            if (s.options_.idiot_crash_max_flips > 0 && flips >= s.options_.idiot_crash_max_flips) {
                break;
            }
        }

        if (!changed ||
            (s.options_.idiot_crash_max_flips > 0 && flips >= s.options_.idiot_crash_max_flips)) {
            break;
        }
    }
}

void DualSimplexSolver::Pass::setupCrashBasis() {
    s.setupInitialBasis();
    runStructuralCrash();
    runIdiotCrash();
}

// From the slack basis setupInitialBasis leaves, at the costs as they are
// now (perturbed, say); the caller factorizes. True if the basis moved.
bool DualSimplexSolver::Pass::runTriangularCrash() {
    if (!triangular_crash) {
        return false;
    }
    const detail::TriangularCrashLp lp{s.matrix_,    s.obj_,       s.col_lower_,
                                       s.col_upper_, s.row_lower_, s.row_upper_};
    const auto dualInfeasible = [&](Index k, Real d) {
        return (d < -kDualTol && s.varUpper(k) == kInf) || (d > kDualTol && s.varLower(k) == -kInf);
    };
    const auto crash = detail::triangularCrash(
        lp, std::span<const Real>(s.primal_).first(static_cast<std::size_t>(s.num_cols_)),
        s.options_.triangular_crash, {kPrimalTol, kDualTol, s.options_.triangular_crash_min_pivot});
    // Charge: the entries visited, and the columns below.
    s.chargeWork(ActualWorkStats::Other, crash.visited + static_cast<std::uint64_t>(s.num_cols_));
    auto& stats = s.basis_start_stats_;
    stats.crash_set_rows += crash.set_rows;
    stats.crash_infeasible_rows += crash.infeasible_rows;
    stats.crash_blocked_rows += crash.blocked_rows;
    stats.crash_pivots += static_cast<Int>(crash.pivots.size());
    stats.crash_slack_dual_infeasible = 0;
    stats.crash_dual_infeasible = 0;
    for (Index j = 0; j < s.num_cols_; ++j) {
        stats.crash_slack_dual_infeasible += dualInfeasible(j, s.obj_[j]) ? 1 : 0;
        stats.crash_dual_infeasible += dualInfeasible(j, crash.reduced_cost[j]) ? 1 : 0;
        if (s.var_status_[j] == BasisStatus::AtLower || s.var_status_[j] == BasisStatus::AtUpper) {
            const bool upper = crash.col_at_upper[j] != 0;
            s.var_status_[j] = upper ? BasisStatus::AtUpper : BasisStatus::AtLower;
            s.primal_[j] = upper ? s.col_upper_[j] : s.col_lower_[j];
        }
    }
    for (const auto& pivot : crash.pivots) {
        const Index leaving = s.basis_[pivot.row];
        const Index pos = s.nonbasic_pos_[pivot.col];
        s.basis_[pivot.row] = pivot.col;
        s.basis_pos_[pivot.col] = pivot.row;
        s.basis_pos_[leaving] = -1;
        s.nonbasic_[pos] = leaving;
        s.nonbasic_pos_[leaving] = pos;
        s.nonbasic_pos_[pivot.col] = -1;
        s.var_status_[pivot.col] = BasisStatus::Basic;
        const Real lo = s.varLower(leaving);
        const Real up = s.varUpper(leaving);
        if (lo != -kInf && up != kInf && std::abs(up - lo) < kZeroTol) {
            s.var_status_[leaving] = BasisStatus::Fixed;
        } else {
            s.var_status_[leaving] = pivot.at_upper ? BasisStatus::AtUpper : BasisStatus::AtLower;
        }
        s.primal_[leaving] = pivot.at_upper ? up : lo;
    }
    return !crash.pivots.empty();
}

bool DualSimplexSolver::Pass::guardPriced(Index k) {
    return guard_priced[static_cast<std::size_t>(k)] == basis_epoch;
}

bool DualSimplexSolver::Pass::pivotTabooApplies(Index row) {
    return row == pivot_taboo_row && pivot_taboo_epoch == basis_epoch &&
           s.basis_[row] == pivot_taboo_leaving;
}

bool DualSimplexSolver::Pass::isPivotTaboo(Index k) {
    return std::find(pivot_taboo_vars.begin(), pivot_taboo_vars.end(), k) != pivot_taboo_vars.end();
}

void DualSimplexSolver::Pass::putBacktrackingBasis() {
    backtrack.saved = true;
    backtrack.weights_valid = s.dse_weights_valid_;
    backtrack.dse_active = s.dse_active_;
    backtrack.basis = s.basis_;
    backtrack.nonbasic = s.nonbasic_;
    backtrack.basis_pos = s.basis_pos_;
    backtrack.nonbasic_pos = s.nonbasic_pos_;
    backtrack.var_status = s.var_status_;
    backtrack.primal = s.primal_;
    backtrack.weights = s.devex_weights_;
    backtrack.row_exact = s.dse_row_exact_;
    // Charge: the copies. The only cost on a path that never goes
    // singular, and only the work counter (and so a work limit) sees it.
    s.chargeWork(ActualWorkStats::Rebuild, 5 * static_cast<std::uint64_t>(s.numVars()) +
                                               3 * static_cast<std::uint64_t>(s.num_rows_));
    if (backtrack_limit_lowered) {
        backtrack_limit_lowered = false;
        s.lu_.setMaxUpdates(lu_update_limit);
    }
}

// Puts the saved basis back. Its nonbasics at a bound take that bound as
// it is now (a bound perturbation may have come or gone since), the
// others the values they had then; the callers recompute the basics and
// the duals, as after a crash basis. Its weights come back if the
// pricing is still the one they were kept for.
void DualSimplexSolver::Pass::getBacktrackingBasis() {
    s.basis_ = backtrack.basis;
    s.nonbasic_ = backtrack.nonbasic;
    s.basis_pos_ = backtrack.basis_pos;
    s.nonbasic_pos_ = backtrack.nonbasic_pos;
    s.var_status_ = backtrack.var_status;
    for (const Index k : s.nonbasic_) {
        const std::size_t ks = static_cast<std::size_t>(k);
        switch (s.var_status_[ks]) {
            case BasisStatus::AtLower:
            case BasisStatus::Fixed:
                s.primal_[ks] = s.varLower(k);
                break;
            case BasisStatus::AtUpper:
                s.primal_[ks] = s.varUpper(k);
                break;
            default:
                s.primal_[ks] = backtrack.primal[ks];
                break;
        }
    }
    if (backtrack.dse_active == s.dse_active_) {
        s.devex_weights_ = backtrack.weights;
        s.dse_row_exact_ = backtrack.row_exact;
        s.dse_weights_valid_ = backtrack.weights_valid;
    } else {
        std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
        s.dse_row_exact_.clear();
        s.dse_weights_valid_ = false;
    }
    s.devex_reset_count_ = 0;
    s.chargeWork(ActualWorkStats::Rebuild, 5 * static_cast<std::uint64_t>(s.numVars()) +
                                               3 * static_cast<std::uint64_t>(s.num_rows_));
}

bool DualSimplexSolver::Pass::factorBasis(Int RefactorStats::* trigger) {
    row_bounds_valid = false;
    row_x_valid = false;
    s.lapWork(ActualWorkStats::Other);
    // The updates the basis is past the last factorization by.
    const Int updates = s.factors_available_ ? s.lu_.numUpdates() : 0;
    try {
        if (s.refactorize(deadline, trigger)) {
            s.lapWork(ActualWorkStats::Rebuild);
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
        if (backtrack.saved && from_updates && updates > 1) {
            ++basis_epoch;
            repair_rejected_row = -1;
            getBacktrackingBasis();
            try {
                // It factored before, so it should again.
                if (s.refactorize(deadline, &RefactorStats::singular_backtrack)) {
                    s.lapWork(ActualWorkStats::Rebuild);
                    s.lu_.setMaxUpdates(std::max<Int>(updates / 2, 1));
                    backtrack_limit_lowered = true;
                    return true;
                }
                s.status_ = stoppedStatus(deadline);
                return false;
            } catch (const std::runtime_error&) {
                backtrack.saved = false;
            }
        }
        s.basis_start_stats_.singular_recovery = true;
        ++basis_epoch;
        repair_rejected_row = -1;
        setupCrashBasis();
        try {
            if (s.refactorize(deadline, &RefactorStats::singular_recovery)) {
                s.lapWork(ActualWorkStats::Rebuild);
                putBacktrackingBasis();
                return true;
            }
        } catch (const std::runtime_error&) {
            s.status_ = Status::Error;
            return false;
        }
    }
    s.status_ = stoppedStatus(deadline);
    return false;
}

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
void DualSimplexSolver::Pass::exactDseWeights() {
    std::vector<Real> ei(static_cast<std::size_t>(s.num_rows_), 0.0);
    for (Index i = 0; i < s.num_rows_; ++i) {
        std::fill(ei.begin(), ei.end(), 0.0);
        ei[i] = 1.0;
        s.lu_.btran(ei);
        Real norm_sq = 0.0;
        for (Index j = 0; j < s.num_rows_; ++j) {
            norm_sq += ei[j] * ei[j];
        }
        if (s.retainDseWeights() && !std::isfinite(norm_sq)) {
            // Fall back to the approximate initialization.
            std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
            break;
        }
        s.devex_weights_[i] = std::max(kDualTol, norm_sq);
    }
    ++s.dse_init_stats_.exact_inits;
    s.dse_init_stats_.computed_rows += s.num_rows_;
}

// Under reuseDseWeights() (#829): the same for the rows not known to be
// exact, by the BTRANs' patterns.
void DualSimplexSolver::Pass::exactDseWeightsOfStaleRows() {
    std::vector<Real> rho(static_cast<std::size_t>(s.num_rows_), 0.0);
    std::vector<Index> pattern;
    std::int64_t computed = 0;
    std::uint64_t visited = 0;
    for (Index i = 0; i < s.num_rows_; ++i) {
        if (s.dse_row_exact_[i] != 0) {
            continue;
        }
        rho[i] = 1.0;
        pattern.assign(1, i);
        s.lu_.btranSparse(rho, pattern);
        Real norm_sq = 0.0;
        for (const Index r : pattern) {
            norm_sq += rho[r] * rho[r];
            rho[r] = 0.0;
        }
        visited += pattern.size();
        ++computed;
        if (!std::isfinite(norm_sq)) {
            // As above, and no row is known any more.
            std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
            s.dse_row_exact_.clear();
            break;
        }
        s.devex_weights_[i] = std::max(kDualTol, norm_sq);
        s.dse_row_exact_[i] = 1;
    }
    s.chargeWork(ActualWorkStats::WeightInit, visited);
    ++s.dse_init_stats_.exact_inits;
    s.dse_init_stats_.computed_rows += computed;
    s.dse_init_stats_.kept_rows += s.num_rows_ - computed;
}

void DualSimplexSolver::Pass::initDseWeights() {
    if (!s.dse_active_) {
        return;
    }
    // Preserve the fallback's per-refactor warmup policy.
    s.dse_pivots_since_init_ = 0;
    if (s.dse_weights_valid_) {
        return;
    }
    short_live = false;
    constexpr Index kExactInitMinDim = 50;
    const bool exact = std::exchange(s.dse_exact_init_pending_, false) ||
                       (s.options_.dse_exact_init && s.num_rows_ >= kExactInitMinDim &&
                        s.num_rows_ <= s.options_.dse_exact_init_max_dim);
    const bool reuse = s.reuseDseWeights();
    if (reuse && (!exact || !s.dseRowsTracked())) {
        // Every row starts at 1.0, also beside known ones: true weights
        // among unit guesses would skew the pricing. Units are exact at a
        // basis of logicals.
        const bool logicals =
            std::ranges::all_of(s.basis_, [&](Index v) { return v >= s.num_cols_; });
        std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
        s.dse_row_exact_.assign(static_cast<std::size_t>(s.num_rows_), logicals ? 1 : 0);
    }
    s.lapWork(ActualWorkStats::Other);
    if (exact && reuse) {
        exactDseWeightsOfStaleRows();
    } else if (exact) {
        exactDseWeights();
    } else if (!reuse) {
        // Approximate: reset to 1.0 and let Goldfarb-Forrest converge.
        std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
    }
    s.lapWork(ActualWorkStats::WeightInit);
    s.devex_reset_count_ = 0;
    s.dse_weights_valid_ = s.retainDseWeights();
}

// Helper: fall back from DSE to Devex pricing.
void DualSimplexSolver::Pass::fallbackToDevex() {
    s.dse_active_ = false;
    s.dse_fell_back_ = true;
    s.dse_weights_valid_ = false;
    s.dse_row_exact_.clear();
    std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
    short_live = false;
    s.devex_reset_count_ = 0;
    if (s.dse_fallback_stats_.first_fallback_iteration < 0) {
        // The pivot in progress counts, as in HiGHS's switch rule.
        s.dse_fallback_stats_.first_fallback_iteration = s.solveIterationCount() + 1;
    }
    if (highs_devex) {
        // HiGHS begins a framework at its switch (HEkkDual::iterationAnalysis).
        s.beginDevexFramework();
    }
}

// Mid-solve too, once neither the shifts nor the perturbation is on, the
// costs are put back exactly. Taking them off by subtraction leaves the
// rounding of the largest of them behind, and a start far from dual
// feasible can shift a cost by 5e15 (#634: maros-r7 from a perturbed-dual
// basis). The primal phase then priced on costs up to 7 off, and the
// ratio test's ray gain, read from them, reported Unbounded on a ray the
// true costs make worse.
void DualSimplexSolver::Pass::restoreCostsWhenClear() {
    if (costs_moved && !has_cost_perturb && !has_cost_shift) {
        std::copy(obj_at_entry.begin(), obj_at_entry.end(), s.obj_.begin());
        costs_moved = false;
    }
}

void DualSimplexSolver::Pass::clearCostPerturbation() {
    if (!has_cost_perturb) {
        return;
    }
    for (Index j = 0; j < s.num_cols_; ++j) {
        s.obj_[j] -= cost_perturb[static_cast<std::size_t>(j)];
    }
    s.chargeWork(ActualWorkStats::Other, num_cols_u);
    cost_perturb.clear();
    has_cost_perturb = false;
    restoreCostsWhenClear();
}

void DualSimplexSolver::Pass::addCostShift(Index j, Real shift) {
    if (!has_cost_perturb) {
        cost_perturb.assign(static_cast<std::size_t>(s.num_cols_), 0.0);
        s.chargeWork(ActualWorkStats::Other, num_cols_u);
        has_cost_perturb = true;
    }
    cost_perturb[static_cast<std::size_t>(j)] += shift;
    s.obj_[j] += shift;
    costs_moved = true;
}

void DualSimplexSolver::Pass::removeLeavingPerturbation(Index k) {
    constexpr Real kTightTol = 1e-10;
    if (!has_cost_perturb || k >= s.num_cols_) {
        return;
    }
    Real& perturb = cost_perturb[static_cast<std::size_t>(k)];
    if (perturb == 0.0) {
        return;
    }
    const Real lb = s.varLower(k);
    const Real ub = s.varUpper(k);
    const BasisStatus st = s.var_status_[k];
    const Real rc_true = s.reduced_cost_[k] - perturb;
    Real keep = 0.0;
    if (st == BasisStatus::Fixed) {
        // Dual feasible at any reduced cost.
    } else if (lb != -kInf && ub != kInf) {
        if ((st == BasisStatus::AtLower && rc_true < -kTightTol) ||
            (st == BasisStatus::AtUpper && rc_true > kTightTol)) {
            ++s.degeneracy_stats_.cost_perturbation_leave_kept;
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
    s.obj_[k] -= perturb - keep;
    s.reduced_cost_[k] = rc_true + keep;
    perturb = keep;
    if (keep == 0.0) {
        ++s.degeneracy_stats_.cost_perturbation_leave_removals;
    } else {
        ++s.degeneracy_stats_.cost_perturbation_leave_kept;
    }
}

// HiGHS's HEkkDual::correctDual, run after a rebuild in the dual phase:
// a nonbasic whose reduced cost is wrong by Td or more flips to its other
// bound when it has one, else its cost shifts to leave the reduced cost
// (1 + u) Td on the right side; a logical's shift goes through its row
// (below). A free column has no side and is left to the ratio test,
// which steps zero on it. Returns whether anything flipped (primals then
// change); `shifted` (when given) reports whether any cost moved, which
// also moves y when a logical was shifted.
bool DualSimplexSolver::Pass::correctDualInfeasibilities(bool* shifted) {
    bool flipped = false;
    // Charge: the nonbasics, and below the row of each logical shifted.
    s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
    for (Index k : s.nonbasic_) {
        const BasisStatus st = s.var_status_[k];
        Real move = 0.0;
        if (st == BasisStatus::AtLower) {
            move = 1.0;
        } else if (st == BasisStatus::AtUpper) {
            move = -1.0;
        } else {
            continue;
        }
        const Real rc = s.reduced_cost_[k];
        if (move * rc > -kDualTol) {
            continue;
        }
        const Real lb = s.varLower(k);
        const Real ub = s.varUpper(k);
        if (lb != -kInf && ub != kInf) {
            if (st == BasisStatus::AtLower) {
                s.primal_[k] = ub;
                s.var_status_[k] = BasisStatus::AtUpper;
            } else {
                s.primal_[k] = lb;
                s.var_status_[k] = BasisStatus::AtLower;
            }
            flipped = true;
        } else {
            const uint32_t hash = static_cast<uint32_t>(k + 1) * 2246822519u;
            const Real u = static_cast<Real>(hash >> 8) / 16777216.0;
            const Real new_rc = move * (1.0 + u) * kDualTol;
            const Real delta = new_rc - rc;
            if (k < s.num_cols_) {
                addCostShift(k, delta);
            } else {
                // A logical has no cost slot, but on the feasible set
                // s_i = a_i x, so moving its cost by delta is the same
                // LP as moving each c_j of row i by delta * a_ij. That
                // changes the reduced cost of s_i alone, by delta.
                const auto rv = s.matrix_.row(k - s.num_cols_);
                for (Index p = 0; p < rv.size(); ++p) {
                    addCostShift(rv.indices[p], delta * rv.values[p]);
                }
                s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(rv.size()));
            }
            s.reduced_cost_[k] = new_rc;
            if (shifted != nullptr) {
                *shifted = true;
            }
        }
    }
    return flipped;
}

// u_k in [0, 1) for variable k (logicals after the columns): the
// multiplicative hash, or the k-th draw of a splitmix64 stream seeded
// with cost_perturbation_seed (#428), which is counter based and so needs
// no state.
Real DualSimplexSolver::Pass::costPerturbationRandom(Index k) {
    if (s.options_.cost_perturbation_seeded_random) {
        uint64_t z = s.options_.cost_perturbation_seed +
                     (static_cast<uint64_t>(k) + 1) * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        return static_cast<Real>(z >> 11) * 0x1.0p-53;
    }
    const uint32_t hash = static_cast<uint32_t>(k + 1) * 2654435761u;
    return static_cast<Real>(hash >> 8) / 16777216.0;
}

Real DualSimplexSolver::Pass::costPerturbationBase(bool stalled) {
    if (by_the_book) {
        return s.options_.cost_perturbation_multiplier;
    }
    Real bigc = stalled && zero_cost_base ? 1.0 : max_abs_cost_at_entry;
    if (bigc > 100.0) {
        bigc = std::sqrt(std::sqrt(bigc));
    }
    Index num_boxed = 0;
    if (s.box_phase1_pass_) {
        num_boxed = s.box_true_num_boxed_;
    } else {
        for (Index k = 0; k < s.numVars(); ++k) {
            const Real lb = s.varLower(k);
            const Real ub = s.varUpper(k);
            if (lb != -kInf && ub != kInf && ub - lb < 1e30) {
                ++num_boxed;
            }
        }
        s.chargeWork(ActualWorkStats::Other, num_vars_u);
    }
    if (static_cast<Real>(num_boxed) < 0.01 * static_cast<Real>(s.numVars())) {
        bigc = std::min(bigc, 1.0);
    }
    return s.options_.cost_perturbation_multiplier * 5e-7 * bigc;
}

Real DualSimplexSolver::Pass::costPerturbationSize(Index k, Real base) {
    const Real u = costPerturbationRandom(k);
    const Real abs_c = k < s.num_cols_ ? std::abs(obj_at_entry[static_cast<std::size_t>(k)]) : 0.0;
    if (by_the_book) {
        return (1.0 + u) * (1e-5 * abs_c + 1e-7 * max_abs_cost_at_entry + 10.0 * kDualTol) * base;
    }
    return (1.0 + u) * (abs_c + 1.0) * base;
}

// Cost shifting for dual feasibility (Phase 1).
void DualSimplexSolver::Pass::clearCostShifts() {
    if (!has_cost_shift) {
        return;
    }
    for (Index j = 0; j < s.num_cols_; ++j) {
        if (std::abs(cost_shift[j]) > kZeroTol) {
            s.obj_[j] -= cost_shift[j];
            cost_shift[j] = 0.0;
        }
    }
    s.chargeWork(ActualWorkStats::Other, num_cols_u);
    has_cost_shift = false;
    restoreCostsWhenClear();
}

void DualSimplexSolver::Pass::applyCostShifts() {
    clearCostShifts();
    Int shifted = 0;
    s.chargeWork(ActualWorkStats::Other, num_cols_u);
    for (Index j = 0; j < s.num_cols_; ++j) {
        if (s.var_status_[j] == BasisStatus::Basic) {
            continue;
        }
        const Real rc = s.reduced_cost_[j];
        if (s.var_status_[j] == BasisStatus::AtLower) {
            if (rc < -kDualTol) {
                cost_shift[j] = -rc + kDualTol;
                s.obj_[j] += cost_shift[j];
                s.reduced_cost_[j] = kDualTol;
                ++shifted;
            }
        } else if (s.var_status_[j] == BasisStatus::AtUpper) {
            if (rc > kDualTol) {
                cost_shift[j] = -rc - kDualTol;
                s.obj_[j] += cost_shift[j];
                s.reduced_cost_[j] = -kDualTol;
                ++shifted;
            }
        } else if (s.var_status_[j] == BasisStatus::Free) {
            if (std::abs(rc) > kDualTol) {
                cost_shift[j] = -rc;
                s.obj_[j] += cost_shift[j];
                s.reduced_cost_[j] = 0.0;
                ++shifted;
            }
        }
    }
    has_cost_shift = shifted > 0;
    s.degeneracy_stats_.cost_shifted_columns += shifted;
    if (has_cost_shift) {
        costs_moved = true;
        s.computeDuals();
    }
}

// Puts each nonbasic whose reduced cost has the wrong sign on its other
// bound, if it has one. Returns whether any moved: the basics' values are
// then stale.
bool DualSimplexSolver::Pass::flipWrongSignedNonbasics() {
    bool flipped = false;
    for (const Index k : s.nonbasic_) {
        const Real rc = s.reduced_cost_[k];
        const BasisStatus st = s.var_status_[k];
        if (st == BasisStatus::AtLower && rc < -kDualTol && s.varUpper(k) != kInf) {
            s.primal_[k] = s.varUpper(k);
            s.var_status_[k] = BasisStatus::AtUpper;
            flipped = true;
        } else if (st == BasisStatus::AtUpper && rc > kDualTol && s.varLower(k) != -kInf) {
            s.primal_[k] = s.varLower(k);
            s.var_status_[k] = BasisStatus::AtLower;
            flipped = true;
        }
    }
    return flipped;
}

std::int64_t DualSimplexSolver::Pass::columnEntries(Index var) {
    return var < s.num_cols_ ? static_cast<std::int64_t>(s.matrix_.col(var).size()) : 0;
}

void DualSimplexSolver::Pass::creditFullRows(std::uint64_t entries) {
    if (basic_entries_serial != s.factorization_serial_) {
        basic_entries_serial = s.factorization_serial_;
        basic_entries = 0;
        for (const Index var : s.basis_) {
            basic_entries += columnEntries(var);
        }
        s.chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(s.num_rows_));
    }
    nonbasic_rows_saving += static_cast<Real>(basic_entries) * static_cast<Real>(entries) /
                            static_cast<Real>(std::max<Index>(s.matrix_.numNonzeros(), 1));
}

// At most the entries that makeBasic or makeNonbasic passes over.
Real DualSimplexSolver::Pass::nonbasicRowsUpkeep(Index var) {
    std::uint64_t entries = 0;
    if (var < s.num_cols_) {
        for (const Index i : s.matrix_.col(var).indices) {
            entries += static_cast<std::uint64_t>(s.matrix_.row(i).size());
        }
        s.chargeWork(ActualWorkStats::RowPrice,
                     static_cast<std::uint64_t>(s.matrix_.col(var).size()));
    }
    return static_cast<Real>(entries);
}

bool DualSimplexSolver::Pass::nonbasicRowsCurrent() {
    return nonbasic_rows_built && nonbasic_rows_serial == s.factorization_serial_;
}

const NonbasicRowMatrix& DualSimplexSolver::Pass::nonbasicRows() {
    if (!nonbasicRowsCurrent()) {
        nonbasic_rows_mask.resize(static_cast<std::size_t>(s.num_cols_), 0);
        bool same_set = nonbasic_rows_built;
        for (Index j = 0; j < s.num_cols_; ++j) {
            const char nonbasic = s.nonbasic_pos_[j] >= 0 ? 1 : 0;
            char& mask = nonbasic_rows_mask[static_cast<std::size_t>(j)];
            same_set = same_set && mask == nonbasic;
            mask = nonbasic;
        }
        // Charge: the mask's columns, and a build's two passes over the
        // entries.
        s.chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(s.num_cols_));
        if (!same_set) {
            nonbasic_rows.build(s.matrix_, nonbasic_rows_mask);
            ++s.row_price_stats_.nonbasic_row_builds;
            s.chargeWork(ActualWorkStats::RowPrice, nonbasic_rows_build_work);
        }
        nonbasic_rows_built = true;
        nonbasic_rows_serial = s.factorization_serial_;
    }
    return nonbasic_rows;
}

// At a pivot, after nonbasic_pos_ has the swap.
void DualSimplexSolver::Pass::pivotNonbasicRows(Index entering, Index leaving) {
    if (!s.options_.row_price_nonbasic_only) {
        return;
    }
    if (!nonbasic_rows_built) {
        basic_entries += columnEntries(entering) - columnEntries(leaving);
        nonbasic_rows_saving = std::max(
            0.0, nonbasic_rows_saving - nonbasicRowsUpkeep(entering) - nonbasicRowsUpkeep(leaving));
        return;
    }
    if (!nonbasicRowsCurrent()) {
        return;
    }
    s.lapWork(ActualWorkStats::DualUpdate);
    if (entering < s.num_cols_) {
        // Charge: makeBasic finds the entry in, and shifts the rest of,
        // the nonbasic part of each of the column's rows: that part once.
        if (s.actual_work_open_) {
            for (const Index i : s.matrix_.col(entering).indices) {
                s.chargeWork(ActualWorkStats::RowPrice,
                             static_cast<std::uint64_t>(nonbasic_rows.nonbasicRow(i).size()));
            }
        }
        nonbasic_rows.makeBasic(s.matrix_, entering);
        nonbasic_rows_mask[static_cast<std::size_t>(entering)] = 0;
    }
    if (leaving < s.num_cols_) {
        // Charge: makeNonbasic finds the entry in a row's basic part and
        // shifts its nonbasic part after it: at most the row, once each.
        if (s.actual_work_open_) {
            for (const Index i : s.matrix_.col(leaving).indices) {
                s.chargeWork(ActualWorkStats::RowPrice,
                             static_cast<std::uint64_t>(s.matrix_.row(i).size()));
            }
        }
        nonbasic_rows.makeNonbasic(s.matrix_, leaving);
        nonbasic_rows_mask[static_cast<std::size_t>(leaving)] = 1;
    }
    s.lapWork(ActualWorkStats::RowPrice);
}

// The pivot's y += theta_d rho, rho in btran_work: over rho's pattern when
// it is sparse, else over all rows (#816). Both give the same y.
void DualSimplexSolver::Pass::updateRowDuals(Real theta_d) {
    constexpr std::size_t kDenseUpdateRatio = 8;
    const auto& rows = btran_work.touched();
    // Charge: the rows visited, also by a zero step, which visits none, so
    // that work limits fall where they did before it was skipped (#838).
    if (rows.size() * kDenseUpdateRatio < static_cast<std::size_t>(s.num_rows_)) {
        s.chargeWork(ActualWorkStats::DualUpdate, rows.size());
        if (theta_d == 0.0) {
            return;
        }
        for (const Index i : rows) {
            s.dual_[static_cast<std::size_t>(i)] += theta_d * btran_work[i];
        }
        return;
    }
    s.chargeWork(ActualWorkStats::DualUpdate, static_cast<std::uint64_t>(s.num_rows_));
    if (theta_d == 0.0) {
        return;
    }
    axpyInPlace(std::span<Real>(s.dual_.data(), static_cast<std::size_t>(s.num_rows_)),
                btran_work.dense(), theta_d, s.options_);
}

// FTRAN of the entering column into pivot_col by pattern. The pattern is
// put in ascending order, as the dense scan it replaces gave it, so the
// updates that walk it break ties as before.
void DualSimplexSolver::Pass::ftranPivotColumn(Index entering) {
    for (Index i : pivot_col_pattern) {
        pivot_col[static_cast<std::size_t>(i)] = 0.0;
    }
    // Charge: the old pattern's clear, and below the new one's entries
    // and either the sort's or the scan of all rows.
    std::uint64_t visited = pivot_col_pattern.size();
    pivot_col_pattern.clear();
    if (entering < s.num_cols_) {
        auto cv = s.matrix_.col(entering);
        visited += static_cast<std::uint64_t>(cv.size());
        for (Index p = 0; p < cv.size(); ++p) {
            pivot_col[static_cast<std::size_t>(cv.indices[p])] = cv.values[p];
            pivot_col_pattern.push_back(cv.indices[p]);
        }
    } else {
        pivot_col[static_cast<std::size_t>(entering - s.num_cols_)] = -1.0;
        pivot_col_pattern.push_back(entering - s.num_cols_);
    }
    // The update of this column takes its Forrest-Tomlin spike from here.
    s.lu_.ftranSparse(pivot_col, pivot_col_pattern, SparseLU::Spike::Keep);
    // Past m / 16 entries a scan of all m rows gives the ascending
    // pattern. The limit is the comparison sort's (k log k, log k ~ 16)
    // from before #840; the charge below goes by it.
    visited += pivot_col_pattern.size() * 16 > static_cast<std::size_t>(s.num_rows_)
                   ? static_cast<std::uint64_t>(s.num_rows_)
                   : pivot_col_pattern.size();
    if (pivot_col_pattern.size() * 16 > static_cast<std::size_t>(s.num_rows_)) {
        // Written at every row and kept where the entry is nonzero: no
        // branch to mispredict at mid densities (#587).
        const Index m = s.num_rows_;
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
        pivot_col_sorter.sort(pivot_col_pattern, s.num_rows_);
    }
    s.chargeWork(ActualWorkStats::ColumnSolve, visited);
    s.lapWork(ActualWorkStats::ColumnSolve);
}

void DualSimplexSolver::Pass::undoBoundFlips() {
    for (Index k : bfrt_flipped) {
        if (s.var_status_[k] == BasisStatus::AtUpper) {
            s.primal_[k] = s.varLower(k);
            s.var_status_[k] = BasisStatus::AtLower;
        } else {
            s.primal_[k] = s.varUpper(k);
            s.var_status_[k] = BasisStatus::AtUpper;
        }
    }
    bfrt_flipped.clear();
    bfrt_flip_delta.clear();
}

void DualSimplexSolver::Pass::resetPrimalDevex() {
    std::ranges::fill(primal_devex_w, 1.0);
    for (std::size_t k = 0; k < devex_size; ++k) {
        primal_devex_ref[k] = s.var_status_[k] != BasisStatus::Basic ? 1 : 0;
    }
}

Real DualSimplexSolver::Pass::primalEnteringScore(Index k, Real rc) {
    const auto kk = static_cast<std::size_t>(k);
    if (use_primal_devex) {
        return (rc * rc) / primal_devex_w[kk];
    }
    return use_dual_phase_norm_weight ? (rc * rc) / dual_phase_col_norm_sq[kk] : std::abs(rc);
}

// Whether a row violated by `viol` at basic value xk is so by round-off on
// the value alone, a few ulp, within kPrimalTol: not worth a pivot. No
// wider: at 1e-12 of the value it left misses that cost the objective
// (#599's seed 184074).
bool DualSimplexSolver::Pass::violatedByRoundOff(Real viol, Real xk) {
    constexpr Real kUlps = 16.0 * std::numeric_limits<Real>::epsilon();
    return viol <= std::min(kPrimalTol, kUlps * std::abs(xk));
}

// Whether a basic value misses its true bound by more than
// final_primal_tolerance and by more than round-off on the value.
bool DualSimplexSolver::Pass::basicsMissFinalTol() {
    s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(s.num_rows_));
    for (Index i = 0; i < s.num_rows_; ++i) {
        const Index bk = s.basis_[i];
        const Real xk = s.primal_[bk];
        const auto bs = static_cast<std::size_t>(bk);
        const Real miss = std::max(base_var_lower[bs] - xk, xk - base_var_upper[bs]);
        if (miss > s.options_.final_primal_tolerance && !violatedByRoundOff(miss, xk)) {
            return true;
        }
    }
    return false;
}

void DualSimplexSolver::Pass::saturatingIncrement(Int& value) {
    if (value < std::numeric_limits<Int>::max()) {
        ++value;
    }
}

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
void DualSimplexSolver::Pass::buildPivotRowAlphaFromWork() {
    // Charge: the old row's clear, and below the assembly.
    if (s.options_.row_price_untracked &&
        pivot_row_alpha.touched().size() * 2 > static_cast<std::size_t>(s.numVars())) {
        s.chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(s.numVars()));
        pivot_row_alpha.clearDense();
    } else {
        s.chargeWork(ActualWorkStats::RowPrice, pivot_row_alpha.touched().size());
        pivot_row_alpha.clear();
    }
    pivot_row_structurals = 0;
    // The work this assembly does, for the second counter (#622):
    // one unit per row visited (an abandoned sparse walk's rows and the
    // dense scan that resumes after it both count), plus each accumulated
    // row's nonzeros and its slack entry.
    uint64_t assembly_work = 0;
    // The entries of the rows it adds up.
    uint64_t row_entries = 0;
    // Over the nonbasic columns only (#549): each row's nonbasic part is
    // in its own order, so the sum is the full scan's, less the basic
    // columns' terms.
    pivot_row_nonbasic_only = s.options_.row_price_nonbasic_only &&
                              (nonbasic_rows_built ||
                               nonbasic_rows_saving >= static_cast<Real>(nonbasic_rows_build_work));
    const NonbasicRowMatrix* nb_rows = pivot_row_nonbasic_only ? &nonbasicRows() : nullptr;

    auto accumulateRow = [&](Index i) {
        ++assembly_work;
        const Real rho_i = btran_work[i];
        if (std::abs(rho_i) < kZeroTol) {
            return;
        }
        auto rv = nb_rows != nullptr ? nb_rows->nonbasicRow(i) : s.matrix_.row(i);
        assembly_work += static_cast<uint64_t>(rv.size()) + 1;
        row_entries += static_cast<uint64_t>(rv.size());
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
        const Index slack = s.num_cols_ + i;
        if (nb_rows == nullptr || s.nonbasic_pos_[slack] >= 0) {
            pivot_row_alpha.set(slack, -rho_i);
        }
    };

    const std::span<const Index> touched_rows = btran_work.touched();
    const Real btran_density =
        s.num_rows_ > 0 ? static_cast<Real>(touched_rows.size()) / static_cast<Real>(s.num_rows_)
                        : 1.0;
    const Real predicted_density = s.row_price_stats_.ema_alpha_density;
    const bool use_sparse_row_support =
        !s.options_.force_dense_pivot_row && !touched_rows.empty() &&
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
                                        static_cast<Real>(s.numVars())));
        completed_sparse = true;
        for (Index i : touched_rows) {
            accumulateRow(i);
            if (pivot_row_alpha.touched().size() > fill_in_limit) {
                dense_scan_from = i + 1;
                completed_sparse = false;
                ++s.row_price_stats_.fill_in_fallbacks;
                break;
            }
        }
    }
    if (!completed_sparse && s.options_.row_price_untracked &&
        predicted_density > kRowPriceUntrackedMinDensity) {
        // Most entries end up touched, so sum without listing them and
        // list them at the end (#894): ascending, and without those that
        // cancelled to zero. The ratio test and the updates read a row
        // this full by variable, so the list's order shows only where the
        // prediction missed. The counts below leave the cancelled out too.
        ++s.row_price_stats_.untracked_assemblies;
        Real* const alpha = pivot_row_alpha.data();
        for (Index i = dense_scan_from; i < s.num_rows_; ++i) {
            ++assembly_work;
            const Real rho_i = btran_work[i];
            if (std::abs(rho_i) < kZeroTol) {
                continue;
            }
            const auto rv = nb_rows != nullptr ? nb_rows->nonbasicRow(i) : s.matrix_.row(i);
            assembly_work += static_cast<uint64_t>(rv.size()) + 1;
            row_entries += static_cast<uint64_t>(rv.size());
            addScaledUntracked(alpha, rho_i, rv.indices, rv.values);
            const Index slack = s.num_cols_ + i;
            if (nb_rows == nullptr || s.nonbasic_pos_[slack] >= 0) {
                alpha[slack] = -rho_i;
            }
        }
        std::vector<Index>& touched = pivot_row_alpha.touchedMut();
        touched.resize(static_cast<std::size_t>(s.numVars()) + 8);
        touched.resize(
            static_cast<std::size_t>(nonzeroIndices(alpha, s.numVars(), touched.data())));
        pivot_row_structurals = static_cast<std::size_t>(
            std::ranges::lower_bound(touched, s.num_cols_) - touched.begin());
        s.chargeWork(ActualWorkStats::RowPrice, static_cast<std::uint64_t>(s.numVars()));
    } else if (!completed_sparse) {
        for (Index i = dense_scan_from; i < s.num_rows_; ++i) {
            accumulateRow(i);
        }
    }

    // Alpha computation. Every assembly is charged the whole matrix,
    // whichever kernel ran: work units pace the search (#378).
    s.work_.count(static_cast<uint64_t>(s.matrix_.numNonzeros()));
    // The second counter always takes the assembly's own work.
    s.chargeWork(ActualWorkStats::RowPrice, assembly_work);
    if (s.options_.row_price_nonbasic_only && !pivot_row_nonbasic_only) {
        creditFullRows(row_entries);
    }
    s.lapWork(ActualWorkStats::RowPrice);
    if (completed_sparse) {
        ++s.row_price_stats_.sparse_assemblies;
    } else {
        ++s.row_price_stats_.dense_assemblies;
    }
    // Density history for the next assembly's gate 2.
    const Real alpha_density = static_cast<Real>(pivot_row_alpha.touched().size()) /
                               static_cast<Real>(std::max<Index>(s.numVars(), 1));
    s.row_price_stats_.ema_alpha_density =
        kRowPriceEmaAlpha * alpha_density +
        (1.0 - kRowPriceEmaAlpha) * s.row_price_stats_.ema_alpha_density;
}

void DualSimplexSolver::Pass::resetPrimalFeasibleProgress() {
    primal_feasible_dual_progress_reference = kInf;
    primal_feasible_dual_stall_pivots = 0;
}

// Every pivot (a primal bound flip included) moves the decaying count.
void DualSimplexSolver::Pass::countStallPivot(bool degenerate) {
    if (degenerate) {
        saturatingIncrement(stall_cycle_count);
    } else {
        stall_cycle_count /= 2;
    }
}

void DualSimplexSolver::Pass::countPrimalStallPivot(bool degenerate) {
    countStallPivot(degenerate);
    if (degenerate) {
        saturatingIncrement(primal_stall_cycle_count);
    } else {
        primal_stall_cycle_count /= 2;
    }
}

void DualSimplexSolver::Pass::clearBoundPerturbation() {
    if (!s.bound_perturb_active_) {
        return;
    }
    s.bound_perturb_active_ = false;
    row_bounds_valid = false;
    std::fill(s.lower_bound_perturb_.begin(), s.lower_bound_perturb_.end(), 0.0);
    std::fill(s.upper_bound_perturb_.begin(), s.upper_bound_perturb_.end(), 0.0);
    s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(s.lower_bound_perturb_.size() +
                                                                    s.upper_bound_perturb_.size()));
}

bool DualSimplexSolver::Pass::snapNonbasicToBounds() {
    if (!nonbasic_off_bounds) {
        return false;
    }
    nonbasic_off_bounds = false;
    s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
    for (Index k : s.nonbasic_) {
        const std::size_t ks = static_cast<std::size_t>(k);
        // The perturbation widens fixed variables too (HiGHS
        // does, for basic ones), so one that left the basis while it was
        // on carries AtLower or AtUpper: it is Fixed again.
        if (base_var_lower[ks] == base_var_upper[ks] &&
            (s.var_status_[k] == BasisStatus::AtLower ||
             s.var_status_[k] == BasisStatus::AtUpper)) {
            s.var_status_[k] = BasisStatus::Fixed;
        }
        switch (s.var_status_[k]) {
            case BasisStatus::AtLower:
            case BasisStatus::Fixed:
                s.primal_[k] = base_var_lower[ks];
                break;
            case BasisStatus::AtUpper:
                s.primal_[k] = base_var_upper[ks];
                break;
            default:
                break;
        }
    }
    return true;
}

// The a priori outward perturbation (#425), after HiGHS's
// HEkk::initialiseBound for its primal simplex: each finite bound v moves
// outward by base * expand_factor^level * r_k * max(1, |v|), r_k in
// [0, 1) from a fixed-seed hash of k. Widening keeps a feasible basis
// feasible, and nonbasics stay where they are (inside the wider box), so
// no primal value moves; a variable that leaves the basis while it is on
// is parked on its widened bound, which snapNonbasicToBounds() undoes.
bool DualSimplexSolver::Pass::activateOutwardBoundPerturbation(Int level) {
    const Real base = s.options_.primal_bound_perturbation_base;
    if (!(base > 0.0)) {
        return false;
    }
    const Real expand_factor = std::max(1.0, s.options_.bound_perturbation_expand_factor);
    Real scale = base;
    for (Int i = 0; i < level; ++i) {
        scale *= expand_factor;
    }
    const Index n = s.numVars();
    s.lower_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
    s.upper_bound_perturb_.assign(static_cast<std::size_t>(n), 0.0);
    s.chargeWork(ActualWorkStats::Other, 3 * num_vars_u);  // the zeroing, the loop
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
        if (s.var_status_[k] == BasisStatus::Fixed) {
            continue;  // nonbasic and fixed: it never enters (HiGHS skips it too)
        }
        if (lb != -kInf) {
            s.lower_bound_perturb_[ks] = -scale * r * std::max(1.0, std::abs(lb));
        }
        if (ub != kInf) {
            s.upper_bound_perturb_[ks] = -scale * r * std::max(1.0, std::abs(ub));
        }
    }
    s.bound_perturb_active_ = true;
    row_bounds_valid = false;
    nonbasic_off_bounds = true;
    s.bound_perturb_level_ = level;
    return true;
}

// Feasibility of the current basis for the unperturbed LP: every basic
// within its true bounds, every nonbasic's reduced cost of the right sign.
bool DualSimplexSolver::Pass::basicsWithinBaseBounds() {
    s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(s.num_rows_));
    for (Index i = 0; i < s.num_rows_; ++i) {
        const Index bk = s.basis_[i];
        const Real xk = s.primal_[bk];
        const std::size_t bs = static_cast<std::size_t>(bk);
        if (xk < base_var_lower[bs] - kPrimalTol || xk > base_var_upper[bs] + kPrimalTol) {
            return false;
        }
    }
    return true;
}

// Held to the entering scan's tolerance: kDualTol, or the final one once
// applied (#608).
bool DualSimplexSolver::Pass::nonbasicsDualFeasible() {
    s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
    const Real td = entering_dual_tol;
    for (Index k : s.nonbasic_) {
        const Real rc = s.reduced_cost_[k];
        const BasisStatus st = s.var_status_[k];
        if ((st == BasisStatus::AtLower && rc < -td) || (st == BasisStatus::AtUpper && rc > td) ||
            (st == BasisStatus::Free && std::abs(rc) > td)) {
            return false;
        }
    }
    return true;
}

bool DualSimplexSolver::Pass::basisOptimalForBaseBounds() {
    return basicsWithinBaseBounds() && nonbasicsDualFeasible();
}

// A stall's first activation (bound_perturbation_outward, #426), within
// bound_perturbation_max_activations.
bool DualSimplexSolver::Pass::activateStallBoundPerturbation() {
    if (s.options_.bound_perturbation_max_activations >= 0 &&
        s.bound_perturb_activations_ >= s.options_.bound_perturbation_max_activations) {
        return false;
    }
    if (!activateOutwardBoundPerturbation(0)) {
        return false;
    }
    ++s.bound_perturb_activations_;
    return true;
}

// Escalate perturbation to the next level if degeneracy persists.
bool DualSimplexSolver::Pass::escalateBoundPerturbation() {
    const Int max_level = std::max<Int>(0, s.options_.bound_perturbation_max_level);
    if (s.bound_perturb_level_ >= max_level) {
        return false;
    }
    return activateOutwardBoundPerturbation(s.bound_perturb_level_ + 1);
}

void DualSimplexSolver::Pass::syncCutoffEstimate() {
    Real obj = 0.0;
    for (Index j = 0; j < s.num_cols_; ++j) {
        obj += s.obj_[static_cast<std::size_t>(j)] * s.primal_[static_cast<std::size_t>(j)];
    }
    s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(s.num_cols_));
    cutoff_check.estimate = obj;
    cutoff_check.synced_at = s.iterations_;
}

// Whether the current basis proves the cutoff; its multipliers and reduced
// costs for the true costs are then dual_ and reduced_cost_.
bool DualSimplexSolver::Pass::cutoffProved() {
    auto& cc = cutoff_check;
    if (cc.synced_at < 0 || s.iterations_ - cc.synced_at >= kCutoffSyncPivots) {
        syncCutoffEstimate();
    }
    if (!(cc.estimate >= cc.trigger) || s.iterations_ < cc.next_proof) {
        return false;
    }
    if (cc.synced_at != s.iterations_) {
        syncCutoffEstimate();
        if (!(cc.estimate >= cc.trigger)) {
            return false;
        }
    }
    std::vector<Real> y;
    std::vector<Real> d;
    cc.bound = s.dualBound(obj_at_entry, y, d);
    if (cc.bound >= cc.cutoff) {
        s.dual_ = std::move(y);
        s.reduced_cost_ = std::move(d);
        return true;
    }
    // The shifts and the perturbation hold the estimate above what the
    // true costs prove. Wait for it to rise by as much, and for longer
    // each time.
    cc.next_proof = s.iterations_ + cc.wait;
    cc.wait = std::min(2 * cc.wait, kCutoffProofMaxWait);
    cc.trigger = cc.bound > -kInf ? cc.cutoff + std::max(0.0, cc.estimate - cc.bound) : cc.cutoff;
    return false;
}

// Settles the starting basis and factorizes it; a result ends the pass here.
std::optional<LpResult> DualSimplexSolver::Pass::start() {
    s.dual_ray_.clear();
    s.primal_ray_.clear();

    // Taken here, so that no exit leaves it to a later pass.
    const bool check_box_phase1 =
        std::exchange(s.warm_box_check_, WarmBoxCheck::Off) == WarmBoxCheck::Pending;
    if (!s.loaded_) {
        return LpResult{Status::Error, 0.0, 0};
    }
    s.iterations_ = 0;

    // returnToBasis()'s factors (#890) are those of [A | -I] as it is.
    const bool factors_usable =
        s.has_basis_ && s.factors_available_ && s.lu_.dimension() == s.num_rows_;
    kept_start = std::exchange(s.kept_start_, false) && factors_usable;

    // So are those the main pass left when it asked for this box pass.
    const bool factored_start = std::exchange(s.start_factored_, false) && factors_usable;

    // Rebuild augmented matrix as [A | -I] for correct basis representation.
    if (kept_start || factored_start ? deadline.passed() : !s.buildBasisMatrixSource(deadline)) {
        if (!s.has_basis_) {
            s.dropBasis();
        }
        s.factors_available_ = false;
        s.has_basis_ = false;
        s.dse_weights_valid_ = false;
        s.status_ = stoppedStatus(deadline);
        return LpResult{s.status_, s.getObjective(), s.iterations_};
    }

    // A warm basis may have been assembled by any route -- setBasis, repeated
    // setColBounds calls, or an earlier solve on this object whose bounds have
    // since moved. Bring every nonbasic status back in line with the current
    // bounds before iterating.
    if (s.has_basis_ && static_cast<Index>(s.var_status_.size()) == s.numVars()) {
        for (Index k : s.nonbasic_) {
            s.reconcileNonbasicStatus(k);
        }
    }

    // Reset iteration counter and verdict for this solve call: every exit
    // below sets a status, and one that hits the iteration limit must not
    // report the previous solve's Optimal or Infeasible (#222).
    s.status_ = Status::Error;
    s.solve_start_ = SolveClock::now();
    s.bound_perturb_active_ = false;
    s.bound_perturb_activations_ = 0;
    s.bound_perturb_level_ = 0;
    s.lower_bound_perturb_.clear();
    s.upper_bound_perturb_.clear();

    // Adaptive Harris (#159) numerical-incident tracking.
    s.bfrt_high_flip_iters_ = 0;
    s.adaptive_harris_stats_ = AdaptiveHarrisStats{};

    // Hyper-sparse row-price (#131) density history; solve() resets the
    // path counters once per call.
    s.row_price_stats_.ema_alpha_density = 0.0;

    work_at_start = s.work_.units();

    triangular_crash =
        s.options_.triangular_crash != TriangularCrash::Off &&
        !(s.options_.enable_structural_crash && s.options_.structural_crash_max_swaps > 0) &&
        !(s.options_.enable_idiot_crash && s.options_.idiot_crash_passes > 0);

    // Size LU update budget by default from basis dimension to reduce costly
    // full reinversions and update-drift stalls.
    Real lu_work_ratio = s.options_.lu_work_refactor_ratio;
    if (lu_work_ratio < 0.0) {
        // Measured under the Forrest-Tomlin update only (#839): with the 5000
        // cap below, 0.935 times the 300 window's cycles on a Netlib panel,
        // where its worst LP beat 8's and 16's. Faster on pds-100 and
        // snp-02-004-104, perhaps slightly slower on sing44.
        lu_work_ratio = s.options_.lu_forrest_tomlin ? 4.0 : 0.0;
    }
    lu_update_limit = s.options_.lu_update_limit;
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
        if (s.options_.lu_forrest_tomlin) {
            lu_update_limit = lu_work_ratio > 0.0 ? 5000 : 300;
        } else {
            lu_update_limit = (s.num_rows_ < 2000) ? 75 : 150;
        }
    }
    s.lu_.setMaxUpdates(lu_update_limit);
    s.lu_.setForrestTomlin(s.options_.lu_forrest_tomlin);
    Real lu_ft_drop_tol = s.options_.lu_ft_drop_tolerance;
    if (lu_ft_drop_tol <= 0.0) {
        lu_ft_drop_tol = 1e-12;
    }
    s.lu_.setFtDropTolerance(lu_ft_drop_tol);
    s.lu_.setDenseSwitchDensity(s.options_.lu_dense_switch_density);
    s.lu_.setSingletonPrepass(s.options_.lu_singleton_prepass);
    s.lu_.setThresholdPivotSearch(s.options_.lu_threshold_pivot_search);
    s.lu_.setLogicalFirst(s.options_.lu_logical_first);
    s.lu_.setWorkRefactorRatio(lu_work_ratio);

    // As HiGHS (#842): BTRAN's L^-T stage scatters over a row-wise copy of L,
    // and the solves take entries of at most 1e-14 for zero.
    s.lu_.setLTransposeByRow(true);
    s.lu_.setSolveDropTolerance(1e-14);

    // After each factorization the loop recomputes the basic primal values
    // and the duals, each a pass over [A | -I].
    s.lu_.setRefactorOverheadWork(2 * static_cast<uint64_t>(s.augmented_.numNonzeros()));

    cold_start = !s.has_basis_;
    if (cold_start) {
        s.basis_start_stats_.cold_start = true;
        // Cold start: set up crash basis (all-slack + optional crash passes).
        setupCrashBasis();
    }

    // Warm-start: primals are already in internal (scaled) coordinates.
    // No re-scaling needed — we keep primals in internal coords at all times.
    guard_priced.assign(static_cast<std::size_t>(s.numVars()), -1);
    row_lb.resize(static_cast<std::size_t>(s.num_rows_));
    row_ub.resize(static_cast<std::size_t>(s.num_rows_));
    row_x.resize(static_cast<std::size_t>(s.num_rows_));
    row_m.resize(static_cast<std::size_t>(s.num_rows_));

    // Barrier crossover can request lower fill for its warm start. Later
    // simplex refactorizations use the usual pivot search.
    s.basis_start_stats_.kept_factors |= kept_start;
    const bool start_factored = kept_start || factored_start || factorBasis(&RefactorStats::start);
    if (kept_start || factored_start) {
        putBacktrackingBasis();
    }
    s.lu_.setLowFillPivotSearch(false);
    if (!start_factored) {
        s.has_basis_ = false;
        s.dse_weights_valid_ = false;
        s.lapWork(ActualWorkStats::Other);
        s.work_.add(s.lu_.workUnits());
        s.lu_.resetWorkUnits();
        s.actual_lu_mark_ = 0;
        return LpResult{s.status_, s.getObjective(), s.iterations_,
                        s.work_.units() - work_at_start};
    }

    // Compute primal and dual values from the basis.
    s.computePrimals();
    s.computeDuals();

    // A crash basis that replaced a singular one goes on without the box pass.
    if (check_box_phase1 && !s.basis_start_stats_.singular_recovery &&
        s.reducedCostsNeedBoxPhase1()) {
        s.warm_box_check_ = WarmBoxCheck::Needed;
        s.kept_start_ = kept_start;
        s.lapWork(ActualWorkStats::Rebuild);
        s.work_.add(s.lu_.workUnits());
        s.lu_.resetWorkUnits();
        s.actual_lu_mark_ = 0;
        return LpResult{s.status_, 0.0, 0, s.work_.units() - work_at_start};
    }
    return std::nullopt;
}

// Chooses the pricing rule and its starting weights.
void DualSimplexSolver::Pass::startPricing() {
    // Determine initial pricing strategy.
    // If auto-fallback previously switched to Devex, stay on Devex.
    const bool want_dse = (s.options_.pricing == PricingStrategy::SteepestEdge ||
                           s.options_.pricing == PricingStrategy::Auto) &&
                          !s.dse_fell_back_;

    // The kept weights (#890) start this pass if its pricing is their kind.
    const bool kept_weights = kept_start && s.kept_start_weights_ && !s.dse_exact_init_pending_ &&
                              s.dse_active_ == want_dse;
    if (kept_start && !kept_weights) {
        std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
        s.dse_row_exact_.clear();
        s.devex_reset_count_ = 0;
    }
    s.dse_active_ = want_dse;
    if (!s.dse_active_ || !s.reuseDseWeights()) {
        s.dse_row_exact_.clear();  // Devex writes the same weights
    }
    s.dse_pivots_since_init_ = 0;
    s.dse_btran_work_ = 0.0;
    s.dse_total_work_ = 0.0;
    s.dse_window_pivots_ = 0;
    s.highs_dse_switch_ = HighsDseSwitch{};
    s.highs_dse_switch_.iteration0 = s.iterations_;
    short_slot.assign(static_cast<std::size_t>(s.num_rows_), -1);
    if (kept_weights) {
        s.dse_weights_valid_ = true;  // for this start
    }
    initDseWeights();
    if (kept_weights) {
        s.dse_weights_valid_ = s.dse_active_ && s.retainDseWeights();
    }
    highs_devex = s.options_.devex_highs_update || s.options_.devex_highs_framework;

    // A pass of the same call keeps the framework (HiGHS keeps it across its
    // phases); solve() empties the reference set, so a call begins its own.
    if (highs_devex && !s.dse_active_ &&
        s.devex_reference_.size() != static_cast<std::size_t>(s.numVars())) {
        s.beginDevexFramework();
    }
}

// Perturbs or shifts the costs so that the start is dual feasible.
std::optional<LpResult> DualSimplexSolver::Pass::startCosts() {
    obj_at_entry.assign(s.obj_.begin(), s.obj_.begin() + s.num_cols_);
    cost_shift.assign(s.num_cols_, 0.0);
    num_cols_u = static_cast<std::uint64_t>(s.num_cols_);
    num_vars_u = static_cast<std::uint64_t>(s.numVars());
    nnz_u = static_cast<std::uint64_t>(s.matrix_.numNonzeros());
    s.chargeWork(ActualWorkStats::Other, 2 * num_cols_u);
    remove_on_leave = s.options_.cost_perturbation_remove_on_leave && !s.box_phase1_pass_;

    // The perturbation's base and the size of variable k's move, both from the
    // costs at entry, a logical's being zero: a stall mid-solve (#427) is
    // sized without the shifts held by then. The HiGHS shape: base =
    // multiplier * 5e-7 * C, size (1 + u_k) (|c_k| + 1) base. ByTheBook
    // (#428): base = multiplier, size (1 + u_k) (1e-5 |c_k| + 1e-7 max|c| +
    // 10 Td) base. The nth activation of a stall scales the base by 10^(n-1)
    // either way, up to the activation limit.
    using Shape = DualSimplexOptions::CostPerturbationShape;
    by_the_book = s.options_.cost_perturbation_shape == Shape::ByTheBook;
    for (Real c : obj_at_entry) {
        max_abs_cost_at_entry = std::max(max_abs_cost_at_entry, std::abs(c));
    }
    s.chargeWork(ActualWorkStats::Other, num_cols_u);
    zero_cost_base = !by_the_book && max_abs_cost_at_entry == 0.0;

    // A warm box pass (#664) is perturbed as a cold one.
    if ((cold_start || s.box_phase1_pass_ || s.box_phase1_main_pass_) &&
        s.options_.enable_cost_perturbation && s.options_.cost_perturbation_multiplier > 0.0) {
        Real base = costPerturbationBase(/*stalled=*/false);
        // cuOpt's stronger start on a dual degenerate basis (#859): more than
        // 1 in 20 of all variables nonbasic, boxed and with a zero reduced
        // cost, read from the duals of the true costs computed above.
        if (base > 0.0 && s.options_.cost_perturbation_degenerate_factor > 1.0) {
            Index num_degenerate = 0;
            for (Index k : s.nonbasic_) {
                const bool true_col = s.box_phase1_pass_ && k < s.num_cols_;
                const Real lb = true_col ? s.box_true_col_lower_[k] : s.varLower(k);
                const Real ub = true_col ? s.box_true_col_upper_[k] : s.varUpper(k);
                if (lb != -kInf && ub != kInf && ub - lb > kZeroTol &&
                    std::abs(s.reduced_cost_[k]) < kDualTol) {
                    ++num_degenerate;
                }
            }
            s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
            if (20 * static_cast<std::int64_t>(num_degenerate) >
                static_cast<std::int64_t>(s.numVars())) {
                base *= s.options_.cost_perturbation_degenerate_factor;
                ++s.degeneracy_stats_.cost_perturbation_degenerate_starts;
            }
        }
        if (base > 0.0) {
            cost_perturb.assign(static_cast<std::size_t>(s.num_cols_), 0.0);
            s.degeneracy_stats_.max_cost_perturbation = 0.0;  // this application's
            for (Index j = 0; j < s.num_cols_; ++j) {
                const Real lb = s.box_phase1_pass_ ? s.box_true_col_lower_[j] : s.col_lower_[j];
                const Real ub = s.box_phase1_pass_ ? s.box_true_col_upper_[j] : s.col_upper_[j];
                const Real xpert = costPerturbationSize(j, base);
                Real delta = 0.0;
                if (lb == -kInf && ub == kInf) {
                    continue;  // free: no side to keep
                }
                if (ub == kInf) {
                    delta = xpert;
                } else if (lb == -kInf) {
                    delta = -xpert;
                } else if (lb != ub && s.box_phase1_main_pass_ &&
                           s.var_status_[j] == BasisStatus::AtUpper) {
                    // Off the slack basis a boxed nonbasic's cost sign need
                    // not match the bound it sits on, so it is perturbed
                    // toward that bound's side (a deviation, see
                    // solveWithBoxPhase1).
                    delta = -xpert;
                } else if (lb != ub && s.box_phase1_main_pass_ &&
                           s.var_status_[j] == BasisStatus::AtLower) {
                    delta = xpert;
                } else if (lb != ub) {
                    delta = s.obj_[j] >= 0.0 ? xpert : -xpert;
                }
                cost_perturb[static_cast<std::size_t>(j)] = delta;
                s.obj_[j] += delta;
                s.degeneracy_stats_.max_cost_perturbation =
                    std::max(s.degeneracy_stats_.max_cost_perturbation, std::abs(delta));
            }
            s.degeneracy_stats_.cost_perturbation_base = base;
            // HiGHS's jitter on the logicals' zero costs (#428), through the
            // structurals of each row, as correctDualInfeasibilities does.
            if (s.options_.logicalJitterEnabled()) {
                const Real row_base = s.options_.cost_perturbation_multiplier * 1e-12;
                for (Index i = 0; i < s.num_rows_; ++i) {
                    const Real jitter = (0.5 - costPerturbationRandom(s.num_cols_ + i)) * row_base;
                    const auto rv = s.matrix_.row(i);
                    for (Index p = 0; p < rv.size(); ++p) {
                        const Index j = rv.indices[p];
                        const Real d = jitter * rv.values[p];
                        cost_perturb[static_cast<std::size_t>(j)] += d;
                        s.obj_[j] += d;
                    }
                }
                s.chargeWork(ActualWorkStats::Other,
                             static_cast<std::uint64_t>(s.num_rows_) + nnz_u);
            }
            // Charge: the columns' perturbation and its zeroing.
            s.chargeWork(ActualWorkStats::Other, 2 * num_cols_u);
            has_cost_perturb = true;
            initial_cost_perturb = true;
            s.degeneracy_stats_.cost_perturbed = true;
            costs_moved = true;
            s.computeDuals();
        }
    }

    // The triangular crash (#614) after the cost perturbation, so that its
    // ratio tests read the perturbed costs the dual starts from.
    if (cold_start && runTriangularCrash()) {
        ++basis_epoch;
        if (!factorBasis(&RefactorStats::start)) {
            clearCostPerturbation();
            if (costs_moved) {
                std::copy(obj_at_entry.begin(), obj_at_entry.end(), s.obj_.begin());
            }
            s.has_basis_ = false;
            s.dse_weights_valid_ = false;
            s.lapWork(ActualWorkStats::Other);
            s.work_.add(s.lu_.workUnits());
            s.lu_.resetWorkUnits();
            s.actual_lu_mark_ = 0;
            return LpResult{s.status_, s.getObjective(), s.iterations_,
                            s.work_.units() - work_at_start};
        }
        s.computePrimals();
        s.computeDuals();
        // The pricing weights set above were the slack basis's.
        s.dse_weights_valid_ = false;
        s.dse_row_exact_.clear();
        initDseWeights();
        if (highs_devex && !s.dse_active_) {
            s.beginDevexFramework();
        }
    }

    // A warm start flips before it shifts, as HiGHS's correctDual does (#927).
    // A column fixed at its upper bound when the basis was saved and loose now
    // sits at its lower bound (reconcileNonbasicStatus), with the reduced cost
    // of the upper one. A shift would solve an LP of other costs first. The
    // box phase 1 places its own nonbasics.
    if (!cold_start && !s.box_phase1_pass_ && !s.box_phase1_main_pass_) {
        s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
        if (flipWrongSignedNonbasics()) {
            s.computePrimals();
        }
    }
    applyCostShifts();

    // warm_cost_perturbation (#988). The duals are feasible by now, so only
    // nonbasic columns at a bound move, each to its dual-feasible side: the
    // duals stay, and so does every reduced cost's sign.
    if (!cold_start && !s.box_phase1_pass_ && !s.box_phase1_main_pass_ &&
        s.options_.warm_cost_perturbation && s.options_.cost_perturbation_multiplier > 0.0) {
        Int num_infeasible = 0;
        Real max_infeasible = 0.0;
        for (const Index k : s.basis_) {
            const Real violation =
                std::max(s.varLower(k) - s.primal_[k], s.primal_[k] - s.varUpper(k));
            if (violation > kPrimalTol) {
                ++num_infeasible;
                max_infeasible = std::max(max_infeasible, violation);
            }
        }
        s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(s.num_rows_));
        const bool near_optimal = num_infeasible < 1000 && max_infeasible < 1e-3;
        const Real base = near_optimal ? 0.0 : costPerturbationBase(/*stalled=*/false);
        if (base > 0.0) {
            for (const Index k : s.nonbasic_) {
                if (k >= s.num_cols_ || s.col_lower_[k] == s.col_upper_[k]) {
                    continue;
                }
                const BasisStatus st = s.var_status_[k];
                if (st != BasisStatus::AtLower && st != BasisStatus::AtUpper) {
                    continue;
                }
                const Real size = costPerturbationSize(k, base);
                const Real delta = st == BasisStatus::AtLower ? size : -size;
                addCostShift(k, delta);
                s.reduced_cost_[k] += delta;
            }
            s.chargeWork(ActualWorkStats::Other, s.nonbasic_.size());
            // Without a column to move, the hard-stall guard stays armed.
            if (has_cost_perturb) {
                initial_cost_perturb = true;
                s.degeneracy_stats_.cost_perturbed = true;
            }
        }
    }
    return std::nullopt;
}

// Sizes the work vectors and sets the loop's counters.
void DualSimplexSolver::Pass::startLoop() {
    base_var_lower.resize(static_cast<std::size_t>(s.numVars()));
    base_var_upper.resize(static_cast<std::size_t>(s.numVars()));
    std::copy(s.col_lower_.begin(), s.col_lower_.end(), base_var_lower.begin());
    std::copy(s.col_upper_.begin(), s.col_upper_.end(), base_var_upper.begin());
    std::copy(s.row_lower_.begin(), s.row_lower_.end(),
              base_var_lower.begin() + static_cast<std::size_t>(s.num_cols_));
    std::copy(s.row_upper_.begin(), s.row_upper_.end(),
              base_var_upper.begin() + static_cast<std::size_t>(s.num_cols_));

    s.chargeWork(ActualWorkStats::Other, num_vars_u);  // the bounds' copy

    pivot_row_alpha.setup(s.numVars());
    nonbasic_rows_build_work = 2 * static_cast<std::uint64_t>(s.matrix_.numNonzeros());
    pivot_col.assign(s.num_rows_, 0.0);
    pivot_col_nz.reserve(static_cast<std::size_t>(s.num_rows_));
    pivot_col_support.reserve(static_cast<std::size_t>(s.num_rows_));
    pivot_col_tiny.reserve(static_cast<std::size_t>(s.num_rows_));
    pivot_col_pattern.reserve(static_cast<std::size_t>(s.num_rows_));
    btran_work.setup(s.num_rows_);
    pricing_reduced_cost.setup(s.numVars());
    if (s.options_.bfrt_sparse_flip_update) {
        flip_col.assign(static_cast<std::size_t>(s.num_rows_), 0.0);
        flip_mark.assign(static_cast<std::size_t>(s.num_rows_), 0);
    }
    col_norms.assign(static_cast<std::size_t>(s.numVars()), 1.0);
    std::fill(col_norms.begin(), col_norms.begin() + static_cast<std::size_t>(s.num_cols_), 0.0);
    for (Index i = 0; i < s.num_rows_; ++i) {
        auto rv = s.matrix_.row(i);
        for (Index p = 0; p < rv.size(); ++p) {
            const Index j = rv.indices[p];
            const Real a = rv.values[p];
            col_norms[static_cast<std::size_t>(j)] += a * a;
        }
    }
    for (Index j = 0; j < s.num_cols_; ++j) {
        Real& norm = col_norms[static_cast<std::size_t>(j)];
        norm = (norm <= kZeroTol) ? 1.0 : std::sqrt(norm);
    }
    s.chargeWork(ActualWorkStats::Other, num_vars_u + num_cols_u + nnz_u);
    use_dual_phase_norm_weight = s.num_rows_ >= 2000;
    max_col_norm = col_norms.empty() ? 1.0 : std::ranges::max(col_norms);
    use_primal_devex = s.options_.enable_primal_devex;
    devex_size = use_primal_devex ? static_cast<std::size_t>(s.numVars()) : 0;
    primal_devex_w.assign(devex_size, 1.0);
    primal_devex_ref.assign(devex_size, 0);
    if (use_primal_devex) {
        resetPrimalDevex();
    }
    infeasible_pos.assign(static_cast<std::size_t>(s.num_rows_), -1);
    infeasible_rows.reserve(static_cast<std::size_t>(s.num_rows_));

    // Initial build of the infeasible set (before bound perturbation is active).
    for (Index i = 0; i < s.num_rows_; ++i) {
        Index k = s.basis_[i];
        Real xk = s.primal_[k];
        Real lb = s.varLower(k);
        Real ub = s.varUpper(k);
        if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
            infeasible_pos[static_cast<std::size_t>(i)] =
                static_cast<Index>(infeasible_rows.size());
            infeasible_rows.push_back(i);
        }
    }
    s.chargeWork(ActualWorkStats::Other, 2 * static_cast<std::uint64_t>(s.num_rows_));
    primal_feasible_stall_pivots =
        std::max<Int>(1, s.options_.primal_feasible_adaptive_refactor_stall_pivots);
    primal_feasible_min_updates =
        std::max<Int>(0, s.options_.primal_feasible_adaptive_refactor_min_updates);
    primal_feasible_progress_window =
        std::max<Int>(0, s.options_.primal_feasible_dual_progress_window);
    primal_feasible_refactor_cooldown =
        std::max<Int>(0, s.options_.primal_feasible_refactor_cooldown);
    primal_feasible_progress_rel_tol =
        std::max<Real>(0.0, s.options_.primal_feasible_dual_progress_improve_rel_tol);
    const Int auto_bfrt_min_cols = std::max<Int>(0, s.options_.auto_bfrt_min_cols);
    const Real auto_bfrt_min_ratio = std::max<Real>(1.0, s.options_.auto_bfrt_min_col_row_ratio);
    auto_bfrt_wide =
        s.options_.enable_auto_bfrt_wide && s.num_rows_ > 0 && s.num_cols_ >= auto_bfrt_min_cols &&
        static_cast<Real>(s.num_cols_) >= auto_bfrt_min_ratio * static_cast<Real>(s.num_rows_);
    primal_progress_gate_enabled = primal_feasible_progress_window > 0;
    final_dual_tol_on = s.options_.final_dual_tolerance > 0.0 &&
                        s.options_.final_dual_tolerance < kDualTol && !s.box_phase1_pass_;
    final_primal_tol_on = s.options_.final_primal_tolerance > 0.0 &&
                          s.options_.final_primal_tolerance < kPrimalTol &&
                          s.options_.final_primal_tolerance_iter_limit > 0 && !s.box_phase1_pass_;
    stall_outward = s.options_.bound_perturbation_outward;

    // Log header.
    if (s.verbose_) {
        std::printf("%-7s  %9s  %20s  %11s  %9s\n", "Method", "Iteration", "Objective",
                    "Primal.NInf", "Time");
    }
    if (s.objective_cutoff_ && !s.box_phase1_pass_) {
        const Real above_offset = *s.objective_cutoff_ - s.obj_offset_;
        cutoff_check.cutoff = s.sense_ == Sense::Maximize ? -above_offset : above_offset;
        cutoff_check.trigger = cutoff_check.cutoff;
    }
    cutoff_on = cutoff_check.cutoff < kInf;

    // Main dual simplex loop.
}

LpResult DualSimplexSolver::Pass::run() {
    if (const auto ended = start()) {
        return *ended;
    }
    startPricing();
    if (const auto ended = startCosts()) {
        return *ended;
    }
    startLoop();

    // Main dual simplex loop.
    while (s.iterations_ < s.iter_limit_) {
        ++loop_pass;
        s.lapWork(ActualWorkStats::Other);
        // Track work at iteration start for DSE cost/benefit analysis.
        double iter_work_start = s.work_.units();
        double iter_lu_work_start = s.lu_.workUnits().units();

        if (deadline.passed()) {
            s.status_ = stoppedStatus(deadline);
            break;
        }
        if (!s.setup_work_taken_) {
            s.setup_work_taken_ = true;
            s.setup_work_ = s.actual_work_open_ ? s.solveWorkSoFar() : 0;
        }
        if (s.workLimitReached()) {
            s.status_ = Status::IterLimit;
            break;
        }

        // The final dual tolerance's budget (#685): once it is spent, the
        // entering scan goes back to kDualTol, and the pass stops Optimal at
        // the first basis optimal to it.
        if (entering_dual_tol < kDualTol &&
            s.iterations_ - final_dual_tol_start >=
                std::max<Int>(0, s.options_.final_dual_tolerance_iter_limit)) {
            entering_dual_tol = kDualTol;
            reach_gain_tol = kInf;
            ++s.degeneracy_stats_.final_dual_budget_exhausted;
        }
        // The final primal tolerance's budget (#695), likewise.
        if (leaving_primal_tol < kPrimalTol && s.iterations_ - final_primal_tol_start >=
                                                   s.options_.final_primal_tolerance_iter_limit) {
            leaving_primal_tol = kPrimalTol;
            need_infeasible_rebuild = true;
            ++s.degeneracy_stats_.final_primal_budget_exhausted;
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
                        s.computeDuals();
                    }
                    in_cleanup_phase = false;
                    if (!s.bound_perturb_active_ && !nonbasic_off_bounds &&
                        basisOptimalForBaseBounds()) {
                        // With the final dual or primal tolerance still to
                        // apply (#608, #695), the main loop's own Optimal
                        // exit applies it first.
                        if ((!final_dual_tol_on || final_dual_tol_applied) &&
                            (!final_primal_tol_on || final_primal_tol_applied)) {
                            ++s.degeneracy_stats_.cleanup_budget_exhausted;
                            s.status_ = Status::Optimal;
                            break;
                        }
                    } else {
                        ++s.degeneracy_stats_.cleanup_budget_rejected;
                    }
                    need_infeasible_rebuild = true;
                }
            }
        }

        if (s.bound_perturb_active_) {
            const std::size_t expected = static_cast<std::size_t>(s.numVars());
            if (s.lower_bound_perturb_.size() != expected ||
                s.upper_bound_perturb_.size() != expected) {
                s.status_ = Status::Error;
                break;
            }
            // The perturbation stays until the optimum; the next escalation
            // waits for a new stall (with bound_perturbation_outward, #426,
            // the mark follows the decaying count below).
            if (degenerate_pivot_streak == 0 && !stall_outward) {
                bound_perturb_streak_mark = 0;
            }
        }
        // bound_perturbation_outward (#426) counts the stall on its decaying
        // count, the others on the streak.
        const Int stall_count = stall_outward ? stall_cycle_count : degenerate_pivot_streak;
        if (stall_outward) {
            // The mark follows the count down, so an escalation waits for
            // bound_perturbation_stall_pivots more than the lowest count since
            // the last activation or escalation.
            bound_perturb_streak_mark = std::min(bound_perturb_streak_mark, stall_count);
        }
        if ((stall_outward || s.bound_perturb_active_) &&
            s.options_.bound_perturbation_stall_pivots > 0 &&
            stall_count >= s.options_.bound_perturbation_stall_pivots) {
            if (!s.bound_perturb_active_) {
                // First activation at level 0.
                if (activateStallBoundPerturbation()) {
                    ++s.degeneracy_stats_.bound_perturbation_activations;
                    bound_perturb_streak_mark = stall_count;
                    in_cleanup_phase = false;
                    need_infeasible_rebuild = true;
                }
            } else if (stall_count - bound_perturb_streak_mark >=
                       s.options_.bound_perturbation_stall_pivots) {
                // Degeneracy persists despite perturbation: escalate one
                // level per further bound_perturbation_stall_pivots.
                bound_perturb_streak_mark = stall_count;
                if (escalateBoundPerturbation()) {
                    ++s.degeneracy_stats_.bound_perturbation_escalations;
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
                ? std::max<Int>(s.options_.cost_perturbation_hard_stall_pivots, s.numVars())
                : s.options_.cost_perturbation_hard_stall_pivots;
        const bool stall_cost_opt_in =
            s.options_.enable_stall_cost_perturbation &&
            s.options_.cost_perturbation_stall_pivots > 0 &&
            stall_cost_streak >= s.options_.cost_perturbation_stall_pivots;
        const bool stall_cost_guard = !initial_cost_perturb &&
                                      s.options_.cost_perturbation_hard_stall_pivots > 0 &&
                                      stall_cost_streak >= hard_stall_pivots;
        // With the activations used up, only a run of rows + columns zero steps
        // more fires it, at the last one's size and with the logicals (#1078).
        const Int stall_cost_max_activations = s.options_.cost_perturbation_stall_max_activations;
        const bool stall_cost_spent = stall_cost_activations >= stall_cost_max_activations;
        const bool stall_cost_backstop =
            stall_cost_spent && stall_cost_max_activations > 0 &&
            s.options_.stall_cost_perturbation_logicals &&
            stall_cost_streak >=
                std::max<Int>(s.options_.cost_perturbation_hard_stall_pivots, s.numVars());
        if ((stall_cost_opt_in || stall_cost_guard) &&
            s.options_.cost_perturbation_multiplier > 0.0 && !in_cleanup_phase &&
            (!stall_cost_spent || stall_cost_backstop)) {
            stall_cost_streak = 0;
            const Real base = costPerturbationBase(/*stalled=*/true) *
                              std::pow(10.0, stall_cost_spent ? stall_cost_max_activations - 1
                                                              : stall_cost_activations);
            ++stall_cost_activations;
            bool moved = false;
            for (Index k : s.nonbasic_) {
                const bool logical = k >= s.num_cols_;
                if ((logical && !stall_cost_spent) || base <= 0.0) {
                    continue;
                }
                const Real lb = logical ? s.row_lower_[k - s.num_cols_] : s.col_lower_[k];
                const Real ub = logical ? s.row_upper_[k - s.num_cols_] : s.col_upper_[k];
                const BasisStatus st = s.var_status_[k];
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
                    const Index i = k - s.num_cols_;
                    const auto rv = s.matrix_.row(i);
                    for (Index p = 0; p < rv.size(); ++p) {
                        addCostShift(rv.indices[p], delta * rv.values[p]);
                    }
                    s.chargeWork(ActualWorkStats::Other, static_cast<std::uint64_t>(rv.size()));
                    s.dual_[i] += delta;
                } else {
                    addCostShift(k, delta);
                }
                s.reduced_cost_[k] += delta;
                moved = true;
            }
            if (moved) {
                ++s.degeneracy_stats_.stall_cost_perturbations;
            }
        }

        const bool restart_budget_ok =
            (s.options_.stall_restart_max_restarts < 0) ||
            (stall_restart_count < s.options_.stall_restart_max_restarts);
        if (s.options_.enable_stall_restart && s.options_.stall_restart_pivots > 0 &&
            degenerate_pivot_streak >= s.options_.stall_restart_pivots && restart_budget_ok) {
            clearBoundPerturbation();
            s.bound_perturb_level_ = 0;
            stall_cycle_count = 0;
            primal_stall_cycle_count = 0;
            clearCostShifts();
            ++basis_epoch;
            setupCrashBasis();
            runTriangularCrash();
            if (!factorBasis(&RefactorStats::stall_restart)) {
                break;
            }
            s.computePrimals();
            s.computeDuals();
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
            ++s.degeneracy_stats_.retry_iterations;
            ++s.iterations_;
            continue;
        }

        // Log every kLogFrequency iterations.
        if (s.verbose_ && s.iterations_ % kLogFrequency == 0) {
            // Compute current objective.
            Real obj_val = 0.0;
            for (Index k = 0; k < s.numVars(); ++k) {
                obj_val += s.varCost(k) * s.primal_[k];
            }

            // Count primal infeasibilities (number of infeasible rows).
            Int pinf_count = 0;
            for (Index i = 0; i < s.num_rows_; ++i) {
                Index k = s.basis_[i];
                Real xk = s.primal_[k];
                Real lb = s.varLower(k);
                Real ub = s.varUpper(k);
                if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
                    ++pinf_count;
                }
            }
            double solve_elapsed =
                std::chrono::duration<double>(SolveClock::now() - s.solve_start_).count();
            std::printf("%-7s  %9d  %20.10e  %11d  %7.2fs\n", "Dual", s.iterations_, obj_val,
                        pinf_count, solve_elapsed);
        }

        bool use_dual_perturbation =
            s.options_.enable_dual_perturbation && s.options_.dual_perturbation_stall_pivots > 0 &&
            degenerate_pivot_streak >= s.options_.dual_perturbation_stall_pivots;
        if (use_dual_perturbation) {
            pricing_reduced_cost.clear();
            for (Index k : s.nonbasic_) {
                Real rc = s.reduced_cost_[k];
                const uint32_t hash = static_cast<uint32_t>(k + 1) * 2654435761u;
                const Real weight = 1.0 + static_cast<Real>((hash >> 22) & 0x3ff) / 1024.0;
                const Real eps = s.options_.dual_perturbation_magnitude * weight;
                const BasisStatus st = s.var_status_[k];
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
                return s.reduced_cost_[k];
            }
            return pricing_reduced_cost[k];
        };
        const Real* lower_perturb =
            s.bound_perturb_active_ ? s.lower_bound_perturb_.data() : nullptr;
        const Real* upper_perturb =
            s.bound_perturb_active_ ? s.upper_bound_perturb_.data() : nullptr;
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
            const BasisStatus st = s.var_status_[k];
            Real reach = kInf;
            if (st == BasisStatus::AtLower && rc < 0.0) {
                reach = upperBoundFast(k) - s.primal_[k];
            } else if (st == BasisStatus::AtUpper && rc > 0.0) {
                reach = s.primal_[k] - lowerBoundFast(k);
            } else if (st != BasisStatus::Free) {
                return false;
            }
            const Real abs_rc = std::abs(rc);
            if (abs_rc * reach <= reach_gain_tol || abs_rc <= kResolvableRelTol) {
                return false;
            }
            Real mag = k < s.num_cols_ ? std::abs(s.obj_[k]) : std::abs(s.dual_[k - s.num_cols_]);
            if (k < s.num_cols_) {
                const auto cv = s.matrix_.col(k);
                for (Index p = 0; p < cv.size(); ++p) {
                    mag = std::max(mag, std::abs(s.dual_[cv.indices[p]] * cv.values[p]));
                }
            }
            return abs_rc > kResolvableRelTol * std::max(1.0, mag);
        };

        auto rebuildRowBounds = [&]() {
            for (Index i = 0; i < s.num_rows_; ++i) {
                const Index k = s.basis_[i];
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
                const Index k = s.basis_[r];
                row_lb[static_cast<std::size_t>(r)] = lowerBoundFast(k);
                row_ub[static_cast<std::size_t>(r)] = upperBoundFast(k);
            }
        };
        // The row-indexed basic values, rebuilt if stale.
        auto liveRowX = [&]() -> Real* {
            if (!row_x_valid || row_x_epoch != s.primal_epoch_) {
                for (Index i = 0; i < s.num_rows_; ++i) {
                    row_x[static_cast<std::size_t>(i)] = s.primal_[s.basis_[i]];
                }
                row_x_valid = true;
                row_x_epoch = s.primal_epoch_;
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
            if (row_x_valid && row_x_epoch == s.primal_epoch_) {
                row_x[static_cast<std::size_t>(r)] = s.primal_[s.basis_[r]];
            }
        };

        // Rebuild the full infeasible set by scanning all rows, and the
        // row-indexed bounds with it.
        auto rebuildInfeasibleSet = [&]() {
            infeasible_rows.clear();
            std::fill(infeasible_pos.begin(), infeasible_pos.end(), -1);
            rebuildRowBounds();
            const Real* rx = liveRowX();
            for (Index i = 0; i < s.num_rows_; ++i) {
                Real xk = rx[i];
                assert(xk == s.primal_[s.basis_[i]]);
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
            s.chargeWork(ActualWorkStats::Rebuild, 2 * static_cast<std::uint64_t>(s.num_rows_));
            s.lapWork(ActualWorkStats::Rebuild);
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
            s.chargeWork(ActualWorkStats::PrimalUpdate, rows.size());
            for (const Index i : rows) {
                const Real xk = x[i];
                const Real lb = lo[i];
                const Real ub = up[i];
                assert(xk == s.primal_[s.basis_[i]]);
                assert(lb == lowerBoundFast(s.basis_[i]) && ub == upperBoundFast(s.basis_[i]));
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
            const Real* weight = s.devex_weights_.data();
            const Index* pos_of = infeasible_pos.data();
            s.chargeWork(ActualWorkStats::Pricing, rows.size());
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
        s.lapWork(ActualWorkStats::Other);
        // ---- CHUZR: Find leaving variable (Devex pricing) ----
        // Reinitialize after an untracked pivot or an invalid weight update,
        // even when there was no reinversion.
        if (s.retainDseWeights() && s.dse_active_ && !s.dse_weights_valid_ &&
            !infeasible_rows.empty()) {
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
            assert(xk == s.primal_[s.basis_[i]]);
            const Real lb = row_lb[static_cast<std::size_t>(i)];
            const Real ub = row_ub[static_cast<std::size_t>(i)];
            assert(lb == lowerBoundFast(s.basis_[i]) && ub == upperBoundFast(s.basis_[i]));
            return rowMerit(xk, lb, ub);
        };
        // A very large retained weight can underflow the score. The violated
        // row must still be eligible to leave.
        const bool underflow_floor = s.dse_active_ && s.retainDseWeights();
        auto scoreRow = [&](Index i) -> Real {
            const Real m = freshMerit(i);
            if (m > 0.0) {
                const Real score = m / s.devex_weights_[i];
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
            s.chargeWork(ActualWorkStats::Pricing, infeasible_rows.size());
            row_m_gen = merit_inputs_gen;
            short_live = false;
        }

        // Scan only the maintained infeasible set instead of all rows. The
        // score is scoreRow's: m / w, the same double as viol * viol / w, and
        // a row within tolerance (m == 0) scores 0 and is never taken.
        // The count is the whole set's even when the short list settles the
        // scan: work units pace the search and stay those of the full scan.
        s.work_.count(static_cast<uint64_t>(infeasible_rows.size()));  // pricing scan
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
        const bool short_usable = !s.full_scans_ && leaving_primal_tol >= kPrimalTol;
        if (!short_usable) {
            short_live = false;
        }
        if (short_live) {
            // The best row is on the list if its score reaches the cutoff,
            // and so is every row tied with it. The full scan takes the first
            // of those in the set's order.
            const std::size_t listed = short_rows.size();
            s.chargeWork(ActualWorkStats::Pricing, listed);
            s.chuzr_stats_.rows_scanned += static_cast<std::int64_t>(listed);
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
            Index leaving_pos = s.num_rows_;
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
                ++s.chuzr_stats_.short_scans;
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
            const Real* weight = s.devex_weights_.data();
            if (!list_settled) {  // not the Debug check of the list's choice
                s.chargeWork(ActualWorkStats::Pricing, infeasible_rows.size());
                ++s.chuzr_stats_.full_scans;
                s.chuzr_stats_.rows_scanned += static_cast<std::int64_t>(infeasible_rows.size());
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
            infeasible_rows.size() > static_cast<std::size_t>(s.num_rows_) / 100 &&
            static_cast<Real>(infeasible_rows.size()) > 3.0 * short_touched_rows) {
            if (short_wait > 0) {
                --short_wait;
            } else {
                const std::size_t count = infeasible_rows.size();
                const std::size_t target = std::max(kShortMinRows, count / 1000);
                const auto shortScore = [&](Index i) -> Real {
                    const Real score = row_m[static_cast<std::size_t>(i)] / s.devex_weights_[i];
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
                s.chargeWork(ActualWorkStats::Pricing, 2 * static_cast<std::uint64_t>(count));
                short_live = !short_rows.empty();
                short_max_rows = 4 * target;
                short_served = 0;
                if (short_live) {
                    short_built = true;
                    ++s.chuzr_stats_.list_builds;
                } else {
                    short_wait = 16;
                }
            }
        }
        // After an empty ratio test the same row leaves again, on the fresh
        // primals, if it is still violated: that is the recheck (#545).
        if (recheck_row >= 0) {
            rechecking = true;
            if (s.basis_[recheck_row] == recheck_var && scoreRow(recheck_row) > 0.0) {
                leaving_row = recheck_row;
            }
            recheck_row = -1;
        }
        s.lapWork(ActualWorkStats::Pricing);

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
                s.computeDuals();
                resetPrimalFeasibleProgress();

                if (flipWrongSignedNonbasics()) {
                    s.computePrimals();
                    rebuildInfeasibleSet();
                }
                continue;  // Flipping may have created primal infeasibility.
            }
            if (has_cost_perturb && s.box_phase1_pass_ && initial_cost_perturb) {
                // The box pass ends at its perturbed optimum: only its basis
                // goes on. A pass with stall shifts alone takes them off and
                // cleans up as any other.
                s.status_ = Status::Optimal;
                break;
            }
            if (has_cost_perturb) {
                // Optimal for the perturbed costs: restore the true costs.
                // The primal-feasible phase below repairs any reduced cost
                // that now has the wrong sign.
                ++s.degeneracy_stats_.cost_perturbation_removals;
                if (s.degeneracy_stats_.first_cost_perturbation_removal < 0) {
                    s.degeneracy_stats_.first_cost_perturbation_removal = s.solveIterationCount();
                }
                clearCostPerturbation();
                s.computeDuals();
                resetPrimalFeasibleProgress();
                continue;
            }

            // No cost shifts active. Check dual feasibility, to kDualTol or,
            // after the final clean-up has applied it, final_dual_tolerance.
            const Real td = entering_dual_tol;
            Index entering_p = -1;
            Real worst_rc = 0.0;
            // Charge: the primal entering scan reads every nonbasic.
            s.chargeWork(ActualWorkStats::Pricing, s.nonbasic_.size());
            Real best_entering_score = -1.0;
            for (Index k : s.nonbasic_) {
                Real rc = reducedCostForPricing(k);
                BasisStatus st = s.var_status_[k];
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

            s.lapWork(ActualWorkStats::Pricing);
            if (entering_p >= 0 && std::abs(worst_rc) <= td) {
                ++s.degeneracy_stats_.final_dual_reach_entries;
            }

            if (entering_p < 0) {
                if (s.bound_perturb_active_ || nonbasic_off_bounds) {
                    // Cleanup phase: freeze basis, restore original bounds,
                    // put the nonbasics back on them, recompute
                    // primals/duals, and re-validate.
                    clearBoundPerturbation();
                    snapNonbasicToBounds();
                    s.bound_perturb_level_ = 0;
                    s.computePrimals();
                    s.computeDuals();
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
                        ++s.degeneracy_stats_.cleanup_phases;
                        cleanup_iters_remaining =
                            std::max<Int>(1, s.options_.bound_perturbation_cleanup_iter_limit);
                        rebuildInfeasibleSet();
                        continue;
                    }

                    // Primal OK: check if dual feasibility was lost.
                    if (!nonbasicsDualFeasible()) {
                        // Shift-back: flip dual-infeasible nonbasic variables.
                        bool flipped = false;
                        for (Index k : s.nonbasic_) {
                            const Real rc = s.reduced_cost_[k];
                            const BasisStatus st = s.var_status_[k];
                            const Real lbk = base_var_lower[static_cast<std::size_t>(k)];
                            const Real ubk = base_var_upper[static_cast<std::size_t>(k)];
                            if (st == BasisStatus::AtLower && rc < -kDualTol && ubk != kInf) {
                                s.primal_[k] = ubk;
                                s.var_status_[k] = BasisStatus::AtUpper;
                                flipped = true;
                            } else if (st == BasisStatus::AtUpper && rc > kDualTol &&
                                       lbk != -kInf) {
                                s.primal_[k] = lbk;
                                s.var_status_[k] = BasisStatus::AtLower;
                                flipped = true;
                            }
                        }
                        if (flipped) {
                            s.computePrimals();
                            // Flips may introduce primal infeasibilities.
                            in_cleanup_phase = true;
                            ++s.degeneracy_stats_.cleanup_phases;
                            cleanup_iters_remaining =
                                std::max<Int>(1, s.options_.bound_perturbation_cleanup_iter_limit);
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
                    s.computeDuals();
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
                    entering_dual_tol = s.options_.final_dual_tolerance;
                    final_dual_tol_start = s.iterations_;
                    if (s.reach_cleanup_pass_) {
                        Real obj = 0.0;
                        for (Index j = 0; j < s.num_cols_; ++j) {
                            obj += s.obj_[j] * s.primal_[j];
                        }
                        reach_gain_tol = kReachGainRelTol * std::max(1.0, std::abs(obj));
                    }
                    ++s.degeneracy_stats_.final_dual_pricings;
                    if (s.degeneracy_stats_.first_final_dual_pricing < 0) {
                        s.degeneracy_stats_.first_final_dual_pricing = s.solveIterationCount();
                    }
                    guard_fired_since_duals = false;
                    s.computeDuals();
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
                        s.computePrimals();
                        if (basicsMissFinalTol()) {
                            leaving_primal_tol = s.options_.final_primal_tolerance;
                            final_primal_tol_start = s.iterations_;
                            loose_optimum = LoosePoint{
                                s.primal_, s.dual_,     s.reduced_cost_, s.var_status_,
                                s.basis_,  s.nonbasic_, s.basis_pos_,    s.nonbasic_pos_};
                            ++s.degeneracy_stats_.final_primal_pricings;
                            best_pinf_count = std::numeric_limits<Int>::max();
                            iters_since_pinf_improve = 0;
                        }
                        resetPrimalFeasibleProgress();
                        need_infeasible_rebuild = true;
                        continue;
                    }
                }
                s.status_ = Status::Optimal;
                break;
            }

            // First primal pivot of this call: widen the bounds first (#425).
            // The bound lambdas read the perturbation pointers taken at the
            // top of the loop, so price again there.
            if (s.options_.enable_primal_bound_perturbation && !outward_perturbation_applied &&
                !s.bound_perturb_active_ && !in_cleanup_phase) {
                outward_perturbation_applied = true;
                if (activateOutwardBoundPerturbation(0)) {
                    ++s.degeneracy_stats_.primal_bound_perturbation_activations;
                    bound_perturb_streak_mark =
                        stall_outward ? stall_cycle_count : degenerate_pivot_streak;
                    need_infeasible_rebuild = true;
                    continue;
                }
            }
            // A primal phase that stalls (#546): once its decaying count
            // reaches primal_stall_perturbation_pivots, the same outward
            // perturbation goes on, at most once per call; one already on
            // (#426's) stays as it is. Its escalation and removal are those
            // of #425's.
            if (s.options_.primal_stall_perturbation_pivots > 0 && !outward_perturbation_applied &&
                !s.bound_perturb_active_ && !in_cleanup_phase &&
                primal_stall_cycle_count >= s.options_.primal_stall_perturbation_pivots) {
                outward_perturbation_applied = true;
                if (activateOutwardBoundPerturbation(0)) {
                    ++s.degeneracy_stats_.primal_stall_perturbation_activations;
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
            if (s.var_status_[entering_p] == BasisStatus::AtLower) {
                delta_dir = 1.0;  // increase (rc < 0)
            } else if (s.var_status_[entering_p] == BasisStatus::AtUpper) {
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
            s.chargeWork(ActualWorkStats::RatioTest, pivot_col_pattern.size());
            if (pivot_col_norm <= kZeroTol) {
                pivot_col_norm = 1.0;
            }

            const Real min_rel_pivot = s.options_.harris_min_relative_pivot;
            const Real harris_tight = s.options_.harris_tight_tol;
            const Real harris_max = s.options_.harris_max_tol;
            const Real harris_expand = s.options_.harris_expand_factor;

            // Two-pass expanding tolerance: start tight, expand if no good
            // candidate found, capped at harris_max.
            bool harris_first_pass = true;
            for (Real harris_tol_p = harris_tight; harris_tol_p <= harris_max;
                 harris_tol_p *= harris_expand) {
                min_step = kInf;
                leaving_row_p = -1;
                best_leaving_score = 0.0;
                s.chargeWork(ActualWorkStats::RatioTest, pivot_col_nz.size());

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
                    if (s.options_.enable_adaptive_harris && rel_pivot < min_rel_pivot) {
                        ++s.adaptive_harris_stats_.rejected_pivots;
                        continue;
                    }

                    Index bvar = s.basis_[i];
                    Real lb = s.varLower(bvar);
                    Real ub = s.varUpper(bvar);
                    Real xval = s.primal_[bvar];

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

                if (leaving_row_p >= 0 || !s.options_.enable_adaptive_harris) {
                    // A leaving row found only after expanding past the tight
                    // tolerance signals a numerically marginal pivot (#159
                    // expansion-frequency tracking).
                    if (leaving_row_p >= 0 && !harris_first_pass) {
                        ++s.adaptive_harris_stats_.primal_expansion_pivots;
                    }
                    break;
                }
                harris_first_pass = false;
            }

            // Check entering variable's opposite bound.
            Real entering_bound_step = kInf;
            if (delta_dir > 0 && s.varUpper(entering_p) != kInf) {
                entering_bound_step = s.varUpper(entering_p) - s.primal_[entering_p];
            } else if (delta_dir < 0 && s.varLower(entering_p) != -kInf) {
                entering_bound_step = s.primal_[entering_p] - s.varLower(entering_p);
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
                    s.lapWork(ActualWorkStats::RatioTest);
                    s.chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
                    btran_work.clear();
                    btran_work.set(i, 1.0);
                    s.lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
                    s.lapWork(ActualWorkStats::RowSolve);
                    buildPivotRowAlphaFromWork();
                    // Charge: the row's support, walked (at most) once.
                    s.chargeWork(ActualWorkStats::RatioTest, pivot_row_alpha.touched().size());
                    const Real min_entry = std::max(abs_f, kPivotTol);
                    for (Index k : pivot_row_alpha.touched()) {
                        if (k == entering_p || s.nonbasic_pos_[k] < 0) {
                            continue;
                        }
                        // x_B[i] moves by -alpha_ik per unit of x_k, and by
                        // -f per unit of the entering step it overshoots on.
                        const Real a = pivot_row_alpha[k];
                        if (std::abs(a) < min_entry) {
                            continue;
                        }
                        const BasisStatus st = s.var_status_[k];
                        if (st == BasisStatus::Free || (st == BasisStatus::AtLower && a * f < 0) ||
                            (st == BasisStatus::AtUpper && a * f > 0)) {
                            return true;
                        }
                    }
                    return false;
                };
                s.chargeWork(ActualWorkStats::RatioTest, pivot_col_nz.size());
                Real repair_step = kInf;
                Index repair_row = -1;
                Real overshot_step = kInf;
                // Entries below kRepairPivotTol (> kZeroTol) are skipped, so
                // pivot_col_nz gives what a scan of all rows gives.
                for (Index i : pivot_col_nz) {
                    const Real f = pivot_col[i] * delta_dir;
                    const Real abs_f = std::abs(f);
                    const bool skipped =
                        abs_f < kPivotTol || (s.options_.enable_adaptive_harris &&
                                              abs_f / pivot_col_norm < min_rel_pivot);
                    if (!skipped || abs_f < kRepairPivotTol) {
                        continue;
                    }
                    const Index bvar = s.basis_[i];
                    const Real bound = f > 0 ? s.varLower(bvar) : s.varUpper(bvar);
                    if (!std::isfinite(bound)) {
                        continue;
                    }
                    const Real step_i = std::max<Real>((s.primal_[bvar] - bound) / f, 0.0);
                    if (step_i > kRepairMaxStep || step_i >= repair_step ||
                        (limit != kInf && abs_f * (limit - step_i) <= kPrimalTol)) {
                        continue;
                    }
                    if (s.repair_overshoot_enabled_ && limit <= kRepairMaxStep &&
                        abs_f < kRepairRelPivotTol * pivot_col_norm && rowCanRepair(i, f, abs_f)) {
                        overshot_step = std::min(overshot_step, step_i);
                        continue;
                    }
                    repair_step = step_i;
                    repair_row = i;
                }
                // Once per pivot that carries a row past its bound.
                if (overshot_step < repair_step) {
                    ++s.adaptive_harris_stats_.overshot_repairs;
                    s.repair_overshot_ = true;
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
                Real ray_gain = s.varCost(entering_p);
                Real ray_mag = std::abs(ray_gain);
                for (Index i = 0; i < s.num_rows_; ++i) {
                    const Real t = s.varCost(s.basis_[i]) * pivot_col[i];
                    ray_gain -= t;
                    ray_mag += std::abs(t);
                }
                ray_gain *= delta_dir;
                s.lapWork(ActualWorkStats::RatioTest);
                if (ray_gain >= -kRayGainRelTol * ray_mag) {
                    if (s.lu_.numUpdates() > 0 &&
                        guard_priced[static_cast<std::size_t>(entering_p)] < 0) {
                        if (!factorBasis(&RefactorStats::ray_guard)) {
                            break;
                        }
                        s.computePrimals();
                        s.computeDuals();
                        initDseWeights();
                    } else {
                        guard_priced[static_cast<std::size_t>(entering_p)] = basis_epoch;
                        guard_fired_since_duals = true;
                    }
                    rebuildInfeasibleSet();
                    ++s.degeneracy_stats_.retry_iterations;
                    ++s.iterations_;
                    continue;
                }
                s.status_ = Status::Unbounded;
                s.storePrimalRay(pivot_col, entering_p, delta_dir);
                break;
            }

            s.lapWork(ActualWorkStats::RatioTest);
            Real step = std::min(min_step, entering_bound_step);
            if (step < 0) {
                step = 0;
            }
            Real delta_entering = delta_dir * step;
            const bool primal_step_degenerate =
                std::abs(step) <= s.options_.adaptive_refactor_degenerate_pivot_tol;

            // Update primals. The column is exactly zero off its FTRAN
            // pattern (ftranSparse's contract), so the pattern is enough.
            // The row-indexed copy is written beside primal_ (#564).
            {
                Real* rx = liveRowX();
                s.chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_pattern.size());
                for (Index i : pivot_col_pattern) {
                    const Real v = rx[i] - pivot_col[i] * delta_entering;
                    rx[i] = v;
                    s.primal_[s.basis_[i]] = v;
                }
                // Its tiny entries are not reclassified: the set's merits
                // are refreshed at the next CHUZR (#561).
                ++merit_inputs_gen;
            }
            s.primal_[entering_p] += delta_entering;

            if (entering_bound_step <= min_step) {
                // Entering variable hits its opposite bound. No basis change.
                if (delta_dir > 0) {
                    s.primal_[entering_p] = s.varUpper(entering_p);
                    s.var_status_[entering_p] = BasisStatus::AtUpper;
                } else {
                    s.primal_[entering_p] = s.varLower(entering_p);
                    s.var_status_[entering_p] = BasisStatus::AtLower;
                }
                // Incrementally update infeasible rows affected by this pivot.
                // Iterate only the sparse nonzero indices (built after FTRAN).
                updateRowsInfeasibility(pivot_col_nz);
                s.lapWork(ActualWorkStats::PrimalUpdate);
                ++s.degeneracy_stats_.primal_pivots;
                if (primal_step_degenerate) {
                    ++degenerate_pivot_streak;
                    ++s.degeneracy_stats_.primal_degenerate_pivots;
                    s.degeneracy_stats_.max_degenerate_streak = std::max(
                        s.degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
                } else {
                    degenerate_pivot_streak = 0;
                }
                countPrimalStallPivot(primal_step_degenerate);
                saturatingIncrement(primal_feasible_pivots_since_refactor);
                ++s.iterations_;
                continue;
            }

            // Basis swap: entering enters, leaving exits.
            Index leaving_var_p = s.basis_[leaving_row_p];
            Real pivot_elem = pivot_col[leaving_row_p];

            // Guard against numerically degenerate pivot. Ratio test filters
            // |alpha| < kPivotTol, but values can drift after LU updates between
            // selection and use. Refactorize and retry on degeneracy.
            if (std::abs(pivot_elem) < (repair_pivot_p ? kRepairPivotTol : kPivotTol)) {
                if (!factorBasis(&RefactorStats::pivot_rejected)) {
                    break;
                }
                s.computePrimals();
                s.computeDuals();
                initDseWeights();
                degenerate_pivot_streak = 0;
                resetPrimalFeasibleProgress();
                primal_feasible_pivots_since_refactor = 0;
                rebuildInfeasibleSet();
                continue;
            }

            // BTRAN for dual update.
            s.lapWork(ActualWorkStats::PrimalUpdate);
            s.chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
            btran_work.clear();
            btran_work.set(leaving_row_p, 1.0);
            s.lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
            s.lapWork(ActualWorkStats::RowSolve);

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
                    if (primal_devex_ref[static_cast<std::size_t>(s.basis_[i])] != 0) {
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
            Real theta_d_p = s.reduced_cost_[entering_p] / pivot_elem;
            // Charge: the row's support for the reduced costs (and primal
            // Devex weights); the exact Devex weight above reads the column's
            // entries. updateRowDuals charges y's.
            s.chargeWork(
                ActualWorkStats::DualUpdate,
                pivot_row_alpha.touched().size() + (use_primal_devex ? pivot_col_nz.size() : 0));
            for (Index k : pivot_row_alpha.touched()) {
                if (k == entering_p || s.nonbasic_pos_[k] < 0) {
                    continue;
                }
                const Real a = pivot_row_alpha[k];
                if (std::abs(a) > kZeroTol) {
                    s.reduced_cost_[k] -= theta_d_p * a;
                    if (use_primal_devex) {
                        const Real ratio = a / pivot_elem;
                        Real& wk = primal_devex_w[static_cast<std::size_t>(k)];
                        wk = std::max(wk, ratio * ratio * devex_wq);
                    }
                }
            }
            s.reduced_cost_[entering_p] = 0.0;
            s.reduced_cost_[leaving_var_p] = -theta_d_p;
            // The leaving variable takes w_q / alpha_rq^2, at least 1.
            if (use_primal_devex) {
                primal_devex_w[static_cast<std::size_t>(leaving_var_p)] =
                    std::max(devex_wq / (pivot_elem * pivot_elem), 1.0);
            }

            // Update duals.
            updateRowDuals(theta_d_p);

            // Determine leaving variable status.
            Real leaving_lb = s.varLower(leaving_var_p);
            Real leaving_ub = s.varUpper(leaving_var_p);
            BasisStatus leaving_st;
            if (leaving_lb != -kInf && leaving_ub != kInf &&
                std::abs(leaving_lb - leaving_ub) < kZeroTol) {
                leaving_st = BasisStatus::Fixed;
            } else if (pivot_col[leaving_row_p] * delta_dir > 0) {
                // x_B decreased -> hit lower bound.
                s.primal_[leaving_var_p] = leaving_lb;
                leaving_st = BasisStatus::AtLower;
            } else {
                s.primal_[leaving_var_p] = leaving_ub;
                leaving_st = BasisStatus::AtUpper;
            }

            // Swap basis.
            ++basis_epoch;
            s.basis_[leaving_row_p] = entering_p;
            refreshRowBounds(leaving_row_p);
            refreshRowX(leaving_row_p);
            s.dse_weights_valid_ = false;
            if (s.dseRowsTracked()) {
                // Only the rows in the column's support change; the pivot
                // row's BTRAN gives its new weight.
                Real norm_sq = 0.0;
                for (const Index i : btran_work.touched()) {
                    norm_sq += btran_work[i] * btran_work[i];
                }
                for (const Index i : pivot_col_pattern) {
                    if (pivot_col[i] != 0.0) {
                        s.dse_row_exact_[i] = 0;
                    }
                }
                const Real weight = norm_sq / (pivot_elem * pivot_elem);
                if (std::isfinite(weight)) {
                    s.devex_weights_[leaving_row_p] = std::max(kDualTol, weight);
                    s.dse_row_exact_[leaving_row_p] = 1;
                }
                s.chargeWork(ActualWorkStats::WeightUpdate,
                             btran_work.touched().size() + pivot_col_pattern.size());
            }
            s.basis_pos_[entering_p] = leaving_row_p;
            repair_rejected_row = -1;
            s.basis_pos_[leaving_var_p] = -1;
            s.var_status_[entering_p] = BasisStatus::Basic;
            s.var_status_[leaving_var_p] = leaving_st;

            Index nb_pos = s.nonbasic_pos_[entering_p];
            if (nb_pos >= 0) {
                s.nonbasic_[nb_pos] = leaving_var_p;
                s.nonbasic_pos_[leaving_var_p] = nb_pos;
                s.nonbasic_pos_[entering_p] = -1;
                pivotNonbasicRows(entering_p, leaving_var_p);
            }

            s.lapWork(ActualWorkStats::DualUpdate);
            // Reuse transformed pivot column and avoid a second FTRAN in LU update.
            s.lu_.updateFromFtranColumn(
                leaving_row_p,
                std::span<const Real>(pivot_col.data(), static_cast<std::size_t>(s.num_rows_)),
                pivot_col_pattern, SparseLU::Spike::Keep);
            s.lapWork(ActualWorkStats::LuUpdate);

            ++s.degeneracy_stats_.primal_pivots;
            ++s.iterations_;
            if (primal_step_degenerate) {
                ++degenerate_pivot_streak;
                ++s.degeneracy_stats_.primal_degenerate_pivots;
                s.degeneracy_stats_.max_degenerate_streak =
                    std::max(s.degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
            } else {
                degenerate_pivot_streak = 0;
            }
            countPrimalStallPivot(primal_step_degenerate);
            saturatingIncrement(primal_feasible_pivots_since_refactor);

            const SparseLU::RefactorReason lu_reason = s.lu_.refactorReason();
            bool should_refactorize = lu_reason != SparseLU::RefactorReason::None;
            const bool primal_progress_stalled =
                !primal_progress_gate_enabled ||
                primal_feasible_dual_stall_pivots >= primal_feasible_progress_window;
            const bool primal_cooldown_elapsed =
                primal_feasible_pivots_since_refactor >= primal_feasible_refactor_cooldown;
            if (!should_refactorize && s.options_.enable_adaptive_refactorization &&
                degenerate_pivot_streak >= primal_feasible_stall_pivots &&
                s.lu_.numUpdates() >= primal_feasible_min_updates && primal_progress_stalled &&
                primal_cooldown_elapsed) {
                should_refactorize = true;
            }

            if (should_refactorize) {
                if (!factorBasis(refactorTrigger(lu_reason))) {
                    break;
                }
                s.computePrimals();
                s.computeDuals();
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
                s.lapWork(ActualWorkStats::PrimalUpdate);
            }

            continue;
        }

        if (cutoff_on && cutoffProved()) {
            s.status_ = Status::ObjectiveCutoff;
            break;
        }

        Index leaving_var = s.basis_[leaving_row];
        Real leaving_val = s.primal_[leaving_var];
        Real leaving_lb = lowerBoundFast(leaving_var);
        Real leaving_ub = upperBoundFast(leaving_var);

        // Direction: +1 if below lower bound, -1 if above upper bound.
        Real sigma = (leaving_val < leaving_lb) ? 1.0 : -1.0;

        // ---- BTRAN: Compute pivot row representation ----
        // y = B^{-T} * e_{leaving_row}
        // Under DSE btran_work last held the weight update's v, often dense.
        // Charge: the clear.
        if (btran_work.touched().size() * 8 > static_cast<std::size_t>(s.num_rows_)) {
            s.chargeWork(ActualWorkStats::RowSolve, static_cast<std::uint64_t>(s.num_rows_));
            btran_work.clearDense();
        } else {
            s.chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
            btran_work.clear();
        }
        btran_work.set(leaving_row, 1.0);
        s.lu_.btranSparse(btran_work.dense(), btran_work.touchedMut());
        // The leaving row's exact DSE weight comes free with its BTRAN. It
        // stays right for the current basis whether or not this pivot is
        // taken, and the weight update below reads it (HiGHS's chooseRow).
        const bool highs_dse_switch =
            s.dse_active_ && s.options_.pricing == PricingStrategy::Auto &&
            s.options_.dse_fallback_rule == DseFallbackRule::HiGHS && !s.dse_stall_switched_;
        if (s.dse_active_ && (s.options_.dse_exact_pivot_weight || highs_dse_switch)) {
            Real exact_weight = 0.0;
            for (Index i : btran_work.touched()) {
                exact_weight += btran_work[i] * btran_work[i];
            }
            if (std::isfinite(exact_weight)) {
                const Real computed_weight = std::max(kDualTol, exact_weight);
                if (highs_dse_switch) {
                    // HiGHS's assessDSEWeightError: running averages of the
                    // log error, low and high apart.
                    const Real updated_weight = s.devex_weights_[leaving_row];
                    auto& sw = s.highs_dse_switch_;
                    if (updated_weight < computed_weight) {
                        sw.avg_log_low_error = 0.99 * sw.avg_log_low_error +
                                               0.01 * std::log(computed_weight / updated_weight);
                    } else {
                        sw.avg_log_high_error = 0.99 * sw.avg_log_high_error +
                                                0.01 * std::log(updated_weight / computed_weight);
                    }
                }
                if (s.options_.dse_exact_pivot_weight) {
                    s.devex_weights_[leaving_row] = computed_weight;
                    if (short_live) {
                        // The pivot may yet be rejected, the weight kept.
                        noteShortRows({&leaving_row, 1});
                    }
                    if (s.dseRowsTracked()) {
                        s.dse_row_exact_[leaving_row] = 1;  // and after the pivot
                    }
                }
            }
            // Charge: the exact weight's squares.
            s.chargeWork(ActualWorkStats::RowSolve, btran_work.touched().size());
        }
        s.lapWork(ActualWorkStats::RowSolve);

        // Compute alpha_j = rho^T * a_j for all nonbasic j.
        // Row-wise: alpha = rho^T * A, then alpha_{n+i} = -rho[i] for slacks.
        // This is much faster than column-wise when rho is sparse.
        buildPivotRowAlphaFromWork();

        // ---- CHUZC: Dual ratio test with BFRT (Bound Flipping) ----
        Index entering_var = -1;

        bool has_flips = false;
        bfrt_flipped.clear();
        bfrt_flip_delta.clear();
        Real target = (sigma > 0.0) ? leaving_lb : leaving_ub;

        bool adaptive_bfrt_gate = true;
        if (s.options_.adaptiveBfrtEnabled()) {
            const bool high_primal_infeasibility =
                current_pinf_count > s.options_.adaptive_bfrt_max_pinf;
            const bool stalled_pinf_progress =
                s.options_.adaptive_bfrt_progress_window > 0 &&
                iters_since_pinf_improve >= s.options_.adaptive_bfrt_progress_window;
            adaptive_bfrt_gate = high_primal_infeasibility || stalled_pinf_progress;
        }
        const bool bfrt_enabled = s.options_.bfrtEnabled() || auto_bfrt_wide;
        const bool need_bfrt_gap_scan = bfrt_enabled && adaptive_bfrt_gate;

        Index nnb = static_cast<Index>(s.nonbasic_.size());

        // The candidates are collected as HiGHS's choosePossible does (#586):
        // each one's dual slack and |alpha| are computed as it is, with what
        // the stages below need from all of them (the Harris bound,
        // finiteness, a dual infeasibility past Td). The scan goes block by
        // block, branch-free where no candidate of the block lowers the Harris
        // bound (see scanRatioBlock), and stores only the candidates the
        // prefilter's first pass can take; when that pass is not enough, it
        // collects them all (#838). The sparse scan counts the nonbasic row
        // entries above kZeroTol, the reduced-cost update's charge, and packs
        // them for it when it is likely to run.
        RatioScan fused;
        static thread_local std::vector<Index> rc_upd_var;
        static thread_local std::vector<Real> rc_upd_alpha;
        Index rc_upd_count = -1;  // -1: not counted
        bool rc_upd_packed = false;
        const Real* fused_rc =
            use_dual_perturbation ? pricing_reduced_cost.data() : s.reduced_cost_.data();
        const Real* fused_norms = col_norms.data();
        const BasisStatus* fused_status = s.var_status_.data();
        // The fused scan's candidates, with a block to spare.
        static thread_local std::vector<BfrtCand> fused_cands;
        if (fused_cands.size() < static_cast<std::size_t>(nnb + kRatioScanBlock)) {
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
        const Index num_vars = s.numVars();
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
            const Index* nb = s.nonbasic_.data();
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
                                     .check_rel_pivot = s.options_.enable_adaptive_harris,
                                     .min_rel_pivot = s.options_.harris_min_relative_pivot,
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
        const bool fused_keep_all =
            s.full_scans_ || prefilter_widened || pivotTabooApplies(leaving_row);
        fused = collectFused(fused_keep_all);
        s.adaptive_harris_stats_.rejected_pivots += fused.rejected;

        // Taboo columns leave the ordinary candidates only: the repair scan
        // below still admits them, as a repair pivot rejected on fresh
        // factors is held off by repair_rejected_row instead.
        if (pivotTabooApplies(leaving_row)) {
            const auto taboo = [&](const BfrtCand& c) { return isPivotTaboo(c.var); };
            BfrtCand* const end = std::remove_if(fused_out, fused_out + fused.stored, taboo);
            fused.stored = fused.count = static_cast<Index>(end - fused_out);
        }
        // The scan may have stored only some of the candidates.
        Index num_cands = fused.count;

        // An empty ratio test proves infeasibility only if the entries it
        // skipped as too small (below kPivotTol, or rejected for relative
        // size) cannot repair the row either. A free column with alpha 1e-8
        // can close any violation; dropping it reported a feasible LP
        // Infeasible (#237). Admit the skipped entries when, moved over their
        // whole ranges, they could reach the violated bound.
        bool repair_pivot = false;
        static thread_local std::vector<BfrtCand> repair_cands;
        repair_cands.clear();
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
                const Index k = s.nonbasic_[pos];
                const Real alpha = pivot_row_alpha[k];
                const BasisStatus st = s.var_status_[k];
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
                repair_cands.push_back({0.0, 0.0, range, k});
            }
            // The row needs to come back only to within kPrimalTol. On a
            // feasible set of one point the full repair equals the violation,
            // and comparing them exactly let rounding decide (#243).
            if (repair < violation - kPrimalTol) {
                repair_cands.clear();
            }
            num_cands = static_cast<Index>(repair_cands.size());
            repair_pivot = num_cands > 0;
        }

        // Charged before the exits below, so an empty test is too. The scan
        // computes each candidate as it collects it; for a repair the slack,
        // Harris, sign and finiteness checks below are passes of their own, at
        // most five reads a candidate (the sign and finiteness ones stop
        // early).
        s.chargeWork(
            ActualWorkStats::RatioTest,
            ratio_visited + (repair_pivot ? 5 : 1) * static_cast<std::uint64_t>(num_cands));
        ratio_visited = 0;
        s.lapWork(ActualWorkStats::RatioTest);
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
                s.storeDualRay(btran_work.dense(), sigma);
                const bool tight = leaving_primal_tol < kPrimalTol;
                if (!loose_optimum || (s.dualRayMeetsContract() &&
                                       s.dualRayProves(deadline, /*contract_d=*/!tight))) {
                    s.status_ = Status::Infeasible;
                    break;
                }
                s.dual_ray_.clear();
                if (tight) {
                    leaving_primal_tol = kPrimalTol;
                    need_infeasible_rebuild = true;
                    ++s.degeneracy_stats_.final_primal_given_up;
                    continue;
                }
                // The phase may have perturbed the bounds; the optimum held
                // the true ones.
                clearBoundPerturbation();
                s.primal_ = std::move(loose_optimum->primal);
                s.dual_ = std::move(loose_optimum->dual);
                s.reduced_cost_ = std::move(loose_optimum->reduced_cost);
                s.var_status_ = std::move(loose_optimum->var_status);
                s.basis_ = std::move(loose_optimum->basis);
                s.nonbasic_ = std::move(loose_optimum->nonbasic);
                s.basis_pos_ = std::move(loose_optimum->basis_pos);
                s.nonbasic_pos_ = std::move(loose_optimum->nonbasic_pos);
                ++basis_epoch;
                // The updates did not make this basis: no backtrack from it.
                backtrack.saved = false;
                // A basis that factored before: were it to come back singular,
                // the slack basis put in its place would be no optimum.
                const Int singular =
                    s.refactor_stats_.singular_recovery + s.refactor_stats_.singular_backtrack;
                if (!factorBasis(&RefactorStats::empty_ratio_test)) {
                    break;
                }
                if (s.refactor_stats_.singular_recovery + s.refactor_stats_.singular_backtrack !=
                    singular) {
                    s.status_ = Status::Error;
                    break;
                }
                // The weights are those of the basis left behind.
                s.dse_weights_valid_ = false;
                s.dse_row_exact_.clear();
                initDseWeights();
                ++s.degeneracy_stats_.final_primal_restored;
                s.status_ = Status::Optimal;
                break;
            }

            if (!factorBasis(&RefactorStats::empty_ratio_test)) {
                break;
            }
            s.computePrimals();
            s.computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            recheck_row = leaving_row;
            recheck_var = s.basis_[leaving_row];
            ++s.degeneracy_stats_.retry_iterations;
            ++s.iterations_;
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
        // The scan did not compute the repair candidates.
        BfrtCand* const cands = repair_pivot ? repair_cands.data() : fused_out;
        if (repair_pivot) {
            for (BfrtCand& c : repair_cands) {
                const BasisStatus st = s.var_status_[c.var];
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
            (repair_pivot ? std::ranges::any_of(repair_cands,
                                                [td = kDualTol](const BfrtCand& c) {
                                                    return c.tight < -td && std::isfinite(c.tight);
                                                })
                          : fused.dual_infeasible)) {
            dual_repair_pass = loop_pass;
            bool shifted = false;
            const bool flipped = correctDualInfeasibilities(&shifted);
            if (flipped || shifted) {
                if (flipped) {
                    s.computePrimals();
                }
                if (shifted) {
                    s.computeDuals();  // a logical's shift moves y
                }
                rebuildInfeasibleSet();
                continue;
            }
        }
        Real harris_theta = repair_pivot ? kInf : fused.harris;
        if (repair_pivot) {
            for (const auto& c : repair_cands) {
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
            (repair_pivot ? std::ranges::all_of(repair_cands,
                                                [](const BfrtCand& c) {
                                                    return std::isfinite(c.tight) &&
                                                           std::isfinite(c.value);
                                                })
                          : fused.finite);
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
            bool short_list = !repair_pivot && !fused_keep_all;
            for (;;) {
                // Charge: every candidate left, stored or not.
                ratio_visited += static_cast<std::uint64_t>(num_cands - work_count);
                const Index stored = repair_pivot ? num_cands : fused.stored;
                for (Index i = work_count; i < stored; ++i) {
                    auto& c = cands[i];
                    if (c.value * select_theta >= c.tight) {
                        if (!repair_pivot) {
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
                    ++s.adaptive_harris_stats_.candidate_rescans;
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
        s.chargeWork(ActualWorkStats::RatioTest, ratio_visited);
        if (!groups_ok) {
            s.lapWork(ActualWorkStats::RatioTest);
            // HiGHS rebuilds when no group forms; refactorize and choose again.
            // The same row failing again on the next pass fails on the values
            // that rebuild computed, and another would compute them again:
            // stop rather than retry to the iteration limit (#676).
            if (no_group_pass == loop_pass - 1 && no_group_row == leaving_row) {
                s.status_ = Status::Error;
                break;
            }
            no_group_pass = loop_pass;
            no_group_row = leaving_row;
            if (!factorBasis(&RefactorStats::no_bfrt_group)) {
                break;
            }
            s.computePrimals();
            s.computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            ++s.degeneracy_stats_.retry_iterations;
            ++s.iterations_;
            continue;
        }
        // Charge: stage 4's max pass over the groups, and its walk back with
        // the flips, which between them read each grouped candidate at most
        // once.
        s.chargeWork(ActualWorkStats::RatioTest, 2 * static_cast<std::uint64_t>(work_count));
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
                const Real old_value = s.primal_[k];
                if (s.var_status_[k] == BasisStatus::AtLower) {
                    s.primal_[k] = upperBoundFast(k);
                    s.var_status_[k] = BasisStatus::AtUpper;
                } else if (s.var_status_[k] == BasisStatus::AtUpper) {
                    s.primal_[k] = lowerBoundFast(k);
                    s.var_status_[k] = BasisStatus::AtLower;
                } else {
                    continue;  // a free column has no bound to flip to
                }
                has_flips = true;
                bfrt_flipped.push_back(k);
                bfrt_flip_delta.push_back(s.primal_[k] - old_value);
                ++flip_count;
            }
        }
        // Track high-flip iterations for early refactorization.
        if (s.options_.enable_adaptive_harris &&
            flip_count >= s.options_.bfrt_high_flip_refactor_threshold) {
            ++s.bfrt_high_flip_iters_;
        } else {
            s.bfrt_high_flip_iters_ = 0;
        }

        Real alpha_entering = pivot_row_alpha[entering_var];
        s.lapWork(ActualWorkStats::RatioTest);

        // ---- FTRAN: Compute pivot column ----
        // aq = B^{-1} * a_entering (use matrix_ directly, not augmented_)
        ftranPivotColumn(entering_var);

        // Build sparse nonzero index list for incremental infeasibility updates.
        pivot_col_nz.clear();
        pivot_col_support.clear();
        pivot_col_tiny.clear();
        s.chargeWork(ActualWorkStats::ColumnSolve, pivot_col_pattern.size());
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
            if (repair_pivot && s.lu_.numUpdates() == 0) {
                repair_rejected_row = leaving_row;
            }
            if (!repair_pivot && s.lu_.numUpdates() == 0) {
                if (!pivotTabooApplies(leaving_row)) {
                    pivot_taboo_row = leaving_row;
                    pivot_taboo_leaving = s.basis_[leaving_row];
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
            s.computePrimals();
            s.computeDuals();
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
        if (s.lu_.numUpdates() > 0 &&
            std::abs(pivot_element - alpha_entering) >
                kAlphaTroubleTol * std::min(std::abs(pivot_element), std::abs(alpha_entering))) {
            undoBoundFlips();
            if (!factorBasis(&RefactorStats::pivot_mismatch)) {
                break;
            }
            s.computePrimals();
            s.computeDuals();
            initDseWeights();
            rebuildInfeasibleSet();
            degenerate_pivot_streak = 0;
            continue;
        }
        // The pivot stands, so the basis changes and a rejected repair may
        // be retried.
        repair_rejected_row = -1;
        s.lapWork(ActualWorkStats::ColumnSolve);

        // The flips move x_B by -B^{-1} sum_j a_j delta_j on the factors of
        // the basis they were chosen on, and the primal step below is then
        // taken from the leaving row's moved value, as HiGHS's updateFlip
        // before updatePrimal (Koberstein 2005, alg. 7, step 14).
        flip_pattern.clear();
        if (has_flips) {
            ++s.adaptive_harris_stats_.bfrt_flip_iterations;
        }
        if (has_flips && s.options_.bfrt_sparse_flip_update) {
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
                if (k < s.num_cols_) {
                    const auto cv = s.matrix_.col(k);
                    for (Index p = 0; p < cv.size(); ++p) {
                        addFlipEntry(cv.indices[p], cv.values[p] * delta);
                    }
                } else {
                    addFlipEntry(k - s.num_cols_, -delta);
                }
            }
            for (Index i : flip_pattern) {
                flip_mark[static_cast<std::size_t>(i)] = 0;
            }
            // Charge: the flipped columns' entries, and the pattern before and
            // after the FTRAN.
            if (s.actual_work_open_) {
                std::uint64_t visited = flip_pattern.size() + bfrt_flipped.size();
                for (const Index k : bfrt_flipped) {
                    visited +=
                        k < s.num_cols_ ? static_cast<std::uint64_t>(s.matrix_.col(k).size()) : 0;
                }
                s.chargeWork(ActualWorkStats::FlipUpdate, visited);
            }
            s.lu_.ftranSparse(flip_col, flip_pattern);
            Real* rx = liveRowX();
            s.chargeWork(ActualWorkStats::FlipUpdate, flip_pattern.size());
            for (Index i : flip_pattern) {
                const auto ui = static_cast<std::size_t>(i);
                const Real v = rx[ui] - flip_col[ui];
                rx[ui] = v;
                s.primal_[s.basis_[i]] = v;
                flip_col[ui] = 0.0;
            }
            leaving_val = s.primal_[leaving_var];
        }
        s.lapWork(ActualWorkStats::FlipUpdate);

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
            s.chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_support.size());
            for (Index i : pivot_col_support) {
                if (i != leaving_row) {
                    const Real v = rx[i] - theta_p * pivot_col[i];
                    rx[i] = v;
                    s.primal_[s.basis_[i]] = v;
                }
            }
        }
        s.primal_[leaving_var] = target;  // leaving goes to its bound

        // Entering variable primal: x_entering changes by theta_p.
        Real old_entering_val = s.primal_[entering_var];
        s.primal_[entering_var] = old_entering_val + theta_p;

        // If BFRT flipped variables, recompute primals after the basis swap.

        s.lapWork(ActualWorkStats::PrimalUpdate);
        if (cutoff_on) {
            // The objective moves by the entering step and the flips, each at
            // its reduced cost before the pivot.
            Real gain = s.reduced_cost_[entering_var] * theta_p;
            for (std::size_t f = 0; f < bfrt_flipped.size(); ++f) {
                gain += s.reduced_cost_[bfrt_flipped[f]] * bfrt_flip_delta[f];
            }
            cutoff_check.estimate += gain;
        }
        // Update reduced costs.
        Real theta_d = s.reduced_cost_[entering_var] / alpha_entering;
        if (zero_dual_step) {
            // A wrong-signed (within Harris) reduced cost steps zero; shift
            // the entering cost so the reduced cost it leaves is zero, as
            // HiGHS's shiftCost. A logical's shift goes through its row, as
            // in correctDualInfeasibilities: that moves its reduced cost
            // alone, so the other reduced costs stay those of the new basis.
            theta_d = 0.0;
            const Real delta = -s.reduced_cost_[entering_var];
            if (entering_var < s.num_cols_) {
                addCostShift(entering_var, delta);
            } else {
                const auto rv = s.matrix_.row(entering_var - s.num_cols_);
                for (Index p = 0; p < rv.size(); ++p) {
                    addCostShift(rv.indices[p], delta * rv.values[p]);
                }
            }
            if (delta != 0.0) {
                ++s.degeneracy_stats_.zero_step_cost_shifts;
            }
        }
        if (std::abs(theta_d) <= kDualZeroStepTol) {
            ++s.degeneracy_stats_.dual_zero_steps;
            ++dual_zero_step_streak;
            ++stall_cost_streak;
            s.degeneracy_stats_.max_dual_zero_step_streak =
                std::max(s.degeneracy_stats_.max_dual_zero_step_streak, dual_zero_step_streak);
        } else {
            dual_zero_step_streak = 0;
            stall_cost_streak = 0;
        }
        // Only the row-price support can have alpha_k != 0, so walking it
        // instead of every nonbasic gives the same reduced costs (each k is
        // updated on its own) at O(support) rather than O(n) (#281). A zero
        // step changes none (#838).
        // Charge: after the sparse scan the nonbasic entries it counted,
        // else the row's support, whichever loop below runs, if any: the
        // charges from before #838, so work limits fall where they did.
        // updateRowDuals charges y's.
        s.chargeWork(ActualWorkStats::DualUpdate, rc_upd_count >= 0
                                                      ? static_cast<std::uint64_t>(rc_upd_count)
                                                      : pivot_row_alpha.touched().size());
        last_dual_step_zero = theta_d == 0.0;
        if (last_dual_step_zero) {
            // Nothing to update.
        } else if (rc_upd_packed) {
            // The same entries, packed by the collection; the entering
            // column's is among them and is overwritten just below.
            for (Index i = 0; i < rc_upd_count; ++i) {
                s.reduced_cost_[rc_upd_var[static_cast<std::size_t>(i)]] -=
                    theta_d * rc_upd_alpha[static_cast<std::size_t>(i)];
            }
        } else if (!use_sparse_candidate_scan &&
                   static_cast<Index>(pivot_row_alpha.touched().size()) >= s.numVars() / 8) {
            // A dense row: every variable in order, which vectorizes, instead
            // of the support in the row price's. Dense for the nonbasics alone
            // is not enough where the basics are many times more.
            subtractRowStep(s.reduced_cost_.data(), pivot_row_alpha.data(),
                            pivot_row_nonbasic_only ? nullptr : s.nonbasic_pos_.data(), theta_d,
                            kZeroTol, s.numVars());
        } else {
            for (Index k : pivot_row_alpha.touched()) {
                if (k == entering_var || s.nonbasic_pos_[k] < 0) {
                    continue;
                }
                Real alpha_k = pivot_row_alpha[k];
                if (std::abs(alpha_k) > kZeroTol) {
                    s.reduced_cost_[k] -= theta_d * alpha_k;
                }
            }
        }
        s.reduced_cost_[entering_var] = 0.0;  // entering becomes basic

        // Update dual values.
        updateRowDuals(theta_d);  // btran_work still holds btran result

        // Reduced cost of leaving var (now nonbasic).
        // The leaving var was basic (rc=0). Its column through B^{-1} gives e_r.
        // So alpha_leaving_self = rho^T * a_leaving = 1.
        // rc_leaving_new = 0 - theta_d * 1 = -theta_d.
        s.reduced_cost_[leaving_var] = -theta_d;

        // ---- Swap basis ----
        // Entering goes into basis at leaving_row position.
        // Leaving goes nonbasic.
        ++basis_epoch;
        s.basis_[leaving_row] = entering_var;
        refreshRowBounds(leaving_row);
        refreshRowX(leaving_row);
        s.basis_pos_[entering_var] = leaving_row;
        s.basis_pos_[leaving_var] = -1;

        s.var_status_[entering_var] = BasisStatus::Basic;

        // Set leaving variable status based on which bound it moved to.
        if (sigma > 0.0) {
            // Moved to lower bound.
            Real lb = s.varLower(leaving_var);
            Real ub = s.varUpper(leaving_var);
            if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                s.var_status_[leaving_var] = BasisStatus::Fixed;
            } else {
                s.var_status_[leaving_var] = BasisStatus::AtLower;
            }
        } else {
            Real lb = s.varLower(leaving_var);
            Real ub = s.varUpper(leaving_var);
            if (lb != -kInf && ub != kInf && std::abs(lb - ub) < kZeroTol) {
                s.var_status_[leaving_var] = BasisStatus::Fixed;
            } else {
                s.var_status_[leaving_var] = BasisStatus::AtUpper;
            }
        }
        if (remove_on_leave) {
            removeLeavingPerturbation(leaving_var);
        }

        // Update nonbasic list.
        // Remove entering_var, add leaving_var.
        Index nb_pos = s.nonbasic_pos_[entering_var];
        if (nb_pos >= 0) {
            s.nonbasic_[nb_pos] = leaving_var;
            s.nonbasic_pos_[leaving_var] = nb_pos;
            s.nonbasic_pos_[entering_var] = -1;
            pivotNonbasicRows(entering_var, leaving_var);
        }

        s.lapWork(ActualWorkStats::DualUpdate);
        // ---- Update pricing weights ----
        // Must happen before LU update since we need the old basis factorization.
        //
        // mipx's own Devex weight update (the default).
        // A zero entry only clamps its weight to kDualTol, and every weight
        // is at least that except devex_clamp_row_, so the support plus
        // that one row give what a dense loop over all rows gives (#281).
        auto updateMipxDevexWeights = [&]() {
            // Charge: the rows this update visits.
            s.chargeWork(ActualWorkStats::WeightUpdate,
                         s.devex_clamp_row_ == kDevexClampAll
                             ? static_cast<std::uint64_t>(s.num_rows_)
                             : pivot_col_support.size());
            Real pivot_sq = pivot_col[leaving_row] * pivot_col[leaving_row];
            auto updateDevexRow = [&](Index i) {
                Real ratio = pivot_col[i] / pivot_col[leaving_row];
                s.devex_weights_[i] = std::max(
                    kDualTol, s.devex_weights_[i] + ratio * ratio * s.devex_weights_[leaving_row]);
            };
            if (s.devex_clamp_row_ == kDevexClampAll) {
                for (Index i = 0; i < s.num_rows_; ++i) {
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
                if (s.devex_clamp_row_ >= 0 && s.devex_clamp_row_ < s.num_rows_ &&
                    s.devex_clamp_row_ != leaving_row && pivot_col[s.devex_clamp_row_] == 0.0) {
                    s.devex_weights_[s.devex_clamp_row_] =
                        std::max(kDualTol, s.devex_weights_[s.devex_clamp_row_]);
                }
            }
            s.devex_weights_[leaving_row] = 1.0 / pivot_sq;
            s.devex_clamp_row_ = leaving_row;
        };
        // The weight update clamps this row's weight, in the column or not.
        const Index clamped_row = s.devex_clamp_row_;
        if (clamped_row == kDevexClampAll) {
            short_live = false;
        }
        if (s.dse_active_) {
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
            double lu_work_before_dse = s.lu_.workUnits().units();

            const std::size_t tau_count = btran_work.touched().size();
            // v = B^{-1} tau, zero off v_pattern. tau is btran_work's, with its
            // pattern, and nothing reads it after this: the FTRAN runs in place
            // (#587), and the next BTRAN's clear goes by v's pattern.
            s.lu_.ftranSparse(btran_work.dense(), btran_work.touchedMut());
            const Real* const v = btran_work.data();
            const std::span<const Index> v_pattern = btran_work.touched();

            const Real d_p = pivot_col[leaving_row];
            const Real d_p_inv = 1.0 / d_p;
            const Real w_p = s.devex_weights_[leaving_row];

            auto storeDseWeight = [&](Index i, Real weight) {
                // Approximation errors can grow across many warm re-solves.
                // Restart pricing before a nonfinite estimate hides a row.
                if (s.dse_weights_valid_ && !std::isfinite(weight)) {
                    s.dse_weights_valid_ = false;
                }
                s.devex_weights_[i] = std::max(kDualTol, weight);
            };

            // A row with d_i == 0 keeps w_i exactly, which only clamps it to
            // kDualTol, and every weight but devex_clamp_row_ is already at
            // least that: the support of d plus that row give what a loop over
            // all rows gives (as for Devex, #281), and v is read only there.
            auto updateDseRow = [&](Index i) {
                const Real d_i = pivot_col[i];
                const Real ratio = d_i * d_p_inv;
                const Real v_i = v[i];
                storeDseWeight(i, s.devex_weights_[i] - 2.0 * ratio * v_i + ratio * ratio * w_p);
            };
            // The loops below: storeDseWeight's finiteness test folded into
            // one flag (|x| <= max is false for inf and NaN alike), read
            // once after the loop.
            constexpr Real kFiniteMax = std::numeric_limits<Real>::max();
            Real* const weights = s.devex_weights_.data();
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
            if (s.devex_clamp_row_ != kDevexClampAll &&
                pivot_col_support.size() * kDseDenseUpdateRatio >
                    static_cast<std::size_t>(s.num_rows_)) {
                nonfinite |= updateDseRange(weights, col, v, 0, leaving_row);
                nonfinite |= updateDseRange(weights, col, v, leaving_row + 1, s.num_rows_);
            } else if (s.devex_clamp_row_ != kDevexClampAll) {
                for (Index i : pivot_col_support) {
                    if (i != leaving_row) {
                        const Real d_i = col[i];
                        const Real ratio = d_i * d_p_inv;
                        const Real weight = weights[i] - 2.0 * ratio * v[i] + ratio * ratio * w_p;
                        nonfinite |= static_cast<unsigned>(!(std::abs(weight) <= kFiniteMax));
                        weights[i] = std::max(kDualTol, weight);
                    }
                }
                if (s.devex_clamp_row_ >= 0 && s.devex_clamp_row_ < s.num_rows_ &&
                    s.devex_clamp_row_ != leaving_row) {
                    weights[s.devex_clamp_row_] = std::max(kDualTol, weights[s.devex_clamp_row_]);
                }
            } else {
                for (Index i = 0; i < s.num_rows_; ++i) {
                    if (i != leaving_row) {
                        updateDseRow(i);
                    }
                }
                dse_rows = static_cast<std::size_t>(s.num_rows_);
            }
            // Charge: the rows the update visits. Unlike dse_rows, which the
            // fallback rule reads, the dense loop's are all of them.
            const bool dse_all_rows = s.devex_clamp_row_ == kDevexClampAll ||
                                      (pivot_col_support.size() * kDseDenseUpdateRatio >
                                       static_cast<std::size_t>(s.num_rows_));
            s.chargeWork(
                ActualWorkStats::WeightUpdate,
                dse_all_rows ? static_cast<std::uint64_t>(s.num_rows_) : pivot_col_support.size());
            if (nonfinite != 0) {
                s.dse_weights_valid_ = false;
            }
            storeDseWeight(leaving_row, w_p / (d_p * d_p));
            if (s.retainDseWeights() && !s.dse_weights_valid_) {
                s.dse_row_exact_.clear();
                std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
                short_live = false;
            }
            // Every weight is now at least kDualTol.
            s.devex_clamp_row_ = -1;

            double dse_extra_work = s.lu_.workUnits().units() - lu_work_before_dse +
                                    static_cast<double>(tau_count + dse_rows);

            ++s.dse_pivots_since_init_;

            if (s.dse_stall_switched_) {
                // Back on DSE after a Devex stall (#712): no fallback again.
            } else if (s.options_.pricing == PricingStrategy::Auto &&
                       s.options_.dse_fallback_rule == DseFallbackRule::HiGHS) {
                // HEkk::switchToDevex, after this iteration's densities join
                // their running averages (updateOperationResultDensity).
                auto& sw = s.highs_dse_switch_;
                const Real inv_m = 1.0 / static_cast<Real>(std::max<Index>(s.num_rows_, 1));
                // HiGHS prices the row over the nonbasic columns only, so
                // count the structurals that were nonbasic before the swap
                // above: the entering one, not the leaving one. A
                // nonbasic-only row price has no others in the row, so its
                // assembly counted them (#840).
                std::size_t row_ap_count = 0;
                if (pivot_row_nonbasic_only) {
                    row_ap_count = pivot_row_structurals;
                } else {
                    for (Index k : pivot_row_alpha.touched()) {
                        if (k < s.num_cols_ &&
                            (k == entering_var || (s.basis_pos_[k] < 0 && k != leaving_var))) {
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
                                   static_cast<Real>(std::max<Index>(s.num_cols_, 1)));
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
                        static_cast<Real>(s.iterations_ + 1 - sw.iteration0);
                    const Real local_num_tot = static_cast<Real>(s.num_cols_ + s.num_rows_);
                    switch_to_devex =
                        static_cast<Real>(sw.num_costly_iterations) >
                            local_iterations *
                                kCostlyDseFractionNumCostlyDseIterationBeforeSwitch &&
                        local_iterations >
                            kCostlyDseFractionNumTotalIterationBeforeSwitch * local_num_tot;
                    if (switch_to_devex) {
                        ++s.dse_fallback_stats_.density;
                    }
                }
                if (!switch_to_devex && sw.avg_log_low_error + sw.avg_log_high_error >
                                            s.options_.dse_weight_log_error_threshold) {
                    switch_to_devex = true;
                    ++s.dse_fallback_stats_.weight_error;
                }
                if (switch_to_devex) {
                    fallbackToDevex();
                }
            } else if (s.options_.pricing == PricingStrategy::Auto) {
                // Accumulate cost tracking for auto-fallback.
                s.dse_btran_work_ += dse_extra_work;
                ++s.dse_window_pivots_;

                // Early warmup check: if DSE is expensive in the first
                // few pivots, fall back immediately without waiting for
                // the full evaluation window.
                const bool warmup_check =
                    s.dse_pivots_since_init_ <= s.options_.dse_warmup_window &&
                    s.dse_window_pivots_ >= s.options_.dse_warmup_window;
                const bool window_check = s.dse_window_pivots_ >= s.options_.dse_fallback_window;

                if (warmup_check || window_check) {
                    // Check if DSE cost exceeds threshold.
                    if (s.dse_total_work_ > 0.0 && s.dse_btran_work_ / s.dse_total_work_ >
                                                       s.options_.dse_fallback_cost_ratio) {
                        fallbackToDevex();
                        ++s.dse_fallback_stats_.cost;
                    }
                    s.dse_btran_work_ = 0.0;
                    s.dse_total_work_ = 0.0;
                    s.dse_window_pivots_ = 0;
                }
                // Fall back if DSE is not helping with degeneracy: a long
                // degenerate pivot streak under DSE suggests the weights are
                // not guiding the solver well (common with approximate init).
                if (s.dse_active_ && degenerate_pivot_streak >= s.options_.dse_fallback_window) {
                    fallbackToDevex();
                    ++s.dse_fallback_stats_.degenerate;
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
            if (s.devex_reference_.size() != static_cast<std::size_t>(s.numVars())) {
                // A new basis mid-pass (setupInitialBasis, which also ends
                // DSE for the pass) dropped the reference set: begin one at
                // the basis before this pivot, as at a pass start.
                s.beginDevexFramework(entering_var, leaving_var);
                short_live = false;
            }
            Real computed_weight = 0.0;
            // Charge: the row's support here, the column's below (mipx's own
            // update charges its own).
            s.chargeWork(ActualWorkStats::WeightUpdate,
                         pivot_row_alpha.touched().size() +
                             (s.options_.devex_highs_update ? pivot_col_support.size() : 0));
            for (Index k : pivot_row_alpha.touched()) {
                const bool was_nonbasic =
                    k == entering_var || (k != leaving_var && s.basis_pos_[k] < 0);
                if (was_nonbasic && s.devex_reference_[static_cast<std::size_t>(k)] != 0) {
                    const Real a = pivot_row_alpha[k];
                    computed_weight += a * a;
                }
            }
            computed_weight = std::max(1.0, computed_weight);
            bool new_framework = false;
            if (s.options_.devex_highs_framework) {
                // Off by over 3x in the norm (9x in the squared weight) either
                // way, or past max(25, m / 1e-2) pivots in the framework.
                constexpr Real kMaxAllowedDevexWeightRatio = 3.0;
                constexpr std::int64_t kMinAbsNumberDevexIterations = 25;
                constexpr Real kMinRlvNumberDevexIterations = 1e-2;
                const Real updated_weight = s.devex_weights_[leaving_row];
                const Real devex_ratio =
                    std::max(updated_weight / computed_weight, computed_weight / updated_weight);
                const std::int64_t iteration_limit =
                    std::max(kMinAbsNumberDevexIterations,
                             static_cast<std::int64_t>(static_cast<Real>(s.num_rows_) /
                                                       kMinRlvNumberDevexIterations));
                const bool accept_ratio =
                    devex_ratio <= kMaxAllowedDevexWeightRatio * kMaxAllowedDevexWeightRatio;
                const bool accept_iterations = s.devex_reset_count_ <= iteration_limit;
                new_framework = !accept_ratio || !accept_iterations;
            }
            if (s.options_.devex_highs_update) {
                // Weights restored from elsewhere may sit below kDualTol;
                // the max update never lowers one, so clamp them first.
                if (s.devex_clamp_row_ == kDevexClampAll) {
                    for (Real& w : s.devex_weights_) {
                        w = std::max(kDualTol, w);
                    }
                } else if (s.devex_clamp_row_ >= 0 && s.devex_clamp_row_ < s.num_rows_) {
                    s.devex_weights_[s.devex_clamp_row_] =
                        std::max(kDualTol, s.devex_weights_[s.devex_clamp_row_]);
                }
                const Real alpha_p = pivot_col[leaving_row];
                const Real new_pivotal_weight =
                    std::max(1.0, computed_weight / (alpha_p * alpha_p));
                for (Index i : pivot_col_support) {
                    const Real a = pivot_col[i];
                    s.devex_weights_[i] = std::max(s.devex_weights_[i], new_pivotal_weight * a * a);
                }
                s.devex_weights_[leaving_row] = new_pivotal_weight;
                s.devex_clamp_row_ = -1;
            } else {
                updateMipxDevexWeights();
            }
            ++s.devex_reset_count_;
            if (s.options_.devex_highs_framework ? new_framework
                                                 : s.devex_reset_count_ >= kDevexResetFreq) {
                s.beginDevexFramework();
                short_live = false;
            }
        } else {
            updateMipxDevexWeights();
            ++s.devex_reset_count_;
            if (s.devex_reset_count_ >= kDevexResetFreq) {
                s.chargeWork(ActualWorkStats::WeightUpdate, s.devex_weights_.size());
                std::fill(s.devex_weights_.begin(), s.devex_weights_.end(), 1.0);
                s.devex_reset_count_ = 0;
                short_live = false;
            }
        }
        short_touched_rows =
            0.95 * short_touched_rows +
            0.05 * static_cast<Real>(pivot_col_support.size() + flip_pattern.size());

        s.lapWork(ActualWorkStats::WeightUpdate);
        // ---- LU update ----
        // Reuse transformed pivot column and avoid a second FTRAN in LU update.
        s.lu_.updateFromFtranColumn(
            leaving_row,
            std::span<const Real>(pivot_col.data(), static_cast<std::size_t>(s.num_rows_)),
            pivot_col_pattern, SparseLU::Spike::Keep);

        s.lapWork(ActualWorkStats::LuUpdate);

        ++s.degeneracy_stats_.dual_pivots;
        // Auto's Devex has stalled for long enough: back to DSE, with exact
        // weights kept across refactorizations, for the rest of the call
        // (#712).
        if (!s.dse_active_ && s.dse_fell_back_ && s.options_.pricing == PricingStrategy::Auto &&
            !s.dse_stall_switched_) {
            const Int switch_pivots = s.devexStallSwitchPivots();
            if (switch_pivots > 0 && ++s.auto_devex_pivots_ >= switch_pivots) {
                s.dse_stall_switched_ = true;
                s.dse_fell_back_ = false;
                s.dse_active_ = true;
                // Exact weights, whatever dse_exact_init_max_dim says: unit
                // weights are exact only at a slack basis, and from the
                // stalled one they cost neos-787933 133k DSE pivots against
                // 37k. The m BTRANs are few beside the >= 25 m pivots that
                // the default threshold has already spent. They wait for the
                // next initialization (the CHUZR's, or a refactorization's),
                // as this pivot's LU update may have left a refactorization
                // due. A non-finite norm there falls back to unit weights.
                s.dse_weights_valid_ = false;
                s.dse_exact_init_pending_ = true;
                s.devex_reset_count_ = 0;
                s.devex_clamp_row_ = -1;
                s.dse_pivots_since_init_ = 0;
                ++s.dse_fallback_stats_.devex_stall_switches;
            }
        }
        if (!bfrt_flipped.empty()) {
            s.degeneracy_stats_.bound_flips += static_cast<Int>(bfrt_flipped.size());
            ++s.degeneracy_stats_.flip_pivots;
        }
        ++s.iterations_;
        const bool dual_step_primal_degenerate =
            std::abs(theta_p) <= s.options_.adaptive_refactor_degenerate_pivot_tol;
        if (dual_step_primal_degenerate) {
            ++degenerate_pivot_streak;
            ++s.degeneracy_stats_.dual_degenerate_pivots;
            s.degeneracy_stats_.max_degenerate_streak =
                std::max(s.degeneracy_stats_.max_degenerate_streak, degenerate_pivot_streak);
        } else {
            degenerate_pivot_streak = 0;
        }
        countStallPivot(dual_step_primal_degenerate);

        // Check if refactorization needed.
        const SparseLU::RefactorReason lu_reason = s.lu_.refactorReason();
        bool should_refactorize = lu_reason != SparseLU::RefactorReason::None;
        Int RefactorStats::* trigger = refactorTrigger(lu_reason);
        if (!should_refactorize && s.options_.enable_adaptive_refactorization &&
            degenerate_pivot_streak >= s.options_.adaptive_refactor_stall_pivots &&
            s.lu_.numUpdates() >= s.options_.adaptive_refactor_min_updates) {
            should_refactorize = true;
        }
        // Early refactorization after consecutive high-flip-count BFRT iterations.
        if (!should_refactorize && s.options_.enable_adaptive_harris &&
            s.bfrt_high_flip_iters_ >= 3 && s.lu_.numUpdates() >= 4) {
            should_refactorize = true;
            trigger = &RefactorStats::bfrt_high_flip;
            s.bfrt_high_flip_iters_ = 0;
            ++s.adaptive_harris_stats_.bfrt_high_flip_refactors;
        }

        if (should_refactorize) {
            if (!factorBasis(trigger)) {
                break;
            }
            s.computePrimals();
            s.computeDuals();
            initDseWeights();
            degenerate_pivot_streak = 0;
            resetPrimalFeasibleProgress();
            primal_feasible_pivots_since_refactor = 0;

            // Re-apply cost shifts if still active.
            if (has_cost_shift) {
                s.computeDuals();
            }
            bool shifted = false;
            if (correctDualInfeasibilities(&shifted)) {
                s.computePrimals();
            }
            if (shifted) {
                s.computeDuals();  // a logical's shift moves y
            }
            rebuildInfeasibleSet();
        } else if (has_flips && !s.options_.bfrt_sparse_flip_update) {
            // BFRT flipped nonbasic variables, so the incremental primal
            // update is inexact. Recompute from scratch (one extra FTRAN).
            s.computePrimals();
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
            s.chargeWork(ActualWorkStats::PrimalUpdate, pivot_col_tiny.size());
            s.lapWork(ActualWorkStats::PrimalUpdate);
            if (short_live) {
                // Every row the pivot gave a new value, bound or weight.
                noteShortRows(flip_pattern);
                noteShortRows(pivot_col_support);
                if (clamped_row >= 0 && clamped_row < s.num_rows_) {
                    noteShortRows({&clamped_row, 1});
                }
                s.lapWork(ActualWorkStats::Pricing);
            }
        }

        // Track total iteration work for DSE cost/benefit analysis.
        // Include LU work units (FTRAN/BTRAN) since they dominate cost.
        if (s.dse_active_ && s.options_.pricing == PricingStrategy::Auto) {
            double iter_work = (s.work_.units() - iter_work_start) +
                               (s.lu_.workUnits().units() - iter_lu_work_start);
            s.dse_total_work_ += iter_work;
        }
    }
    return finish();
}

// Takes the pass's shifts and perturbations off and reports.
LpResult DualSimplexSolver::Pass::finish() {
    if (s.factors_available_ && s.iterations_ >= s.iter_limit_ && s.status_ != Status::Optimal &&
        s.status_ != Status::Infeasible && s.status_ != Status::TimeLimit &&
        s.status_ != Status::ObjectiveCutoff) {
        s.status_ = Status::IterLimit;
    }

    clearBoundPerturbation();
    if (snapNonbasicToBounds() && s.factors_available_ && s.status_ != Status::Error) {
        // Stopped with nonbasics off their true bounds (a limit, a proof of
        // infeasibility): report the primals of the basis's vertex.
        s.computePrimals();
    }
    const bool stopped_shifted = has_cost_perturb || has_cost_shift;
    clearCostShifts();
    clearCostPerturbation();
    if (costs_moved) {
        std::copy(obj_at_entry.begin(), obj_at_entry.end(), s.obj_.begin());
    }
    if (stopped_shifted && s.factors_available_ && s.status_ != Status::Error &&
        s.status_ != Status::ObjectiveCutoff) {
        // Stopped before the shifts or the perturbation came off (a limit,
        // an infeasibility proof): report duals for the true costs.
        s.computeDuals();
    }

    // Tableau reads need completed factors, even on a limit.
    s.has_basis_ = s.factors_available_ && s.status_ != Status::Error;
    if (!s.has_basis_) {
        s.dse_weights_valid_ = false;
        s.dse_row_exact_.clear();
    }

    // Final iteration log (only if it wouldn't duplicate a periodic line).
    if (s.verbose_ && (s.iterations_ % kLogFrequency) != 0) {
        Real obj_val = 0.0;
        for (Index k = 0; k < s.numVars(); ++k) {
            obj_val += s.varCost(k) * s.primal_[k];
        }
        Int pinf_count = 0;
        for (Index i = 0; i < s.num_rows_; ++i) {
            Index k = s.basis_[i];
            Real xk = s.primal_[k];
            Real lb = s.varLower(k);
            Real ub = s.varUpper(k);
            if (xk < lb - kPrimalTol || xk > ub + kPrimalTol) {
                ++pinf_count;
            }
        }
        double solve_elapsed =
            std::chrono::duration<double>(SolveClock::now() - s.solve_start_).count();
        std::printf("%-7s  %9d  %20.10e  %11d  %7.2fs\n", "Dual", s.iterations_, obj_val,
                    pinf_count, solve_elapsed);
    }

    // Note: primals are kept in internal (scaled) coordinates.
    // Getters (getPrimalValues, getObjective, etc.) unscale on-the-fly.

    // Collect LU work accumulated during this solve.
    s.lapWork(ActualWorkStats::Other);
    s.work_.add(s.lu_.workUnits());
    s.lu_.resetWorkUnits();
    s.actual_lu_mark_ = 0;

    Real objective = s.getObjective();
    if (s.status_ == Status::ObjectiveCutoff) {
        // The offset's round-off must not put a bound that met the cutoff
        // short of it.
        const Real bound = cutoff_check.bound;
        objective = s.sense_ == Sense::Maximize
                        ? std::min(-bound + s.obj_offset_, *s.objective_cutoff_)
                        : std::max(bound + s.obj_offset_, *s.objective_cutoff_);
    }
    return {s.status_, objective, s.iterations_, s.work_.units() - work_at_start};
}

}  // namespace mipx
