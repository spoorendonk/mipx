#include "mipx/cut_manager.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>

namespace mipx {

namespace {

std::vector<Index> selectByFamily(const CutPool& pool, const CutRoundPolicy& policy,
                                  std::span<const Index> ranked, bool check_age) {
    std::vector<Index> selected;
    std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected_by_family{};
    for (const Index index : ranked) {
        if (static_cast<Int>(selected.size()) == policy.max_cuts_per_round) {
            break;
        }
        const auto& cut = pool[index];
        const auto fi = static_cast<std::size_t>(cut.family);
        if (!cut.isUnconditionalGlobal() || (check_age && cut.age > 0) ||
            !policy.family_enabled[fi]) {
            continue;
        }
        if (policy.per_family_cap[fi] > 0 && selected_by_family[fi] >= policy.per_family_cap[fi]) {
            continue;
        }
        selected.push_back(index);
        ++selected_by_family[fi];
    }
    return selected;
}

}  // namespace

std::vector<Index> selectRootCuts(const CutPool& pool, const CutRoundPolicy& policy,
                                  std::span<const Real> primals, bool recheck_violation,
                                  std::span<const Real> guide) {
    const auto ranked = recheck_violation
                            ? pool.violatedByEfficacy(primals, kDefaultCutMinViolation, guide)
                            : pool.topByEfficacy(policy.max_cuts_per_round, CutFamily::Aggregate);
    return selectByFamily(pool, policy, ranked, !recheck_violation);
}

std::vector<Index> selectUninstalledRootCuts(const CutPool& pool, const CutRoundPolicy& policy) {
    return selectByFamily(pool, policy, pool.uninstalledByEfficacy(), true);
}

Int treeSizeRootRounds(const LpProblem& problem) {
    Real tree_size_log2 = 0.0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        const VarType type = problem.col_type[j];
        if (type != VarType::Continuous && type != VarType::SemiContinuous) {
            const Real values = 1.0 + problem.col_upper[j] - problem.col_lower[j];
            tree_size_log2 += std::ceil(std::log2(std::clamp(values, 1.0, 1024.0)));
        }
    }
    return std::max<Int>(1, static_cast<Int>(2.0 * std::sqrt(tree_size_log2)));
}

RootCutStall::RootCutStall(std::span<const Real> first_primals, Real first_objective)
    : first_primals_(first_primals.begin(), first_primals.end()),
      average_direction_(first_primals.size(), 0.0),
      first_objective_(first_objective),
      last_objective_(first_objective) {}

bool RootCutStall::record(std::span<const Real> primals, Real objective) {
    ++rounds_;
    Real movement = 0.0;
    for (std::size_t j = 0; j < first_primals_.size(); ++j) {
        const Real step = first_primals_[j] - primals[j];
        movement += step * step;
    }
    // HiGHS divides by this norm and the average direction's even when one is
    // zero. The progress is then NaN for good, and its loop can no longer
    // stall. Here a point that has not moved has made no progress, and where
    // the average vanishes, as it does in the second round if the direction is
    // the first round's, the whole movement counts.
    const Real scale = movement > 0.0 ? 1.0 / std::sqrt(movement) : 0.0;
    Real average_norm = 0.0;
    Real dot = 0.0;
    for (std::size_t j = 0; j < first_primals_.size(); ++j) {
        const Real step = first_primals_[j] - primals[j];
        Real& average = average_direction_[j];
        average = (scale * step - average) / static_cast<Real>(rounds_);
        average_norm += average * average;
        dot += average * step;
    }
    const Real progress = average_norm > 0.0 ? dot / std::sqrt(average_norm) : std::sqrt(movement);

    if (rounds_ == 1) {
        smooth_progress_ = progress;
    } else {
        constexpr Real kAlpha = 1.0 / 3.0;
        constexpr Real kMinGain = 1e-10;  // HiGHS's 0.0001 * feasibility tolerance.
        const Real next = (1.0 - kAlpha) * smooth_progress_ + kAlpha * progress;
        // HiGHS's test is strict, which zero progress twice would fail.
        const bool point_stalled =
            next < smooth_progress_ * 1.01 || (next == 0.0 && smooth_progress_ == 0.0);
        const bool objective_stalled =
            objective - first_objective_ <= (last_objective_ - first_objective_) * 1.001 ||
            objective - last_objective_ < kMinGain;
        stalled_ = point_stalled && objective_stalled ? stalled_ + 1 : 0;
        smooth_progress_ = next;
    }
    last_objective_ = objective;
    return stalled_ >= kStalledRounds;
}

void CutManager::setBaseLimits(Int max_rounds, Int max_cuts_per_round) {
    base_max_rounds_ = std::max<Int>(1, max_rounds);
    base_max_cuts_per_round_ = std::max<Int>(1, max_cuts_per_round);
}

void CutManager::setBudgets(double per_node_budget, double per_round_budget, double global_budget) {
    per_node_work_budget_ = std::max(1.0, per_node_budget);
    per_round_work_budget_ = std::max(1.0, per_round_budget);
    global_work_budget_ = std::max(1.0, global_budget);
}

void CutManager::resetNodeState(bool is_root, Index depth) {
    node_is_root_ = is_root;
    node_depth_ = depth;
    node_rounds_used_ = 0;
}

CutRoundPolicy CutManager::beginRound(Int round, bool is_root, Index depth,
                                      double node_cut_work_used,
                                      double global_cut_work_used) const {
    CutRoundPolicy policy;
    policy.family_enabled.fill(false);
    policy.per_family_cap.fill(0);

    if (mode_ == CutEffortMode::Off)
        return policy;
    if (node_cut_work_used >= per_node_work_budget_)
        return policy;
    if (global_cut_work_used >= global_work_budget_)
        return policy;

    Int max_rounds = base_max_rounds_;
    Int max_cuts = base_max_cuts_per_round_;
    switch (mode_) {
        case CutEffortMode::Conservative:
            max_rounds = is_root ? std::min<Int>(8, base_max_rounds_) : 1;
            max_cuts = std::max<Int>(4, base_max_cuts_per_round_ / 4);
            break;
        case CutEffortMode::Aggressive:
            max_rounds = is_root ? std::max<Int>(24, base_max_rounds_)
                                 : std::max<Int>(2, base_max_rounds_ / 3);
            max_cuts = std::max<Int>(16, base_max_cuts_per_round_ * 2);
            break;
        case CutEffortMode::Auto:
            max_rounds = is_root ? std::min<Int>(6, base_max_rounds_)
                                 : std::max<Int>(1, base_max_rounds_ / 4);
            max_cuts = is_root ? std::max<Int>(8, base_max_cuts_per_round_ / 2)
                               : std::max<Int>(4, base_max_cuts_per_round_ / 4);
            break;
        case CutEffortMode::Off:
        default:
            break;
    }

    if (is_root && root_limits_.rounds > 0) {
        max_rounds = root_limits_.rounds;
    }
    if (round >= max_rounds)
        return policy;

    policy.run = true;
    // The family caps below follow the mode's round limit, not this one.
    policy.max_cuts_per_round =
        is_root && root_limits_.cuts_per_round > 0 ? root_limits_.cuts_per_round : max_cuts;
    const auto family_cap = [&](Int mode_cap) {
        return is_root && root_limits_.cuts_per_family > 0 ? root_limits_.cuts_per_family
                                                           : mode_cap;
    };

    Int enabled_families = 0;
    for (std::size_t fi = 0; fi < family_kpis_.size(); ++fi) {
        const CutFamily family = static_cast<CutFamily>(fi);
        if (family == CutFamily::Unknown ||
            (!is_root && (family == CutFamily::FlowCover || family == CutFamily::Aggregate ||
                          family == CutFamily::Path || family == CutFamily::Tableau)))
            continue;

        bool enabled = false;
        Int cap = 0;
        switch (mode_) {
            case CutEffortMode::Conservative:
                enabled = conservativeFamilyEnabled(family, is_root, depth);
                cap = family_cap(std::max<Int>(1, max_cuts / 4));
                break;
            case CutEffortMode::Aggressive:
                enabled = true;
                cap = family_cap(std::max<Int>(2, max_cuts));
                break;
            case CutEffortMode::Auto: {
                enabled = family_kpis_[fi].enabled;
                if (!is_root) {
                    if (depth > 8 && family != CutFamily::Gomory && family != CutFamily::Mir) {
                        enabled = false;
                    }
                    if (depth > 16 && family != CutFamily::Gomory) {
                        enabled = false;
                    }
                }
                const bool backed_off =
                    is_root && root_retry_backoff_ && round < family_kpis_[fi].next_retry;
                if (!enabled && !backed_off &&
                    round % kRetryInterval == static_cast<Int>(fi) % kRetryInterval) {
                    // Periodic probe rounds let throttled families prove ROI.
                    enabled = true;
                    cap = 1;
                } else {
                    cap = family_kpis_[fi].enabled ? family_cap(std::max<Int>(1, max_cuts / 3)) : 1;
                }
                break;
            }
            case CutEffortMode::Off:
            default:
                break;
        }

        policy.family_enabled[fi] = enabled;
        policy.per_family_cap[fi] = enabled ? cap : 0;
        if (enabled)
            ++enabled_families;
    }

    if (enabled_families == 0) {
        policy.run = false;
    }
    return policy;
}

void CutManager::recordRound(
    const CutSeparationStats& separation_stats,
    const std::array<Int, static_cast<std::size_t>(CutFamily::Count)>& selected_by_family,
    Real lp_delta, Real orthogonality, double reopt_work, bool is_root, Index depth,
    bool allow_carried_cuts) {
    ++node_rounds_used_;
    const Int total_selected =
        std::accumulate(selected_by_family.begin(), selected_by_family.end(), 0);
    const std::uint64_t separation_ticks = separation_stats.work();

    for (std::size_t fi = 0; fi < family_kpis_.size(); ++fi) {
        const CutFamily family = static_cast<CutFamily>(fi);
        if (family == CutFamily::Unknown || family == CutFamily::Count)
            continue;

        auto& kpi = family_kpis_[fi];
        const auto& round = separation_stats.families[fi];
        const Int selected = selected_by_family[fi];
        // Carried cuts were admitted in earlier rounds. Keep the current
        // separation's rejection count independent of their selection.
        const Int credited = allow_carried_cuts ? round.accepted : selected;
        const Int rejected = std::max<Int>(0, round.generated - credited);

        addSaturated(kpi.attempted, round.attempted);
        addSaturated(kpi.generated, round.generated);
        kpi.accepted += selected;
        kpi.rejected += rejected;
        kpi.separation_seconds += round.time_seconds;

        const Real avg_eff = credited > 0 ? round.efficacy_sum / static_cast<Real>(credited) : 0.0;
        kpi.efficacy_ema = kEmaAlpha * avg_eff + (1.0 - kEmaAlpha) * kpi.efficacy_ema;

        Real fam_delta = 0.0;
        double fam_reopt_work = 0.0;
        if (total_selected > 0 && selected > 0) {
            const Real share = static_cast<Real>(selected) / static_cast<Real>(total_selected);
            fam_delta = lp_delta * share;
            fam_reopt_work = reopt_work * static_cast<double>(share);
        }
        kpi.last_round_lp_delta = fam_delta;
        kpi.reopt_work += fam_reopt_work;

        const double fam_sep_work = static_cast<double>(separation_ticks + round.work) * 1e-6;
        const Real roi = fam_delta / static_cast<Real>(fam_reopt_work + fam_sep_work + 1e-9);
        kpi.roi_ema = kEmaAlpha * roi + (1.0 - kEmaAlpha) * kpi.roi_ema;

        if (selected > 0) {
            kpi.orthogonality_ema =
                kEmaAlpha * orthogonality + (1.0 - kEmaAlpha) * kpi.orthogonality_ema;
        }
    }

    if (mode_ == CutEffortMode::Auto) {
        if (is_root && root_retry_backoff_) {
            recordRetries(separation_stats, selected_by_family);
        }
        applyAutoAdjustments(is_root, depth, allow_carried_cuts);
    }
}

void CutManager::recordRetries(
    const CutSeparationStats& separation_stats,
    const std::array<Int, static_cast<std::size_t>(CutFamily::Count)>& selected_by_family) {
    const Int round = node_rounds_used_ - 1;
    for (std::size_t fi = 0; fi < family_kpis_.size(); ++fi) {
        auto& kpi = family_kpis_[fi];
        const auto& tried = separation_stats.families[fi];
        if (selected_by_family[fi] > 0) {
            kpi.empty_retries = 0;
            kpi.next_retry = 0;
        } else if (!kpi.enabled && (tried.attempted > 0 || tried.work > 0)) {
            // The cap only keeps the wait an Int.
            kpi.empty_retries = std::min<Int>(kpi.empty_retries + 1, 20);
            kpi.next_retry = round + (kRetryInterval << kpi.empty_retries);
        }
    }
}

bool CutManager::familyEnabled(CutFamily family) const {
    if (family == CutFamily::Unknown || family == CutFamily::Count)
        return false;
    return family_kpis_[familyIndex(family)].enabled;
}

void CutManager::setFamilyEnabled(CutFamily family, bool enabled) {
    if (family == CutFamily::Unknown || family == CutFamily::Count)
        return;
    family_kpis_[familyIndex(family)].enabled = enabled;
}

void CutManager::applyAutoAdjustments(bool is_root, Index depth, bool allow_carried_cuts) {
    for (std::size_t fi = 0; fi < family_kpis_.size(); ++fi) {
        const CutFamily family = static_cast<CutFamily>(fi);
        if (family == CutFamily::Unknown || family == CutFamily::Count)
            continue;
        if (family == CutFamily::Gomory)
            continue;  // keep fallback always available

        auto& kpi = family_kpis_[fi];
        const bool deep_tree_penalty = !is_root && depth > 8 && family != CutFamily::Mir;

        if (kpi.enabled) {
            if ((kpi.attempted >= 3 && kpi.roi_ema < kDemoteRoi) || deep_tree_penalty) {
                kpi.enabled = false;
                ++kpi.demotions;
            }
        } else {
            // A probe can improve the LP using cuts admitted in earlier rounds.
            const Int productive_cuts =
                allow_carried_cuts ? kpi.accepted : kpi.generated - kpi.rejected;
            if (kpi.roi_ema > kPromoteRoi && productive_cuts > 0) {
                kpi.enabled = true;
                ++kpi.promotions;
            }
        }
    }

    // Safety valve: at least one family must remain enabled.
    bool any_enabled = false;
    for (std::size_t fi = 1; fi < family_kpis_.size(); ++fi) {
        any_enabled = any_enabled || family_kpis_[fi].enabled;
    }
    if (!any_enabled) {
        family_kpis_[familyIndex(CutFamily::Gomory)].enabled = true;
    }
}

bool CutManager::conservativeFamilyEnabled(CutFamily family, bool is_root, Index depth) const {
    if (family == CutFamily::Gomory || family == CutFamily::Mir)
        return true;
    if (is_root && (family == CutFamily::Cover || family == CutFamily::FlowCover ||
                    family == CutFamily::Aggregate || family == CutFamily::Path ||
                    family == CutFamily::Tableau))
        return true;
    if (!is_root && depth <= 2 && family == CutFamily::Cover)
        return true;
    return false;
}

std::string CutManager::summarizeState() const {
    std::ostringstream oss;
    oss << "mode=";
    switch (mode_) {
        case CutEffortMode::Off:
            oss << "off";
            break;
        case CutEffortMode::Conservative:
            oss << "conservative";
            break;
        case CutEffortMode::Aggressive:
            oss << "aggressive";
            break;
        case CutEffortMode::Auto:
            oss << "auto";
            break;
    }
    for (std::size_t fi = 1; fi < family_kpis_.size(); ++fi) {
        const auto family = static_cast<CutFamily>(fi);
        const auto& kpi = family_kpis_[fi];
        oss << " " << cutFamilyName(family) << "=" << (kpi.enabled ? "on" : "off")
            << "(roi=" << kpi.roi_ema << ",acc=" << kpi.accepted << ")";
    }
    return oss.str();
}

}  // namespace mipx
