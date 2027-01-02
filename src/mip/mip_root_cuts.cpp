// The root's cut loop.

#include "../heuristics/common.h"
#include "implied_integers.h"
#include "mip_solver_internal.h"
#include "mipx/cut_pool.h"
#include "mipx/work_units.h"
#include "root_cutoff_feedback.h"
#include "slack_cuts.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mipx {

namespace {

Real sparseCosineSimilarity(std::span<const Index> ind_a, std::span<const Real> val_a,
                            std::span<const Index> ind_b, std::span<const Real> val_b) {
    Real dot = 0.0;
    Real norm_a = 0.0;
    Real norm_b = 0.0;

    for (Real v : val_a) {
        norm_a += v * v;
    }
    for (Real v : val_b) {
        norm_b += v * v;
    }
    if (norm_a <= 1e-30 || norm_b <= 1e-30) {
        return 0.0;
    }

    Index ia = 0;
    Index ib = 0;
    while (ia < static_cast<Index>(ind_a.size()) && ib < static_cast<Index>(ind_b.size())) {
        if (ind_a[ia] == ind_b[ib]) {
            dot += val_a[ia] * val_b[ib];
            ++ia;
            ++ib;
        } else if (ind_a[ia] < ind_b[ib]) {
            ++ia;
        } else {
            ++ib;
        }
    }

    return std::abs(dot) / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

Real averageOrthogonality(const std::vector<const Cut*>& cuts) {
    if (cuts.size() < 2) {
        return 1.0;
    }
    const std::size_t pair_cap = 32;
    std::size_t pairs = 0;
    Real sim_sum = 0.0;
    for (std::size_t i = 0; i < cuts.size() && pairs < pair_cap; ++i) {
        for (std::size_t j = i + 1; j < cuts.size() && pairs < pair_cap; ++j) {
            sim_sum += sparseCosineSimilarity(cuts[i]->indices, cuts[i]->values, cuts[j]->indices,
                                              cuts[j]->values);
            ++pairs;
        }
    }
    if (pairs == 0) {
        return 1.0;
    }
    const Real avg_sim = sim_sum / static_cast<Real>(pairs);
    return std::clamp<Real>(1.0 - avg_sim, 0.0, 1.0);
}

/// An LP solve of the root cuts that runs long shows its progress in the log.
class ScopedQuietLog {
public:
    ScopedQuietLog(DualSimplexSolver& lp, bool enabled) : lp_(lp) {
        lp_.setQuietLogInterval(enabled ? 10.0 : 0.0);
    }
    ~ScopedQuietLog() { lp_.setQuietLogInterval(0.0); }
    ScopedQuietLog(const ScopedQuietLog&) = delete;
    ScopedQuietLog& operator=(const ScopedQuietLog&) = delete;

private:
    DualSimplexSolver& lp_;
};

/// Adds warm_cost_perturbation (#988) and enable_stall_cost_perturbation
/// (#991) to the LP's options for one scope, each if asked for.
class ScopedRootCutCostPerturbation {
public:
    ScopedRootCutCostPerturbation(DualSimplexSolver& lp, bool warm, bool stall)
        : lp_(lp),
          warm_before_(lp.getOptions().warm_cost_perturbation),
          stall_before_(lp.getOptions().enable_stall_cost_perturbation) {
        set(warm_before_ || warm, stall_before_ || stall);
    }
    ~ScopedRootCutCostPerturbation() { set(warm_before_, stall_before_); }
    ScopedRootCutCostPerturbation(const ScopedRootCutCostPerturbation&) = delete;
    ScopedRootCutCostPerturbation& operator=(const ScopedRootCutCostPerturbation&) = delete;

private:
    void set(bool warm, bool stall) {
        auto options = lp_.getOptions();
        if (options.warm_cost_perturbation == warm &&
            options.enable_stall_cost_perturbation == stall) {
            return;  // setOptions can drop the pricing weights, changed or not.
        }
        options.warm_cost_perturbation = warm;
        options.enable_stall_cost_perturbation = stall;
        lp_.setOptions(options);
    }

    DualSimplexSolver& lp_;
    bool warm_before_;
    bool stall_before_;
};

// Lets the manager run the families that the user's configuration has on.
void enableFamilies(CutManager& cut_manager, const CutFamilyConfig& user) {
    cut_manager.setFamilyEnabled(CutFamily::Gomory, user.gomory);
    cut_manager.setFamilyEnabled(CutFamily::Mir, user.mir);
    cut_manager.setFamilyEnabled(CutFamily::Cover, user.cover);
    cut_manager.setFamilyEnabled(CutFamily::ImpliedBound, user.implied_bound);
    cut_manager.setFamilyEnabled(CutFamily::Clique, user.clique);
    cut_manager.setFamilyEnabled(CutFamily::ZeroHalf, user.zero_half);
    cut_manager.setFamilyEnabled(CutFamily::Mixing, user.mixing);
    cut_manager.setFamilyEnabled(CutFamily::Cmir, user.cmir);
    cut_manager.setFamilyEnabled(CutFamily::StrongCg, user.strong_cg);
    cut_manager.setFamilyEnabled(CutFamily::LiftedCover, user.lifted_cover);
    cut_manager.setFamilyEnabled(CutFamily::ModK, user.mod_k);
    cut_manager.setFamilyEnabled(CutFamily::IntersectionCut, user.intersection_cut);
    cut_manager.setFamilyEnabled(CutFamily::MultiRow, user.multi_row);
    cut_manager.setFamilyEnabled(CutFamily::FlowCover, user.flow_cover);
    cut_manager.setFamilyEnabled(CutFamily::Aggregate, user.aggregate);
    cut_manager.setFamilyEnabled(CutFamily::Path, user.path);
    cut_manager.setFamilyEnabled(CutFamily::Tableau, user.tableau);
}

bool userFamilyEnabled(const CutFamilyConfig& user, CutFamily family) {
    switch (family) {
        case CutFamily::Gomory:
            return user.gomory;
        case CutFamily::Mir:
            return user.mir;
        case CutFamily::Cover:
            return user.cover;
        case CutFamily::ImpliedBound:
            return user.implied_bound;
        case CutFamily::Clique:
            return user.clique;
        case CutFamily::ZeroHalf:
            return user.zero_half;
        case CutFamily::Mixing:
            return user.mixing;
        case CutFamily::Cmir:
            return user.cmir;
        case CutFamily::StrongCg:
            return user.strong_cg;
        case CutFamily::LiftedCover:
            return user.lifted_cover;
        case CutFamily::ModK:
            return user.mod_k;
        case CutFamily::IntersectionCut:
            return user.intersection_cut;
        case CutFamily::MultiRow:
            return user.multi_row;
        case CutFamily::FlowCover:
            return user.flow_cover;
        case CutFamily::Aggregate:
            return user.aggregate;
        case CutFamily::Path:
            return user.path;
        case CutFamily::Tableau:
            return user.tableau;
        case CutFamily::Unknown:
        case CutFamily::Count:
        default:
            return false;
    }
}

// A family runs this round only when both the adaptive policy and the
// user configuration allow it. Set every flag so its default never
// overrides the round's decision.
CutFamilyConfig familiesOfRound(const CutFamilyConfig& user, const CutRoundPolicy& policy) {
    auto familyEnabledThisRound = [&](CutFamily family) {
        return policy.family_enabled[static_cast<std::size_t>(family)] &&
               userFamilyEnabled(user, family);
    };
    CutFamilyConfig round_config{};
    round_config.gomory = familyEnabledThisRound(CutFamily::Gomory);
    round_config.mir = familyEnabledThisRound(CutFamily::Mir);
    round_config.cover = familyEnabledThisRound(CutFamily::Cover);
    round_config.implied_bound = familyEnabledThisRound(CutFamily::ImpliedBound);
    round_config.clique = familyEnabledThisRound(CutFamily::Clique);
    round_config.zero_half = familyEnabledThisRound(CutFamily::ZeroHalf);
    round_config.mixing = familyEnabledThisRound(CutFamily::Mixing);
    round_config.cmir = familyEnabledThisRound(CutFamily::Cmir);
    round_config.cmir_delta_search = user.cmir_delta_search;
    round_config.implied_bound_probing = user.implied_bound_probing;
    round_config.clique_search = user.clique_search;
    round_config.strong_cg = familyEnabledThisRound(CutFamily::StrongCg);
    round_config.lifted_cover = familyEnabledThisRound(CutFamily::LiftedCover);
    round_config.mod_k = familyEnabledThisRound(CutFamily::ModK);
    round_config.mod_k_aggregation = user.mod_k_aggregation;
    round_config.cut_generation_covers = user.cut_generation_covers;
    round_config.intersection_cut = familyEnabledThisRound(CutFamily::IntersectionCut);
    round_config.multi_row = familyEnabledThisRound(CutFamily::MultiRow);
    round_config.flow_cover = familyEnabledThisRound(CutFamily::FlowCover);
    round_config.aggregate = familyEnabledThisRound(CutFamily::Aggregate);
    round_config.path = familyEnabledThisRound(CutFamily::Path);
    round_config.tableau = familyEnabledThisRound(CutFamily::Tableau);
    return round_config;
}

}  // namespace

void MipSolver::setRootCutLimits(const RootCutLimits& limits) {
    if (limits.rounds < 0 || limits.cuts_per_round < 0 || limits.cuts_per_family < 0) {
        throw std::invalid_argument("Root cut limits must be nonnegative");
    }
    if (!(limits.time_share >= 0.0 && limits.time_share <= 1.0)) {
        throw std::invalid_argument("Root cut time share must be in [0, 1]");
    }
    root_cut_limits_ = limits;
    root_cut_limits_set_ = true;
}

void MipSolver::setRootCutPropagationRowBudget(Int visits) {
    if (visits < 0) {
        throw std::invalid_argument("Root cut propagation row budget must be nonnegative");
    }
    root_cut_propagation_row_budget_ = visits;
}

void MipSolver::logRootCutFamilies(const CutSeparationStats& total_family_stats,
                                   const CutManager& cut_manager, Int rounds_done, Int total_cuts,
                                   Real start_obj, Real end_obj) const {
    log_.log("Cutting planes (%s): %d rounds, %d cuts, obj %.10e -> %.10e\n",
             cutEffortName(cut_effort_mode_), rounds_done, total_cuts, log_obj_sign_ * start_obj,
             log_obj_sign_ * end_obj);
    for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
        const auto family = static_cast<CutFamily>(fi);
        if (family == CutFamily::Unknown || family == CutFamily::Count) {
            continue;
        }
        const auto& s = total_family_stats.families[fi];
        if (s.attempted == 0 && s.generated == 0 && s.accepted == 0) {
            continue;
        }
        const Real avg_eff =
            (s.accepted > 0) ? s.efficacy_sum / static_cast<Real>(s.accepted) : 0.0;
        log_.log(
            "  cuts[%s]: attempted=%d generated=%d accepted=%d installed=%d "
            "avg_eff=%.3e lp_delta=%.3e work=%.2f time=%.3fs\n",
            cutFamilyName(family), s.attempted, s.generated, s.accepted, s.installed, avg_eff,
            s.lp_delta, static_cast<double>(s.work) * 1e-6, s.time_seconds);
        if (s.strengthened > 0) {
            log_.log("  strengthened[%s]: cuts=%d coefs=%d avg_eff_gain=%.3e\n",
                     cutFamilyName(family), s.strengthened, s.strengthened_coefs,
                     s.strengthen_efficacy_gain / static_cast<Real>(s.strengthened));
        }
    }
    for (std::size_t fi = 0; fi < cut_manager.kpis().size(); ++fi) {
        const auto family = static_cast<CutFamily>(fi);
        if (family == CutFamily::Unknown || family == CutFamily::Count) {
            continue;
        }
        const auto& kpi = cut_manager.kpis()[fi];
        if (kpi.attempted == 0) {
            continue;
        }
        log_.log(
            "  policy[%s]: enabled=%d roi=%.3e ortho=%.3f "
            "rejected=%d demotions=%d promotions=%d\n",
            cutFamilyName(family), kpi.enabled ? 1 : 0, kpi.roi_ema, kpi.orthogonality_ema,
            kpi.rejected, kpi.demotions, kpi.promotions);
    }
}

void MipSolver::logRootCutPropagation(bool propagate_base_rows, bool inactive_propagation,
                                      bool cutoff_feedback) const {
    if (propagate_base_rows || inactive_propagation || cutoff_feedback) {
        log_.log(
            "Root cut propagation: tightenings=%d backed_out=%d row_visits=%llu "
            "budget_exhaustions=%d\n",
            cut_stats_.root_cut_bound_tightenings, cut_stats_.root_cut_bound_tightenings_backed_out,
            static_cast<unsigned long long>(cut_stats_.root_cut_propagation_row_visits),
            cut_stats_.root_cut_propagation_budget_exhaustions);
    }
    if (root_cut_inference_enabled_) {
        const auto& work = cut_stats_.root_cut_inference;
        log_.log(
            "Root cut inference (visits/tightenings): rows=%llu/%llu cliques=%llu/%llu "
            "implications=%llu/%llu\n",
            static_cast<unsigned long long>(work.rows.visits),
            static_cast<unsigned long long>(work.rows.tightenings),
            static_cast<unsigned long long>(work.cliques.visits),
            static_cast<unsigned long long>(work.cliques.tightenings),
            static_cast<unsigned long long>(work.implications.visits),
            static_cast<unsigned long long>(work.implications.tightenings));
    }
    if (inactive_propagation) {
        const auto& work = cut_stats_.root_cut_inference.inactive_cuts;
        log_.log("Root inactive cut propagation: visits=%llu tightenings=%llu\n",
                 static_cast<unsigned long long>(work.visits),
                 static_cast<unsigned long long>(work.tightenings));
    }
    if (cutoff_feedback) {
        log_.log(
            "Root cutoff feedback: objective=%d reduced_cost=%d rows=%d resolves=%d "
            "backed_out=%d\n",
            cut_stats_.root_cutoff_objective_tightenings,
            cut_stats_.root_cutoff_reduced_cost_tightenings, cut_stats_.root_cutoff_row_tightenings,
            cut_stats_.root_cutoff_feedbacks, cut_stats_.root_cutoff_resolves_backed_out);
    }
}

std::optional<MipSolver::CutRoot> MipSolver::runCuttingPlanes(
    DualSimplexSolver& lp, Int& total_lp_iters, double& total_work, LpProblem* certificate_problem,
    Real cutoff, Real& incumbent, std::vector<Real>& best_solution, SolutionPool& solution_pool,
    SlackCutPool& slack_cuts, std::span<const SparseRow> restart_cuts) {
    if (cut_effort_mode_ == CutEffortMode::Off) {
        return std::nullopt;
    }
    const ScopedRootCutCostPerturbation perturbation(lp, root_cut_cost_perturbation_,
                                                     root_cut_stall_cost_perturbation_);
    const ScopedQuietLog quiet_log(lp, verbose_);

    CutPool pool;
    // HiGHS's mip_pool_soft_limit and mip_pool_age_limit. The first only caps a
    // family's cuts in a round here; HiGHS also ages a pool above it faster.
    // HiGHS ages every pooled cut that is not violated, but ageAll() keeps one
    // that is binding at the LP point young, so such a cut stays longer here.
    constexpr Int kPoolSoftLimit = 10000;
    constexpr Int kPoolAgeLimit = 30;
    const bool orthogonal_selection = root_cut_orthogonal_selection_;
    if (orthogonal_selection) {
        pool.rejectDuplicatesOnly();
    }
    SeparatorManager separators;
    separators.setStrengthenCuts(cut_strengthening_);
    const std::vector<Index> cut_implied = cutImpliedIntegers();
    separators.setImpliedIntegers(cut_implied);
    separators.setImpliedBoundDomainFeedback(root_cut_inference_enabled_);
    // One separator call can outlast a short limit (rail507's cmir takes
    // seconds), so separation stops at the deadline too (#336).
    const Deadline separation_deadline = Deadline::after(timeLeft());
    separators.setDeadline(separation_deadline);
    // With the rows' bounds the loop has a store of its own: the tree's
    // separators keep probing's (#910).
    VariableBoundStore root_bounds;
    const VariableBoundStore* bounds = &vb_store_;
    double row_bound_work = 0.0;
    if (row_variable_bounds_) {
        root_bounds = vb_store_;
        if (vb_store_.numVUBs() == 0 && vb_store_.numVLBs() == 0) {
            root_bounds.init(problem_.num_cols);
        }
        // Read with the types the separators see, as NodeCutSeparator does.
        const std::uint64_t ticks =
            cut_implied.empty() ? root_bounds.addFromRows(problem_, separation_deadline)
                                : root_bounds.addFromRows(withIntegerColumns(problem_, cut_implied),
                                                          separation_deadline);
        row_bound_work = static_cast<double>(ticks) * 1e-6;
        total_work += row_bound_work;
        bounds = &root_bounds;
        if (verbose_) {
            log_.log("Row variable bounds: %d upper, %d lower\n", root_bounds.numVUBs(),
                     root_bounds.numVLBs());
        }
    }
    if (bounds->numVUBs() > 0 || bounds->numVLBs() > 0) {
        separators.setVariableBoundStore(bounds);
    }
    if (isCliqueTableEnabled()) {
        // Attach even when the table is still empty: cuts extracted during the
        // rounds below can populate it for later rounds.
        separators.setCliqueTable(&clique_table_);
    }
    CutSeparationStats total_family_stats;
    CutManager cut_manager;
    cut_manager.setMode(cut_effort_mode_);
    cut_manager.setBaseLimits(max_cut_rounds_, max_cuts_per_round_);
    RootCutLimits root_limits = getRootCutLimits();
    // The near-orthogonal selection always takes HiGHS's stall rule with it, and
    // in the Auto mode its round limit unless limits are set. In HiGHS a restart
    // inside evaluateRootNode keeps that limit, lowered to the rounds done so
    // far unless the loop was cut short (stall == -1), and a later root has
    // none; here each loop has the limit of the problem it runs on (#874).
    std::optional<RootCutStall> stall;
    if (orthogonal_selection) {
        stall.emplace(lp.getPrimalValues(), lp.getObjective());
        if (!root_cut_limits_set_ && cut_effort_mode_ == CutEffortMode::Auto) {
            root_limits.rounds = treeSizeRootRounds(problem_);
        }
    }
    cut_manager.setRootLimits(root_limits);
    cut_manager.setRootRetryBackoff(root_cut_retry_backoff_);
    cut_manager.setBudgets(cut_per_node_work_budget_, cut_per_round_work_budget_,
                           cut_global_work_budget_);
    cut_manager.resetNodeState(true, 0);
    enableFamilies(cut_manager, cut_family_config_);

    Int total_cuts = 0;
    Int rounds_done = 0;
    Real start_obj = lp.getObjective();
    const Index initial_rows = lp.numRows();
    const auto initial_basis = lp.getBasis();
    const bool remove_slack_cuts = rootCutRemovalActive();
    RootCutRows cut_rows(initial_rows);
    std::vector<RootCutBound> retained_bound_undo;
    std::vector<RootCutBound> proposed_bounds;
    std::optional<CliqueTable> initial_cliques;
    const auto initial_clique_stats = clique_stats_;
    const bool inactive_propagation = root_inactive_cut_propagation_enabled_;
    const bool propagate_base_rows = root_cut_propagation_enabled_ || root_cut_inference_enabled_;
    Index next_inactive_cut = 0;
    auto setRootBounds = [&](const RootCutBound& bound) {
        problem_.col_lower[bound.col] = bound.lower;
        problem_.col_upper[bound.col] = bound.upper;
        certificate_problem->col_lower[bound.col] = bound.lower;
        certificate_problem->col_upper[bound.col] = bound.upper;
    };
    auto backOutRound = [&](Index keep_rows, std::span<const BasisStatus> basis,
                            std::span<const RootCutBound> staged_bounds) {
        setLpTimeLimit(lp, timeLeft());
        const auto restored =
            backOutRootCutRound(lp, keep_rows, basis, certificate_problem, staged_bounds);
        setLpTimeLimit(lp, -1.0);
        if (restored.status == Status::TimeLimit) {
            lp.setBasis(basis);  // the stopped solve may have left another one
            ++cut_stats_.root_back_outs_timed_out;
        }
        total_lp_iters += restored.iterations;
        total_work += restored.work_units;
        return restored.status;
    };
    // The optimum from before a round whose back-out ran out of time. The
    // basis of that optimum is in `lp`, and solving it again could take as long
    // as the root LP did, if the warm check sends it to a cold start (#1212).
    std::optional<CutRoot> point_before;
    const auto rootObjective = [&] {
        return point_before ? point_before->objective : lp.getObjective();
    };
    Int stagnation_rounds = 0;
    double cut_node_work = row_bound_work;
    Int propagation_visits_left = root_cut_propagation_row_budget_;
    const bool limit_propagation_visits = propagation_visits_left > 0;
    auto recordPropagationWork = [&](Int visits, const DomainPropagationWork& work,
                                     std::uint64_t cutoff_nonrow_work) {
        auto& stats = cut_stats_.root_cut_inference;
        stats.rows.visits += work.rows.visits;
        stats.cliques.visits += work.cliques.visits;
        stats.implications.visits += work.implications.visits;
        stats.inactive_cuts.visits += work.inactive_cuts.visits;
        cut_stats_.root_cut_propagation_row_visits +=
            static_cast<std::uint64_t>(visits) - work.cliques.visits - work.implications.visits -
            work.inactive_cuts.visits - cutoff_nonrow_work;
        if (!limit_propagation_visits || visits == 0) {
            return false;
        }
        propagation_visits_left -= visits;
        const bool exhausted = propagation_visits_left == 0;
        cut_stats_.root_cut_propagation_budget_exhaustions += exhausted;
        return exhausted;
    };
    std::optional<RootCutoffFeedback> cutoff_feedback;
    if (certificate_problem != nullptr && std::isfinite(cutoff)) {
        cutoff_feedback.emplace(problem_, cutoff);
    }
    const bool scheduled_root = propagation_scheduler_enabled_ &&
                                (propagate_base_rows || inactive_propagation || cutoff_feedback);
    PropagationScheduler schedule_history;
    std::span<const Real> guide;
    bool cutoff_changed = false;

    const Int round_limit =
        max_cut_rounds_ > 0 && root_limits.rounds > 0 ? root_limits.rounds : max_cut_rounds_;
    // Whether the loop has used its share of the time limit: by the clock, or
    // in the deterministic mode by its LP and separation work, as a clock
    // would end the loop at a different round each run (#808).
    const auto cut_loop_start = Deadline::Clock::now();
    const bool share_by_clock = parallel_mode_ == ParallelMode::Opportunistic;
    const auto cutLoopWork = [&] {
        return cut_node_work + static_cast<double>(total_family_stats.work()) * 1e-6;
    };
    const auto timeShareUsed = [&] {
        if (root_limits.time_share <= 0.0 || root_cut_work_limit_ < kInf) {
            return false;
        }
        if (share_by_clock) {
            return std::chrono::duration<double>(Deadline::Clock::now() - cut_loop_start).count() >=
                   root_limits.time_share * time_limit_;
        }
        return cutLoopWork() >= root_limits.time_share * cut_share_seconds_ * kWorkUnitsPerSecond;
    };
    // Should the LP before a failed solve not re-solve either, go back to the LP
    // the cuts started from, whose point the caller still has.
    const auto backOutToStart = [&] {
        if (total_cuts == 0 && retained_bound_undo.empty()) {
            return;
        }
        for (auto it = retained_bound_undo.rbegin(); it != retained_bound_undo.rend(); ++it) {
            lp.setColBounds(it->col, it->lower, it->upper);
            setRootBounds(*it);
        }
        cut_stats_.root_cut_bound_tightenings_backed_out +=
            static_cast<Int>(retained_bound_undo.size());
        retained_bound_undo.clear();
        if (initial_cliques) {
            clique_table_ = std::move(*initial_cliques);
            clique_stats_ = initial_clique_stats;
        }
        cut_stats_.root_cut_inference.rows.tightenings = 0;
        cut_stats_.root_cut_inference.cliques.tightenings = 0;
        cut_stats_.root_cut_inference.implications.tightenings = 0;
        cut_stats_.root_cut_inference.inactive_cuts.tightenings = 0;
        backOutRound(initial_rows, initial_basis, {});
        cut_rows.clear();
        total_cuts = 0;
        rounds_done = 0;
        for (auto& family : total_family_stats.families) {
            family.installed = 0;
        }
    };
    for (Int round = 0; round < round_limit; ++round) {
        const auto policy = cut_manager.beginRound(round, true, 0, cut_node_work, total_work);
        if (!policy.run) {
            break;
        }
        // The deadline ends the loop before a round's separation (#336).
        if (timeLeft() <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: time limit reached, cut loop stopped\n", round + 1);
            }
            break;
        }
        if (lpIterationsLeft(total_lp_iters) <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: LP iteration limit reached, cut loop stopped\n",
                         round + 1);
            }
            break;
        }
        if (round > 0 && timeShareUsed()) {
            if (verbose_) {
                log_.log("  cut-round %d: root cut time share %g used, cut loop stopped\n",
                         round + 1, root_limits.time_share);
            }
            break;
        }
        if (round > 0 && cutLoopWork() >= root_cut_work_limit_) {
            if (verbose_) {
                log_.log("  cut-round %d: root cut work limit %g reached, cut loop stopped\n",
                         round + 1, root_cut_work_limit_);
            }
            break;
        }
        takeGpuPoint();

        separators.setConfig(familiesOfRound(cut_family_config_, policy));
        separators.setMaxCutsPerFamily(
            orthogonal_selection ? kPoolSoftLimit : std::max<Int>(1, policy.max_cuts_per_round));

        auto primals = lp.getPrimalValues();
        offerLpPoint(primals);

        if (isFeasibleMip(primals)) {
            break;
        }

        Real prev_obj = lp.getObjective();

        CutSeparationStats round_family_stats;
        // Every row of the root LP holds in the whole tree: the model's own
        // rows, plus the global cuts the rounds above added. Families that
        // substitute a nonbasic row logical (Gomory) need that to know their
        // cut is global rather than node-local.
        separators.setGlobalRowCount(lp.numRows());
        separators.setLpIterations(total_lp_iters);
        Int new_cuts = separators.separate(lp, problem_, primals, pool, round_family_stats, guide);

        // Fold the separation counters in before the early exits below, so the
        // reported per-family stats cover every round that actually separated,
        // including a final round that produced nothing.
        for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
            auto& dst = total_family_stats.families[fi];
            const auto& src = round_family_stats.families[fi];
            addSaturated(dst.attempted, src.attempted);
            addSaturated(dst.generated, src.generated);
            dst.accepted += src.accepted;
            dst.efficacy_sum += src.efficacy_sum;
            dst.time_seconds += src.time_seconds;
            dst.work += src.work;
            dst.strengthened += src.strengthened;
            dst.strengthened_coefs += src.strengthened_coefs;
            dst.strengthen_efficacy_gain += src.strengthen_efficacy_gain;
        }

        if (new_cuts == 0 && !root_cut_recheck_ && !orthogonal_selection && !inactive_propagation &&
            !cutoff_changed) {
            break;
        }
        // Past the deadline the round's cuts are not added: the re-solve
        // would get no time and be backed out (#336).
        if (timeLeft() <= 0.0) {
            if (verbose_) {
                log_.log("  cut-round %d: time limit reached after separation\n", round + 1);
            }
            break;
        }

        std::vector<Index> selected_indices;
        if (orthogonal_selection) {
            const std::uint64_t scan_before = pool.scanWork();
            selected_indices =
                pool.selectNearOrthogonal(primals, problem_.col_lower, problem_.col_upper);
            const double scan_work = static_cast<double>(pool.scanWork() - scan_before) * 1e-6;
            total_work += scan_work;
            cut_node_work += scan_work;
        } else if (root_cut_recheck_ || new_cuts > 0) {
            selected_indices =
                scheduled_root && !root_cut_recheck_
                    ? selectUninstalledRootCuts(pool, policy)
                    : selectRootCuts(pool, policy, primals, root_cut_recheck_, guide);
        }
        const auto inactive_cuts =
            inactive_propagation && certificate_problem != nullptr
                ? pool.inactiveGlobalCuts(std::min(policy.max_cuts_per_round,
                                                   std::max(1, certificate_problem->num_rows / 4)),
                                          selected_indices, &next_inactive_cut)
                : std::vector<const Cut*>{};
        if (selected_indices.empty() && inactive_cuts.empty() && !cutoff_changed) {
            break;
        }
        const bool propagate_root_cuts = propagate_base_rows || !inactive_cuts.empty();

        std::vector<Index> starts;
        std::vector<Index> col_indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::vector<const Cut*> selected_cuts;
        std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected_by_family{};
        const auto selected_total = static_cast<Int>(selected_indices.size());

        for (Index idx : selected_indices) {
            const auto& cut = pool[idx];

            starts.push_back(static_cast<Index>(col_indices.size()));
            for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                col_indices.push_back(cut.indices[k]);
                values.push_back(cut.values[k]);
            }
            lower.push_back(cut.lower);
            upper.push_back(cut.upper);
            selected_cuts.push_back(&cut);
            ++selected_by_family[static_cast<std::size_t>(cut.family)];
        }

        // Stage new clique entries alongside the cut rows. Merging can
        // subsume older cliques, so defer it until the round succeeds.
        const Index pre_round_cliques = clique_table_.numCliques();
        // Charged as the build is: only over the unlimited size.
        std::int64_t charged_reads = clique_table_.numReads();
        const auto chargeCliqueReads = [&] {
            if (conflict_graph_.numBinaries() > ConflictGraph::kUnlimitedBinaries) {
                total_work += static_cast<double>(clique_table_.numReads() - charged_reads) * 1e-6;
            }
            charged_reads = clique_table_.numReads();
        };
        if (isCliqueTableEnabled()) {
            for (const Cut* cut : selected_cuts) {
                clique_table_.extractFromCut(*cut, problem_, conflict_graph_,
                                             clique_table_probing_);
            }
            chargeCliqueReads();
        }
        const Index new_cliques = clique_table_.numCliques() - pre_round_cliques;

        Index cuts_this_round = static_cast<Index>(lower.size());

        if (certificate_problem != nullptr) {
            for (Index r = 0; r < cuts_this_round; ++r) {
                const Index start = starts[r];
                const Index end = (r + 1 < cuts_this_round)
                                      ? starts[r + 1]
                                      : static_cast<Index>(col_indices.size());
                const auto idx_span = std::span<const Index>(col_indices.data() + start,
                                                             static_cast<std::size_t>(end - start));
                const auto val_span = std::span<const Real>(values.data() + start,
                                                            static_cast<std::size_t>(end - start));
                appendCertificateRow(*certificate_problem, idx_span, val_span, lower[r], upper[r]);
                // A mirror used only for tree conflict learning must leave
                // the root cut budget and its stopping decisions unchanged.
                if (exact_refinement_mode_ != ExactRefinementMode::Off || propagate_base_rows ||
                    inactive_propagation || cutoff_feedback) {
                    const double mirror_work = static_cast<double>((end - start) + 1) * 1e-6;
                    total_work += mirror_work;
                    cut_node_work += mirror_work;
                }
            }
        }

        const auto pre_round_basis = lp.getBasis();
        if (cuts_this_round > 0) {
            lp.addRows(starts, col_indices, values, lower, upper);
        }

        proposed_bounds.clear();
        const Int row_limit = certificate_problem != nullptr ? certificate_problem->num_rows : 0;
        // A wide LP can cost more to scan than its row pass. Allow the two
        // scans and an initial row visit after reserving the usual base pass,
        // while still respecting the configured cumulative cap.
        const Int cutoff_reserve =
            scheduled_root && cutoff_feedback ? 2 * cutoffScanWork(lp.numCols()) + 1 : 0;
        const Int base_reserve = propagate_root_cuts ? row_limit - row_limit / 2 : 0;
        const Int round_limit = std::max(row_limit, base_reserve + cutoff_reserve);
        const Int visit_limit =
            limit_propagation_visits ? std::min(round_limit, propagation_visits_left) : round_limit;
        Int round_visits_left = visit_limit;
        DomainPropagationWork inference_work;
        if (propagate_root_cuts && certificate_problem != nullptr) {
            DomainPropagator propagator;
            propagator.load(*certificate_problem);
            // The mirror has exactly the rows in the LP. A full-pass visit
            // budget bounds the work even if rows keep waking one another.
            // Leave any propagation contradiction to the regular cut solve
            // and its back-out path.
            // Reserve part of the same cap for rows woken by cutoff deductions.
            Int global_limit = cutoff_feedback ? visit_limit - visit_limit / 2 : visit_limit;
            if (cutoff_reserve > 0) {
                global_limit = std::min(
                    {global_limit, base_reserve, std::max<Int>(1, visit_limit - cutoff_reserve)});
            }
            Int global_visits_left = global_limit;
            if (root_cut_inference_enabled_) {
                if (cliquePropagationActive()) {
                    propagator.setCliqueTable(&clique_table_);
                }
                if (implication_graph_.numImplications() > 0) {
                    propagator.setImplicationGraph(&implication_graph_);
                }
            }
            bool feasible;
            if (propagation_scheduler_enabled_) {
                const auto deadline = Deadline::after(timeLeft());
                feasible = propagator.propagateScheduled(global_visits_left, inference_work,
                                                         cut_stats_.root_propagation_schedule,
                                                         {.inactive = inactive_cuts,
                                                          .first_clique = pre_round_cliques,
                                                          .sweep_rows = propagate_base_rows,
                                                          .first_new_row = std::nullopt,
                                                          .deadline = &deadline,
                                                          .history = &schedule_history});
            } else if (root_cut_inference_enabled_ || !inactive_cuts.empty()) {
                feasible = propagator.propagateWithInactiveCuts(global_visits_left, inference_work,
                                                                inactive_cuts, pre_round_cliques,
                                                                propagate_base_rows);
            } else {
                feasible = propagator.propagateWithRowBudget(global_visits_left);
            }
            round_visits_left -= global_limit - global_visits_left;
            if (!feasible && !inactive_cuts.empty() && verbose_) {
                log_.log(
                    "  cut-round %d: root propagation found an empty domain, "
                    "discarding staged deductions\n",
                    round + 1);
            }
            if (feasible) {
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    const Real lb = propagator.getLower(j);
                    const Real ub = propagator.getUpper(j);
                    if (lb <= ub && (lb > problem_.col_lower[j] || ub < problem_.col_upper[j])) {
                        proposed_bounds.push_back({j, lb, ub});
                        lp.setColBounds(j, lb, ub);
                    }
                }
            }
        }
        const bool staged_lp_change = cuts_this_round > 0 || !proposed_bounds.empty();
        if (!staged_lp_change && !cutoff_changed) {
            recordPropagationWork(visit_limit - round_visits_left, inference_work, 0);
            // With no LP change, stop at this bounded window.
            break;
        }

        // A re-solve the deadline stops is backed out below like any other
        // that ends without an optimum.
        LpResult result{Status::Optimal, lp.getObjective(), 0};
        if (staged_lp_change) {
            if (round == root_cut_timeout_round_) {
                time_limit_ = 0.0;
            }
            setLpTimeLimit(lp, timeLeft());
            result = lp.solve();
            cut_stats_.root_solves_perturbed += lp.getDegeneracyStats().cost_perturbed;
            cut_stats_.root_solves_stall_perturbed +=
                lp.getDegeneracyStats().stall_cost_perturbations > 0;
            setLpTimeLimit(lp, -1.0);
        }
        cutoff_changed = false;
        total_lp_iters += result.iterations;
        total_work += result.work_units;
        cut_node_work += result.work_units;
        guide = {};
        DomainPropagationWork cutoff_work;
        if (result.status == Status::Optimal && cutoff_feedback) {
            const double work_left = std::min({cut_per_round_work_budget_ - result.work_units,
                                               cut_per_node_work_budget_ - cut_node_work,
                                               cut_global_work_budget_ - total_work});
            const auto deadline = Deadline::after(timeLeft());
            const RootCutoffInference scope{
                .first_new_row = lp.numRows() - cuts_this_round,
                .cliques = root_cut_inference_enabled_ && cliquePropagationActive() ? &clique_table_
                                                                                    : nullptr,
                .implications =
                    root_cut_inference_enabled_ && implication_graph_.numImplications() > 0
                        ? &implication_graph_
                        : nullptr};
            const auto feedback =
                scheduled_root
                    ? cutoff_feedback->updateScheduled(*certificate_problem, lp, round_visits_left,
                                                       cutoff_work, schedule_history, deadline,
                                                       cut_stats_, work_left, scope)
                    : cutoff_feedback->update(*certificate_problem, lp, round_visits_left, deadline,
                                              cut_stats_, work_left);
            total_lp_iters += feedback.iterations;
            total_work += feedback.work_units;
            cut_node_work += feedback.work_units;
            result.work_units += feedback.work_units;
            result.status = feedback.status;
            guide = cutoff_feedback->primals();
        }
        auto& inference = cut_stats_.root_cut_inference;
        const bool propagation_budget_exhausted =
            recordPropagationWork(visit_limit - round_visits_left, inference_work,
                                  cutoff_work.objective.visits + cutoff_work.reduced_cost.visits +
                                      cutoff_work.cliques.visits + cutoff_work.implications.visits);

        if (result.status != Status::Optimal) {
            clique_table_.truncate(pre_round_cliques);
            // Back the round out. Left in, its rows keep the LP in a state
            // with no optimal point, and the root solution must be one (#240:
            // root rounding took a column far outside its bounds). The cuts
            // are valid, so a failed solve is numerical or out of time, not a
            // proof of infeasibility; the LP of the previous round is the safe
            // one to continue from.
            cut_stats_.root_cut_bound_tightenings_backed_out +=
                static_cast<Int>(proposed_bounds.size());
            const Status restored =
                backOutRound(lp.numRows() - cuts_this_round, pre_round_basis, proposed_bounds);
            if (restored == Status::TimeLimit) {
                point_before = CutRoot{prev_obj, std::move(primals)};
            } else if (restored != Status::Optimal) {
                backOutToStart();
            }
            ++cut_stats_.root_rounds_backed_out;
            if (verbose_) {
                log_.log("  cut-round %d: LP status %d after adding cuts, round backed out\n",
                         round + 1, static_cast<int>(result.status));
            }
            break;
        }

        if (new_cliques > 0) {
            if (!initial_cliques) {
                initial_cliques = clique_table_;
                initial_cliques->truncate(pre_round_cliques);
            }
            clique_table_.mergeAndSubsume(pre_round_cliques);
            chargeCliqueReads();
            clique_stats_.cliques_from_cuts += new_cliques;
            clique_stats_.num_cliques = clique_table_.numCliques();
            clique_stats_.num_literals = clique_table_.numLiterals();
            clique_stats_.truncated = clique_table_.truncated();
        }
        for (const auto& bound : proposed_bounds) {
            const Index j = bound.col;
            retained_bound_undo.push_back({j, problem_.col_lower[j], problem_.col_upper[j]});
            setRootBounds(bound);
        }
        if (!proposed_bounds.empty()) {
            inference.rows.tightenings += inference_work.rows.tightenings;
            inference.cliques.tightenings += inference_work.cliques.tightenings;
            inference.implications.tightenings += inference_work.implications.tightenings;
            inference.inactive_cuts.tightenings += inference_work.inactive_cuts.tightenings;
        }
        if (root_cut_recheck_ || orthogonal_selection || inactive_propagation || scheduled_root ||
            cut_family_config_.aggregate) {
            pool.markInstalled(selected_indices);
        }
        if (remove_slack_cuts) {
            cut_rows.append(pool, selected_indices);
        }
        total_cuts += cuts_this_round;
        rounds_done = round + 1;
        Real new_obj = result.objective;
        recordLurkingBounds(lp, new_obj);
        Real improvement = std::abs(new_obj - prev_obj);
        const Real orthogonality = averageOrthogonality(selected_cuts);

        // The separation counters were folded in earlier. This round's selected
        // rows now have a successful LP solve and count as installed.
        for (std::size_t fi = 0; fi < total_family_stats.families.size(); ++fi) {
            auto& src = round_family_stats.families[fi];
            total_family_stats.families[fi].installed += selected_by_family[fi];
            if (selected_total > 0 && selected_by_family[fi] > 0) {
                src.lp_delta += improvement * static_cast<Real>(selected_by_family[fi]) /
                                static_cast<Real>(selected_total);
            }
            total_family_stats.families[fi].lp_delta += src.lp_delta;
        }
        if (cuts_this_round > 0) {
            cut_manager.recordRound(round_family_stats, selected_by_family, improvement,
                                    orthogonality, result.work_units, true, 0, root_cut_recheck_);
        }

        const auto new_primals = lp.getPrimalValues();
        if (scheduled_root && !guide.empty()) {
            const Real candidate = heuristic_detail::computeObjective(problem_, guide);
            if (candidate < incumbent && isAcceptableIncumbent(guide)) {
                incumbent = candidate;
                best_solution.assign(guide.begin(), guide.end());
                solution_pool.submit({best_solution, incumbent}, "root_cutoff_feedback", 0);
                cutoff_feedback->strengthenCutoff(candidate);
                cutoff_changed = true;
            }
        }
        pool.ageAll(new_primals, 1e-4, guide);
        pool.purge(orthogonal_selection ? kPoolAgeLimit : 10,
                   inactive_propagation ? &next_inactive_cut : nullptr);
        if (remove_slack_cuts) {
            const auto aged = cut_rows.ageRows(lp, certificate_problem, pool, timeLeft());
            total_lp_iters += aged.iterations;
            total_work += aged.work_units;
            cut_node_work += aged.work_units;
        }

        if (verbose_) {
            log_.log(
                "  cut-round %d: selected=%d lp_delta=%.3e ortho=%.3f "
                "reopt_work=%.1f policy={%s}\n",
                round + 1, selected_total, improvement, orthogonality, result.work_units,
                cut_manager.summarizeState().c_str());
            if (propagate_root_cuts) {
                log_.log("  cut-round %d propagation: tightened=%d bound=%.10e\n", round + 1,
                         static_cast<Int>(proposed_bounds.size()), log_obj_sign_ * new_obj);
            }
        }

        if (propagation_budget_exhausted || result.work_units > cut_per_round_work_budget_) {
            break;
        }
        const bool retained_cutoff_bounds =
            !guide.empty() &&
            (cutoff_work.rows.tightenings > 0 || cutoff_work.objective.tightenings > 0 ||
             cutoff_work.reduced_cost.tightenings > 0 || cutoff_work.cliques.tightenings > 0 ||
             cutoff_work.implications.tightenings > 0);
        if (stall) {
            if (stall->record(new_primals, new_obj)) {
                cut_stats_.root_loop_stalled = true;
                if (verbose_) {
                    log_.log("  cut-round %d: stalled, cut loop stopped\n", round + 1);
                }
                break;
            }
        } else if (scheduled_root && (cuts_this_round > 0 || !proposed_bounds.empty() ||
                                      retained_cutoff_bounds || cutoff_changed)) {
            stagnation_rounds = 0;
        } else if (cuts_this_round > 0) {
            stagnation_rounds = improvement < kCutImprovementTol ? stagnation_rounds + 1 : 0;
            if (stagnation_rounds >= 2) {
                break;
            }
        }
        if (cut_node_work >= cut_per_node_work_budget_) {
            break;
        }
        if (total_work >= cut_global_work_budget_) {
            break;
        }
    }

    // The last root's cuts that this one's LP point violates go in now, in one
    // re-solve (#958). Before the loop they kept it from the stronger cuts of the
    // smaller model: it ended at a weaker bound on mik-250-20-75-4. They go
    // through the pool like a round's, so that the slack ones can leave.
    if (!restart_cuts.empty() && round_limit > 0 && timeLeft() > 0.0 &&
        lp.getStatus() == Status::Optimal) {
        const Index rows_before = lp.numRows();
        const auto basis_before = lp.getBasis();
        const Real obj_before = lp.getObjective();
        auto primals = lp.getPrimalValues();
        const std::uint64_t scan_before = pool.scanWork();
        std::vector<Index> carried;
        std::vector<Index> starts;
        std::vector<Index> col_indices;
        std::vector<Real> values;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (const SparseRow& row : restart_cuts) {
            Cut cut{.indices = row.indices,
                    .values = row.values,
                    .lower = row.lower,
                    .upper = row.upper};
            const Real norm = std::sqrt(
                std::inner_product(cut.values.begin(), cut.values.end(), cut.values.begin(), 0.0));
            cut.efficacy = std::max(0.0, cutViolation(cut, primals)) / norm;
            if (!pool.addCut(std::move(cut))) {
                continue;
            }
            carried.push_back(pool.size() - 1);
            starts.push_back(static_cast<Index>(col_indices.size()));
            col_indices.insert(col_indices.end(), row.indices.begin(), row.indices.end());
            values.insert(values.end(), row.values.begin(), row.values.end());
            lower.push_back(row.lower);
            upper.push_back(row.upper);
            if (certificate_problem != nullptr) {
                appendCertificateRow(*certificate_problem, row.indices, row.values, row.lower,
                                     row.upper);
            }
        }
        total_work += static_cast<double>(pool.scanWork() - scan_before) * 1e-6;
        Status status = Status::Optimal;
        if (!carried.empty()) {
            lp.addRows(starts, col_indices, values, lower, upper);
            if (root_cut_timeout_round_ == kCarriedCutsRound) {
                time_limit_ = 0.0;
            }
            setLpTimeLimit(lp, timeLeft());
            const LpResult result = lp.solve();
            cut_stats_.root_solves_perturbed += lp.getDegeneracyStats().cost_perturbed;
            cut_stats_.root_solves_stall_perturbed +=
                lp.getDegeneracyStats().stall_cost_perturbations > 0;
            setLpTimeLimit(lp, -1.0);
            total_lp_iters += result.iterations;
            total_work += result.work_units;
            status = result.status;
        }
        if (status != Status::Optimal) {
            // As for a round: the cuts are valid, so this is the LP's failure.
            const Status restored = backOutRound(rows_before, basis_before, {});
            if (restored == Status::TimeLimit) {
                point_before = CutRoot{obj_before, std::move(primals)};
            } else if (restored != Status::Optimal) {
                backOutToStart();
            }
            carried.clear();
            ++cut_stats_.root_rounds_backed_out;
        } else if (!carried.empty()) {
            pool.markInstalled(carried);
            if (remove_slack_cuts) {
                cut_rows.append(pool, carried);
            }
            total_cuts += static_cast<Int>(carried.size());
            recordLurkingBounds(lp, lp.getObjective());
        }
        root_restart_stats_.cuts_carried += static_cast<Int>(carried.size());
        if (verbose_) {
            log_.log("Root cuts carried over: %d of %d, obj %.10e -> %.10e%s\n",
                     static_cast<Int>(carried.size()), static_cast<Int>(restart_cuts.size()),
                     log_obj_sign_ * obj_before, log_obj_sign_ * rootObjective(),
                     status != Status::Optimal ? " (backed out)" : "");
        }
    }

    if (remove_slack_cuts && (cut_rows.size() > 0 || cut_rows.numRemoved() > 0)) {
        const Index before = cut_rows.size();
        if (lp.getStatus() == Status::Optimal) {
            const auto result = cut_rows.removeSlack(lp, certificate_problem, timeLeft());
            total_lp_iters += result.iterations;
            total_work += result.work_units;
        }
        slack_cuts = SlackCutPool(cut_rows.removedCuts());
        cut_stats_.root_cuts_removed = cut_rows.numRemoved();
        if (verbose_) {
            log_.log("Slack root cuts: %d removed, %d of them after the last round, %d rows left\n",
                     cut_rows.numRemoved(), before - cut_rows.size(), cut_rows.size());
        }
    }

    if (verbose_ && rounds_done > 0) {
        logRootCutFamilies(total_family_stats, cut_manager, rounds_done, total_cuts, start_obj,
                           rootObjective());
    }

    cut_stats_.root_rounds += rounds_done;
    cut_stats_.root_cuts_added += total_cuts;
    cut_stats_.root_cut_bound_tightenings += static_cast<Int>(retained_bound_undo.size());
    if (verbose_) {
        logRootCutPropagation(propagate_base_rows, inactive_propagation,
                              cutoff_feedback.has_value());
    }
    root_cut_family_stats_ = total_family_stats;

    if (total_cuts == 0 && retained_bound_undo.empty()) {
        return std::nullopt;
    }
    if (lp.getStatus() == Status::Optimal) {
        return CutRoot{lp.getObjective(), lp.getPrimalValues()};
    }
    return point_before;
}

}  // namespace mipx
