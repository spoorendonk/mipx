// Probing at the root, under a cutoff too, and what it implies.

#include "../heuristics/common.h"
#include "mip_solver_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

namespace {

// The share of the integer columns whose fixing calls for a restart
// (wantRootRestart()), taken over for the rows: both restarts cost the same.
constexpr Real kMinBigMShrink = 0.025;

}  // namespace

std::optional<CutoffProbingStats> MipSolver::probeRootUnderCutoff(
    std::span<const Real> primals, Real cutoff, bool continuous_bounds, std::vector<Real>& lower,
    std::vector<Real>& upper, double& total_work) {
    std::vector<Index> candidates;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isBinaryColumn(problem_, j) && !isIntegral(primals[j], kIntTol)) {
            candidates.push_back(j);
        }
    }
    auto& sum = cutoff_probing_stats_.probing;
    const std::uint64_t spent = sum.work;
    if (candidates.empty() ||
        (cutoff_probing_work_limit_ > 0 && spent >= cutoff_probing_work_limit_)) {
        return std::nullopt;
    }
    const auto stats = probeUnderCutoff(
        problem_, candidates, cutoff, lower, upper,
        {.work_limit = cutoff_probing_work_limit_ > 0 ? cutoff_probing_work_limit_ - spent : 0,
         .deadline = Deadline::after(timeLeft()),
         .continuous_bounds = continuous_bounds});
    ++cutoff_probing_stats_.passes;
    sum.variables_probed += stats.variables_probed;
    sum.infeasible_up += stats.infeasible_up;
    sum.infeasible_down += stats.infeasible_down;
    sum.columns_fixed += stats.columns_fixed;
    sum.implications += stats.implications;
    sum.work += stats.work;
    sum.stopped_at_work_limit = stats.stopped_at_work_limit;
    sum.stopped_at_deadline = stats.stopped_at_deadline;
    sum.infeasible = stats.infeasible;
    total_work += static_cast<double>(stats.work) * kProbingWorkUnit;
    return stats;
}

ObjectiveLattice MipSolver::currentObjectiveLattice() const {
    const ObjectiveLattice lattice =
        detectObjectiveLattice(problem_, /*accept_implied=*/objective_integrality_enabled_);
    return lattice.detected() ? lattice : objective_lattice_;
}

void MipSolver::updateObjectiveLattice() {
    if (!objective_integrality_enabled_) {
        return;
    }
    const ObjectiveLattice before = objective_lattice_;
    objective_lattice_ = currentObjectiveLattice();
    if (verbose_ && objective_lattice_.scale != before.scale) {
        log_.log(
            "Objective integral: improvements by multiples of %g (implied integer columns: %d by "
            "an equation, %d at a best solution)\n",
            objective_lattice_.scale, objective_lattice_.implied_by_equation,
            objective_lattice_.implied_at_best);
    }
}

Real MipSolver::recordBigMShrink(std::span<const Real> lower, std::span<const Real> upper,
                                 double& total_work) {
    const auto start = SolveClock::now();
    auto& stats = cutoff_probing_stats_;
    // It shares the work limit of the passes.
    const std::uint64_t spent = stats.probing.work;
    if (cutoff_probing_work_limit_ > 0 && spent >= cutoff_probing_work_limit_) {
        return 0.0;
    }
    const BigMShrink shrink = measureBigMShrink(
        problem_, lower, upper,
        {.work_limit = cutoff_probing_work_limit_ > 0 ? cutoff_probing_work_limit_ - spent : 0,
         .deadline = Deadline::after(timeLeft())});
    stats.probing.work += shrink.work;
    total_work += static_cast<double>(shrink.work) * kProbingWorkUnit;
    if (shrink.columns_narrowed == 0) {
        return 0.0;
    }
    if (stats.big_m.columns_narrowed == 0 || shrink.shrink > stats.big_m.shrink) {
        stats.big_m = shrink;
    }
    const double seconds = std::chrono::duration<double>(SolveClock::now() - start).count();
    stats.big_m_seconds += seconds;
    if (verbose_) {
        log_.log(
            "Cutoff probing: continuous bounds: %d columns narrowed (%d made finite, the others by "
            "%.1f%%), smaller big-M in %d of %d rows, shrink %.2f%%%s, %.3fs\n",
            shrink.columns_narrowed, shrink.columns_made_finite, 100.0 * shrink.width_share,
            shrink.rows, problem_.num_rows, 100.0 * shrink.shrink,
            shrink.shrink >= kMinBigMShrink ? " (enough)"
            : shrink.complete               ? ""
                                            : " (cut by a limit)",
            seconds);
    }
    return shrink.shrink;
}

bool MipSolver::bigMRestartDue() const {
    return cutoff_probing_stats_.big_m_shrink_kept >= kMinBigMShrink &&
           root_restart_stats_.for_big_ms == 0;
}

MipSolver::CutoffProbingOutcome MipSolver::runRootCutoffProbing(DualSimplexSolver& lp,
                                                                Real incumbent, RootRelaxation root,
                                                                double& total_work) {
    auto& total = cutoff_probing_stats_;
    const auto start = SolveClock::now();
    const auto finish = [&](CutoffProbingOutcome outcome) {
        total.time_seconds += std::chrono::duration<double>(SolveClock::now() - start).count();
        total.bound_after = root.bound;
        total.incumbent_optimal = outcome == CutoffProbingOutcome::IncumbentOptimal;
        return outcome;
    };
    if (total.bound_before == -kInf) {  // A pass before the cuts sets no bound.
        total.bound_before = root.bound;
    }

    const auto lattice = currentObjectiveLattice();
    std::vector<Real> lower;
    std::vector<Real> upper;
    const auto pass =
        probeRootUnderCutoff(root.primals, probingCutoff(lattice, incumbent),
                             cutoff_probing_continuous_bounds_, lower, upper, total_work);
    if (!pass) {
        return finish(CutoffProbingOutcome::Unchanged);
    }
    const CutoffProbingStats& stats = *pass;
    if (stats.infeasible) {
        return finish(CutoffProbingOutcome::IncumbentOptimal);
    }
    // A pass that fixes no column leaves the root as it was (#772). The
    // integer bounds such a pass only tightens did not move the root bound in
    // #763's held-out check, yet changed the tree's path there and lost. One
    // that makes the big-Ms smaller is worth a restart (#1179).
    const Real big_m_shrink =
        cutoff_probing_continuous_bounds_ ? recordBigMShrink(lower, upper, total_work) : 0.0;
    if (stats.columns_fixed == 0 && big_m_shrink < kMinBigMShrink) {
        return finish(CutoffProbingOutcome::Unchanged);
    }

    std::vector<Index> tightened;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (lower[j] > problem_.col_lower[j] || upper[j] < problem_.col_upper[j]) {
            tightened.push_back(j);
        }
    }
    if (tightened.empty()) {
        return finish(CutoffProbingOutcome::Unchanged);
    }
    const auto apply = [&] {
        for (const Index j : tightened) {
            std::swap(problem_.col_lower[j], lower[j]);
            std::swap(problem_.col_upper[j], upper[j]);
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
        }
    };
    apply();
    const auto result = lp.solve();
    total.lp_iterations += result.iterations;
    total_work += result.work_units;
    if (result.status == Status::Infeasible) {
        return finish(CutoffProbingOutcome::IncumbentOptimal);
    }
    if (result.status != Status::Optimal) {
        // The root point may lie outside the new bounds, so without its
        // successor go back to the old ones.
        apply();
        lp.setBasis(root.basis);
        return finish(CutoffProbingOutcome::Unchanged);
    }
    total.columns_tightened += static_cast<Int>(tightened.size());
    total.big_m_shrink_kept = std::max(total.big_m_shrink_kept, big_m_shrink);
    root.bound = result.objective;
    root.primals = lp.getPrimalValues();
    root.basis = lp.getBasis();
    root.reduced_costs = lp.getReducedCosts();
    return finish(result.objective >= lattice.pruneBound(incumbent)
                      ? CutoffProbingOutcome::IncumbentOptimal
                      : CutoffProbingOutcome::Refreshed);
}

bool MipSolver::runRootProbing(const OverheadBudget::Phase* phase) {
    probing_stats_ = {};
    probing_stats_.enabled = true;
    probing_stats_.systematic = systematic_probing_enabled_;

    ProbingConfig config;
    config.max_rounds = probing_max_rounds_;
    config.max_probes_per_round = probing_max_probes_per_round_;
    config.time_limit = std::min(probing_time_limit_, timeLeft());
    config.detect_equivalences = true;
    // Domination detection is O(n^2) and its output is not yet consumed by
    // branching/presolve, so leave it off by default.
    config.detect_dominated = false;
    config.learn_vubs = probing_variable_bounds_;
    config.learn_implications = probing_implications_;
    config.work_limit = probing_work_limit_;
    if (systematic_probing_enabled_) {
        config.max_probes_per_round = systematic_probing_max_pairs_;
        config.systematic_rows_per_branch = systematic_probing_rows_per_branch_;
        config.learn_implications = true;
        config.learn_vubs = false;
        config.work_limit = 0;
        if (phase != nullptr) {
            if (!phase->canStart()) {
                probing_stats_.stopped_by_learning_allowance =
                    phase->work_left == 0 || phase->allowance_deadline;
                return false;
            }
            config.deadline = phase->deadline;
            if (!root_learning_overhead_.timed) {
                config.time_limit = kInf;
            }
            config.max_probes_per_round = static_cast<Int>(
                std::min<std::uint64_t>(config.max_probes_per_round, phase->work_left));
        }
    }

    ProbingEngine engine;
    auto stats = engine.probe(problem_, implication_graph_, vb_store_, config);
    if (stats.skipped_unsupported_domains) {
        probing_stats_ = {};
        return false;
    }

    probing_stats_.variables_probed = stats.variables_probed;
    probing_stats_.stopped_by_learning_allowance =
        phase != nullptr &&
        ((phase->allowance_deadline && stats.stopped_at_deadline) ||
         (phase->work_left < static_cast<std::uint64_t>(systematic_probing_max_pairs_) &&
          stats.stopped_at_probe_limit));
    probing_stats_.branches_probed = stats.branches_probed;
    probing_stats_.row_visits = stats.row_visits;
    probing_stats_.implication_candidates = stats.implication_candidates;
    probing_stats_.fixings_found = stats.fixings_found;
    probing_stats_.implications_found = stats.implications_found;
    probing_stats_.vubs_found = stats.vubs_found;
    probing_stats_.vlbs_found = stats.vlbs_found;
    probing_stats_.equivalences_found = stats.equivalences_found;
    probing_stats_.rounds = stats.rounds;
    probing_stats_.time_seconds = stats.time_seconds;
    probing_stats_.work = stats.work;
    probing_stats_.stopped_at_work_limit = stats.stopped_at_work_limit;
    if (conflicts_enabled_ && num_threads_ <= 1) {
        // The pass visits each branch once, with an empty pool at the root.
        for (const auto& branch : engine.checkedConflicts()) {
            auto clause = acquireConflictClause();
            clause.literals.push_back(branch);
            clause.lbd = 1;
            ++probing_stats_.checked_conflicts_published;
            publishConflict(std::move(clause), ConflictSource::RootProbe);
        }
    }

    // Probing proved infeasibility (both branches of some probe were
    // infeasible). This deduction is sound because propagation only tightens
    // valid bounds, so report it to the caller.
    if (stats.infeasible) {
        if (verbose_) {
            log_.log("Probing detected infeasibility.\n");
        }
        return true;
    }

    // Apply fixings discovered by probing.
    Int fixings_applied = 0;
    for (const auto& [var, val] : engine.fixings()) {
        if (var >= 0 && var < problem_.num_cols) {
            problem_.col_lower[var] = val;
            problem_.col_upper[var] = val;
            ++fixings_applied;
        }
    }

    // Without a fixing, implications alone slowed or misled the tree on every
    // instance of #762's panel they changed, so leave the solve as it is
    // without probing.
    if (!systematic_probing_enabled_ && fixings_applied == 0) {
        implication_graph_ = {};
    }

    if (verbose_ && (stats.variables_probed > 0)) {
        log_.log(
            "Probing: %d vars probed, %d fixings, %d implications, "
            "%d VUBs, %d VLBs, %d equivalences, %d rounds, %.3fs, work=%llu%s\n",
            stats.variables_probed, fixings_applied, stats.implications_found, stats.vubs_found,
            stats.vlbs_found, stats.equivalences_found, stats.rounds, stats.time_seconds,
            static_cast<unsigned long long>(stats.work),
            stats.stopped_at_work_limit ? " (limit)" : "");
    }

    return false;
}

bool MipSolver::applyProbingImplications(DualSimplexSolver& lp, std::vector<Real>& lower,
                                         std::vector<Real>& upper, std::vector<Index>& touched,
                                         NodeWorkStats& stats) const {
    // The path bounds are already installed. New fixings extend the same
    // list, so they wake their own implications and are restored at the next node.
    for (std::size_t i = 0; i < touched.size(); ++i) {
        const Index col = touched[i];
        if (lower[col] < 1.0 && upper[col] > 0.0) {
            continue;
        }
        for (const auto& [target, value] : implication_graph_.implications(col, lower[col] >= 1)) {
            const Real bound = value ? 1.0 : 0.0;
            if (lower[target] > bound || upper[target] < bound) {
                ++stats.probing_implication_cutoffs;
                return false;
            }
            if (lower[target] == bound && upper[target] == bound) {
                continue;
            }
            lower[target] = bound;
            upper[target] = bound;
            lp.setColBounds(target, bound, bound);
            touched.push_back(target);
            ++stats.probing_implication_fixings;
        }
    }
    return true;
}

void MipSolver::findCliqueSeeds() {
    clique_seeds_.clear();
    if (!node_clique_propagation_ || !cliquePropagationActive()) {
        return;
    }
    std::vector<Index> fixed;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_lower[j] == problem_.col_upper[j] &&
            !(clique_table_.cliquesOf({j, false}).empty() &&
              clique_table_.cliquesOf({j, true}).empty())) {
            fixed.push_back(j);
        }
    }
    auto lower = problem_.col_lower;
    auto upper = problem_.col_upper;
    auto touched = fixed;
    CliquePropagation cliques;
    cliques.reset(clique_table_, problem_.num_cols);
    if (!cliques.propagate(clique_table_, lower, upper, touched) || !cliques.fixings().empty()) {
        clique_seeds_ = std::move(fixed);
    }
}

}  // namespace mipx
