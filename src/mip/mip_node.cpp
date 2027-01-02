// One node: propagation, its LP, its cuts, its fixings, its branching.

#include "../heuristics/common.h"
#include "conflict_ray.h"
#include "mip_solver_internal.h"
#include "mipx/bound_conflict.h"
#include "mipx/cut_pool.h"
#include "mipx/work_units.h"
#include "node_cuts.h"
#include "root_cutoff_feedback.h"
#include "slack_cuts.h"
#include "tree_rows.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

namespace {

/// Count binary, general-integer, and continuous variables.
/// An integer variable with bounds [0,1] is reported as binary.
void countVarTypes(const LpProblem& problem, Int& n_binary, Int& n_integer, Int& n_continuous) {
    n_binary = n_integer = n_continuous = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous) {
            ++n_continuous;
        } else {
            if (isBinaryColumn(problem, j)) {
                ++n_binary;
            } else {
                ++n_integer;
            }
        }
    }
}

}  // namespace

void MipSolver::refreshTreePresolveProfile() {
    countVarTypes(problem_, model_binary_vars_, model_general_integer_vars_,
                  model_continuous_vars_);
    tree_presolve_binary_lite_profile_active_ =
        tree_presolve_auto_tuning_enabled_ && model_binary_vars_ > 0 &&
        model_general_integer_vars_ == 0 && model_continuous_vars_ == 0 &&
        problem_.num_cols <= kTreePresolveBinaryLiteMaxCols &&
        problem_.num_rows <= kTreePresolveBinaryLiteMaxRows;
}

MipTreePresolveStats MipSolver::treePresolveStatsSnapshot() const {
    std::lock_guard<std::mutex> lock(tree_presolve_stats_mutex_);
    return tree_presolve_stats_;
}

void MipSolver::mergeTreePresolveStatsDelta(const MipTreePresolveStats& delta) {
    std::lock_guard<std::mutex> lock(tree_presolve_stats_mutex_);
    tree_presolve_stats_.attempts += delta.attempts;
    tree_presolve_stats_.runs += delta.runs;
    tree_presolve_stats_.skipped += delta.skipped;
    tree_presolve_stats_.infeasible += delta.infeasible;
    tree_presolve_stats_.activity_tightenings += delta.activity_tightenings;
    tree_presolve_stats_.reduced_cost_tightenings += delta.reduced_cost_tightenings;
    tree_presolve_stats_.lp_resolves += delta.lp_resolves;
    tree_presolve_stats_.lp_delta += delta.lp_delta;
}

bool MipSolver::propagateNode(DomainPropagator& dp) {
    const Int before = dp.numObjectiveTightenings();
    const auto cliques_before = dp.numCliqueTightenings();
    const bool ok = dp.propagate();
    if (const auto tightened = dp.numCliqueTightenings() - cliques_before; tightened > 0) {
        clique_node_tightenings_.fetch_add(tightened, std::memory_order_relaxed);
    }
    const Int tightened = dp.numObjectiveTightenings() - before;
    if (tightened > 0) {
        obj_prop_node_tightenings_.fetch_add(tightened, std::memory_order_relaxed);
    }
    if (!ok && dp.objectiveInfeasible()) {
        obj_prop_node_infeasible_.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

void MipSolver::countProbeBudgetIterations(Int iterations) {
    if (!branching_rule_.strongBranchLpBudgetEnabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(branching_mutex_);
    probe_budget_iterations_ += iterations;
    branching_rule_.setSpentLpIterations(probe_budget_iterations_,
                                         branching_stats_.strong_branch_probe_iters);
}

void MipSolver::mergeNodeWorkStats(const NodeWorkStats& stats) {
    lp_stats_.node_bound_apply_seconds += stats.bound_apply_seconds;
    lp_stats_.node_basis_set_seconds += stats.basis_set_seconds;
    lp_stats_.node_lp_solve_seconds += stats.lp_solve_seconds;
    lp_stats_.nodes_solved += stats.nodes_solved;
    lp_stats_.warm_starts += stats.warm_starts;
    lp_stats_.cold_starts += stats.cold_starts;
    lp_stats_.pre_lp_propagation_calls += stats.pre_lp_propagation_calls;
    lp_stats_.pre_lp_propagation_pruned += stats.pre_lp_propagation_pruned;
    lp_stats_.pre_lp_propagation_fixings += stats.pre_lp_propagation_fixings;
    lp_stats_.node_lp_iterations += stats.node_lp_iterations;
    lp_stats_.node_lp_cutoffs += stats.node_lp_cutoffs;
    lp_stats_.probe_closed_children += stats.probe_closed_children;
    lp_stats_.sides_refuted_by_propagation += stats.sides_refuted_by_propagation;
    lp_stats_.sides_refuted_by_lp += stats.sides_refuted_by_lp;
    lp_stats_.sides_refuted_by_cutoff += stats.sides_refuted_by_cutoff;
    lp_stats_.implied_integer_branchings += stats.implied_integer_branchings;
    lp_stats_.inherited_bound_nodes += stats.inherited_bound_nodes;
    lp_stats_.inherited_bound_columns += stats.inherited_bound_columns;
    probing_stats_.tree_implication_fixings += stats.probing_implication_fixings;
    probing_stats_.tree_implication_cutoffs += stats.probing_implication_cutoffs;
    clique_stats_.entry_fixings += stats.clique_fixings;
    clique_stats_.entry_cutoffs += stats.clique_cutoffs;
    clique_stats_.entry_cutoffs_explained += stats.clique_cutoffs_explained;
    clique_stats_.entry_literals_read += stats.clique_literals_read;
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, stats.sos2_propagation);
    const auto& cuts = stats.cuts;
    cut_stats_.tree_cuts_put_back += cuts.tree_cuts_put_back;
    cut_stats_.node_cut_calls += cuts.node_cut_calls;
    cut_stats_.node_cuts_pooled += cuts.node_cuts_pooled;
    cut_stats_.node_cuts_added += cuts.node_cuts_added;
    cut_stats_.node_cut_row_limit_reached |= cuts.node_cut_row_limit_reached;
    cut_stats_.tree_rows_removed += cuts.tree_rows_removed;
    cut_stats_.tree_rows_restored += cuts.tree_rows_restored;
    cut_stats_.tree_rows_violated_again += cuts.tree_rows_violated_again;
    cut_stats_.tree_nodes_with_cuts += cuts.tree_nodes_with_cuts;
    cut_stats_.tree_nodes_skipped += cuts.tree_nodes_skipped;
    cut_stats_.tree_rounds += cuts.tree_rounds;
    cut_stats_.tree_cuts_local += cuts.tree_cuts_local;
    cut_stats_.tree_cuts_global += cuts.tree_cuts_global;
    cut_stats_.tree_cut_pool_proposed += cuts.tree_cut_pool_proposed;
    cut_stats_.tree_cuts_purged += cuts.tree_cuts_purged;
    cut_stats_.tree_cuts_revived += cuts.tree_cuts_revived;
    cut_stats_.tree_lp_delta += cuts.tree_lp_delta;
    addPropagationWork(cut_stats_.tree_cut_propagation, cuts.tree_cut_propagation, true);
    cut_stats_.tree_cut_propagation_resolves += cuts.tree_cut_propagation_resolves;
    cut_stats_.tree_cut_propagation_backouts += cuts.tree_cut_propagation_backouts;
    cut_stats_.tree_cut_propagation_budget_exhaustions +=
        cuts.tree_cut_propagation_budget_exhaustions;
    if (propagation_scheduler_enabled_) {
        cut_stats_.tree_propagation_schedule.merge(cuts.tree_propagation_schedule);
    }
}

void MipSolver::mergeRcFixingStatsDelta(const RcFixingStats& delta) {
    if (delta.tree_local_fixings == 0 && delta.tree_local_tightenings == 0 &&
        delta.propagation_triggers == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(rc_fixing_stats_mutex_);
    rc_fixing_stats_.tree_local_fixings += delta.tree_local_fixings;
    rc_fixing_stats_.tree_local_tightenings += delta.tree_local_tightenings;
    rc_fixing_stats_.propagation_triggers += delta.propagation_triggers;
}

bool MipSolver::enforceSymmetryBounds(std::vector<Real>& lower, std::vector<Real>& upper,
                                      std::vector<Index>* tightened_vars,
                                      double* work_units) const {
    if (!legacySymmetryActive() || problem_.hasNativeSos()) {
        return true;
    }
    const auto& fixes = symmetry_manager_.orbitalFixes();
    if (fixes.empty()) {
        return true;
    }

    if (work_units != nullptr) {
        *work_units += static_cast<double>(fixes.size()) * kSymmetryWorkUnit;
    }

    std::vector<unsigned char> seen;
    if (tightened_vars != nullptr) {
        seen.assign(lower.size(), 0);
        tightened_vars->clear();
    }

    bool changed = true;
    const Index cols = static_cast<Index>(lower.size());
    while (changed) {
        changed = false;
        for (const auto& fix : fixes) {
            if (fix.canonical < 0 || fix.canonical >= cols || fix.variable < 0 ||
                fix.variable >= cols) {
                continue;
            }
            // A crossing within the propagator's tolerance is no conflict
            // (#236): clamp it rather than prune at 1e-12.
            const Real new_canon_lower =
                std::min(std::max(lower[fix.canonical], lower[fix.variable]), upper[fix.canonical]);
            if (lower[fix.variable] > upper[fix.canonical] + DomainPropagator::kTol) {
                return false;
            }
            if (new_canon_lower > lower[fix.canonical]) {
                lower[fix.canonical] = new_canon_lower;
                changed = true;
                if (tightened_vars != nullptr && !seen[static_cast<std::size_t>(fix.canonical)]) {
                    tightened_vars->push_back(fix.canonical);
                    seen[static_cast<std::size_t>(fix.canonical)] = 1;
                }
            }
            const Real new_var_upper =
                std::max(std::min(upper[fix.variable], upper[fix.canonical]), lower[fix.variable]);
            if (new_var_upper < upper[fix.variable]) {
                upper[fix.variable] = new_var_upper;
                changed = true;
                if (tightened_vars != nullptr && !seen[static_cast<std::size_t>(fix.variable)]) {
                    tightened_vars->push_back(fix.variable);
                    seen[static_cast<std::size_t>(fix.variable)] = 1;
                }
            }
        }
        if (work_units != nullptr && changed) {
            *work_units += static_cast<double>(fixes.size()) * kSymmetryWorkUnit;
        }
    }
    return true;
}

// A node LP that ends on Error, a limit, or Unbounded (the root LP was
// bounded, so a node's cannot be) proves nothing about the node. A warm
// start may have led it there, so it gets one cold start, which takes
// another path, before the caller gives the node up (#283). One the tree's
// deadline stopped has no time left for that (#351).
LpResult MipSolver::resolveNodeLpWithoutVerdict(DualSimplexSolver& lp, const LpResult& first,
                                                Int& node_iters_out, double& node_work_out) {
    if (first.status == Status::Optimal || first.status == Status::Infeasible ||
        first.status == Status::ObjectiveCutoff || first.status == Status::TimeLimit) {
        return first;
    }
    lp.clearBasis();
    LpResult cold = lp.solve();
    node_iters_out += cold.iterations;
    node_work_out += cold.work_units;
    const bool recovered = cold.status == Status::Optimal || cold.status == Status::Infeasible ||
                           cold.status == Status::ObjectiveCutoff;
    std::lock_guard<std::mutex> lock(no_verdict_mutex_);
    ++lp_stats_.node_lp_no_verdict;
    if (recovered) {
        ++lp_stats_.node_lp_no_verdict_recovered;
    }
    return cold;
}

LpResult MipSolver::separateSlackCuts(DualSimplexSolver& lp, NodeScratch& scratch,
                                      LpResult node_result, Real incumbent,
                                      std::span<const Real> lower, std::span<const Real> upper,
                                      MipCutStats& stats, Int& iterations, double& work) {
    auto& pool = *scratch.slack_cuts;
    const auto makesCuts = [&] {
        return scratch.node_cuts != nullptr && !scratch.node_cuts->atRowLimit() &&
               scratch.node_cuts->withinWorkBudget();
    };
    while (node_result.status == Status::Optimal && (!pool.empty() || makesCuts()) &&
           !(incumbent < kInf && node_result.objective >= pruneBound(incumbent))) {
        const auto primals = lp.getPrimalValues();
        if (isFeasibleMip(primals)) {
            break;
        }
        if (makesCuts()) {
            ++stats.node_cut_calls;
            for (const auto& cut : scratch.node_cuts->separate(lp, primals, work)) {
                if (pool.addNodeCut(cut)) {
                    ++stats.node_cuts_pooled;
                    if (node_cut_observer_) {
                        node_cut_observer_(cut);
                    }
                }
            }
        }
        const auto cuts = pool.separate(primals, lower, upper);
        if (cuts.empty()) {
            break;
        }
        auto& starts = scratch.row_starts;
        auto& col_indices = scratch.row_col_indices;
        auto& values = scratch.row_values;
        auto& row_lower = scratch.row_lower;
        auto& row_upper = scratch.row_upper;
        starts.clear();
        col_indices.clear();
        values.clear();
        row_lower.clear();
        row_upper.clear();
        for (const auto& cut : cuts) {
            starts.push_back(static_cast<Index>(col_indices.size()));
            col_indices.insert(col_indices.end(), cut->indices.begin(), cut->indices.end());
            values.insert(values.end(), cut->values.begin(), cut->values.end());
            row_lower.push_back(cut->lower);
            row_upper.push_back(cut->upper);
            if (scratch.conflict_global_rows != nullptr) {
                appendCertificateRow(*scratch.conflict_global_rows, cut->indices, cut->values,
                                     cut->lower, cut->upper);
            }
        }
        const Index keep_rows = lp.numRows();
        const auto basis = lp.getBasis();
        const Real before = node_result.objective;
        lp.addRows(starts, col_indices, values, row_lower, row_upper);
        node_result = lp.solve();
        iterations += node_result.iterations;
        work += node_result.work_units;
        node_result = resolveNodeLpWithoutVerdict(lp, node_result, iterations, work);
        if (node_result.status != Status::Optimal && node_result.status != Status::Infeasible) {
            // Without them the node had an optimum. They stay out for good.
            node_result =
                backOutRootCutRound(lp, keep_rows, basis, scratch.conflict_global_rows, {});
            iterations += node_result.iterations;
            work += node_result.work_units;
            break;
        }
        const Int new_cuts = pool.numNodeCutsTaken();
        stats.tree_cuts_put_back += static_cast<Int>(cuts.size()) - new_cuts - pool.numTakenAgain();
        stats.node_cuts_added += new_cuts;
        stats.tree_rows_violated_again += pool.numTakenAgain();
        if (new_cuts > 0) {
            scratch.node_cuts->countRows(new_cuts);
            if (scratch.node_cuts->atRowLimit()) {
                stats.node_cut_row_limit_reached = true;
                pool.dropNodeCuts();
            }
        }
        if (scratch.tree_rows != nullptr) {
            scratch.tree_rows->append(cuts);
        }
        // HiGHS goes on while the gain over the root bound grows by over 1%.
        if (node_result.objective - scratch.root_bound <=
            1.01 * std::max(before - scratch.root_bound, 1e-6)) {
            break;
        }
    }
    return node_result;
}

void MipSolver::recordNodeDroppedWithoutVerdict(const BnbNode& node, Real objective, Status status,
                                                NodeDropPlace place, NodeScratch& scratch) {
    // A worker's LP may lack rows behind the inherited bound, which a gap test
    // counted and which holds for the subtree, as for published children (#827).
    const Real bound = std::max(objective, node.lp_bound);
    scratch.dropped_bound = std::min(scratch.dropped_bound, bound);
    std::lock_guard<std::mutex> lock(no_verdict_mutex_);
    if (status == Status::TimeLimit) {
        ++lp_stats_.nodes_dropped_time_limit;
    } else {
        ++lp_stats_.nodes_dropped_no_verdict;
    }
    lp_stats_.dropped_node_bound = std::min(lp_stats_.dropped_node_bound, bound);
    auto& drops = lp_stats_.node_drops;
    const auto seen = std::ranges::find_if(drops, [&](const NodeDropCount& drop) {
        return drop.place == place && drop.status == status;
    });
    if (seen != drops.end()) {
        ++seen->nodes;
    } else {
        drops.push_back({place, status, 1});
    }
}

bool MipSolver::processNode(DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
                            std::vector<BnbNode>& children_out, Real& node_obj_out,
                            std::vector<Real>& node_primals_out, Int& node_iters_out,
                            double& node_work_out, std::vector<Real>& current_lower,
                            std::vector<Real>& current_upper, std::vector<Index>& touched_vars,
                            NodeScratch& node_scratch, NodeWorkStats& node_stats, Int& int_inf_out,
                            Int strong_branch_budget_override,
                            DeferredBranching* deferred_branching,
                            const DeferredTreePresolve* deferred_tree_presolve,
                            DeferredConflicts* deferred_conflicts) {
    // Each round adds a bound strictly inside an integer column's domain. A
    // wide domain can take as many rounds as it has values, an unbounded one
    // has no end, and no node limit counts them. A node past this many
    // branches as usual.
    constexpr Int kMaxTightenings = 100;
    Int tightenings = 0;
    // One decision for all the rounds of the node.
    const bool backs_off = conflictBackOffActive();
    if (backs_off) {
        updateConflictBackOff();
    }
    std::optional<BnbNode> tightened;
    const auto round = [&](bool first) {
        return processNodeRound(
            lp, node, incumbent_snapshot, children_out, node_obj_out, node_primals_out,
            node_iters_out, node_work_out, current_lower, current_upper, touched_vars, node_scratch,
            node_stats, int_inf_out, strong_branch_budget_override, deferred_branching,
            deferred_tree_presolve, deferred_conflicts, first,
            tighten_refuted_sides_ && tightenings < kMaxTightenings ? &tightened : nullptr);
    };
    bool branched = round(true);
    while (tightened) {
        ++tightenings;
        node = std::move(*tightened);
        tightened.reset();
        const Int iterations = node_iters_out;
        const double work = node_work_out;
        // A caller takes the point of a node without children for an
        // incumbent, and a pruned round must not leave it the last one's.
        node_primals_out.clear();
        node_obj_out = 0.0;
        branched = round(false);
        node_iters_out += iterations;
        node_work_out += work;
    }
    if (backs_off) {
        conflict_back_off_.quiet = false;  // what a restart learns is kept
    }
    return branched;
}

}  // namespace mipx
