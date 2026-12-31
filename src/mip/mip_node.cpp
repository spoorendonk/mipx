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

constexpr Int kTreeCutPropagationVisits = 64;

void addPropagationWork(PropagationWork& total, const PropagationWork& delta, bool retained) {
    total.visits += delta.visits;
    if (retained) {
        total.tightenings += delta.tightenings;
    }
}

void addPropagationWork(DomainPropagationWork& total, const DomainPropagationWork& delta,
                        bool retained) {
    addPropagationWork(total.rows, delta.rows, retained);
    addPropagationWork(total.cliques, delta.cliques, retained);
    addPropagationWork(total.implications, delta.implications, retained);
    addPropagationWork(total.inactive_cuts, delta.inactive_cuts, retained);
    addPropagationWork(total.objective, delta.objective, retained);
    addPropagationWork(total.reduced_cost, delta.reduced_cost, retained);
}

/// Node bounds read back from a DomainPropagator (#234). It accepts a column
/// crossed by up to its tolerance, so only a larger crossing is infeasible;
/// a smaller one keeps the swapped interval, which still holds every
/// feasible value up to rounding (as ObjectiveCutoffBounds does).
bool keepCrossingWithinTolerance(Real& lb, Real& ub) {
    if (lb > ub + DomainPropagator::kTol) {
        return false;
    }
    if (lb > ub) {
        std::swap(lb, ub);
    }
    return true;
}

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

Real cutLhs(const Cut& cut, std::span<const Real> primals) {
    Real lhs = 0.0;
    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
        const Index j = cut.indices[k];
        if (j >= 0 && j < static_cast<Index>(primals.size())) {
            lhs += cut.values[k] * primals[j];
        }
    }
    return lhs;
}

Real cutDistanceToBinding(const Cut& cut, std::span<const Real> primals) {
    const Real lhs = cutLhs(cut, primals);
    Real dist = kInf;
    if (cut.lower > -kInf) {
        dist = std::min(dist, std::abs(lhs - cut.lower));
    }
    if (cut.upper < kInf) {
        dist = std::min(dist, std::abs(lhs - cut.upper));
    }
    return dist;
}

class ScopedRowRemoval {
public:
    ScopedRowRemoval(DualSimplexSolver& lp, std::vector<Index>& rows) : lp_(lp), rows_(rows) {}
    ~ScopedRowRemoval() {
        if (rows_.empty()) {
            return;
        }
        std::sort(rows_.begin(), rows_.end(), std::greater<Index>());
        lp_.removeRows(rows_);
        rows_.clear();
    }

private:
    DualSimplexSolver& lp_;
    std::vector<Index>& rows_;
};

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
                                                NodeScratch& scratch) {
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
    return branched;
}

bool MipSolver::processNodeRound(
    DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
    std::vector<BnbNode>& children_out, Real& node_obj_out, std::vector<Real>& node_primals_out,
    Int& node_iters_out, double& node_work_out, std::vector<Real>& current_lower,
    std::vector<Real>& current_upper, std::vector<Index>& touched_vars, NodeScratch& node_scratch,
    NodeWorkStats& node_stats, Int& int_inf_out, Int strong_branch_budget_override,
    DeferredBranching* deferred_branching, const DeferredTreePresolve* deferred_tree_presolve,
    DeferredConflicts* deferred_conflicts, bool first_round, std::optional<BnbNode>* tightened) {
    children_out.clear();
    const bool stable_branching = deferred_branching != nullptr && deterministic_batch_branching_;
    const bool use_reconvergence_cuts = node_scratch.reconvergence_model != nullptr;
    node_iters_out = 0;
    node_work_out = 0.0;
    int_inf_out = -1;
    node_stats.nodes_solved += first_round;
    MipDirectionalInferenceStats* inference = nullptr;
    MipDirectionalInferenceStats* live_sample = nullptr;
    const auto history = node_scratch.branch_inference_history;
    const auto mapping = node_scratch.branch_history_col_mapping;
    if (node.branch.variable >= 0 &&
        (node_scratch.branch_inference != nullptr || !history.empty())) {
        const Index col = mapping.empty() ? node.branch.variable : mapping[node.branch.variable];
        const auto direction =
            node.branch.is_upper ? &MipBranchInferenceStats::down : &MipBranchInferenceStats::up;
        if (node_scratch.branch_inference != nullptr) {
            inference = &((*node_scratch.branch_inference)[col].*direction);
            ++inference->skipped;
        }
        if (!history.empty()) {
            live_sample = &(history[col].*direction);
        }
    }
    const auto recordOutcome = [&](bool closed, std::optional<Int> inferences) {
        const BranchOutcomeSample sample{node.branch.variable, !node.branch.is_upper, closed,
                                         inferences};
        if (deferred_branching != nullptr) {
            deferred_branching->outcomes.push_back(sample);
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            branching_rule_.recordOutcome(sample);
        }
    };
    const bool record_outcomes =
        hybridBranchScore() && tree_pseudocosts_enabled_ && node.branch.variable >= 0;
    bool count_inferences = record_outcomes;
    const auto propagateChild = [&](DomainPropagator& dp, bool pre_lp = false) {
        auto& input = node_scratch.propagation_input_bounds;
        const bool measure = inference != nullptr || live_sample != nullptr;
        if (measure) {
            input.resize(problem_.num_cols);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                input[j] = {dp.getLower(j), dp.getUpper(j)};
            }
        }
        const auto changes_before = dp.numChanges();
        const bool feasible = pre_lp ? dp.propagate(problem_.num_rows) : propagateNode(dp);
        if (count_inferences) {
            recordOutcome(false, static_cast<Int>(dp.numChanges() - changes_before));
            count_inferences = false;
        }
        if (inference != nullptr) {
            --inference->skipped;
            inference->cutoffs += !feasible;
        }
        if (measure && feasible) {
            uint64_t tightened = 0;
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (j != node.branch.variable &&
                    (dp.getLower(j) > input[j].first || dp.getUpper(j) < input[j].second)) {
                    ++tightened;
                }
            }
            for (auto* sample : {inference, live_sample}) {
                if (sample != nullptr) {
                    ++sample->samples;
                    sample->tightened_columns += tightened;
                }
            }
        }
        // Only the first pass at this child is measured.
        inference = live_sample = nullptr;
        return feasible;
    };
    // A batch task's conflict work goes through its deferred buffer (#787).
    const bool use_conflicts =
        conflicts_enabled_ && (num_threads_ <= 1 || deferred_conflicts != nullptr);
    // The propagation behind these only prunes and explains, unless the node
    // keeps the bounds it finds (setPreLpPropagationBoundsEnabled).
    const bool use_bound_conflicts = use_conflicts && boundConflictLearningActive();
    const LpProblem* proof_rows = node_scratch.conflict_proof_rows;
    const bool use_lp_proofs = use_conflicts && lpConflictProofsActive() && proof_rows != nullptr;
    // The work of the round, which the LP proofs' budget is a share of.
    struct ProofBudgetWork {
        double* total = nullptr;
        const double& node_work;
        double start = node_work;
        ~ProofBudgetWork() {
            if (total != nullptr) {
                *total += node_work - start;
            }
        }
    } proof_budget_work{.total = use_lp_proofs
                                     ? &(deferred_conflicts != nullptr ? deferred_conflicts->stats
                                                                       : conflict_stats_)
                                            .lp_proof_node_lp_work
                                     : nullptr,
                        .node_work = node_work_out};
    const Real conflict_cutoff = objectivePropagationCutoff(incumbent_snapshot);
    // What the path alone proves may also rest on bounds inherited from an
    // ancestor, which hold under the cutoff of their time.
    const Real fallback_cutoff = node.inherited_bounds
                                     ? std::min(conflict_cutoff, node.inherited_bounds->cutoff)
                                     : conflict_cutoff;
    std::optional<BoundReasonScope> fallback_scope;
    const bool record_reasons =
        bound_reasons_enabled_ || use_bound_conflicts || use_reconvergence_cuts;
    // The propagators that run after the node LP also record the reasons that a
    // conflict resting on a reduced-cost fixing is resolved through (#828).
    const bool explain_bounds = use_conflicts && proof_rows != nullptr &&
                                (conflictRayShorteningActive() || boundConflictLearningActive());
    const bool record_post_lp_reasons = record_reasons || explain_bounds;
    const auto reason_path = record_post_lp_reasons
                                 ? std::span<const BranchDecision>(node.bound_changes)
                                 : std::span<const BranchDecision>{};
    // Give dp the node's bounds that have a reason, before those that have none.
    const auto explainNodeBounds = [&](DomainPropagator& dp) {
        if (dp.boundReasons() == nullptr) {
            return;
        }
        // Bounds that follow from the cutoff at the root hold at every node, so
        // a conflict may use them under that cutoff.
        if (use_bound_conflicts || explain_bounds) {
            objective_cutoff_bounds_.explain(dp, current_lower, current_upper);
        }
        if (!explain_bounds) {
            return;
        }
        for (const auto& [col, bound, is_upper, level] : node.bound_changes) {
            if (level > 0 &&
                (is_upper ? current_upper[col] <= bound : current_lower[col] >= bound)) {
                dp.setBranchBound(col, is_upper, bound, level);
            }
        }
        explainClauseBounds(node_scratch.clause_trail, dp);
    };
    std::vector<Index> temp_local_rows;
    ScopedRowRemoval local_row_guard(lp, temp_local_rows);
    // Give dp the bounds that reduced-cost fixing has just set on these columns.
    // The duals it used explain them if a conflict asks. The LP still has its
    // local rows.
    const auto deferFixings = [&](DomainPropagator& dp, DeferredFixings& deferred_fixings,
                                  std::vector<Real> duals, std::span<const Index> columns) {
        if (!explain_bounds) {
            return;
        }
        const auto& trail = *dp.boundReasons();
        std::vector<BoundEndpoint> fixings;
        for (const Index j : columns) {
            const auto explained = [&](bool is_upper) {
                return trail.reason(trail.explained(j, is_upper)).endpoint.value;
            };
            if (current_lower[j] > explained(false) + 1e-9) {
                fixings.push_back({j, false, current_lower[j]});
            }
            if (current_upper[j] < explained(true) - 1e-9) {
                fixings.push_back({j, true, current_upper[j]});
            }
        }
        (deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
            .rc_bounds_deferred +=
            deferred_fixings.set(std::move(duals), temp_local_rows, conflict_cutoff, fixings);
        for (const auto& [col, is_upper, value] : fixings) {
            // On a continuous column the bound set is a little weaker, to leave
            // room for safe rounding. The node takes that one, as the tighter
            // one would go to dp without a reason and pass that on to all that
            // follows.
            Real& bound = is_upper ? current_upper[col] : current_lower[col];
            const Real set = is_upper ? dp.getUpper(col) : dp.getLower(col);
            if (problem_.col_type[col] == VarType::Continuous &&
                (is_upper ? set > bound : set < bound)) {
                bound = set;
                lp.setColBounds(col, current_lower[col], current_upper[col]);
            }
        }
    };
    // A batch task's pool is aged when its conflicts are committed.
    if (first_round && use_conflicts && deferred_conflicts == nullptr) {
        ageConflictPool();
    }
    const auto learnPathConflict = [&]() {
        learnConflictFromNode(node.bound_changes, false, nullptr, nullptr, {}, fallback_scope,
                              deferred_conflicts);
    };
    const auto learnCheckedLpConflict = [&](Status status) {
        return use_lp_proofs &&
               learnLpConflictProof(node.bound_changes, lp, *proof_rows, temp_local_rows,
                                    conflict_cutoff, status, deferred_conflicts);
    };
    // `reasons` explains the bounds of an LP solved again at the node.
    const auto learnLpInfeasibility = [&](DeferredFixings* reasons = nullptr,
                                          bool after_fixing = false) {
        if (learnCheckedLpConflict(Status::Infeasible)) {
            return;
        }
        if (use_conflicts) {
            learnConflictFromNode(
                node.bound_changes, true, &lp, conflictRayShorteningActive() ? proof_rows : nullptr,
                temp_local_rows, fallback_scope, deferred_conflicts, &node_scratch.clause_trail,
                reasons, conflict_cutoff, after_fixing);
        }
    };
    const auto cutoffNodeLp = [&](Real objective) {
        if (!(incumbent_snapshot < kInf && objective >= pruneBound(incumbent_snapshot))) {
            return false;
        }
        if (objective > conflict_cutoff) {
            learnCheckedLpConflict(Status::Optimal);
        }
        return true;
    };
    // The objective at which the node LP and the probes may stop (#889): where
    // an optimum would be pruned. With LP proofs it is past the cutoff those
    // learn from, as a solve stopped short of it would teach nothing.
    std::optional<Real> lp_cutoff;
    if (lp_objective_cutoff_enabled_ && incumbent_snapshot < kInf) {
        lp_cutoff = pruneBound(incumbent_snapshot);
        if (use_lp_proofs) {
            lp_cutoff =
                std::max(*lp_cutoff,
                         conflict_cutoff + 1e-9 * std::max<Real>(1.0, std::abs(conflict_cutoff)));
        }
    }
    const auto solveNodeLp = [&](bool retry_without_verdict) {
        const ScopedObjectiveCutoff scope(lp, lp_cutoff);
        auto result = lp.solve();
        Int iterations = result.iterations;
        node_work_out += result.work_units;
        if (retry_without_verdict) {
            result = resolveNodeLpWithoutVerdict(lp, result, iterations, node_work_out);
        }
        node_iters_out += iterations;
        node_stats.node_lp_iterations += iterations;
        node_stats.node_lp_cutoffs += result.status == Status::ObjectiveCutoff;
        return result;
    };
    struct RestoreIterationLimit {
        DualSimplexSolver& lp;
        Int limit;
        ~RestoreIterationLimit() { lp.setIterationLimit(limit); }
    } restore_iter_limit{lp, lp.getIterationLimit()};
    if (node_lp_iter_limit_ >= 0) {
        lp.setIterationLimit(node_lp_iter_limit_);
    }

    // Skip if pruned by bound (might have changed since pop).
    if (incumbent_snapshot < kInf && node.lp_bound >= pruneBound(incumbent_snapshot)) {
        return false;
    }

    // Any return from here to the LP closes the node: a cutoff of its branching.
    struct ClosedBeforeLp {
        const decltype(recordOutcome)& record;
        bool armed;
        ~ClosedBeforeLp() {
            if (armed) {
                record(true, std::nullopt);
            }
        }
    } closed_before_lp{recordOutcome, record_outcomes};

    // Restore variables touched by the previous node to root bounds.
    auto t0 = SolveClock::now();
    for (Index j : touched_vars) {
        if (current_lower[j] != problem_.col_lower[j] ||
            current_upper[j] != problem_.col_upper[j]) {
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
            current_lower[j] = problem_.col_lower[j];
            current_upper[j] = problem_.col_upper[j];
        }
    }
    touched_vars.clear();
    node_scratch.clause_trail.clear();
    const bool node_cliques = node_clique_propagation_ && cliquePropagationActive();
    // A clique's own conflict is resolved through the trail without the LP's rows.
    const bool record_trail = explain_bounds || (node_cliques && use_conflicts);
    if (node_cliques) {
        node_scratch.cliques.reset(clique_table_, problem_.num_cols);
        touched_vars.insert(touched_vars.end(), clique_seeds_.begin(), clique_seeds_.end());
    }
    // Propagate the clique table from the columns touched since the last call.
    // False on a conflict, which it learns from.
    const auto applyCliques = [&]() {
        if (!node_cliques) {
            return true;
        }
        auto& cliques = node_scratch.cliques;
        const bool feasible =
            cliques.propagate(clique_table_, current_lower, current_upper, touched_vars);
        node_work_out += static_cast<double>(cliques.literalsRead()) * 1e-6;
        node_stats.clique_literals_read += static_cast<std::uint64_t>(cliques.literalsRead());
        node_stats.clique_fixings += cliques.fixings().size();
        for (const auto& fixing : cliques.fixings()) {
            const Index j = fixing.bound.variable;
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            if (record_trail) {
                node_scratch.clause_trail.record(clique_table_, fixing);
            }
        }
        if (feasible) {
            return true;
        }
        ++node_stats.clique_cutoffs;
        if (use_conflicts) {
            if (learnCliqueConflict(node.bound_changes, cliques.conflict(),
                                    node_scratch.clause_trail, fallback_scope,
                                    deferred_conflicts)) {
                ++node_stats.clique_cutoffs_explained;
            } else {
                learnPathConflict();
            }
        }
        return false;
    };
    std::vector<Index> symmetry_tightened;
    if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened, &node_work_out)) {
        if (use_conflicts) {
            learnPathConflict();
        }
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }
    for (Index j : symmetry_tightened) {
        lp.setColBounds(j, current_lower[j], current_upper[j]);
        touched_vars.push_back(j);
    }

    // Apply this node's bound changes using deterministic reusable scratch maps.
    if (node_scratch.var_epoch.size() != static_cast<std::size_t>(problem_.num_cols)) {
        node_scratch.var_epoch.assign(static_cast<std::size_t>(problem_.num_cols), 0);
        node_scratch.var_pos.assign(static_cast<std::size_t>(problem_.num_cols), -1);
        node_scratch.current_epoch = 1;
    }
    if (node_scratch.current_epoch == std::numeric_limits<Int>::max()) {
        std::fill(node_scratch.var_epoch.begin(), node_scratch.var_epoch.end(), 0);
        node_scratch.current_epoch = 1;
    } else {
        ++node_scratch.current_epoch;
    }
    const Int epoch = node_scratch.current_epoch;

    auto& vars = node_scratch.vars;
    auto& node_lb = node_scratch.node_lb;
    auto& node_ub = node_scratch.node_ub;
    vars.clear();
    node_lb.clear();
    node_ub.clear();
    vars.reserve(node.bound_changes.size());
    node_lb.reserve(node.bound_changes.size());
    node_ub.reserve(node.bound_changes.size());

    for (const auto& bc : node.bound_changes) {
        if (bc.variable < 0 || bc.variable >= problem_.num_cols) {
            continue;
        }
        Index pos = -1;
        if (node_scratch.var_epoch[bc.variable] != epoch) {
            node_scratch.var_epoch[bc.variable] = epoch;
            pos = static_cast<Index>(vars.size());
            node_scratch.var_pos[bc.variable] = pos;
            vars.push_back(bc.variable);
            node_lb.push_back(problem_.col_lower[bc.variable]);
            node_ub.push_back(problem_.col_upper[bc.variable]);
        } else {
            pos = node_scratch.var_pos[bc.variable];
        }
        if (bc.is_upper) {
            node_ub[pos] = std::min(node_ub[pos], bc.bound);
        } else {
            node_lb[pos] = std::max(node_lb[pos], bc.bound);
        }
    }

    for (Index p = 0; p < static_cast<Index>(vars.size()); ++p) {
        Index j = vars[p];
        if (!keepCrossingWithinTolerance(node_lb[p], node_ub[p])) {
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
        if (current_lower[j] != node_lb[p] || current_upper[j] != node_ub[p]) {
            lp.setColBounds(j, node_lb[p], node_ub[p]);
            current_lower[j] = node_lb[p];
            current_upper[j] = node_ub[p];
        }
        touched_vars.push_back(j);
    }
    symmetry_tightened.clear();
    if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened, &node_work_out)) {
        if (use_conflicts) {
            learnPathConflict();
        }
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }
    for (Index j : symmetry_tightened) {
        lp.setColBounds(j, current_lower[j], current_upper[j]);
        touched_vars.push_back(j);
    }

    // Orbital fixing (#1052), from this node's branching decisions alone. Its
    // fixings reach conflict analysis as bounds without a reason, so a
    // conflict falls back to the whole path. That clause holds only in this
    // tree: an in-tree restart keeps its open nodes, and a root restart
    // clears the clause pool and detects again on its own model.
    if (!orbital_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitalFixingPropagator::Result fixed =
            orbital_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                  symmetry_tightened, node_scratch.orbital_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            orbital_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            orbital_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            orbital_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Orbitopal fixing (#1053), from this node's branching decisions alone and
    // on the orbitopes alone, whose generators orbital fixing does not use.
    // Its fixings reach conflict analysis as orbital fixing's do.
    if (!orbitopal_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitopalFixingPropagator::Result fixed =
            orbitopal_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                    symmetry_tightened, node_scratch.orbitopal_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            orbitopal_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            orbitopal_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            orbitopal_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Carry the root-derived global reduced-cost fixings into this node's bound
    // vectors. This is a replay of recorded bound changes, not a recomputation:
    // no reduced costs are consulted here. Bounds looser than the global record
    // are tightened; a crossing means the node is infeasible.
    if (rc_fixer_.loaded()) {
        auto& rc_global_tightened = node_scratch.rc_tightened;
        rc_global_tightened.clear();
        const bool rc_global_ok =
            rc_fixer_.enforceGlobalFixings(current_lower, current_upper, rc_global_tightened);
        for (Index j : rc_global_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!rc_global_ok) {
            if (use_conflicts) {
                learnPathConflict();
            }
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Objective propagation: the root domain re-propagated against the
    // incumbent cutoff, recomputed here the first time a node sees a lower
    // incumbent and replayed on every node like the global RC fixings.
    if (objective_propagator_.loaded()) {
        if (objective_cutoff_bounds_.refresh(objectivePropagationCutoff(incumbent_snapshot))) {
            obj_prop_repropagations_.fetch_add(1, std::memory_order_relaxed);
        }
        auto& obj_tightened = node_scratch.rc_tightened;
        obj_tightened.clear();
        const bool obj_ok =
            objective_cutoff_bounds_.enforce(current_lower, current_upper, obj_tightened);
        for (Index j : obj_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!obj_ok) {
            node_stats.bound_apply_seconds +=
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            return false;
        }
    }

    // Before what the children inherit is told apart, so that they derive again
    // what follows from their path, with its reason.
    if (!applyCliques()) {
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        return false;
    }

    const bool use_root_learning = use_conflicts && root_learning_clauses_active_;
    // A clause from a ray rechecked under the cutoff bounds is scoped (#809).
    const bool use_ray_clauses =
        use_conflicts && conflictRayShorteningActive() && proof_rows != nullptr;
    const bool reads_scoped_clauses =
        use_bound_conflicts || use_lp_proofs || use_ray_clauses || use_root_learning;
    if (inherit_bounds_) {
        // The bounds any node on this path gets, and the inherited ones. Those
        // found beyond them are what the children inherit in addition.
        node_scratch.entry_lower = current_lower;
        node_scratch.entry_upper = current_upper;
    }
    if (node.inherited_bounds) {
        if (reads_scoped_clauses && std::isfinite(fallback_cutoff)) {
            fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
        }
        std::int64_t columns = 0;
        node.inherited_bounds->tighten(node_scratch.entry_lower, node_scratch.entry_upper);
        for (Index col = 0; col < problem_.num_cols; ++col) {
            Real lb = node_scratch.entry_lower[col];
            Real ub = node_scratch.entry_upper[col];
            if (lb == current_lower[col] && ub == current_upper[col]) {
                continue;
            }
            if (!keepCrossingWithinTolerance(lb, ub)) {
                if (use_conflicts) {
                    learnPathConflict();
                }
                node_stats.bound_apply_seconds +=
                    std::chrono::duration<double>(SolveClock::now() - t0).count();
                return false;
            }
            lp.setColBounds(col, lb, ub);
            current_lower[col] = lb;
            current_upper[col] = ub;
            touched_vars.push_back(col);
            ++columns;
        }
        // A later round's list is what this same node found in the one before.
        if (first_round) {
            node_stats.inherited_bound_nodes += columns > 0;
            node_stats.inherited_bound_columns += columns;
        }
    }

    // Set once SOS2 fixes a column that the children do not inherit.
    bool sos2_fixed_uninherited = false;
    const auto applySos2Bounds = [&]() {
        if (!sos2_propagation_enabled_ || problem_.native_sos2.empty()) {
            return true;
        }
        auto& tightened = node_scratch.rc_tightened;
        tightened.clear();
        const auto stats = propagateSos2(problem_, current_lower, current_upper, &tightened);
        addSos2PropagationStats(node_stats.sos2_propagation, stats);
        node_work_out += static_cast<double>(stats.member_visits) * 1e-6;
        for (Index j : tightened) {
            lp.setColBounds(j, 0.0, 0.0);
            touched_vars.push_back(j);
            sos2_fixed_uninherited |=
                problem_.col_type[j] != VarType::Integer && problem_.col_type[j] != VarType::Binary;
        }
        if (stats.prunes > 0) {
            // A refresh can be pruned after the first LP populated these.
            node_primals_out.clear();
            int_inf_out = -1;
            return false;
        }
        return true;
    };

    const bool sos2_feasible = applySos2Bounds();
    node_stats.bound_apply_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();
    if (!sos2_feasible) {
        return false;
    }
    if (use_conflicts && isConflictTriggered(node_scratch, deferred_conflicts)) {
        return false;
    }
    bool bound_conflict_tightened = false;
    bool clause_sos2_tightened = false;
    std::uint64_t clause_bounds = 0;
    if (reads_scoped_clauses) {
        const auto before = touched_vars.size();
        if (!propagateBoundConflicts(lp, conflict_cutoff, current_lower, current_upper,
                                     touched_vars, clause_bounds, deferred_conflicts,
                                     record_trail ? &node_scratch.clause_trail : nullptr)) {
            return false;
        }
        const auto after = touched_vars.size();
        bound_conflict_tightened = after != before;
        if ((use_lp_proofs || use_ray_clauses || use_root_learning) && bound_conflict_tightened &&
            std::isfinite(conflict_cutoff)) {
            // A later path fallback may depend on a cutoff-scoped clause or antecedent.
            fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
        }
        if (bound_conflict_tightened && !applySos2Bounds()) {
            return false;
        }
        // SOS2 may add deductions after the clause scan.
        clause_sos2_tightened = touched_vars.size() != after;
    }

    const bool binary_lite = tree_presolve_binary_lite_profile_active_;
    const Int tree_presolve_max_depth =
        binary_lite ? std::min(tree_presolve_max_depth_, kTreePresolveBinaryLiteMaxDepth)
                    : tree_presolve_max_depth_;
    const Int tree_presolve_depth_frequency =
        binary_lite
            ? std::max(tree_presolve_depth_frequency_, kTreePresolveBinaryLiteDepthFrequency)
            : tree_presolve_depth_frequency_;
    // Mixed continuous MIPs need additional hardening before activity bounds
    // of continuous columns are trusted in-tree.
    const bool tree_presolve_eligible =
        tree_presolve_enabled_ && model_continuous_vars_ == 0 &&
        (num_threads_ <= 1 || parallel_mode_ == ParallelMode::Opportunistic ||
         deferred_tree_presolve != nullptr) &&
        node.depth > 0 && node.depth <= tree_presolve_max_depth;
    const bool depth_gate =
        tree_presolve_eligible && node.depth % tree_presolve_depth_frequency == 0;
    const bool keep_pre_lp_bounds = pre_lp_propagation_bounds_enabled_;
    const bool prune_pre_lp =
        pre_lp_propagation_enabled_ || keep_pre_lp_bounds || use_bound_conflicts;
    Int pre_lp_tightenings = 0;
    bool pre_lp_moved_branching = false;
    // The propagator whose bounds the node keeps. It holds their reasons, and
    // the passes after the LP go on from it. Restored at the end of the round.
    struct KeptDomain {
        DomainPropagator* propagator = nullptr;
        ~KeptDomain() {
            if (propagator != nullptr) {
                propagator->setImplicationGraph(nullptr);
                propagator->setCliqueTable(nullptr);
                propagator->setObjectiveCutoff(nullptr, kInf);
                propagator->popCheckpoint();
            }
        }
    } kept_domain;
    if ((prune_pre_lp || use_reconvergence_cuts) && node.depth > 0 && problem_.num_rows > 0) {
        auto& propagator = node_scratch.pre_lp_propagator;
        if (!propagator) {
            propagator = std::make_unique<DomainPropagator>();
            loadTreeDomain(*propagator,
                           keep_pre_lp_bounds ? record_post_lp_reasons : record_reasons);
        }
        propagator->pushCheckpoint();
        propagator->setReasonLevel(node.depth);
        explainNodeBounds(*propagator);
        for (Index j : touched_vars) {
            propagator->setBound(j, current_lower[j], current_upper[j], reason_path);
        }
        const Int before_rows = propagator->numTightened();
        // Deductions made within the row visit budget hold even if the
        // propagator stops before reaching a fixpoint.
        // Cut-only exploration follows the full propagation chain. Only the
        // independently checked LP cut may influence the search in this mode.
        const bool feasible =
            prune_pre_lp ? propagateChild(*propagator, true) : propagator->propagate();
        if (feasible && keep_pre_lp_bounds && propagator->numTightened() > before_rows) {
            propagator->collectTightenedColumns(node_scratch.pre_lp_columns);
            for (const Index j : node_scratch.pre_lp_columns) {
                // Rounding makes an integer column's bound safe. That of a
                // continuous one only prunes and explains.
                if (problem_.col_type[j] != VarType::Integer &&
                    problem_.col_type[j] != VarType::Binary && !propagator->isImpliedInteger(j)) {
                    continue;
                }
                const Real lb = std::max(current_lower[j], propagator->getLower(j));
                const Real ub = std::min(current_upper[j], propagator->getUpper(j));
                if (lb > ub || (lb <= current_lower[j] + 1e-9 && ub >= current_upper[j] - 1e-9)) {
                    continue;
                }
                if (lb == ub && current_lower[j] < current_upper[j]) {
                    ++node_stats.pre_lp_propagation_fixings;
                }
                pre_lp_moved_branching |=
                    j == node.branch.variable &&
                    (node.branch.is_upper ? ub < current_upper[j] : lb > current_lower[j]);
                lp.setColBounds(j, lb, ub);
                current_lower[j] = lb;
                current_upper[j] = ub;
                touched_vars.push_back(j);
                ++pre_lp_tightenings;
            }
        }
        ++node_stats.pre_lp_propagation_calls;
        if (!feasible) {
            if (use_conflicts) {
                learnPropagationConflict(node.bound_changes, *propagator, node_scratch,
                                         fallback_scope, prune_pre_lp, deferred_conflicts);
            }
            if (prune_pre_lp) {
                ++node_stats.pre_lp_propagation_pruned;
                propagator->popCheckpoint();
                return false;
            }
        }
        if (keep_pre_lp_bounds &&
            (!record_post_lp_reasons || propagator->boundReasons() != nullptr)) {
            kept_domain.propagator = propagator.get();
        } else {
            propagator->popCheckpoint();
        }
    }
    bool pre_lp_sos2_tightened = false;
    if (pre_lp_tightenings > 0) {
        const auto before = touched_vars.size();
        if (!applySos2Bounds()) {
            return false;
        }
        pre_lp_sos2_tightened = touched_vars.size() > before;
    }
    bool probing_implication_tightened = false;
    if (systematic_probing_enabled_ && implication_graph_.numImplications() > 0) {
        // Let the row propagation above record its own reasons before
        // importing fixings whose sources are not on the branch path.
        t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible =
            applyProbingImplications(lp, current_lower, current_upper, touched_vars, node_stats);
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        // Antecedents may come from incumbent-dependent bounds at node entry.
        if (!feasible) {
            return false;
        }
        probing_implication_tightened = touched_vars.size() > before;
        if (probing_implication_tightened) {
            if (std::isfinite(conflict_cutoff)) {
                fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
            }
            if (!applySos2Bounds()) {
                return false;
            }
        }
    }
    // The cliques of what the steps since the first call fixed.
    bool uninherited_clique_fixings = false;
    if (node_cliques) {
        t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible = applyCliques();
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        if (!feasible) {
            return false;
        }
        if (touched_vars.size() > before) {
            uninherited_clique_fixings = !inherit_bounds_;
            if (!applySos2Bounds()) {
                return false;
            }
        }
    }
    // A node that inherits its parent's row bounds starts from them, so those
    // found here are part of what the branching does. But a sample is a gain per
    // unit that the branching moves its column, which does not hold if they move
    // it on.
    const bool uninherited_row_bounds = pre_lp_tightenings > 0 && !inherit_bounds_;
    const bool other_pre_lp_tightened = pre_lp_moved_branching || uninherited_row_bounds ||
                                        pre_lp_sos2_tightened || probing_implication_tightened ||
                                        uninherited_clique_fixings;
    const bool pre_lp_tightened =
        pre_lp_tightenings > 0 || other_pre_lp_tightened || bound_conflict_tightened;
    const bool local_pre_lp_tightened = other_pre_lp_tightened || clause_sos2_tightened;

    // Set basis for warm-start.
    t0 = SolveClock::now();
    // A pool worker's LP holds the rows it started from, then the pool's, so
    // any worker's basis covers a prefix of them (#796). So does the root's,
    // which the queue holds only if it fits the workers' first rows (#807).
    const bool pool_worker = node_scratch.tree_cut_proposals != nullptr;
    if (node_scratch.tree_rows != nullptr && !node.basis.empty()) {
        ++node_stats.warm_starts;
        const auto installed = node_scratch.tree_rows->install(lp, node, *node_scratch.slack_cuts,
                                                               node_scratch.conflict_global_rows);
        node_stats.cuts.tree_rows_removed += installed.removed;
        node_stats.cuts.tree_rows_restored += static_cast<Int>(installed.added.size());
        if (node_scratch.conflict_global_rows != nullptr) {
            for (const auto& cut : installed.added) {
                appendCertificateRow(*node_scratch.conflict_global_rows, cut->indices, cut->values,
                                     cut->lower, cut->upper);
            }
        }
    } else if (!node.basis.empty() && node.basis_rows == lp.numRows()) {
        ++node_stats.warm_starts;
        lp.setBasis(node.basis);
    } else if ((node_scratch.slack_cuts != nullptr || pool_worker) && !node.basis.empty() &&
               node.basis_rows < lp.numRows()) {
        // The tree only appends global rows, so the basis lacks the last ones:
        // put-back root cuts (#766), or the tree cut pool's rows (#796).
        ++node_stats.warm_starts;
        auto basis = node.basis;
        basis.resize(static_cast<std::size_t>(lp.numCols() + lp.numRows()), BasisStatus::Basic);
        lp.setBasis(basis);
    } else {
        ++node_stats.cold_starts;
    }
    node_stats.basis_set_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();

    if (!node.local_cuts.empty()) {
        auto& starts = node_scratch.row_starts;
        auto& col_indices = node_scratch.row_col_indices;
        auto& values = node_scratch.row_values;
        auto& lower = node_scratch.row_lower;
        auto& upper = node_scratch.row_upper;
        starts.clear();
        col_indices.clear();
        values.clear();
        lower.clear();
        upper.clear();
        starts.reserve(node.local_cuts.size());
        lower.reserve(node.local_cuts.size());
        upper.reserve(node.local_cuts.size());
        for (const auto& cut : node.local_cuts) {
            starts.push_back(static_cast<Index>(col_indices.size()));
            for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                col_indices.push_back(cut.indices[k]);
                values.push_back(cut.values[k]);
            }
            lower.push_back(cut.lower);
            upper.push_back(cut.upper);
        }
        const Index base_row = lp.numRows();
        lp.addRows(starts, col_indices, values, lower, upper);
        for (Index i = 0; i < static_cast<Index>(lower.size()); ++i) {
            temp_local_rows.push_back(base_row + i);
        }
    }

    // Solve node LP.
    closed_before_lp.armed = false;
    t0 = SolveClock::now();
    node_iters_out = 0;
    auto node_result = solveNodeLp(true);
    if (node_scratch.node_cuts != nullptr) {
        node_scratch.node_cuts->countLpWork(node_result.work_units);
    }
    node_stats.lp_solve_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();

    const bool cutoff = node_result.status == Status::ObjectiveCutoff ||
                        (node_result.status == Status::Optimal && incumbent_snapshot < kInf &&
                         node_result.objective >= pruneBound(incumbent_snapshot));
    const auto cutoff_history = node_scratch.branch_cutoff_history;
    if (!cutoff_history.empty() && node.branch.variable >= 0 &&
        (cutoff || node_result.status == Status::Optimal ||
         node_result.status == Status::Infeasible)) {
        const Index col = mapping.empty() ? node.branch.variable : mapping[node.branch.variable];
        auto& branch = cutoff_history[col];
        auto& direction = node.branch.is_upper ? branch.down : branch.up;
        ++direction.qualified_attempts;
        direction.cutoffs += cutoff || node_result.status == Status::Infeasible;
    }

    // The gain this LP shows over its parent is the pseudocost signal for the
    // branching that created the node; recording it is what lets variables
    // become reliable without being strong-branched over and over (#199).
    // A child the incumbent cuts off is not recorded: its LP stops mattering
    // at the cutoff, so the gain says more about the incumbent than about
    // the branching. A caller that runs nodes concurrently but must stay
    // deterministic collects the sample instead and applies it in batch order.
    // A sample from a local deduction can include more than the effect of
    // the branch. Bounds that learned clauses set in both this LP and the
    // parent's are part of the common domain, so equal ones leave it usable.
    if (first_round && tree_pseudocosts_enabled_ && !local_pre_lp_tightened &&
        node.parent_clause_bounds == clause_bounds) {
        const auto sample = TreePseudocostSample::fromChild(node, node_result.status,
                                                            node_result.objective, cutoff);
        if (deferred_branching != nullptr) {
            deferred_branching->tree_sample = sample;
            deferred_branching->tree_sample_under_clauses = clause_bounds != 0;
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            const bool updated = branching_rule_.updateFromChild(sample, branching_stats_);
            if (updated && clause_bounds != 0) {
                ++(deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
                      .clause_pseudocost_updates;
            }
        }
    }

    // After the pseudocost sample, which is to show the branch's effect alone.
    // With local rows in the LP, a new global row would not be the last one.
    if (node_scratch.slack_cuts != nullptr && node_scratch.from_queue && temp_local_rows.empty()) {
        t0 = SolveClock::now();
        node_result =
            separateSlackCuts(lp, node_scratch, node_result, incumbent_snapshot, current_lower,
                              current_upper, node_stats.cuts, node_iters_out, node_work_out);
        node_stats.lp_solve_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
    }

    if (node_scratch.tree_rows != nullptr && node_result.status == Status::Optimal) {
        node_scratch.tree_rows->age(lp);
    }

    if (node_result.status == Status::Infeasible) {
        if (kept_domain.propagator != nullptr && explain_bounds) {
            // Cliques may have fixed columns since the row pass.
            explainClauseBounds(node_scratch.clause_trail, *kept_domain.propagator);
            DeferredFixings row_bounds(*kept_domain.propagator, proof_rows);
            learnLpInfeasibility(&row_bounds);
        } else {
            learnLpInfeasibility();
        }
        return false;
    }
    if (node_result.status == Status::ObjectiveCutoff) {
        cutoffNodeLp(node_result.objective);
        return false;
    }
    if (node_result.status != Status::Optimal) {
        // No verdict even cold, or the deadline stopped it: the subtree may
        // hold the optimum, so the search is not complete without it (#283).
        recordNodeDroppedWithoutVerdict(node, node.lp_bound, node_result.status, node_scratch);
        return false;
    }

    // Pruned by bound (check again with current incumbent).
    if (cutoffNodeLp(node_result.objective)) {
        return false;
    }

    node_obj_out = node_result.objective;
    // The children measure their gain against this objective, not the final
    // node_obj_out: tree presolve and reduced-cost fixing below tighten bounds
    // only in this node's working domain, which the children do not inherit,
    // so a refreshed objective could sit above what a child can reach (#199).
    // The branching value comes from the final LP, and tree cut rounds below
    // can raise the objective with cuts the children do inherit, so a sample
    // after such rounds overstates the gain a little; that is preferred to
    // understating it as zero, which would still count toward reliability.
    // Children that inherit the bounds start from the last LP before the cut
    // rounds instead, which replaces this one below.
    Real children_reference_objective = local_pre_lp_tightened ? -kInf : node_result.objective;
    node_primals_out = lp.getPrimalValues();

    // Count integer infeasibilities (fractional integer variables).
    Int frac_count = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (!isIntegral(node_primals_out[j], kIntTol)) {
            ++frac_count;
        }
    }
    int_inf_out = frac_count;

    const Int tree_presolve_min_frac =
        binary_lite ? std::max(tree_presolve_min_frac_, kTreePresolveBinaryLiteMinFrac)
                    : tree_presolve_min_frac_;

    // Node-local reduced-cost fixing statistics are accumulated in this
    // stack-local delta and flushed once per node, mirroring the tree-presolve
    // stats pattern; nothing shared is touched on the hot path.
    RcFixingStats rc_delta{};
    // Set when the node-level RC pass has already run for this node's LP
    // solution inside the tree-presolve block below, so the standalone pass
    // does not repeat it (which would both double-count the tightenings and
    // trigger a second LP resolve for the same information).
    bool node_rc_pass_ran = false;
    // Cleared when the LP gave no optimum for the bounds fixed last.
    bool last_lp_has_bounds = true;
    // Flushing zeroes the delta, so calling it more than once (or out of order
    // with the tree-presolve flush) can never double-count.
    auto flushRcStats = [&]() {
        mergeRcFixingStatsDelta(rc_delta);
        rc_delta = {};
    };

    // The domain that a pass after the LP propagates: the one the node kept, or
    // else a new one, made in `fresh`.
    const auto postLpDomain = [&](std::optional<DomainPropagator>& fresh) -> DomainPropagator& {
        const bool kept = kept_domain.propagator != nullptr;
        if (!kept) {
            loadTreeDomain(fresh.emplace(), record_post_lp_reasons);
        }
        DomainPropagator& dp = kept ? *kept_domain.propagator : *fresh;
        if (implication_graph_.numImplications() > 0) {
            dp.setImplicationGraph(&implication_graph_);
        }
        if (cliquePropagationActive()) {
            dp.setCliqueTable(&clique_table_);
            dp.setIncrementalCliques(node_cliques);
            if (dp.hasCliqueTable()) {
                clique_node_attachments_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        attachObjectiveCutoff(dp, incumbent_snapshot);
        dp.setReasonLevel(node.depth);
        if (!kept) {
            explainNodeBounds(dp);
        } else if (explain_bounds) {
            explainClauseBounds(node_scratch.clause_trail, dp);
        }
        return dp;
    };

    if (tree_presolve_eligible) {
        const auto tree_presolve_snapshot = deferred_tree_presolve != nullptr
                                                ? deferred_tree_presolve->snapshot
                                                : treePresolveStatsSnapshot();
        MipTreePresolveStats immediate_delta{};
        auto& tree_presolve_delta =
            deferred_tree_presolve != nullptr ? deferred_tree_presolve->delta : immediate_delta;
        tree_presolve_delta.attempts = 1;
        bool tree_presolve_stats_flushed = false;
        auto flushTreePresolveStats = [&]() {
            if (tree_presolve_stats_flushed) {
                return;
            }
            if (deferred_tree_presolve == nullptr) {
                mergeTreePresolveStatsDelta(tree_presolve_delta);
            }
            flushRcStats();
            tree_presolve_stats_flushed = true;
        };
        const bool frac_gate = !binary_lite && frac_count >= tree_presolve_min_frac;

        bool benefit_skip = false;
        const Int benefit_skip_runs = binary_lite ? 4 : 6;
        if (tree_presolve_snapshot.runs >= benefit_skip_runs) {
            const Real avg_tight =
                static_cast<Real>(tree_presolve_snapshot.activity_tightenings +
                                  tree_presolve_snapshot.reduced_cost_tightenings) /
                static_cast<Real>(std::max<Int>(1, tree_presolve_snapshot.runs));
            const bool binary_lite_cold = binary_lite && avg_tight < 4.0;
            if (binary_lite_cold ||
                (avg_tight < 0.5 && frac_count < tree_presolve_min_frac * 2 && !depth_gate)) {
                benefit_skip = true;
            }
        }

        if ((depth_gate || frac_gate) && !benefit_skip) {
            std::optional<DomainPropagator> fresh;
            DomainPropagator& dp = postLpDomain(fresh);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (current_lower[j] > problem_.col_lower[j] + 1e-9 ||
                    current_upper[j] < problem_.col_upper[j] - 1e-9) {
                    dp.setBound(j, current_lower[j], current_upper[j], reason_path);
                }
            }

            if (!propagateChild(dp)) {
                ++tree_presolve_delta.infeasible;
                flushTreePresolveStats();
                if (use_conflicts) {
                    learnPropagationConflict(node.bound_changes, dp, node_scratch, fallback_scope,
                                             true, deferred_conflicts);
                }
                return false;
            }

            // Save the duals from the solve that produced the primal and
            // objective before installing any post-LP deductions.
            const bool run_rc_fixing = rc_fixer_.loaded() && incumbent_snapshot < kInf &&
                                       node_obj_out < pruneBound(incumbent_snapshot);
            const auto reduced = run_rc_fixing ? lp.getReducedCosts() : std::vector<Real>{};
            auto duals = run_rc_fixing && explain_bounds ? lp.getDualValues() : std::vector<Real>{};
            DeferredFixings fixings(dp, proof_rows);
            Int activity_tight = 0;
            Int rc_tight = 0;
            node_scratch.rc_tightened.clear();
            auto applyTightening = [&](Index j, Real new_lb, Real new_ub, bool from_rc) {
                Real lb = std::max(current_lower[j], new_lb);
                Real ub = std::min(current_upper[j], new_ub);
                if (!keepCrossingWithinTolerance(lb, ub)) {
                    ++tree_presolve_delta.infeasible;
                    return false;
                }
                if (lb > current_lower[j] + 1e-9 || ub < current_upper[j] - 1e-9) {
                    lp.setColBounds(j, lb, ub);
                    current_lower[j] = lb;
                    current_upper[j] = ub;
                    touched_vars.push_back(j);
                    if (from_rc) {
                        ++rc_tight;
                    } else {
                        ++activity_tight;
                    }
                }
                return true;
            };

            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (!applyTightening(j, dp.getLower(j), dp.getUpper(j), false)) {
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
            }

            symmetry_tightened.clear();
            if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                       &node_work_out)) {
                ++tree_presolve_delta.infeasible;
                flushTreePresolveStats();
                if (use_conflicts) {
                    learnPathConflict();
                }
                return false;
            }
            for (Index j : symmetry_tightened) {
                lp.setColBounds(j, current_lower[j], current_upper[j]);
                touched_vars.push_back(j);
                ++activity_tight;
            }

            // Node-local reduced-cost fixing, owned by the standalone engine so
            // that tree-presolve nodes and plain nodes run exactly the same
            // rule (including integer rounding and the complementarity check).
            // The engine is the single producer of RC tightenings at a node;
            // the tree-presolve counter below records the subset produced while
            // inside this block, which is what the benefit heuristic reads.
            if (run_rc_fixing) {
                node_rc_pass_ran = true;
                auto& rc_tightened = node_scratch.rc_tightened;
                const bool rc_feasible = rc_fixer_.applyLocalFixing(
                    reduced, node_primals_out, node_obj_out, conflict_cutoff, current_lower,
                    current_upper, rc_tightened, rc_delta);
                // Register every touched column even on the infeasible path, so
                // the next node's restore loop puts these bounds back.
                for (Index j : rc_tightened) {
                    lp.setColBounds(j, current_lower[j], current_upper[j]);
                    touched_vars.push_back(j);
                    ++rc_tight;
                }
                if (!rc_feasible) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }

                if (!rc_tightened.empty()) {
                    // Reduced-cost fixing shrank at least one domain, so the
                    // propagator gets another pass over the new domains.
                    ++rc_delta.propagation_triggers;
                    deferFixings(dp, fixings, std::move(duals), rc_tightened);
                    for (Index j : rc_tightened) {
                        dp.setBound(j, current_lower[j], current_upper[j]);
                    }
                    if (!propagateNode(dp)) {
                        ++tree_presolve_delta.infeasible;
                        flushTreePresolveStats();
                        if (use_conflicts) {
                            learnPropagationConflict(node.bound_changes, dp, node_scratch,
                                                     fallback_scope, true, deferred_conflicts,
                                                     &fixings);
                        }
                        return false;
                    }
                    for (Index j = 0; j < problem_.num_cols; ++j) {
                        if (!applyTightening(j, dp.getLower(j), dp.getUpper(j), false)) {
                            flushTreePresolveStats();
                            if (use_conflicts) {
                                learnPathConflict();
                            }
                            return false;
                        }
                    }
                }

                symmetry_tightened.clear();
                if (!enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                           &node_work_out)) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
                for (Index j : symmetry_tightened) {
                    lp.setColBounds(j, current_lower[j], current_upper[j]);
                    touched_vars.push_back(j);
                    ++rc_tight;
                }
            }

            ++tree_presolve_delta.runs;
            // Credit row deductions already installed before the first LP.
            // They count toward the benefit of this run and require no refresh.
            tree_presolve_delta.activity_tightenings += activity_tight + pre_lp_tightenings;
            tree_presolve_delta.reduced_cost_tightenings += rc_tight;
            const Int total_tight = activity_tight + rc_tight;
            if (total_tight > 0) {
                if (!applySos2Bounds()) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    return false;
                }
                const Real prev_obj = node_obj_out;
                const auto refresh = solveNodeLp(true);
                ++tree_presolve_delta.lp_resolves;

                if (refresh.status == Status::Infeasible) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    learnLpInfeasibility(explain_bounds ? &fixings : nullptr,
                                         !node_scratch.rc_tightened.empty());
                    return false;
                }
                if (refresh.status == Status::ObjectiveCutoff) {
                    flushTreePresolveStats();
                    cutoffNodeLp(refresh.objective);
                    return false;
                }
                if (refresh.status != Status::Optimal) {
                    // The node's LP optimum before the tightening still
                    // bounds its subtree (#283).
                    flushTreePresolveStats();
                    recordNodeDroppedWithoutVerdict(node, prev_obj, refresh.status, node_scratch);
                    return false;
                }
                node_obj_out = refresh.objective;
                node_primals_out = lp.getPrimalValues();
                tree_presolve_delta.lp_delta += std::abs(prev_obj - node_obj_out);
                if (cutoffNodeLp(node_obj_out)) {
                    flushTreePresolveStats();
                    return false;
                }

                frac_count = 0;
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    if (problem_.col_type[j] == VarType::Continuous) {
                        continue;
                    }
                    if (!isIntegral(node_primals_out[j], kIntTol)) {
                        ++frac_count;
                    }
                }
                int_inf_out = frac_count;
            }
            flushTreePresolveStats();
        } else {
            ++tree_presolve_delta.skipped;
            flushTreePresolveStats();
        }
    }

    // Standalone node-local reduced-cost fixing. This runs at every node, in
    // serial and parallel alike: the only node where it is skipped is one whose
    // LP solution the tree-presolve block already ran the very same engine over.
    // Statistics go into the stack-local rc_delta and are flushed exactly once.
    if (!node_rc_pass_ran && rc_fixer_.loaded() && incumbent_snapshot < kInf &&
        node_obj_out < pruneBound(incumbent_snapshot)) {
        auto node_rc = lp.getReducedCosts();
        auto duals = explain_bounds ? lp.getDualValues() : std::vector<Real>{};
        auto& rc_local_tightened = node_scratch.rc_tightened;
        rc_local_tightened.clear();
        const bool rc_feasible =
            rc_fixer_.applyLocalFixing(node_rc, node_primals_out, node_obj_out, conflict_cutoff,
                                       current_lower, current_upper, rc_local_tightened, rc_delta);
        // Register every touched column even on the infeasible path, so the
        // next node's restore loop puts these bounds back.
        for (Index j : rc_local_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (!rc_feasible) {
            flushRcStats();
            if (use_conflicts) {
                learnPathConflict();
            }
            return false;
        }
        if (!rc_local_tightened.empty()) {
            // Reduced-cost fixing shrank at least one domain, so re-run domain
            // propagation for this node before the LP is re-solved.
            ++rc_delta.propagation_triggers;
            std::optional<DomainPropagator> fresh;
            DomainPropagator& rc_dp = postLpDomain(fresh);
            DeferredFixings fixings(rc_dp, proof_rows);
            deferFixings(rc_dp, fixings, std::move(duals), rc_local_tightened);
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (current_lower[j] > problem_.col_lower[j] + 1e-9 ||
                    current_upper[j] < problem_.col_upper[j] - 1e-9) {
                    rc_dp.setBound(j, current_lower[j], current_upper[j], reason_path);
                }
            }
            if (!propagateChild(rc_dp)) {
                flushRcStats();
                if (use_conflicts) {
                    learnPropagationConflict(node.bound_changes, rc_dp, node_scratch,
                                             fallback_scope, true, deferred_conflicts, &fixings);
                }
                return false;
            }
            for (Index j = 0; j < problem_.num_cols; ++j) {
                Real lb = std::max(current_lower[j], rc_dp.getLower(j));
                Real ub = std::min(current_upper[j], rc_dp.getUpper(j));
                if (!keepCrossingWithinTolerance(lb, ub)) {
                    flushRcStats();
                    if (use_conflicts) {
                        learnPathConflict();
                    }
                    return false;
                }
                if (lb > current_lower[j] + 1e-9 || ub < current_upper[j] - 1e-9) {
                    lp.setColBounds(j, lb, ub);
                    current_lower[j] = lb;
                    current_upper[j] = ub;
                    touched_vars.push_back(j);
                }
            }
            flushRcStats();

            // Re-solve LP with tightened bounds.
            if (!applySos2Bounds()) {
                return false;
            }
            const auto refresh = solveNodeLp(false);
            if (refresh.status == Status::Infeasible) {
                learnLpInfeasibility(explain_bounds ? &fixings : nullptr, true);
                return false;
            }
            if (refresh.status == Status::ObjectiveCutoff) {
                cutoffNodeLp(refresh.objective);
                return false;
            }
            if (refresh.status == Status::Optimal) {
                node_obj_out = refresh.objective;
                node_primals_out = lp.getPrimalValues();
                if (cutoffNodeLp(node_obj_out)) {
                    return false;
                }
                frac_count = 0;
                for (Index j = 0; j < problem_.num_cols; ++j) {
                    if (problem_.col_type[j] == VarType::Continuous) {
                        continue;
                    }
                    if (!isIntegral(node_primals_out[j], kIntTol)) {
                        ++frac_count;
                    }
                }
                int_inf_out = frac_count;
            } else {
                last_lp_has_bounds = false;
            }
        }
    }
    flushRcStats();
    if (inherit_bounds_) {
        // Fixings by SOS2 are not implied by the LP, so they can raise its
        // objective above what the children start from.
        children_reference_objective =
            last_lp_has_bounds && !sos2_fixed_uninherited ? node_obj_out : -kInf;
    }

    auto& tree_cut_stats = node_stats.cuts;
    std::vector<Cut> node_local_cuts = std::move(node.local_cuts);
    if (!node_local_cuts.empty()) {
        auto& kept = node_scratch.kept_cuts;
        kept.clear();
        kept.reserve(node_local_cuts.size());
        for (auto& cut : node_local_cuts) {
            const Real dist = cutDistanceToBinding(cut, node_primals_out);
            if (dist <= 1e-4) {
                cut.age = 0;
                ++cut.activity;
            } else {
                ++cut.age;
            }

            if (cut.age > 6) {
                if (dist <= 1e-2) {
                    cut.age = 0;
                    ++tree_cut_stats.tree_cuts_revived;
                    kept.push_back(std::move(cut));
                } else {
                    ++tree_cut_stats.tree_cuts_purged;
                }
            } else {
                kept.push_back(std::move(cut));
            }
        }
        node_local_cuts = std::move(kept);
    }

    // Deterministic workers may run the opt-in feedback on private LPs.
    // Only the serial LP can publish global rows across nodes; a worker with
    // the tree cut pool on proposes them to it instead (#796).
    const bool serial_cuts = num_threads_ <= 1;
    auto* const pool_proposals = node_scratch.tree_cut_proposals;
    const bool propagate_tree_cuts = tree_cut_propagation_enabled_;
    bool tree_cut_ran = false;
    if (tree_cuts_enabled_ && cuts_enabled_ && cut_effort_mode_ != CutEffortMode::Off &&
        (serial_cuts || pool_proposals != nullptr ||
         (propagate_tree_cuts && deferred_branching != nullptr)) &&
        node.depth > 0 && frac_count > 0 && problem_.num_cols <= 64) {
        const bool aggressive = (node.depth <= 2);
        const bool conservative = (node.depth <= 8);
        const bool run_tree_rounds = aggressive || (conservative && (node.depth % 2 == 0));
        if (run_tree_rounds) {
            SeparatorManager tree_separators;
            auto tree_config = cut_family_config_;
            tree_config.flow_cover = false;
            tree_config.aggregate = false;
            tree_config.path = false;                   // root only (#761)
            tree_config.tableau = false;                // root only (#882)
            tree_config.implied_bound_probing = false;  // root only (#754)
            tree_config.clique_search = false;          // root only (#903)
            tree_config.mod_k_aggregation = false;      // root only (#755)
            tree_separators.setConfig(tree_config);
            // problem_ carries the global bounds, so strengthened cuts stay
            // eligible for promotion.
            tree_separators.setStrengthenCuts(cut_strengthening_);
            tree_separators.setImpliedIntegers(cutImpliedIntegers());
            if (vb_store_.numVUBs() > 0 || vb_store_.numVLBs() > 0) {
                tree_separators.setVariableBoundStore(&vb_store_);
            }
            const Int max_tree_cuts = aggressive ? 8 : 4;
            tree_separators.setMaxCutsPerFamily(max_tree_cuts);
            const Int max_rounds = aggressive ? 2 : 1;
            const Deadline deadline = lp.getOptions().deadline;
            if (propagate_tree_cuts) {
                tree_separators.setDeadline(deadline);
            }
            Int visits_left = kTreeCutPropagationVisits;
            std::optional<LpProblem> propagation_model;
            const bool scheduled_tree = propagate_tree_cuts && propagation_scheduler_enabled_;
            const bool schedule_cutoff = scheduled_tree && std::isfinite(incumbent_snapshot) &&
                                         (objective_propagator_.loaded() || rc_fixer_.loaded());
            PropagationScheduler schedule_history;
            bool retained_cutoff_bounds = false;

            for (Int round = 0; round < max_rounds; ++round) {
                const Int round_start_visits = visits_left;
                CutPool tree_pool;
                CutSeparationStats tree_stats;
                // A cut that substitutes a node-local row's logical holds only
                // in this subtree. The local rows are named one by one rather
                // than by a watermark: once a round appends a mixed batch, the
                // rows promoted in later rounds sit after a local one and are
                // still global.
                tree_separators.setGlobalRowCount(lp.numRows());
                tree_separators.setLocalRows(temp_local_rows);
                const Int generated =
                    tree_separators.separate(lp, problem_, node_primals_out, tree_pool, tree_stats);
                if (generated == 0) {
                    break;
                }

                auto top_indices = tree_pool.topByEfficacy(max_tree_cuts);
                auto& starts = node_scratch.row_starts;
                auto& col_indices = node_scratch.row_col_indices;
                auto& values = node_scratch.row_values;
                auto& lower = node_scratch.row_lower;
                auto& upper = node_scratch.row_upper;
                starts.clear();
                col_indices.clear();
                values.clear();
                lower.clear();
                upper.clear();
                // The batch can interleave globally promoted and temporary rows.
                std::vector<bool> promoted;
                // Cuts a worker proposes to the pool: temporary rows here.
                std::vector<bool> proposed;

                for (Index idx : top_indices) {
                    const auto& cut = tree_pool[idx];
                    // A cut a separator marked local was derived from data that
                    // only holds in this subtree (a branched bound, a local cut
                    // row), so it can never be promoted however good it looks.
                    // A later tableau can also depend on retained cutoff bounds.
                    const bool promotable = !retained_cutoff_bounds &&
                                            cut.isUnconditionalGlobal() && node.depth <= 2 &&
                                            cut.efficacy >= 0.15;
                    promoted.push_back(serial_cuts && promotable);
                    proposed.push_back(pool_proposals != nullptr && promotable);

                    starts.push_back(static_cast<Index>(col_indices.size()));
                    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
                        col_indices.push_back(cut.indices[k]);
                        values.push_back(cut.values[k]);
                    }
                    lower.push_back(cut.lower);
                    upper.push_back(cut.upper);
                }

                if (lower.empty()) {
                    break;
                }

                const Index base_row = lp.numRows();
                const auto before_basis =
                    propagate_tree_cuts ? lp.getBasis() : std::vector<BasisStatus>{};
                lp.addRows(starts, col_indices, values, lower, upper);
                const auto recordBatchProofRows = [&](LpProblem* global_rows,
                                                      std::vector<Index>& local_rows) {
                    for (Index i = 0; i < static_cast<Index>(top_indices.size()); ++i) {
                        if (!promoted[i]) {
                            local_rows.push_back(base_row + i);
                        } else if (global_rows != nullptr) {
                            const auto& cut = tree_pool[top_indices[i]];
                            appendCertificateRow(*global_rows, cut.indices, cut.values, cut.lower,
                                                 cut.upper);
                        }
                    }
                };
                const auto publishRows = [&] {
                    recordBatchProofRows(node_scratch.conflict_global_rows, temp_local_rows);
                    for (Index i = 0; i < static_cast<Index>(top_indices.size()); ++i) {
                        if (promoted[i]) {
                            ++tree_cut_stats.tree_cuts_global;
                        } else if (proposed[i]) {
                            // Not a local cut: once admitted, the pool's row
                            // reaches this node's children too.
                            pool_proposals->push_back(tree_pool[top_indices[i]]);
                            ++tree_cut_stats.tree_cut_pool_proposed;
                        } else {
                            Cut local_cut = tree_pool[top_indices[i]];
                            local_cut.local = true;
                            local_cut.age = 0;
                            local_cut.activity = 0;
                            node_local_cuts.push_back(std::move(local_cut));
                            ++tree_cut_stats.tree_cuts_local;
                        }
                    }
                };

                DomainPropagationWork propagation;
                std::optional<DomainPropagator> working_domain;
                std::vector<RootCutBound> staged_bounds;
                bool feasible = true;
                if (propagate_tree_cuts && visits_left > 0 && !deadline.passed()) {
                    if (!propagation_model) {
                        auto& model = propagation_model.emplace();
                        model.num_cols = problem_.num_cols;
                        model.num_rows = problem_.num_rows;
                        model.matrix = problem_.matrix;
                        model.col_type = problem_.col_type;
                        model.row_lower = problem_.row_lower;
                        model.row_upper = problem_.row_upper;
                    }
                    auto& domain_model = *propagation_model;
                    domain_model.col_lower = current_lower;
                    domain_model.col_upper = current_upper;
                    std::vector<Index> row_indices;
                    std::vector<Real> row_values;
                    for (Index row = domain_model.num_rows;
                         row < lp.numRows() && !deadline.passed(); ++row) {
                        Real row_lower;
                        Real row_upper;
                        lp.getRowExternal(row, row_indices, row_values, row_lower, row_upper);
                        appendCertificateRow(domain_model, row_indices, row_values, row_lower,
                                             row_upper);
                    }
                    if (!deadline.passed()) {
                        // Branch and cutoff deductions are already in the reconstructed
                        // domain. Keep new bounds in this node's LP and trail, outside
                        // the global model and the independently checked proof rows.
                        auto& dp = working_domain.emplace();
                        dp.load(domain_model);
                        dp.setImpliedIntegers(boundImpliedIntegers());
                        if (cliquePropagationActive()) {
                            dp.setCliqueTable(&clique_table_);
                        }
                        if (implication_graph_.numImplications() > 0) {
                            dp.setImplicationGraph(&implication_graph_);
                        }
                        const Int before_visits =
                            visits_left - (schedule_cutoff ? visits_left / 2 : 0);
                        Int row_visits_left = before_visits;
                        feasible = scheduled_tree ? dp.propagateScheduled(
                                                        row_visits_left, propagation,
                                                        tree_cut_stats.tree_propagation_schedule,
                                                        {.inactive = {},
                                                         .sweep_rows = false,
                                                         .first_new_row = base_row,
                                                         .deadline = &deadline,
                                                         .history = &schedule_history})
                                                  : dp.propagateNewRows(base_row, row_visits_left,
                                                                        propagation, &deadline);
                        visits_left -= before_visits - row_visits_left;
                        node_work_out +=
                            1e-6 * (static_cast<double>(domain_model.matrix.numNonzeros()) +
                                    domain_model.num_rows + before_visits - row_visits_left);
                        if (feasible) {
                            for (Index j = 0; j < problem_.num_cols; ++j) {
                                const Real lb = dp.getLower(j);
                                const Real ub = dp.getUpper(j);
                                if (lb <= ub && (lb > current_lower[j] || ub < current_upper[j])) {
                                    lp.setColBounds(j, lb, ub);
                                    staged_bounds.push_back({j, lb, ub});
                                }
                            }
                        }
                    }
                } else if (!propagate_tree_cuts) {
                    publishRows();
                }

                const Real prev_obj = node_obj_out;
                const auto solveCutLp = [&] {
                    auto result = lp.solve();
                    node_iters_out += result.iterations;
                    node_work_out += result.work_units;
                    return result;
                };
                LpResult tree_result;
                tree_result.status = Status::Infeasible;
                if (feasible) {
                    tree_result = solveCutLp();
                    tree_cut_stats.tree_cut_propagation_resolves += !staged_bounds.empty();
                }
                DomainPropagationWork cutoff_work;
                bool cutoff_retained = false;
                if (schedule_cutoff && working_domain && visits_left > 0 && !deadline.passed() &&
                    tree_result.status == Status::Optimal &&
                    tree_result.objective < pruneBound(incumbent_snapshot)) {
                    // Hold the row worklist across the primary solve. The
                    // initial allowance reserved work for the fresh prices.
                    auto& dp = *working_domain;
                    attachObjectiveCutoff(dp, incumbent_snapshot);
                    const ScheduledReducedCostInput prices{lp, rc_fixer_, conflict_cutoff};
                    const Int before_visits = visits_left;
                    cutoff_retained = dp.propagateScheduled(
                        visits_left, cutoff_work, tree_cut_stats.tree_propagation_schedule,
                        {.sweep_rows = false,
                         .first_new_row = lp.numRows(),
                         .deadline = &deadline,
                         .reduced_cost = rc_fixer_.loaded() ? &prices : nullptr,
                         .history = &schedule_history});
                    node_work_out += 1e-6 * (before_visits - visits_left);
                    const auto bounds_before_cutoff = staged_bounds.size();
                    if (cutoff_retained) {
                        for (Index col = 0; col < problem_.num_cols; ++col) {
                            const Real lb = dp.getLower(col);
                            const Real ub = dp.getUpper(col);
                            Real lp_lower;
                            Real lp_upper;
                            lp.getColBounds(col, lp_lower, lp_upper);
                            if (lb <= ub && (lb > lp_lower || ub < lp_upper)) {
                                staged_bounds.push_back({col, lb, ub});
                            }
                        }
                        const auto cutoff_bounds =
                            std::span<const RootCutBound>{staged_bounds}.subspan(
                                bounds_before_cutoff);
                        if (!cutoff_bounds.empty()) {
                            const auto trial = tryScopedCutBounds(lp, cutoff_bounds);
                            ++tree_cut_stats.tree_cut_propagation_resolves;
                            node_iters_out += trial.iterations;
                            node_work_out += trial.work_units;
                            cutoff_retained = trial.status == Status::Optimal;
                            if (cutoff_retained) {
                                tree_result = trial;
                                retained_cutoff_bounds = true;
                            } else {
                                staged_bounds.resize(bounds_before_cutoff);
                            }
                        }
                    }
                }
                if (propagate_tree_cuts) {
                    tree_cut_stats.tree_cut_propagation_budget_exhaustions +=
                        round_start_visits > 0 && visits_left == 0;
                    const bool retained = tree_result.status == Status::Optimal;
                    auto& work = tree_cut_stats.tree_cut_propagation;
                    addPropagationWork(work, propagation, retained);
                    addPropagationWork(work, cutoff_work, cutoff_retained);
                    if (!retained) {
                        ++tree_cut_stats.tree_cut_propagation_backouts;
                        // A contradiction from a tentative domain has no checked proof.
                        // For an LP ray, replay the branch against a temporary row
                        // mirror with the existing cutoff scope and proof checker.
                        bool certified = false;
                        if (feasible && tree_result.status == Status::Infeasible && use_lp_proofs) {
                            auto local_rows = temp_local_rows;
                            if (serial_cuts) {
                                // Promoted rows extend a copy of the global rows.
                                auto batch_rows = *proof_rows;
                                recordBatchProofRows(&batch_rows, local_rows);
                                certified = learnLpConflictProof(
                                    node.bound_changes, lp, batch_rows, local_rows, conflict_cutoff,
                                    Status::Infeasible, deferred_conflicts);
                            } else {
                                // Off the serial tree nothing is promoted, so the
                                // shared rows serve as they are (#789).
                                recordBatchProofRows(nullptr, local_rows);
                                certified = learnLpConflictProof(
                                    node.bound_changes, lp, *proof_rows, local_rows,
                                    conflict_cutoff, Status::Infeasible, deferred_conflicts);
                            }
                        }
                        for (const auto& bound : staged_bounds) {
                            lp.setColBounds(bound.col, current_lower[bound.col],
                                            current_upper[bound.col]);
                        }
                        std::vector<Index> removed(top_indices.size());
                        std::iota(removed.begin(), removed.end(), base_row);
                        lp.removeRows(removed);
                        lp.setBasis(before_basis);
                        if (certified) {
                            tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                            return false;
                        }
                        auto restored = lp.solve();
                        node_iters_out += restored.iterations;
                        node_work_out += restored.work_units;
                        restored = resolveNodeLpWithoutVerdict(lp, restored, node_iters_out,
                                                               node_work_out);
                        if (restored.status != Status::Optimal) {
                            recordNodeDroppedWithoutVerdict(node, prev_obj, restored.status,
                                                            node_scratch);
                            tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                            return false;
                        }
                        node_obj_out = restored.objective;
                        node_primals_out = lp.getPrimalValues();
                        break;
                    }
                    publishRows();
                    for (const auto& bound : staged_bounds) {
                        current_lower[bound.col] = bound.lower;
                        current_upper[bound.col] = bound.upper;
                        touched_vars.push_back(bound.col);
                    }
                }
                if (tree_result.status != Status::Optimal) {
                    if (tree_result.status == Status::Infeasible &&
                        learnCheckedLpConflict(Status::Infeasible)) {
                        tree_cut_stats.tree_nodes_with_cuts += tree_cut_ran;
                        return false;
                    }
                    break;
                }

                node_obj_out = tree_result.objective;
                node_primals_out = lp.getPrimalValues();
                if (propagate_tree_cuts) {
                    frac_count = 0;
                    for (Index j = 0; j < problem_.num_cols; ++j) {
                        if (problem_.col_type[j] != VarType::Continuous &&
                            !isIntegral(node_primals_out[j], kIntTol)) {
                            ++frac_count;
                        }
                    }
                    int_inf_out = frac_count;
                }
                const Real improvement = std::abs(node_obj_out - prev_obj);
                tree_cut_stats.tree_lp_delta += improvement;
                ++tree_cut_stats.tree_rounds;
                tree_cut_ran = true;
                if ((propagate_tree_cuts && cutoffNodeLp(node_obj_out)) ||
                    (!propagate_tree_cuts && node_obj_out > conflict_cutoff &&
                     learnCheckedLpConflict(Status::Optimal))) {
                    ++tree_cut_stats.tree_nodes_with_cuts;
                    return false;
                }
                if (frac_count == 0 || (scheduled_tree && visits_left == 0) ||
                    (!scheduled_tree && improvement < kCutImprovementTol &&
                     staged_bounds.empty())) {
                    break;
                }
            }
        } else {
            ++tree_cut_stats.tree_nodes_skipped;
        }
    } else if (node.depth > 0 && frac_count > 0) {
        ++tree_cut_stats.tree_nodes_skipped;
    }
    if (tree_cut_ran) {
        ++tree_cut_stats.tree_nodes_with_cuts;
    }

    const bool normalized =
        normalizeSosFixedZeros(problem_, current_lower, current_upper, node_primals_out);
    const auto solvedNode = [&]() {
        BnbNode solved_node = std::move(node);
        solved_node.lp_bound = node_obj_out;
        const auto estimate = [&] {
            std::unique_lock lock(branching_mutex_, std::defer_lock);
            if (!stable_branching) {
                lock.lock();
            }
            return pseudocostNodeEstimate(branching_rule_, problem_, node_primals_out,
                                          node_obj_out);
        };
        solved_node.estimate = estimate();
        solved_node.basis_rows = lp.numRows() - static_cast<Index>(temp_local_rows.size());
        if (node_scratch.tree_rows != nullptr) {
            node_scratch.tree_rows->store(lp, solved_node);
        } else if (temp_local_rows.empty()) {
            solved_node.basis = lp.getBasis();
        } else {
            solved_node.basis.clear();
        }
        solved_node.local_cuts = std::move(node_local_cuts);
        if (inherit_bounds_) {
            solved_node.inherited_bounds = boundsForChildren(
                problem_, std::move(solved_node.inherited_bounds), node_scratch.entry_lower,
                node_scratch.entry_upper, current_lower, current_upper, fallback_cutoff);
        }
        return solved_node;
    };
    if (const auto split = selectNativeSosSplit(problem_, node_primals_out)) {
        const Int depth = node.depth;
        children_out = createSosChildren(solvedNode(), split->left_excluded, split->right_excluded,
                                         current_lower, current_upper);
        if (!children_out.empty()) {
            emitSerialBranch(depth, -1, {BranchDecisionReason::GeneralDisjunction}, mapping);
        }
        return !children_out.empty();
    }

    // Check integer feasibility after any in-tree separation.
    Index branch_var = -1;
    Real branch_value = 0.0;
    if (isFeasibleMip(node_primals_out)) {
        int_inf_out = 0;
        if (node_obj_out >= incumbent_snapshot || isAcceptableIncumbent(node_primals_out)) {
            if (normalized) {
                const Real obj = heuristic_detail::computeObjective(problem_, node_primals_out);
                if (node_obj_out < pruneBound(obj)) {
                    recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error,
                                                    node_scratch);
                }
                node_obj_out = obj;
            }
            return false;  // Caller handles incumbent update.
        }
        // An integral point the incumbent gate rejects (#240). Its LP
        // completion replaces it when that passes; otherwise the node is not
        // done, as other assignments below it may still beat the incumbent:
        // split an unfixed integer column at its value so the point's value
        // is left in one child with a smaller domain. Once every integer is
        // fixed the completion is the node's whole answer, and the node is
        // fathomed as a tolerance call, unless the deadline stopped the
        // completion: that is no answer, and the node is dropped with its
        // bound kept (#351).
        Status completion_status = Status::Optimal;
        const auto repair = [&]() {
            const auto deadline = Deadline::after(timeLeft());
            if (!problem_.hasNativeSos()) {
                return integralNodeIncumbent(node_primals_out, node_obj_out, node_work_out,
                                             deadline, &completion_status);
            }
            LpProblem local = problem_;
            local.col_lower = current_lower;
            local.col_upper = current_upper;
            return completeIncumbent(local, node_primals_out, node_obj_out, node_work_out, deadline,
                                     &completion_status);
        };
        auto repaired = repair();
        if (repaired.has_value()) {
            node_scratch.subtree_proof_qualified = false;
            if (problem_.hasNativeSos() && node_obj_out < pruneBound(repaired->objective)) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error, node_scratch);
            }
            node_primals_out = std::move(repaired->values);
            node_obj_out = repaired->objective;
            return false;
        }
        for (Index j = 0; j < problem_.num_cols && branch_var < 0; ++j) {
            if (problem_.col_type[j] != VarType::Continuous &&
                current_lower[j] < current_upper[j] - 0.5) {
                branch_var = j;
                const Real v = std::round(node_primals_out[j]);
                // createChildren splits at floor/ceil: v - 0.5 gives x <= v-1
                // and x >= v, v + 0.5 gives x <= v and x >= v+1.
                branch_value = v > current_lower[j] + 0.5 ? v - 0.5 : v + 0.5;
            }
        }
        if (branch_var < 0) {
            node_scratch.subtree_proof_qualified = false;
            if (completion_status == Status::TimeLimit) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, completion_status,
                                                node_scratch);
            } else if (problem_.hasNativeSos()) {
                recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Error, node_scratch);
            }
            return false;
        }
    } else {
        frac_count = 0;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (problem_.col_type[j] == VarType::Continuous) {
                continue;
            }
            if (!isIntegral(node_primals_out[j], kIntTol)) {
                ++frac_count;
            }
        }
        int_inf_out = frac_count;
    }

    // Branch with reliability branching (strong-branch bootstrap + pseudocosts),
    // with optional sibling branch-variable reuse.
    const bool forced_branch = branch_var >= 0;
    BranchSelectionTrace branch_trace{forced_branch ? BranchDecisionReason::Forced
                                                    : BranchDecisionReason::Fallback};
    const bool use_sibling_cache = (num_threads_ <= 1);
    if (!forced_branch && use_sibling_cache && node.parent_id >= 0) {
        auto it = sibling_branch_cache_.find(node.parent_id);
        if (it != sibling_branch_cache_.end()) {
            const Index cached = it->second;
            // Some integer column is fractional here, which is what branching on
            // an implied integer column takes besides its own value.
            const auto canReuse = [&] {
                if (problem_.col_type[cached] == VarType::Continuous) {
                    return branching_rule_.canBranchOnImplied(cached, node_primals_out[cached],
                                                              current_lower[cached],
                                                              current_upper[cached]);
                }
                return current_lower[cached] < current_upper[cached] - 1e-9 &&
                       !isIntegral(node_primals_out[cached], kIntTol);
            };
            if (cached >= 0 && cached < problem_.num_cols && canReuse()) {
                branch_var = cached;
                branch_trace.reason = BranchDecisionReason::SiblingReuse;
                ++search_stats_.sibling_cache_hits;
            } else {
                ++search_stats_.sibling_cache_misses;
            }
        }
    }

    BranchingSelection selection;
    if (branch_var < 0) {
        const Real probe_reference = pre_lp_tightened ? node_obj_out : node_result.objective;
        const bool trace_scores = wantSerialBranchScores();
        const ScopedObjectiveCutoff probe_cutoff(lp, lp_cutoff);
        // The node's domain at its fixpoint, set up at the first side checked.
        // It only prunes: none of its deductions reach the LP.
        struct NodeDomain {
            DomainPropagator* propagator = nullptr;
            bool feasible = false;
            ~NodeDomain() {
                if (propagator != nullptr) {
                    propagator->popCheckpoint();
                }
            }
        } domain;
        const BranchSideCheck propagation_refutes = [&](Index col, bool up, Real bound) {
            if (problem_.num_rows == 0) {
                return false;
            }
            if (domain.propagator == nullptr) {
                auto& kept = node_scratch.probe_propagator;
                if (!kept) {
                    kept = std::make_unique<DomainPropagator>();
                    kept->load(problem_);
                    kept->setImpliedIntegers(boundImpliedIntegers());
                }
                kept->pushCheckpoint();
                domain.propagator = kept.get();
                for (const Index j : touched_vars) {
                    kept->setBound(j, current_lower[j], current_upper[j]);
                }
                domain.feasible = kept->propagate(problem_.num_rows);
            }
            // Propagation rounds integer bounds, so it can find the node empty
            // where the LP has a fractional point. Then every side is empty.
            if (!domain.feasible) {
                return true;
            }
            auto& dp = *domain.propagator;
            const Real lower = dp.getLower(col);
            const Real upper = dp.getUpper(col);
            if (up ? bound <= lower : bound >= upper) {
                return false;
            }
            if (up ? bound > upper + kIntTol : bound < lower - kIntTol) {
                return true;
            }
            dp.pushCheckpoint();
            dp.setBound(col, up ? bound : lower, up ? upper : bound);
            const bool feasible = dp.propagate(problem_.num_rows);
            dp.popCheckpoint();
            return !feasible;
        };
        const auto* refutes = tightened != nullptr ? &propagation_refutes : nullptr;
        if (stable_branching) {
            const Int budget = strong_branching_enabled_ && strong_branch_budget_override >= 2
                                   ? strong_branch_budget_override
                                   : branching_rule_.strongBranchProbeBudget();
            auto deferred = branching_rule_.selectDeferred(
                lp, problem_, node_primals_out, current_lower, current_upper, probe_reference,
                budget, deferred_branching->telemetry, deferred_branching->probe_samples,
                node_scratch.strong_branch_probe_threads, refutes);
            branch_var = deferred.variable;
            selection.closed_sides = std::move(deferred.closed_sides);
            selection.refuted = deferred.refuted;
        } else {
            std::lock_guard<std::mutex> lock(branching_mutex_);
            const Int saved_budget = branching_rule_.strongBranchProbeBudget();
            if (strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                branching_rule_.setStrongBranchProbeBudget(strong_branch_budget_override);
            }
            const auto activity = use_conflicts && conflict_activity_branching_enabled_
                                      ? readableConflictScores(deferred_conflicts)
                                      : std::span<const Real>{};
            const BranchInferenceCoverage coverage{history, mapping,
                                                   branch_inference_coverage_stats_,
                                                   inference_branch_score_enabled_};
            const BranchCutoffComparison cutoff_comparison{
                cutoff_history, mapping, branch_cutoff_comparison_stats_,
                branch_cutoff_score_mode_ == BranchCutoffScoreMode::Score};
            // A portfolio arm past the first breaks near-ties among the
            // branching candidates as a restart phase does, under a seed of
            // its own (#800).
            const Int diversify_phase = node_scratch.restart_index + node_scratch.portfolio_arm;
            const std::uint64_t diversify_seed =
                heuristic_seed_ ^
                (static_cast<std::uint64_t>(node_scratch.portfolio_arm) * 0xd1b54a32d192ed03ULL);
            const BranchRestartDiversification diversification{diversify_seed, diversify_phase,
                                                               node.id};
            const BranchSelectionHistories branch_histories{
                history.empty() || node.depth == 0 ? nullptr : &coverage,
                cutoff_history.empty() || node.depth == 0 ||
                        branch_cutoff_score_mode_ == BranchCutoffScoreMode::Off
                    ? nullptr
                    : &cutoff_comparison,
                node_scratch.branch_dual_degeneracy,
                diversify_phase > 0 ? &diversification : nullptr,
                node.depth > 0 ? node_scratch.tree_branch_lookahead_probe_cap : 0};
            const Int saved_probe_threads = branching_rule_.strongBranchProbeThreads();
            if (node_scratch.strong_branch_probe_threads >= 0) {
                branching_rule_.setStrongBranchProbeThreads(
                    node_scratch.strong_branch_probe_threads);
            }
            // An earlier round of this node (#921) has spent probe iterations
            // that countProbeBudgetIterations() counts only after the node.
            branching_rule_.setSpentLpIterations(probe_budget_iterations_,
                                                 branching_stats_.strong_branch_probe_iters);
            selection = branching_rule_.selectWithBranchTrace(
                lp, problem_, node_primals_out, current_lower, current_upper, probe_reference,
                false, branching_stats_, activity, branch_histories,
                trace_scores ? &branch_trace : nullptr, refutes);
            branching_rule_.setStrongBranchProbeThreads(saved_probe_threads);
            if (strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                branching_rule_.setStrongBranchProbeBudget(saved_budget);
            }
            branch_var = selection.variable;
        }
        if (selection.refuted) {
            const auto [column, up, by] = *selection.refuted;
            switch (by) {
                case RefutedBy::Propagation:
                    ++node_stats.sides_refuted_by_propagation;
                    break;
                case RefutedBy::Lp:
                    ++node_stats.sides_refuted_by_lp;
                    break;
                case RefutedBy::Cutoff:
                    ++node_stats.sides_refuted_by_cutoff;
                    break;
            }
            const Int id = node.id;
            const Int parent_id = node.parent_id;
            const Real inherited_bound = node.lp_bound;
            auto [left, right] = createChildren(solvedNode(), column, node_primals_out[column]);
            BnbNode& live = up ? left : right;
            live.id = id;
            live.parent_id = parent_id;
            // This LP may lack rows behind the inherited bound (#827).
            live.lp_bound = std::max(node_obj_out, inherited_bound);
            // Its LP is no sample of a branching on this column.
            live.branch = {};
            live.parent_objective = -kInf;
            *tightened = std::move(live);
            return false;
        }
        Index baseline = selection.cutoff_baseline >= 0 ? selection.cutoff_baseline
                                                        : selection.inference_baseline;
        Index restart_baseline = selection.restart_baseline;
        if (use_conflicts && conflict_branch_override_enabled_ && !hybridBranchScore() &&
            !conflict_activity_branching_enabled_ && branch_var >= 0) {
            const auto scores = readableConflictScores(deferred_conflicts);
            const Index overridden = selectConflictAwareBranchVariable(
                scores, node_primals_out, current_lower, current_upper, branch_var,
                trace_scores ? &branch_trace : nullptr);
            (deferred_conflicts != nullptr ? deferred_conflicts->stats : conflict_stats_)
                .branch_score_overrides += overridden != branch_var;
            branch_var = overridden;
            if (baseline >= 0) {
                baseline = selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, baseline);
            }
            if (restart_baseline >= 0) {
                restart_baseline = selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, restart_baseline);
            }
        }
        // A portfolio arm's own tie-breaks are no restart's (#800).
        if (restart_baseline >= 0 && node_scratch.restart_index > 0) {
            ++search_stats_.restart_branch_eligible;
            search_stats_.restart_branch_last_phase = node_scratch.restart_index;
            if (branch_var != restart_baseline) {
                ++search_stats_.restart_branch_changes;
                if (search_stats_.restart_branch_changes == 1) {
                    search_stats_.first_restart_branch_phase = node_scratch.restart_index;
                    search_stats_.first_restart_branch_node_id = node.id;
                    search_stats_.first_restart_branch_baseline = restart_baseline;
                    search_stats_.first_restart_branch_variable = branch_var;
                }
            }
        }
        if (selection.inference_baseline >= 0) {
            branch_inference_coverage_stats_.recordArbitration(selection, branch_var, baseline);
        }
        if (selection.cutoff_baseline >= 0) {
            branch_cutoff_comparison_stats_.recordArbitration(selection, branch_var, baseline);
        }
    }
    if (branch_var < 0) {
        node_scratch.subtree_proof_qualified = false;
        return false;
    }
    if (!forced_branch) {
        branch_value = node_primals_out[branch_var];
    }
    node_stats.implied_integer_branchings += problem_.col_type[branch_var] == VarType::Continuous;

    const Int depth = node.depth;
    BnbNode solved_node = solvedNode();
    const Real estimate = solved_node.estimate;
    const Real child_bound = solved_node.lp_bound;
    auto [left, right] = createChildren(std::move(solved_node), branch_var, branch_value);
    left.lp_bound = child_bound;
    right.lp_bound = child_bound;
    // A side a probe closed is pruned on this bound without an LP. With LP
    // proofs it is solved, to learn from it.
    if (lp_cutoff && !use_lp_proofs) {
        for (auto* child : {&left, &right}) {
            const Real closed = selection.closedBound(branch_var, child == &right);
            node_stats.probe_closed_children += closed > -kInf;
            child->lp_bound = std::max(child->lp_bound, closed);
        }
    }
    left.parent_objective = children_reference_objective;
    right.parent_objective = children_reference_objective;
    // Children that inherit the clauses' bounds do not get them from the clauses
    // again, so any fingerprint at the child is of a new bound.
    left.parent_clause_bounds = right.parent_clause_bounds = inherit_bounds_ ? 0 : clause_bounds;
    left.estimate = right.estimate = estimate;

    children_out.push_back(std::move(left));
    children_out.push_back(std::move(right));
    emitSerialBranch(depth, branch_var, branch_trace, mapping);
    return true;
}

}  // namespace mipx
