#include "mip_node_run.h"

#include "../heuristics/common.h"
#include "conflict_ray.h"
#include "conflict_watches.h"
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

}  // namespace

bool MipSolver::processNodeRound(
    DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
    std::vector<BnbNode>& children_out, Real& node_obj_out, std::vector<Real>& node_primals_out,
    Int& node_iters_out, double& node_work_out, std::vector<Real>& current_lower,
    std::vector<Real>& current_upper, std::vector<Index>& touched_vars, NodeScratch& node_scratch,
    NodeWorkStats& node_stats, Int& int_inf_out, Int strong_branch_budget_override,
    DeferredBranching* deferred_branching, const DeferredTreePresolve* deferred_tree_presolve,
    DeferredConflicts* deferred_conflicts, bool first_round, std::optional<BnbNode>* tightened) {
    return NodeRun(*this, lp, node, incumbent_snapshot, children_out, node_obj_out,
                   node_primals_out, node_iters_out, node_work_out, current_lower, current_upper,
                   touched_vars, node_scratch, node_stats, int_inf_out,
                   strong_branch_budget_override, deferred_branching, deferred_tree_presolve,
                   deferred_conflicts, first_round, tightened)
        .run();
}

bool MipSolver::NodeRun::run() {
    start();
    if (!applyNodeBounds() || !propagateBeforeLp() || !solveFirstLp() || !presolveInTree() ||
        !fixByReducedCosts() || !separateCuts()) {
        return false;
    }

    const bool normalized =
        normalizeSosFixedZeros(s.problem_, current_lower, current_upper, node_primals_out);
    if (const auto split = selectNativeSosSplit(s.problem_, node_primals_out)) {
        const Int depth = node.depth;
        children_out = createSosChildren(solvedNode(), split->left_excluded, split->right_excluded,
                                         current_lower, current_upper);
        if (!children_out.empty()) {
            s.emitSerialBranch(depth, -1, {BranchDecisionReason::GeneralDisjunction}, mapping);
        }
        return !children_out.empty();
    }
    return settleIntegralPoint(normalized) && branchOnColumn();
}

void MipSolver::NodeRun::recordOutcome(bool closed, std::optional<Int> inferences) {
    const BranchOutcomeSample sample{node.branch.variable, !node.branch.is_upper, closed,
                                     inferences};
    if (deferred_branching != nullptr) {
        deferred_branching->outcomes.push_back(sample);
    } else {
        std::lock_guard<std::mutex> lock(s.branching_mutex_);
        s.branching_rule_.recordOutcome(sample);
    }
}

bool MipSolver::NodeRun::propagateChild(DomainPropagator& dp, bool pre_lp) {
    auto& input = node_scratch.propagation_input_bounds;
    const bool measure = inference != nullptr || live_sample != nullptr;
    if (measure) {
        input.resize(s.problem_.num_cols);
        for (Index j = 0; j < s.problem_.num_cols; ++j) {
            input[j] = {dp.getLower(j), dp.getUpper(j)};
        }
    }
    const auto changes_before = dp.numChanges();
    const bool feasible = pre_lp ? dp.propagate(s.problem_.num_rows) : s.propagateNode(dp);
    std::uint64_t tightened = 0;
    if (measure && feasible) {
        for (Index j = 0; j < s.problem_.num_cols; ++j) {
            if (j != node.branch.variable &&
                (dp.getLower(j) > input[j].first || dp.getUpper(j) < input[j].second)) {
                ++tightened;
            }
        }
    }
    measureChild(feasible, dp.numChanges() - changes_before, tightened);
    return feasible;
}

void MipSolver::NodeRun::measureChild(bool feasible, std::size_t inferences,
                                      std::uint64_t tightened_columns) {
    if (count_inferences) {
        recordOutcome(false, static_cast<Int>(inferences));
        count_inferences = false;
    }
    if (inference != nullptr) {
        --inference->skipped;
        inference->cutoffs += !feasible;
    }
    if (feasible) {
        for (auto* sample : {inference, live_sample}) {
            if (sample != nullptr) {
                ++sample->samples;
                sample->tightened_columns += tightened_columns;
            }
        }
    }
    inference = live_sample = nullptr;
}

void MipSolver::NodeRun::explainNodeBounds(DomainPropagator& dp) {
    if (dp.boundReasons() == nullptr) {
        return;
    }
    // Bounds that follow from the cutoff at the root hold at every node, so
    // a conflict may use them under that cutoff.
    if (use_bound_conflicts || explain_bounds) {
        s.objective_cutoff_bounds_.explain(dp, current_lower, current_upper);
    }
    if (!explain_bounds) {
        return;
    }
    for (const auto& [col, bound, is_upper, level] : node.bound_changes) {
        if (level > 0 && (is_upper ? current_upper[col] <= bound : current_lower[col] >= bound)) {
            dp.setBranchBound(col, is_upper, bound, level);
        }
    }
    explainClauseBounds(node_scratch.clause_trail, dp);
}

void MipSolver::NodeRun::learnPropagationConflict(const DomainPropagator& dp, bool learn_nogood,
                                                  DeferredFixings* fixings) {
    const bool learn_clause = learn_nogood && use_bound_conflicts && learns;
    if (s.learnBoundConflict(node.bound_changes, dp, node_scratch, learn_clause, deferred_conflicts,
                             fixings) ||
        !learn_nogood) {
        return;
    }
    if (learn_clause && !node.bound_changes.empty()) {
        if (s.conflict_replay_enabled_ && node.inherited_bounds && dp.boundReasons() != nullptr) {
            const auto contradiction = dp.boundReasons()->contradiction();
            if (contradiction && contradiction->scope.node_local &&
                contradiction->source != BoundReasonSource::Opaque && replayConflict()) {
                return;
            }
        }
        ++(deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_)
              .bound_conflict_fallbacks;
    }
    learnPathConflict();
}

bool MipSolver::NodeRun::replayConflict() {
    auto& conflict_stats =
        deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_;
    auto& stats = conflict_stats.replays;
    auto& propagator = node_scratch.replay_propagator;
    if (!propagator) {
        propagator = std::make_unique<DomainPropagator>();
        s.loadTreeDomain(*propagator, true);
    }
    DomainPropagator& dp = *propagator;
    dp.setImplicationGraph(s.implication_graph_.numImplications() > 0 ? &s.implication_graph_
                                                                      : nullptr);
    dp.setCliqueTable(s.cliquePropagationActive() ? &s.clique_table_ : nullptr);
    dp.setIncrementalCliques(node_cliques);
    dp.setObjectiveCutoff(nullptr, kInf);
    s.attachObjectiveCutoff(dp, incumbent_snapshot);

    dp.pushCheckpoint();
    dp.setReasonLevel(node.depth);
    s.objective_cutoff_bounds_.explain(dp, current_lower, current_upper);
    for (const auto& [col, bound, is_upper, level] : node.bound_changes) {
        if (level > 0) {
            dp.setBranchBound(col, is_upper, bound, level);
        }
    }
    const auto pass = propagateWithClauses(dp);
    ++stats.tried;
    stats.not_repeated += !pass.failed;
    stats.limited += pass.limited;
    stats.row_visits += pass.row_visits;
    stats.clause_literals += pass.clause_literals;
    if (s.countsConflictWork()) {
        conflict_stats.bound_literal_checks += pass.clause_literals;
    }
    if (pass.conflict) {
        ++stats.learned;
        stats.literals -= conflict_stats.bound_conflict_literals;
        stats.path_literals -= conflict_stats.bound_conflict_path_literals;
        s.publishBoundConflict(node.bound_changes, *pass.conflict, deferred_conflicts);
        stats.literals += conflict_stats.bound_conflict_literals;
        stats.path_literals += conflict_stats.bound_conflict_path_literals;
    } else if (!pass.failed && !pass.limited && marks_reduced_costs) {
        // Would the conflict come up if these bounds had a reason? Only a count,
        // so it leaves no trace in the work that the back-off goes by.
        dp.countReasonWork(nullptr);
        const auto changes = dp.numChanges();
        const auto set = [&](const InheritedBounds::WideBound& bound) {
            const auto col = static_cast<Index>(bound.code / 2);
            const bool is_upper = bound.code % 2 != 0;
            dp.setBound(col, is_upper ? -kInf : bound.value, is_upper ? bound.value : kInf);
        };
        for (const auto* list = node.inherited_bounds.get(); list != nullptr;
             list = list->parent.get()) {
            std::ranges::for_each(list->reduced_cost, set);
        }
        std::ranges::for_each(reduced_cost_bounds, set);
        stats.with_reduced_costs += dp.numChanges() > changes && propagateWithClauses(dp).failed;
        dp.countReasonWork(s.countsConflictWork() ? &s.reason_work_ : nullptr);
    }
    dp.popCheckpoint();
    return pass.conflict.has_value();
}

bool MipSolver::NodeRun::propagateNodeLoop(DomainPropagator& dp) {
    auto& conflict_stats =
        deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_;
    auto& stats = conflict_stats.node_loops;
    auto& used = node_scratch.clause_tightenings;
    used.clear();
    const auto run_pass = [&] {
        auto pass = propagateWithClauses(dp, &used);
        stats.limited += pass.limited;
        stats.row_visits += pass.row_visits;
        stats.clause_literals += pass.clause_literals;
        if (s.countsConflictWork()) {
            conflict_stats.bound_literal_checks += pass.clause_literals;
        }
        return pass;
    };
    ++stats.nodes;
    // A conflict that rests on a bound without a reason teaches nothing, so
    // those come in only once the others have given what they can.
    auto pass = run_pass();
    if (!pass.failed) {
        const auto changes = dp.numChanges();
        for (const Index j : touched_vars) {
            dp.setBound(j, current_lower[j], current_upper[j], reason_path);
        }
        if (dp.numChanges() > changes) {
            ++stats.second_passes;
            pass = run_pass();
        }
    }

    // What the node did not have at its entry is found here. The first pass
    // also derives again what the node inherits.
    const auto beyond_entry = [&](Index col, bool is_upper, Real value) {
        return is_upper ? value < current_upper[col] - 1e-9 : value > current_lower[col] + 1e-9;
    };
    stats.clause_tightenings += static_cast<std::int64_t>(used.size());
    for (const auto& tightening : used) {
        const auto& [col, is_upper, value] = tightening.bound;
        s.recordConflictTightening(tightening, beyond_entry(col, is_upper, value), clause_bounds,
                                   deferred_conflicts);
    }
    std::size_t inferences = 0;
    std::uint64_t tightened_columns = 0;
    dp.collectTightenedColumns(node_scratch.pre_lp_columns);
    for (const Index j : node_scratch.pre_lp_columns) {
        const int endpoints =
            beyond_entry(j, false, dp.getLower(j)) + beyond_entry(j, true, dp.getUpper(j));
        inferences += static_cast<std::size_t>(endpoints);
        tightened_columns += endpoints > 0 && j != node.branch.variable;
    }
    measureChild(!pass.failed, inferences, tightened_columns);
    if (!pass.failed) {
        return true;
    }

    ++stats.failed;
    if (pass.closing_clause) {
        ++conflict_stats.bound_conflict_cutoffs;
        s.recordConflictCutoff(*pass.closing_clause, deferred_conflicts);
    }
    if (pass.conflict) {
        ++stats.learned;
        s.publishBoundConflict(node.bound_changes, *pass.conflict, deferred_conflicts);
        return false;
    }
    if (std::isfinite(fallback_cutoff)) {
        // The path may rest on a clause or on the cutoff's own row.
        fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
    }
    conflict_stats.bound_conflict_fallbacks += !node.bound_changes.empty();
    learnPathConflict();
    return false;
}

MipSolver::NodeRun::ClausePass MipSolver::NodeRun::propagateWithClauses(
    DomainPropagator& dp, std::vector<ClauseTightening>* used) const {
    ClausePass pass;
    const auto& trail = *dp.boundReasons();
    const auto fail = [&](std::optional<LearnedBoundConflict> conflict) {
        pass.failed = true;
        pass.conflict = std::move(conflict);
        return pass;
    };
    // The limit of a propagation after the LP. A clause is charged as the rows
    // that hold as many entries.
    const auto rows = std::max<std::int64_t>(s.problem_.num_rows, 1);
    auto visits_left = static_cast<Int>(std::min<std::int64_t>(
        DomainPropagator::kMaxRowRounds * rows, std::numeric_limits<Int>::max()));
    const auto row_length = s.meanRowLength();
    std::uint64_t uncharged = 0;
    const auto charge = [&](std::uint64_t literals) {
        pass.clause_literals += literals;
        uncharged += literals;
        visits_left -= static_cast<Int>(uncharged / row_length);
        uncharged %= row_length;
    };
    const auto& pool = s.readableConflictPool(deferred_conflicts);
    std::vector<BoundReasonId> supports;
    // Again: a next read may give something though no bound of its has changed.
    enum class Outcome { Done, Again, Failed };
    const auto close = [&](std::size_t index, std::optional<LearnedBoundConflict> conflict) {
        pass.closing_clause = index;
        pass.failed = true;
        pass.conflict = std::move(conflict);
        return Outcome::Failed;
    };
    const auto read_clause = [&](std::size_t index) {
        const auto& clause = pool[index];
        std::uint64_t literals = 0;
        const auto inference = evaluateBoundConflict(
            clause.literals, *clause.bound_scope, dp.lowerBounds(), dp.upperBounds(),
            s.problem_.col_type, conflict_cutoff, &literals);
        charge(literals);
        if (!inference) {
            return Outcome::Done;
        }
        supports.clear();
        for (const auto& part : {inference->antecedents_before, inference->antecedents_after}) {
            for (const auto& premise : part) {
                supports.push_back(
                    trail.explaining(premise.variable, premise.is_upper, premise.bound));
            }
        }
        if (std::ranges::contains(supports, kNoBoundReason)) {
            return Outcome::Again;  // It holds only within a tolerance.
        }
        if (!inference->tightening) {
            return close(index, analyzeBoundConflict(trail, BoundReasonSupports(supports),
                                                     inference->scope));
        }
        dp.setExplainedBound(*inference->tightening, BoundReasonSource::LearnedClause, supports,
                             inference->scope);
        if (trail.contradiction()) {
            return close(index, analyzeBoundConflict(trail));
        }
        if (used != nullptr) {
            used->push_back({index, *inference->tightening});
        }
        // A bound that moves by less than the tolerance stays as it was.
        const auto& [col, is_upper, value] = *inference->tightening;
        const bool holds = is_upper ? dp.getUpper(col) <= value : dp.getLower(col) >= value;
        return holds ? Outcome::Done : Outcome::Again;
    };
    // Each of these two reads the clauses once, and returns false if that ended
    // the propagation.
    const auto scan_pool = [&] {
        for (std::size_t index = 0; index < pool.size(); ++index) {
            if (visits_left <= 0) {
                return false;
            }
            if (pool[index].bound_scope && read_clause(index) == Outcome::Failed) {
                return false;
            }
        }
        return true;
    };
    // A read moves watches, so a parallel node, which shares the pool, scans it.
    auto* const watches = deferred_conflicts == nullptr && pool.size() >= s.min_watched_pool_
                              ? s.clause_watches_.get()
                              : nullptr;
    std::size_t noted = 0;
    const auto note_changes = [&] {
        std::uint64_t reads = 0;
        for (; noted < dp.numChanges(); ++noted) {
            const Index col = dp.changedColumn(noted);
            watches->noteChange(col, dp.lowerBounds(), dp.upperBounds(), reads);
        }
        charge(reads);
    };
    const auto read_watched = [&] {
        watches->beginPass();
        note_changes();
        while (const auto slot = watches->take()) {
            if (visits_left <= 0) {
                return false;
            }
            const auto clause =
                std::ranges::lower_bound(pool, watches->id(*slot), {}, &ConflictClause::id);
            const auto outcome = read_clause(static_cast<std::size_t>(clause - pool.begin()));
            if (outcome == Outcome::Failed) {
                return false;
            }
            note_changes();
            if (outcome == Outcome::Again) {
                watches->keep(*slot);
            }
        }
        return true;
    };
    if (watches != nullptr) {
        watches->beginLoop(s.problem_.col_lower, s.problem_.col_upper);
    }
    while (true) {
        // The bounds that were just set may already cross.
        if (trail.contradiction()) {
            return fail(analyzeBoundConflict(trail));
        }
        const Int before = visits_left;
        const bool feasible = dp.propagateWithRowBudget(visits_left);
        pass.row_visits += static_cast<std::uint64_t>(before - visits_left);
        if (!feasible) {
            return fail(analyzeBoundConflict(trail));
        }
        // A clause that tightened a bound at an ancestor left it to this node
        // without a reason, so a replay reads the clauses itself.
        const auto changes = dp.numChanges();
        const bool read_all = watches != nullptr ? read_watched() : scan_pool();
        if (pass.failed) {
            return pass;
        }
        if (!read_all || visits_left <= 0) {
            pass.limited = true;
            return pass;
        }
        if (dp.numChanges() == changes) {
            return pass;
        }
    }
}

void MipSolver::NodeRun::markReducedCostBounds(Index col) {
    if (!marks_reduced_costs) {
        return;
    }
    Real lower = 0.0;
    Real upper = 0.0;
    lp.getColBounds(col, lower, upper);
    const auto code = 2 * static_cast<std::uint32_t>(col);
    if (current_lower[col] > lower) {
        reduced_cost_bounds.push_back({code, current_lower[col]});
    }
    if (current_upper[col] < upper) {
        reduced_cost_bounds.push_back({code + 1, current_upper[col]});
    }
}

void MipSolver::NodeRun::deferFixings(DomainPropagator& dp, DeferredFixings& deferred_fixings,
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
    (deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_)
        .rc_bounds_deferred +=
        deferred_fixings.set(std::move(duals), temp_local_rows, conflict_cutoff, fixings);
    for (const auto& [col, is_upper, value] : fixings) {
        // On a continuous column the bound set is a little weaker, to leave
        // room for safe rounding. The node takes that one, as the tighter
        // one would go to dp without a reason and pass that on to all that
        // follows.
        Real& bound = is_upper ? current_upper[col] : current_lower[col];
        const Real set = is_upper ? dp.getUpper(col) : dp.getLower(col);
        if (s.problem_.col_type[col] == VarType::Continuous &&
            (is_upper ? set > bound : set < bound)) {
            bound = set;
            lp.setColBounds(col, current_lower[col], current_upper[col]);
        }
    }
}

void MipSolver::NodeRun::learnPathConflict() {
    s.learnConflictFromNode(node.bound_changes, false, nullptr, nullptr, {}, fallback_scope,
                            deferred_conflicts);
}

bool MipSolver::NodeRun::learnCheckedLpConflict(Status status) {
    return use_lp_proofs &&
           s.learnLpConflictProof(node.bound_changes, lp, *proof_rows, temp_local_rows,
                                  conflict_cutoff, status, deferred_conflicts);
}

void MipSolver::NodeRun::learnLpInfeasibility(DeferredFixings* reasons, bool after_fixing) {
    if (learnCheckedLpConflict(Status::Infeasible)) {
        return;
    }
    if (use_conflicts && !learns) {
        learnPathConflict();
    } else if (use_conflicts) {
        s.learnConflictFromNode(node.bound_changes, true, &lp,
                                s.conflictRayShorteningActive() ? proof_rows : nullptr,
                                temp_local_rows, fallback_scope, deferred_conflicts,
                                &node_scratch.clause_trail, reasons, conflict_cutoff, after_fixing);
    }
}

bool MipSolver::NodeRun::cutoffNodeLp(Real objective) {
    if (!(incumbent_snapshot < kInf && objective >= s.pruneBound(incumbent_snapshot))) {
        return false;
    }
    if (objective > conflict_cutoff) {
        learnCheckedLpConflict(Status::Optimal);
    }
    return true;
}

LpResult MipSolver::NodeRun::solveNodeLp(bool retry_without_verdict) {
    const ScopedObjectiveCutoff scope(lp, lp_cutoff);
    auto result = lp.solve();
    Int iterations = result.iterations;
    node_work_out += result.work_units;
    if (retry_without_verdict) {
        result = s.resolveNodeLpWithoutVerdict(lp, result, iterations, node_work_out);
    }
    node_iters_out += iterations;
    node_stats.node_lp_iterations += iterations;
    node_stats.node_lp_cutoffs += result.status == Status::ObjectiveCutoff;
    return result;
}

bool MipSolver::NodeRun::applyCliques() {
    if (!node_cliques) {
        return true;
    }
    auto& cliques = node_scratch.cliques;
    const bool feasible =
        cliques.propagate(s.clique_table_, current_lower, current_upper, touched_vars);
    node_work_out += static_cast<double>(cliques.literalsRead()) * 1e-6;
    node_stats.clique_literals_read += static_cast<std::uint64_t>(cliques.literalsRead());
    node_stats.clique_fixings += cliques.fixings().size();
    for (const auto& fixing : cliques.fixings()) {
        const Index j = fixing.bound.variable;
        lp.setColBounds(j, current_lower[j], current_upper[j]);
        if (record_trail) {
            node_scratch.clause_trail.record(s.clique_table_, fixing);
        }
    }
    if (feasible) {
        return true;
    }
    ++node_stats.clique_cutoffs;
    if (use_conflicts) {
        if (s.learnCliqueConflict(node.bound_changes, cliques.conflict(), node_scratch.clause_trail,
                                  fallback_scope, deferred_conflicts)) {
            ++node_stats.clique_cutoffs_explained;
        } else {
            learnPathConflict();
        }
    }
    return false;
}

bool MipSolver::NodeRun::applySos2Bounds() {
    if (!s.sos2_propagation_enabled_ || s.problem_.native_sos2.empty()) {
        return true;
    }
    auto& tightened = node_scratch.rc_tightened;
    tightened.clear();
    const auto stats = propagateSos2(s.problem_, current_lower, current_upper, &tightened);
    addSos2PropagationStats(node_stats.sos2_propagation, stats);
    node_work_out += static_cast<double>(stats.member_visits) * 1e-6;
    for (Index j : tightened) {
        lp.setColBounds(j, 0.0, 0.0);
        touched_vars.push_back(j);
        sos2_fixed_uninherited |=
            s.problem_.col_type[j] != VarType::Integer && s.problem_.col_type[j] != VarType::Binary;
    }
    if (stats.prunes > 0) {
        // A refresh can be pruned after the first LP populated these.
        node_primals_out.clear();
        int_inf_out = -1;
        return false;
    }
    return true;
}

void MipSolver::NodeRun::flushRcStats() {
    s.mergeRcFixingStatsDelta(rc_delta);
    rc_delta = {};
}

DomainPropagator& MipSolver::NodeRun::postLpDomain(std::optional<DomainPropagator>& fresh) {
    const bool kept = kept_domain.propagator != nullptr;
    if (!kept) {
        s.loadTreeDomain(fresh.emplace(), record_post_lp_reasons);
    }
    DomainPropagator& dp = kept ? *kept_domain.propagator : *fresh;
    if (s.implication_graph_.numImplications() > 0) {
        dp.setImplicationGraph(&s.implication_graph_);
    }
    if (s.cliquePropagationActive()) {
        dp.setCliqueTable(&s.clique_table_);
        dp.setIncrementalCliques(node_cliques);
        if (dp.hasCliqueTable()) {
            s.clique_node_attachments_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    s.attachObjectiveCutoff(dp, incumbent_snapshot);
    dp.setReasonLevel(node.depth);
    if (!kept) {
        explainNodeBounds(dp);
    } else if (explain_bounds) {
        explainClauseBounds(node_scratch.clause_trail, dp);
    }
    return dp;
}

BnbNode MipSolver::NodeRun::solvedNode() {
    BnbNode solved_node = std::move(node);
    solved_node.lp_bound = node_obj_out;
    const auto estimate = [&] {
        std::unique_lock lock(s.branching_mutex_, std::defer_lock);
        if (!stable_branching) {
            lock.lock();
        }
        return pseudocostNodeEstimate(s.branching_rule_, s.problem_, node_primals_out,
                                      node_obj_out);
    };
    solved_node.estimate = estimate();
    solved_node.basis_rows = lp.numRows() - static_cast<Index>(temp_local_rows.size());
    if (node_scratch.tree_rows != nullptr) {
        node_scratch.tree_rows->store(lp, solved_node);
    } else if (temp_local_rows.empty()) {
        solved_node.basis = StoredBasis(lp.getBasis());
    } else {
        solved_node.basis = {};
    }
    solved_node.local_cuts = std::move(node_local_cuts);
    if (s.inherit_bounds_) {
        solved_node.inherited_bounds =
            boundsForChildren(s.problem_, std::move(solved_node.inherited_bounds),
                              node_scratch.entry_lower, node_scratch.entry_upper, current_lower,
                              current_upper, fallback_cutoff, reduced_cost_bounds);
    }
    return solved_node;
}

void MipSolver::NodeRun::start() {
    children_out.clear();
    node_iters_out = 0;
    node_work_out = 0.0;
    int_inf_out = -1;
    node_stats.nodes_solved += first_round;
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
    if (use_lp_proofs) {
        proof_budget_work.total =
            &(deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_)
                 .lp_proof_node_lp_work;
    }
    // A batch task's pool is aged when its conflicts are committed.
    if (first_round && use_conflicts && deferred_conflicts == nullptr) {
        s.ageConflictPool();
    }
    if (s.lp_objective_cutoff_enabled_ && incumbent_snapshot < kInf) {
        lp_cutoff = s.pruneBound(incumbent_snapshot);
        if (use_lp_proofs) {
            lp_cutoff =
                std::max(*lp_cutoff,
                         conflict_cutoff + 1e-9 * std::max<Real>(1.0, std::abs(conflict_cutoff)));
        }
    }
    if (s.node_lp_iter_limit_ >= 0) {
        lp.setIterationLimit(s.node_lp_iter_limit_);
    }
}

bool MipSolver::NodeRun::applyNodeBounds() {
    // Skip if pruned by bound (might have changed since pop).
    if (incumbent_snapshot < kInf && node.lp_bound >= s.pruneBound(incumbent_snapshot)) {
        return false;
    }

    // Any return from here to the LP closes the node: a cutoff of its branching.
    closed_before_lp.armed = record_outcomes;

    // Restore variables touched by the previous node to root bounds.
    auto t0 = SolveClock::now();
    for (Index j : touched_vars) {
        if (current_lower[j] != s.problem_.col_lower[j] ||
            current_upper[j] != s.problem_.col_upper[j]) {
            lp.setColBounds(j, s.problem_.col_lower[j], s.problem_.col_upper[j]);
            current_lower[j] = s.problem_.col_lower[j];
            current_upper[j] = s.problem_.col_upper[j];
        }
    }
    touched_vars.clear();
    node_scratch.clause_trail.clear();
    node_cliques = s.node_clique_propagation_ && s.cliquePropagationActive();
    // A clique's own conflict is resolved through the trail without the LP's rows.
    record_trail = explain_bounds || (node_cliques && learns);
    if (node_cliques) {
        node_scratch.cliques.reset(s.clique_table_, s.problem_.num_cols);
        touched_vars.insert(touched_vars.end(), s.clique_seeds_.begin(), s.clique_seeds_.end());
    }
    std::vector<Index> symmetry_tightened;
    if (!s.enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                 &node_work_out)) {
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
    if (node_scratch.var_epoch.size() != static_cast<std::size_t>(s.problem_.num_cols)) {
        node_scratch.var_epoch.assign(static_cast<std::size_t>(s.problem_.num_cols), 0);
        node_scratch.var_pos.assign(static_cast<std::size_t>(s.problem_.num_cols), -1);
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
        if (bc.variable < 0 || bc.variable >= s.problem_.num_cols) {
            continue;
        }
        Index pos = -1;
        if (node_scratch.var_epoch[bc.variable] != epoch) {
            node_scratch.var_epoch[bc.variable] = epoch;
            pos = static_cast<Index>(vars.size());
            node_scratch.var_pos[bc.variable] = pos;
            vars.push_back(bc.variable);
            node_lb.push_back(s.problem_.col_lower[bc.variable]);
            node_ub.push_back(s.problem_.col_upper[bc.variable]);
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
    if (!s.enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
                                 &node_work_out)) {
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
    if (!s.orbital_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitalFixingPropagator::Result fixed =
            s.orbital_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                    symmetry_tightened, node_scratch.orbital_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            s.orbital_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            s.orbital_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            s.orbital_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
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
    if (!s.orbitopal_fixing_.empty() && !node.bound_changes.empty()) {
        symmetry_tightened.clear();
        const OrbitopalFixingPropagator::Result fixed =
            s.orbitopal_fixing_.apply(node.bound_changes, current_lower, current_upper,
                                      symmetry_tightened, node_scratch.orbitopal_fixing);
        node_work_out += static_cast<double>(fixed.work) * kSymmetryWorkUnit;
        for (Index j : symmetry_tightened) {
            lp.setColBounds(j, current_lower[j], current_upper[j]);
            touched_vars.push_back(j);
        }
        if (fixed.fixed > 0) {
            s.orbitopal_fixing_nodes_.fetch_add(1, std::memory_order_relaxed);
            s.orbitopal_fixing_columns_.fetch_add(fixed.fixed, std::memory_order_relaxed);
        }
        if (!fixed.feasible) {
            s.orbitopal_fixing_cutoffs_.fetch_add(1, std::memory_order_relaxed);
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
    if (s.rc_fixer_.loaded()) {
        auto& rc_global_tightened = node_scratch.rc_tightened;
        rc_global_tightened.clear();
        const bool rc_global_ok =
            s.rc_fixer_.enforceGlobalFixings(current_lower, current_upper, rc_global_tightened);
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
    if (s.objective_propagator_.loaded()) {
        if (s.objective_cutoff_bounds_.refresh(s.objectivePropagationCutoff(incumbent_snapshot))) {
            s.obj_prop_repropagations_.fetch_add(1, std::memory_order_relaxed);
        }
        auto& obj_tightened = node_scratch.rc_tightened;
        obj_tightened.clear();
        const bool obj_ok =
            s.objective_cutoff_bounds_.enforce(current_lower, current_upper, obj_tightened);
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

    use_root_learning = use_conflicts && s.root_learning_clauses_active_;
    // A clause from a ray rechecked under the cutoff bounds is scoped (#809).
    use_ray_clauses = use_conflicts && s.conflictRayShorteningActive() && proof_rows != nullptr;
    reads_scoped_clauses =
        use_bound_conflicts || use_lp_proofs || use_ray_clauses || use_root_learning;
    if (s.inherit_bounds_) {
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
        for (Index col = 0; col < s.problem_.num_cols; ++col) {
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

    const bool sos2_feasible = applySos2Bounds();
    node_stats.bound_apply_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();
    if (!sos2_feasible) {
        return false;
    }
    if (use_conflicts && s.isConflictTriggered(node_scratch, deferred_conflicts)) {
        return false;
    }

    return true;
}

bool MipSolver::NodeRun::propagateBeforeLp() {
    bool bound_conflict_tightened = false;
    bool clause_sos2_tightened = false;
    // A quiet node of the back-off reads no clauses, so it has no loop either.
    const bool loops = s.node_propagation_loop_enabled_ && use_bound_conflicts && explain_bounds &&
                       !use_reconvergence_cuts && node.depth > 0 && s.problem_.num_rows > 0;
    if (reads_scoped_clauses && learns && !loops) {
        const auto before = touched_vars.size();
        if (!s.propagateBoundConflicts(lp, conflict_cutoff, current_lower, current_upper,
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

    binary_lite = s.tree_presolve_binary_lite_profile_active_;
    const Int tree_presolve_max_depth =
        binary_lite ? std::min(s.tree_presolve_max_depth_, kTreePresolveBinaryLiteMaxDepth)
                    : s.tree_presolve_max_depth_;
    const Int tree_presolve_depth_frequency =
        binary_lite
            ? std::max(s.tree_presolve_depth_frequency_, kTreePresolveBinaryLiteDepthFrequency)
            : s.tree_presolve_depth_frequency_;
    // Mixed continuous MIPs need additional hardening before activity bounds
    // of continuous columns are trusted in-tree.
    tree_presolve_eligible =
        s.tree_presolve_enabled_ && s.model_continuous_vars_ == 0 &&
        (s.num_threads_ <= 1 || s.parallel_mode_ == ParallelMode::Opportunistic ||
         deferred_tree_presolve != nullptr) &&
        node.depth > 0 && node.depth <= tree_presolve_max_depth;
    depth_gate = tree_presolve_eligible && node.depth % tree_presolve_depth_frequency == 0;
    const bool keep_pre_lp_bounds = s.pre_lp_propagation_bounds_enabled_ || loops;
    const bool prune_pre_lp =
        s.pre_lp_propagation_enabled_ || keep_pre_lp_bounds || use_bound_conflicts;
    bool pre_lp_moved_branching = false;
    if ((prune_pre_lp || use_reconvergence_cuts) && node.depth > 0 && s.problem_.num_rows > 0) {
        auto& propagator = node_scratch.pre_lp_propagator;
        if (!propagator) {
            propagator = std::make_unique<DomainPropagator>();
            s.loadTreeDomain(*propagator, keep_pre_lp_bounds
                                              ? may_explain_bounds || may_record_reasons
                                              : may_record_reasons);
        }
        propagator->pushCheckpoint();
        if (!(keep_pre_lp_bounds ? record_post_lp_reasons : record_reasons)) {
            propagator->pauseReasons();
        }
        propagator->setReasonLevel(node.depth);
        if (loops) {
            // From here on kept_domain restores it, on every way out.
            kept_domain.propagator = propagator.get();
            if (s.implication_graph_.numImplications() > 0) {
                propagator->setImplicationGraph(&s.implication_graph_);
            }
            if (s.cliquePropagationActive()) {
                propagator->setCliqueTable(&s.clique_table_);
                propagator->setIncrementalCliques(node_cliques);
            }
            s.attachObjectiveCutoff(*propagator, incumbent_snapshot);
        }
        explainNodeBounds(*propagator);
        if (!loops) {
            for (Index j : touched_vars) {
                propagator->setBound(j, current_lower[j], current_upper[j], reason_path);
            }
        }
        const Int before_rows = loops ? 0 : propagator->numTightened();
        // Deductions made within the row visit budget hold even if the
        // propagator stops before reaching a fixpoint.
        // Cut-only exploration follows the full propagation chain. Only the
        // independently checked LP cut may influence the search in this mode.
        const bool feasible = loops          ? propagateNodeLoop(*propagator)
                              : prune_pre_lp ? propagateChild(*propagator, true)
                                             : propagator->propagate();
        if (feasible && keep_pre_lp_bounds && propagator->numTightened() > before_rows) {
            propagator->collectTightenedColumns(node_scratch.pre_lp_columns);
            for (const Index j : node_scratch.pre_lp_columns) {
                // Rounding makes an integer column's bound safe. That of a
                // continuous one only prunes and explains.
                if (s.problem_.col_type[j] != VarType::Integer &&
                    s.problem_.col_type[j] != VarType::Binary && !propagator->isImpliedInteger(j)) {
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
        if (loops) {
            if (!feasible) {
                ++node_stats.pre_lp_propagation_pruned;
                return false;
            }
            if (std::isfinite(fallback_cutoff)) {
                // A continuous column's bound stays in the domain, and it too may
                // rest on a clause or on the cutoff's row.
                fallback_scope = BoundReasonScope{.cutoff = fallback_cutoff};
            }
        }
        if (!feasible) {
            if (use_conflicts) {
                learnPropagationConflict(*propagator, prune_pre_lp);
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
    if (s.systematic_probing_enabled_ && s.implication_graph_.numImplications() > 0) {
        // Let the row propagation above record its own reasons before
        // importing fixings whose sources are not on the branch path.
        const auto t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible =
            s.applyProbingImplications(lp, current_lower, current_upper, touched_vars, node_stats);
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
        const auto t0 = SolveClock::now();
        const auto before = touched_vars.size();
        const bool feasible = applyCliques();
        node_stats.bound_apply_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
        if (!feasible) {
            return false;
        }
        if (touched_vars.size() > before) {
            uninherited_clique_fixings = !s.inherit_bounds_;
            if (!applySos2Bounds()) {
                return false;
            }
        }
    }
    // A node that inherits its parent's row bounds starts from them, so those
    // found here are part of what the branching does. But a sample is a gain per
    // unit that the branching moves its column, which does not hold if they move
    // it on.
    const bool uninherited_row_bounds = pre_lp_tightenings > 0 && !s.inherit_bounds_;
    const bool other_pre_lp_tightened = pre_lp_moved_branching || uninherited_row_bounds ||
                                        pre_lp_sos2_tightened || probing_implication_tightened ||
                                        uninherited_clique_fixings;
    pre_lp_tightened = pre_lp_tightenings > 0 || other_pre_lp_tightened || bound_conflict_tightened;
    local_pre_lp_tightened = other_pre_lp_tightened || clause_sos2_tightened;

    return true;
}

bool MipSolver::NodeRun::solveFirstLp() {
    // Set basis for warm-start.
    auto t0 = SolveClock::now();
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
        std::vector<BasisStatus> basis;
        node.basis.copyTo(basis);
        lp.setBasis(basis);
    } else if ((node_scratch.slack_cuts != nullptr || pool_worker) && !node.basis.empty() &&
               node.basis_rows < lp.numRows()) {
        // The tree only appends global rows, so the basis lacks the last ones:
        // put-back root cuts (#766), or the tree cut pool's rows (#796).
        ++node_stats.warm_starts;
        std::vector<BasisStatus> basis;
        node.basis.copyTo(basis);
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
    node_result = solveNodeLp(true);
    if (node_scratch.node_cuts != nullptr) {
        node_scratch.node_cuts->countLpWork(node_result.work_units);
    }
    node_stats.lp_solve_seconds += std::chrono::duration<double>(SolveClock::now() - t0).count();

    const bool cutoff = node_result.status == Status::ObjectiveCutoff ||
                        (node_result.status == Status::Optimal && incumbent_snapshot < kInf &&
                         node_result.objective >= s.pruneBound(incumbent_snapshot));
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
    if (first_round && s.tree_pseudocosts_enabled_ && !local_pre_lp_tightened &&
        node.parent_clause_bounds == clause_bounds) {
        const auto sample = TreePseudocostSample::fromChild(node, node_result.status,
                                                            node_result.objective, cutoff);
        if (deferred_branching != nullptr) {
            deferred_branching->tree_sample = sample;
            deferred_branching->tree_sample_under_clauses = clause_bounds != 0;
        } else {
            std::lock_guard<std::mutex> lock(s.branching_mutex_);
            const bool updated = s.branching_rule_.updateFromChild(sample, s.branching_stats_);
            if (updated && clause_bounds != 0) {
                ++(deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_)
                      .clause_pseudocost_updates;
            }
        }
    }

    // After the pseudocost sample, which is to show the branch's effect alone.
    // With local rows in the LP, a new global row would not be the last one.
    if (node_scratch.slack_cuts != nullptr && node_scratch.from_queue && temp_local_rows.empty()) {
        t0 = SolveClock::now();
        node_result =
            s.separateSlackCuts(lp, node_scratch, node_result, incumbent_snapshot, current_lower,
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
        s.recordNodeDroppedWithoutVerdict(node, node.lp_bound, node_result.status,
                                          NodeDropPlace::NodeLp, node_scratch);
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
    children_reference_objective = local_pre_lp_tightened ? -kInf : node_result.objective;
    node_primals_out = lp.getPrimalValues();

    // Count integer infeasibilities (fractional integer variables).
    frac_count = 0;
    for (Index j = 0; j < s.problem_.num_cols; ++j) {
        if (s.problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (!isIntegral(node_primals_out[j], kIntTol)) {
            ++frac_count;
        }
    }
    int_inf_out = frac_count;

    return true;
}

bool MipSolver::NodeRun::presolveInTree() {
    if (!tree_presolve_eligible) {
        return true;
    }
    const Int tree_presolve_min_frac =
        binary_lite ? std::max(s.tree_presolve_min_frac_, kTreePresolveBinaryLiteMinFrac)
                    : s.tree_presolve_min_frac_;
    const auto tree_presolve_snapshot = deferred_tree_presolve != nullptr
                                            ? deferred_tree_presolve->snapshot
                                            : s.treePresolveStatsSnapshot();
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
            s.mergeTreePresolveStatsDelta(tree_presolve_delta);
        }
        flushRcStats();
        tree_presolve_stats_flushed = true;
    };
    const bool frac_gate = !binary_lite && frac_count >= tree_presolve_min_frac;

    bool benefit_skip = false;
    const Int benefit_skip_runs = binary_lite ? 4 : 6;
    if (tree_presolve_snapshot.runs >= benefit_skip_runs) {
        const Real avg_tight = static_cast<Real>(tree_presolve_snapshot.activity_tightenings +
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
        for (Index j = 0; j < s.problem_.num_cols; ++j) {
            if (current_lower[j] > s.problem_.col_lower[j] + 1e-9 ||
                current_upper[j] < s.problem_.col_upper[j] - 1e-9) {
                dp.setBound(j, current_lower[j], current_upper[j], reason_path);
            }
        }

        if (!propagateChild(dp)) {
            ++tree_presolve_delta.infeasible;
            flushTreePresolveStats();
            if (use_conflicts) {
                learnPropagationConflict(dp);
            }
            return false;
        }

        // Save the duals from the solve that produced the primal and
        // objective before installing any post-LP deductions.
        const bool run_rc_fixing = s.rc_fixer_.loaded() && incumbent_snapshot < kInf &&
                                   node_obj_out < s.pruneBound(incumbent_snapshot);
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

        for (Index j = 0; j < s.problem_.num_cols; ++j) {
            if (!applyTightening(j, dp.getLower(j), dp.getUpper(j), false)) {
                flushTreePresolveStats();
                if (use_conflicts) {
                    learnPathConflict();
                }
                return false;
            }
        }

        std::vector<Index> symmetry_tightened;
        if (!s.enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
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
            const bool rc_feasible = s.rc_fixer_.applyLocalFixing(
                reduced, node_primals_out, node_obj_out, conflict_cutoff, current_lower,
                current_upper, rc_tightened, rc_delta);
            // Register every touched column even on the infeasible path, so
            // the next node's restore loop puts these bounds back.
            for (Index j : rc_tightened) {
                markReducedCostBounds(j);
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
                if (!s.propagateNode(dp)) {
                    ++tree_presolve_delta.infeasible;
                    flushTreePresolveStats();
                    if (use_conflicts) {
                        learnPropagationConflict(dp, true, &fixings);
                    }
                    return false;
                }
                for (Index j = 0; j < s.problem_.num_cols; ++j) {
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
            if (!s.enforceSymmetryBounds(current_lower, current_upper, &symmetry_tightened,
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
                s.recordNodeDroppedWithoutVerdict(node, prev_obj, refresh.status,
                                                  NodeDropPlace::TreePresolveLp, node_scratch);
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
            for (Index j = 0; j < s.problem_.num_cols; ++j) {
                if (s.problem_.col_type[j] == VarType::Continuous) {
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

    return true;
}

bool MipSolver::NodeRun::fixByReducedCosts() {
    // Cleared when the LP gave no optimum for the bounds fixed last.
    bool last_lp_has_bounds = true;
    // Standalone node-local reduced-cost fixing. This runs at every node, in
    // serial and parallel alike: the only node where it is skipped is one whose
    // LP solution the tree-presolve block already ran the very same engine over.
    // Statistics go into the stack-local rc_delta and are flushed exactly once.
    if (!node_rc_pass_ran && s.rc_fixer_.loaded() && incumbent_snapshot < kInf &&
        node_obj_out < s.pruneBound(incumbent_snapshot)) {
        auto node_rc = lp.getReducedCosts();
        auto duals = explain_bounds ? lp.getDualValues() : std::vector<Real>{};
        auto& rc_local_tightened = node_scratch.rc_tightened;
        rc_local_tightened.clear();
        const bool rc_feasible = s.rc_fixer_.applyLocalFixing(
            node_rc, node_primals_out, node_obj_out, conflict_cutoff, current_lower, current_upper,
            rc_local_tightened, rc_delta);
        // Register every touched column even on the infeasible path, so the
        // next node's restore loop puts these bounds back.
        for (Index j : rc_local_tightened) {
            markReducedCostBounds(j);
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
            for (Index j = 0; j < s.problem_.num_cols; ++j) {
                if (current_lower[j] > s.problem_.col_lower[j] + 1e-9 ||
                    current_upper[j] < s.problem_.col_upper[j] - 1e-9) {
                    rc_dp.setBound(j, current_lower[j], current_upper[j], reason_path);
                }
            }
            if (!propagateChild(rc_dp)) {
                flushRcStats();
                if (use_conflicts) {
                    learnPropagationConflict(rc_dp, true, &fixings);
                }
                return false;
            }
            for (Index j = 0; j < s.problem_.num_cols; ++j) {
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
                for (Index j = 0; j < s.problem_.num_cols; ++j) {
                    if (s.problem_.col_type[j] == VarType::Continuous) {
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
    if (s.inherit_bounds_) {
        // Fixings by SOS2 are not implied by the LP, so they can raise its
        // objective above what the children start from.
        children_reference_objective =
            last_lp_has_bounds && !sos2_fixed_uninherited ? node_obj_out : -kInf;
    }

    return true;
}

bool MipSolver::NodeRun::separateCuts() {
    auto& tree_cut_stats = node_stats.cuts;
    node_local_cuts = std::move(node.local_cuts);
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
    const bool serial_cuts = s.num_threads_ <= 1;
    auto* const pool_proposals = node_scratch.tree_cut_proposals;
    const bool propagate_tree_cuts = s.tree_cut_propagation_enabled_;
    bool tree_cut_ran = false;
    if (s.tree_cuts_enabled_ && s.cuts_enabled_ && s.cut_effort_mode_ != CutEffortMode::Off &&
        (serial_cuts || pool_proposals != nullptr ||
         (propagate_tree_cuts && deferred_branching != nullptr)) &&
        node.depth > 0 && frac_count > 0 && s.problem_.num_cols <= 64) {
        const bool aggressive = (node.depth <= 2);
        const bool conservative = (node.depth <= 8);
        const bool run_tree_rounds = aggressive || (conservative && (node.depth % 2 == 0));
        if (run_tree_rounds) {
            SeparatorManager tree_separators;
            auto tree_config = s.cut_family_config_;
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
            tree_separators.setStrengthenCuts(s.cut_strengthening_);
            tree_separators.setImpliedIntegers(s.cutImpliedIntegers());
            if (s.vb_store_.numVUBs() > 0 || s.vb_store_.numVLBs() > 0) {
                tree_separators.setVariableBoundStore(&s.vb_store_);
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
            const bool scheduled_tree = propagate_tree_cuts && s.propagation_scheduler_enabled_;
            const bool schedule_cutoff = scheduled_tree && std::isfinite(incumbent_snapshot) &&
                                         (s.objective_propagator_.loaded() || s.rc_fixer_.loaded());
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
                const Int generated = tree_separators.separate(lp, s.problem_, node_primals_out,
                                                               tree_pool, tree_stats);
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
                        model.num_cols = s.problem_.num_cols;
                        model.num_rows = s.problem_.num_rows;
                        model.matrix = s.problem_.matrix;
                        model.col_type = s.problem_.col_type;
                        model.row_lower = s.problem_.row_lower;
                        model.row_upper = s.problem_.row_upper;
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
                        dp.setImpliedIntegers(s.boundImpliedIntegers());
                        if (s.cliquePropagationActive()) {
                            dp.setCliqueTable(&s.clique_table_);
                        }
                        if (s.implication_graph_.numImplications() > 0) {
                            dp.setImplicationGraph(&s.implication_graph_);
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
                            for (Index j = 0; j < s.problem_.num_cols; ++j) {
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
                    tree_result.objective < s.pruneBound(incumbent_snapshot)) {
                    // Hold the row worklist across the primary solve. The
                    // initial allowance reserved work for the fresh prices.
                    auto& dp = *working_domain;
                    s.attachObjectiveCutoff(dp, incumbent_snapshot);
                    const ScheduledReducedCostInput prices{lp, s.rc_fixer_, conflict_cutoff};
                    const Int before_visits = visits_left;
                    cutoff_retained = dp.propagateScheduled(
                        visits_left, cutoff_work, tree_cut_stats.tree_propagation_schedule,
                        {.sweep_rows = false,
                         .first_new_row = lp.numRows(),
                         .deadline = &deadline,
                         .reduced_cost = s.rc_fixer_.loaded() ? &prices : nullptr,
                         .history = &schedule_history});
                    node_work_out += 1e-6 * (before_visits - visits_left);
                    const auto bounds_before_cutoff = staged_bounds.size();
                    if (cutoff_retained) {
                        for (Index col = 0; col < s.problem_.num_cols; ++col) {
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
                                certified = s.learnLpConflictProof(
                                    node.bound_changes, lp, batch_rows, local_rows, conflict_cutoff,
                                    Status::Infeasible, deferred_conflicts);
                            } else {
                                // Off the serial tree nothing is promoted, so the
                                // shared rows serve as they are (#789).
                                recordBatchProofRows(nullptr, local_rows);
                                certified = s.learnLpConflictProof(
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
                        restored = s.resolveNodeLpWithoutVerdict(lp, restored, node_iters_out,
                                                                 node_work_out);
                        if (restored.status != Status::Optimal) {
                            s.recordNodeDroppedWithoutVerdict(node, prev_obj, restored.status,
                                                              NodeDropPlace::CutBackOutLp,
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
                    for (Index j = 0; j < s.problem_.num_cols; ++j) {
                        if (s.problem_.col_type[j] != VarType::Continuous &&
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

    return true;
}

bool MipSolver::NodeRun::settleIntegralPoint(bool normalized) {
    // Check integer feasibility after any in-tree separation.
    if (s.isFeasibleMip(node_primals_out)) {
        int_inf_out = 0;
        if (node_obj_out >= incumbent_snapshot || s.isAcceptableIncumbent(node_primals_out)) {
            if (normalized) {
                const Real obj = heuristic_detail::computeObjective(s.problem_, node_primals_out);
                if (node_obj_out < s.pruneBound(obj)) {
                    s.recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Optimal,
                                                      NodeDropPlace::PointAboveBound, node_scratch);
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
            const auto deadline = Deadline::after(s.timeLeft());
            if (!s.problem_.hasNativeSos()) {
                return s.integralNodeIncumbent(node_primals_out, node_obj_out, node_work_out,
                                               deadline, &completion_status);
            }
            LpProblem local = s.problem_;
            local.col_lower = current_lower;
            local.col_upper = current_upper;
            return s.completeIncumbent(local, node_primals_out, node_obj_out, node_work_out,
                                       deadline, &completion_status);
        };
        auto repaired = repair();
        if (repaired.has_value()) {
            node_scratch.subtree_proof_qualified = false;
            if (s.problem_.hasNativeSos() && node_obj_out < s.pruneBound(repaired->objective)) {
                s.recordNodeDroppedWithoutVerdict(node, node_obj_out, Status::Optimal,
                                                  NodeDropPlace::PointAboveBound, node_scratch);
            }
            node_primals_out = std::move(repaired->values);
            node_obj_out = repaired->objective;
            return false;
        }
        for (Index j = 0; j < s.problem_.num_cols && branch_var < 0; ++j) {
            if (s.problem_.col_type[j] != VarType::Continuous &&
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
            if (completion_status == Status::TimeLimit || s.problem_.hasNativeSos()) {
                s.recordNodeDroppedWithoutVerdict(node, node_obj_out, completion_status,
                                                  NodeDropPlace::IntegralPoint, node_scratch);
            }
            return false;
        }
    } else {
        frac_count = 0;
        for (Index j = 0; j < s.problem_.num_cols; ++j) {
            if (s.problem_.col_type[j] == VarType::Continuous) {
                continue;
            }
            if (!isIntegral(node_primals_out[j], kIntTol)) {
                ++frac_count;
            }
        }
        int_inf_out = frac_count;
    }

    return true;
}

bool MipSolver::NodeRun::branchOnColumn() {
    // Branch with reliability branching (strong-branch bootstrap + pseudocosts),
    // with optional sibling branch-variable reuse.
    const bool forced_branch = branch_var >= 0;
    BranchSelectionTrace branch_trace{forced_branch ? BranchDecisionReason::Forced
                                                    : BranchDecisionReason::Fallback};
    const bool use_sibling_cache = (s.num_threads_ <= 1);
    if (!forced_branch && use_sibling_cache && node.parent_id >= 0) {
        auto it = s.sibling_branch_cache_.find(node.parent_id);
        if (it != s.sibling_branch_cache_.end()) {
            const Index cached = it->second;
            // Some integer column is fractional here, which is what branching on
            // an implied integer column takes besides its own value.
            const auto canReuse = [&] {
                if (s.problem_.col_type[cached] == VarType::Continuous) {
                    return s.branching_rule_.canBranchOnImplied(cached, node_primals_out[cached],
                                                                current_lower[cached],
                                                                current_upper[cached]);
                }
                return current_lower[cached] < current_upper[cached] - 1e-9 &&
                       !isIntegral(node_primals_out[cached], kIntTol);
            };
            if (cached >= 0 && cached < s.problem_.num_cols && canReuse()) {
                branch_var = cached;
                branch_trace.reason = BranchDecisionReason::SiblingReuse;
                ++s.search_stats_.sibling_cache_hits;
            } else {
                ++s.search_stats_.sibling_cache_misses;
            }
        }
    }

    BranchingSelection selection;
    if (branch_var < 0) {
        const Real probe_reference = pre_lp_tightened ? node_obj_out : node_result.objective;
        const bool trace_scores = s.wantSerialBranchScores();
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
            if (s.problem_.num_rows == 0) {
                return false;
            }
            if (domain.propagator == nullptr) {
                auto& kept = node_scratch.probe_propagator;
                if (!kept) {
                    kept = std::make_unique<DomainPropagator>();
                    kept->load(s.problem_);
                    kept->setImpliedIntegers(s.boundImpliedIntegers());
                }
                kept->pushCheckpoint();
                domain.propagator = kept.get();
                for (const Index j : touched_vars) {
                    kept->setBound(j, current_lower[j], current_upper[j]);
                }
                domain.feasible = kept->propagate(s.problem_.num_rows);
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
            const bool feasible = dp.propagate(s.problem_.num_rows);
            dp.popCheckpoint();
            return !feasible;
        };
        const auto* refutes = tightened != nullptr ? &propagation_refutes : nullptr;
        if (stable_branching) {
            const Int budget = s.strong_branching_enabled_ && strong_branch_budget_override >= 2
                                   ? strong_branch_budget_override
                                   : s.branching_rule_.strongBranchProbeBudget();
            auto deferred = s.branching_rule_.selectDeferred(
                lp, s.problem_, node_primals_out, current_lower, current_upper, probe_reference,
                budget, deferred_branching->telemetry, deferred_branching->probe_samples,
                node_scratch.strong_branch_probe_threads, refutes);
            branch_var = deferred.variable;
            selection.closed_sides = std::move(deferred.closed_sides);
            selection.refuted = deferred.refuted;
        } else {
            std::lock_guard<std::mutex> lock(s.branching_mutex_);
            const Int saved_budget = s.branching_rule_.strongBranchProbeBudget();
            if (s.strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                s.branching_rule_.setStrongBranchProbeBudget(strong_branch_budget_override);
            }
            const auto activity = use_conflicts && s.conflict_activity_branching_enabled_
                                      ? s.readableConflictScores(deferred_conflicts)
                                      : std::span<const Real>{};
            const BranchInferenceCoverage coverage{history, mapping,
                                                   s.branch_inference_coverage_stats_,
                                                   s.inference_branch_score_enabled_};
            const BranchCutoffComparison cutoff_comparison{
                cutoff_history, mapping, s.branch_cutoff_comparison_stats_,
                s.branch_cutoff_score_mode_ == BranchCutoffScoreMode::Score};
            // A portfolio arm past the first breaks near-ties among the
            // branching candidates as a restart phase does, under a seed of
            // its own (#800).
            const Int diversify_phase = node_scratch.restart_index + node_scratch.portfolio_arm;
            const std::uint64_t diversify_seed =
                s.heuristic_seed_ ^
                (static_cast<std::uint64_t>(node_scratch.portfolio_arm) * 0xd1b54a32d192ed03ULL);
            const BranchRestartDiversification diversification{diversify_seed, diversify_phase,
                                                               node.id};
            const BranchSelectionHistories branch_histories{
                history.empty() || node.depth == 0 ? nullptr : &coverage,
                cutoff_history.empty() || node.depth == 0 ||
                        s.branch_cutoff_score_mode_ == BranchCutoffScoreMode::Off
                    ? nullptr
                    : &cutoff_comparison,
                node_scratch.branch_dual_degeneracy,
                diversify_phase > 0 ? &diversification : nullptr,
                node.depth > 0 ? node_scratch.tree_branch_lookahead_probe_cap : 0};
            const Int saved_probe_threads = s.branching_rule_.strongBranchProbeThreads();
            if (node_scratch.strong_branch_probe_threads >= 0) {
                s.branching_rule_.setStrongBranchProbeThreads(
                    node_scratch.strong_branch_probe_threads);
            }
            // An earlier round of this node (#921) has spent probe iterations
            // that countProbeBudgetIterations() counts only after the node.
            s.branching_rule_.setSpentLpIterations(s.probe_budget_iterations_,
                                                   s.branching_stats_.strong_branch_probe_iters);
            selection = s.branching_rule_.selectWithBranchTrace(
                lp, s.problem_, node_primals_out, current_lower, current_upper, probe_reference,
                false, s.branching_stats_, activity, branch_histories,
                trace_scores ? &branch_trace : nullptr, refutes);
            s.branching_rule_.setStrongBranchProbeThreads(saved_probe_threads);
            if (s.strong_branching_enabled_ && strong_branch_budget_override >= 2 &&
                strong_branch_budget_override != saved_budget) {
                s.branching_rule_.setStrongBranchProbeBudget(saved_budget);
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
        if (use_conflicts && s.conflict_branch_override_enabled_ && !s.hybridBranchScore() &&
            !s.conflict_activity_branching_enabled_ && branch_var >= 0) {
            const auto scores = s.readableConflictScores(deferred_conflicts);
            const Index overridden = s.selectConflictAwareBranchVariable(
                scores, node_primals_out, current_lower, current_upper, branch_var,
                trace_scores ? &branch_trace : nullptr);
            (deferred_conflicts != nullptr ? deferred_conflicts->stats : s.conflict_stats_)
                .branch_score_overrides += overridden != branch_var;
            branch_var = overridden;
            if (baseline >= 0) {
                baseline = s.selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, baseline);
            }
            if (restart_baseline >= 0) {
                restart_baseline = s.selectConflictAwareBranchVariable(
                    scores, node_primals_out, current_lower, current_upper, restart_baseline);
            }
        }
        // A portfolio arm's own tie-breaks are no restart's (#800).
        if (restart_baseline >= 0 && node_scratch.restart_index > 0) {
            ++s.search_stats_.restart_branch_eligible;
            s.search_stats_.restart_branch_last_phase = node_scratch.restart_index;
            if (branch_var != restart_baseline) {
                ++s.search_stats_.restart_branch_changes;
                if (s.search_stats_.restart_branch_changes == 1) {
                    s.search_stats_.first_restart_branch_phase = node_scratch.restart_index;
                    s.search_stats_.first_restart_branch_node_id = node.id;
                    s.search_stats_.first_restart_branch_baseline = restart_baseline;
                    s.search_stats_.first_restart_branch_variable = branch_var;
                }
            }
        }
        if (selection.inference_baseline >= 0) {
            s.branch_inference_coverage_stats_.recordArbitration(selection, branch_var, baseline);
        }
        if (selection.cutoff_baseline >= 0) {
            s.branch_cutoff_comparison_stats_.recordArbitration(selection, branch_var, baseline);
        }
    }
    if (branch_var < 0) {
        node_scratch.subtree_proof_qualified = false;
        return false;
    }
    if (!forced_branch) {
        branch_value = node_primals_out[branch_var];
    }
    node_stats.implied_integer_branchings += s.problem_.col_type[branch_var] == VarType::Continuous;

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
    left.parent_clause_bounds = right.parent_clause_bounds = s.inherit_bounds_ ? 0 : clause_bounds;
    left.estimate = right.estimate = estimate;

    children_out.push_back(std::move(left));
    children_out.push_back(std::move(right));
    s.emitSerialBranch(depth, branch_var, branch_trace, mapping);
    return true;
}

}  // namespace mipx
