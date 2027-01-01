#pragma once

// One evaluation of a node of the tree: the state and the phases of
// MipSolver::processNodeRound. Internal to src/mip.

#include "conflict_ray.h"
#include "mip_solver_internal.h"
#include "mipx/bound_reasons.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace mipx {

// Lives for one call of processNodeRound(). `s` is the solver. The tree's threads
// each have runs of their own on the one solver, so what is declared here is the
// call's alone, and a phase writes to `s` only under a lock, to an atomic or
// where one thread runs.
// The members stand under the phase that sets them first, in the order in which
// the phases run, and are destroyed in the reverse order.
struct MipSolver::NodeRun {
    // ---- processNodeRound()'s arguments ----
    MipSolver& s;
    DualSimplexSolver& lp;
    BnbNode& node;
    const Real incumbent_snapshot;
    std::vector<BnbNode>& children_out;
    Real& node_obj_out;
    std::vector<Real>& node_primals_out;
    Int& node_iters_out;
    double& node_work_out;
    std::vector<Real>& current_lower;
    std::vector<Real>& current_upper;
    std::vector<Index>& touched_vars;
    NodeScratch& node_scratch;
    NodeWorkStats& node_stats;
    Int& int_inf_out;
    const Int strong_branch_budget_override;
    DeferredBranching* const deferred_branching;
    const DeferredTreePresolve* const deferred_tree_presolve;
    DeferredConflicts* const deferred_conflicts;
    const bool first_round;
    std::optional<BnbNode>* const tightened;

    NodeRun(MipSolver& solver, DualSimplexSolver& node_lp, BnbNode& round_node, Real incumbent,
            std::vector<BnbNode>& children, Real& node_obj, std::vector<Real>& node_primals,
            Int& node_iters, double& node_work, std::vector<Real>& lower, std::vector<Real>& upper,
            std::vector<Index>& touched, NodeScratch& scratch, NodeWorkStats& stats, Int& int_inf,
            Int strong_branch_budget, DeferredBranching* branching,
            const DeferredTreePresolve* tree_presolve, DeferredConflicts* conflicts, bool first,
            std::optional<BnbNode>* tightened_out)
        : s(solver),
          lp(node_lp),
          node(round_node),
          incumbent_snapshot(incumbent),
          children_out(children),
          node_obj_out(node_obj),
          node_primals_out(node_primals),
          node_iters_out(node_iters),
          node_work_out(node_work),
          current_lower(lower),
          current_upper(upper),
          touched_vars(touched),
          node_scratch(scratch),
          node_stats(stats),
          int_inf_out(int_inf),
          strong_branch_budget_override(strong_branch_budget),
          deferred_branching(branching),
          deferred_tree_presolve(tree_presolve),
          deferred_conflicts(conflicts),
          first_round(first),
          tightened(tightened_out) {}
    NodeRun(const NodeRun&) = delete;
    NodeRun& operator=(const NodeRun&) = delete;

    bool run();

    // ---- The phases, in order. One that returns false ends the round. ----
    void start();
    // The bounds of the path, of symmetry and of what holds in the whole tree.
    bool applyNodeBounds();
    // Learned clauses, rows, probing implications and cliques.
    bool propagateBeforeLp();
    bool solveFirstLp();
    bool presolveInTree();
    bool fixByReducedCosts();
    bool separateCuts();
    // An integral point is the node's answer, or forces the column to branch on.
    bool settleIntegralPoint(bool normalized);
    // Selects the column and makes the children: true with children.
    bool branchOnColumn();

    // ---- start(), and what holds from the start ----
    const bool stable_branching = deferred_branching != nullptr && s.deterministic_batch_branching_;
    const bool use_reconvergence_cuts = node_scratch.reconvergence_model != nullptr;
    const std::span<MipBranchInferenceStats> history = node_scratch.branch_inference_history;
    const std::span<const Index> mapping = node_scratch.branch_history_col_mapping;
    const std::span<MipBranchCutoffStats> cutoff_history = node_scratch.branch_cutoff_history;
    MipDirectionalInferenceStats* inference = nullptr;
    MipDirectionalInferenceStats* live_sample = nullptr;
    const bool record_outcomes =
        s.hybridBranchScore() && s.tree_pseudocosts_enabled_ && node.branch.variable >= 0;
    bool count_inferences = record_outcomes;
    void recordOutcome(bool closed, std::optional<Int> inferences);
    bool propagateChild(DomainPropagator& dp, bool pre_lp = false);
    // Count what the first pass at this child found, and only that one.
    void measureChild(bool feasible, std::size_t inferences, std::uint64_t tightened_columns);

    // A batch task's conflict work goes through its deferred buffer (#787).
    const bool use_conflicts =
        s.conflicts_enabled_ && (s.num_threads_ <= 1 || deferred_conflicts != nullptr);
    // A quiet node of the back-off (setConflictBackOffEnabled) records no
    // reasons and reads no clauses, and what it learns only bumps the scores.
    const bool learns = use_conflicts && !s.conflict_back_off_.quiet;
    // The propagation behind these only prunes and explains, unless the node
    // keeps the bounds it finds (setPreLpPropagationBoundsEnabled).
    const bool use_bound_conflicts = use_conflicts && s.boundConflictLearningActive();
    const LpProblem* const proof_rows = node_scratch.conflict_proof_rows;
    const bool use_lp_proofs = learns && s.lpConflictProofsActive() && proof_rows != nullptr;
    // The work of the round, which the LP proofs' budget is a share of. start()
    // sets the node's work to 0, and `total` if the proofs are on.
    struct ProofBudgetWork {
        const double& node_work;
        double* total = nullptr;
        ~ProofBudgetWork() {
            if (total != nullptr) {
                *total += node_work;
            }
        }
    } proof_budget_work{node_work_out};
    const Real conflict_cutoff = s.objectivePropagationCutoff(incumbent_snapshot);
    // What the path alone proves may also rest on bounds inherited from an
    // ancestor, which hold under the cutoff of their time.
    const Real fallback_cutoff = node.inherited_bounds
                                     ? std::min(conflict_cutoff, node.inherited_bounds->cutoff)
                                     : conflict_cutoff;
    std::optional<BoundReasonScope> fallback_scope;
    const bool may_record_reasons =
        s.bound_reasons_enabled_ || use_bound_conflicts || use_reconvergence_cuts;
    const bool record_reasons =
        s.bound_reasons_enabled_ || (use_bound_conflicts && learns) || use_reconvergence_cuts;
    // The propagators that run after the node LP also record the reasons that a
    // conflict resting on a reduced-cost fixing is resolved through (#828).
    const bool may_explain_bounds =
        use_conflicts && proof_rows != nullptr &&
        (s.conflictRayShorteningActive() || s.boundConflictLearningActive());
    const bool explain_bounds = may_explain_bounds && learns;
    const bool record_post_lp_reasons = record_reasons || explain_bounds;
    const std::span<const BranchDecision> reason_path =
        record_post_lp_reasons ? std::span<const BranchDecision>(node.bound_changes)
                               : std::span<const BranchDecision>{};
    // Give dp the node's bounds that have a reason, before those that have none.
    void explainNodeBounds(DomainPropagator& dp);

    // Takes the node's own rows out of the LP at the end of the round.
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
    std::vector<Index> temp_local_rows;
    ScopedRowRemoval local_row_guard{lp, temp_local_rows};
    // Give dp the bounds that reduced-cost fixing has just set on these columns.
    // The duals it used explain them if a conflict asks. The LP still has its
    // local rows.
    void deferFixings(DomainPropagator& dp, DeferredFixings& deferred_fixings,
                      std::vector<Real> duals, std::span<const Index> columns);
    void learnPathConflict();
    bool learnCheckedLpConflict(Status status);
    // `reasons` explains the bounds of an LP solved again at the node.
    void learnLpInfeasibility(DeferredFixings* reasons = nullptr, bool after_fixing = false);
    // True if the objective prunes the node; learns from it where it can.
    bool cutoffNodeLp(Real objective);
    // The objective at which the node LP and the probes may stop (#889): where
    // an optimum would be pruned. With LP proofs it is past the cutoff those
    // learn from, as a solve stopped short of it would teach nothing.
    std::optional<Real> lp_cutoff;
    LpResult solveNodeLp(bool retry_without_verdict);
    struct RestoreIterationLimit {
        DualSimplexSolver& lp;
        Int limit;
        ~RestoreIterationLimit() { lp.setIterationLimit(limit); }
    } restore_iter_limit{lp, lp.getIterationLimit()};

    // ---- applyNodeBounds() ----
    // Armed from the check of the inherited bound to the LP: a return between
    // them closes the node, which is a cutoff of its branching.
    struct ClosedBeforeLp {
        NodeRun& run;
        bool armed = false;
        ~ClosedBeforeLp() {
            if (armed) {
                run.recordOutcome(true, std::nullopt);
            }
        }
    } closed_before_lp{*this};
    bool node_cliques{};
    // A clique's own conflict is resolved through the trail without the LP's rows.
    bool record_trail{};
    // Propagate the clique table from the columns touched since the last call.
    // False on a conflict, which it learns from.
    bool applyCliques();
    bool use_root_learning{};
    // A clause from a ray rechecked under the cutoff bounds is scoped (#809).
    bool use_ray_clauses{};
    bool reads_scoped_clauses{};
    // Set once SOS2 fixes a column that the children do not inherit.
    bool sos2_fixed_uninherited = false;
    bool applySos2Bounds();

    // ---- propagateBeforeLp() ----
    std::uint64_t clause_bounds = 0;
    bool binary_lite{};
    bool tree_presolve_eligible{};
    bool depth_gate{};
    Int pre_lp_tightenings = 0;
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
    // The LP has bounds beyond those of the path. `local` leaves out the ones
    // that the pseudocost sample allows for.
    bool pre_lp_tightened{};
    bool local_pre_lp_tightened{};

    // ---- solveFirstLp() ----
    // The first LP's result, or that of its slack cuts. Later solves are not here.
    LpResult node_result;
    // What the children measure their gain against, or -kInf.
    Real children_reference_objective{};
    // The integer columns that are fractional in node_primals_out.
    Int frac_count = 0;

    // ---- presolveInTree() ----
    // Node-local reduced-cost fixing statistics are accumulated in the
    // round's own delta and flushed once per node, mirroring the tree-presolve
    // stats pattern; nothing shared is touched on the hot path.
    RcFixingStats rc_delta{};
    // Set when the node-level RC pass has already run for this node's LP
    // solution in presolveInTree(), so fixByReducedCosts() does not repeat it
    // (which would both double-count the tightenings and trigger a second LP
    // resolve for the same information).
    bool node_rc_pass_ran = false;
    // Flushing zeroes the delta, so calling it more than once (or out of order
    // with the tree-presolve flush) can never double-count.
    void flushRcStats();
    // The domain that a pass after the LP propagates: the one the node kept, or
    // else a new one, made in `fresh`.
    DomainPropagator& postLpDomain(std::optional<DomainPropagator>& fresh);

    // Learn from the contradiction in dp: its bound conflict, or that of a
    // replay, or with learn_nogood the path.
    void learnPropagationConflict(const DomainPropagator& dp, bool learn_nogood = true,
                                  DeferredFixings* fixings = nullptr);
    // Propagate the node again without its inherited bounds and learn from that
    // conflict (setConflictReplayEnabled). False if it learned nothing.
    bool replayConflict();
    // One propagation of rows and learned clauses in turn to their fixpoint, or
    // until the work limit.
    struct ClausePass {
        bool failed = false;
        bool limited = false;
        std::optional<LearnedBoundConflict> conflict;
        // The clause that closed the node, by its index in the readable pool.
        std::optional<std::size_t> closing_clause;
        std::uint64_t row_visits = 0;
        std::uint64_t clause_literals = 0;
    };
    // `used` gets the clauses that tightened a bound. The pool stays as it is.
    ClausePass propagateWithClauses(DomainPropagator& dp,
                                    std::vector<ClauseTightening>* used = nullptr) const;
    // The same for the node before its LP (setNodePropagationLoopEnabled): first
    // from the bounds that have a reason, then with the inherited ones. False if
    // the node is infeasible, which it learns from.
    bool propagateNodeLoop(DomainPropagator& dp);
    // What reduced-cost fixing has set here, kept for a count of the replays only.
    const bool marks_reduced_costs =
        s.conflict_replay_enabled_ && s.conflict_bench_stats_ && s.inherit_bounds_;
    std::vector<InheritedBounds::WideBound> reduced_cost_bounds;
    // Before the LP gets the column's new bounds, as its old ones tell the side.
    void markReducedCostBounds(Index col);

    // ---- separateCuts() ----
    // The cuts that hold in this subtree, for the children.
    std::vector<Cut> node_local_cuts;

    // ---- settleIntegralPoint() ----
    // The column it forces, or -1.
    Index branch_var = -1;
    Real branch_value = 0.0;

    // The node with its LP's bound, basis and cuts, to make children of. Moves
    // from `node` and node_local_cuts.
    BnbNode solvedNode();
};

}  // namespace mipx
