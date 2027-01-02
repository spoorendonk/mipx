#pragma once

#include "mipx/bnb_node.h"
#include "mipx/branching.h"
#include "mipx/core.h"
#include "mipx/cutoff_probing.h"
#include "mipx/domain.h"
#include "mipx/mip_options.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace mipx {

struct Sos2PropagationStats {
    /// Columns fixed to zero. A column already fixed at the node counts zero times.
    uint64_t fixings = 0;
    /// Member bounds inspected while finding forced support or applying its fixings.
    uint64_t member_visits = 0;
    /// LPs skipped because forced support spanned more than one adjacent window.
    Int prunes = 0;
};

/// The solve whose missing verdict left a node unexplored.
enum class NodeDropPlace {
    NodeLp,          ///< The node's first LP, with its slack cuts.
    TreePresolveLp,  ///< The LP after tree presolve tightened the node.
    CutBackOutLp,    ///< The LP after a round of tree cuts was taken out again.
    IntegralPoint,   ///< The completion of an integral point.
    /// None failed: the node gave a solution worse than its bound, and was not split further.
    PointAboveBound,
};

/// Nodes left unexplored at one place on one status. Optimal is an LP that
/// was solved and still gave no acceptable solution.
struct NodeDropCount {
    NodeDropPlace place = NodeDropPlace::NodeLp;
    Status status = Status::Error;
    Int nodes = 0;
};

struct MipLpStats {
    RootLpPolicy root_policy = RootLpPolicy::DualDefault;
    double root_lp_seconds = 0.0;
    /// Work count of the root's first solve, the one setRootLpWorkCap caps; 0 without a cap.
    std::uint64_t root_lp_capped_work = 0;
    /// The root LP reached its work cap and was solved again on an LP's defaults.
    bool root_lp_resolved = false;
    /// How that second solve ended, and its iterations.
    std::optional<Status> root_lp_second_status;
    Int root_lp_second_iterations = 0;
    /// Iterations of the search's own dual simplex after it, 0 when it only confirms the basis.
    Int root_lp_confirm_iterations = 0;
    /// The folded root LP's optimum gave that second solve its starting basis.
    bool root_lp_folded_basis = false;
    /// Iterations of the folded root LP, 0 when it was not solved.
    Int root_lp_folded_iterations = 0;
    double root_race_winner_seconds = 0.0;
    double root_cut_lp_seconds = 0.0;
    double node_bound_apply_seconds = 0.0;
    double node_basis_set_seconds = 0.0;
    double node_lp_solve_seconds = 0.0;
    Int nodes_solved = 0;
    Int warm_starts = 0;
    Int cold_starts = 0;
    Int root_race_runs = 0;
    Int root_race_candidates = 0;
    Int root_race_cancelled = 0;
    Int root_race_dual_wins = 0;
    Int root_race_barrier_wins = 0;
    Int root_race_pdlp_wins = 0;
    bool root_pdlp_crossover = false;  // the tree reused the PDLP crossover solve
    /// Node LPs that ended without a verdict (neither Optimal nor
    /// Infeasible: Error, an iteration limit, or Unbounded) and were
    /// re-solved cold. One the MIP's time limit stopped is not (#351).
    Int node_lp_no_verdict = 0;
    /// Of those, the ones the cold re-solve gave a verdict.
    Int node_lp_no_verdict_recovered = 0;
    /// Simplex iterations of the node LPs: each node's first solve, a cold
    /// re-solve, and the re-solves after tree presolve and reduced-cost
    /// fixing. Cut rounds and probes are not in it.
    Int node_lp_iterations = 0;
    /// Of those solves, the ones stopped at the objective cutoff, and the
    /// children pruned because a strong-branch probe was (#889).
    Int node_lp_cutoffs = 0;
    Int probe_closed_children = 0;
    /// Sides that strong-branch probes refuted and that tightened their node
    /// in place of a branching (setTightenRefutedSidesEnabled), by what
    /// refuted them: propagation before the probe's LP, an infeasible LP, or
    /// one stopped at the objective cutoff. A tree that branched there would
    /// have counted two nodes for each.
    Int sides_refuted_by_propagation = 0;
    Int sides_refuted_by_lp = 0;
    Int sides_refuted_by_cutoff = 0;
    /// Branchings on continuous columns that equations make whole
    /// (setImpliedIntegerBranching), the root's included.
    Int implied_integer_branchings = 0;
    /// Nodes that started from bounds an ancestor found, and the columns those
    /// tightened, summed over the nodes (setInheritBoundsEnabled).
    Int inherited_bound_nodes = 0;
    std::int64_t inherited_bound_columns = 0;
    /// Nodes left unexplored because no re-solve gave a verdict (#283).
    Int nodes_dropped_no_verdict = 0;
    /// Nodes left unexplored because the time limit stopped their LP
    /// (#351): the tree stopped on the limit, whatever the queue holds.
    Int nodes_dropped_time_limit = 0;
    /// The least bound among the nodes of either count; +inf when none was
    /// dropped. The search counts as complete only while this is not below
    /// the incumbent.
    Real dropped_node_bound = kInf;
    /// The nodes of both counts by the solve that gave no verdict and its
    /// status, in the order first seen.
    std::vector<NodeDropCount> node_drops;
    Int pre_lp_propagation_calls = 0;
    Int pre_lp_propagation_pruned = 0;
    Int pre_lp_propagation_fixings = 0;
    /// Cumulative across internal retries and unboundedness confirmation passes.
    Sos2PropagationStats root_sos2_propagation;
    Sos2PropagationStats tree_sos2_propagation;
};

struct SerialBranchEvent {
    Int depth = 0;
    std::optional<Index> original_column;
    BranchDecisionReason reason = BranchDecisionReason::Fallback;
    /// Original column immediately before the override that chose the winner.
    std::optional<Index> pre_arbitration_column;
    /// Scores from the winning rule, when representable on a common scale.
    std::optional<Real> winning_score;
    std::optional<Real> competing_score;
};

struct MipCutStats {
    Int root_rounds = 0;
    Int root_cuts_added = 0;
    /// Whether a root cut loop ended by the stall rule of the near-orthogonal
    /// selection (#874).
    bool root_loop_stalled = false;
    /// Root rounds whose LP did not solve to optimality and were removed.
    Int root_rounds_backed_out = 0;
    /// Of those, the ones without the time to solve the previous LP again: the
    /// root keeps the optimum that LP had.
    Int root_back_outs_timed_out = 0;
    /// Slack root cuts taken out of the LP again (#766).
    Int root_cuts_removed = 0;
    /// Of those, the ones a tree node violated and put back.
    Int tree_cuts_put_back = 0;
    /// Root cut loop LP solves, after new cuts or tightened bounds, whose costs
    /// were perturbed (setRootCutCostPerturbation, #988; or a cold restart).
    Int root_solves_perturbed = 0;
    /// Root cut loop LP solves, after new cuts or tightened bounds, in which
    /// the stall-triggered cost perturbation fired
    /// (setRootCutStallCostPerturbation, #991; or the LP's hard-stall guard,
    /// which is on without it).
    Int root_solves_stall_perturbed = 0;
    /// Cuts made at tree nodes that hold in the whole tree (#946): the calls
    /// of the separator, the cuts pooled, the ones added to the LP, and whether
    /// the limit on that number ended the separation.
    Int node_cut_calls = 0;
    Int node_cuts_pooled = 0;
    Int node_cuts_added = 0;
    bool node_cut_row_limit_reached = false;
    /// With them, the rows that the tree took out of the LP as unused (#952),
    /// and those added again: for the basis of a node, or as it violated them.
    Int tree_rows_removed = 0;
    Int tree_rows_restored = 0;
    Int tree_rows_violated_again = 0;
    Int tree_nodes_with_cuts = 0;
    Int tree_nodes_skipped = 0;
    Int tree_rounds = 0;
    Int tree_cuts_local = 0;
    Int tree_cuts_global = 0;
    /// Parallel tree cut pool (#796): cuts that passed the serial promotion
    /// test on a worker, the ones the pool admitted, and the rows appended
    /// to worker LPs, counted once per worker.
    Int tree_cut_pool_proposed = 0;
    Int tree_cut_pool_admitted = 0;
    Int tree_cut_pool_rows_synced = 0;
    Int tree_cuts_purged = 0;
    Int tree_cuts_revived = 0;
    Real tree_lp_delta = 0.0;
    /// Visits include discarded batches. Tightenings count retained endpoints.
    DomainPropagationWork tree_cut_propagation;
    Int tree_cut_propagation_resolves = 0;
    Int tree_cut_propagation_backouts = 0;
    Int tree_cut_propagation_budget_exhaustions = 0;
    Int root_cut_bound_tightenings = 0;
    Int root_cut_bound_tightenings_backed_out = 0;
    /// Includes visits in rounds whose LP changes were backed out.
    std::uint64_t root_cut_propagation_row_visits = 0;
    /// Work attempted by bounded root inference and inactive-cut propagation.
    /// Tightenings count retained updates.
    DomainPropagationWork root_cut_inference;
    /// Counts a pass that spends its entire cap, even if its last visit also
    /// reaches a row fixpoint or its final cut batch is backed out.
    Int root_cut_propagation_budget_exhaustions = 0;
    /// Cutoff-scoped deductions attempted, including those in backed-out rounds.
    Int root_cutoff_objective_tightenings = 0;
    Int root_cutoff_reduced_cost_tightenings = 0;
    Int root_cutoff_row_tightenings = 0;
    /// Successful LP re-solves with cutoff-scoped bounds.
    Int root_cutoff_feedbacks = 0;
    Int root_cutoff_resolves_backed_out = 0;
    /// Work and unique endpoints per scheduled call, including abandoned batches.
    PropagationScheduleStats root_propagation_schedule;
    PropagationScheduleStats tree_propagation_schedule;
};

struct MipConflictStats {
    /// With MipSolver::setConflictBackOffEnabled(): the nodes it decided on, those
    /// that recorded and learned nothing, and the times that the interval between
    /// learning nodes grew and fell back to 1.
    std::int64_t back_off_nodes = 0;
    std::int64_t back_off_quiet = 0;
    std::int64_t back_off_raised = 0;
    std::int64_t back_off_reset = 0;
    Int learned = 0;
    Int reused = 0;
    Int pruned = 0;
    Int purged = 0;
    Int minimized_literals = 0;
    Int lp_infeasible_conflicts = 0;
    Int bound_infeasible_conflicts = 0;
    Int branch_score_overrides = 0;
    Int ray_qualified = 0;
    Int ray_shortened = 0;
    Int ray_literals_dropped = 0;
    Int ray_reused = 0;
    /// Literals of every learned clause, as published.
    std::int64_t learned_literals = 0;
    /// Branching-path literals of the ray_qualified conflicts, before
    /// shortening dropped ray_literals_dropped of them.
    std::int64_t ray_path_literals = 0;
    /// Bounds that shortened clauses tightened at a node; ray_reused counts
    /// the nodes they cut off.
    Int ray_tightenings = 0;
    /// Qualifying rays rechecked under the incumbent's bounds, whose clauses
    /// hold only under its cutoff.
    Int ray_scoped = 0;
    /// Qualifying rays that needed bounds learned clauses had set at the node,
    /// resolved to the branching bounds those follow from (#822).
    Int ray_resolved = 0;
    /// Rays from an LP solved again after reduced-cost fixing at the node, and
    /// those of them that qualify (#828).
    Int ray_after_fixing = 0;
    Int ray_after_fixing_qualified = 0;
    /// Qualifying rays from any LP solved again at the node that needed the
    /// reasons recorded for fixings and propagated bounds.
    Int ray_explained = 0;
    /// Bounds set by reduced-cost fixing at a node, whose reasons wait until a
    /// conflict asks for them. Of those asked for, the ones that the LP's duals
    /// explain under the cutoff, and those that they do not.
    Int rc_bounds_deferred = 0;
    Int rc_bounds_explained = 0;
    Int rc_bounds_unexplained = 0;
    std::uint64_t watch_candidates = 0;
    std::uint64_t watch_body_scans = 0;
    std::uint64_t watch_literal_checks = 0;
    Int bound_conflicts_learned = 0;
    std::int64_t bound_conflict_literals = 0;
    // Literals of the branching paths those conflicts replaced.
    std::int64_t bound_conflict_path_literals = 0;
    /// Propagation conflicts without such a clause, learned as the whole path.
    Int bound_conflict_fallbacks = 0;
    /// With MipSolver::setConflictReplayEnabled(): the conflicts propagated again
    /// from the bounds that have a reason.
    struct Replays {
        Int tried = 0;
        /// Those that gave a bound conflict, also in bound_conflicts_learned.
        Int learned = 0;
        /// The literals of these, and those that their branching paths have.
        std::int64_t literals = 0;
        std::int64_t path_literals = 0;
        /// Those that did not come up again, and of these the ones that the work
        /// limit stopped.
        Int not_repeated = 0;
        Int limited = 0;
        /// With MipSolver::setConflictBenchStats(): those that came up only with
        /// the bounds that reduced-cost fixing had set, here or at an ancestor.
        Int with_reduced_costs = 0;
        std::uint64_t row_visits = 0;
        std::uint64_t clause_literals = 0;

        Replays& operator+=(const Replays& other) {
            tried += other.tried;
            learned += other.learned;
            literals += other.literals;
            path_literals += other.path_literals;
            not_repeated += other.not_repeated;
            limited += other.limited;
            with_reduced_costs += other.with_reduced_costs;
            row_visits += other.row_visits;
            clause_literals += other.clause_literals;
            return *this;
        }
        bool operator==(const Replays&) const = default;
    } replays;
    /// With MipSolver::setNodePropagationLoopEnabled(): the nodes whose rows and
    /// learned conflicts were propagated in turn before their LP.
    struct NodeLoops {
        Int nodes = 0;
        /// Those where the inherited bounds added to what has a reason, so that
        /// the propagation went on with them.
        Int second_passes = 0;
        /// Those found infeasible, and of these the ones that gave a bound
        /// conflict, also in bound_conflicts_learned.
        Int failed = 0;
        Int learned = 0;
        /// Passes that the work limit stopped.
        Int limited = 0;
        /// Bounds set by learned conflicts, the ones that the node had inherited
        /// included. bound_conflict_tightenings has the others.
        std::int64_t clause_tightenings = 0;
        std::uint64_t row_visits = 0;
        std::uint64_t clause_literals = 0;

        NodeLoops& operator+=(const NodeLoops& other) {
            nodes += other.nodes;
            second_passes += other.second_passes;
            failed += other.failed;
            learned += other.learned;
            limited += other.limited;
            clause_tightenings += other.clause_tightenings;
            row_visits += other.row_visits;
            clause_literals += other.clause_literals;
            return *this;
        }
        bool operator==(const NodeLoops&) const = default;
    } node_loops;
    /// Uses of learned conflicts past the default age limit
    /// (MipSolver::setConflictMaxAge()), so none with that limit or a lower one,
    /// and the conflicts that had such a use.
    std::int64_t late_uses = 0;
    Int late_used = 0;
    Int bound_conflict_subsumed = 0;
    Int bound_conflict_tightenings = 0;
    Int bound_conflict_cutoffs = 0;
    Int lp_cutoff_proofs_learned = 0;
    Int lp_combined_proofs_learned = 0;
    /// LP conflict proofs of one kind: those tried, those the budget skipped,
    /// and an estimate of their work, in the dual simplex's work units.
    struct LpProofWork {
        Int tried = 0;
        Int skipped = 0;
        double work = 0.0;
    };
    /// At bound prunes (from the duals), and at infeasible LPs (from a ray).
    LpProofWork lp_bound_proofs;
    LpProofWork lp_ray_proofs;
    /// The tree nodes' work, mostly their LPs, while LP proofs were on: what
    /// their budget is a share of.
    double lp_proof_node_lp_work = 0.0;
    Int reconvergence_cuts_added = 0;
    std::uint64_t linear_clause_checks = 0;
    std::uint64_t linear_literal_checks = 0;
    /// With setConflictBenchStats(). Literals looked at in the clauses that
    /// propagate bounds at a node's entry.
    std::uint64_t bound_literal_checks = 0;
    std::optional<Real> root_bound_before_tree = std::nullopt;
    bool bound_conflict_learning_in_tree = false;
    bool reconvergence_cuts_in_tree = false;
    /// Tree pseudocost samples taken where learned clauses had set the same
    /// bounds in the node's LP and its parent's.
    Int clause_pseudocost_updates = 0;
};

struct MipSearchStats {
    Int policy_switches = 0;
    Int restarts = 0;
    Int restart_nodes_dropped = 0;
    Int sibling_cache_hits = 0;
    Int sibling_cache_misses = 0;
    Int strong_budget_updates = 0;
    /// Nodes entered by diving into a child instead of popping the queue.
    Int plunge_nodes = 0;
    /// Backtracks because the plunged child produced no children (infeasible,
    /// integral, or pruned by the incumbent before it could be processed).
    Int plunge_backtracks_infeasible = 0;
    /// Backtracks because the plunge depth limit was reached.
    Int plunge_backtracks_depth = 0;
    /// Dives declined because the child LP bound degrades the queue best bound
    /// by more than the configured quotient.
    Int plunge_backtracks_bound = 0;
    /// Queue picks that setBestBoundInterval gave to the best-bound node.
    Int best_bound_picks = 0;
    /// Rounding heuristic calls made at a plunge leaf before backtracking.
    Int plunge_rounding_calls = 0;
    /// Plunge-leaf rounding calls that improved the incumbent.
    Int plunge_rounding_improvements = 0;
    /// Dives started by the search for a first incumbent (setIncumbentDive).
    Int incumbent_dives = 0;
    /// Nodes those dives processed.
    Int incumbent_dive_nodes = 0;
    /// Times such a dive went on from a dead end with its deepest open node.
    Int incumbent_dive_backtracks = 0;
    /// The tree ended at setStallNodeLimit.
    bool stall_limit_reached = false;
    /// The tree ended at setLpIterationLimit.
    bool lp_iteration_limit_reached = false;
    /// Openings of the work-unit heuristic gate in the deterministic parallel tree.
    uint64_t det_heur_gate_openings = 0;
    /// Serial restarts whose conflict activity reached the configured threshold.
    Int conflict_restarts = 0;
    Real last_conflict_restart_activity = 0.0;
    Int incumbent_restart_selections = 0;
    Int incumbent_restart_promotions = 0;
    Int incumbent_restart_no_incumbent = 0;
    Int incumbent_restart_no_match = 0;
    Int first_incumbent_restart_promoted_id = -1;
    Int first_incumbent_restart_policy_id = -1;
    Real first_incumbent_restart_pool_objective = kInf;
    Int restart_branch_eligible = 0;
    Int restart_branch_changes = 0;
    Int restart_branch_last_phase = 0;
    Int first_restart_branch_phase = 0;
    Int first_restart_branch_node_id = -1;
    Index first_restart_branch_baseline = -1;
    Index first_restart_branch_variable = -1;
    /// Arms the portfolio tree ran (#800, #801); 0 off the portfolio.
    Int portfolio_arms = 0;
    /// The arm whose tree gave the result: the proving one, else the one
    /// with the best bound. -1 off the portfolio.
    Int portfolio_result_arm = -1;
    /// An arm proved the result, by exhausting its tree or closing the gap.
    bool portfolio_proved = false;
};

/// Per-node eligibility checks skipped for each reason. A skip leaves restart
/// history intact, so the same reason can apply at consecutive checks.
struct MipRestartOverheadStats {
    std::uint64_t skipped_budget = 0;
    std::uint64_t skipped_small_frontier = 0;
    std::uint64_t skipped_recent_progress = 0;
};

struct MipSerialNodePolicyStats {
    std::optional<NodePolicy> policy;
    Int nodes_selected = 0;
    /// Selected nodes resolved without children. Queue prunes and unresolved LPs are separate.
    Int nodes_closed = 0;
    Int nodes_pruned_from_queue = 0;
    Int incumbents_accepted = 0;
    Int restarts = 0;
    /// Net gain in objective units in the final attempt, when both bounds are finite.
    Real proof_bound_improvement = 0.0;
    /// The final serial tree exhausted the queue and resolved all outstanding bounds.
    bool proof_completed = false;
};

struct MipTreePresolveStats {
    Int attempts = 0;
    Int runs = 0;
    Int skipped = 0;
    Int infeasible = 0;
    /// Activity tightenings on runs credited by the tree presolve benefit heuristic.
    Int activity_tightenings = 0;
    Int reduced_cost_tightenings = 0;
    Int lp_resolves = 0;
    Real lp_delta = 0.0;
};

struct MipSymmetryStats {
    Int orbits = 0;
    Int cuts_added = 0;
    bool cuts_applied = false;
    double detect_work_units = 0.0;
    double cut_work_units = 0.0;
    /// Orbital fixing (setOrbitalFixing): the generators it uses, the node
    /// visits where it fixed a column (a node processed again after a side
    /// is refuted counts again), the columns it fixed over all of them, and
    /// the visits it found to hold no point to keep.
    Index orbital_fixing_generators = 0;
    std::int64_t orbital_fixing_nodes = 0;
    std::int64_t orbital_fixing_columns = 0;
    std::int64_t orbital_fixing_cutoffs = 0;
    /// Orbitopal fixing (setOrbitopalFixing): the orbitopes it uses, then
    /// counted as for orbital fixing.
    Index orbitopal_fixing_orbitopes = 0;
    std::int64_t orbitopal_fixing_nodes = 0;
    std::int64_t orbitopal_fixing_columns = 0;
    std::int64_t orbitopal_fixing_cutoffs = 0;
    /// Fixing by symmetry before the root LP (setSymmetryFixing): the
    /// detections that found an orbit and the integer columns it fixed, as
    /// all of these for the run after the last root restart.
    Int symmetry_fixing_rounds = 0;
    Index symmetry_fixing_columns = 0;
};

struct MipExactRefinementStats {
    ExactRefinementMode mode = ExactRefinementMode::Off;
    bool rational_verification_enabled = false;
    bool triggered = false;
    bool certificate_passed = true;
    bool rational_supported = true;
    bool rational_certificate_passed = true;
    Int rounds = 0;
    Int repair_passes = 0;
    Int resolve_calls = 0;
    Int resolve_iterations = 0;
    Int rows_evaluated = 0;
    Int cols_evaluated = 0;
    double evaluation_work_units = 0.0;
    double resolve_work_units = 0.0;
    Real max_row_violation_before = 0.0;
    Real max_row_violation_after = 0.0;
    Real max_col_violation_before = 0.0;
    Real max_col_violation_after = 0.0;
    Real objective_mismatch_before = 0.0;
    Real objective_mismatch_after = 0.0;
};

struct MipProbingStats {
    bool enabled = false;
    Int variables_probed = 0;
    bool systematic = false;
    bool stopped_by_learning_allowance = false;
    std::array<Int, 2> branches_probed{};
    std::uint64_t row_visits = 0;
    std::uint64_t work = 0;  // ProbingStats::work.
    bool stopped_at_work_limit = false;
    std::uint64_t implication_candidates = 0;
    Int checked_conflicts_published = 0;
    std::uint64_t tree_implication_fixings = 0;
    std::uint64_t tree_implication_cutoffs = 0;
    Int fixings_found = 0;
    Int implications_found = 0;
    Int vubs_found = 0;
    Int vlbs_found = 0;
    Int equivalences_found = 0;
    Int rounds = 0;
    double time_seconds = 0.0;
};

enum class RapidLearningStop {
    NotRun,
    Exhausted,
    NodeLimit,
    RowLimit,
    NoYield,
    Deadline,
    Infeasible,
    Allowance
};

struct MipRapidLearningStats {
    RapidLearningStop stop = RapidLearningStop::NotRun;
    Int nodes = 0;
    Int row_visits = 0;
    Int empty_blocks = 0;
    std::uint64_t bounds_imported = 0;
    Int conflicts_imported = 0;
    Int incumbents_imported = 0;
    std::uint64_t proofs_rejected = 0;
    Int duplicate_conflicts = 0;
    Int incumbents_rejected = 0;
    std::uint64_t tree_conflict_tightenings = 0;
    std::uint64_t tree_conflict_cutoffs = 0;
};

/// Probing under the incumbent's cutoff at the root (#763).
struct MipCutoffProbingStats {
    Int passes = 0;                  // Passes run, one that had nothing left to probe included.
    Int passes_before_sub_mips = 0;  // Of them, with setRootFixingAfterHeuristics() (#956).
    CutoffProbingStats probing;      // Summed over the passes.
    Int columns_tightened = 0;
    Int lp_iterations = 0;  // The root LP's re-solves.
    Real bound_before = -kInf;
    Real bound_after = -kInf;
    bool incumbent_optimal = false;  // Nothing better than the incumbent was left.
    double time_seconds = 0.0;
    /// With setCutoffProbingContinuousBounds(): the pass, kept or not, that shrank
    /// the big-Ms most, the most that one whose bounds were kept did, and the
    /// measure's part of time_seconds.
    BigMShrink big_m;
    Real big_m_shrink_kept = 0.0;
    double big_m_seconds = 0.0;
};

/// Root restarts (#764): the reduced model, with the root's global fixings,
/// presolved and solved again as a model of its own.
struct MipRootRestartStats {
    Int restarts = 0;
    Int columns_fixed = 0;  // Integer columns fixed at a restart, summed over them.
    Int before_cuts = 0;    // Restarts ahead of the cut loop (#918).
    // Restarts for smaller big-Ms (#1179), at most one: too few columns were
    // fixed, or fixed columns had their one restart before it.
    Int for_big_ms = 0;
    // Integer columns fixed ahead of the cut loop, those undone for being too
    // few included, summed over the runs.
    Int columns_fixed_before_cuts = 0;
    // Cuts taken out of a root LP for the next run, and those that went into
    // its LP, with setRestartCuts() (#958).
    Int cuts_offered = 0;
    Int cuts_carried = 0;
};

/// A root heuristic that fixes a share of the integer columns and solves a
/// node-limited sub-MIP on what is left. HiGHS's RENS (#718) dives on LPs,
/// restricting them to the LP point's floor and ceiling; its root reduced-cost
/// heuristic (#765) fixes what reduced costs would at a lower cutoff.
struct MipRootSubMipStats {
    bool ran = false;              // The heuristic started.
    Int tree_calls = 0;            // RINS's in the solve's own tree.
    Int skipped_no_point = 0;      // Nodes where RINS was due but had no point.
    Int dive_nodes = 0;            // LP relaxations the dive evaluated.
    Int backtracks = 0;            // Pruned dive nodes, flipped or popped.
    Int sub_mips = 0;              // Sub-MIPs solved (a retry adds one).
    Int sub_mip_nodes = 0;         // Their nodes, nested ones scaled (#938).
    Int sub_mip_plunge_nodes = 0;  // Those their own trees dived into (#947).
    Int cut_rows = 0;              // The cuts of this LP the last sub-MIP took.
    Int sub_mips_infeasible = 0;   // Those with nothing better than the incumbent.
    Int sub_mips_stalled = 0;      // Those ended by setSubMipStallNodes.
    Real fixing_rate = 0.0;        // The last sub-MIP's, or the dive's at its end.
    Int incumbents = 0;            // Improving solutions found (dive LP or sub-MIP).
    Int lp_iterations = 0;         // Dive LPs and sub-MIPs.
    double work_units = 0.0;       // Dive LPs and sub-MIPs.
    // The dive ended at a pruned node, past the sub-MIPs' LP iteration limit,
    // or with nothing left of its own (setLpIterationLimit,
    // setSubMipRinsIterationLimit).
    bool stopped_at_lp_allowance = false;
    Int sub_mips_lp_limited = 0;  // Sub-MIPs whose tree ended at their LP iteration limit.
    Int dive_lps_resolved = 0;    // Dive LPs solved again at setRootLpWorkCap's cap.
    Int root_lps_resolved = 0;    // The sub-MIPs' root LPs that were, nested ones too.
};

/// What HiGHS's moreHeuristicsAllowed reads at a tree node (#870).
struct TreeHeuristicEffort {
    Real heuristic = 0.0;    // LP iterations of the sub-MIP heuristics, scaled.
    Real total = 0.0;        // Of the whole solve, those included.
    Real tree = 0.0;         // Of the tree's own nodes.
    Real open_weight = 1.0;  // The share of the tree still open.
    Int leaves = 0;
    Int nodes = 0;
    bool sub_mip = false;
};

enum class RootLpLookaheadStop { NotRun, Exhausted, WorkLimit, Deadline, Allowance };

struct MipRootLpLookaheadSample {
    BranchDecision branch;  // Working column and depth.
    MipDirectionalInferenceStats inference;
    std::optional<Status> lp_status;
    std::optional<Real> gain_per_unit;
};

struct MipRootLpLookaheadStats {
    RootLpLookaheadStop stop = RootLpLookaheadStop::NotRun;
    Int row_visits = 0;
    Int lp_solves = 0;
    Int lp_iterations = 0;
    double lp_work_units = 0.0;
    Int conflicts_imported = 0;
    Int proofs_rejected = 0;
    Int duplicate_conflicts = 0;
    std::vector<MipRootLpLookaheadSample> samples;
};

/// Statistics for the root conflict graph / clique table.
struct MipCliqueStats {
    bool enabled = false;
    Int num_binaries = 0;
    Int num_conflict_edges = 0;
    Int num_cliques = 0;            // after merging and subsumption
    Int cliques_from_cuts = 0;      // cliques extracted from root cuts
    Int cliques_from_presolve = 0;  // given by presolve, before merging
    std::int64_t num_literals = 0;  // in the cliques, after merging and subsumption
    bool truncated = false;         // the build or a merge reached a limit
    double build_time_seconds = 0.0;
    bool skipped_too_large = false;  // binary count exceeded the build cap
    Int node_attachments = 0;        // node propagators given the table
    // Bounds that cliques tightened in the propagation after the node LPs.
    std::uint64_t node_tightenings = 0;
    // Propagation at node entry (setNodeCliquePropagation).
    std::uint64_t entry_fixings = 0;
    std::uint64_t entry_cutoffs = 0;
    std::uint64_t entry_cutoffs_explained = 0;  // traced to the branchings they need
    std::uint64_t entry_literals_read = 0;
};

/// The statistics of this header that a MipSolver keeps.
struct MipSolverStats {
    MipRestartOverheadStats restart_overhead;
    MipLpStats lp;
    MipCutStats cut;
    MipConflictStats conflict;
    MipSearchStats search;
    MipSerialNodePolicyStats serial_node_policy;
    MipTreePresolveStats tree_presolve;
    MipSymmetryStats symmetry;
    MipExactRefinementStats exact_refinement;
    MipRootRestartStats root_restart;
    MipProbingStats probing;
    MipRapidLearningStats rapid_learning;
    MipCutoffProbingStats cutoff_probing;
    MipRootSubMipStats submip_rens;
    MipRootSubMipStats root_reduced_cost;
    MipRootSubMipStats submip_rins;
    MipRootSubMipStats last_submip_rins;
    TreeHeuristicEffort submip_rins_effort;
    MipRootSubMipStats submip_rows;
    MipRootLpLookaheadStats root_lp_lookahead;
    MipCliqueStats clique;
};

}  // namespace mipx
