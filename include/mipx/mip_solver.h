#pragma once

#include "mipx/barrier.h"
#include "mipx/bnb_node.h"
#include "mipx/bound_conflict.h"
#include "mipx/branching.h"
#include "mipx/clique_table.h"
#include "mipx/conflict_graph.h"
#include "mipx/core.h"
#include "mipx/cut_manager.h"
#include "mipx/cut_pool.h"
#include "mipx/cutoff_probing.h"
#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/dual_simplex.h"
#include "mipx/exact_refinement.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/implication_graph.h"
#include "mipx/logger.h"
#include "mipx/lp_problem.h"
#include "mipx/objective_integrality.h"
#include "mipx/objective_propagator.h"
#include "mipx/orbital_fixing_propagator.h"
#include "mipx/orbitopal_fixing_propagator.h"
#include "mipx/presolve.h"
#include "mipx/probing.h"
#include "mipx/reduced_cost_fixer.h"
#include "mipx/separators.h"
#include "mipx/symmetry.h"
#include "mipx/variable_bounds.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace mipx {

namespace test {
struct MipSolverRestartAccess;
struct MipSolverCutoffProbingAccess;
struct MipSolverConflictAccess;
}  // namespace test

/// The method that solves the root LP.
enum class RootLpPolicy {
    DualDefault,                 ///< The dual simplex.
    BarrierRoot,                 ///< The barrier, with crossover.
    PdlpRoot,                    ///< PDLP.
    ConcurrentRootExperimental,  ///< A race of the methods.
};

/// How far the search leans on strong branching, estimates and restarts.
enum class SearchProfile {
    Stable,
    Default,
    Aggressive,
};

/// How several threads share the search.
enum class ParallelMode {
    Deterministic,  ///< The search repeats run to run, unless a time limit ends it or one of its
                    ///< stages.
    Opportunistic,  ///< Threads go on as soon as they can; runs may differ.
};

enum class ExactRefinementMode {
    Off,
    Auto,
    On,
};

struct Sos2PropagationStats {
    /// Columns fixed to zero. A column already fixed at the node counts zero times.
    uint64_t fixings = 0;
    /// Member bounds inspected while finding forced support or applying its fixings.
    uint64_t member_visits = 0;
    /// LPs skipped because forced support spanned more than one adjacent window.
    Int prunes = 0;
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
    std::optional<Real> root_bound_before_tree = std::nullopt;
    bool bound_conflict_learning_in_tree = false;
    bool reconvergence_cuts_in_tree = false;
    /// Tree pseudocost samples taken where learned clauses had set the same
    /// bounds in the node's LP and its parent's.
    Int clause_pseudocost_updates = 0;
};

struct MipPreRootStats {
    bool enabled = false;
    bool lp_light_enabled = false;
    bool lp_light_available = false;
    bool portfolio_enabled = false;
    Int rounds = 0;
    Int calls = 0;
    Int improvements = 0;
    Int feasible_found = 0;
    Int early_stops = 0;
    Int portfolio_epochs = 0;
    Int portfolio_wins = 0;
    Int portfolio_stagnant = 0;
    Int fj_calls = 0;
    Int fpr_calls = 0;
    Int local_mip_calls = 0;
    Int lp_light_calls = 0;
    Int lp_light_fpr_calls = 0;
    Int lp_light_diving_calls = 0;
    Int fj_improvements = 0;
    Int fpr_improvements = 0;
    Int local_mip_improvements = 0;
    Int lp_light_fpr_improvements = 0;
    Int lp_light_diving_improvements = 0;
    Int lp_light_lp_solves = 0;
    Int lp_light_lp_iterations = 0;
    double work_units = 0.0;
    double lp_light_lp_work = 0.0;
    double fj_reward = 0.0;
    double fpr_reward = 0.0;
    double local_mip_reward = 0.0;
    double lp_light_fpr_reward = 0.0;
    double lp_light_diving_reward = 0.0;
    double effort_scale_final = 1.0;
    double time_seconds = 0.0;
    double time_to_first_feasible = kInf;
    Real incumbent_at_root = kInf;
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

/// Finite solves use a fraction of the original solve limit, clipped to the
/// remaining solve time. Unlimited solves use the deterministic work limit.
struct MipOverheadLimit {
    double time_fraction = 0.0;
    std::uint64_t work_limit = 0;
};

/// Both counters are recorded when the allowance is enabled. Only the counter
/// corresponding to the solve's limit determines when the phase stops.
struct MipOverheadUsage {
    double seconds = 0.0;
    std::uint64_t work = 0;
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
    Int symbreak_added = 0;
    Int constraints_aggregated = 0;
    Int generators = 0;
    Int isomorphism_prunes = 0;
    bool cuts_applied = false;
    bool used_full_detection = false;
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
};

/// Root restarts (#764): the reduced model, with the root's global fixings,
/// presolved and solved again as a model of its own.
struct MipRootRestartStats {
    Int restarts = 0;
    Int columns_fixed = 0;  // Integer columns fixed at a restart, summed over them.
    Int before_cuts = 0;    // Restarts ahead of the cut loop (#918).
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

/// The outcome of a MIP solve.
struct MipResult {
    /// How the solve ended.
    Status status = Status::Error;
    /// The objective value of the best point, in the model's own sense.
    Real objective = 0.0;
    /// A bound on the optimum's value, or with setObjectiveCutoff on the better
    /// of that and the cutoff. Where the objective moves in steps it is rounded
    /// to the next one (setObjectiveIntegralityEnabled).
    Real best_bound = -kInf;
    /// The relative gap between objective and best_bound.
    Real gap = kInf;
    /// The search stopped at the gap tolerance.
    bool gap_limit_reached = false;
    /// Nodes of the search tree.
    Int nodes = 0;
    /// Iterations of every LP.
    Int lp_iterations = 0;
    /// The work done, a measure that does not depend on the machine's speed.
    double work_units = 0.0;
    /// Wall-clock seconds.
    double time_seconds = 0.0;
    /// The value of each column in the best point; empty without one.
    std::vector<Real> solution;
};

class ConflictWatchIndex;
class DeferredFixings;
class SlackCutPool;
class NodeCutSeparator;
class TreeRows;
class LurkingBounds;

/// The branch-and-cut solver. Load a model, set the options, solve.
class MipSolver {
public:
    static constexpr Int kDefaultNodeLimit = 10'000'000;

    MipSolver();
    ~MipSolver();

    /// Load a copy of the model.
    void load(const LpProblem& problem);
    /// Solve the loaded model.
    MipResult solve();

    // Parameter setters.
    /// Use adjacent interval selectors when linearizing SOS2 sets on subsequent loads.
    void setSos2AdjacentIntervals(bool enabled) { sos2_adjacent_intervals_ = enabled; }
    [[nodiscard]] bool getSos2AdjacentIntervals() const { return sos2_adjacent_intervals_; }
    /// Branch directly on supported SOS1 sets on subsequent loads.
    void setSos1NativeBranching(bool enabled) { sos1_native_branching_ = enabled; }
    [[nodiscard]] bool getSos1NativeBranching() const { return sos1_native_branching_; }
    /// Branch directly on SOS2 sets on subsequent loads. Takes precedence over selectors.
    void setSos2NativeBranching(bool enabled) { sos2_native_branching_ = enabled; }
    [[nodiscard]] bool getSos2NativeBranching() const { return sos2_native_branching_; }
    /// Apply local forced-support fixings when solving a model with native SOS2 sets.
    void setSos2Propagation(bool enabled) { sos2_propagation_enabled_ = enabled; }
    [[nodiscard]] bool getSos2Propagation() const { return sos2_propagation_enabled_; }
    /// Most nodes of the search tree; 10000000 by default.
    void setNodeLimit(Int limit) { node_limit_ = limit; }
    [[nodiscard]] Int getNodeLimit() const { return node_limit_; }
    /// End the serial tree once this many nodes in a row had an estimate no
    /// better than the incumbent when they were taken from the queue (HiGHS's
    /// mip_max_stall_nodes, #881). The status is then NodeLimit. Without an
    /// incumbent or cutoff it never acts. Zero, the default, is no limit.
    void setStallNodeLimit(Int nodes) { stall_node_limit_ = std::max<Int>(0, nodes); }
    /// End a one-thread solve once it has used this many LP iterations, those
    /// of its sub-MIPs included. Checked between root cut rounds, in and after
    /// the sub-MIP heuristics' dives and before each node, so the root LP always
    /// runs and the step that passes the limit ends first. The status is then
    /// NodeLimit. Its sub-MIPs get what is left. Empty, the default, is no limit.
    void setLpIterationLimit(std::optional<Int> iterations) { lp_iteration_limit_ = iterations; }
    /// Look only for points strictly better than this objective value, in the
    /// loaded model's sense. A solve that proves there are none ends
    /// Infeasible, to the gap tolerance; one that stops first has no point. Empty: no cutoff.
    void setObjectiveCutoff(std::optional<Real> cutoff) { objective_cutoff_ = cutoff; }
    /// Opt in to compact indexed heaps for the branch-and-bound frontier.
    void setCompactNodeQueue(bool enabled) { compact_node_queue_ = enabled; }
    static constexpr double kDefaultTimeLimit = 3600.0;
    /// Wall-clock limit in seconds; 3600 by default, infinity for none.
    void setTimeLimit(double seconds) { time_limit_ = seconds; }
    [[nodiscard]] double getTimeLimit() const { return time_limit_; }
    /// The relative gap at which the search stops; 1e-4 by default.
    void setGapTolerance(Real tol) { gap_tol_ = tol; }
    [[nodiscard]] Real getGapTolerance() const { return gap_tol_; }
    /// Print the log; on by default.
    void setVerbose(bool v) {
        verbose_ = v;
        log_.setEnabled(v);
    }
    [[nodiscard]] bool getVerbose() const { return verbose_; }
    /// Presolve the model before the root LP; on by default.
    void setPresolve(bool p) { presolve_ = p; }
    [[nodiscard]] bool getPresolve() const { return presolve_; }
    /// Solve a model without integer columns or SOS sets with the rows and
    /// columns merged that colour refinement cannot tell apart, after presolve
    /// (see LpFold). The point is checked in the unfolded LP, which is solved
    /// again when the point misses it or the folded LP has no optimum. Off by
    /// default; mipx-solve and Python fold. No effect on a MIP.
    void setLpFolding(bool enabled) { lp_folding_ = enabled; }
    [[nodiscard]] bool getLpFolding() const { return lp_folding_; }
    /// The root presolve's options. Unset, a MIP takes PresolveOptions::mip()
    /// and a plain LP PresolveOptions::dualSimplex() when the dual simplex
    /// solves the root, PresolveOptions::barrier() when the barrier does
    /// without its GPU loop, else PresolveOptions' defaults (#737, #846,
    /// #865); set, they are used as given on either. The getter returns the
    /// ones a solve of the loaded model would use (a MIP's before load()). To
    /// change one rule, load the model and set the root LP policy and the
    /// barrier's algorithm, then get these, change it and set them, so the
    /// loaded model's defaults stay.
    void setRootPresolveOptions(const PresolveOptions& options) {
        presolve_options_ = options;
        presolve_options_set_ = true;
    }
    [[nodiscard]] PresolveOptions getRootPresolveOptions() const { return presolveOptions(); }
    /// The cut round and per-round caps. At the root, a nonzero root cut limit
    /// replaces them (setRootCutLimits): in the Auto effort mode the default
    /// root limits do, unless setRootCutLimits({}) gives the root these back.
    void setMaxCutRounds(Int r) { max_cut_rounds_ = r; }
    void setMaxCutsPerRound(Int c) { max_cuts_per_round_ = c; }
    /// Replace the effort mode's root limits, each on its own; a zero keeps the
    /// mode's. Zero max cut rounds or the Off mode still runs no root round.
    /// A negative value throws std::invalid_argument. Until it is called, the
    /// Auto effort mode takes kDefaultRootCutLimits (#778), with the number of
    /// rounds of setRootCutOrthogonalSelection when that is on, and the other
    /// modes keep their own; RootCutLimits{} keeps the mode's in every mode.
    void setRootCutLimits(const RootCutLimits& limits);
    /// The root limits set, else the default above. The orthogonal selection's
    /// number of rounds depends on the problem and is not in it: the default's
    /// is returned in its place.
    [[nodiscard]] RootCutLimits getRootCutLimits() const {
        if (root_cut_limits_set_ || cut_effort_mode_ != CutEffortMode::Auto) {
            return root_cut_limits_;
        }
        return kDefaultRootCutLimits;
    }
    /// End the root cut loop before a round once its LPs and its separation have
    /// used `work` units (MipResult::work_units), whatever the limits above. The
    /// first round always runs. It takes the place of their time share, so the
    /// loop's end does not depend on the clock. kInf, the default, is no limit;
    /// a negative value is zero.
    void setRootCutWorkLimit(double work) { root_cut_work_limit_ = std::max(0.0, work); }
    [[nodiscard]] double getRootCutWorkLimit() const { return root_cut_work_limit_; }
    /// Separate cutting planes; on by default.
    void setCutsEnabled(bool e) { cuts_enabled_ = e; }
    [[nodiscard]] bool getCutsEnabled() const { return cuts_enabled_; }
    /// Select uninstalled root cuts by violation at the current LP point. On by
    /// default (#778); no effect with setRootCutOrthogonalSelection, which is
    /// on by default too.
    void setRootCutRecheck(bool enabled) { root_cut_recheck_ = enabled; }
    [[nodiscard]] bool getRootCutRecheck() const { return root_cut_recheck_; }
    /// Keep every root cut found that is not a duplicate, and install the
    /// violated ones that CutPool::selectNearOrthogonal takes, with no limit
    /// per round or family (#884). The loop then ends by HiGHS's stall rule
    /// (RootCutStall), and in the Auto effort mode, unless setRootCutLimits is
    /// called, after HiGHS's round limit (treeSizeRootRounds) in place of the
    /// default one (#874). On by default (#874), in every effort mode.
    void setRootCutOrthogonalSelection(bool enabled) { root_cut_orthogonal_selection_ = enabled; }
    [[nodiscard]] bool getRootCutOrthogonalSelection() const {
        return root_cut_orthogonal_selection_;
    }
    /// Wait longer and longer, in root cut rounds, to retry a demoted cut family
    /// whose retries install no cut (CutManager::setRootRetryBackoff, #874).
    /// On by default (#874).
    void setRootCutRetryBackoff(bool enabled) { root_cut_retry_backoff_ = enabled; }
    [[nodiscard]] bool getRootCutRetryBackoff() const { return root_cut_retry_backoff_; }
    /// Propagate installed model and cut rows during root cut rounds. Off by default.
    void setRootCutPropagationEnabled(bool enabled) { root_cut_propagation_enabled_ = enabled; }
    [[nodiscard]] bool getRootCutPropagationEnabled() const {
        return root_cut_propagation_enabled_;
    }
    /// Feed global cliques, implications and bounds back into root cut rounds.
    void setRootCutInferenceEnabled(bool enabled) { root_cut_inference_enabled_ = enabled; }
    [[nodiscard]] bool getRootCutInferenceEnabled() const { return root_cut_inference_enabled_; }
    /// Use globally valid inactive pool rows for root propagation.
    void setRootInactiveCutPropagationEnabled(bool enabled) {
        root_inactive_cut_propagation_enabled_ = enabled;
    }
    [[nodiscard]] bool getRootInactiveCutPropagationEnabled() const {
        return root_inactive_cut_propagation_enabled_;
    }
    /// Feed incumbent-derived bounds back into root separation. Off by default.
    void setRootCutoffFeedbackEnabled(bool enabled) { root_cutoff_feedback_enabled_ = enabled; }
    [[nodiscard]] bool getRootCutoffFeedbackEnabled() const {
        return root_cutoff_feedback_enabled_;
    }
    /// Schedule enabled cut propagation producers by measured yield. Off by default.
    void setPropagationSchedulerEnabled(bool enabled) { propagation_scheduler_enabled_ = enabled; }
    [[nodiscard]] bool getPropagationSchedulerEnabled() const {
        return propagation_scheduler_enabled_;
    }
    /// Limit visits across all root cut rounds, shared by root propagators.
    /// Zero keeps only the per-round limit. A negative value throws std::invalid_argument.
    void setRootCutPropagationRowBudget(Int visits);
    [[nodiscard]] Int getRootCutPropagationRowBudget() const {
        return root_cut_propagation_row_budget_;
    }
    void setCutFamilyEnabled(CutFamily family, bool enabled) {
        switch (family) {
            case CutFamily::Gomory:
                cut_family_config_.gomory = enabled;
                break;
            case CutFamily::Mir:
                cut_family_config_.mir = enabled;
                break;
            case CutFamily::Cover:
                cut_family_config_.cover = enabled;
                break;
            case CutFamily::ImpliedBound:
                cut_family_config_.implied_bound = enabled;
                break;
            case CutFamily::Clique:
                cut_family_config_.clique = enabled;
                break;
            case CutFamily::ZeroHalf:
                cut_family_config_.zero_half = enabled;
                break;
            case CutFamily::Mixing:
                cut_family_config_.mixing = enabled;
                break;
            case CutFamily::Cmir:
                cut_family_config_.cmir = enabled;
                break;
            case CutFamily::StrongCg:
                cut_family_config_.strong_cg = enabled;
                break;
            case CutFamily::LiftedCover:
                cut_family_config_.lifted_cover = enabled;
                break;
            case CutFamily::ModK:
                cut_family_config_.mod_k = enabled;
                break;
            case CutFamily::IntersectionCut:
                cut_family_config_.intersection_cut = enabled;
                break;
            case CutFamily::MultiRow:
                cut_family_config_.multi_row = enabled;
                break;
            case CutFamily::FlowCover:
                cut_family_config_.flow_cover = enabled;
                break;
            case CutFamily::Aggregate:
                cut_family_config_.aggregate = enabled;
                break;
            case CutFamily::Path:
                cut_family_config_.path = enabled;
                break;
            case CutFamily::Tableau:
                cut_family_config_.tableau = enabled;
                break;
            case CutFamily::Unknown:
            case CutFamily::Count:
            default:
                break;
        }
    }
    void setCutFamilyConfig(const CutFamilyConfig& config) { cut_family_config_ = config; }
    [[nodiscard]] const CutFamilyConfig& getCutFamilyConfig() const { return cut_family_config_; }
    /// Separate singleton signed flow covers at the root. Off by default.
    void setRootFlowCoverEnabled(bool enabled) { cut_family_config_.flow_cover = enabled; }
    [[nodiscard]] bool getRootFlowCoverEnabled() const { return cut_family_config_.flow_cover; }
    /// Separate C-MIR and mixed covers from transformed model rows at the root.
    void setRootAggregateCuts(bool enabled) { cut_family_config_.aggregate = enabled; }
    [[nodiscard]] bool getRootAggregateCuts() const { return cut_family_config_.aggregate; }
    /// CMIR by HiGHS's cMIR heuristic (delta search, #739). Off by default.
    void setCmirDeltaSearch(bool enabled) { cut_family_config_.cmir_delta_search = enabled; }
    /// Implied-bound cuts from probing fractional binaries at the root, as
    /// HiGHS (#754). Off by default.
    void setImpliedBoundProbing(bool enabled) {
        cut_family_config_.implied_bound_probing = enabled;
    }
    /// Mod-k cuts from aggregated LP rows at the root, as HiGHS (#755). Off by
    /// default.
    void setModKAggregation(bool enabled) { cut_family_config_.mod_k_aggregation = enabled; }
    /// Cuts from rows aggregated along paths at the root, as HiGHS's path
    /// separator (#761). On by default (#778).
    void setPathCuts(bool enabled) { cut_family_config_.path = enabled; }
    /// Cuts from rows summed by the basis inverse at the root, as HiGHS's
    /// tableau separator (#882). On by default (#874).
    void setTableauCuts(bool enabled) { cut_family_config_.tableau = enabled; }
    /// Clique cuts at the root from a search over the rows' cliques and the
    /// conflicts found by probing (HiGHS's separateCliques, #903), in place
    /// of the row pairs and the stored cliques. On by default (#874).
    void setCliqueSearch(bool enabled) { cut_family_config_.clique_search = enabled; }
    /// Give the root's separators the variable bounds that single model rows
    /// hold, such as x <= 384 y, as HiGHS (#910), beside those of probing.
    /// On by default (#874).
    void setRowVariableBounds(bool enabled) { row_variable_bounds_ = enabled; }
    [[nodiscard]] bool getRowVariableBounds() const { return row_variable_bounds_; }
    /// Lifted covers of the base inequalities of setCmirDeltaSearch,
    /// setModKAggregation and setPathCuts, as HiGHS (#757). Off by default.
    void setCutGenerationCovers(bool enabled) {
        cut_family_config_.cut_generation_covers = enabled;
    }
    void setCutEffortMode(CutEffortMode mode) { cut_effort_mode_ = mode; }
    [[nodiscard]] CutEffortMode getCutEffortMode() const { return cut_effort_mode_; }
    void setCutWorkBudgets(double per_node, double per_round, double global) {
        cut_per_node_work_budget_ = std::max(1.0, per_node);
        cut_per_round_work_budget_ = std::max(1.0, per_round);
        cut_global_work_budget_ = std::max(1.0, global);
    }
    /// Threads the search runs on when `requested` are asked for. The parallel
    /// tree needs oneTBB, so a build without it has one: the settings that turn
    /// off on several threads (conflicts, plunging, dives) then stay on.
    [[nodiscard]] static Int searchThreads(Int requested);
    /// Threads of the search; 1 by default. A build without oneTBB searches on
    /// one, and warns on stderr, verbose or not, when n is more.
    void setNumThreads(Int n);
    [[nodiscard]] Int getNumThreads() const { return num_threads_; }
    /// The method that solves the root LP; the dual simplex by default.
    void setRootLpPolicy(RootLpPolicy policy) { root_lp_policy_ = policy; }
    [[nodiscard]] RootLpPolicy getRootLpPolicy() const { return root_lp_policy_; }
    /// Options of every dual simplex the search creates (root, racing root,
    /// node and heuristic LPs), under the two settings below, which are set on
    /// each, and its own deadlines. The search starts from
    /// DualSimplexOptions::mip(): an LP's defaults solved 52 against
    /// 50 of #869's 60 panel runs, but 36 against 41 of 80 on held-out models,
    /// at 1.15 times the node LP time per iteration (#887). In a later
    /// panel run, mip() plus only lu_forrest_tomlin and lu_singleton_prepass
    /// took 0.84 times mip()'s node LP time per iteration, but solved 51 of 60
    /// against its 54 (#954).
    /// A model loaded with no integers and no native SOS sets is solved on
    /// DualSimplexOptions{} unless this is called.
    /// They reach the sub-MIPs' LPs too, but not the simplex that cleans up
    /// after a barrier or PDLP root, which stays on DualSimplexOptions::mip().
    /// final_primal_tolerance (#695) applies to a model without integers or SOS
    /// sets only: the search prunes on an Infeasible, and presolve's and the
    /// cuts' rounding can be all of an infeasibility under 1e-7.
    void setLpOptions(const DualSimplexOptions& options) {
        lp_options_ = options;
        lp_options_set_ = true;
    }
    /// The search's options. For a pure LP they are not the ones in use
    /// until setLpOptions is called, so get, change and set moves a pure
    /// LP to the search's, mip(): start from DualSimplexOptions{}.
    [[nodiscard]] const DualSimplexOptions& getLpOptions() const { return lp_options_; }
    /// Stop the dual simplex on a MIP's root LP once its work count
    /// (DualSimplexSolver::setWorkLimit) reaches this, and solve that LP
    /// afresh with an LP's defaults, DualSimplexOptions{}. The search goes on
    /// from that basis with its own options, which can stall on a hard root
    /// that an LP's defaults solve. A root that ends below the cap keeps its
    /// path. 0 is no cap. Until this is called the cap is 1e10, and none after
    /// setLpOptions, whose options then hold for the whole root. On the root
    /// LP only under RootLpPolicy::DualDefault.
    ///
    /// The LPs that the root sub-MIP heuristic RENS dives on have the same
    /// cap, each from the basis it started from. The sub-MIPs of the root
    /// sub-MIP heuristics and of RINS, and those nested in them, take the cap
    /// over for their own root and dive LPs.
    // #1022 has the models this is for and how the cap was read, #1095 the
    // dive's, #1098 the sub-MIPs'.
    void setRootLpWorkCap(std::uint64_t work) { root_lp_work_cap_ = work; }
    [[nodiscard]] std::uint64_t getRootLpWorkCap() const {
        return root_lp_work_cap_.value_or(lp_options_set_ ? 0 : kRootLpWorkCap);
    }
    /// Where a MIP's root LP reaches its work cap (setRootLpWorkCap()), first
    /// solve it with the rows and columns merged that colour refinement cannot
    /// tell apart, as setLpFolding() does an LP, and start the solve on an LP's
    /// defaults from a basis of that optimum. Without such a basis, or where
    /// over 90 % of the nonzeros are left, that solve starts as without it. A
    /// root below its cap, or without one, never folds; a cap of 1 folds it
    /// almost at once, but the sub-MIPs take that cap over too. For the dual
    /// simplex root only; sub-MIPs do not take the folding over. Off by default,
    /// as few models have a root that reaches the default cap and folds that far.
    // #1116 has the count behind the 90 %, why the root folds only at its cap,
    // and why this is off: at a cap of 1e10 it changes too few models to judge.
    void setRootLpFolding(bool enabled) { root_lp_folding_ = enabled; }
    [[nodiscard]] bool getRootLpFolding() const { return root_lp_folding_; }
    /// Keep DSE weights in every dual simplex the search creates, overriding
    /// the LP options' retain_dse_weights; until called, theirs applies (off
    /// in mip(), on in a pure LP's DualSimplexOptions{}, #666).
    void setDualRetainDseWeights(bool enabled) { dual_retain_dse_weights_ = enabled; }
    void setBarrierAlgorithm(BarrierAlgorithm algo) { barrier_algorithm_ = algo; }
    void setBarrierOrdering(BarrierOrdering ord) { barrier_ordering_ = ord; }
    void setBarrierDualize(BarrierDualize mode) { barrier_dualize_ = mode; }
    void setBarrierUseGpu(bool use_gpu) {
        // Off the GPU, the CPU default's sparse normal equations (#295).
        barrier_algorithm_ = use_gpu ? BarrierAlgorithm::Auto : BarrierAlgorithm::CpuSparseCholesky;
    }
    void setBarrierGpuThresholds(Int, Int) {
        // Legacy — thresholds now controlled via BarrierAlgorithm dispatch.
    }
    /// How several threads share the search; deterministic by default.
    void setParallelMode(ParallelMode mode) { parallel_mode_ = mode; }
    [[nodiscard]] ParallelMode getParallelMode() const { return parallel_mode_; }
    /// Keep opportunistic TBB workers available while other workers own nodes.
    void setPersistentTreeWorkers(bool enabled) { persistent_tree_workers_ = enabled; }
    /// Use a fixed pseudocost view within each deterministic TBB tree batch.
    /// On by default: without it the deterministic mode does not repeat on
    /// more than one thread, as a batch's nodes see each other's pseudocosts
    /// in the order the threads finish (#808).
    void setDeterministicBatchBranching(bool enabled) { deterministic_batch_branching_ = enabled; }
    void setHeuristicMode(HeuristicRuntimeMode mode) {
        parallel_mode_ = (mode == HeuristicRuntimeMode::Opportunistic)
                             ? ParallelMode::Opportunistic
                             : ParallelMode::Deterministic;
    }
    /// The random seed of the heuristics; 1 by default.
    void setHeuristicSeed(uint64_t seed) { heuristic_seed_ = seed; }
    [[nodiscard]] uint64_t getHeuristicSeed() const { return heuristic_seed_; }
    void setRootHeuristicThresholds(Int max_int_inf, Int max_int_vars) {
        root_heuristic_max_int_inf_ = std::max<Int>(1, max_int_inf);
        root_heuristic_max_int_vars_ = std::max<Int>(1, max_int_vars);
    }
    /// Limit root feasibility-jump passes, including the initial pass. Zero skips the call.
    /// Throws std::invalid_argument outside [0, default], so the control only reduces the budget.
    void setRootFeasibilityJumpRestarts(Int restarts);
    [[nodiscard]] Int getRootFeasibilityJumpRestarts() const { return root_feasjump_max_restarts_; }
    /// Iteration limit of each LP the root's LP rounding heuristic solves (on
    /// by default). Zero skips the heuristic.
    void setRootLpRoundingIterLimit(Int iterations) {
        root_lp_rounding_iter_limit_ = std::max<Int>(0, iterations);
    }
    [[nodiscard]] Int getRootLpRoundingIterLimit() const { return root_lp_rounding_iter_limit_; }
    /// Without an incumbent, round the LP's analytic centre before the root LP, then
    /// from the LP's vertex towards it, as HiGHS does, also when the incumbent came from
    /// the centre alone (#1020). Root sub-MIPs take it while there is no incumbent.
    void setRootCentralRoundingEnabled(bool enabled) { root_central_rounding_enabled_ = enabled; }
    [[nodiscard]] bool getRootCentralRoundingEnabled() const {
        return root_central_rounding_enabled_;
    }
    /// Run LP-free Feasibility Jump before the root relaxation.
    void setPreRootFeasibilityJumpEnabled(bool enabled) {
        pre_root_feasibility_jump_enabled_ = enabled;
    }
    [[nodiscard]] bool getPreRootFeasibilityJumpEnabled() const {
        return pre_root_feasibility_jump_enabled_;
    }
    /// Searches to add, one at a time, while that one finds no point. They share its
    /// deadline, and each has its own work cap. They recompute the jump target of a non-binary
    /// column when one of its rows changes, not only when it moves itself (#875). Zero
    /// adds none.
    void setPreRootFeasibilityJumpFreshRetries(Int retries) {
        pre_root_feasibility_jump_fresh_retries_ = std::max<Int>(0, retries);
    }
    [[nodiscard]] Int getPreRootFeasibilityJumpFreshRetries() const {
        return pre_root_feasibility_jump_fresh_retries_;
    }
    /// Work cap of each of those searches, as a multiple of the matrix nonzeros (at
    /// least 1).
    void setPreRootFeasibilityJumpFreshWork(Int per_nonzero) {
        pre_root_feasibility_jump_fresh_work_ = std::max<Int>(1, per_nonzero);
    }
    [[nodiscard]] Int getPreRootFeasibilityJumpFreshWork() const {
        return pre_root_feasibility_jump_fresh_work_;
    }
    /// Work, as a multiple of the matrix nonzeros, that a search with a point may spend
    /// without finding a better one, with four times as much in all and at most 2^28. It
    /// puts a growing weight on the objective (#941). 256 by default (#965). Zero stops a
    /// search at its first point, as the jump on the loaded model always does.
    void setPreRootFeasibilityJumpObjectiveWork(Int per_nonzero) {
        pre_root_feasibility_jump_objective_work_ = std::max<Int>(0, per_nonzero);
    }
    [[nodiscard]] Int getPreRootFeasibilityJumpObjectiveWork() const {
        return pre_root_feasibility_jump_objective_work_;
    }
    /// Run LocalMIP, a local search without an LP, after that jump when it found no point.
    void setPreRootLocalMipEnabled(bool enabled) { pre_root_local_mip_enabled_ = enabled; }
    [[nodiscard]] bool getPreRootLocalMipEnabled() const { return pre_root_local_mip_enabled_; }
    /// Its work limit, in millions of matrix nonzeros visited (at least 1). It also stops
    /// at 200000 visits for each nonzero of the matrix.
    void setPreRootLocalMipWork(Int millions) {
        pre_root_local_mip_work_ = std::max<Int>(1, millions);
    }
    [[nodiscard]] Int getPreRootLocalMipWork() const { return pre_root_local_mip_work_; }
    /// Run it from the best point too when there is one, for a better one.
    void setPreRootLocalMipImprove(bool enabled) { pre_root_local_mip_improve_ = enabled; }
    [[nodiscard]] bool getPreRootLocalMipImprove() const { return pre_root_local_mip_improve_; }
    /// Run a local search for set covering and partitioning models before the root LP, for a
    /// first point or a better one. Off by default. It runs only where all columns after
    /// presolve are 0/1 and at least half of the rows are covering or partitioning rows.
    void setPreRootSetSearchEnabled(bool enabled) { pre_root_set_search_enabled_ = enabled; }
    [[nodiscard]] bool getPreRootSetSearchEnabled() const { return pre_root_set_search_enabled_; }
    /// Its work limit, in millions of matrix nonzeros visited (at least 1). It also stops
    /// at 30000 visits for each nonzero of the matrix, and after a tenth of the time left.
    void setPreRootSetSearchWork(Int millions) {
        pre_root_set_search_work_ = std::max<Int>(1, millions);
    }
    [[nodiscard]] Int getPreRootSetSearchWork() const { return pre_root_set_search_work_; }
    /// Search for better points on a GPU beside the solve, from its first point to its end,
    /// in a thread of its own. Off by default. Needs a build with a GPU device, and nothing
    /// runs without one. A solve with it does not repeat exactly, unless
    /// setGpuImproveRepeatable says so.
    void setGpuImproveEnabled(bool enabled) { gpu_improve_enabled_ = enabled; }
    [[nodiscard]] bool getGpuImproveEnabled() const { return gpu_improve_enabled_; }
    /// Give that search the LP points of the root and of tree nodes, to start from. On by
    /// default, and without effect unless setGpuImproveEnabled turns the search on.
    void setGpuImproveLpPointsEnabled(bool enabled) { gpu_improve_lp_points_enabled_ = enabled; }
    [[nodiscard]] bool getGpuImproveLpPointsEnabled() const {
        return gpu_improve_lp_points_enabled_;
    }
    /// Make a solve with that search repeat on the same device and build, unless it ends on its
    /// time limit: the two take turns, and one can wait for the other. Off by default, and
    /// without effect in the opportunistic mode.
    void setGpuImproveRepeatable(bool enabled) { gpu_improve_repeatable_ = enabled; }
    [[nodiscard]] bool getGpuImproveRepeatable() const { return gpu_improve_repeatable_; }
    // For tests, which have no GPU and must not hang on the clock: the same search on a CPU
    // thread, and a small one. Until it has a point, the solve waits for a call of the search
    // at the first 20 places where it can take one. With `tree_only` those are in the tree.
    // A repeatable search has short turns instead.
    void setGpuImproveTestMode(bool tree_only) {
        gpu_improve_test_mode_ = true;
        gpu_improve_tree_only_ = tree_only;
    }
    // For tests too: the starts of the search that drew from LP points, in all solves.
    [[nodiscard]] std::int64_t getGpuImproveLpStarts() const { return gpu_improve_lp_starts_; }
    /// Run that jump on the loaded model too, before presolve (#897). Presolve then
    /// keeps only points as good as the one it found, and the jump on the reduced
    /// model starts from that point's image. Needs presolve and the pre-root jump.
    void setFeasibilityJumpBeforePresolve(bool enabled) {
        feasibility_jump_before_presolve_ = enabled;
    }
    [[nodiscard]] bool getFeasibilityJumpBeforePresolve() const {
        return feasibility_jump_before_presolve_;
    }
    void setPreRootLpFreeEnabled(bool enabled) { pre_root_lp_free_enabled_ = enabled; }
    [[nodiscard]] bool getPreRootLpFreeEnabled() const { return pre_root_lp_free_enabled_; }
    void setPreRootLpFreeWorkBudget(double max_work_units) {
        pre_root_lp_free_work_budget_ = std::max(1.0, max_work_units);
    }
    void setPreRootLpFreeMaxRounds(Int rounds) {
        pre_root_lp_free_max_rounds_ = std::max<Int>(1, rounds);
    }
    void setPreRootLpFreeEarlyStop(bool enabled) { pre_root_lp_free_early_stop_ = enabled; }
    void setPreRootLpLightEnabled(bool enabled) { pre_root_lp_light_enabled_ = enabled; }
    [[nodiscard]] bool getPreRootLpLightEnabled() const { return pre_root_lp_light_enabled_; }
    void setPreRootPortfolioEnabled(bool enabled) { pre_root_portfolio_enabled_ = enabled; }
    [[nodiscard]] bool getPreRootPortfolioEnabled() const { return pre_root_portfolio_enabled_; }
    /// Run the root sub-MIP RENS (#718) when the root portfolio leaves no
    /// incumbent. A sub-MIP it starts never runs it again. Only read with
    /// setRootSubMipsEnabled(false), as those include it.
    void setSubMipRensEnabled(bool enabled) { submip_rens_enabled_ = enabled; }
    [[nodiscard]] bool getSubMipRensEnabled() const { return submip_rens_enabled_; }
    /// Run HiGHS's root sub-MIPs after the cuts (#765), with or without an
    /// incumbent, which is then their cutoff: the root reduced-cost heuristic,
    /// then the sub-MIP RENS. The sub-MIPs run them too, down to
    /// kMaxRootSubMipLevel.
    void setRootSubMipsEnabled(bool enabled) { root_submips_enabled_ = enabled; }
    [[nodiscard]] bool getRootSubMipsEnabled() const { return root_submips_enabled_; }
    static constexpr Int kMaxRootSubMipLevel = 10;
    /// How deep this solve is nested in root sub-MIPs, 0 for a solve of its
    /// own. A nested one may spend 80% of its LP iterations on its own root
    /// sub-MIPs, as HiGHS's do, where a solve of its own has 5% and 10000.
    /// Unlike HiGHS, the total of a solve of its own holds the sub-MIPs'
    /// iterations unscaled (#765), except in the limit of setSubMipRinsEnabled.
    /// The node limit of a nested one counts its sub-MIPs' nodes too (#938).
    /// At kMaxRootSubMipLevel there are none.
    void setRootSubMipLevel(Int level) { root_submip_level_ = level; }
    /// Run HiGHS's RINS sub-MIP (#870) at the nodes of the serial tree, under an
    /// incumbent and an LP iteration budget and at least 100 nodes apart (#936),
    /// twice as many after each call in a row without an incumbent (#940), and in
    /// the trees of the root sub-MIPs, which are always serial. Off with
    /// setRootSubMipsEnabled(false).
    void setSubMipRinsEnabled(bool enabled) { submip_rins_enabled_ = enabled; }
    [[nodiscard]] bool getSubMipRinsEnabled() const { return submip_rins_enabled_; }
    /// Hold RINS in the solve's own tree to its LP iteration budget without the
    /// root sub-MIPs' iterations, in what it used and in the total (#967). They
    /// keep their own limit. Off by default. Deviation: HiGHS has one account for
    /// them all, where the root sub-MIPs alone can keep RINS out of the tree.
    void setSubMipRinsOwnAllowance(bool enabled) { submip_rins_own_allowance_ = enabled; }
    [[nodiscard]] bool getSubMipRinsOwnAllowance() const { return submip_rins_own_allowance_; }
    /// Hold each call of RINS in the solve's own tree to what is left of RINS's
    /// LP iteration limit when it starts, and at least 10000, counted as that
    /// limit counts them (#971). The sub-MIP and those nested in it stop there
    /// with the points they have. Off by default: the limit then only decides
    /// whether a call starts, as in HiGHS.
    void setSubMipRinsIterationLimit(bool enabled) { submip_rins_iteration_limit_ = enabled; }
    [[nodiscard]] bool getSubMipRinsIterationLimit() const { return submip_rins_iteration_limit_; }
    /// setStallNodeLimit of the root sub-MIPs and RINS's that this solve starts
    /// itself (#881). Zero is no limit. The default is HiGHS's 12. HiGHS also has
    /// it for the sub-MIPs nested in those, where it cost turia its incumbent.
    void setSubMipStallNodes(Int nodes) { submip_stall_nodes_ = std::max<Int>(0, nodes); }
    [[nodiscard]] Int getSubMipStallNodes() const { return submip_stall_nodes_; }
    /// setPlungeControls of the root sub-MIPs and RINS's, and of the sub-MIPs
    /// nested in them: at most `depth` dives in a row, with a bound quotient of
    /// 0.05 (#947). Zero is no plunging. The default is HiGHS's 100 nodes; the
    /// solve's own tree does not plunge by default.
    void setSubMipPlungeDepth(Int depth) { submip_plunge_depth_ = std::max<Int>(0, depth); }
    [[nodiscard]] Int getSubMipPlungeDepth() const { return submip_plunge_depth_; }
    /// Give the sub-MIPs nested in the root sub-MIPs and RINS's at most `rounds`
    /// root cut rounds with path cuts and setRootCutOrthogonalSelection (#977).
    /// HiGHS gives every sub-MIP at most 5. Zero, the default, leaves them the
    /// plain cut loop. It acts only with setSubMipDefaultsShare at zero.
    void setNestedSubMipCutRounds(Int rounds) {
        nested_submip_cut_rounds_ = std::max<Int>(0, rounds);
    }
    [[nodiscard]] Int getNestedSubMipCutRounds() const { return nested_submip_cut_rounds_; }
    /// Give the root sub-MIPs, RINS's and those nested in them the cuts, the
    /// reductions and the branching rule that a whole solve has by default and
    /// they otherwise do without, all but the tableau cuts, the cuts and cliques at
    /// nodes, the probing until the best column is reliable, the 1-UIP bound
    /// conflicts, the clique table above 2000 binary columns, the root restart and
    /// the cost perturbations of the root cut LPs. The root cut loop of each may
    /// use `share` times the work that the search which starts it has used so far
    /// (since its root restart, if there was one), and at least 20 units
    /// (setRootCutWorkLimit).
    /// setNestedSubMipCutRounds then does nothing. The default is 0.01; zero turns
    /// all of it off.
    void setSubMipDefaultsShare(double share) { submip_defaults_share_ = std::max(0.0, share); }
    [[nodiscard]] double getSubMipDefaultsShare() const { return submip_defaults_share_; }
    void setSymmetryEnabled(bool enabled) { symmetry_enabled_ = enabled; }
    /// Run detectSymmetry() on the presolved model and log what it finds
    /// when the log is verbose. Report-only: nothing in the solve reads it and
    /// its work is not counted, but its time counts against a time limit.
    /// Off by default.
    void setSymmetryDetectionReport(bool enabled) { symmetry_detection_report_ = enabled; }
    [[nodiscard]] bool getSymmetryDetectionReport() const { return symmetry_detection_report_; }
    /// Orbital fixing with stabilizers in the tree: detectSymmetry() on the
    /// presolved model, and at each node the columns that the group's
    /// stabilizer of the node's branching decisions maps onto a column
    /// branched to its lower bound are fixed at their lower bound. It replaces
    /// the symmetry handling of setSymmetryEnabled(), which it turns off.
    /// Off by default.
    void setOrbitalFixing(bool enabled) { orbital_fixing_enabled_ = enabled; }
    [[nodiscard]] bool getOrbitalFixing() const { return orbital_fixing_enabled_; }
    /// Orbitopal fixing in the tree: detectSymmetry() on the presolved model,
    /// and at each node, on each full orbitope it finds, the bounds that keep
    /// the orbitope's matrix columns lexicographically non-increasing on the
    /// rows the node's branching decisions reach, in the order they reach
    /// them. With orbital fixing on too, that handles the generators outside
    /// the orbitopes. It replaces the symmetry handling of
    /// setSymmetryEnabled(), which it turns off. Off by default.
    void setOrbitopalFixing(bool enabled) { orbitopal_fixing_enabled_ = enabled; }
    [[nodiscard]] bool getOrbitopalFixing() const { return orbitopal_fixing_enabled_; }
    /// Fix integer columns of the presolved model by its symmetry before the
    /// root LP (fixBySymmetry()). It adds no rows, and the symmetry handling
    /// above, if on, uses the symmetry the fixed model has left. Off by
    /// default.
    void setSymmetryFixing(bool enabled) { symmetry_fixing_enabled_ = enabled; }
    [[nodiscard]] bool getSymmetryFixing() const { return symmetry_fixing_enabled_; }
    void setExactRefinementMode(ExactRefinementMode mode) { exact_refinement_mode_ = mode; }
    void setExactRefinementRationalCheck(bool enabled) {
        exact_refinement_rational_check_ = enabled;
    }
    void setExactRefinementWarningTolerance(Real tol) {
        exact_refinement_warning_tol_ = std::max<Real>(1e-12, tol);
    }
    void setExactRefinementCertificateTolerance(Real tol) {
        exact_refinement_certificate_tol_ = std::max<Real>(1e-12, tol);
    }
    void setExactRefinementMaxRounds(Int rounds) {
        exact_refinement_max_rounds_ = std::max<Int>(1, rounds);
    }
    void setExactRefinementRepairPasses(Int passes) {
        exact_refinement_repair_passes_ = std::max<Int>(1, passes);
    }
    void setExactRefinementRationalScale(Real scale) {
        exact_refinement_rational_scale_ = std::max<Real>(1.0, scale);
    }
    void setConflictsEnabled(bool enabled) { conflicts_enabled_ = enabled; }
    /// Use decayed conflict activity in serial pseudocost ranking. Off by default.
    void setConflictActivityBranchingEnabled(bool enabled) {
        conflict_activity_branching_enabled_ = enabled;
    }
    /// Let the fractional column of highest conflict activity replace the branching
    /// rule's choice, whatever their pseudocosts. Conflict learning does not depend
    /// on it, and it has no effect with setConflictActivityBranchingEnabled or
    /// BranchScoreMode::Hybrid, whose score has a conflict term. The override is
    /// on by default, but Hybrid is the default score too, so it acts only with
    /// another score, as in sub-MIPs, which keep it on whatever is set here.
    void setConflictBranchOverrideEnabled(bool enabled) {
        conflict_branch_override_enabled_ = enabled;
    }
    /// Index learned path no-goods in the serial tree. Off by default.
    void setConflictWatchesEnabled(bool enabled) { conflict_watches_enabled_ = enabled; }
    /// Collect extra comparison counters for serial conflict benchmarks.
    void setConflictBenchStats(bool enabled) { conflict_bench_stats_ = enabled; }
    /// Emit phase and search observations for verbose serial rapid-learning benchmarks.
    void setRapidLearningBenchStats(bool enabled) { rapid_learning_bench_stats_ = enabled; }
    /// Log a line for every improving incumbent when verbose, whatever found it,
    /// with its objective and the seconds since solve() began. Off by default.
    /// An "Incumbents withdrawn" line voids all before it: their points failed
    /// the loaded model. A repaired point shows in the result alone, and a
    /// solve without presolve may follow.
    void setIncumbentLogEnabled(bool enabled) { log_incumbents_ = enabled; }

    /// Record propagation explanations in the node domains (off by default).
    void setBoundReasonsEnabled(bool enabled) { bound_reasons_enabled_ = enabled; }
    /// Learn and propagate 1-UIP bound conflicts in the tree. Their literals
    /// are on discrete columns only. Needs one thread or parallel conflicts.
    /// On by default; a sub-MIP runs without it.
    void setBoundConflictLearningEnabled(bool enabled) {
        bound_conflict_learning_enabled_ = enabled;
    }
    [[nodiscard]] bool getBoundConflictLearningEnabled() const {
        return bound_conflict_learning_enabled_;
    }
    /// Add checked binary reconvergence cuts in serial all-discrete search.
    void setReconvergenceCutsEnabled(bool enabled) { reconvergence_cuts_enabled_ = enabled; }
    /// Shorten serial tree no-goods with rechecked LP infeasibility rays. Off by default.
    void setConflictRayShorteningEnabled(bool enabled) {
        conflict_ray_shortening_enabled_ = enabled;
    }
    /// Learn from checked LP cutoff and combined proofs in the serial tree.
    /// Off by default.
    void setConflictLpProofsEnabled(bool enabled) { conflict_lp_proofs_enabled_ = enabled; }
    /// Cap those proofs' work at this share of the tree nodes' work (mostly
    /// their LPs), for proofs at bound prunes and at infeasible LPs apart. The first
    /// `free_attempts` of each kind always run. A negative share sets no cap.
    static constexpr Real kDefaultLpProofBudget = 0.1;
    static constexpr Int kLpProofFreeAttempts = 100;
    void setConflictLpProofBudget(Real share, Int free_attempts = kLpProofFreeAttempts) {
        conflict_lp_proof_budget_ = share;
        conflict_lp_proof_free_attempts_ = free_attempts;
    }
    [[nodiscard]] Real getConflictLpProofBudget() const { return conflict_lp_proof_budget_; }
    /// Stop node LPs and strong-branch probes as soon as their dual bound
    /// proves that the incumbent cuts them off
    /// (DualSimplexSolver::setObjectiveCutoff, #889), and prune a child that a
    /// probe closed without solving it. On by default (#889's panel);
    /// a sub-MIP runs without it. With an incumbent, an infeasible node LP
    /// mostly stops here too, and then teaches neither the no-good that
    /// conflict learning takes from an infeasible LP nor a ray to shorten
    /// (setConflictRayShorteningEnabled): turn it off to study those.
    void setLpObjectiveCutoffEnabled(bool enabled) { lp_objective_cutoff_enabled_ = enabled; }
    /// Turn strong branching off: branching then rests on pseudocosts alone,
    /// learned from the tree. Mainly for tests and experiments.
    void setStrongBranchingEnabled(bool enabled) { strong_branching_enabled_ = enabled; }
    /// Extra grandchild LP solves allowed per fresh serial tree decision. Zero disables it.
    void setTreeBranchLookaheadProbeCap(Int cap) {
        tree_branch_lookahead_probe_cap_ = std::max<Int>(0, cap);
    }
    /// Give the weaker branch direction more weight in reliability branching.
    /// Replaces the score mode: off scores a branch by its larger directional gain.
    void setBalancedBranchScore(bool enabled) { branching_rule_.setBalancedScore(enabled); }
    /// What a strong-branching probe starts from (#890): by default the node's
    /// factors, with unit pricing weights. Sub-MIPs keep the default.
    void setProbeStart(ProbeStart start) { branching_rule_.setProbeStart(start); }
    /// Bound strong branching below the root by a share of the search's LP
    /// iterations, as HiGHS does (#915). On by default; a sub-MIP runs
    /// without it.
    void setStrongBranchLpBudgetEnabled(bool enabled) {
        branching_rule_.setStrongBranchLpBudgetEnabled(enabled);
    }
    [[nodiscard]] bool getStrongBranchLpBudgetEnabled() const {
        return branching_rule_.strongBranchLpBudgetEnabled();
    }
    /// Below the root, probe until the best-scored column is reliable (#920).
    /// On by default, and without effect unless the LP budget above is on; a
    /// sub-MIP runs without it.
    void setProbeUntilBestReliable(bool enabled) {
        branching_rule_.setProbeUntilBestReliable(enabled);
    }
    [[nodiscard]] bool getProbeUntilBestReliable() const {
        return branching_rule_.probeUntilBestReliable();
    }
    /// Below the root, probe every column that is not reliable, within the LP
    /// budget above (#945). It includes setProbeUntilBestReliable(). Off by
    /// default, and without effect unless the LP budget is on; a sub-MIP runs
    /// without it.
    void setProbeEveryUnreliable(bool enabled) { branching_rule_.setProbeEveryUnreliable(enabled); }
    /// See ReliabilityBranching::setBudgetByYield.
    void setStrongBranchBudgetByYield(bool enabled) { branching_rule_.setBudgetByYield(enabled); }
    /// See ReliabilityBranching::setProbeRivals.
    void setProbeRivals(bool enabled) { branching_rule_.setProbeRivals(enabled); }
    /// The samples per side that make a column reliable: 4 by default. A
    /// sub-MIP keeps the default.
    void setStrongBranchReliability(Int samples) {
        branching_rule_.setReliabilityThreshold(samples);
    }
    [[nodiscard]] Int getStrongBranchReliability() const {
        return branching_rule_.reliabilityThreshold();
    }
    /// Below the root, a side that a strong-branch probe refutes tightens the
    /// node by the other side's bound, and the node is solved again without
    /// being counted again, instead of branching on the column (#921). Each
    /// side is propagated before its probe's LP. A node that took 100 such
    /// bounds branches as usual. Off by default; a sub-MIP runs
    /// without it. No conflict is learned from a refuted side.
    void setTightenRefutedSidesEnabled(bool enabled) { tighten_refuted_sides_ = enabled; }
    /// Start a node from the integer column bounds that its parent's
    /// propagation and reduced-cost fixing found, not only from the branchings
    /// (#928). On by default (#929); a sub-MIP runs without it.
    void setInheritBoundsEnabled(bool enabled) { inherit_bounds_ = enabled; }
    [[nodiscard]] bool getInheritBoundsEnabled() const { return inherit_bounds_; }
    /// Choose the directional gain score used by reliability branching. Hybrid
    /// by default (#915); a sub-MIP always runs with LargerGain.
    void setBranchScoreMode(BranchScoreMode mode) { branching_rule_.setScoreMode(mode); }
    [[nodiscard]] BranchScoreMode getBranchScoreMode() const { return branching_rule_.scoreMode(); }
    /// Measure the first domain propagation pass of each serial variable-branch child.
    void setDirectionalInferenceEnabled(bool enabled) { directional_inference_enabled_ = enabled; }
    /// Record proof-closed directional subtrees in ordinary serial search.
    void setBranchSubtreeHistoryEnabled(bool enabled) { branch_subtree_history_enabled_ = enabled; }
    /// Measure live sample coverage at serial tree pseudocost decisions after the root.
    /// Only feasible first-pass propagation contributes samples. Off by default.
    void setInferenceBranchCoverageEnabled(bool enabled) {
        inference_branch_coverage_enabled_ = enabled;
    }
    /// Prefer a ready inference challenger within 1% of the serial pseudocost winner.
    void setInferenceBranchScoreEnabled(bool enabled) { inference_branch_score_enabled_ = enabled; }
    /// Count qualified first-LP dispositions of actual serial variable children.
    void setBranchCutoffStatsEnabled(bool enabled) { branch_cutoff_stats_enabled_ = enabled; }

    /// Collect LP dual degeneracy at fresh serial reliability decisions.
    /// Root heuristics or reduced-cost fixing can leave the root basis stale,
    /// in which case its decision is counted as unavailable.
    void setBranchDualDegeneracyEnabled(bool enabled) { branch_dual_degeneracy_enabled_ = enabled; }
    /// Compare smoothed cutoff rates on the serial pseudocost shortlist.
    /// Score takes precedence over inference ranking. Both may record coverage.
    void setBranchCutoffScoreMode(BranchCutoffScoreMode mode) { branch_cutoff_score_mode_ = mode; }
    /// Learn pseudocosts from the gains of solved child nodes (#199). On by
    /// default; off restores the search where only strong-branch probes feed
    /// pseudocosts, as an A/B switch for benchmarking.
    void setTreePseudocostsEnabled(bool enabled) { tree_pseudocosts_enabled_ = enabled; }
    /// Cap the dual simplex iterations of each node LP solve; negative (the
    /// default) leaves the LP's own limit. A node whose LP stops on the cap
    /// is dropped unexplored, and the result then reports it (#283): its
    /// bound enters best_bound and the status is not Optimal unless the gap
    /// closes. Mainly for tests that need a node LP without a verdict.
    void setNodeLpIterationLimit(Int limit) { node_lp_iter_limit_ = limit; }
    /// How far the search leans on strong branching, estimates and restarts.
    void setSearchProfile(SearchProfile profile) { search_profile_ = profile; }
    [[nodiscard]] SearchProfile getSearchProfile() const { return search_profile_; }
    /// The profile mipx-solve and Python take when none is given: Default on one
    /// search thread, else Aggressive. @p threads as given to setNumThreads().
    [[nodiscard]] static SearchProfile defaultSearchProfile(Int threads) {
        return searchThreads(threads) > 1 ? SearchProfile::Aggressive : SearchProfile::Default;
    }
    /// Pin the serial queue policy independently of the search profile.
    /// Pass nullopt for the profile schedule. DepthFirst is not a supported override.
    void setSerialNodePolicyOverride(std::optional<NodePolicy> policy);
    void setRestartsEnabled(bool enabled) { restarts_enabled_ = enabled; }
    /// Opt in to spacing enabled serial restart triggers. The minimum starts
    /// at the stagnation interval and doubles after each restart.
    void setGeometricRestartsEnabled(bool enabled) { geometric_restarts_enabled_ = enabled; }
    /// Prefer an incumbent-compatible queued path for the first selection after
    /// an actual serial restart. Off by default.
    void setIncumbentGuidedRestartsEnabled(bool enabled) {
        incumbent_guided_restarts_enabled_ = enabled;
    }
    /// Diversify close pseudocost decisions only after actual serial restarts.
    void setRestartBranchDiversificationEnabled(bool enabled) {
        restart_branch_diversification_enabled_ = enabled;
    }
    /// Limit optional serial restart preparation. Empty disables the allowance.
    /// Throws std::invalid_argument unless the supplied fraction is in [0, 1].
    void setRestartOverheadAllowance(std::optional<MipOverheadLimit> limit);
    const MipOverheadUsage& getRestartOverheadUsage() const { return restart_overhead_.usage; }
    const MipRestartOverheadStats& getRestartOverheadStats() const {
        return restart_overhead_stats_;
    }
    /// Opt in to exact-safe serial restarts on recent learned conflicts.
    /// Evidence decays by 0.995 per node, gains one per nonempty published
    /// conflict, and resets on any restart.
    /// Zero disables this trigger. Stable search and the queue-size floor still apply.
    void setConflictRestartThreshold(Int threshold) {
        conflict_restart_threshold_ = std::max<Int>(0, threshold);
    }
    void setRestartControls(Int stagnation_nodes, Int keep_nodes) {
        restart_stagnation_nodes_ = std::max<Int>(8, stagnation_nodes);
        restart_keep_nodes_ = std::max<Int>(2, keep_nodes);
    }
    /// Configure the serial plunge (dive) phase.
    /// @param max_depth      Maximum number of consecutive dives after a branch.
    ///                       0 disables plunging entirely (the default).
    /// @param bound_quotient Relative bound-degradation quotient: a dive is
    ///                       declined when the child LP bound exceeds the
    ///                       queue's best bound by more than
    ///                       bound_quotient * max(1, |best bound|).
    void setPlungeControls(Int max_depth, Real bound_quotient) {
        plunge_max_depth_ = std::max<Int>(0, max_depth);
        plunge_bound_quotient_ = std::max<Real>(0.0, bound_quotient);
    }
    [[nodiscard]] Int getPlungeMaxDepth() const { return plunge_max_depth_; }
    [[nodiscard]] Real getPlungeBoundQuotient() const { return plunge_bound_quotient_; }
    /// Measure a dive's loss of bound against the gap instead of the objective's
    /// size: once there is an incumbent, a dive is declined when the child LP
    /// bound lies further above the queue's best bound than quotient times the
    /// way from there to the bound that prunes a node. Without an incumbent, or
    /// with nullopt (the default), setPlungeControls' quotient applies.
    void setPlungeGapQuotient(std::optional<Real> quotient) { plunge_gap_quotient_ = quotient; }
    [[nodiscard]] std::optional<Real> getPlungeGapQuotient() const { return plunge_gap_quotient_; }
    /// Serial search only: after a best-bound node, at least one of the next
    /// `picks` picks from the queue takes the best-bound node again, whatever the
    /// policy, so that the bound keeps moving. Nodes dived into are not picks.
    /// The node an incumbent-guided restart picks goes first, and a best-bound
    /// pick that is due then follows it. 0 (the default) disables it. HiGHS uses
    /// 10 (HighsMipSolver.cpp, prepareNodes).
    void setBestBoundInterval(Int picks) { best_bound_interval_ = std::max<Int>(0, picks); }
    [[nodiscard]] Int getBestBoundInterval() const { return best_bound_interval_; }
    /// Search the serial tree depth first while there is no incumbent. A dive
    /// starts at the node the queue's policy picks and follows one child after
    /// every branch, with no depth or bound limit. At a dead end it goes on with
    /// its deepest open node, until it has processed max_nodes nodes; then its
    /// open nodes are left to the queue. This is HiGHS's plunge
    /// (HighsMipSolver.cpp, HighsSearch::backtrackPlunge). Once there is an
    /// incumbent, setPlungeControls applies as usual. 0 disables it; the default
    /// is HiGHS's 100.
    void setIncumbentDive(Int max_nodes) { incumbent_dive_nodes_ = std::max<Int>(0, max_nodes); }
    [[nodiscard]] Int getIncumbentDive() const { return incumbent_dive_nodes_; }
    /// Check child bounds for a row propagation contradiction before solving the LP.
    void setPreLpPropagationEnabled(bool enabled) { pre_lp_propagation_enabled_ = enabled; }
    /// Keep the integer column bounds that row propagation finds before a
    /// node's LP, at every node below the root: the LP, the node's cuts and its
    /// branching use them. Those of continuous columns only prune. Off by default.
    void setPreLpPropagationBoundsEnabled(bool enabled) {
        pre_lp_propagation_bounds_enabled_ = enabled;
    }
    void setTreePresolveEnabled(bool enabled) { tree_presolve_enabled_ = enabled; }
    /// Allow in-tree presolve in deterministic TBB batches when tree presolve is enabled.
    void setDeterministicTreePresolve(bool enabled) { deterministic_tree_presolve_ = enabled; }
    /// Learn and reuse conflicts in deterministic TBB batches when conflicts
    /// are enabled (#787): path no-goods, bound conflicts and their node-entry
    /// propagation. A batch reads the pool as it found it, and its tasks'
    /// clauses are published in task order after it. Opportunistic workers
    /// (#788) read a published snapshot of the pool and publish what they
    /// learn when their node ends, visible to the others' next nodes. Off by
    /// default.
    void setParallelConflicts(bool enabled) { parallel_conflicts_ = enabled; }
    void setTreePresolveAutoTuning(bool enabled) {
        tree_presolve_auto_tuning_enabled_ = enabled;
        if (loaded_) {
            refreshTreePresolveProfile();
        }
    }
    void setTreeCutsEnabled(bool enabled) { tree_cuts_enabled_ = enabled; }
    [[nodiscard]] bool getTreeCutsEnabled() const { return tree_cuts_enabled_; }
    /// When tree cuts are enabled, propagate them in serial, on deterministic
    /// worker LPs, and on opportunistic workers with the tree cut pool on.
    void setTreeCutPropagationEnabled(bool enabled) { tree_cut_propagation_enabled_ = enabled; }
    [[nodiscard]] bool getTreeCutPropagationEnabled() const {
        return tree_cut_propagation_enabled_;
    }
    /// When tree cuts are enabled, let TBB tree workers share the global
    /// tree cuts they find. A node proposes each cut that passes the serial
    /// tree's promotion test, and the pool admits proposals through a
    /// parallelism filter and a size cap. Deterministic mode (#796) admits
    /// a batch's proposals in task order, and every worker appends the
    /// admitted rows to its LP before the next batch. Opportunistic mode
    /// (#797) admits a node's proposals under a lock when the node ends, and
    /// a worker appends the rows admitted since its last sync when it takes
    /// a node. A proposed cut is not kept as a local cut: one the pool
    /// rejects (too parallel to a pooled row, or the pool full) is lost to
    /// the proposing node's subtree, as strength, never validity. Off by
    /// default.
    void setParallelTreeCuts(bool enabled) { parallel_tree_cuts_ = enabled; }
    /// Start every TBB tree worker's LP from the root LP: the model's rows,
    /// then the root cuts, with the root basis, as the serial tree does
    /// (#807). Off by default: the workers hold the model's rows only, so the
    /// parallel tree searches from a weaker bound than the root's cuts
    /// reached, and after root cuts its first nodes start cold. No effect on
    /// the serial tree.
    void setParallelRootCuts(bool enabled) { parallel_root_cuts_ = enabled; }
    /// Parallel strong branching (#791): a node's strong-branch probes run
    /// across threads that would otherwise idle (#798's planned probes),
    /// with the probe budget raised to up to kMaxProbeBudgetFactor times the
    /// node's. A deterministic batch with fewer nodes than threads shares the
    /// spare threads among its tasks by task index; a full batch probes
    /// serially. An opportunistic worker probes with the workers waiting for
    /// a node. Needs TBB and more than one thread. Off by default.
    void setParallelStrongBranching(bool enabled) { parallel_strong_branching_ = enabled; }
    static constexpr Int kMaxProbeBudgetFactor = 4;
    /// Portfolio tree search (#800): after the root, split the parallel
    /// tree's threads into `arms` arms, each a full tree search over the
    /// root's frontier with its own queue, node policy and branching
    /// tie-break (see portfolioArmPolicy). The arms share the incumbent, the
    /// conflict pool (#788) and the tree cut pool (#797, #796) when those
    /// are on, and the node and time limits. In opportunistic mode they race:
    /// the first arm to exhaust its tree, or close the gap, proves the result
    /// and stops the others. In deterministic mode (#801) they advance in
    /// lockstep batches and share only at a batch's boundary, in arm order,
    /// where the first arm in arm order that proved the result wins, so a
    /// run repeats at a fixed thread count, given what the deterministic
    /// tree itself needs to (setDeterministicBatchBranching, which keeps
    /// strong-branching probes' pseudocost updates to the boundary too).
    /// Needs TBB and at least two threads; at most one arm per thread. 0 or
    /// 1 is off, the default.
    void setPortfolioArms(Int arms) { portfolio_arms_ = arms; }
    /// Concurrent root heuristics (#793): with more than one thread the root
    /// heuristics after rounding run side by side in two phases, each LP
    /// heuristic on its own copy of the root LP, the second phase's
    /// neighbourhoods (RINS, local branching, crossover, proximity) from the
    /// incumbent the first left. Solutions are committed in a fixed order, so
    /// the result does not depend on the threads' timing. Off by default.
    void setConcurrentRootHeuristics(bool enabled) { concurrent_root_heuristics_ = enabled; }
    [[nodiscard]] bool concurrentRootHeuristics() const { return concurrent_root_heuristics_; }
    [[nodiscard]] Int portfolioArms() const { return portfolio_arms_; }
    /// Arm `arm`'s node policy: arm 0 keeps the tree's own, then
    /// depth-biased, best-estimate and best-first in turn.
    [[nodiscard]] static NodePolicy portfolioArmPolicy(Int arm, NodePolicy base);
    /// Objective propagation (#117): propagate c^T x <= incumbent as a row in
    /// node propagation, and re-propagate the root domain against it whenever
    /// a new incumbent lowers the cutoff. On by default at every thread count
    /// (#233 with one thread, #770 with four).
    void setObjectivePropagationEnabled(bool enabled) { objective_propagation_enabled_ = enabled; }
    [[nodiscard]] bool getObjectivePropagationEnabled() const {
        return objective_propagation_enabled_;
    }
    /// Objective integrality (#261, #999): after presolve, and again before the
    /// tree search, detect whether a best solution's objective lies on a
    /// lattice offset + k s (see ObjectiveLattice), columns implied integer
    /// included. If so prune nodes, cut off in objective propagation, fix by
    /// reduced costs and stop at the root at the last lattice point below the
    /// incumbent (plus a margin) instead of at incumbent - 1e-6. The bound the
    /// result, the log and the gap limit use is rounded up to the lattice too
    /// (#1008). On by default, as measured with one thread (#999), but off in
    /// the sub-MIPs.
    void setObjectiveIntegralityEnabled(bool enabled) { objective_integrality_enabled_ = enabled; }
    [[nodiscard]] bool getObjectiveIntegralityEnabled() const {
        return objective_integrality_enabled_;
    }
    /// The lattice the last solve detected; undetected when the option is off
    /// or the objective is not integral. It describes the solver's
    /// internal model, not the one loaded: the presolved minimization (a
    /// maximization negated). The root's fixings are folded into the offset,
    /// unless the solve ended at the root or they hid the lattice.
    [[nodiscard]] const ObjectiveLattice& getObjectiveLattice() const { return objective_lattice_; }
    /// Called with every solution submitted as an incumbent (from a
    /// heuristic, an integral node LP or the root), whether or not it improves
    /// on the pool's best, and with the solution presolve finds when it
    /// removes every column, or after a root restart every integer one;
    /// postsolved to the loaded model's columns, with the name of its source. Each reported point
    /// holds the model as loaded to the incumbent gate: a point that fails it is reported repaired
    /// with its integers fixed, or not at all (#245). For validity audits.
    using IncumbentObserver =
        std::function<void(const std::vector<Real>& x, const std::string& source)>;
    void setIncumbentObserver(IncumbentObserver observer) {
        incumbent_observer_ = std::move(observer);
    }
    /// Observe committed branches in a one-thread solve. Delivery and omission
    /// counters reset at each solve. A zero cap counts events without delivery.
    using SerialBranchObserver = std::function<void(const SerialBranchEvent&)>;
    void setSerialBranchObserver(SerialBranchObserver observer, std::uint64_t max_events) {
        serial_branch_observer_ = std::move(observer);
        serial_branch_max_events_ = max_events;
    }
    [[nodiscard]] std::uint64_t getSerialBranchEventsOmitted() const {
        return serial_branch_events_omitted_;
    }
    /// Tighten separated cuts' coefficients against the global bounds before
    /// they are scored and pooled (SeparatorManager::setStrengthenCuts).
    /// "Global" includes root reduced-cost fixings, which hold relative to the
    /// incumbent, as they do for everything else that reads problem_.
    void setCutStrengthening(bool enabled) { cut_strengthening_ = enabled; }
    [[nodiscard]] bool getCutStrengthening() const { return cut_strengthening_; }
    /// Treat continuous columns that an equation over integer columns makes
    /// whole as integer in the cuts, at the root and in the tree. They
    /// stay continuous in the rest of the search. Sub-MIPs leave it off.
    void setImpliedIntegerCuts(bool enabled) { implied_integer_cuts_ = enabled; }
    [[nodiscard]] bool getImpliedIntegerCuts() const { return implied_integer_cuts_; }
    /// Round the bounds of the same columns inward, in the tree's propagation
    /// and in reduced-cost fixing. Sub-MIPs leave it off.
    void setImpliedIntegerBounds(bool enabled) { implied_integer_bounds_ = enabled; }
    [[nodiscard]] bool getImpliedIntegerBounds() const { return implied_integer_bounds_; }
    /// Branch on the same columns too, at nodes where an integer column is
    /// fractional. Which points count as solutions stays the same. Sub-MIPs
    /// leave it off.
    void setImpliedIntegerBranching(bool enabled) { implied_integer_branching_ = enabled; }
    [[nodiscard]] bool getImpliedIntegerBranching() const { return implied_integer_branching_; }
    void setTreePresolveControls(Int max_depth, Int min_frac, Int depth_frequency) {
        tree_presolve_max_depth_ = std::max<Int>(1, max_depth);
        tree_presolve_min_frac_ = std::max<Int>(1, min_frac);
        tree_presolve_depth_frequency_ = std::max<Int>(1, depth_frequency);
    }
    const MipLpStats& getLpStats() const { return lp_stats_; }
    const MipCutStats& getCutStats() const { return cut_stats_; }
    /// Per-family separation statistics accumulated by the last root cut loop.
    /// Empty until `solve()` has run a root cutting-plane pass.
    [[nodiscard]] const CutSeparationStats& getRootCutFamilyStats() const {
        return root_cut_family_stats_;
    }
    const MipConflictStats& getConflictStats() const { return conflict_stats_; }
    const MipPreRootStats& getPreRootStats() const { return pre_root_stats_; }
    [[nodiscard]] bool hasLpLightCapability() const;
    const MipSearchStats& getSearchStats() const { return search_stats_; }
    /// Work counters include all serial tree attempts in the last solve. A
    /// policy is reported once the overridden tree selects or prunes a node.
    const MipSerialNodePolicyStats& getSerialNodePolicyStats() const {
        return serial_node_policy_stats_;
    }
    /// Indexed by loaded-model column (after feature linearization, before presolve).
    /// Empty when no serial tree was entered or measurement was disabled.
    const std::vector<MipBranchInferenceStats>& getBranchInferenceStats() const {
        return branch_inference_stats_;
    }
    /// Indexed by original model column. Empty when no eligible tree was tracked.
    const std::vector<MipBranchSubtreeStats>& getBranchSubtreeHistory() const {
        return branch_subtree_history_;
    }
    /// Coverage from the last solve attempt.
    const BranchInferenceCoverageStats& getBranchInferenceCoverageStats() const {
        return branch_inference_coverage_stats_;
    }
    /// Last serial solve attempt, indexed by original column before presolve.
    const std::vector<MipBranchCutoffStats>& getBranchCutoffStats() const {
        return branch_cutoff_stats_;
    }
    const BranchCutoffComparisonStats& getBranchCutoffComparisonStats() const {
        return branch_cutoff_comparison_stats_;
    }

    const BranchDualDegeneracyStats& getBranchDualDegeneracyStats() const {
        return branch_dual_degeneracy_stats_;
    }
    const MipTreePresolveStats& getTreePresolveStats() const { return tree_presolve_stats_; }
    const RcFixingStats& getRcFixingStats() const { return rc_fixing_stats_; }
    [[nodiscard]] ObjPropStats getObjPropStats() const {
        ObjPropStats out;
        out.node_tightenings = obj_prop_node_tightenings_.load(std::memory_order_relaxed);
        out.node_infeasible = obj_prop_node_infeasible_.load(std::memory_order_relaxed);
        out.repropagations = obj_prop_repropagations_.load(std::memory_order_relaxed);
        out.global_tightenings = objective_cutoff_bounds_.numTightenings();
        return out;
    }
    [[nodiscard]] bool isTreePresolveAutoTuningEnabled() const {
        return tree_presolve_auto_tuning_enabled_;
    }
    [[nodiscard]] bool isTreePresolveBinaryLiteProfileActive() const {
        return tree_presolve_binary_lite_profile_active_;
    }
    const MipSymmetryStats& getSymmetryStats() const { return symmetry_stats_; }
    const MipExactRefinementStats& getExactRefinementStats() const {
        return exact_refinement_stats_;
    }
    const BranchingTelemetry& getBranchingStats() const { return branching_stats_; }
    /// The branching rule, with what it learned in the last solve. Its columns
    /// are those of the problem after presolve.
    const ReliabilityBranching& getBranchingRule() const { return branching_rule_; }
    /// Probe the root LP's fractional binaries under the incumbent's cutoff
    /// before the tree, and re-solve the root LP with what that fixes (#763).
    /// A pass that fixes no column leaves the root's bounds and LP as they
    /// were (#772). On by default (#772's held-out check).
    void setCutoffProbing(bool enabled) { cutoff_probing_enabled_ = enabled; }
    [[nodiscard]] bool getCutoffProbing() const { return cutoff_probing_enabled_; }
    /// Stop it once its work (CutoffProbingStats::work) reaches this; 0 = no limit.
    void setCutoffProbingWorkLimit(std::uint64_t work) { cutoff_probing_work_limit_ = work; }
    [[nodiscard]] std::uint64_t getCutoffProbingWorkLimit() const {
        return cutoff_probing_work_limit_;
    }
    /// Presolve the reduced model again and restart on it when the root's
    /// global fixings settle at least 2.5% of the integer columns (#764).
    /// On by default. It needs presolve, and is skipped with native SOS and
    /// with the branch observers and statistics kept per loaded column. After
    /// a restart the result's nodes, LP iterations, work and time are totals,
    /// and the other statistics are those of the last run.
    void setRootRestart(bool enabled) { root_restart_enabled_ = enabled; }
    [[nodiscard]] bool getRootRestart() const { return root_restart_enabled_; }
    const MipRootRestartStats& getRootRestartStats() const { return root_restart_stats_; }
    /// After a restarted root's own cut loop, add the cuts that were in the LP of
    /// the root before it and that the new LP's point violates, carried through
    /// the presolve in between (#958). They stay cuts: presolve does not see
    /// them, and they can leave the LP again. On by default.
    void setRestartCuts(bool enabled) { restart_cuts_enabled_ = enabled; }
    [[nodiscard]] bool getRestartCuts() const { return restart_cuts_enabled_; }
    /// With an incumbent or a cutoff at hand after the root LP, fix by reduced
    /// costs and by one pass of cutoff probing (where that is on) before the
    /// root cut loop, and restart at once if 10% of the integer columns are
    /// fixed, as HiGHS does (#918). With fewer the root goes on as if it had not
    /// run, but for the probing's work, which counts towards its limit. Needs
    /// what setRootRestart() needs, and no exact refinement. Off by default.
    void setEarlyRootRestart(bool enabled) { early_root_restart_enabled_ = enabled; }
    /// Once the root heuristics are done and there is an incumbent, fix by
    /// reduced costs and cutoff probing (where that is on) before the root
    /// sub-MIPs too, not only after them (#956). Off by default.
    void setRootFixingAfterHeuristics(bool enabled) { root_fixing_after_heuristics_ = enabled; }
    /// Take root cuts that went slack out of the LP, during the cut loop and
    /// after it, and add them again at the tree nodes that violate them
    /// (#766). One thread only: parallel workers share node bases.
    void setRootCutRemoval(bool enabled) { root_cut_removal_enabled_ = enabled; }
    [[nodiscard]] bool getRootCutRemoval() const { return root_cut_removal_enabled_; }
    /// Perturb the costs at the warm start of the root cut loop's LP solves
    /// (DualSimplexOptions::warm_cost_perturbation, #988). The root LP and the
    /// tree's LPs stay as their own options have them. Off by default.
    void setRootCutCostPerturbation(bool enabled) { root_cut_cost_perturbation_ = enabled; }
    [[nodiscard]] bool getRootCutCostPerturbation() const { return root_cut_cost_perturbation_; }
    /// Perturb the costs in the root cut loop's LP solves only after a run of
    /// zero dual steps (DualSimplexOptions::enable_stall_cost_perturbation and
    /// its 8-step threshold, #991). Re-solves that do not stall take the path
    /// they take without it: switching the option at the loop's ends keeps the
    /// pricing weights unless retain_dse_weights is on with Devex pricing
    /// (DualSimplexSolver::setOptions), and mip() has it off. The root
    /// LP and the tree's LPs stay as their own options have them. Off by
    /// default.
    void setRootCutStallCostPerturbation(bool enabled) {
        root_cut_stall_cost_perturbation_ = enabled;
    }
    [[nodiscard]] bool getRootCutStallCostPerturbation() const {
        return root_cut_stall_cost_perturbation_;
    }
    /// At tree nodes taken from the queue, separate path cuts from the global
    /// column bounds, which hold in the whole tree, and add the violated ones
    /// to the LP (#946). One that goes unused in 10 node LPs in a row leaves it
    /// again, unless the next node's basis needs it (#952). Stops after adding
    /// as many cuts as the model has rows, and pauses while its work is over a
    /// budget held against the node LPs'. One thread only, with cuts on and without
    /// setTreeCutsEnabled() and setReconvergenceCutsEnabled(), whose rows would
    /// stand in the way. On by default; a sub-MIP runs without them.
    void setNodeCuts(bool enabled) { node_cuts_enabled_ = enabled; }
    [[nodiscard]] bool getNodeCuts() const { return node_cuts_enabled_; }
    /// With setNodeCuts(), separate tableau cuts too, as HiGHS does at nodes
    /// (#953), under the same limits. On by default.
    void setNodeTableauCuts(bool enabled) { node_tableau_cuts_enabled_ = enabled; }
    [[nodiscard]] bool getNodeTableauCuts() const { return node_tableau_cuts_enabled_; }
    /// Called with each cut that setNodeCuts() pools, over the columns of the
    /// model the tree works on: presolved, and after any root restart.
    void setNodeCutObserver(std::function<void(const Cut&)> observer) {
        node_cut_observer_ = std::move(observer);
    }
    void setProbingEnabled(bool enabled) { probing_enabled_ = enabled; }
    void setProbingMaxRounds(Int rounds) { probing_max_rounds_ = std::max<Int>(1, rounds); }
    [[nodiscard]] Int getProbingMaxRounds() const { return probing_max_rounds_; }
    void setProbingTimeLimit(double seconds) { probing_time_limit_ = std::max(0.1, seconds); }
    [[nodiscard]] double getProbingTimeLimit() const { return probing_time_limit_; }
    void setProbingMaxProbesPerRound(Int probes) {
        probing_max_probes_per_round_ = std::max<Int>(1, probes);
    }
    [[nodiscard]] Int getProbingMaxProbesPerRound() const { return probing_max_probes_per_round_; }
    /// Stop root probing once its work (ProbingStats::work) reaches this; 0 = no limit.
    void setProbingWorkLimit(std::uint64_t work) { probing_work_limit_ = work; }
    [[nodiscard]] std::uint64_t getProbingWorkLimit() const { return probing_work_limit_; }
    /// Keep the binary implications root probing learns, for propagation,
    /// branching and heuristics in the tree, when it also found a fixing;
    /// without one they are dropped (#762). Its fixings apply either way.
    void setProbingImplications(bool enabled) { probing_implications_ = enabled; }
    [[nodiscard]] bool getProbingImplications() const { return probing_implications_; }
    /// Hand the variable bounds root probing learns to the cut separators.
    /// Off by default: they weakened the root cuts on #762's panel.
    void setProbingVariableBounds(bool enabled) { probing_variable_bounds_ = enabled; }
    [[nodiscard]] bool getProbingVariableBounds() const { return probing_variable_bounds_; }
    /// Replace the legacy root probing pass with one bounded, checked pass.
    void setSystematicProbingEnabled(bool enabled) { systematic_probing_enabled_ = enabled; }
    void setSystematicProbingMaxPairs(Int pairs) {
        systematic_probing_max_pairs_ = std::max<Int>(1, pairs);
    }
    [[nodiscard]] Int getSystematicProbingMaxPairs() const { return systematic_probing_max_pairs_; }
    void setSystematicProbingRowsPerBranch(Int rows) {
        systematic_probing_rows_per_branch_ = std::max<Int>(1, rows);
    }
    [[nodiscard]] Int getSystematicProbingRowsPerBranch() const {
        return systematic_probing_rows_per_branch_;
    }
    const MipProbingStats& getProbingStats() const { return probing_stats_; }

    /// Search a separate propagation-only tree over transformed binary columns.
    void setRootRapidLearningEnabled(bool enabled) { root_rapid_learning_enabled_ = enabled; }
    void setRootRapidLearningMaxNodes(Int nodes) {
        root_rapid_learning_max_nodes_ = std::max<Int>(0, nodes);
    }
    [[nodiscard]] Int getRootRapidLearningMaxNodes() const {
        return root_rapid_learning_max_nodes_;
    }
    void setRootRapidLearningRowBudget(Int rows) {
        root_rapid_learning_row_budget_ = std::max<Int>(0, rows);
    }
    [[nodiscard]] Int getRootRapidLearningRowBudget() const {
        return root_rapid_learning_row_budget_;
    }
    const MipRapidLearningStats& getRapidLearningStats() const { return rapid_learning_stats_; }
    const MipCutoffProbingStats& getCutoffProbingStats() const { return cutoff_probing_stats_; }
    /// The last root's RENS and root reduced-cost heuristic.
    const MipRootSubMipStats& getSubMipRensStats() const { return submip_rens_stats_; }
    const MipRootSubMipStats& getRootReducedCostStats() const { return root_reduced_cost_stats_; }
    /// Summed over the RINS sub-MIPs of this solve's own tree; fixing_rate is
    /// the last one's.
    const MipRootSubMipStats& getSubMipRinsStats() const { return submip_rins_stats_; }
    /// What RINS's LP iteration limit read as the serial tree ended; the
    /// defaults when RINS was off or there was no tree.
    const TreeHeuristicEffort& getSubMipRinsEffort() const { return submip_rins_effort_; }
    /// The setRootSubMipLevel of the deepest root sub-MIP solved, 0 for none.
    Int getDeepestRootSubMipLevel() const { return root_submip_history_.deepest_level; }
    /// In a solve nested in a root sub-MIP (setRootSubMipLevel), the nodes of
    /// its own sub-MIPs that its node limit counts: each one's, with those
    /// nested in it, scaled by its unfixed share, at least 1. Else 0.
    Int getNestedSubMipNodes() const { return root_submip_history_.nodes; }
    /// Share an allowance across systematic probing, rapid learning and LP look-ahead.
    /// Empty disables the allowance.
    /// Throws std::invalid_argument unless the supplied fraction is in [0, 1].
    void setRootLearningAllowance(std::optional<MipOverheadLimit> limit);
    const MipOverheadUsage& getRootLearningUsage() const { return root_learning_overhead_.usage; }
    void setRootLpLookaheadEnabled(bool enabled) { root_lp_lookahead_enabled_ = enabled; }
    void setRootLpLookaheadDepth(Int depth) { root_lp_lookahead_depth_ = std::clamp(depth, 2, 3); }
    [[nodiscard]] Int getRootLpLookaheadDepth() const { return root_lp_lookahead_depth_; }
    void setRootLpLookaheadWork(Int work) { root_lp_lookahead_work_ = std::max<Int>(0, work); }
    [[nodiscard]] Int getRootLpLookaheadWork() const { return root_lp_lookahead_work_; }
    const MipRootLpLookaheadStats& getRootLpLookaheadStats() const {
        return root_lp_lookahead_stats_;
    }
    /// Enable the root conflict graph / clique table. When on, cliques drive
    /// node domain propagation and maximal-clique separation at the root.
    /// On by default at every thread count (#182 with one thread, #770 with
    /// four). A thin call: at four threads, -0.21 gap points pooled over the
    /// 18 instances it builds on, 6 better and 6 worse, and both held-out
    /// sets slightly worse; roll3000's gain carries it.
    void setCliqueTableEnabled(bool enabled) { clique_table_enabled_ = enabled; }
    /// Skip building the conflict graph / clique table above this many
    /// binary columns. The build has limits of its own on memory and work
    /// (CliqueTable), so the default, 100 million, leaves out no usual model;
    /// a sub-MIP that builds the table takes 2000. Without
    /// setNodeCliquePropagation() lower it, to 2000 say: each propagation of a
    /// sub-MIP dive then reads the whole table.
    void setCliqueMaxBinaries(Int value) { clique_max_binaries_ = std::max<Int>(0, value); }
    [[nodiscard]] Int getCliqueMaxBinaries() const { return clique_max_binaries_; }
    [[nodiscard]] bool isCliqueTableEnabled() const { return clique_table_enabled_; }
    /// Propagate the clique table at every node before its LP, from the columns
    /// that the node fixes. On by default; a sub-MIP runs without it.
    void setNodeCliquePropagation(bool enabled) { node_clique_propagation_ = enabled; }
    [[nodiscard]] bool getNodeCliquePropagation() const { return node_clique_propagation_; }
    /// Add to the clique table the cliques presolve found by probing, and
    /// those of clique cuts with complemented columns. Off by default.
    void setCliqueTableProbing(bool enabled) { clique_table_probing_ = enabled; }
    [[nodiscard]] bool getCliqueTableProbing() const { return clique_table_probing_; }
    /// Clique stats, with the node-attachment counter folded in from the
    /// atomic the tree threads increment.
    [[nodiscard]] MipCliqueStats getCliqueStats() const {
        MipCliqueStats out = clique_stats_;
        out.node_attachments = clique_node_attachments_.load(std::memory_order_relaxed);
        out.node_tightenings = clique_node_tightenings_.load(std::memory_order_relaxed);
        return out;
    }
    const CliqueTable& getCliqueTable() const { return clique_table_; }
    const ImplicationGraph& getImplicationGraph() const { return implication_graph_; }
    const VariableBoundStore& getVariableBoundStore() const { return vb_store_; }

private:
    friend struct test::MipSolverRestartAccess;
    friend struct test::MipSolverCutoffProbingAccess;
    friend struct test::MipSolverConflictAccess;

    void refreshTreePresolveProfile();
    [[nodiscard]] MipTreePresolveStats treePresolveStatsSnapshot() const;
    void mergeTreePresolveStatsDelta(const MipTreePresolveStats& delta);
    /// Merge a node-local reduced-cost fixing delta into the solver totals.
    /// Node workers accumulate into a stack-local RcFixingStats and flush once
    /// per node, so the hot path stays lock-free.
    void mergeRcFixingStatsDelta(const RcFixingStats& delta);

    struct NodeWorkStats {
        double bound_apply_seconds = 0.0;
        double basis_set_seconds = 0.0;
        double lp_solve_seconds = 0.0;
        Int nodes_solved = 0;
        Int warm_starts = 0;
        Int cold_starts = 0;
        Int pre_lp_propagation_calls = 0;
        Int pre_lp_propagation_pruned = 0;
        Int pre_lp_propagation_fixings = 0;
        Int node_lp_iterations = 0;
        Int node_lp_cutoffs = 0;
        Int probe_closed_children = 0;
        Int sides_refuted_by_propagation = 0;
        Int sides_refuted_by_lp = 0;
        Int sides_refuted_by_cutoff = 0;
        Int implied_integer_branchings = 0;
        Int inherited_bound_nodes = 0;
        std::int64_t inherited_bound_columns = 0;
        std::uint64_t probing_implication_fixings = 0;
        std::uint64_t probing_implication_cutoffs = 0;
        std::uint64_t clique_fixings = 0;
        std::uint64_t clique_cutoffs = 0;
        std::uint64_t clique_cutoffs_explained = 0;
        std::uint64_t clique_literals_read = 0;
        Sos2PropagationStats sos2_propagation;
        MipCutStats cuts;
    };

    void mergeNodeWorkStats(const NodeWorkStats& stats);
    /// Add to the search's LP iterations, without probes and heuristics, that
    /// bound strong branching (setStrongBranchLpBudgetEnabled).
    void countProbeBudgetIterations(Int iterations);
    bool applyProbingImplications(DualSimplexSolver& lp, std::vector<Real>& lower,
                                  std::vector<Real>& upper, std::vector<Index>& touched,
                                  NodeWorkStats& stats) const;

    struct NodeScratch {
        /// Threads for this node's strong-branch probes (#799); 0 probes
        /// serially on the node's LP, and a negative count leaves the
        /// branching rule's own. Set by the tree before each node when
        /// parallel strong branching is on.
        Int strong_branch_probe_threads = -1;
        std::vector<Int> var_epoch;
        std::vector<Index> var_pos;
        Int current_epoch = 1;
        std::vector<Index> vars;
        std::vector<Real> node_lb;
        std::vector<Real> node_ub;
        std::vector<Index> row_starts;
        std::vector<Index> row_col_indices;
        std::vector<Real> row_values;
        std::vector<Real> row_lower;
        std::vector<Real> row_upper;
        std::vector<Cut> kept_cuts;
        std::vector<Index> rc_tightened;
        /// The node's bounds from the branchings, the global records and what it
        /// inherited, kept only when children inherit what is found beyond them.
        std::vector<Real> entry_lower;
        std::vector<Real> entry_upper;
        /// The bounds learned clauses and cliques set at this node, for
        /// conflict analysis.
        ClauseBoundTrail clause_trail;
        CliquePropagation cliques;
        OrbitalFixingPropagator::Scratch orbital_fixing;
        OrbitopalFixingPropagator::Scratch orbitopal_fixing;
        std::unique_ptr<DomainPropagator> pre_lp_propagator;
        std::vector<Index> pre_lp_columns;
        /// Propagates the sides of strong-branch probes (#921), without reasons.
        std::unique_ptr<DomainPropagator> probe_propagator;
        std::vector<MipBranchInferenceStats>* branch_inference = nullptr;
        std::span<MipBranchInferenceStats> branch_inference_history;
        std::span<MipBranchCutoffStats> branch_cutoff_history;
        BranchDualDegeneracyStats* branch_dual_degeneracy = nullptr;
        bool subtree_proof_qualified = true;
        Int tree_branch_lookahead_probe_cap = 0;
        Int restart_index = 0;
        std::span<const Index> branch_history_col_mapping;
        std::vector<std::pair<Real, Real>> propagation_input_bounds;
        /// The serial tree's global rows, which its promoted cuts extend.
        LpProblem* conflict_global_rows = nullptr;
        /// The global rows a node's LP proofs read: conflict_global_rows in the
        /// serial tree; for a parallel worker, whose LP holds the model's rows
        /// (with parallel_root_cuts_ the root cuts too) and its local ones, a read-only copy
        /// shared by all (#789).
        /// With the tree cut pool the copy also holds the pool's rows the
        /// worker's LP holds: shared in deterministic mode, where all workers
        /// sync together (#796), and the worker's own in opportunistic mode
        /// (#797).
        const LpProblem* conflict_proof_rows = nullptr;
        /// A tree worker's proposals to the shared tree cut pool (#796,
        /// #797). A proposed cut stays a row of this node's LP only; it
        /// reaches later nodes through the pool. Null off the pool.
        std::vector<Cut>* tree_cut_proposals = nullptr;
        const LpProblem* reconvergence_model = nullptr;
        CutPool reconvergence_pool;
        /// The root's removed cuts and the cuts made at nodes, or null when
        /// none are to be separated.
        SlackCutPool* slack_cuts = nullptr;
        /// Makes new cuts for slack_cuts, or null with setNodeCuts() off.
        NodeCutSeparator* node_cuts = nullptr;
        /// The rows that the cuts of slack_cuts are in the LP, with node_cuts
        /// alone: else they stay, and a node's basis covers the first rows.
        TreeRows* tree_rows = nullptr;
        /// This node came from the queue, not from a dive.
        bool from_queue = false;
        Real root_bound = -kInf;
        /// The portfolio arm whose worker owns this scratch (#800): arms past
        /// the first break branching ties by a seed of their own. 0 off the
        /// portfolio.
        Int portfolio_arm = 0;
        /// The lowest bound of a node this scratch's worker dropped without
        /// an LP verdict, which a portfolio arm's proof must cover (#800).
        Real dropped_bound = kInf;
    };

    /// The solve proper, on a minimization: solve() negates a maximization
    /// into one before calling it and converts the result back.
    MipResult solveMinimization(bool allow_subtree_history = true);
    MipResult confirmNativeSosUnbounded(MipResult relaxation);
    /// One solve of the minimization; solveMinimization() checks its answer.
    MipResult solveMinimizationOnce(bool allow_subtree_history = true);

    /// Run cutting plane rounds at the root node.
    bool runCuttingPlanes(DualSimplexSolver& lp, Int& total_lp_iters, double& total_work,
                          LpProblem* certificate_problem, Real cutoff, Real& incumbent,
                          std::vector<Real>& best_solution, SolutionPool& solution_pool,
                          SlackCutPool& slack_cuts, std::span<const SparseRow> restart_cuts);

    [[nodiscard]] bool rootCutRemovalActive() const {
        return root_cut_removal_enabled_ && num_threads_ <= 1;
    }

    [[nodiscard]] bool nodeCutsActive() const {
        return node_cuts_enabled_ && num_threads_ <= 1 && cuts_enabled_ && !tree_cuts_enabled_ &&
               cut_effort_mode_ != CutEffortMode::Off;
    }

    [[nodiscard]] bool objectivePropagationActive() const { return objective_propagation_enabled_; }

    /// Add the removed root cuts that a solved node's LP point violates to the
    /// LP as global rows, and re-solve, for as long as that pays (#766). With
    /// setNodeCuts() each round first makes new cuts for the same pool (#946).
    LpResult separateSlackCuts(DualSimplexSolver& lp, NodeScratch& scratch, LpResult node_result,
                               Real incumbent, std::span<const Real> lower,
                               std::span<const Real> upper, MipCutStats& stats, Int& iterations,
                               double& work);

    /// Serial branch-and-bound loop.
    void solveSerial(DualSimplexSolver& lp, NodeQueue& queue, Int& nodes_explored,
                     Int& total_lp_iters, double& total_work, SolutionPool& solution_pool,
                     Real& incumbent, std::vector<Real>& best_solution, Real root_bound,
                     const std::function<double()>& elapsed,
                     std::span<const Index> branch_history_col_mapping,
                     std::span<MipBranchInferenceStats> branch_inference_history = {},
                     LpProblem* conflict_global_rows = nullptr,
                     const LpProblem* reconvergence_model = nullptr,
                     std::span<const Real> root_primals = {}, SlackCutPool* slack_cuts = nullptr,
                     NodeCutSeparator* node_cuts = nullptr);

    /// Parallel branch-and-bound loop using TBB.
    void solveParallel(const DualSimplexSolver& root_lp, NodeQueue& queue, Int& nodes_explored,
                       Int& total_lp_iters, double& total_work, HeuristicRuntime& heuristic_runtime,
                       SolutionPool& solution_pool, Real& incumbent,
                       std::vector<Real>& best_solution, Real root_bound,
                       const std::function<double()>& elapsed,
                       const LpProblem* proof_rows = nullptr);

    // Check if all integer variables are integral in the given solution.
    bool isFeasibleMip(const std::vector<Real>& primals) const;
    bool isFeasibleLp(const std::vector<Real>& primals) const;
    // The gate every incumbent passes (#240), heuristic_detail::isFeasiblePoint.
    bool isAcceptableIncumbent(std::span<const Real> x) const;
    // An integral node LP point as an incumbent: the point itself when it
    // passes the gate, else the LP completion of its integer values when that
    // passes, else nothing. The completion's work is added to work_units.
    // The completion LP stops by `deadline` (#351), and its status goes to
    // `*completion_status` when given (Optimal when no LP was needed). Its
    // simplex iterations are added to `*lp_iterations` when given.
    std::optional<HeuristicSolution> integralNodeIncumbent(std::span<const Real> x, Real node_obj,
                                                           double& work_units, Deadline deadline,
                                                           Status* completion_status,
                                                           Int* lp_iterations = nullptr) const;
    /// integralNodeIncumbent() against `model`, the gate being
    /// heuristic_detail::isFeasiblePoint on it.
    std::optional<HeuristicSolution> completeIncumbent(const LpProblem& model,
                                                       std::span<const Real> x, Real node_obj,
                                                       double& work_units, Deadline deadline = {},
                                                       Status* completion_status = nullptr,
                                                       Int* lp_iterations = nullptr) const;
    /// solveMinimization()'s repair of a postsolved point that misses the
    /// model as loaded (#675). An LP's repair is a cold solve of the whole
    /// model and stops by `deadline`: `completion_status` is then TimeLimit,
    /// also when the deadline had passed before its LP started. A MIP's finishes
    /// an incumbent already found, after the tree used the time, and runs to
    /// its iteration cap (#351). Work and iterations are added to the totals.
    std::optional<HeuristicSolution> repairPostsolvedPoint(std::span<const Real> x, Real obj,
                                                           Deadline deadline, double& work_units,
                                                           Int& lp_iterations,
                                                           Status& completion_status) const;

    // Compute optimality gap.
    Real computeGap(Real incumbent, Real best_bound) const;

    /// bound, a lower bound on all the search has left, as the bound to report:
    /// up to the objective's next step, never past the incumbent (#1008), where
    /// nodes the incumbent prunes can be all that is queued. The lattice holds
    /// for a best solution of the whole model that is better than the
    /// incumbent, which can be a cutoff without a point, so the cap keeps the
    /// result true when there is none. Not for a single node, whose best
    /// solution can be off the lattice (ObjectiveLattice::roundUpBound), so
    /// only the reports and the gap limit use it: no node, cutoff or fixing.
    [[nodiscard]] Real reportedBound(Real bound, Real incumbent) const {
        return std::min(objective_lattice_.roundUpBound(bound), incumbent);
    }
    /// The gap limit's test on a bound of the search.
    [[nodiscard]] bool gapClosed(Real incumbent, Real bound) const {
        return incumbent < kInf &&
               computeGap(incumbent, reportedBound(bound, incumbent)) < gap_tol_;
    }

    // Log a progress line.
    /// True when diving into a child whose LP bound is child_bound would degrade
    /// the queue's best bound by more than the configured plunge quotient.
    [[nodiscard]] bool plungeBoundDegraded(Real child_bound, Real incumbent,
                                           const NodeQueue& queue) const;

    void logProgress(Int nodes, Int open, Int lp_iters, Real incumbent, Real best_bound,
                     double elapsed, bool new_incumbent = false, Int int_inf = -1) const;

    struct DeferredBranching {
        std::optional<TreePseudocostSample> tree_sample;
        /// The sample counts in MipConflictStats::clause_pseudocost_updates.
        bool tree_sample_under_clauses = false;
        BranchingTelemetry telemetry;
        std::vector<StrongBranchPseudocostSample> probe_samples;
        std::vector<BranchOutcomeSample> outcomes;  // BranchScoreMode::Hybrid.
    };

    struct DeferredTreePresolve {
        const MipTreePresolveStats& snapshot;
        MipTreePresolveStats& delta;
    };

    struct DeferredConflicts;
    struct ConflictSnapshot;
    struct ConflictClause;

    /// Process a single node. Returns true if children were created.
    ///
    /// With setTightenRefutedSidesEnabled this takes as many rounds as probes
    /// refute sides; `node` is then the last round's.
    ///
    /// The node's LP outcome is a pseudocost sample for the branching that
    /// created it. Deterministic batch tasks store the sample in
    /// deferred_branching for ordered application after the batch. With batch
    /// branching enabled, selection and estimates also read the stable shared
    /// rule, and probe samples are deferred alongside the tree sample.
    /// With deferred_tree_presolve, use the batch's gate snapshot and collect
    /// this task's presolve stats for the coordinator to apply in order.
    /// With deferred_conflicts, conflicts are on at any thread count: the
    /// node reads the pool as the batch found it, and what it learns, reuses
    /// and counts goes to the buffer for commitDeferredConflicts (#787).
    bool processNode(DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
                     std::vector<BnbNode>& children_out, Real& node_obj_out,
                     std::vector<Real>& node_primals_out, Int& node_iters_out,
                     double& node_work_out, std::vector<Real>& current_lower,
                     std::vector<Real>& current_upper, std::vector<Index>& touched_vars,
                     NodeScratch& node_scratch, NodeWorkStats& node_stats, Int& int_inf_out,
                     Int strong_branch_budget_override = -1,
                     DeferredBranching* deferred_branching = nullptr,
                     const DeferredTreePresolve* deferred_tree_presolve = nullptr,
                     DeferredConflicts* deferred_conflicts = nullptr);
    /// One evaluation of processNode's node, counted as a node only in the
    /// first round. With `tightened`, the first side a probe refutes ends the
    /// round: it returns false without children, and `tightened` is the node of
    /// the next round, the child that would have stayed alive. The bound it adds
    /// is a branching literal with a level of its own, so conflicts, LP proofs
    /// and cuts read it as a decision, never as valid for the whole tree.
    bool processNodeRound(DualSimplexSolver& lp, BnbNode& node, Real incumbent_snapshot,
                          std::vector<BnbNode>& children_out, Real& node_obj_out,
                          std::vector<Real>& node_primals_out, Int& node_iters_out,
                          double& node_work_out, std::vector<Real>& current_lower,
                          std::vector<Real>& current_upper, std::vector<Index>& touched_vars,
                          NodeScratch& node_scratch, NodeWorkStats& node_stats, Int& int_inf_out,
                          Int strong_branch_budget_override, DeferredBranching* deferred_branching,
                          const DeferredTreePresolve* deferred_tree_presolve,
                          DeferredConflicts* deferred_conflicts, bool first_round,
                          std::optional<BnbNode>* tightened);
    /// Re-solve from a cold basis a node LP that ended without a verdict;
    /// returns `first` unchanged when it has one (#283), or when the time
    /// limit stopped it: no time is left to retry in (#351).
    LpResult resolveNodeLpWithoutVerdict(DualSimplexSolver& lp, const LpResult& first,
                                         Int& node_iters_out, double& node_work_out);
    /// Record a node left unexplored for want of an LP verdict, with the
    /// higher of `objective`, a valid lower bound for its subtree, and the
    /// bound it inherited (#283); `status` is the LP's, and TimeLimit counts
    /// it as stopped by the limit (#351). The node's worker's scratch keeps
    /// its own lowest such bound too (#800).
    void recordNodeDroppedWithoutVerdict(const BnbNode& node, Real objective, Status status,
                                         NodeScratch& scratch);
    /// Age the pool and decay the scores as `steps` serial nodes would.
    void ageConflictPool(Int steps = 1);
    // Every conflict helper below that takes `deferred` leaves the pool, the
    // scores and conflict_stats_ alone when it is given and records into it
    // instead, for a deterministic batch task (#787).
    void learnConflictFromNode(const std::vector<BranchDecision>& bound_changes, bool lp_infeasible,
                               const DualSimplexSolver* lp = nullptr,
                               const LpProblem* global_rows = nullptr,
                               std::span<const Index> local_rows = {},
                               std::optional<BoundReasonScope> scope = std::nullopt,
                               DeferredConflicts* deferred = nullptr,
                               const ClauseBoundTrail* clause_trail = nullptr,
                               DeferredFixings* reasons = nullptr, Real cutoff = kInf,
                               bool after_fixing = false);
    /// The root box a conflict proof is rechecked against: the problem's
    /// bounds, tightened by those the incumbent cutoff implies, which every
    /// node LP runs under (#809). The scope is set when they tighten it.
    struct ConflictProofBox {
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::optional<BoundReasonScope> scope;
    };
    [[nodiscard]] ConflictProofBox conflictProofBox() const;
    /// Learn from a clique that the node's bounds contradict: the branchings it
    /// follows from, or false, learning nothing, if `trail` does not trace it to them.
    bool learnCliqueConflict(const std::vector<BranchDecision>& path,
                             const CliquePropagation::Conflict& conflict,
                             const ClauseBoundTrail& trail, std::optional<BoundReasonScope> scope,
                             DeferredConflicts* deferred);
    void findCliqueSeeds();
    void learnPropagationConflict(const std::vector<BranchDecision>& path,
                                  const DomainPropagator& dp, NodeScratch& scratch,
                                  std::optional<BoundReasonScope> fallback_scope,
                                  bool learn_nogood = true, DeferredConflicts* deferred = nullptr,
                                  DeferredFixings* fixings = nullptr);
    /// The trail of the fixings' propagator, once they have their reasons.
    static const BoundReasonTrail& explainFixings(DeferredFixings& fixings,
                                                  MipConflictStats& stats);
    bool learnLpConflictProof(const std::vector<BranchDecision>& path, const DualSimplexSolver& lp,
                              const LpProblem& global_rows, std::span<const Index> local_rows,
                              Real cutoff, Status status, DeferredConflicts* deferred = nullptr);
    /// Whether the budget of setConflictLpProofBudget leaves room for one more
    /// LP proof of this kind; counts it as tried, or as skipped.
    bool admitLpConflictProof(bool objective_proof, DeferredConflicts* deferred);
    /// Parallel tree workers learn and reuse conflicts: deterministic batches
    /// (#787) and opportunistic workers (#788).
    [[nodiscard]] bool parallelConflictsActive() const {
        return parallel_conflicts_ && conflicts_enabled_ && num_threads_ > 1;
    }
    /// Tree workers share global tree cuts: deterministic batches (#796)
    /// and opportunistic workers (#797).
    [[nodiscard]] bool parallelTreeCutsActive() const {
        return parallel_tree_cuts_ && tree_cuts_enabled_ && cuts_enabled_ && num_threads_ > 1;
    }
    [[nodiscard]] bool parallelStrongBranchingActive() const {
        return parallel_strong_branching_ && strong_branching_enabled_ && num_threads_ > 1;
    }
    /// Portfolio arms the parallel tree runs on `threads` threads, racing
    /// (#800) or in lockstep (#801): 1 when the portfolio is off.
    [[nodiscard]] Int portfolioArmCount(Int threads) const {
        if (portfolio_arms_ <= 1) {
            return 1;
        }
        return std::max<Int>(1, std::min(portfolio_arms_, threads));
    }
    /// Probe threads for task `index` of a batch of `batch_size` nodes on
    /// `threads` threads: the spare threads, shared evenly with the
    /// remainder to the first tasks. A task left with one thread gets 0,
    /// serial probes on its own LP, which need no LP copies.
    [[nodiscard]] static Int probeThreadsForTask(Int index, Int batch_size, Int threads) {
        if (batch_size <= 0 || batch_size >= threads) {
            return 0;
        }
        const Int spare = threads - batch_size;
        const Int share = 1 + spare / batch_size + (index < spare % batch_size ? 1 : 0);
        return share > 1 ? share : 0;
    }
    /// A node's probe budget with `probe_threads` threads: the serial
    /// `budget` times the thread count, at most kMaxProbeBudgetFactor times.
    /// Below two threads, or below a budget of 2 (which processNode reads as
    /// no override), `budget` is returned as it is. Each probe keeps the
    /// strong-branch iteration limit, so the extra work stays bounded.
    [[nodiscard]] static Int scaledProbeBudget(Int budget, Int probe_threads) {
        if (probe_threads <= 1 || budget < 2) {
            return budget;
        }
        return budget * std::min(probe_threads, kMaxProbeBudgetFactor);
    }
    /// The tree uses conflicts at this thread count.
    [[nodiscard]] bool treeConflictsActive() const {
        return conflicts_enabled_ && (num_threads_ <= 1 || parallelConflictsActive());
    }
    /// LP proofs in the tree: serial, or on parallel workers with parallel
    /// conflicts on (#789).
    [[nodiscard]] bool lpConflictProofsActive() const {
        return conflict_lp_proofs_enabled_ && treeConflictsActive();
    }
    /// Farkas-ray shortening of infeasible-node no-goods in the tree.
    [[nodiscard]] bool conflictRayShorteningActive() const {
        return conflict_ray_shortening_enabled_ && treeConflictsActive();
    }
    [[nodiscard]] bool reconvergenceCutsActive() const {
        return reconvergence_cuts_enabled_ && cuts_enabled_ &&
               cut_effort_mode_ != CutEffortMode::Off && conflicts_enabled_ && num_threads_ <= 1 &&
               model_continuous_vars_ == 0;
    }
    [[nodiscard]] bool hybridBranchScore() const {
        return branching_rule_.scoreMode() == BranchScoreMode::Hybrid;
    }
    [[nodiscard]] bool boundConflictLearningActive() const {
        return bound_conflict_learning_enabled_ && treeConflictsActive();
    }
    bool propagateBoundConflicts(DualSimplexSolver& lp, Real cutoff, std::vector<Real>& lower,
                                 std::vector<Real>& upper, std::vector<Index>& touched,
                                 std::uint64_t& clause_bounds,
                                 DeferredConflicts* deferred = nullptr,
                                 ClauseBoundTrail* clause_trail = nullptr);
    bool isConflictTriggered(const NodeScratch& node_scratch,
                             DeferredConflicts* deferred = nullptr);
    /// Apply one batch task's deferred conflicts as the serial node would
    /// have: age the pool, refresh the clauses it reused, publish what it
    /// learned, and add its counts.
    void commitDeferredConflicts(DeferredConflicts& deferred);
    /// An opportunistic worker's commit: under conflict_mutex_, commit its
    /// buffer (a few nodes' worth) and republish the snapshot when it added
    /// clauses, or every few commits for the scores (#788).
    void commitOpportunisticConflicts(DeferredConflicts& deferred);
    /// Copy the pool and scores into conflict_snapshot_. Caller holds
    /// conflict_mutex_ or is the only thread.
    void publishConflictSnapshot();
    /// The latest snapshot, for an opportunistic worker's next node.
    [[nodiscard]] std::shared_ptr<const ConflictSnapshot> currentConflictSnapshot();
    /// The pool and scores a node reads: its snapshot when it has one, else
    /// the live ones (serial, or a deterministic batch's frozen pool).
    [[nodiscard]] const std::vector<ConflictClause>& readableConflictPool(
        const DeferredConflicts* deferred) const;
    [[nodiscard]] std::span<const Real> readableConflictScores(
        const DeferredConflicts* deferred) const;
    Index selectConflictAwareBranchVariable(std::span<const Real> scores,
                                            std::span<const Real> primals,
                                            std::span<const Real> current_lower,
                                            std::span<const Real> current_upper, Index default_var,
                                            BranchSelectionTrace* trace = nullptr) const;
    [[nodiscard]] bool wantSerialBranchScores() const;
    void emitSerialBranch(Int depth, Index column, const BranchSelectionTrace& trace,
                          std::span<const Index> original_columns);
    HeuristicRuntimeConfig makeHeuristicRuntimeConfig() const;

    /// Build the root conflict graph and clique table from problem_.
    /// No-op when the feature is off or the problem has fewer than two
    /// binaries; populates clique_stats_ either way.
    void buildCliqueTable(std::span<const Clique> known);

    /// True when node propagation should consult the clique table.
    [[nodiscard]] bool cliquePropagationActive() const {
        return isCliqueTableEnabled() && clique_table_.numCliques() > 0;
    }

    /// The marked columns that the cuts treat as integer, and those whose
    /// bounds are rounded.
    [[nodiscard]] std::vector<Index> cutImpliedIntegers() const {
        return implied_integer_cuts_ ? implied_integers_ : std::vector<Index>{};
    }
    [[nodiscard]] std::span<const Index> boundImpliedIntegers() const {
        return implied_integer_bounds_ ? std::span<const Index>(implied_integers_)
                                       : std::span<const Index>{};
    }

    /// Load problem_ into a tree node's propagator. Its recorded reasons keep
    /// the bounds that the root fixed against its incumbent under that cutoff.
    void loadTreeDomain(DomainPropagator& dp, bool record_reasons) const {
        dp.load(problem_, record_reasons);
        dp.setImpliedIntegers(boundImpliedIntegers());
        if (record_reasons && !root_fixings_.lower.empty()) {
            dp.explainLoadedBounds(root_fixings_.lower, root_fixings_.upper, root_fixings_.cutoff);
        }
    }

    /// Hand a node's DomainPropagator the objective cutoff row, when objective
    /// propagation is on and there is an incumbent to cut off against.
    void attachObjectiveCutoff(DomainPropagator& dp, Real incumbent) const {
        if (objective_propagator_.loaded() && incumbent < kInf) {
            dp.setObjectiveCutoff(&objective_propagator_, objectivePropagationCutoff(incumbent));
        }
    }

    /// A node whose LP bound reaches this holds nothing better than the
    /// incumbent: incumbent - 1e-6, or tighter on an objective lattice (#261).
    [[nodiscard]] Real pruneBound(Real incumbent) const {
        return objective_lattice_.pruneBound(incumbent);
    }

    /// Whether bound, on the whole model, leaves no lattice point below the
    /// incumbent, so that the incumbent is optimal (#999). False without a
    /// lattice, as the gap decides there.
    [[nodiscard]] bool withinObjectiveStep(Real bound, Real incumbent) const {
        return objective_lattice_.detected() && incumbent < kInf && bound >= pruneBound(incumbent);
    }

    /// The lattice of problem_ as it is now, or else the solve's present one,
    /// which still holds: what tightens problem_ keeps a best solution that is
    /// better than the incumbent. Without the option, that of integer columns
    /// only.
    [[nodiscard]] ObjectiveLattice currentObjectiveLattice() const;
    /// Make that the solve's lattice, with the option on.
    void updateObjectiveLattice();

    /// The cutoff handed to the objective propagator, which prunes at
    /// cutoff - ObjectivePropagator::kPruneTol, and to reduced-cost fixing: the
    /// incumbent itself without a lattice, so that both hold where pruneBound
    /// does.
    [[nodiscard]] Real objectivePropagationCutoff(Real incumbent) const {
        if (!objective_lattice_.detected()) {
            return incumbent;
        }
        return pruneBound(incumbent) + ObjectivePropagator::kPruneTol;
    }

    /// dp.propagate(), counting what the objective row did in it.
    bool propagateNode(DomainPropagator& dp);

    struct OverheadBudget {
        using Clock = Deadline::Clock;
        struct Phase {
            Clock::time_point started;
            Deadline deadline;
            std::uint64_t work_left;
            bool allowance_deadline;

            bool canStart() const { return work_left > 0 && !deadline.passed(); }
        };

        std::optional<MipOverheadLimit> limit;
        MipOverheadUsage usage;
        double time_allowance = kInf;
        bool timed = false;

        void setLimit(std::optional<MipOverheadLimit> new_limit);
        void reset(double solve_limit);
        double secondsLeft(double global_left) const;
        Phase start(double global_left, Clock::time_point now) const;
        void charge(const Phase& phase, Clock::time_point now, std::uint64_t work);
    };

    /// Run root probing and populate implication graph / variable bounds.
    /// Returns true if probing proved the problem infeasible.
    [[nodiscard]] bool runRootProbing(const OverheadBudget::Phase* phase);
    [[nodiscard]] bool runRootRapidLearning(SolutionPool& solutions, const LpProblem* loaded,
                                            const Presolver* postsolve,
                                            const OverheadBudget::Phase& phase);
    /// The LP iterations the root sub-MIPs may use once there is an incumbent,
    /// when the solve has used `lp_iterations` (HiGHS's moreHeuristicsAllowed
    /// at the root): 5% of them and 10000, or 80% in a sub-MIP.
    [[nodiscard]] Real rootSubMipLpAllowance(Int lp_iterations) const;
    /// This search's work so far: `total_work`, which leaves the root cuts'
    /// separation out, with it.
    [[nodiscard]] double searchWork(double total_work) const {
        return total_work + static_cast<double>(root_cut_family_stats_.work()) * 1e-6;
    }
    /// The root sub-MIP RENS (#718) on the root LP `lp`, whose bounds and
    /// basis it puts back. It moves `incumbent` and `best_solution` and
    /// submits to `solutions` when it improves on them. Fills
    /// submip_rens_stats_. `total_lp_iterations` is the solve's so far.
    void runRootSubMipRens(DualSimplexSolver& lp, std::span<const Real> root_primals,
                           Int root_lp_iterations, Int total_lp_iterations, SolutionPool& solutions,
                           Real& incumbent, std::vector<Real>& best_solution);
    struct SubMipDive;  // RENS's and RINS's shared dive, in sub_mip.cpp.
    /// Load `model` into `fresh` on an LP's defaults, to solve again what `lp`
    /// left at its work cap (setRootLpWorkCap). It keeps lp's stop flag and
    /// deadline.
    void loadOnLpDefaults(DualSimplexSolver& fresh, const DualSimplexSolver& lp,
                          const LpProblem& model) const;
    /// HiGHS's RINS at a tree node (#870): dive from the global bounds towards
    /// what `node_primals` and the incumbent agree on, then solve a sub-MIP.
    /// Until a restarted run has a point of its own, restart_guide_ stands in
    /// for the incumbent. Columns the restart fixed are left as they are, and
    /// where the guide is outside a column's bounds no LP point agrees with it.
    /// Works on a copy of `node_lp` and fills last_submip_rins_stats_.
    /// `allowed(n)`: its limit has room once RINS has used n LP iterations.
    /// `charge_limit`: what the call may add to
    /// root_submip_history_.lp_iterations, kInf for no limit.
    void runSubMipRins(const DualSimplexSolver& node_lp, std::span<const Real> node_primals,
                       std::span<const Real> root_primals, Int nodes_explored,
                       Int total_lp_iterations, const std::function<bool(Int)>& allowed,
                       Real charge_limit, SolutionPool& solutions, Real& incumbent,
                       std::vector<Real>& best_solution);
    /// What setLpIterationLimit leaves once this run has used
    /// `total_lp_iterations`: 0 when it is used up, kInf without a limit.
    [[nodiscard]] Real lpIterationsLeft(Int total_lp_iterations) const;
    /// What RINS's limit, treeHeuristicAllowed(), goes by. `open_weight` is the
    /// tree's open share, `node_lp_iterations` what its nodes took, their strong
    /// branching included.
    TreeHeuristicEffort subMipRinsEffort(Int total_lp_iterations, Int node_lp_iterations,
                                         Int leaves, Int nodes, Real open_weight) const;
    /// HiGHS's root reduced-cost heuristic (#765) on root_lurking_bounds_, with
    /// `lp` giving the root's column bounds. Moves the incumbent like RENS
    /// does, and fills root_reduced_cost_stats_. `total_lp_iterations` is the
    /// solve's so far.
    void runRootReducedCostSubMip(const DualSimplexSolver& lp, Real root_bound,
                                  Int total_lp_iterations, SolutionPool& solutions, Real& incumbent,
                                  std::vector<Real>& best_solution);
    /// False for a model with columns or SOS the sub-MIP heuristics cannot fix.
    bool subMipHeuristicsHandleModel() const;
    /// Load `domain` with the root LP's column bounds and propagate. False when
    /// the sub-MIP heuristics do not handle the model, or nothing is left.
    bool loadRootDomain(const DualSimplexSolver& lp, DomainPropagator& domain,
                        std::vector<Real>& lower, std::vector<Real>& upper) const;
    /// Solve the model on the domain's bounds for a point better than the
    /// incumbent, after HiGHS's solveSubMip, and take what it finds.
    /// `unfixed_share` is the share of the columns its fixings left open,
    /// and `salt` varies its seed. In a solve of its own the sub-MIP takes
    /// the cut rows of `cut_lp`, null for none. It ends after `lp_iterations`
    /// (setLpIterationLimit; kInf for no limit). The nodes returned count those
    /// of its own sub-MIPs, as its node limit does.
    MipResult solveRootSubMip(const DomainPropagator& domain, Real fixing_rate, Real unfixed_share,
                              const char* source, std::uint64_t salt, MipRootSubMipStats& stats,
                              SolutionPool& solutions, Real& incumbent,
                              std::vector<Real>& best_solution, Int node_limit, Real lp_iterations,
                              const DualSimplexSolver* cut_lp);
    /// Take a root sub-MIP heuristic's point if it is feasible and better.
    bool acceptRootSubMipPoint(std::vector<Real> point, const char* source,
                               MipRootSubMipStats& stats, SolutionPool& solutions, Real& incumbent,
                               std::vector<Real>& best_solution);
    /// HiGHS's determineTargetFixingRate, from the sub-MIPs solved so far.
    [[nodiscard]] Real targetFixingRate();
    /// Record what the optimal root LP in `lp` would fix at lower cutoffs.
    void recordLurkingBounds(DualSimplexSolver& lp, Real objective);
    /// solveMinimization for points below `cutoff`.
    MipResult solveBelowCutoff(Real cutoff);
    /// solveBelowCutoff after a jump on the loaded model (#897). The jump's point
    /// is the answer when the solve finds nothing better.
    MipResult solveAfterLoadedJump(Real cutoff);
    /// The root LP's optimum, all of one basis.
    struct RootRelaxation {
        Real& bound;
        std::vector<Real>& primals;
        std::vector<BasisStatus>& basis;
        std::vector<Real>& reduced_costs;
    };
    enum class CutoffProbingOutcome { Unchanged, Refreshed, IncumbentOptimal };
    /// One pass of probeUnderCutoff() on the root LP `lp`, which holds
    /// root.basis. Unchanged: problem_'s bounds, `lp`'s bounds and basis and
    /// `root` are as they were; `lp` is untouched unless a re-solve was cut
    /// short (a pass that fixes no column never re-solves). Its probing work
    /// is still added to `total_work`. Refreshed: the pass fixed a column,
    /// problem_'s bounds are tighter and `root` is the optimum under them.
    /// IncumbentOptimal: nothing better than the incumbent is left, and
    /// problem_, `lp` and `root` are no longer of use.
    [[nodiscard]] CutoffProbingOutcome runRootCutoffProbing(DualSimplexSolver& lp, Real incumbent,
                                                            RootRelaxation root,
                                                            double& total_work);
    /// One probeUnderCutoff() over the binaries fractional at `primals`, within
    /// what is left of its work limit and added to cutoff_probing_stats_.
    /// problem_ is only read. Empty if there was nothing to probe.
    [[nodiscard]] std::optional<CutoffProbingStats> probeRootUnderCutoff(
        std::span<const Real> primals, Real cutoff, std::vector<Real>& lower,
        std::vector<Real>& upper, double& total_work);
    /// The root LP's optimum as fixBeforeCuts() reads it, all of one basis.
    struct RootPoint {
        Real bound;
        std::span<const Real> primals;
        std::span<const Real> reduced_costs;
    };
    enum class EarlyFixingOutcome { TooFew, Restart, IncumbentOptimal };
    /// The fixings of setEarlyRootRestart(). TooFew: problem_'s bounds are as
    /// they were. Restart: they hold the fixings. IncumbentOptimal: nothing
    /// better than `incumbent` is left, and the bounds are of no use.
    [[nodiscard]] EarlyFixingOutcome fixBeforeCuts(Real incumbent, const RootPoint& root,
                                                   double& total_work);
    /// Whether a root restart is possible, however much is fixed. `presolved`:
    /// this run's presolve reduced its model.
    [[nodiscard]] bool rootRestartAllowed(Real incumbent, Real root_bound, bool presolved) const;
    /// Whether the root's fixings in problem_'s bounds call for a restart.
    [[nodiscard]] bool wantRootRestart(Real incumbent, Real root_bound, bool presolved) const;
    /// Solves problem_, whose bounds hold the root's global fixings, as a new
    /// model in the time and nodes left. The fixings hold only for solutions
    /// better than `incumbent`, so it is the new run's cutoff and not its
    /// point. Returns the answer in problem_'s columns. Its solution is empty
    /// if nothing better was found and `best_solution` is empty. `root_work`
    /// is this run's work so far, in units.
    [[nodiscard]] MipResult runRootRestart(Real incumbent, std::vector<Real> best_solution,
                                           double root_work, Real root_bound,
                                           IncumbentObserver observer);
    /// The line that ends a solve's log: its objective and, unless that is
    /// proven optimal, its gap. Under an objective cutoff with no solution
    /// the gap is to the cutoff.
    void logClosingLine(const MipResult& result);
    void runRootLpLookahead(const DualSimplexOptions& root_options,
                            std::span<const Real> root_primals,
                            std::span<const BasisStatus> root_basis, Real root_objective,
                            Real incumbent, const OverheadBudget::Phase& phase);

    [[nodiscard]] bool enforceSymmetryBounds(std::vector<Real>& lower, std::vector<Real>& upper,
                                             std::vector<Index>* tightened_vars = nullptr,
                                             double* work_units = nullptr) const;

    using ConflictLiteral = BranchDecision;

    struct ConflictClause {
        std::vector<ConflictLiteral> literals;
        Int age = 0;
        Int hits = 0;
        bool ray_shortened = false;
        bool rapid_learning = false;
        std::uint64_t watch_id = 0;
        std::optional<BoundReasonScope> bound_scope;
        Int lbd = 0;
        /// Set on publication, increasing, so the pool is sorted by it.
        std::uint64_t id = 0;

        /// Checked ray shortening proves the exact path endpoints.
        [[nodiscard]] Real tolerance() const { return ray_shortened ? 0.0 : 1e-9; }
    };
    ConflictClause acquireConflictClause(const DeferredConflicts* deferred = nullptr);
    void recycleConflictClause(ConflictClause clause);
    enum class ConflictSource {
        BoundInfeasible,
        LpInfeasible,
        LpCutoff,
        RootProbe,
        RootRapidLearning,
        RootLpLookahead
    };
    /// The pool's clauses and the branch scores as published for
    /// opportunistic workers (#788). Immutable once published: a worker holds
    /// its node's snapshot, so a clause the pool evicts meanwhile stays
    /// readable to it. The pool is copied whole, as it is small (at most
    /// conflict_max_pool_size_ clauses) next to a node LP.
    struct ConflictSnapshot {
        std::vector<ConflictClause> pool;
        std::vector<Real> scores;
        /// The LP proof budget's counts as the snapshot was taken.
        MipConflictStats::LpProofWork lp_bound_proofs;
        MipConflictStats::LpProofWork lp_ray_proofs;
        double lp_proof_node_lp_work = 0.0;
    };
    /// A parallel node's conflict work: a deterministic batch task's, applied
    /// after the batch in task order (#787), or an opportunistic worker's,
    /// applied when its node ends (#788).
    struct DeferredConflicts {
        struct Learned {
            ConflictClause clause;
            ConflictSource source;
        };
        /// An opportunistic node reads this snapshot; a batch task, with
        /// none, reads the live pool, which no one changes during a batch.
        std::shared_ptr<const ConflictSnapshot> view;
        /// Nodes in an opportunistic buffer, each aging the pool once at
        /// commit; a batch task's buffer holds one node and leaves it 0.
        Int nodes = 0;
        std::vector<Learned> learned;
        /// Ids of clauses that cut the node off.
        std::vector<std::uint64_t> cutoffs;
        /// Ids of clauses that tightened a bound of the node.
        std::vector<std::uint64_t> tightenings;
        /// Counts, as conflict_stats_ would have taken them.
        MipConflictStats stats;
        Int rapid_tree_cutoffs = 0;
        Int rapid_tree_tightenings = 0;
    };
    void publishConflict(ConflictClause clause, ConflictSource source,
                         DeferredConflicts* deferred = nullptr);
    /// Count a cutoff by the clause at `index` of readableConflictPool(deferred).
    void recordConflictCutoff(std::size_t index, DeferredConflicts* deferred = nullptr);
    /// What a cutoff does to its clause: fresh age, a hit, and branch scores.
    void refreshCutoffClause(ConflictClause& clause);
    /// The clause with this id, or null when it has left the pool.
    ConflictClause* findConflictClause(std::uint64_t id);

    // Problem data.
    LpProblem problem_;
    bool loaded_ = false;
    // False when an integer column of the loaded model has no integer value
    // between its bounds.
    bool integer_bounds_ok_ = true;
    // -1 while a maximization is solved as its negation, so logs show objective
    // values in the model's own sense.
    Real log_obj_sign_ = 1.0;

    // setIncumbentLogEnabled(): the best objective logged so far, minimized,
    // and when solve() began. A root restart goes on with both.
    bool log_incumbents_ = false;
    Real logged_incumbent_ = kInf;
    SolveClock::time_point incumbent_log_start_;
    void logIncumbent(Real objective, const char* source);
    void withdrawIncumbentLog();

    // Parameters.
    bool sos2_adjacent_intervals_ = false;
    bool sos1_native_branching_ = false;
    bool sos2_native_branching_ = false;
    bool sos2_propagation_enabled_ = false;
    Int node_limit_ = kDefaultNodeLimit;
    bool compact_node_queue_ = false;
    double time_limit_ = kDefaultTimeLimit;
    // The seconds RootCutLimits::time_share is a share of in the deterministic
    // mode: solve()'s time limit, less the work of the runs before a root
    // restart at kWorkUnitsPerSecond. Never a clock reading.
    double cut_share_seconds_ = 3600.0;
    // Start of the current solveMinimizationOnce(): with time_limit_, the one
    // deadline every stage of the solve runs against (#336).
    SolveClock::time_point solve_start_ = SolveClock::now();
    // Seconds left before the deadline, at least 0.
    [[nodiscard]] double timeLeft(Deadline::Clock::time_point now = Deadline::Clock::now()) const;
    Real gap_tol_ = 1e-4;
    bool verbose_ = true;
    bool presolve_ = true;
    bool lp_folding_ = false;
    bool root_lp_folding_ = false;
    PresolveOptions presolve_options_ = PresolveOptions::mip();
    bool presolve_options_set_ = false;
    Int num_threads_ = 1;

    // Cutting plane parameters.
    Int max_cut_rounds_ = 20;
    RootCutLimits root_cut_limits_{};
    bool root_cut_limits_set_ = false;  // else getRootCutLimits() gives the default
    double root_cut_work_limit_ = kInf;
    bool root_cut_recheck_ = true;
    bool root_cut_orthogonal_selection_ = true;
    bool root_cut_retry_backoff_ = true;
    bool root_cut_propagation_enabled_ = false;
    bool root_cut_inference_enabled_ = false;
    bool root_inactive_cut_propagation_enabled_ = false;
    bool root_cutoff_feedback_enabled_ = false;
    bool propagation_scheduler_enabled_ = false;
    Int root_cut_propagation_row_budget_ = 0;
    Int max_cuts_per_round_ = 50;
    bool cuts_enabled_ = true;
    // Path cuts on since #778, the clique search and tableau cuts since #874.
    CutFamilyConfig cut_family_config_{.clique_search = true, .path = true, .tableau = true};
    CutEffortMode cut_effort_mode_ = CutEffortMode::Auto;
    double cut_per_node_work_budget_ = 2.5e5;
    double cut_per_round_work_budget_ = 5.0e4;
    double cut_global_work_budget_ = 1.0e6;
    RootLpPolicy root_lp_policy_ = RootLpPolicy::DualDefault;
    DualSimplexOptions lp_options_ = DualSimplexOptions::mip();
    bool lp_options_set_ = false;
    // The loaded model is a plain LP (set by load(), before presolve).
    bool loaded_lp_ = false;
    // lp_options_, or an LP's defaults when the caller set none. Without the
    // final primal tolerance on a MIP (setLpOptions()).
    [[nodiscard]] DualSimplexOptions lpOptions() const {
        if (loaded_lp_) {
            return lp_options_set_ ? lp_options_ : DualSimplexOptions{};
        }
        DualSimplexOptions options = lp_options_;
        options.final_primal_tolerance = 0.0;
        return options;
    }
    // presolve_options_, or an LP's defaults when the caller set none (#737):
    // those of the method that solves the root (#846, #865).
    [[nodiscard]] PresolveOptions presolveOptions() const {
        if (!loaded_lp_ || presolve_options_set_) {
            return presolve_options_;
        }
        switch (root_lp_policy_) {
            case RootLpPolicy::DualDefault:
                return PresolveOptions::dualSimplex();
            case RootLpPolicy::BarrierRoot: {
                BarrierOptions barrier;
                barrier.algorithm = barrier_algorithm_;
                if (!barrierMayUseGpu(barrier)) {
                    return PresolveOptions::barrier();
                }
                break;
            }
            case RootLpPolicy::PdlpRoot:
            case RootLpPolicy::ConcurrentRootExperimental:
                break;
        }
        return {};
    }
    static constexpr std::uint64_t kRootLpWorkCap = 10'000'000'000;
    static constexpr double kRootFoldMaxNonzeros = 0.9;  // see setRootLpFolding()
    std::optional<std::uint64_t> root_lp_work_cap_;      // unset: see getRootLpWorkCap()
    // Unset: the LP options' own retain_dse_weights (#666).
    std::optional<bool> dual_retain_dse_weights_;
    BarrierAlgorithm barrier_algorithm_ = BarrierAlgorithm::Auto;
    BarrierOrdering barrier_ordering_ = BarrierOrdering::Auto;
    BarrierDualize barrier_dualize_ = BarrierDualize::Off;
    ParallelMode parallel_mode_ = ParallelMode::Deterministic;
    bool persistent_tree_workers_ = false;
    bool deterministic_batch_branching_ = true;
    uint64_t heuristic_seed_ = 1;
    Int root_heuristic_max_int_inf_ = kRootHeuristicMaxIntInf;
    Int root_heuristic_max_int_vars_ = kRootHeuristicMaxIntVars;
    Int root_feasjump_max_restarts_ = HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts;
    Int root_lp_rounding_iter_limit_ = HeuristicRuntimeConfig::kDefaultRootLpRoundingIterLimit;
    bool root_central_rounding_enabled_ = false;
    bool pre_root_feasibility_jump_enabled_ = true;
    Int pre_root_feasibility_jump_fresh_retries_ = 7;
    Int pre_root_feasibility_jump_fresh_work_ = 1024;
    Int pre_root_feasibility_jump_objective_work_ = 256;
    bool pre_root_local_mip_enabled_ = true;
    Int pre_root_local_mip_work_ = 400;
    bool pre_root_local_mip_improve_ = false;
    bool pre_root_set_search_enabled_ = false;
    Int pre_root_set_search_work_ = 300;
    bool gpu_improve_enabled_ = false;
    bool gpu_improve_lp_points_enabled_ = true;
    bool gpu_improve_repeatable_ = false;
    bool gpu_improve_test_mode_ = false;
    bool gpu_improve_tree_only_ = false;
    std::int64_t gpu_improve_lp_starts_ = 0;
    // Takes the GPU search's point as the incumbent, if it has a better one that holds the
    // model. Set while a run has such a search.
    std::function<bool(bool in_tree)> take_gpu_point_;
    // Set with take_gpu_point_ when the search is given LP points. Any thread may call it.
    std::function<void(std::span<const Real> point, bool in_tree)> offer_lp_point_;
    void offerLpPoint(std::span<const Real> point, bool in_tree = false) {
        if (offer_lp_point_) {
            offer_lp_point_(point, in_tree);
        }
    }
    bool takeGpuPoint(bool in_tree = false) { return take_gpu_point_ && take_gpu_point_(in_tree); }
    bool feasibility_jump_before_presolve_ = false;
    bool pre_root_lp_free_enabled_ = false;
    bool pre_root_lp_free_early_stop_ = true;
    Int pre_root_lp_free_max_rounds_ = 24;
    double pre_root_lp_free_work_budget_ = 5.0e4;
    bool pre_root_lp_light_enabled_ = false;
    bool pre_root_portfolio_enabled_ = true;
    bool submip_rens_enabled_ = false;
    // On: mean gap 14 points better on the #705 panel, 12 on a fresh set (#765).
    bool root_submips_enabled_ = true;
    Int root_submip_level_ = 0;
    // On: smaller gaps on the #869 panel and 40 fresh models, in the same time (#940).
    bool submip_rins_enabled_ = true;
    // Off: better points on the 25 models it is for, but larger gaps on fresh ones (#967).
    bool submip_rins_own_allowance_ = false;
    // Off: with the own allowance, fresh models' gaps moved by noise only (#971).
    bool submip_rins_iteration_limit_ = false;
    Int stall_node_limit_ = 0;
    std::optional<Int> lp_iteration_limit_;
    // On: saves nodes where it acts (turia, nw04), with the same incumbents (#881).
    Int submip_stall_nodes_ = 12;
    Int submip_plunge_depth_ = 100;
    Int nested_submip_cut_rounds_ = 0;
    double submip_defaults_share_ = 0.01;  // Measured in #1094.
    double work_before_submip_ = 0.0;      // This search's, where it last started a sub-MIP.
    bool conflicts_enabled_ = true;
    bool conflict_activity_branching_enabled_ = false;
    bool conflict_branch_override_enabled_ = true;
    bool conflict_watches_enabled_ = false;
    bool conflict_bench_stats_ = false;
    bool rapid_learning_bench_stats_ = false;
    bool bound_reasons_enabled_ = false;
    // On since #1108, as one package with the probing until the best column is
    // reliable, the node cuts and the cliques at nodes: #1084 measured the four
    // together, and some lose alone.
    bool bound_conflict_learning_enabled_ = true;
    bool reconvergence_cuts_enabled_ = false;
    bool conflict_ray_shortening_enabled_ = false;
    bool conflict_lp_proofs_enabled_ = false;
    Real conflict_lp_proof_budget_ = kDefaultLpProofBudget;
    Int conflict_lp_proof_free_attempts_ = kLpProofFreeAttempts;
    bool lp_objective_cutoff_enabled_ = true;
    bool tighten_refuted_sides_ = false;
    bool inherit_bounds_ = true;
    bool strong_branching_enabled_ = true;
    Int tree_branch_lookahead_probe_cap_ = 0;
    bool tree_pseudocosts_enabled_ = true;
    bool directional_inference_enabled_ = false;
    bool branch_subtree_history_enabled_ = false;
    bool inference_branch_coverage_enabled_ = false;
    bool inference_branch_score_enabled_ = false;
    bool branch_cutoff_stats_enabled_ = false;
    bool branch_dual_degeneracy_enabled_ = false;
    BranchCutoffScoreMode branch_cutoff_score_mode_ = BranchCutoffScoreMode::Off;
    Int conflict_max_pool_size_ = 512;
    Int conflict_max_age_ = 64;
    SearchProfile search_profile_ = SearchProfile::Default;
    std::optional<NodePolicy> serial_node_policy_override_;
    bool restarts_enabled_ = false;
    bool geometric_restarts_enabled_ = false;
    bool incumbent_guided_restarts_enabled_ = false;
    bool restart_branch_diversification_enabled_ = false;
    OverheadBudget restart_overhead_;
    MipRestartOverheadStats restart_overhead_stats_;
    Int restart_stagnation_nodes_ = 96;
    Int restart_keep_nodes_ = 32;
    Int conflict_restart_threshold_ = 0;
    // Plunging is off by default: enabling it changes the serial node order.
    Int plunge_max_depth_ = 0;
    Real plunge_bound_quotient_ = 0.05;
    std::optional<Real> plunge_gap_quotient_;
    Int best_bound_interval_ = 0;
    Int incumbent_dive_nodes_ = 100;
    bool pre_lp_propagation_enabled_ = false;
    bool pre_lp_propagation_bounds_enabled_ = false;
    // Serial in-tree presolve is enabled by default because it materially
    // improves hard MIP search on benchmark instances.
    bool tree_presolve_enabled_ = true;
    bool deterministic_tree_presolve_ = false;
    bool parallel_conflicts_ = false;
    bool tree_presolve_auto_tuning_enabled_ = true;
    Int tree_presolve_max_depth_ = 24;
    Int tree_presolve_min_frac_ = 8;
    Int tree_presolve_depth_frequency_ = 3;
    bool tree_presolve_binary_lite_profile_active_ = false;
    Int model_binary_vars_ = 0;
    Int model_general_integer_vars_ = 0;
    Int model_continuous_vars_ = 0;
    // Serial in-tree cuts are disabled by default while correctness hardening
    // is in progress for benchmark regressions.
    bool tree_cuts_enabled_ = false;
    bool tree_cut_propagation_enabled_ = false;
    bool parallel_tree_cuts_ = false;
    bool parallel_root_cuts_ = false;
    bool parallel_strong_branching_ = false;
    Int portfolio_arms_ = 0;
    bool concurrent_root_heuristics_ = false;
    // Off until a benchmark decides: on, it changes the default search.
    bool cut_strengthening_ = false;
    bool implied_integer_cuts_ = false;
    bool implied_integer_bounds_ = false;
    bool implied_integer_branching_ = false;
    /// The columns that these options are about, found before the root's cuts;
    /// only read after that, so the tree's threads share it.
    std::vector<Index> implied_integers_;
    MipLpStats lp_stats_{};
    MipCutStats cut_stats_{};
    CutSeparationStats root_cut_family_stats_{};
    MipConflictStats conflict_stats_{};
    MipPreRootStats pre_root_stats_{};
    MipSearchStats search_stats_{};
    MipSerialNodePolicyStats serial_node_policy_stats_{};
    std::vector<MipBranchInferenceStats> branch_inference_stats_;
    std::vector<MipBranchSubtreeStats> branch_subtree_history_;
    /// The last solveMinimizationOnce()'s Infeasible came from a presolved
    /// LP that only the final primal tolerance refutes (#695):
    /// solveMinimization() solves the model as loaded before it stands.
    bool presolved_infeasible_unsure_ = false;
    BranchInferenceCoverageStats branch_inference_coverage_stats_;
    std::vector<MipBranchCutoffStats> branch_cutoff_stats_;
    BranchCutoffComparisonStats branch_cutoff_comparison_stats_;
    BranchDualDegeneracyStats branch_dual_degeneracy_stats_;
    MipTreePresolveStats tree_presolve_stats_{};
    MipSymmetryStats symmetry_stats_{};
    RcFixingStats rc_fixing_stats_{};
    ReducedCostFixer rc_fixer_;
    bool objective_propagation_enabled_ = true;
    bool objective_integrality_enabled_ = true;
    ObjectiveLattice objective_lattice_;
    IncumbentObserver incumbent_observer_;
    SerialBranchObserver serial_branch_observer_;
    std::uint64_t serial_branch_max_events_ = 0;
    std::uint64_t serial_branch_events_delivered_ = 0;
    std::uint64_t serial_branch_events_omitted_ = 0;
    Index loaded_input_columns_ = 0;
    ObjectivePropagator objective_propagator_;
    ObjectiveCutoffBounds objective_cutoff_bounds_;
    /// problem_'s bounds from before reduced-cost fixing and cutoff probing
    /// tightened them at the root, and the cutoff those fixings hold under.
    /// Empty when there were none.
    struct RootFixings {
        std::vector<Real> lower;
        std::vector<Real> upper;
        Real cutoff = kInf;
    };
    RootFixings root_fixings_;
    // Node workers bump these concurrently.
    std::atomic<Int> obj_prop_node_tightenings_{0};
    std::atomic<Int> obj_prop_node_infeasible_{0};
    std::atomic<Int> obj_prop_repropagations_{0};
    ExactRefinementMode exact_refinement_mode_ = ExactRefinementMode::Off;
    bool exact_refinement_rational_check_ = false;
    Real exact_refinement_warning_tol_ = 1e-7;
    Real exact_refinement_certificate_tol_ = 1e-8;
    Real exact_refinement_rational_scale_ = 1.0e6;
    Int exact_refinement_max_rounds_ = 2;
    Int exact_refinement_repair_passes_ = 2;
    MipExactRefinementStats exact_refinement_stats_{};
    std::vector<ConflictClause> conflict_pool_{};
    std::uint64_t last_conflict_id_ = 0;
    std::vector<ConflictClause> conflict_clause_pool_{};
    std::unique_ptr<ConflictWatchIndex> conflict_watches_;
    std::size_t conflict_clause_pool_limit_ = 256;
    std::size_t conflict_clause_capacity_limit_ = 4096;
    std::vector<Real> conflict_scores_{};
    Real conflict_restart_activity_ = 0.0;
    // Opportunistic tree workers (#788): conflict_mutex_ guards the pool, the
    // scores, conflict_stats_, the conflict part of rapid_learning_stats_ and
    // the snapshot fields while workers run.
    std::mutex conflict_mutex_;
    std::shared_ptr<const ConflictSnapshot> conflict_snapshot_;
    Int conflict_commits_since_snapshot_ = 0;
    std::unordered_map<Int, Index> sibling_branch_cache_{};
    ReliabilityBranching branching_rule_;
    BranchingTelemetry branching_stats_{};
    std::mutex branching_mutex_;
    std::int64_t probe_budget_iterations_ = 0;
    mutable std::mutex tree_presolve_stats_mutex_;
    mutable std::mutex rc_fixing_stats_mutex_;
    // Guards the no-verdict fields of lp_stats_, which node workers update.
    std::mutex no_verdict_mutex_;
    Int node_lp_iter_limit_ = -1;
    SymmetryManager symmetry_manager_;
    bool symmetry_enabled_ = true;
    bool symmetry_detection_report_ = false;
    bool symmetry_fixing_enabled_ = false;
    bool orbital_fixing_enabled_ = false;
    /// Loaded by solve() when orbital fixing is on and detection finds
    /// generators; read-only in the tree.
    OrbitalFixingPropagator orbital_fixing_;
    std::atomic<std::int64_t> orbital_fixing_nodes_{0};
    std::atomic<std::int64_t> orbital_fixing_columns_{0};
    std::atomic<std::int64_t> orbital_fixing_cutoffs_{0};
    bool orbitopal_fixing_enabled_ = false;
    /// Loaded by solve() when orbitopal fixing is on and detection finds
    /// orbitopes; read-only in the tree.
    OrbitopalFixingPropagator orbitopal_fixing_;
    std::atomic<std::int64_t> orbitopal_fixing_nodes_{0};
    std::atomic<std::int64_t> orbitopal_fixing_columns_{0};
    std::atomic<std::int64_t> orbitopal_fixing_cutoffs_{0};
    /// The column-signature symmetry handling that predates orbital fixing,
    /// on unless orbital or orbitopal fixing replaces it: it and either are
    /// unsound together.
    [[nodiscard]] bool legacySymmetryActive() const {
        return symmetry_enabled_ && !orbital_fixing_enabled_ && !orbitopal_fixing_enabled_;
    }

    // Probing infrastructure.
    // On: once a pass that fixes nothing leaves the root alone, the held-out
    // check had 13 instances with a better gap and 8 worse, and none wrong
    // (#772). Without that, #763's had 0 better and 4 worse.
    bool cutoff_probing_enabled_ = true;
    std::uint64_t cutoff_probing_work_limit_ = 200'000'000;
    // On: it acted on 3 of the 208 instances tried and was better on each (#764).
    bool root_restart_enabled_ = true;
    bool early_root_restart_enabled_ = false;
    // Off: 0.977 of the time on the 24 panel runs it changes, but on a held-out
    // set three gap losses, no win, and 1.006 on the solved runs it changes (#956).
    bool root_fixing_after_heuristics_ = false;
    // On: time ratio 0.90 on the runs it changes on #869's panel (#958) and 0.85
    // on a held-out set, there over nine solved runs of five models, 0.94 without
    // its best model (#960). Gaps tie.
    bool restart_cuts_enabled_ = true;
    // On: marginally better on the held-out set #766 named as the judge (5 of 32
    // gaps better, 2 worse), though worse on three instances of the #705 panel.
    bool root_cut_removal_enabled_ = true;
    bool root_cut_cost_perturbation_ = false;
    bool root_cut_stall_cost_perturbation_ = false;
    bool node_cuts_enabled_ = true;  // Of #1108's package, both.
    bool node_tableau_cuts_enabled_ = true;
    std::function<void(const Cut&)> node_cut_observer_;
    // Set for the run a root restart starts: the incumbent's objective, whose
    // point the caller holds. solve() sets it from objective_cutoff_.
    Real restart_cutoff_ = kInf;
    // With restart_cuts_enabled_, for that run's solveMinimizationOnce(), which
    // takes them: cuts over the columns of problem_ as it is at the restart.
    std::vector<SparseRow> restart_cuts_;
    // The incumbent's point, set for that run like the cuts and taken by it.
    std::vector<Real> restart_point_;
    // That point, or loaded_jump_point_, in the columns of the presolved
    // model. The restart's fixings can cut it off, so it only says where RINS
    // looks: it is no solution of the run and gives no bound (#964).
    std::vector<Real> restart_guide_;
    // Set for the first solveMinimizationOnce() after a jump on the loaded
    // model, which takes it: the jump's point, with its objective in
    // restart_cutoff_ (#897).
    const std::vector<Real>* loaded_jump_point_ = nullptr;
    std::optional<Real> objective_cutoff_;
    MipRootRestartStats root_restart_stats_{};
    // Off: better on the #705 panel, but the held-out check failed on its mean gap (#762).
    bool probing_enabled_ = false;
    bool systematic_probing_enabled_ = false;
    Int systematic_probing_max_pairs_ = 128;
    Int systematic_probing_rows_per_branch_ = 10000;
    Int probing_max_rounds_ = 3;
    double probing_time_limit_ = 30.0;
    std::uint64_t probing_work_limit_ = 200'000'000;  // One to two seconds (#762).
    bool probing_implications_ = true;
    bool probing_variable_bounds_ = false;
    Int probing_max_probes_per_round_ = ProbingConfig{}.max_probes_per_round;
    ImplicationGraph implication_graph_;
    VariableBoundStore vb_store_;
    bool row_variable_bounds_ = true;
    MipProbingStats probing_stats_{};
    OverheadBudget root_learning_overhead_;
    bool root_rapid_learning_enabled_ = false;
    Int root_rapid_learning_max_nodes_ = 128;
    Int root_rapid_learning_row_budget_ = 20000;
    MipRapidLearningStats rapid_learning_stats_{};
    MipCutoffProbingStats cutoff_probing_stats_{};
    MipRootSubMipStats submip_rens_stats_{};
    MipRootSubMipStats root_reduced_cost_stats_{};
    MipRootSubMipStats submip_rins_stats_{};
    MipRootSubMipStats last_submip_rins_stats_{};
    TreeHeuristicEffort submip_rins_effort_{};
    /// Over one solve(), its root restarts included: HiGHS's heuristic LP
    /// iterations and the fixing rates of its sub-MIPs, by outcome.
    struct RootSubMipHistory {
        Real lp_iterations = 0.0;
        // Those of them from before the tree: the root sub-MIPs'.
        Real root_lp_iterations = 0.0;
        // What scaling the sub-MIPs' iterations left out of lp_iterations.
        Real unscaled_excess = 0.0;
        Int deepest_level = 0;
        Int nodes = 0;  // getNestedSubMipNodes().
        // All LP iterations of the roots before a restart, and those of them
        // before the root heuristics.
        Real earlier_lp_iterations = 0.0;
        Real earlier_root_lp_iterations = 0.0;
        Real infeasible_rates = 0.0;
        Int infeasible = 0;
        Real success_rates = 0.0;
        Int successes = 0;
        std::uint64_t draws = 0;
    };
    RootSubMipHistory root_submip_history_{};
    std::unique_ptr<LurkingBounds> root_lurking_bounds_;  // Only for the root sub-MIPs.
    Real root_lurking_work_ = 0.0;  // What recording them took, in work units.
    bool root_learning_clauses_active_ = false;
    bool root_lp_lookahead_enabled_ = false;
    Int root_lp_lookahead_depth_ = 2;
    Int root_lp_lookahead_work_ = 20000;
    MipRootLpLookaheadStats root_lp_lookahead_stats_{};

    // Conflict graph / clique table, rebuilt at the root of every solve().
    bool clique_table_enabled_ = true;
    Int clique_max_binaries_ = 100'000'000;  // Of #1108's package.
    // Counts node DomainPropagators handed the clique table. Node processing
    // is multi-threaded, so this is atomic and folded into clique_stats_ when
    // the solve reports.
    std::atomic<Int> clique_node_attachments_{0};
    std::atomic<std::uint64_t> clique_node_tightenings_{0};
    bool node_clique_propagation_ = true;  // Of #1108's package.
    bool clique_table_probing_ = false;
    // The columns fixed in the tree's model, if its cliques still give a fixing
    // from them, which every node then starts from. Normally empty.
    std::vector<Index> clique_seeds_;
    ConflictGraph conflict_graph_;
    CliqueTable clique_table_;
    MipCliqueStats clique_stats_{};

    mutable Logger log_;

    static constexpr Real kIntTol = 1e-6;
    static constexpr Real kCutImprovementTol = 1e-6;
    static constexpr double kLogInterval = 5.0;  // seconds between heartbeat lines
    static constexpr Int kRinsNodeFrequency = 64;
    static constexpr Int kRinsSubproblemIterLimit = 64;
    static constexpr Real kRinsAgreementTol = 1e-4;
    static constexpr Int kRinsMaxIntInfForRun = 24;
    static constexpr Int kRinsMinFixedVars = 12;
    static constexpr Real kRinsMinFixedRate = 0.08;
    static constexpr Real kRinsMaxRelativeGapForRun = 0.10;
    static constexpr Int kRootHeuristicMaxIntInf = 12;
    static constexpr Int kRootHeuristicMaxIntVars = 96;
    static constexpr Int kRootFeasPumpMaxIter = 3;
    static constexpr Int kRootFeasPumpSubproblemIterLimit = 20;
    static constexpr Int kRootAuxObjSubproblemIterLimit = 30;
    static constexpr Int kRootAuxObjMinActiveIntegerVars = 1;
    static constexpr Int kRootZeroObjSubproblemIterLimit = 20;
    static constexpr Int kRootRensSubproblemIterLimit = 40;
    static constexpr Int kRootRensMinFixedVars = 16;
    static constexpr Real kRootRensMinFixedRate = 0.25;
    static constexpr Int kRootLocalBranchingSubproblemIterLimit = 40;
    static constexpr Int kRootLocalBranchingNeighborhoodSmall = 8;
    static constexpr Int kRootLocalBranchingNeighborhoodMedium = 16;
    static constexpr Int kRootLocalBranchingNeighborhoodLarge = 24;
    static constexpr Int kRootLocalBranchingMinBinaryVars = 8;
    static constexpr Int kRootFeasJumpMaxIterations = 500;
    static constexpr Int kRootCrossoverSubproblemIterLimit = 40;
    static constexpr Int kRootCrossoverMinFixedVars = 4;
    static constexpr Int kRootProximitySubproblemIterLimit = 40;
    static constexpr Int kRootProximityMinBinaryVars = 4;
    static constexpr Int kRootUncoverSubproblemIterLimit = 40;
    static constexpr Int kRootUncoverMinFreeVars = 2;
    static constexpr Int kRootReducedCostSubproblemIterLimit = 40;
    static constexpr Real kRootReducedCostRcThreshold = 0.5;
    static constexpr Int kRootReducedCostMinFixedVars = 4;
    static constexpr Real kHeurBudgetMaxWorkShare = 0.20;
    static constexpr Int kHeurBudgetMaxFrequencyScale = 8;
    static constexpr Int kTreePresolveBinaryLiteMaxCols = 512;
    static constexpr Int kTreePresolveBinaryLiteMaxRows = 512;
    static constexpr Int kTreePresolveBinaryLiteMaxDepth = 8;
    static constexpr Int kTreePresolveBinaryLiteMinFrac = 12;
    static constexpr Int kTreePresolveBinaryLiteDepthFrequency = 6;
};

}  // namespace mipx
