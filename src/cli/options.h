#pragma once

/// @file options.h
/// What the command line of mipx-solve sets: the parser in main.cpp fills a
/// CliOptions in, and help.cpp reads the defaults it prints from a fresh one.

#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/dual_simplex_option_names.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "mipx/pdlp.h"
#include "mipx/presolve.h"
#include "mipx/sifting.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace mipx::cli {

/// The presolve rules that mipx-solve turns on with --presolve-<flag> and
/// off with --no-presolve-<flag> (#574). Each default is presolveDefaults()'s.
struct PresolveRuleFlag {
    std::string_view flag;
    bool mipx::PresolveOptions::* option;
    /// Does nothing on a MIP: left out of the rules switched off there.
    bool lp_only = false;
};

inline constexpr PresolveRuleFlag kPresolveRuleFlags[] = {
    {"forcing-rows", &mipx::PresolveOptions::enable_forcing_rows},
    {"dual-fixing", &mipx::PresolveOptions::enable_dual_fixing},
    {"coeff-tightening", &mipx::PresolveOptions::enable_coefficient_tightening},
    {"integer-row-strengthening", &mipx::PresolveOptions::enable_integer_row_strengthening},
    {"aggregator", &mipx::PresolveOptions::enable_aggregator},
    {"free-col-substitution", &mipx::PresolveOptions::enable_free_col_substitution},
    {"zero-cost-singletons", &mipx::PresolveOptions::enable_zero_cost_singletons},
    {"dominated-columns", &mipx::PresolveOptions::enable_dominated_columns, true},
    {"dependent-equations", &mipx::PresolveOptions::enable_dependent_equations, true},
    {"dual-implied-equations", &mipx::PresolveOptions::enable_dual_implied_equations, true},
    {"implied-equations", &mipx::PresolveOptions::enable_implied_equations},
    {"proven-implied-equations", &mipx::PresolveOptions::enable_proven_implied_equations},
    {"column-gap-implied-equations", &mipx::PresolveOptions::enable_column_gap_implied_equations},
    {"parallel-cols", &mipx::PresolveOptions::enable_parallel_cols},
    {"parallel-row-intersection", &mipx::PresolveOptions::enable_parallel_row_intersection},
    {"equation-probing", &mipx::PresolveOptions::enable_equation_probing},
    {"parity-fixing", &mipx::PresolveOptions::enable_parity_fixing},
    {"pairwise-dominated-columns", &mipx::PresolveOptions::enable_pairwise_dominated_columns},
    {"late-rounds", &mipx::PresolveOptions::enable_late_rounds},
    {"doubleton-fill-in", &mipx::PresolveOptions::enable_doubleton_fill_in},
    {"doubleton-cancellation", &mipx::PresolveOptions::enable_doubleton_cancellation},
    {"aggregator-cancellation", &mipx::PresolveOptions::enable_aggregator_cancellation},
    {"aggregator-long-pass", &mipx::PresolveOptions::enable_aggregator_long_pass},
    {"sparsify", &mipx::PresolveOptions::enable_sparsify},
    {"size-gate", &mipx::PresolveOptions::enable_size_gate},
    {"skip-bound-only-rounds", &mipx::PresolveOptions::skip_bound_only_rounds, true},
    {"extended-dual-fixing", &mipx::PresolveOptions::enable_extended_dual_fixing},
    {"single-equation-dual-fixing", &mipx::PresolveOptions::enable_single_equation_dual_fixing},
    {"dual-fixing-substitution", &mipx::PresolveOptions::enable_dual_fixing_substitution},
    {"dual-fixing-complement", &mipx::PresolveOptions::enable_dual_fixing_complement},
    {"enumeration", &mipx::PresolveOptions::enable_enumeration},
    {"enumeration-clique-merging", &mipx::PresolveOptions::enumeration_clique_merging},
    {"probing", &mipx::PresolveOptions::enable_probing},
};

inline constexpr std::size_t kNumPresolveRuleFlags = std::size(kPresolveRuleFlags);

/// The kPresolveRuleFlags rules the command line set, by table index; unset
/// ones take the problem type's default.
using PresolveRuleSettings = std::array<std::optional<bool>, kNumPresolveRuleFlags>;

/// The method --dual, --barrier, --pdlp or --concurrent-root picks.
enum class LpMode { Dual, Barrier, Pdlp, Concurrent };

/// The default presolve options: PresolveOptions::mip() on a MIP,
/// PresolveOptions::dualSimplex() on an LP the dual simplex solves (#846),
/// PresolveOptions::barrier() on one the barrier solves without its GPU loop
/// (#865), and PresolveOptions' own on any other LP.
inline mipx::PresolveOptions presolveDefaults(bool mip, LpMode method,
                                              bool barrier_may_use_gpu = false) {
    if (mip) {
        return mipx::PresolveOptions::mip();
    }
    switch (method) {
        case LpMode::Dual:
            return mipx::PresolveOptions::dualSimplex();
        case LpMode::Barrier:
            if (!barrier_may_use_gpu) {
                return mipx::PresolveOptions::barrier();
            }
            break;
        case LpMode::Pdlp:
        case LpMode::Concurrent:
            break;
    }
    return {};
}

/// The options of a command line, each at its default. An optional left unset
/// keeps the solver's own default.
struct CliOptions {
    std::string filename;  ///< The model file.
    mipx::ModelFormat model_format = mipx::ModelFormat::Auto;
    int num_threads = 1;
    double time_limit = -1.0;  // negative = use solver default
    bool cpu_clock = false;    // mipx::SolveClock on CPU time
    mipx::Int node_limit = mipx::MipSolver::kDefaultNodeLimit;
    double gap_tol = 1e-4;
    std::optional<mipx::Real> objective_cutoff;
    bool verbose = true;
    bool print_backend = false;
    bool print_det_heur_gate = false;
    std::string solution_file;  ///< --write-solution; empty: none written.
    bool presolve = true;
    PresolveRuleSettings presolve_rules;  ///< The kPresolveRuleFlags rules set.
    bool cuts_enabled = true;
    LpMode lp_mode = LpMode::Dual;
    bool barrier_gpu = true;
    mipx::BarrierOrdering barrier_ordering = mipx::BarrierOrdering::Auto;
    bool barrier_crossover_pushes = true;
    bool barrier_skip_probe = mipx::BarrierOptions{}.crossover_skip_probe;
    mipx::BarrierDualize barrier_dualize = mipx::BarrierDualize::Off;
    // --barrier-ne's backend; unset, the GPU or the CPU default.
    std::optional<mipx::BarrierAlgorithm> barrier_ne;
    bool barrier_ne_lower_updates = false;
    bool barrier_augmented = false;
    mipx::Int barrier_dense_cols = mipx::BarrierOptions{}.ne_max_dense_cols;
    mipx::Int barrier_gpu_dense_cols = mipx::BarrierOptions{}.gpu_ne_max_dense_cols;
    bool barrier_implicit_bounds = false;
    bool barrier_hsd = false;
    mipx::BarrierInitialPoint barrier_initial_point = mipx::BarrierInitialPoint::Auto;
    mipx::Int barrier_gondzio = 0;
    mipx::Int barrier_newton_refine = mipx::BarrierOptions{}.newton_refine_steps;
    mipx::PdlpOptions pdlp_options;
    bool relax_integrality = false;
    mipx::Int barrier_gpu_min_rows = 512;
    mipx::Int barrier_gpu_min_nnz = 10000;
    mipx::ParallelMode parallel_mode = mipx::ParallelMode::Deterministic;
    bool persistent_tree_workers = false;
    bool deterministic_batch_branching = true;
    uint64_t heuristic_seed = 1;
    mipx::Int root_heur_max_int_inf = 12;
    mipx::Int root_heur_max_int_vars = 96;
    std::optional<mipx::Int> root_feasjump_restarts;
    std::optional<mipx::Int> root_lp_rounding_iterations;
    std::optional<bool> root_central_rounding;
    std::optional<bool> pre_root_fj;
    std::optional<mipx::Int> pre_root_fj_fresh_retries;
    std::optional<mipx::Int> pre_root_fj_fresh_work;
    std::optional<mipx::Int> pre_root_fj_objective_work;
    std::optional<bool> pre_root_local_mip;
    std::optional<mipx::Int> pre_root_local_mip_work;
    std::optional<bool> pre_root_local_mip_improve;
    std::optional<bool> gpu_improve;
    std::optional<bool> gpu_improve_lp_points;
    std::optional<bool> gpu_improve_repeatable;
    std::optional<bool> loaded_fj;
    std::optional<bool> submip_rens;
    std::optional<bool> root_submip;
    std::optional<bool> submip_rins;
    std::optional<bool> submip_rins_own_allowance;
    std::optional<bool> submip_rins_iteration_limit;
    std::optional<mipx::Int> submip_stall_nodes;
    std::optional<mipx::Int> submip_plunge_depth;
    std::optional<mipx::Int> nested_submip_cut_rounds;
    std::optional<double> submip_defaults_share;
    bool pre_root_lpfree = false;
    double pre_root_work = 5.0e4;
    mipx::Int pre_root_rounds = 24;
    bool pre_root_early_stop = true;
    bool pre_root_lplight = false;
    bool pre_root_portfolio = true;
    bool conflicts_enabled = true;
    bool conflict_watches = false;
    bool conflict_activity_branching = false;
    bool conflict_branch_override = true;
    mipx::Int conflict_restart_threshold = 0;
    bool geometric_restarts = false;
    bool incumbent_guided_restarts = false;
    bool restart_branch_diversification = false;
    std::optional<mipx::MipOverheadLimit> restart_overhead_allowance;
    std::optional<mipx::MipOverheadLimit> root_learning_allowance;
    std::optional<bool> bound_conflict_learning;
    bool reconvergence_cuts = false;
    bool conflict_ray_shortening = false;
    bool conflict_lp_proofs = false;
    std::optional<mipx::Real> conflict_lp_proof_budget;
    bool lp_objective_cutoff = true;
    mipx::ProbeStart probe_start = mipx::ProbeStart::Factors;
    std::optional<bool> probe_until_best_reliable;
    bool probe_every_unreliable = false;
    std::optional<int> strong_branch_reliability;
    bool tighten_refuted_sides = false;
    bool print_conflict_bench_stats = false;
    bool print_rapid_learning_bench_stats = false;
    bool log_incumbents = false;
    bool pre_lp_propagation = false;
    bool pre_lp_propagation_bounds = false;
    bool tree_presolve_enabled = true;
    bool deterministic_tree_presolve = false;
    bool parallel_conflicts = false;
    bool parallel_tree_cuts = false;
    bool parallel_root_cuts = false;
    bool parallel_strong_branching = false;
    mipx::Int portfolio_arms = 0;
    bool concurrent_root_heuristics = false;
    bool tree_presolve_auto = true;
    mipx::Int tree_presolve_max_depth = 24;
    mipx::Int tree_presolve_min_frac = 8;
    mipx::Int tree_presolve_depth_frequency = 3;
    bool tree_cuts_enabled = false;
    bool tree_cut_propagation = false;
    std::optional<bool> objective_propagation;
    bool tree_pseudocosts = true;
    bool directional_inference = false;
    bool branch_subtree_history = false;
    bool inference_branch_coverage = false;
    bool inference_branch_score = false;
    bool branch_cutoff_stats = false;
    bool branch_dual_degeneracy = false;
    mipx::BranchCutoffScoreMode branch_cutoff_score = mipx::BranchCutoffScoreMode::Off;
    std::optional<mipx::NodePolicy> serial_node_policy;
    const char* serial_node_policy_name = nullptr;
    bool compact_node_queue = false;
    bool cut_strengthening = false;
    bool root_cut_recheck = true;
    // The solver's own defaults, so that the two cannot drift apart (#874).
    const mipx::MipSolver solver_defaults;
    mipx::BranchScoreMode branch_score_mode = solver_defaults.getBranchScoreMode();
    bool strong_branch_lp_budget = solver_defaults.getStrongBranchLpBudgetEnabled();
    bool inherit_bounds = solver_defaults.getInheritBoundsEnabled();
    bool objective_integrality = solver_defaults.getObjectiveIntegralityEnabled();
    bool root_cut_orthogonal_selection = solver_defaults.getRootCutOrthogonalSelection();
    bool root_cut_retry_backoff = solver_defaults.getRootCutRetryBackoff();
    mipx::CutEffortMode cut_effort = mipx::CutEffortMode::Auto;
    // Each root cut limit given; the rest stay the solver's (#778).
    std::optional<mipx::Int> root_cut_rounds;
    std::optional<mipx::Int> root_cuts_per_round;
    std::optional<mipx::Int> root_cuts_per_family;
    std::optional<double> root_cut_time_share;
    bool root_cut_propagation = false;
    bool root_cut_inference = false;
    bool root_inactive_cut_propagation = false;
    bool root_cutoff_feedback = false;
    bool propagation_scheduler = false;
    mipx::Int root_cut_propagation_row_budget = 0;
    bool root_flow_cover = false;
    bool root_aggregate_cuts = false;
    bool cmir_delta_search = false;
    bool implbd_probing = false;
    bool modk_aggregation = false;
    bool path_cuts = true;
    bool tableau_cuts = solver_defaults.getCutFamilyConfig().tableau;
    bool clique_search = solver_defaults.getCutFamilyConfig().clique_search;
    bool row_variable_bounds = solver_defaults.getRowVariableBounds();
    bool cutgen_covers = false;
    bool sos2_adjacent_intervals = false;
    bool sos1_native_branching = false;
    bool sos2_native_branching = false;
    bool sos2_propagation = false;
    // Left unset, each keeps the solver's own default, so a run without
    // these flags is unchanged.
    std::optional<bool> cutoff_probing;
    std::optional<std::uint64_t> cutoff_probing_work;
    std::optional<std::uint64_t> root_lp_work_cap;
    bool root_lp_folding = false;
    std::optional<bool> root_restart;
    bool early_root_restart = false;
    bool root_fixing_after_heuristics = false;
    std::optional<bool> restart_cuts;
    std::optional<bool> root_cut_removal;
    std::optional<bool> root_cut_cost_perturbation;
    std::optional<bool> root_cut_stall_cost_perturbation;
    std::optional<bool> node_cuts;
    std::optional<bool> node_tableau_cuts;
    bool probing_enabled = false;
    std::optional<mipx::Int> probing_rounds;
    std::optional<mipx::Int> probing_probes;
    std::optional<double> probing_time;
    std::optional<std::uint64_t> probing_work;
    std::optional<bool> probing_implications;
    std::optional<bool> probing_vubs;
    bool systematic_probing = false;
    std::optional<mipx::Int> systematic_probing_pairs;
    std::optional<mipx::Int> systematic_probing_rows;
    bool root_rapid_learning = false;
    std::optional<mipx::Int> rapid_learning_nodes;
    std::optional<mipx::Int> rapid_learning_rows;
    bool root_lp_lookahead = false;
    std::optional<mipx::Int> root_lp_lookahead_depth;
    std::optional<mipx::Int> root_lp_lookahead_work;
    mipx::Int tree_branch_lookahead_probes = 0;
    std::optional<double> presolve_probing_time;
    std::optional<mipx::Index> presolve_aggregator_refusals;
    std::optional<bool> clique_table_enabled;
    std::optional<bool> node_clique_propagation;
    std::optional<bool> clique_table_probing;
    std::optional<mipx::Int> clique_max_binaries;
    std::optional<mipx::Int> plunge_depth;
    std::optional<double> plunge_bound_quotient;
    std::optional<double> plunge_gap_quotient;
    std::optional<mipx::Int> best_bound_interval;
    std::optional<mipx::Int> incumbent_dive;
    mipx::SearchProfile search_profile = mipx::SearchProfile::Default;
    bool search_profile_explicit = false;
    bool symmetry_enabled = true;
    bool symmetry_detect = false;
    bool orbital_fixing = false;
    bool orbitopal_fixing = false;
    mipx::ExactRefinementMode exact_refine_mode = mipx::ExactRefinementMode::Off;
    bool exact_rational_check = false;
    double exact_warning_tol = 1e-7;
    double exact_cert_tol = 1e-8;
    mipx::Int exact_max_rounds = 2;
    mipx::Int exact_repair_passes = 2;
    double exact_rational_scale = 1.0e6;
    // The LP defaults before #609, under any flag given beside it.
    bool legacy_lp_defaults = false;
    bool dual_idiot_crash = false;
    mipx::TriangularCrash dual_triangular_crash = mipx::TriangularCrash::Off;
    int dual_primal_devex_override = -1;  // -1: keep the solver's default
    std::optional<bool> dual_box_phase1;
    std::optional<mipx::ScalingStrategy> dual_scaling;  // unset: the solver's default
    std::optional<mipx::PricingStrategy> dual_pricing;  // unset: the solver's default
    std::optional<mipx::DseFallbackRule> dual_dse_fallback;
    bool dual_highs_devex_update = false;
    bool dual_highs_devex_framework = false;
    // 0: off, 1: on every LP, 2: on wide LPs only; unset: the solver's default.
    std::optional<int> dual_bfrt;
    std::optional<bool> dual_adaptive_bfrt;
    std::optional<bool> dual_sparse_flip_update;
    mipx::Int dual_lu_update_limit = std::numeric_limits<mipx::Int>::min();
    std::optional<bool> dual_lu_forrest_tomlin;
    mipx::Real dual_lu_ft_drop_tolerance = std::numeric_limits<mipx::Real>::quiet_NaN();
    std::optional<mipx::Real> dual_lu_dense_switch_density;
    std::optional<bool> dual_lu_singleton_prepass;
    std::optional<bool> dual_lu_batched_bucket_moves;
    std::optional<bool> dual_lu_fast_setup;
    std::optional<bool> dual_lu_skip_empty_buckets;
    std::optional<bool> dual_lu_threshold_pivot_search;
    std::optional<bool> dual_lu_logical_first;
    std::optional<mipx::Real> dual_lu_work_refactor_ratio;
    mipx::Real dual_box_perturbation_scale = std::numeric_limits<mipx::Real>::quiet_NaN();
    // Forces the dense pivot-row assembly (DualSimplexOptions::force_dense_pivot_row),
    // so the hyper-sparse row price can be benchmarked against it (#178).
    bool dual_dense_row_price = false;
    // Charges the row price its actual work (DualSimplexOptions::row_price_actual_work, #379).
    bool dual_row_price_actual_work = false;
    // Times each phase of the second work counter (#622); implies the
    // counter, which --dual-path-stats turns on alone.
    bool dual_work_times = false;
    // Prices the row over nonbasic columns only (DualSimplexOptions::row_price_nonbasic_only,
    // #549).
    std::optional<bool> dual_row_price_nonbasic;
    // The DSE bundle's kept and exact pivot weights, on in an LP's defaults
    // since #666 and off in a MIP's.
    std::optional<bool> dual_retain_dse_weights;
    // DualSimplexOptions::devex_stall_dse_switch_pivots (#712).
    std::optional<mipx::Int> dual_devex_stall_switch;
    std::optional<bool> dual_dse_exact_pivot_weight;
    std::optional<double> dual_final_dual_tol;
    std::optional<double> dual_final_primal_tol;
    bool dual_chuzr_division_free = false;
    std::optional<bool> dual_fused_update_passes;
    // Fuses CHUZC's passes over the candidates (DualSimplexOptions::fused_chuzc, #586).
    std::optional<bool> dual_fused_chuzc;
    // --dual-option NAME=VALUE (#779): any DualSimplexOptions field by its
    // name, applied in order over every other dual flag, on an LP solve and
    // on the options a MIP's LPs start from (#811).
    std::vector<std::string> dual_option_assignments;
    // Prints every dual simplex path counter (degeneracy, perturbation,
    // flips, refactors by cause) after an LP solve, for comparing the pivot
    // path with HiGHS's (#589).
    bool dual_path_stats = false;
    // Merges the rows and columns of an LP that colour refinement cannot tell
    // apart, after presolve (foldLp, #612). Unset, it is on for the dual
    // simplex and off for the other LP methods and under --legacy-lp-defaults
    // (#826: on #667's panel folding made the dual simplex faster overall,
    // with the same answers; the others were not measured).
    std::optional<bool> lp_folding;
    // With lp_folding, crosses over from the lifted point and reduced costs
    // to a basis of the unfolded LP (crossoverLifted, #654).
    bool lp_folding_crossover = false;
    // Solves LPs with lazy rows (solveLazyRows, #617); the dual simplex only.
    bool lazy_rows = false;
    // Solves LPs by sifting (solveSifting, #628); the dual simplex only. The
    // give-up guard's two thresholds (0 turns one off) and a line per round.
    bool sifting = false;
    mipx::Real sifting_give_up_share = mipx::SiftingOptions{}.give_up_column_share;
    mipx::Real sifting_give_up_iters = mipx::SiftingOptions{}.give_up_iterations_per_row;
    bool sifting_trace = false;

    // The report lines' settings as the LP solve has them, --dual-option's
    // included.
    [[nodiscard]] mipx::DualSimplexOptions reportedDualOptions() const {
        mipx::DualSimplexOptions o;
        o.triangular_crash = dual_triangular_crash;
        o.devex_highs_update = dual_highs_devex_update;
        o.devex_highs_framework = dual_highs_devex_framework;
        for (const auto& assignment : dual_option_assignments) {
            (void)mipx::setDualSimplexOption(o, assignment);
        }
        return o;
    }
};

}  // namespace mipx::cli
