#include "solve_mip.h"

#include "mipx/mip_stats.h"
#include "write_solution.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>

namespace mipx::cli {

namespace {

/// The counters collected for a benchmark's report.
struct BenchStats {
    bool conflicts = false;
    bool rapid_learning = false;
};

BenchStats benchStats(const CliOptions& o) {
    const bool serial = MipSolver::searchThreads(*o.general.num_threads) <= 1;
    const bool rapid_learning =
        *o.statistics.print_rapid_learning_bench_stats && *o.general.verbose && serial;
    return {.conflicts = (*o.statistics.print_conflict_bench_stats || rapid_learning) && serial,
            .rapid_learning = rapid_learning};
}

SearchProfile searchProfile(const CliOptions& o) {
    return o.tree.search_profile.given() ? *o.tree.search_profile
                                         : MipSolver::defaultSearchProfile(*o.general.num_threads);
}

RootLpPolicy rootLpPolicy(LpMode method) {
    switch (method) {
        case LpMode::Barrier:
            return RootLpPolicy::BarrierRoot;
        case LpMode::Pdlp:
            return RootLpPolicy::PdlpRoot;
        case LpMode::Concurrent:
            return RootLpPolicy::ConcurrentRootExperimental;
        case LpMode::Dual:
            break;
    }
    return RootLpPolicy::DualDefault;
}

/// The options of the dual simplex that a MIP takes, over the search's own,
/// DualSimplexOptions::mip(). One that the pricing of the search's LPs does not
/// read is warned about and not passed on: it would still reach the solve after
/// the root's work cap, or lift that cap (MipSolver::getRootLpWorkCap).
void setDualOptions(MipSolver& solver, const DualSimplexGroup& options) {
    // mip()'s Devex unless --dual-option names another.
    auto assigned = solver.getLpOptions();
    options.assignTo(assigned);
    bool retain_given = options.dual_retain_dse_weights.given();
    if (retain_given && assigned.pricing == PricingStrategy::Devex) {
        std::fprintf(stderr,
                     "Warning: --dual-%sretain-dse-weights is ignored under a MIP's Devex pricing; "
                     "--dual-option pricing=auto or pricing=dse changes it\n",
                     *options.dual_retain_dse_weights ? "" : "no-");
        retain_given = false;
    }
    bool stall_switch_given = options.dual_devex_stall_switch.given();
    if (stall_switch_given && assigned.pricing != PricingStrategy::Auto) {
        std::fprintf(stderr,
                     "Warning: --dual-devex-stall-switch is ignored on a MIP without "
                     "--dual-option pricing=auto\n");
        stall_switch_given = false;
    }

    if (retain_given) {
        solver.setDualRetainDseWeights(*options.dual_retain_dse_weights);
    }
    if (stall_switch_given) {
        auto lp_opts = solver.getLpOptions();
        lp_opts.devex_stall_dse_switch_pivots = *options.dual_devex_stall_switch;
        solver.setLpOptions(lp_opts);
    }
    if (!options.dual_option_assignments.empty()) {
        // Last, as on an LP solve.
        auto lp_opts = solver.getLpOptions();
        if (retain_given) {
            lp_opts.retain_dse_weights = *options.dual_retain_dse_weights;
        }
        options.assignTo(lp_opts);
        solver.setLpOptions(lp_opts);
        // The solver sets this one over its LP options.
        solver.setDualRetainDseWeights(lp_opts.retain_dse_weights);
    }
}

/// `solver` as the command line asks for it.
void configure(MipSolver& solver, const CliOptions& o, const PresolveOptions& presolve) {
    o.applyTo(solver);
    solver.setRootPresolveOptions(presolve);
    setDualOptions(solver, o.dual_simplex);
    solver.setRootLpPolicy(rootLpPolicy(o.method.lp_mode));
    solver.setSearchProfile(searchProfile(o));
    const BenchStats bench = benchStats(o);
    solver.setConflictBenchStats(bench.conflicts);
    solver.setRapidLearningBenchStats(bench.rapid_learning);
}

void logRunProfile(const CliOptions& o, const MipSolver& solver, Logger& log) {
    const Int search_threads = MipSolver::searchThreads(*o.general.num_threads);
    const SearchProfile search_profile = searchProfile(o);
    const char* parallel_mode_name = (*o.parallel.parallel_mode == ParallelMode::Deterministic)
                                         ? "deterministic"
                                         : "opportunistic";
    const char* search_profile_name = "default";
    if (search_profile == SearchProfile::Stable) {
        search_profile_name = "stable";
    } else if (search_profile == SearchProfile::Aggressive) {
        search_profile_name = "aggressive";
    }
    log.log(
        "Run profile: mode=%s seed=%llu threads=%d search=%s "
        "conflicts=%s conflict_ray_shortening=%s bound_conflict_learning_requested=%s "
        "conflict_lp_proofs=%s "
        "conflict_activity_branching_requested=%s conflict_restart_threshold=%d "
        "pre_lp_propagation=%s "
        "pre_lp_propagation_bounds=%s "
        "tree_presolve=%s tree_presolve_min_frac=%d "
        "tree_presolve_freq=%d tree_presolve_auto=%s tree_cuts=%s "
        "cut_strengthening=%s objective_propagation=%s clique_table=%s "
        "objective_integrality=%s "
        "tree_pseudocosts=%s balanced_branch_score=%s geometric_restarts_requested=%s\n",
        parallel_mode_name, static_cast<unsigned long long>(*o.general.heuristic_seed),
        search_threads, search_profile_name, *o.conflicts.conflicts_enabled ? "on" : "off",
        *o.conflicts.conflict_ray_shortening && *o.conflicts.conflicts_enabled &&
                search_threads <= 1
            ? "on"
            : "off",
        solver.getBoundConflictLearningEnabled() ? "on" : "off",
        *o.conflicts.conflict_lp_proofs && *o.conflicts.conflicts_enabled && search_threads <= 1
            ? "on"
            : "off",
        *o.branching.conflict_activity_branching ? "on" : "off",
        *o.conflicts.conflict_restart_threshold, *o.tree.pre_lp_propagation ? "on" : "off",
        *o.tree.pre_lp_propagation_bounds ? "on" : "off",
        *o.tree.tree_presolve_enabled ? "on" : "off", *o.tree.tree_presolve_min_frac,
        *o.tree.tree_presolve_depth_frequency, *o.tree.tree_presolve_auto ? "on" : "off",
        *o.cuts.tree_cuts_enabled ? "on" : "off", *o.cuts.cut_strengthening ? "on" : "off",
        *o.tree.objective_propagation ? "on" : "off", *o.root.clique_table_enabled ? "on" : "off",
        *o.tree.objective_integrality ? "on" : "off", *o.branching.tree_pseudocosts ? "on" : "off",
        *o.branching.branch_score_mode == BranchScoreMode::Balanced ? "on" : "off",
        *o.conflicts.geometric_restarts ? "on" : "off");
    if (*o.branching.branch_score_mode == BranchScoreMode::Product) {
        log.log("Reliability branch score: product\n");
    } else if (*o.branching.branch_score_mode == BranchScoreMode::Hybrid) {
        log.log("Reliability branch score: hybrid\n");
    }
}

const char* statusText(const MipResult& result) {
    if (result.status == Status::Optimal && result.gap_limit_reached) {
        return "Gap limit";
    }
    switch (result.status) {
        case Status::Optimal:
            return "Optimal";
        case Status::Infeasible:
            return "Infeasible";
        case Status::Unbounded:
            return "Unbounded";
        case Status::NodeLimit:
            return "Node limit";
        case Status::TimeLimit:
            return "Time limit";
        default:
            break;
    }
    return "Error";
}

void logConflictBench(const MipSolver& solver, const MipResult& result, const LpProblem& lp,
                      Logger& log) {
    const auto& stats = solver.getConflictStats();
    log.log("Conflict bench bounds: sense=%s input_continuous_cols=%td final=%.17g\n",
            lp.sense == Sense::Minimize ? "min" : "max",
            std::ranges::count(lp.col_type, VarType::Continuous), result.best_bound);
    log.log("Conflict bench tree: bound_learning=%d reconvergence=%d\n",
            stats.bound_conflict_learning_in_tree, stats.reconvergence_cuts_in_tree);
    if (stats.root_bound_before_tree) {
        log.log("Conflict bench root bound: %.17g\n", *stats.root_bound_before_tree);
    }
    log.log(
        "Conflict bench counters: linear_clause_checks=%llu linear_literal_checks=%llu "
        "watch_candidates=%llu "
        "watch_body_scans=%llu watch_literal_checks=%llu lp_infeasible=%d "
        "cutoff=%d combined=%d learned_1uip=%d reconvergence=%d "
        "legacy_branch_overrides=%d conflict_restarts=%d\n",
        static_cast<unsigned long long>(stats.linear_clause_checks),
        static_cast<unsigned long long>(stats.linear_literal_checks),
        static_cast<unsigned long long>(stats.watch_candidates),
        static_cast<unsigned long long>(stats.watch_body_scans),
        static_cast<unsigned long long>(stats.watch_literal_checks), stats.lp_infeasible_conflicts,
        stats.lp_cutoff_proofs_learned, stats.lp_combined_proofs_learned,
        stats.bound_conflicts_learned, stats.reconvergence_cuts_added, stats.branch_score_overrides,
        solver.getSearchStats().conflict_restarts);
    const auto& branching = solver.getBranchingStats();
    const auto& reasons = solver.getReasonWork();
    log.log(
        "Conflict bench work: reason_loads=%llu reason_bounds=%llu reason_supports=%llu "
        "reason_scanned=%llu analyzed=%llu bound_literal_checks=%llu branch_choices=%d "
        "branch_changes=%d\n",
        static_cast<unsigned long long>(reasons.loads),
        static_cast<unsigned long long>(reasons.bounds),
        static_cast<unsigned long long>(reasons.supports),
        static_cast<unsigned long long>(reasons.scanned),
        static_cast<unsigned long long>(reasons.analyzed),
        static_cast<unsigned long long>(stats.bound_literal_checks),
        branching.conflict_term_choices, branching.conflict_term_changes);
    log.log("Conflict bench back-off: nodes=%lld quiet=%lld raised=%lld reset=%lld\n",
            static_cast<long long>(stats.back_off_nodes),
            static_cast<long long>(stats.back_off_quiet),
            static_cast<long long>(stats.back_off_raised),
            static_cast<long long>(stats.back_off_reset));
    log.log("Conflict bench replays: with_reduced_costs=%d\n", stats.replays.with_reduced_costs);
}

void logRapidBench(const MipSolver& solver, const MipResult& result, Logger& log) {
    const auto& stats = solver.getSearchStats();
    log.log(
        "Rapid bench summary: restarts=%d dropped=%d promotions=%d no_incumbent=%d "
        "no_match=%d branch_eligible=%d branch_changes=%d root_branch=%d "
        "seconds=%.9g\n",
        stats.restarts, stats.restart_nodes_dropped, stats.incumbent_restart_promotions,
        stats.incumbent_restart_no_incumbent, stats.incumbent_restart_no_match,
        stats.restart_branch_eligible, stats.restart_branch_changes,
        solver.getBranchingStats().root_branch_variable, result.time_seconds);
}

/// What probing, rapid learning and the look-aheads did, for those asked for.
void logLearning(const CliOptions& o, const MipSolver& solver, Logger& log) {
    if (*o.root.systematic_probing) {
        const auto& stats = solver.getProbingStats();
        const char* allowance_report = "";
        if (o.root.root_learning_allowance.given()) {
            allowance_report =
                stats.stopped_by_learning_allowance ? " allowance_stop=1" : " allowance_stop=0";
        }
        log.log(
            "Systematic probing: down=%d up=%d rows=%llu fixings=%d implications=%d "
            "conflicts=%d tree_fixings=%llu tree_cutoffs=%llu%s\n",
            stats.branches_probed[0], stats.branches_probed[1],
            static_cast<unsigned long long>(stats.row_visits), stats.fixings_found,
            stats.implications_found, stats.checked_conflicts_published,
            static_cast<unsigned long long>(stats.tree_implication_fixings),
            static_cast<unsigned long long>(stats.tree_implication_cutoffs), allowance_report);
    }
    if (*o.root.root_rapid_learning) {
        const auto& stats = solver.getRapidLearningStats();
        constexpr auto stops = std::array{"not-run",  "exhausted", "node-limit", "row-limit",
                                          "no-yield", "deadline",  "infeasible", "allowance"};
        log.log(
            "Root rapid learning: stop=%s nodes=%d rows=%d empty_blocks=%d "
            "bounds=%llu conflicts=%d incumbents=%d rejected_proofs=%llu "
            "duplicate_conflicts=%d rejected_incumbents=%d "
            "tree_tightenings=%llu tree_cutoffs=%llu\n",
            stops[static_cast<std::size_t>(stats.stop)], stats.nodes, stats.row_visits,
            stats.empty_blocks, static_cast<unsigned long long>(stats.bounds_imported),
            stats.conflicts_imported, stats.incumbents_imported,
            static_cast<unsigned long long>(stats.proofs_rejected), stats.duplicate_conflicts,
            stats.incumbents_rejected,
            static_cast<unsigned long long>(stats.tree_conflict_tightenings),
            static_cast<unsigned long long>(stats.tree_conflict_cutoffs));
    }
    if (*o.branching.tree_branch_lookahead_probes > 0) {
#ifdef MIPX_HAS_TBB
        if (*o.general.num_threads > 1) {
            log.log("Tree branch look-ahead unavailable for parallel search\n");
        } else
#endif
        {
            const auto& stats = solver.getBranchingStats().tree_lookahead;
            log.log(
                "Tree branch look-ahead: compared=%d changes=%d lp_solves=%d "
                "lp_iterations=%d lp_work=%.6f\n",
                stats.comparisons, stats.selection_changes, stats.lp_solves, stats.lp_iterations,
                stats.lp_work_units);
        }
    }
    if (*o.root.root_lp_lookahead) {
        const auto& stats = solver.getRootLpLookaheadStats();
        constexpr auto stops =
            std::array{"not-run", "exhausted", "work-limit", "deadline", "allowance"};
        Int gains = 0;
        Int depth = 0;
        for (const auto& sample : stats.samples) {
            gains += sample.gain_per_unit.has_value();
            depth = std::max(depth, sample.branch.level);
        }
        log.log(
            "Root LP look-ahead: stop=%s depth=%d rows=%d lp_solves=%d lp_iters=%d "
            "gains=%d conflicts=%d rejected_proofs=%d duplicate_conflicts=%d "
            "root_branch=%d\n",
            stops[static_cast<std::size_t>(stats.stop)], depth, stats.row_visits, stats.lp_solves,
            stats.lp_iterations, gains, stats.conflicts_imported, stats.proofs_rejected,
            stats.duplicate_conflicts, solver.getBranchingStats().root_branch_variable);
    }
    if (o.root.root_learning_allowance.given()) {
        const auto& usage = solver.getRootLearningUsage();
        log.log("Root learning allowance: seconds=%.6f work=%llu\n", usage.seconds,
                static_cast<unsigned long long>(usage.work));
    }
    if (o.conflicts.restart_overhead_allowance.given()) {
        const auto& usage = solver.getRestartOverheadUsage();
        const auto& stats = solver.getRestartOverheadStats();
        log.log(
            "Restart overhead allowance: seconds=%.6f work=%llu skipped_budget=%llu "
            "skipped_small_frontier=%llu skipped_recent_progress=%llu\n",
            usage.seconds, static_cast<unsigned long long>(usage.work),
            static_cast<unsigned long long>(stats.skipped_budget),
            static_cast<unsigned long long>(stats.skipped_small_frontier),
            static_cast<unsigned long long>(stats.skipped_recent_progress));
    }
}

/// The statistics of the tree's nodes and branchings, for those asked for.
void logBranchStatistics(const CliOptions& o, const MipSolver& solver, Logger& log) {
    if (*o.statistics.print_det_heur_gate) {
        log.log("Deterministic tree heuristic gate openings: %llu\n",
                static_cast<unsigned long long>(solver.getSearchStats().det_heur_gate_openings));
    }
    if (*o.statistics.branch_subtree_history) {
        const auto& history = solver.getBranchSubtreeHistory();
        if (history.empty()) {
            log.log("Branch subtree history: no samples collected\n");
        }
        const auto report = [&](std::size_t column, const char* label,
                                const MipDirectionalSubtreeStats& stats) {
            if (stats.closed == 0 && stats.unqualified == 0 &&
                stats.unfinished_at_node_limit == 0) {
                return;
            }
            log.log(
                "Branch subtree column=%zu direction=%s closed=%llu nodes=%llu "
                "lp_iterations=%llu queued_prunes=%llu unqualified=%llu unfinished=%llu\n",
                column, label, static_cast<unsigned long long>(stats.closed),
                static_cast<unsigned long long>(stats.processed_nodes),
                static_cast<unsigned long long>(stats.lp_iterations),
                static_cast<unsigned long long>(stats.queued_prunes),
                static_cast<unsigned long long>(stats.unqualified),
                static_cast<unsigned long long>(stats.unfinished_at_node_limit));
        };
        for (std::size_t column = 0; column < history.size(); ++column) {
            report(column, "down", history[column].down);
            report(column, "up", history[column].up);
        }
    }
    if (*o.statistics.directional_inference) {
        const auto& columns = solver.getBranchInferenceStats();
        const auto report = [&](const char* direction, auto member) {
            MipDirectionalInferenceStats total;
            for (const auto& column : columns) {
                const auto& stats = column.*member;
                total.samples += stats.samples;
                total.tightened_columns += stats.tightened_columns;
                total.cutoffs += stats.cutoffs;
                total.skipped += stats.skipped;
            }
            const double mean = total.samples == 0 ? 0.0
                                                   : static_cast<double>(total.tightened_columns) /
                                                         static_cast<double>(total.samples);
            log.log(
                "Directional inference %s: samples=%llu mean=%.6f "
                "cutoffs=%llu skipped=%llu\n",
                direction, static_cast<unsigned long long>(total.samples), mean,
                static_cast<unsigned long long>(total.cutoffs),
                static_cast<unsigned long long>(total.skipped));
        };
        report("down", &MipBranchInferenceStats::down);
        report("up", &MipBranchInferenceStats::up);
    }
    bool print_inference_branch_coverage = *o.statistics.inference_branch_coverage;
#ifdef MIPX_HAS_TBB
    if (print_inference_branch_coverage && *o.general.num_threads > 1) {
        log.log("Inference branch coverage unavailable for parallel search\n");
        print_inference_branch_coverage = false;
    }
#endif
    if (print_inference_branch_coverage) {
        const auto& coverage = solver.getBranchInferenceCoverageStats();
        const auto report = [&](const char* name, const InferenceCoveragePath& path) {
            for (std::size_t i = 0; i < path.bands.size(); ++i) {
                const auto& band = path.bands[i];
                log.log(
                    "Inference branch coverage %s gap=%d%%: decisions=%llu "
                    "close=%llu ready=%llu favored=%llu\n",
                    name, path.kGapPercents[i], static_cast<unsigned long long>(path.decisions),
                    static_cast<unsigned long long>(band.close),
                    static_cast<unsigned long long>(band.ready),
                    static_cast<unsigned long long>(band.favored));
            }
        };
        report("reliable", coverage.reliable);
        report("fallback", coverage.fallback);
    }
}

/// What the opt-in branching scores and node order did.
void logBranchRules(const CliOptions& o, const MipSolver& solver, Logger& log) {
    if (*o.branching.inference_branch_score) {
#ifdef MIPX_HAS_TBB
        if (*o.general.num_threads > 1) {
            log.log("Inference branch score unavailable for parallel search\n");
        } else
#endif
        {
            const auto& coverage = solver.getBranchInferenceCoverageStats();
            const auto report = [&](const char* name, const InferenceCoveragePath& path) {
                log.log("Inference branch score %s: changes=%llu survived=%llu\n", name,
                        static_cast<unsigned long long>(path.selection_changes),
                        static_cast<unsigned long long>(path.surviving_changes));
            };
            report("reliable", coverage.reliable);
            report("fallback", coverage.fallback);
        }
    }
    if (*o.statistics.branch_dual_degeneracy) {
#ifdef MIPX_HAS_TBB
        if (*o.general.num_threads > 1) {
            log.log("Branch dual degeneracy unavailable for parallel search\n");
        } else
#endif
        {
            const auto& stats = solver.getBranchDualDegeneracyStats();
            log.log(
                "Branch dual degeneracy: eligible=%llu zero_reduced_cost=%llu "
                "unavailable=%llu histogram (10 deciles, then exactly 1):",
                static_cast<unsigned long long>(stats.eligible),
                static_cast<unsigned long long>(stats.zero_reduced_cost),
                static_cast<unsigned long long>(stats.unavailable));
            for (auto count : stats.histogram) {
                log.log(" %llu", static_cast<unsigned long long>(count));
            }
            log.log("\n");
        }
    }
    if (*o.statistics.branch_cutoff_stats) {
#ifdef MIPX_HAS_TBB
        if (*o.general.num_threads > 1) {
            log.log("Child LP cutoff statistics unavailable for parallel search\n");
        } else
#endif
        {
            const auto& columns = solver.getBranchCutoffStats();
            const auto report = [&](const char* name, auto member) {
                MipDirectionalCutoffStats total;
                for (const auto& column : columns) {
                    total.qualified_attempts += (column.*member).qualified_attempts;
                    total.cutoffs += (column.*member).cutoffs;
                }
                log.log("Child LP cutoffs %s: qualified_attempts=%llu cutoffs=%llu\n", name,
                        static_cast<unsigned long long>(total.qualified_attempts),
                        static_cast<unsigned long long>(total.cutoffs));
            };
            report("down", &MipBranchCutoffStats::down);
            report("up", &MipBranchCutoffStats::up);
        }
    }
    if (*o.branching.branch_cutoff_score != BranchCutoffScoreMode::Off) {
#ifdef MIPX_HAS_TBB
        if (*o.general.num_threads > 1) {
            log.log("Child cutoff branch score unavailable for parallel search\n");
        } else
#endif
        {
            const auto& stats = solver.getBranchCutoffComparisonStats();
            const auto report = [&](const char* name, const CutoffComparisonPath& path) {
                log.log(
                    "Child cutoff branch score %s: decisions=%llu ready_pairs=%llu "
                    "favored=%llu changes=%llu survived=%llu\n",
                    name, static_cast<unsigned long long>(path.decisions),
                    static_cast<unsigned long long>(path.ready_pairs),
                    static_cast<unsigned long long>(path.favored_decisions),
                    static_cast<unsigned long long>(path.selection_changes),
                    static_cast<unsigned long long>(path.surviving_changes));
            };
            report("reliable", stats.reliable);
            report("fallback", stats.fallback);
        }
    }
    if (o.tree.serial_node_policy.given()) {
        const std::string policy = o.tree.serial_node_policy.valueText();
        const auto& stats = solver.getSerialNodePolicyStats();
        if (stats.policy) {
            log.log(
                "Serial node policy %s: selected=%d closed=%d queue_pruned=%d "
                "incumbents=%d restarts=%d proof_bound_gain=%.10g proof_completed=%s\n",
                policy.c_str(), stats.nodes_selected, stats.nodes_closed,
                stats.nodes_pruned_from_queue, stats.incumbents_accepted, stats.restarts,
                stats.proof_bound_improvement, stats.proof_completed ? "yes" : "no");
        } else {
            log.log("Serial node policy %s: no serial queue processed\n", policy.c_str());
        }
    }
}

}  // namespace

int solveMip(const CliOptions& o, const LpProblem& lp, const PresolveOptions& presolve,
             Logger& log) {
    // MipSolver prints its own banner.
    MipSolver solver;
    if (o.general.objective_cutoff.given() && *o.general.verbose) {
        log.log("Objective cutoff: %.17g\n", *o.general.objective_cutoff);
    }
    configure(solver, o, presolve);
    solver.load(lp);
    const MipResult result = solver.solve();
    logRunProfile(o, solver, log);
    const char* status_text = statusText(result);
    log.log("Status: %s\n", status_text);
    if (o.general.objective_cutoff.given() && result.status == Status::Infeasible) {
        log.log(
            "No point is better than the cutoff %.17g by more than the gap tolerance "
            "(%.10g, relative); the model may have others\n",
            *o.general.objective_cutoff, *o.general.gap_tol);
    }
    // MipResult::objective defaults to 0, so a run that ends without an
    // incumbent (a limit hit first, or infeasibility) would print a
    // plausible-looking 0 (#224). Report it only with a solution.
    // An empty model solves to Optimal with no columns to report.
    const bool has_objective = !result.solution.empty() || result.status == Status::Optimal;
    if (has_objective) {
        log.log("Objective: %.10e\n", result.objective);
    } else {
        log.log("Objective: none\n");
    }
    // The solution holds the loaded columns first: linearizing SOS
    // and indicator constraints appends its own after them.
    if (!(*o.general.solution_file).empty()) {
        const bool has_point = result.solution.size() >= static_cast<std::size_t>(lp.num_cols) &&
                               !result.solution.empty();
        if (result.status == Status::Optimal && lp.num_cols > 0 && !has_point) {
            // As on the LP path: Optimal with no columns would mislead.
            std::fprintf(stderr,
                         "Error: the optimum has %zu values for %d columns; no "
                         "solution written\n",
                         result.solution.size(), static_cast<int>(lp.num_cols));
            return 1;
        }
        if (!writeSolution(*o.general.solution_file, status_text,
                           has_objective ? std::optional<double>(result.objective) : std::nullopt,
                           lp, has_point ? &result.solution : nullptr)) {
            std::fprintf(stderr, "Error: cannot write the solution to %s\n",
                         (*o.general.solution_file).c_str());
            return 1;
        }
    }
    log.log("Nodes: %d\n", result.nodes);
    log.log("LP iterations: %d\n", result.lp_iterations);
    log.log("Work units: %.2f\n", result.work_units);
    const BenchStats bench = benchStats(o);
    if (bench.conflicts) {
        logConflictBench(solver, result, lp, log);
    }
    if (bench.rapid_learning) {
        logRapidBench(solver, result, log);
    }
    logLearning(o, solver, log);
    logBranchStatistics(o, solver, log);
    logBranchRules(o, solver, log);
    log.log("Time: %.2fs\n", result.time_seconds);
    return 0;
}

}  // namespace mipx::cli
