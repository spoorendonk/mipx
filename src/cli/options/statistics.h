#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct StatisticsOptions : OptionGroup {
    StatisticsOptions() : OptionGroup("Output for experiments") {}

    Option<bool> log_incumbents{*this,
                                {"--log-incumbents", "Log each new incumbent"},
                                false,
                                &MipSolver::setIncumbentLogEnabled};
    Option<bool> print_backend{
        *this,
        {"--print-backend", "Print the backend that solved the LP, under --quiet too"},
        false};
    // The solve passes these two on, with --verbose and one thread only.
    Option<bool> print_conflict_bench_stats{
        *this, {"--print-conflict-bench-stats", "Print conflict counters. Serial tree"}, false};
    Option<bool> print_rapid_learning_bench_stats{
        *this,
        {"--print-rapid-learning-bench-stats",
         "Print counters of --root-rapid-learning. Serial tree"},
        false};
    Option<bool> print_det_heur_gate{
        *this,
        {"--print-det-heur-gate", "Print how often the deterministic heuristics ran"},
        false};
    Option<bool> directional_inference{
        *this,
        {"--directional-inference", "Measure the propagation of each child. Serial tree"},
        false,
        &MipSolver::setDirectionalInferenceEnabled};
    Option<bool> branch_subtree_history{
        *this,
        {"--branch-subtree-history", "Record the size of closed subtrees. Serial tree"},
        false,
        &MipSolver::setBranchSubtreeHistoryEnabled};
    Option<bool> inference_branch_coverage{
        *this,
        {"--inference-branch-coverage",
         "Measure how many candidates have propagation samples. Serial tree"},
        false,
        &MipSolver::setInferenceBranchCoverageEnabled};
    Option<bool> branch_cutoff_stats{
        *this,
        {"--branch-cutoff-stats", "Count the children that are cut off. Serial tree"},
        false,
        &MipSolver::setBranchCutoffStatsEnabled};
    Option<bool> branch_dual_degeneracy{
        *this,
        {"--branch-dual-degeneracy", "Measure dual degeneracy at branchings. Serial tree"},
        false,
        &MipSolver::setBranchDualDegeneracyEnabled};
};

}  // namespace mipx::cli
