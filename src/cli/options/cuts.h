#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

#include <charconv>

namespace mipx::cli {

/// Cutting planes (MIP). A root cut limit not given stays what the effort mode
/// takes by default, so --cut-effort comes before them.
struct CutOptions : OptionGroup {
    CutOptions() : OptionGroup("Cutting planes (MIP)") {}

    Option<bool> cuts_enabled{*this,
                              {"--[no-]cuts", "Cutting planes"},
                              &MipSolver::getCutsEnabled,
                              &MipSolver::setCutsEnabled};
    Option<CutEffortMode> cut_effort{
        *this,
        {"--cut-effort", "Cut limits and families. auto drops a family that does not pay"},
        choice<CutEffortMode>({{"conservative", CutEffortMode::Conservative},
                               {"auto", CutEffortMode::Auto},
                               {"aggressive", CutEffortMode::Aggressive}},
                              {"{name} requires conservative, auto, or aggressive"}),
        &MipSolver::getCutEffortMode,
        &MipSolver::setCutEffortMode};
    Option<Int> root_cut_rounds{
        *this,
        {"--root-cut-rounds", "Most cut rounds at the root. 0 is the cut effort's limit",
         "by model size"},
        nonnegative("N"),
        [](const MipSolver& solver) { return solver.getRootCutLimits().rounds; },
        [](MipSolver& solver, Int rounds) {
            RootCutLimits limits = solver.getRootCutLimits();
            limits.rounds = rounds;
            solver.setRootCutLimits(limits);
        }};
    Option<Int> root_cuts_per_round{
        *this,
        {"--root-cuts-per-round",
         "Most cuts per root round, with --no-root-cut-orthogonal-selection. 0 is the cut "
         "effort's limit"},
        nonnegative("N"),
        [](const MipSolver& solver) { return solver.getRootCutLimits().cuts_per_round; },
        [](MipSolver& solver, Int cuts) {
            RootCutLimits limits = solver.getRootCutLimits();
            limits.cuts_per_round = cuts;
            solver.setRootCutLimits(limits);
        }};
    Option<Int> root_cuts_per_family{
        *this,
        {"--root-cuts-per-family",
         "Most cuts of one family per root round, with --no-root-cut-orthogonal-selection. 0 "
         "is the cut effort's limit"},
        nonnegative("N"),
        [](const MipSolver& solver) { return solver.getRootCutLimits().cuts_per_family; },
        [](MipSolver& solver, Int cuts) {
            RootCutLimits limits = solver.getRootCutLimits();
            limits.cuts_per_family = cuts;
            solver.setRootCutLimits(limits);
        }};
    Option<Real> root_cut_time_share{
        *this,
        {"--root-cut-time-share",
         "Start root rounds after the first only within this share of the time limit. 0 is no "
         "limit"},
        Reader<Real>{"F",
                     [](const std::string& name, Words words) -> std::expected<Real, Refusal> {
                         const std::string_view text = words[0];
                         const char* end = text.data() + text.size();
                         Real share = -1.0;
                         const auto [parsed, ec] = std::from_chars(text.data(), end, share);
                         if (ec != std::errc{} || parsed != end ||
                             !(share >= 0.0 && share <= 1.0)) {
                             return std::unexpected(Refusal{name + " requires a number in [0, 1]"});
                         }
                         return share;
                     }},
        [](const MipSolver& solver) { return solver.getRootCutLimits().time_share; },
        [](MipSolver& solver, Real share) {
            RootCutLimits limits = solver.getRootCutLimits();
            limits.time_share = share;
            solver.setRootCutLimits(limits);
        }};
    Option<bool> root_cut_orthogonal_selection{
        *this,
        {"--[no-]root-cut-orthogonal-selection",
         "Install the violated root cuts that are nearly orthogonal to each other, best first"},
        &MipSolver::getRootCutOrthogonalSelection,
        &MipSolver::setRootCutOrthogonalSelection};
    Option<bool> root_cut_recheck{*this,
                                  {"--[no-]root-cut-recheck",
                                   "Rank cuts not yet installed again each round, with "
                                   "--no-root-cut-orthogonal-selection"},
                                  &MipSolver::getRootCutRecheck,
                                  &MipSolver::setRootCutRecheck};
    Option<bool> root_cut_retry_backoff{
        *this,
        {"--[no-]root-cut-retry-backoff",
         "Wait twice as long after each failed retry of a dropped cut family"},
        &MipSolver::getRootCutRetryBackoff,
        &MipSolver::setRootCutRetryBackoff};
    Option<bool> root_cut_removal{
        *this,
        {"--[no-]root-cut-removal",
         "Take slack root cuts out of the LP and put them back where violated. One thread only"},
        &MipSolver::getRootCutRemoval,
        &MipSolver::setRootCutRemoval};
    Option<bool> root_cut_cost_perturbation{
        *this,
        {"--[no-]root-cut-cost-perturbation",
         "Perturb costs at the start of the LP solves after root cuts"},
        &MipSolver::getRootCutCostPerturbation,
        &MipSolver::setRootCutCostPerturbation};
    Option<bool> root_cut_stall_cost_perturbation{
        *this,
        {"--[no-]root-cut-stall-cost-perturbation",
         "Perturb costs in those solves only once they stall"},
        &MipSolver::getRootCutStallCostPerturbation,
        &MipSolver::setRootCutStallCostPerturbation};
    Option<bool> cut_strengthening{
        *this,
        {"--[no-]cut-strengthening", "Tighten cut coefficients against the global bounds"},
        &MipSolver::getCutStrengthening,
        &MipSolver::setCutStrengthening};
    Option<bool> implied_integer_cuts{
        *this,
        {"--[no-]implied-integer-cuts",
         "Cuts treat a continuous column as integer if an equation makes it whole"},
        &MipSolver::getImpliedIntegerCuts,
        &MipSolver::setImpliedIntegerCuts};
    Option<bool> path_cuts{
        *this,
        {"--[no-]path-cuts", "CMIR and path mixing cuts from paths of rows at the root"},
        [](const MipSolver& solver) { return solver.getCutFamilyConfig().path; },
        &MipSolver::setPathCuts};
    Option<bool> tableau_cuts{
        *this,
        {"--[no-]tableau-cuts", "Cover and CMIR cuts from simplex tableau rows at the root"},
        [](const MipSolver& solver) { return solver.getCutFamilyConfig().tableau; },
        &MipSolver::setTableauCuts};
    Option<bool> clique_search{
        *this,
        {"--[no-]clique-search", "Clique cuts from a search of the conflict graph"},
        [](const MipSolver& solver) { return solver.getCutFamilyConfig().clique_search; },
        &MipSolver::setCliqueSearch};
    Option<bool> row_variable_bounds{
        *this,
        {"--[no-]row-variable-bounds",
         "Give the separators variable bounds read from rows, as x <= 384 y"},
        &MipSolver::getRowVariableBounds,
        &MipSolver::setRowVariableBounds};
    Option<bool> root_flow_cover{*this,
                                 {"--root-flow-cover", "Flow cover cuts at the root"},
                                 &MipSolver::getRootFlowCoverEnabled,
                                 &MipSolver::setRootFlowCoverEnabled};
    Option<bool> root_aggregate_cuts{
        *this,
        {"--root-aggregate-cuts", "CMIR and mixed cover cuts from single rows at the root"},
        &MipSolver::getRootAggregateCuts,
        &MipSolver::setRootAggregateCuts};
    Option<bool> cmir_delta_search{*this,
                                   {"--cmir-delta-search", "Try more divisors in CMIR cuts"},
                                   false,
                                   &MipSolver::setCmirDeltaSearch};
    Option<bool> modk_aggregation{
        *this,
        {"--modk-aggregation", "Mod-k cuts from sums of rows at the root"},
        [](const MipSolver& solver) { return solver.getCutFamilyConfig().mod_k_aggregation; },
        &MipSolver::setModKAggregation};
    Option<bool> cutgen_covers{
        *this,
        {"--cutgen-covers",
         "Lifted covers too from the rows of --cmir-delta-search, --modk-aggregation and "
         "--path-cuts"},
        false,
        &MipSolver::setCutGenerationCovers};
    Option<bool> implbd_probing{
        *this,
        {"--implbd-probing", "Probe fractional binary columns at the root for implied bound cuts"},
        false,
        &MipSolver::setImpliedBoundProbing};
    Option<bool> root_cut_propagation{
        *this,
        {"--root-cut-propagation", "Propagate rows and cuts between root cut rounds"},
        &MipSolver::getRootCutPropagationEnabled,
        &MipSolver::setRootCutPropagationEnabled};
    Option<bool> root_cut_inference{
        *this,
        {"--root-cut-inference",
         "Propagate rows and cuts for implied bound cuts, with the cliques of --clique-table "
         "and the implications of --probing or --systematic-probing"},
        &MipSolver::getRootCutInferenceEnabled,
        &MipSolver::setRootCutInferenceEnabled};
    Option<bool> root_inactive_cut_propagation{
        *this,
        {"--root-inactive-cut-propagation", "Propagate cuts that are not in the LP too"},
        &MipSolver::getRootInactiveCutPropagationEnabled,
        &MipSolver::setRootInactiveCutPropagationEnabled};
    Option<Int> root_cut_propagation_row_budget{
        *this,
        {"--root-cut-propagation-row-budget",
         "Row visits of that propagation in all. 0 is no limit"},
        nonnegative("N"),
        &MipSolver::getRootCutPropagationRowBudget,
        &MipSolver::setRootCutPropagationRowBudget};
    Option<bool> propagation_scheduler{
        *this,
        {"--propagation-scheduler", "Propagate first what tightens most per unit of work"},
        &MipSolver::getPropagationSchedulerEnabled,
        &MipSolver::setPropagationSchedulerEnabled};
    Option<bool> root_cutoff_feedback{
        *this,
        {"--root-cutoff-feedback", "Use bounds that the incumbent implies in separation"},
        &MipSolver::getRootCutoffFeedbackEnabled,
        &MipSolver::setRootCutoffFeedbackEnabled};
    Option<bool> tree_cuts_enabled{*this,
                                   {"--[no-]tree-cuts", "Cuts at tree nodes"},
                                   &MipSolver::getTreeCutsEnabled,
                                   &MipSolver::setTreeCutsEnabled};
    Option<bool> tree_cut_propagation{
        *this,
        {"--tree-cut-propagation", "Propagate the new --tree-cuts and solve again"},
        &MipSolver::getTreeCutPropagationEnabled,
        &MipSolver::setTreeCutPropagationEnabled};
    Option<bool> node_cuts{
        *this,
        {"--[no-]node-cuts",
         "Globally valid path cuts at tree nodes. One thread only; off with --tree-cuts, or "
         "with --reconvergence-cuts on a model with integer columns only"},
        &MipSolver::getNodeCuts,
        &MipSolver::setNodeCuts};
    Option<bool> node_tableau_cuts{
        *this,
        {"--[no-]node-tableau-cuts", "Tableau cuts there too, with --node-cuts"},
        &MipSolver::getNodeTableauCuts,
        &MipSolver::setNodeTableauCuts};
};

}  // namespace mipx::cli
