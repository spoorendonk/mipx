#pragma once

#include "../option.h"
#include "mipx/heuristic_runtime.h"

#include <charconv>
#include <cmath>

namespace mipx::cli {

struct HeuristicOptions : OptionGroup {
    HeuristicOptions() : OptionGroup("Primal heuristics (MIP)") {}

    Option<bool> pre_root_fj{*this,
                             {"--[no-]pre-root-fj", "Feasibility jump before the root LP"},
                             &MipSolver::getPreRootFeasibilityJumpEnabled,
                             &MipSolver::setPreRootFeasibilityJumpEnabled};
    Option<Int> pre_root_fj_fresh_retries{
        *this,
        {"--pre-root-fj-fresh-retries", "More searches while it finds no point"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getPreRootFeasibilityJumpFreshRetries,
        &MipSolver::setPreRootFeasibilityJumpFreshRetries};
    Option<Int> pre_root_fj_fresh_work{
        *this,
        {"--pre-root-fj-fresh-work", "Work of each of those searches, times the matrix nonzeros"},
        integer("N", "a positive integer", 1),
        &MipSolver::getPreRootFeasibilityJumpFreshWork,
        &MipSolver::setPreRootFeasibilityJumpFreshWork};
    Option<Int> pre_root_fj_objective_work{
        *this,
        {"--pre-root-fj-objective-work",
         "Work to spend without a better point after the first, times the matrix nonzeros. 0 "
         "stops at the first"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getPreRootFeasibilityJumpObjectiveWork,
        &MipSolver::setPreRootFeasibilityJumpObjectiveWork};
    Option<bool> pre_root_local_mip{
        *this,
        {"--[no-]pre-root-local-mip",
         "LocalMIP, a local search, before the root LP when the jump finds no point"},
        &MipSolver::getPreRootLocalMipEnabled,
        &MipSolver::setPreRootLocalMipEnabled};
    Option<Int> pre_root_local_mip_work{
        *this,
        {"--pre-root-local-mip-work",
         "Its work limit, in millions of nonzeros visited, and at most 200000 visits a nonzero"},
        integer("N", "a positive integer", 1),
        &MipSolver::getPreRootLocalMipWork,
        &MipSolver::setPreRootLocalMipWork};
    Option<bool> pre_root_local_mip_improve{
        *this,
        {"--[no-]pre-root-local-mip-improve",
         "Run it from the best point too, for a better one. Needs --pre-root-local-mip"},
        &MipSolver::getPreRootLocalMipImprove,
        &MipSolver::setPreRootLocalMipImprove};
    Option<bool> pre_root_set_search{
        *this,
        {"--[no-]pre-root-set-search",
         "A local search for set covering and partitioning models before the root LP, for a "
         "first point or a better one"},
        &MipSolver::getPreRootSetSearchEnabled,
        &MipSolver::setPreRootSetSearchEnabled};
    Option<Int> pre_root_set_search_work{
        *this,
        {"--pre-root-set-search-work",
         "Its work limit, in millions of nonzeros visited, and at most 30000 visits a nonzero "
         "and a tenth of the time left"},
        integer("N", "a positive integer", 1),
        &MipSolver::getPreRootSetSearchWork,
        &MipSolver::setPreRootSetSearchWork};
    Option<bool> gpu_improve{
        *this,
        {"--[no-]gpu-improve",
         "Search for better points on the GPU beside the solve, from its first point on. Needs "
         "a build with Metal; runs do not repeat exactly without --gpu-improve-repeatable"},
        &MipSolver::getGpuImproveEnabled,
        &MipSolver::setGpuImproveEnabled};
    Option<bool> gpu_improve_lp_points{
        *this,
        {"--[no-]gpu-improve-lp-points",
         "Start that search from LP points of the root and the tree too. Needs --gpu-improve"},
        &MipSolver::getGpuImproveLpPointsEnabled,
        &MipSolver::setGpuImproveLpPointsEnabled};
    Option<bool> gpu_improve_repeatable{
        *this,
        {"--[no-]gpu-improve-repeatable",
         "Let that search and the solve take turns, so that a run that ends before its time "
         "limit repeats on the same device. Not with --parallel-mode opportunistic"},
        &MipSolver::getGpuImproveRepeatable,
        &MipSolver::setGpuImproveRepeatable};
    Option<bool> loaded_fj{
        *this,
        {"--[no-]loaded-fj",
         "Feasibility jump on the model before presolve too. Needs --presolve and "
         "--pre-root-fj"},
        &MipSolver::getFeasibilityJumpBeforePresolve,
        &MipSolver::setFeasibilityJumpBeforePresolve};
    Option<bool> pre_root_lpfree{
        *this,
        {"--[no-]pre-root-lpfree", "LP-free heuristics before the root LP"},
        &MipSolver::getPreRootLpFreeEnabled,
        &MipSolver::setPreRootLpFreeEnabled};
    Option<bool> pre_root_lplight{
        *this,
        {"--[no-]pre-root-lplight", "Heuristics with few LP iterations before the root LP"},
        &MipSolver::getPreRootLpLightEnabled,
        &MipSolver::setPreRootLpLightEnabled};
    Option<Real> pre_root_work{*this,
                               {"--pre-root-work", "Work limit of those two"},
                               lenientNumber("W", 1.0),
                               5.0e4,
                               &MipSolver::setPreRootLpFreeWorkBudget};
    Option<Int> pre_root_rounds{*this,
                                {"--pre-root-rounds", "Most rounds of those two"},
                                lenientInteger("N", 1),
                                24,
                                &MipSolver::setPreRootLpFreeMaxRounds};
    Option<bool> pre_root_no_early_stop{
        *this,
        {"--pre-root-no-early-stop", "Run those rounds even when they bring nothing"},
        false,
        [](MipSolver& solver, bool run_on) { solver.setPreRootLpFreeEarlyStop(!run_on); }};
    Option<bool> pre_root_portfolio{
        *this,
        {"--pre-root-portfolio",
         "Pick among those two's heuristics by their success. Fixed order on more than one "
         "thread in the deterministic mode"},
        &MipSolver::getPreRootPortfolioEnabled,
        &MipSolver::setPreRootPortfolioEnabled};
    Action pre_root_fixed{
        *this,
        {"--pre-root-fixed", "Run them in a fixed order instead", showValue(!*pre_root_portfolio)},
        [this] { pre_root_portfolio.set(false); }};
    Option<Int> root_feasjump_restarts{
        *this,
        {"--root-feasjump-restarts", "Feasibility jump passes after the root LP, 0 to 4"},
        integer("N",
                "an integer from 0 to " +
                    showValue(HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts),
                0, HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts),
        &MipSolver::getRootFeasibilityJumpRestarts,
        &MipSolver::setRootFeasibilityJumpRestarts};
    Option<Int> root_lp_rounding_iterations{
        *this,
        {"--root-lp-rounding-iterations",
         "Iterations of each LP that completes a rounding at the root. 0 skips the heuristic"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getRootLpRoundingIterLimit,
        &MipSolver::setRootLpRoundingIterLimit};
    Option<bool> root_central_rounding{
        *this,
        {"--[no-]root-central-rounding",
         "Without a point, round the LP's analytic centre before the root LP, and from the "
         "LP's optimum towards it after"},
        &MipSolver::getRootCentralRoundingEnabled,
        &MipSolver::setRootCentralRoundingEnabled};
    Option<Int> root_heur_max_int_inf{
        *this,
        {"--root-heur-max-int-inf",
         "Run the root's LP heuristics with at most this many fractional columns"},
        lenientInteger("N", 1),
        12};
    Option<Int> root_heur_max_int_vars{
        *this,
        {"--root-heur-max-int-vars", "And with at most this many integer columns"},
        lenientInteger("N", 1),
        96,
        [this](MipSolver& solver, Int most_columns) {
            solver.setRootHeuristicThresholds(*root_heur_max_int_inf, most_columns);
        }};
    Option<bool> concurrent_root_heuristics{
        *this,
        {"--concurrent-root-heuristics", "Run the root heuristics on --threads threads"},
        false,
        &MipSolver::setConcurrentRootHeuristics};
    Option<bool> root_submip{
        *this,
        {"--[no-]root-submip", "Neighbourhood searches by sub-MIP after the root"},
        &MipSolver::getRootSubMipsEnabled,
        &MipSolver::setRootSubMipsEnabled};
    Option<bool> submip_rens{
        *this,
        {"--[no-]submip-rens",
         "The RENS sub-MIP alone, with --no-root-submip and without an incumbent"},
        &MipSolver::getSubMipRensEnabled,
        &MipSolver::setSubMipRensEnabled};
    Option<bool> submip_rins{
        *this,
        {"--[no-]submip-rins",
         "RINS sub-MIPs at the nodes of a tree on one thread. Off with --no-root-submip"},
        &MipSolver::getSubMipRinsEnabled,
        &MipSolver::setSubMipRinsEnabled};
    Option<bool> submip_rins_own_allowance{
        *this,
        {"--[no-]submip-rins-own-allowance",
         "Leave the root sub-MIPs' iterations out of the limit of --submip-rins"},
        &MipSolver::getSubMipRinsOwnAllowance,
        &MipSolver::setSubMipRinsOwnAllowance};
    Option<bool> submip_rins_iteration_limit{
        *this,
        {"--[no-]submip-rins-iteration-limit", "End a RINS sub-MIP once it has used up that limit"},
        &MipSolver::getSubMipRinsIterationLimit,
        &MipSolver::setSubMipRinsIterationLimit};
    Option<Int> submip_stall_nodes{
        *this,
        {"--submip-stall-nodes",
         "End a sub-MIP after this many nodes without a better estimate. 0 is no limit"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getSubMipStallNodes,
        &MipSolver::setSubMipStallNodes};
    Option<Int> submip_plunge_depth{
        *this,
        {"--submip-plunge-depth",
         "Nodes to dive after a branching in the sub-MIPs, with or without an incumbent. 0 is "
         "off"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getSubMipPlungeDepth,
        &MipSolver::setSubMipPlungeDepth};
    Option<Int> nested_submip_cut_rounds{
        *this,
        {"--nested-submip-cut-rounds",
         "Root cut rounds of sub-MIPs inside sub-MIPs, with path cuts and near-orthogonal "
         "selection. 0 gives them the cut loop of the other sub-MIPs. Only with "
         "--submip-defaults-share 0"},
        integer("N", "a non-negative integer", 0),
        &MipSolver::getNestedSubMipCutRounds,
        &MipSolver::setNestedSubMipCutRounds};
    Option<Real> submip_defaults_share{
        *this,
        {"--submip-defaults-share",
         "Give the root, RINS and nested sub-MIPs the root cuts, all but tableau cuts, the "
         "reductions and the branching rule of a whole solve, all but "
         "--probe-until-best-reliable. They build no clique table above 2000 binary columns. "
         "Their root cuts may use S times the work of the search so far, and at least 20 "
         "units. 0 is off"},
        Reader<Real>{
            "S",
            [](const std::string& name, Words words) -> std::expected<Real, Refusal> {
                const std::string_view text = words[0];
                const char* end = text.data() + text.size();
                Real share = -1.0;
                const auto [parsed, ec] = std::from_chars(text.data(), end, share);
                if (ec != std::errc{} || parsed != end || !(share >= 0.0 && std::isfinite(share))) {
                    return std::unexpected(Refusal{name + " requires a non-negative number"});
                }
                return share;
            }},
        &MipSolver::getSubMipDefaultsShare,
        &MipSolver::setSubMipDefaultsShare};
};

}  // namespace mipx::cli
