#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

/// "FRACTION WORK": a share of the time limit and a work limit.
Reader<MipOverheadLimit> overheadLimit();

struct RootOptions : OptionGroup {
    RootOptions() : OptionGroup("Probing, restarts and learning at the root (MIP)") {}

    Option<bool> clique_table_enabled{
        *this,
        {"--[no-]clique-table", "Conflict graph and clique table of the binary columns"},
        &MipSolver::isCliqueTableEnabled,
        &MipSolver::setCliqueTableEnabled};
    Option<Int> clique_max_binaries{
        *this,
        {"--clique-max-binaries",
         "Most binary columns for the clique table. With --no-node-clique-propagation take "
         "2000: each step of a sub-MIP dive then reads the whole table"},
        lenientInteger("N", 0, std::numeric_limits<Int>::max()),
        &MipSolver::getCliqueMaxBinaries,
        &MipSolver::setCliqueMaxBinaries};
    Option<bool> clique_table_probing{
        *this,
        {"--[no-]clique-table-probing",
         "Add to the clique table what presolve's probing found, and clique cuts with "
         "complemented columns"},
        &MipSolver::getCliqueTableProbing,
        &MipSolver::setCliqueTableProbing};
    Option<bool> node_clique_propagation{*this,
                                         {"--[no-]node-clique-propagation",
                                          "Propagate the clique table at every node before its LP"},
                                         &MipSolver::getNodeCliquePropagation,
                                         &MipSolver::setNodeCliquePropagation};
    Option<bool> cutoff_probing{
        *this,
        {"--[no-]cutoff-probing",
         "Probe fractional binary columns under the incumbent's cutoff after the root"},
        &MipSolver::getCutoffProbing,
        &MipSolver::setCutoffProbing};
    Option<std::uint64_t> cutoff_probing_work{
        *this,
        {"--cutoff-probing-work", "Work limit of --cutoff-probing. 0 is no limit"},
        lenientUnsigned("N"),
        &MipSolver::getCutoffProbingWorkLimit,
        &MipSolver::setCutoffProbingWorkLimit};
    Option<bool> cutoff_probing_continuous{
        *this,
        {"--[no-]cutoff-probing-continuous-bounds",
         "Keep the bounds that --cutoff-probing finds for continuous columns, and restart once "
         "when they make the big-Ms enough smaller"},
        &MipSolver::getCutoffProbingContinuousBounds,
        &MipSolver::setCutoffProbingContinuousBounds};
    Option<bool> root_restart{
        *this,
        {"--[no-]root-restart",
         "Presolve and solve again, once, when the root fixes enough integer columns"},
        &MipSolver::getRootRestart,
        &MipSolver::setRootRestart};
    Option<bool> early_root_restart{
        *this,
        {"--early-root-restart", "Test for a restart before the root cut loop too"},
        false,
        &MipSolver::setEarlyRootRestart};
    Option<bool> restart_cuts{*this,
                              {"--[no-]restart-cuts", "Carry violated cuts over a --root-restart"},
                              &MipSolver::getRestartCuts,
                              &MipSolver::setRestartCuts};
    Option<bool> root_fixing_after_heuristics{
        *this,
        {"--root-fixing-after-heuristics",
         "Fix columns by the cutoff before the root sub-MIPs too"},
        false,
        &MipSolver::setRootFixingAfterHeuristics};
    Option<bool> probing_enabled{*this,
                                 {"--[no-]probing", "Probe binary columns at the root"},
                                 false,
                                 &MipSolver::setProbingEnabled};
    Option<Int> probing_rounds{*this,
                               {"--probing-rounds", "Rounds of --probing"},
                               lenientInteger("N", 1),
                               &MipSolver::getProbingMaxRounds,
                               &MipSolver::setProbingMaxRounds};
    Option<Int> probing_probes{*this,
                               {"--probing-probes", "Probes per round of --probing"},
                               lenientInteger("N", 1),
                               &MipSolver::getProbingMaxProbesPerRound,
                               &MipSolver::setProbingMaxProbesPerRound};
    Option<Real> probing_time{*this,
                              {"--probing-time", "Time limit of --probing, in seconds"},
                              lenientNumber("S", 0.1),
                              &MipSolver::getProbingTimeLimit,
                              &MipSolver::setProbingTimeLimit};
    Option<std::uint64_t> probing_work{
        *this,
        {"--probing-work", "Work limit of --probing. 0 is no limit"},
        Reader<std::uint64_t>{
            "N",
            [](const std::string&, Words words) -> std::expected<std::uint64_t, Refusal> {
                return static_cast<std::uint64_t>(std::max<long long>(0, std::atoll(words[0])));
            }},
        &MipSolver::getProbingWorkLimit,
        &MipSolver::setProbingWorkLimit};
    Option<bool> probing_implications{
        *this,
        {"--[no-]probing-implications", "Use the implications of --probing in the tree"},
        &MipSolver::getProbingImplications,
        &MipSolver::setProbingImplications};
    Option<bool> probing_vubs{
        *this,
        {"--[no-]probing-vubs", "Use the variable bounds of --probing in cuts"},
        &MipSolver::getProbingVariableBounds,
        &MipSolver::setProbingVariableBounds};
    Option<bool> systematic_probing{
        *this,
        {"--[no-]systematic-probing",
         "Probe binary columns once in column order, in place of --probing"},
        false,
        &MipSolver::setSystematicProbingEnabled};
    Option<Int> systematic_probing_pairs{
        *this,
        {"--systematic-probing-pairs", "Columns --systematic-probing probes at most"},
        integer("N", "a positive integer", 1),
        &MipSolver::getSystematicProbingMaxPairs,
        &MipSolver::setSystematicProbingMaxPairs};
    Option<Int> systematic_probing_rows{
        *this,
        {"--systematic-probing-rows", "Row visits per probe of --systematic-probing"},
        integer("N", "a positive integer", 1),
        &MipSolver::getSystematicProbingRowsPerBranch,
        &MipSolver::setSystematicProbingRowsPerBranch};
    Option<bool> root_rapid_learning{
        *this,
        {"--[no-]root-rapid-learning",
         "Search with propagation alone before the root LP, for bounds and conflicts"},
        false,
        &MipSolver::setRootRapidLearningEnabled};
    Option<Int> rapid_learning_nodes{
        *this,
        {"--root-rapid-learning-nodes", "Nodes of --root-rapid-learning. 0 skips it"},
        nonnegative("N"),
        &MipSolver::getRootRapidLearningMaxNodes,
        &MipSolver::setRootRapidLearningMaxNodes};
    Option<Int> rapid_learning_rows{
        *this,
        {"--root-rapid-learning-rows", "Row visits of --root-rapid-learning. 0 skips it"},
        nonnegative("N"),
        &MipSolver::getRootRapidLearningRowBudget,
        &MipSolver::setRootRapidLearningRowBudget};
    Option<bool> root_lp_lookahead{
        *this,
        {"--[no-]root-lp-lookahead", "Probe short branching paths with LPs at the root"},
        false,
        &MipSolver::setRootLpLookaheadEnabled};
    Option<Int> root_lp_lookahead_depth{
        *this,
        {"--root-lp-lookahead-depth", "Depth of --root-lp-lookahead"},
        Reader<Int>{"2|3",
                    [](const std::string& name, Words words) -> std::expected<Int, Refusal> {
                        const auto depth = nonnegative("N").read(name, words);
                        if (depth && *depth != 2 && *depth != 3) {
                            return std::unexpected(Refusal{name + " requires 2 or 3"});
                        }
                        return depth;
                    }},
        &MipSolver::getRootLpLookaheadDepth,
        &MipSolver::setRootLpLookaheadDepth};
    Option<Int> root_lp_lookahead_work{
        *this,
        {"--root-lp-lookahead-work", "Work limit of --root-lp-lookahead. 0 skips it"},
        nonnegative("N"),
        &MipSolver::getRootLpLookaheadWork,
        &MipSolver::setRootLpLookaheadWork};
    Option<MipOverheadLimit> root_learning_allowance{
        *this,
        {"--root-learning-allowance",
         "Let --systematic-probing, --root-rapid-learning and --root-lp-lookahead together "
         "take this share of the time limit, or this work without a limit",
         "off"},
        overheadLimit(),
        kUnset,
        &MipSolver::setRootLearningAllowance};
};

}  // namespace mipx::cli
