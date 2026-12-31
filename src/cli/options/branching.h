#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct BranchingOptions : OptionGroup {
    BranchingOptions() : OptionGroup("Branching (MIP)") {}

    Option<BranchScoreMode> branch_score_mode{
        *this,
        {"--branch-score",
         "How a column's two gains make one score. hybrid adds conflict, cutoff and inference "
         "terms to the product"},
        choice<BranchScoreMode>({{"max", BranchScoreMode::LargerGain},
                                 {"balanced", BranchScoreMode::Balanced},
                                 {"product", BranchScoreMode::Product},
                                 {"hybrid", BranchScoreMode::Hybrid}},
                                {"{name} requires max, balanced, product, or hybrid"}),
        &MipSolver::getBranchScoreMode,
        &MipSolver::setBranchScoreMode};
    Option<bool> balanced_branch_score{
        *this,
        {"--[no-]balanced-branch-score", "--branch-score balanced; with no-, --branch-score max"},
        [](const MipSolver& solver) {
            return solver.getBranchScoreMode() == BranchScoreMode::Balanced;
        },
        [this](bool balanced) {
            branch_score_mode.set(balanced ? BranchScoreMode::Balanced
                                           : BranchScoreMode::LargerGain);
        }};
    Option<Int> strong_branch_reliability{
        *this,
        {"--strong-branch-reliability",
         "Samples on each side from which a column needs no strong branching"},
        Reader<Int>{"N",
                    [](const std::string& name, Words words) -> std::expected<Int, Refusal> {
                        const Int samples = std::atoi(words[0]);
                        if (samples < 1) {
                            return std::unexpected(
                                Refusal{"Error: " + name + " must be at least 1"});
                        }
                        return samples;
                    }},
        &MipSolver::getStrongBranchReliability,
        &MipSolver::setStrongBranchReliability};
    Option<bool> strong_branch_lp_budget{
        *this,
        {"--[no-]strong-branch-lp-budget",
         "Hold strong branching to a share of the search's LP iterations"},
        &MipSolver::getStrongBranchLpBudgetEnabled,
        &MipSolver::setStrongBranchLpBudgetEnabled};
    Option<ProbeStart> probe_start{
        *this,
        {"--probe-start", "What a strong branching LP takes over from the node's LP"},
        choice<ProbeStart>({{"basis", ProbeStart::Basis},
                            {"factors", ProbeStart::Factors},
                            {"factors-and-weights", ProbeStart::FactorsAndWeights}},
                           {"{name} requires basis, factors, or factors-and-weights"}),
        ProbeStart::Factors,
        &MipSolver::setProbeStart};
    Option<bool> probe_until_best_reliable{
        *this,
        {"--[no-]probe-until-best-reliable",
         "Below the root, probe until the best column is reliable. Needs "
         "--strong-branch-lp-budget"},
        &MipSolver::getProbeUntilBestReliable,
        &MipSolver::setProbeUntilBestReliable};
    Option<bool> probe_every_unreliable{
        *this,
        {"--[no-]probe-every-unreliable", "Below the root, probe every unreliable column"},
        false,
        &MipSolver::setProbeEveryUnreliable};
    Option<bool> probe_rivals{
        *this,
        {"--[no-]probe-rivals",
         "Below the root, probe the columns whose past gains may still beat the best one's"},
        false,
        &MipSolver::setProbeRivals};
    Option<bool> tighten_refuted_sides{
        *this,
        {"--[no-]tighten-refuted-sides",
         "When a probe refutes a side, tighten the bound and solve the node again"},
        false,
        &MipSolver::setTightenRefutedSidesEnabled};
    Option<bool> tree_pseudocosts{
        *this,
        {"--[no-]tree-pseudocosts", "Learn pseudocosts from solved child nodes"},
        true,
        &MipSolver::setTreePseudocostsEnabled};
    Option<Int> tree_branch_lookahead_probes{
        *this,
        {"--tree-branch-lookahead-probes",
         "LPs to look one level further at close candidates. Serial tree"},
        nonnegative("N"),
        0,
        &MipSolver::setTreeBranchLookaheadProbeCap};
    Option<bool> conflict_branch_override{
        *this,
        {"--[no-]conflict-branch-override",
         "Branch on the column of highest conflict activity. No effect with --branch-score "
         "hybrid"},
        true,
        &MipSolver::setConflictBranchOverrideEnabled};
    Option<bool> conflict_activity_branching{
        *this,
        {"--[no-]conflict-activity-branching",
         "Weigh the scores by conflict activity instead. Serial tree"},
        false,
        &MipSolver::setConflictActivityBranchingEnabled};
    Option<bool> inference_branch_score{
        *this,
        {"--inference-branch-score",
         "Prefer a near-best column whose branchings propagate more. Serial tree"},
        false,
        &MipSolver::setInferenceBranchScoreEnabled};
    Option<BranchCutoffScoreMode> branch_cutoff_score{
        *this,
        {"--branch-cutoff-score",
         "Prefer a near-best column whose branchings are cut off more. Serial tree"},
        choice<BranchCutoffScoreMode>({{"off", BranchCutoffScoreMode::Off},
                                       {"record", BranchCutoffScoreMode::RecordOnly},
                                       {"on", BranchCutoffScoreMode::Score}},
                                      {"{name} requires off, record, or on", 2}),
        BranchCutoffScoreMode::Off,
        &MipSolver::setBranchCutoffScoreMode};
    Option<bool> sos1_native_branching{*this,
                                       {"--sos1-native-branching", "Branch on SOS1 sets directly"},
                                       &MipSolver::getSos1NativeBranching,
                                       &MipSolver::setSos1NativeBranching};
    Option<bool> sos2_native_branching{*this,
                                       {"--sos2-native-branching", "Branch on SOS2 sets directly"},
                                       &MipSolver::getSos2NativeBranching,
                                       &MipSolver::setSos2NativeBranching};
    Option<bool> sos2_adjacent_intervals{
        *this,
        {"--sos2-adjacent-intervals", "Model SOS2 sets with one binary per interval"},
        &MipSolver::getSos2AdjacentIntervals,
        &MipSolver::setSos2AdjacentIntervals};
    Option<bool> sos2_propagation{
        *this,
        {"--sos2-propagation", "Fix columns outside a native SOS2 set's support"},
        &MipSolver::getSos2Propagation,
        &MipSolver::setSos2Propagation};
};

}  // namespace mipx::cli
