#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"
#include "root.h"

#include <cmath>
#include <string_view>

namespace mipx::cli {

struct ConflictOptions : OptionGroup {
    ConflictOptions() : OptionGroup("Conflicts and restarts in the tree (MIP)") {}

    Option<bool> conflicts_enabled{*this,
                                   {"--[no-]conflicts", "Learn conflicts from infeasible nodes"},
                                   true,
                                   &MipSolver::setConflictsEnabled};
    Option<bool> conflict_watches{
        *this,
        {"--[no-]conflict-watches",
         "Find the learned conflicts that act at a node by its changed bounds, once there are "
         "enough to be worth it. The same search, unless a work limit counts the conflicts "
         "read. One thread only"},
        false,
        &MipSolver::setConflictWatchesEnabled};
    Option<bool> conflict_back_off{
        *this,
        {"--[no-]conflict-back-off",
         "Learn conflicts at fewer nodes while they give little. Serial tree"},
        false,
        &MipSolver::setConflictBackOffEnabled};
    Option<bool> bound_conflict_learning{
        *this,
        {"--[no-]bound-conflict-learning",
         "Learn 1-UIP conflicts of bound changes. More than one thread needs "
         "--parallel-conflicts"},
        &MipSolver::getBoundConflictLearningEnabled,
        &MipSolver::setBoundConflictLearningEnabled};
    Option<bool> conflict_replay{
        *this,
        {"--[no-]conflict-replay",
         "Propagate a failed node again without the bounds of --inherit-bounds, if no 1-UIP "
         "conflict can be learned with them. More than one thread needs --parallel-conflicts"},
        false,
        &MipSolver::setConflictReplayEnabled};
    Option<bool> node_propagation_loop{
        *this,
        {"--[no-]node-propagation-loop",
         "Propagate rows and learned conflicts in turn before a node's LP, and keep the bounds. "
         "Needs --bound-conflict-learning, and --parallel-conflicts on more than one thread. No "
         "effect where --reconvergence-cuts works"},
        true,
        &MipSolver::setNodePropagationLoopEnabled};
    /// Negative is no limit.
    Option<Int> conflict_max_age{
        *this,
        {"--conflict-max-age",
         "Drop a learned conflict after more than N nodes without use; none for no limit"},
        Reader<Int>{"N",
                    [](const std::string& name, Words words) -> std::expected<Int, Refusal> {
                        if (std::string_view(words[0]) == "none") {
                            return -1;
                        }
                        return nonnegative("N").read(name, words);
                    }},
        &MipSolver::getConflictMaxAge,
        &MipSolver::setConflictMaxAge};
    Option<Int> conflict_pool_size{
        *this,
        {"--conflict-pool-size",
         "Hold at most N learned conflicts. A large pool costs time at every node, less with "
         "--conflict-watches"},
        integer("N", "a positive integer", 1),
        &MipSolver::getConflictPoolSize,
        &MipSolver::setConflictPoolSize};
    Option<bool> conflict_ray_shortening{
        *this,
        {"--[no-]conflict-ray-shortening", "Shorten conflicts with the LP's infeasibility proof"},
        false,
        &MipSolver::setConflictRayShorteningEnabled};
    Option<bool> conflict_lp_proofs{
        *this,
        {"--[no-]conflict-lp-proofs",
         "Learn from LP proofs of infeasibility and cutoff. Serial tree"},
        false,
        &MipSolver::setConflictLpProofsEnabled};
    /// Negative is no cap.
    Option<Real> conflict_lp_proof_budget{
        *this,
        {"--conflict-lp-proof-budget",
         "Cap the work of those LP proofs at share S of the nodes' work, per kind; none for no "
         "cap"},
        Reader<Real>{
            "S",
            [](const std::string& name, Words words) -> std::expected<Real, Refusal> {
                if (std::string_view(words[0]) == "none") {
                    return -1.0;
                }
                return number(
                           "S", [](Real value) { return std::isfinite(value) && value >= 0.0; },
                           "Invalid {name} value: {value} (expected a non-negative number or "
                           "none)")
                    .read(name, words);
            }},
        &MipSolver::getConflictLpProofBudget,
        [](MipSolver& solver, Real share) { solver.setConflictLpProofBudget(share); }};
    Option<bool> reconvergence_cuts{
        *this,
        {"--[no-]reconvergence-cuts", "Add reconvergence cuts of binary conflicts. Serial tree"},
        false,
        &MipSolver::setReconvergenceCutsEnabled};
    Option<Int> conflict_restart_threshold{
        *this,
        {"--conflict-restart-threshold",
         "Restart the serial tree at this much conflict activity. 0 is off"},
        nonnegative("N"),
        0,
        &MipSolver::setConflictRestartThreshold};
    Option<bool> geometric_restarts{
        *this,
        {"--[no-]geometric-restarts", "Double the nodes between restarts each time"},
        false,
        &MipSolver::setGeometricRestartsEnabled};
    Option<bool> incumbent_guided_restarts{
        *this,
        {"--[no-]incumbent-guided-restarts",
         "After a restart, first take a node that holds the incumbent"},
        false,
        &MipSolver::setIncumbentGuidedRestartsEnabled};
    Option<bool> restart_branch_diversification{
        *this,
        {"--[no-]restart-branch-diversification",
         "After a restart, perturb the branching scores by --seed"},
        false,
        &MipSolver::setRestartBranchDiversificationEnabled};
    Option<MipOverheadLimit> restart_overhead_allowance{
        *this,
        {"--restart-overhead-allowance",
         "Let restarts take this share of the time limit, or this work without a limit", "off"},
        overheadLimit(),
        kUnset,
        &MipSolver::setRestartOverheadAllowance};
};

}  // namespace mipx::cli
