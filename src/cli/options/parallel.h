#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct ParallelOptions : OptionGroup {
    ParallelOptions() : OptionGroup("Parallel search (MIP)") {}

    Option<ParallelMode> parallel_mode{
        *this,
        {"--parallel-mode",
         "deterministic repeats its search run to run, unless a time limit ends it or one of "
         "its stages"},
        choice<ParallelMode>({{"deterministic", ParallelMode::Deterministic},
                              {"opportunistic", ParallelMode::Opportunistic}}),
        &MipSolver::getParallelMode,
        &MipSolver::setParallelMode};
    Option<bool> heur_deterministic{
        *this,
        {"--heur-deterministic, --heur-opportunistic", "Same as --parallel-mode", ""},
        true,
        [this](bool deterministic) {
            parallel_mode.set(deterministic ? ParallelMode::Deterministic
                                            : ParallelMode::Opportunistic);
        }};
    Option<bool> deterministic_batch_branching{
        *this,
        {"--[no-]deterministic-batch-branching",
         "Branch by the pseudocosts at a batch's start. Off, more than one thread does not "
         "repeat"},
        true,
        &MipSolver::setDeterministicBatchBranching};
    Option<bool> persistent_tree_workers{
        *this,
        {"--persistent-tree-workers", "Keep idle workers waiting, in opportunistic mode"},
        false,
        &MipSolver::setPersistentTreeWorkers};
    Option<bool> deterministic_tree_presolve{
        *this,
        {"--deterministic-tree-presolve", "--tree-presolve in the deterministic mode too"},
        false,
        &MipSolver::setDeterministicTreePresolve};
    Option<bool> parallel_conflicts{
        *this,
        {"--parallel-conflicts", "Learn conflicts on more than one thread"},
        false,
        &MipSolver::setParallelConflicts};
    Option<bool> parallel_tree_cuts{
        *this,
        {"--parallel-tree-cuts", "Share --tree-cuts between the threads"},
        false,
        &MipSolver::setParallelTreeCuts};
    Option<bool> parallel_root_cuts{
        *this,
        {"--parallel-root-cuts", "Start each thread's LP with the root's cuts"},
        false,
        &MipSolver::setParallelRootCuts};
    Option<bool> parallel_strong_branching{
        *this,
        {"--parallel-strong-branching", "Strong branching on idle threads"},
        false,
        &MipSolver::setParallelStrongBranching};
    Option<Int> portfolio_arms{
        *this,
        {"--portfolio-arms",
         "Split the threads into K searches of the tree that differ in their settings. 0 is off"},
        lenientInteger("K", 0),
        0,
        &MipSolver::setPortfolioArms};
};

}  // namespace mipx::cli
