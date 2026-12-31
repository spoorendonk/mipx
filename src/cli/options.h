#pragma once

/// @file options.h
/// The command line of mipx-solve: the table of its options, and its parser.
/// A new option is one member of one group in options/ (option.h says how).

#include "options/barrier.h"
#include "options/branching.h"
#include "options/conflicts.h"
#include "options/cuts.h"
#include "options/dual_simplex.h"
#include "options/general.h"
#include "options/heuristics.h"
#include "options/method.h"
#include "options/parallel.h"
#include "options/pdlp.h"
#include "options/presolve.h"
#include "options/refinement.h"
#include "options/root.h"
#include "options/statistics.h"
#include "options/tree.h"

#include <array>
#include <span>
#include <string>

namespace mipx::cli {

/// Every option, each at its default until the command line is parsed.
struct CliOptions {
    CliOptions();

    std::string filename;  ///< The model file.

    GeneralOptions general;
    MethodOptions method;
    PresolveGroup presolve;
    CutOptions cuts;
    RootOptions root;
    HeuristicOptions heuristics;
    BranchingOptions branching;
    TreeOptions tree;
    ConflictOptions conflicts;
    ParallelOptions parallel;
    RefinementOptions refinement;
    DualSimplexGroup dual_simplex;
    BarrierGroup barrier;
    PdlpGroup pdlp;
    StatisticsOptions statistics;

    /// The groups, in the help's order.
    const std::array<const OptionGroup*, 15> groups = {
        &general,   &method,   &presolve,   &cuts,         &root,    &heuristics, &branching, &tree,
        &conflicts, &parallel, &refinement, &dual_simplex, &barrier, &pdlp,       &statistics};

    /// Set `target` to what the options say of it.
    template <typename Target>
    void applyTo(Target& target) const {
        for (const OptionGroup* group : groups) {
            for (const OptionBase* option : group->entries()) {
                option->applyTo(target);
            }
        }
    }

    /// Read `args`, the words after the model file, in order.
    std::expected<void, Refusal> parse(std::span<const char* const> args);
};

}  // namespace mipx::cli
